#!/usr/bin/env python3
"""
train_export.py -- train the tiny character Transformer for UNO-LLM,
quantization-aware fine-tune it to 4-bit weights, and export
model_weights.h (PROGMEM arrays) for the Arduino Uno R3 firmware.

The firmware inference is integer-only.  This script mirrors that integer
dataflow in PyTorch during QAT:

  * every weight matrix: symmetric 4-bit [-7..7], power-of-two scale
  * activations: int8 [-127..127], power-of-two scales (except RMSNorm out = 1/16)
  * K/V cache: int4 [-7..7], power-of-two scales (attention softmax in Q15)
  * biases: int8 at the output activation scale
  * RMSNorm affine gammas are folded into the following weight matrices
    (g1 -> Wq/Wk/Wv, g2 -> W1) so inference needs no gamma multiplies.

Vocabulary: 42 characters: a-z 0-9 space ? : . [ ]
  The prompt notes the listed alphabet is 45 characters if '-' '/' '\n' are
  also counted.  We keep the exact 42-character budget by folding '-' and '/'
  to spaces, treating '\n' as the record separator, and using ']' as the
  end-of-answer sentinel during training (search commands already end with ']').
"""
import argparse
import glob
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Word-level tokenizer (matches uno_llm/vocab.h and firmware tokenizer)
# ---------------------------------------------------------------------------
VOCAB_HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "vocab.h")


def load_vocab_header(path: str = VOCAB_HEADER):
    txt = open(path).read()
    m = re.search(r"VOCAB_STR\[\]\s+PROGMEM\s*=\s*(.*?);", txt, re.S)
    if not m:
        raise ValueError("VOCAB_STR not found in " + path)
    body = m.group(1)
    segs = re.findall(r'"((?:\\.|[^"\\])*)"', body)
    flat = "".join(segs)
    flat = flat.replace("\\0", "\x00")
    raw = [x for x in flat.split("\x00") if x != ""]
    cm = re.search(r"#define\s+VOCAB_COUNT\s+(\d+)", txt)
    expected = int(cm.group(1)) if cm else 320
    if len(raw) != expected:
        raise ValueError(f"expected {expected} vocab entries, got {len(raw)}")
    return raw


RAW_TOKENS = load_vocab_header()
VOCAB_SIZE = len(RAW_TOKENS)
CLEAN_TOKENS = [r[1:] if r.startswith(" ") else r for r in RAW_TOKENS]
STOI = {c: i for i, c in enumerate(CLEAN_TOKENS)}
PAD_ID = 0
EOS_ID = 1
UNK_ID = 2
DIGIT_IDS = {str(d): STOI[str(d)] for d in range(10)}
IS_DIGIT = [i in set(DIGIT_IDS.values()) for i in range(VOCAB_SIZE)]
MULTI_TOKENS = sorted([t for t in CLEAN_TOKENS if len(t) > 1 and t not in ("<pad>", "<eos>", "<unk>")],
                      key=len, reverse=True)
SINGLE_PUNCT = [t for t in CLEAN_TOKENS if len(t) == 1 and not t.isalnum()]
PUNCT_SET = set(SINGLE_PUNCT)


def normalize(s: str) -> str:
    s = s.lower()
    out = []
    for ch in s:
        if ch.isascii() and (ch.isalnum() or ch in " ?.!:,:[]<>_"):
            out.append(ch)
        else:
            out.append(" ")
    s = "".join(out)
    s = re.sub(r" +", " ", s).strip()
    return s


def encode(s: str):
    s = s.lower()
    ids = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c.isascii() and c.isalpha():
            j = i + 1
            while j < n and s[j].isascii() and s[j].isalpha():
                j += 1
            w = s[i:j]
            ids.append(STOI.get(w, UNK_ID))
            i = j
            continue
        if c.isdigit():
            ids.append(DIGIT_IDS[c])
            i += 1
            continue
        matched = False
        for tag in MULTI_TOKENS:
            if tag[0] == c and s.startswith(tag, i):
                ids.append(STOI[tag])
                i += len(tag)
                matched = True
                break
        if matched:
            continue
        if c in PUNCT_SET:
            ids.append(STOI[c])
            i += 1
            continue
        i += 1
    return ids


def decode(ids):
    out = []
    prev_digit = False
    first = True
    for raw_id in ids:
        i = int(raw_id)
        if i == EOS_ID or i == PAD_ID:
            break
        if i == UNK_ID:
            continue
        s = CLEAN_TOKENS[i]
        is_digit = IS_DIGIT[i]
        if i >= 13 and not first and not (is_digit and prev_digit):
            s = " " + s
        out.append(s)
        first = False
        prev_digit = is_digit
    return "".join(out)


def tokenize(s: str):
    return encode(normalize(s))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    name: str = "w56_l2_ff112_kv4"
    vocab: int = VOCAB_SIZE
    d_model: int = 32
    n_layers: int = 2
    n_heads: int = 8
    head_dim: int = 4
    kv_dim: int = 4
    d_ff: int = 128
    seq_len: int = 48
    dropout: float = 0.0

    def __post_init__(self):
        assert self.d_model == self.n_heads * self.head_dim
        assert self.kv_dim == self.head_dim, "shared K/V uses head_dim per position"


CONFIGS = {
    "w56_l2_ff112_kv4": Config(name="w56_l2_ff112_kv4", d_model=28, n_layers=2, n_heads=7, head_dim=4, kv_dim=4, d_ff=112, seq_len=56),
    "w48_l2_d30_ff120": Config(name="w48_l2_d30_ff120", d_model=30, n_layers=2, n_heads=15, head_dim=2, kv_dim=2, d_ff=120, seq_len=48),
    "w48_l2_d32_ff128": Config(name="w48_l2_d32_ff128", d_model=32, n_layers=2, n_heads=8, head_dim=4, kv_dim=4, d_ff=128, seq_len=48),
    "w48_l2_d32_ff112": Config(name="w48_l2_d32_ff112", d_model=32, n_layers=2, n_heads=8, head_dim=4, kv_dim=4, d_ff=112, seq_len=48),
    "w48_l2_d34_ff136": Config(name="w48_l2_d34_ff136", d_model=34, n_layers=2, n_heads=17, head_dim=2, kv_dim=2, d_ff=136, seq_len=48),
    "w48_l2_d36_ff144": Config(name="w48_l2_d36_ff144", d_model=36, n_layers=2, n_heads=9, head_dim=4, kv_dim=4, d_ff=144, seq_len=48),
}


def packed_bytes(cfg: Config) -> int:
    """Bytes of packed int4 matrix weights (linear layers only)."""
    L, d, ff, kv = cfg.n_layers, cfg.d_model, cfg.d_ff, cfg.kv_dim
    per_layer = 4 * d * d - 2 * d * (d - kv) + 2 * ff * d
    return L * per_layer // 2


def embed_param_count(cfg: Config) -> int:
    return (cfg.vocab + cfg.seq_len) * cfg.d_model


def embed_scale_bytes(cfg: Config) -> int:
    """Packed int4 power-of-two exponents per token / position embedding row."""
    assert (cfg.vocab + cfg.seq_len) % 2 == 0
    return (cfg.vocab + cfg.seq_len) // 2


def embed_bytes(cfg: Config) -> int:
    """Packed int4 token + position embedding tables (tied output head)."""
    return embed_param_count(cfg) // 2


def rowscale_bytes(cfg: Config) -> int:
    total = 3 * cfg.d_model + 2 * cfg.kv_dim + cfg.d_ff
    assert total % 2 == 0
    return cfg.n_layers * (total // 2)


def bias_bytes(cfg: Config) -> int:
    return cfg.n_layers * (3 * cfg.d_model + 2 * cfg.kv_dim + cfg.d_ff)


def param_count(cfg: Config) -> int:
    return 2 * packed_bytes(cfg) + embed_param_count(cfg) + bias_bytes(cfg)


# ---------------------------------------------------------------------------
# Dataset parsing
# ---------------------------------------------------------------------------
def parse_dataset(path: str, seq_len: int):
    rows = []
    skipped = 0
    with open(path) as f:
        for ln, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("ctx:"):
                body = low[5:]
                if " q: " not in body or " a: " not in body:
                    raise ValueError(f"bad ctx line {ln}: {line}")
                c, rest = body.split(" q: ", 1)
                q, a = rest.rsplit(" a: ", 1)
                c = normalize(c)
                q = normalize(q)
                a = normalize(a)
                kind = "context"
                prompt = f"ctx: {c} q: {q} a: "
            elif low.startswith("mem:"):
                body = low[4:]
                if " q: " not in body or " a: " not in body:
                    raise ValueError(f"bad mem line {ln}: {line}")
                m, rest = body.split(" q: ", 1)
                q, a = rest.rsplit(" a: ", 1)
                m = normalize(m)
                q = normalize(q)
                a = normalize(a)
                kind = "memory"
                prompt = f"mem: {m} q: {q} a: "
            else:
                if not low.startswith("q: ") or " a: " not in low:
                    raise ValueError(f"bad line {ln}: {line}")
                q, a = low[3:].split(" a: ", 1)
                q = normalize(q)
                a = normalize(a)
                if q.startswith("offline "):
                    kind = "offline_fallback"
                elif a == "i cannot help with that.":
                    kind = "refusal"
                elif "[search:" in a:
                    kind = "search"
                else:
                    kind = "offline_qa"
                prompt = f"q: {q} a: "
            p_ids = encode(prompt)
            t_ids = encode(a) + [EOS_ID]
            full = p_ids + t_ids
            if len(full) > seq_len:
                skipped += 1
                continue
            rows.append({
                "line": ln, "kind": kind, "prompt": prompt, "answer": a,
                "p_ids": p_ids, "t_ids": t_ids, "answer_ids": t_ids,
                "full_ids": full,
            })
    return rows, skipped


def split_rows(rows, val_frac=0.08, seed=1234):
    rng = random.Random(seed)
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r)
    train, val = [], []
    for kind, lst in sorted(by_kind.items()):
        lst = lst[:]
        rng.shuffle(lst)
        n_val = max(1, int(round(len(lst) * val_frac))) if len(lst) >= 8 else 0
        val.extend(lst[:n_val])
        train.extend(lst[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def make_batch(rows, seq_len, pad_id=0):
    B = len(rows)
    x = torch.full((B, seq_len), pad_id, dtype=torch.long)
    y = torch.full((B, seq_len), -100, dtype=torch.long)
    for b, r in enumerate(rows):
        full = r["full_ids"]
        L = len(full)
        p = len(r["p_ids"])
        x[b, :L] = torch.tensor(full, dtype=torch.long)
        # predict full[i+1] at position i, starting at i = p-1 (last prompt token)
        for i in range(p - 1, L - 1):
            y[b, i] = full[i + 1]
    return x, y


# ---------------------------------------------------------------------------
# Float model
# ---------------------------------------------------------------------------
def rmsnorm(x):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, kv, ff = cfg.d_model, cfg.kv_dim, cfg.d_ff
        self.wq = nn.Parameter(torch.empty(d, d))
        self.wk = nn.Parameter(torch.empty(kv, d))
        self.wv = nn.Parameter(torch.empty(kv, d))
        self.wo = nn.Parameter(torch.empty(d, d))
        self.w1 = nn.Parameter(torch.empty(ff, d))
        self.w2 = nn.Parameter(torch.empty(d, ff))
        self.bq = nn.Parameter(torch.zeros(d))
        self.bk = nn.Parameter(torch.zeros(kv))
        self.bv = nn.Parameter(torch.zeros(kv))
        self.bo = nn.Parameter(torch.zeros(d))
        self.b1 = nn.Parameter(torch.zeros(ff))
        self.b2 = nn.Parameter(torch.zeros(d))
        self.g1 = nn.Parameter(torch.ones(d))
        self.g2 = nn.Parameter(torch.ones(d))
        self._init_weights()

    def _init_weights(self):
        # small GPT-like init; residual projections scaled down
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.startswith("b") or name.startswith("g"):
                    continue
                std = 0.03
                if name in ("wo", "w2"):
                    std = 0.03 / math.sqrt(2.0)
                p.normal_(0.0, std)


class TinyTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, T = cfg.d_model, cfg.seq_len
        self.tok = nn.Parameter(torch.empty(cfg.vocab, d).normal_(0.0, 0.05))
        self.pos = nn.Parameter(torch.empty(T, d).normal_(0.0, 0.02))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])

    # ---- float forward (training before QAT + calibration) ----------------
    def forward_float(self, idx, collect=None, samples=None):
        cfg = self.cfg
        B, T = idx.shape
        H, hd, kv = cfg.n_heads, cfg.head_dim, cfg.kv_dim
        pos = torch.arange(T, device=idx.device)
        x = self.tok[idx] + self.pos[pos][None, :, :]

        def rec(key, t):
            if collect is not None:
                m = float(t.detach().abs().max().item())
                if m > collect.get(key, 0.0):
                    collect[key] = m
                if samples is not None:
                    samples.setdefault(key, []).append(t.detach().reshape(-1)[::7].clone())

        rec("x", x)
        for li, blk in enumerate(self.blocks):
            xn = rmsnorm(x)
            q_pre = F.linear(xn * blk.g1, blk.wq, blk.bq)
            k_pre = F.linear(xn * blk.g1, blk.wk, blk.bk)
            v_pre = F.linear(xn * blk.g1, blk.wv, blk.bv)
            rec(f"q{li}", q_pre)
            rec(f"k{li}", k_pre)
            rec(f"v{li}", v_pre)
            qh = q_pre.view(B, T, H, hd).permute(0, 2, 1, 3)       # B,H,T,hd
            scores = torch.einsum("bhtd,bsd->bhts", qh, k_pre) / math.sqrt(hd)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1)
            scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
            p = torch.softmax(scores, dim=-1)
            ctx = torch.einsum("bhts,bsd->bhtd", p, v_pre).permute(0, 2, 1, 3).reshape(B, T, cfg.d_model)
            rec(f"ctx{li}", ctx)
            out = F.linear(ctx, blk.wo, blk.bo)
            x = x + out
            rec("x", x)
            xn2 = rmsnorm(x) * blk.g2
            h = F.relu(F.linear(xn2, blk.w1, blk.b1))
            rec(f"h{li}", h)
            x = x + F.linear(h, blk.w2, blk.b2)
            rec("x", x)
        xf = rmsnorm(x)
        logits = F.linear(xf, self.tok)
        return logits

    # ---- helpers for QAT / export ----------------------------------------
    def effective_weights(self, li):
        blk = self.blocks[li]
        return {
            "wq": blk.wq * blk.g1[None, :],
            "wk": blk.wk * blk.g1[None, :],
            "wv": blk.wv * blk.g1[None, :],
            "wo": blk.wo,
            "w1": blk.w1 * blk.g2[None, :],
            "w2": blk.w2,
        }


# ---------------------------------------------------------------------------
# Fake quantization helpers (STE)
# ---------------------------------------------------------------------------
def fake_quant(x, scale, qmax):
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    return x + (q * scale - x).detach()


def scale_exp(max_abs: float, qmax: int, lo=-14, hi=3):
    if max_abs <= 1e-12:
        return -10
    e = math.ceil(math.log2(max_abs / qmax) - 1e-9)
    return int(max(lo, min(hi, e)))


@dataclass
class Exponents:
    e_e: int
    e_x: int
    e_norm: int = -4
    e_pos: int = None
    e_q: list = field(default_factory=list)
    e_k: list = field(default_factory=list)
    e_v: list = field(default_factory=list)
    e_h: list = field(default_factory=list)
    r_wq: list = field(default_factory=list)
    r_wk: list = field(default_factory=list)
    r_wv: list = field(default_factory=list)
    r_wo: list = field(default_factory=list)
    r_w1: list = field(default_factory=list)
    r_w2: list = field(default_factory=list)
    r_tok: list = field(default_factory=list)
    r_pos: list = field(default_factory=list)

    def e_ctx(self, li):
        return self.e_v[li]

    def row_scale(self, li, nm):
        exps = getattr(self, "r_" + nm)[li]
        return torch.tensor([2.0 ** int(e) for e in exps], dtype=torch.float32)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        known = set(Exponents.__dataclass_fields__.keys())
        return Exponents(**{k: v for k, v in d.items() if k in known})


def fake_quant_row(w, row_scale, qmax=7):
    s = row_scale.view(-1, 1).to(w.device)
    q = torch.clamp(torch.round(w / s), -qmax, qmax)
    return w + (q * s - w).detach()


def choose_row_exps(w: torch.Tensor, qmax=7):
    # packed int4 exponent nibbles represent [-8..7]
    return [max(-8, min(7, choose_exp_mse(w[i].detach(), qmax, lo=-8, hi=7)))
            for i in range(w.shape[0])]


# ---------------------------------------------------------------------------
# QAT forward: mirrors the AVR integer inference dataflow
# ---------------------------------------------------------------------------
def qat_forward(model: TinyTransformer, ex: Exponents, idx):
    cfg = model.cfg
    B, T = idx.shape
    H, hd, kv = cfg.n_heads, cfg.head_dim, cfg.kv_dim
    d = cfg.d_model
    pos = torch.arange(T, device=idx.device)

    # int4 token/position embeddings with per-row power-of-two scales
    tok_scale = torch.tensor([2.0 ** int(e) for e in ex.r_tok], dtype=torch.float32, device=idx.device)
    pos_scale = torch.tensor([2.0 ** int(e) for e in ex.r_pos], dtype=torch.float32, device=idx.device)
    tok_f = fake_quant_row(model.tok, tok_scale, 7)
    pos_f = fake_quant_row(model.pos, pos_scale, 7)
    x = fake_quant(tok_f[idx] + pos_f[pos][None, :, :], 2.0 ** ex.e_x, 127)

    for li, blk in enumerate(model.blocks):
        ew = model.effective_weights(li)
        wq = fake_quant_row(ew["wq"], ex.row_scale(li, "wq"))
        wk = fake_quant_row(ew["wk"], ex.row_scale(li, "wk"))
        wv = fake_quant_row(ew["wv"], ex.row_scale(li, "wv"))
        wo = fake_quant_row(ew["wo"], ex.row_scale(li, "wo"))
        w1 = fake_quant_row(ew["w1"], ex.row_scale(li, "w1"))
        w2 = fake_quant_row(ew["w2"], ex.row_scale(li, "w2"))

        s_q, s_k, s_v = 2.0 ** ex.e_q[li], 2.0 ** ex.e_k[li], 2.0 ** ex.e_v[li]
        s_h, s_x, s_norm = 2.0 ** ex.e_h[li], 2.0 ** ex.e_x, 2.0 ** ex.e_norm
        s_ctx = 2.0 ** ex.e_v[li]

        xn = fake_quant(rmsnorm(x), s_norm, 127)
        k = fake_quant(xn @ wk.T + fake_quant(blk.bk, s_k, 127), s_k, 127)
        v = fake_quant(xn @ wv.T + fake_quant(blk.bv, s_v, 127), s_v, 127)
        q = fake_quant(xn @ wq.T + fake_quant(blk.bq, s_q, 127), s_q, 127)

        qh = q.view(B, T, H, hd).permute(0, 2, 1, 3)
        scores = torch.einsum("bhtd,bsd->bhts", qh, k) / math.sqrt(hd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1)
        scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))
        p = torch.softmax(scores, dim=-1)
        p = torch.round(p * 32768.0) / 32768.0
        ctx = torch.einsum("bhts,bsd->bhtd", p, v).permute(0, 2, 1, 3).reshape(B, T, d)
        ctx = fake_quant(ctx, s_ctx, 127)

        out = fake_quant(ctx @ wo.T + fake_quant(blk.bo, s_x, 127), s_x, 127)
        x = fake_quant(x + out, s_x, 127)

        xn2 = fake_quant(rmsnorm(x), s_norm, 127)
        h = fake_quant(xn2 @ w1.T + fake_quant(blk.b1, s_h, 127), s_h, 127)
        h = F.relu(h)
        y = fake_quant(h @ w2.T + fake_quant(blk.b2, s_x, 127), s_x, 127)
        x = fake_quant(x + y, s_x, 127)

    xf = fake_quant(rmsnorm(x), 2.0 ** ex.e_norm, 127)
    logits = xf @ tok_f.T
    return logits


# ---------------------------------------------------------------------------
# Calibration of power-of-two exponents
# ---------------------------------------------------------------------------
@torch.no_grad()
def choose_exp_mse(tensors, qmax, lo=-14, hi=2, must_le=None):
    """Pick the power-of-two scale exponent minimising squared quantisation
    error (with symmetric clipping to [-qmax, qmax]) for a list of tensors."""
    if not isinstance(tensors, (list, tuple)):
        tensors = [tensors]
    maxabs = max(float(t.detach().abs().max().item()) for t in tensors)
    if maxabs <= 1e-12:
        return -10
    e_nom = scale_exp(maxabs, qmax)
    lo_e = max(lo, e_nom - 4)
    hi_e = min(hi, e_nom)
    if must_le is not None:
        hi_e = min(hi_e, must_le)
    if lo_e > hi_e:
        lo_e = hi_e
    best_e, best_err = hi_e, None
    for e in range(lo_e, hi_e + 1):
        s = 2.0 ** e
        err = 0.0
        for t in tensors:
            q = torch.clamp(torch.round(t.detach() / s), -qmax, qmax)
            err += float(((t.detach() - q * s).pow(2).sum().item()))
        if best_err is None or err < best_err:
            best_err, best_e = err, e
    return best_e


@torch.no_grad()
def calibrate_exponents(model: TinyTransformer, rows, batch_size=128):
    cfg = model.cfg
    collect = {}
    samples_raw = {}
    for i in range(0, len(rows), batch_size):
        x, _ = make_batch(rows[i:i + batch_size], cfg.seq_len)
        model.forward_float(x, collect=collect, samples=samples_raw)
    samples = {k: torch.cat(v) for k, v in samples_raw.items()}

    # Embeddings and residual stream are int8. Use one shared scale so the
    # firmware can add the two int8 tables directly. Choose by TOKENS of the
    # embedding sum if available, and make sure raw tok/pos fit in [-127,127].
    e_x = choose_exp_mse(samples["x"], 127)
    e_e = e_x
    e_pos = e_x
    ex = Exponents(e_e=e_e, e_x=e_x, e_pos=e_pos)
    ex.r_tok = choose_row_exps(model.tok, 7)
    ex.r_pos = choose_row_exps(model.pos, 7)

    for li in range(cfg.n_layers):
        ew = model.effective_weights(li)
        ex.r_wq.append(choose_row_exps(ew["wq"], 7))
        ex.r_wk.append(choose_row_exps(ew["wk"], 7))
        ex.r_wv.append(choose_row_exps(ew["wv"], 7))
        ex.r_wo.append(choose_row_exps(ew["wo"], 7))
        ex.r_w1.append(choose_row_exps(ew["w1"], 7))
        ex.r_w2.append(choose_row_exps(ew["w2"], 7))
        ex.e_q.append(choose_exp_mse(samples[f"q{li}"], 127))
        ex.e_k.append(choose_exp_mse(samples[f"k{li}"], 127))
        ex.e_v.append(choose_exp_mse(samples[f"v{li}"], 127))
        ex.e_h.append(choose_exp_mse(samples[f"h{li}"], 127))
    return ex, collect, samples


def gain_q16(ex: Exponents, li: int, head_dim: int) -> int:
    # idx (1/32 bit units) = delta_int * 2^(eq+ek) / sqrt(hd) * log2(e) * 32
    g = (2.0 ** (ex.e_q[li] + ex.e_k[li])) / math.sqrt(head_dim) * math.log2(math.e) * 32.0
    return int(round(g * 65536.0))


def describe_exponents(ex: Exponents, cfg: Config):
    print("exponents: e_x=e_e=e_pos=%d e_norm=%d (int8 embeddings, KV and activations)" % (ex.e_x, ex.e_norm))
    for li in range(cfg.n_layers):
        g = gain_q16(ex, li, cfg.head_dim)
        print("  L%d eq=%d ek=%d ev=%d eh=%d gain_q16=%d row_scale_summary wq=%d..%d w1=%d..%d w2=%d..%d" % (
            li, ex.e_q[li], ex.e_k[li], ex.e_v[li], ex.e_h[li], g,
            min(ex.r_wq[li]), max(ex.r_wq[li]), min(ex.r_w1[li]), max(ex.r_w1[li]),
            min(ex.r_w2[li]), max(ex.r_w2[li])))


# ---------------------------------------------------------------------------
# Generation / evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_batch(model: TinyTransformer, ex, prompts, max_new=32, qat=False, batch_size=64):
    """Greedy generation from prompts.  Returns strings including the closing ']'."""
    cfg = model.cfg
    T = cfg.seq_len
    out_all = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        B = len(chunk)
        seqs = torch.zeros((B, T), dtype=torch.long)
        lens = torch.zeros(B, dtype=torch.long)
        for b, pr in enumerate(chunk):
            ids = encode(pr)
            assert len(ids) < T, (len(ids), pr)
            seqs[b, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            lens[b] = len(ids)
        gen = [[] for _ in range(B)]
        done = [False] * B
        for _ in range(max_new):
            logits = qat_forward(model, ex, seqs) if qat else model.forward_float(seqs)
            nxt = logits[torch.arange(B), lens - 1, :].argmax(dim=-1)
            for b in range(B):
                if done[b]:
                    continue
                tok = int(nxt[b].item())
                gen[b].append(tok)
                if tok == EOS_ID or lens[b] >= T - 1:
                    done[b] = True
                else:
                    seqs[b, lens[b]] = tok
                    lens[b] += 1
            if all(done):
                break
        out_all.extend(decode(g) for g in gen)
    return out_all


def quick_generate(model: TinyTransformer, ex, prompt: str, max_new=32, qat=False):
    return generate_batch(model, ex, [prompt], max_new=max_new, qat=qat, batch_size=1)[0]


@torch.no_grad()
def eval_loss(model, ex, rows, qat=False, batch_size=128):
    tot_loss, n = 0.0, 0
    for i in range(0, len(rows), batch_size):
        x, y = make_batch(rows[i:i + batch_size], model.cfg.seq_len)
        logits = qat_forward(model, ex, x) if qat else model.forward_float(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=-100, reduction="sum")
        cnt = int((y != -100).sum().item())
        tot_loss += float(loss.item())
        n += cnt
    return tot_loss / max(1, n)


@torch.no_grad()
def eval_exact(model, ex, rows, qat=False, max_new=32, verbose=False):
    prompts = [r["prompt"] for r in rows]
    gens = generate_batch(model, ex, prompts, max_new=max_new, qat=qat)
    ok = 0
    per_kind = {}
    for r, g in zip(rows, gens):
        expected = decode(r["answer_ids"])
        good = (g == expected)
        ok += int(good)
        k = r["kind"]
        a, b = per_kind.get(k, (0, 0))
        per_kind[k] = (a + int(good), b + 1)
        if verbose and not good:
            print("   MISS [%s] q=%r\n     want=%r\n     got =%r" % (k, r["prompt"], r["answer"], g))
    return ok / max(1, len(rows)), ok, len(rows), per_kind, gens


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def lr_factor(step, total, warmup=0.05, min_frac=0.05):
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    prog = (step - w) / max(1, total - w)
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def iterate_batches(rows, batch_size, rng):
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    for i in range(0, len(rows), batch_size):
        chunk = [rows[j] for j in idx[i:i + batch_size]]
        yield chunk


def train_model(cfg: Config, train_rows, val_rows, args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = TinyTransformer(cfg)
    rng = random.Random(args.seed + 1)

    print("== config ==")
    print(cfg)
    print("params=%d packed_weights=%d bytes biases=%d bytes train=%d val=%d" % (
        param_count(cfg), packed_bytes(cfg), bias_bytes(cfg), len(train_rows), len(val_rows)))

    # ---------------- Phase 1: float training ----------------
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.95))
    epochs = args.epochs
    steps_per_epoch = math.ceil(len(train_rows) / args.batch_size)
    total_steps = epochs * steps_per_epoch
    step = 0
    t0 = time.time()
    best_val = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for chunk in iterate_batches(train_rows, args.batch_size, rng):
            x, y = make_batch(chunk, cfg.seq_len)
            logits = model.forward_float(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = args.lr * lr_factor(step, total_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
            step += 1
            cnt = int((y != -100).sum().item())
            tr_loss += float(loss.item()) * cnt
            tr_n += cnt
        if ep == 1 or ep % args.log_every == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vx, vy = make_batch(val_rows, cfg.seq_len)
                vlog = model.forward_float(vx)
                vloss = float(F.cross_entropy(vlog.reshape(-1, VOCAB_SIZE), vy.reshape(-1), ignore_index=-100).item())
            msg = "float ep %4d/%d  train_loss %.4f  val_loss %.4f  lr %.2e  %.0fs" % (
                ep, epochs, tr_loss / max(1, tr_n), vloss, lr, time.time() - t0)
            print(msg, flush=True)
        if args.exact_every and (ep % args.exact_every == 0 or ep == epochs):
            model.eval()
            acc, ok, n, per_kind, _ = eval_exact(model, ex=None, rows=val_rows, qat=False, max_new=args.max_new)
            print("  float val exact: %d/%d = %.3f  %s" % (ok, n, acc, {k: "%d/%d" % v for k, v in sorted(per_kind.items())}), flush=True)

    # ---------------- calibration ----------------
    model.eval()
    ex, collect, samples = calibrate_exponents(model, train_rows)
    describe_exponents(ex, cfg)
    # report saturation headroom (how close to clipping the calibrated tensor was)
    print("calibration maxima: x=%.3f scale_x=%.4f (uses %.1f%% of int8), emb_left_shift=%d" % (
        collect["x"], 2.0 ** ex.e_x, 100.0 * collect["x"] / (127 * 2.0 ** ex.e_x), ex.e_e - ex.e_x))
    for li in range(cfg.n_layers):
        print("  L%d qmax/lim %.2f  kmax/lim %.2f  vmax/lim %.2f  hmax/lim %.2f" % (
            li, collect[f"q{li}"] / (127 * 2.0 ** ex.e_q[li]), collect[f"k{li}"] / (7 * 2.0 ** ex.e_k[li]),
            collect[f"v{li}"] / (7 * 2.0 ** ex.e_v[li]), collect[f"h{li}"] / (127 * 2.0 ** ex.e_h[li])))

    # quick PTQ check
    acc_ptq, ok, n, per_kind, _ = eval_exact(model, ex, val_rows, qat=True, max_new=args.max_new)
    print("PTQ val exact: %d/%d = %.3f  %s" % (ok, n, acc_ptq, {k: "%d/%d" % v for k, v in sorted(per_kind.items())}), flush=True)

    # ---------------- Phase 2: QAT fine-tuning ----------------
    if args.qat_epochs > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=args.wd, betas=(0.9, 0.95))
        q_epochs = args.qat_epochs
        total_steps = q_epochs * steps_per_epoch
        step = 0
        best_state = None
        t1 = time.time()
        for ep in range(1, q_epochs + 1):
            model.train()
            tr_loss, tr_n = 0.0, 0
            for chunk in iterate_batches(train_rows, args.batch_size, rng):
                x, y = make_batch(chunk, cfg.seq_len)
                logits = qat_forward(model, ex, x)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                lr = args.qat_lr * lr_factor(step, total_steps, warmup=0.03)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.step()
                step += 1
                cnt = int((y != -100).sum().item())
                tr_loss += float(loss.item()) * cnt
                tr_n += cnt
            if ep == 1 or ep % args.log_every == 0 or ep == q_epochs:
                vloss = eval_loss(model, ex, val_rows, qat=True)
                print("QAT   ep %4d/%d  train_loss %.4f  val_loss %.4f  lr %.2e  %.0fs" % (
                    ep, q_epochs, tr_loss / max(1, tr_n), vloss, lr, time.time() - t1), flush=True)
            if ep % args.qat_eval_every == 0 or ep == q_epochs:
                acc, ok, n, per_kind, _ = eval_exact(model, ex, val_rows, qat=True, max_new=args.max_new)
                star = ""
                if acc >= best_val:
                    best_val = acc
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    star = " *best*"
                print("  QAT val exact: %d/%d = %.3f  %s%s" % (
                    ok, n, acc, {k: "%d/%d" % v for k, v in sorted(per_kind.items())}, star), flush=True)
        if best_state is not None:
            model.load_state_dict(best_state)
            print("loaded best QAT state (val exact %.3f)" % best_val)
    else:
        best_state = None

    # final metrics
    model.eval()
    tr_acc, tr_ok, tr_n, tr_kind, _ = eval_exact(model, ex, train_rows, qat=True, max_new=args.max_new)
    va_acc, va_ok, va_n, va_kind, va_gens = eval_exact(model, ex, val_rows, qat=True, max_new=args.max_new, verbose=args.verbose_misses)
    print("FINAL train exact: %d/%d = %.3f  %s" % (tr_ok, tr_n, tr_acc, {k: "%d/%d" % v for k, v in sorted(tr_kind.items())}))
    print("FINAL val   exact: %d/%d = %.3f  %s" % (va_ok, va_n, va_acc, {k: "%d/%d" % v for k, v in sorted(va_kind.items())}))
    return model, ex, {
        "train_exact": tr_acc, "val_exact": va_acc, "train_ok": tr_ok, "train_n": tr_n,
        "val_ok": va_ok, "val_n": va_n, "val_per_kind": {k: list(v) for k, v in va_kind.items()},
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def quantize_int(w, exponent, qmax=7):
    scale = 2.0 ** exponent
    q = torch.clamp(torch.round(w / scale), -qmax, qmax).to(torch.int32)
    return q


def pack_nibbles(q: torch.Tensor):
    flat = [int(v) for v in q.reshape(-1).tolist()]
    assert len(flat) % 2 == 0, len(flat)
    out = []
    for i in range(0, len(flat), 2):
        lo = flat[i] & 0xF
        hi = flat[i + 1] & 0xF
        out.append((hi << 4) | lo)
    return out


def pack_scales(exps):
    flat = [int(e) for e in exps]
    assert len(flat) % 2 == 0 and all(-8 <= e <= 7 for e in flat), flat
    out = []
    for i in range(0, len(flat), 2):
        out.append(((flat[i + 1] & 0xF) << 4) | (flat[i] & 0xF))
    return out


def c_array(name, data, ctype="uint8_t", per_line=24):
    lines = [f"static const {ctype} {name}[] PROGMEM = {{"]
    for i in range(0, len(data), per_line):
        chunk = data[i:i + per_line]
        lines.append("  " + ",".join(str(int(x)) for x in chunk) + ",")
    lines.append("};")
    return "\n".join(lines)


def export_header(model: TinyTransformer, ex: Exponents, out_path: str, meta_path: str, metrics: dict, args):
    cfg = model.cfg
    V, d, ff, kv, T, L = cfg.vocab, cfg.d_model, cfg.d_ff, cfg.kv_dim, cfg.seq_len, cfg.n_layers
    assert ex.e_x == ex.e_e == ex.e_pos
    tok_sc = torch.tensor([2.0 ** int(e) for e in ex.r_tok], dtype=torch.float32).view(-1, 1)
    pos_sc = torch.tensor([2.0 ** int(e) for e in ex.r_pos], dtype=torch.float32).view(-1, 1)
    tok_q = torch.clamp(torch.round(model.tok.detach() / tok_sc), -7, 7).to(torch.int32)
    pos_q = torch.clamp(torch.round(model.pos.detach() / pos_sc), -7, 7).to(torch.int32)
    assert tok_q.shape == (V, d) and pos_q.shape == (T, d)
    tok_packed = pack_nibbles(tok_q)
    pos_packed = pack_nibbles(pos_q)
    assert len(tok_packed) + len(pos_packed) == embed_bytes(cfg)

    arrays = []
    arrays.append(c_array("W_TOK", tok_packed, "uint8_t", 32))
    arrays.append(c_array("W_POS", pos_packed, "uint8_t", 32))
    arrays.append(c_array("TOK_SCALE", pack_scales(ex.r_tok), "uint8_t", 24))
    arrays.append(c_array("POS_SCALE", pack_scales(ex.r_pos), "uint8_t", 24))
    attn_lut = [int(round(32768.0 * (2.0 ** (-f / 32.0)))) for f in range(32)]
    arrays.append(c_array("ATTN_LUT", attn_lut, "uint16_t", 16))

    specs = []
    total_packed = 0
    total_scales = 0
    total_bias = 0
    for li in range(L):
        blk = model.blocks[li]
        ew = model.effective_weights(li)
        row_q = {}
        for nm, att in [("wq", "wq"), ("wk", "wk"), ("wv", "wv"), ("wo", "wo"), ("w1", "w1"), ("w2", "w2")]:
            w = ew[att]
            exps = getattr(ex, "r_" + nm)[li]
            s = torch.tensor([2.0 ** int(e) for e in exps], dtype=torch.float32).view(-1, 1)
            q = torch.clamp(torch.round(w.detach() / s), -7, 7).to(torch.int32)
            if nm == "w2":
                # firmware's W2 layout: [ff][d], row j = column j of PyTorch w2 ([d][ff]).
                # Row scales are still per output channel (columns of the stored array).
                q = q.T.contiguous()
                assert q.shape == (ff, d)
            else:
                exp_shape = {"wq": (d, d), "wk": (kv, d), "wv": (kv, d), "wo": (d, d), "w1": (ff, d)}[nm]
                assert q.shape == exp_shape, (nm, q.shape)
            row_q[nm] = pack_nibbles(q)
            sn = "S" + nm.upper() + str(li)
            ps = pack_scales(exps)
            arrays.append(c_array(sn, ps, "uint8_t", 24))
            total_scales += len(ps)
        for nm, arr in row_q.items():
            nm2 = nm.upper() + str(li)
            arrays.append(c_array(nm2, arr))
            total_packed += len(arr)

        def qbias(b, exponent):
            s = 2.0 ** exponent
            q = torch.clamp(torch.round(b / s), -127, 127).to(torch.int8).tolist()
            return [int(v) for v in q]
        biases = {
            "bq": qbias(blk.bq, ex.e_q[li]), "bk": qbias(blk.bk, ex.e_k[li]),
            "bv": qbias(blk.bv, ex.e_v[li]), "bo": qbias(blk.bo, ex.e_x),
            "b1": qbias(blk.b1, ex.e_h[li]), "b2": qbias(blk.b2, ex.e_x),
        }
        bias_names = {"bq": "IQ", "bk": "IK", "bv": "IV", "bo": "IO",
                      "b1": "IF1", "b2": "IF2"}
        for k, arr in biases.items():
            arrays.append(c_array(bias_names[k] + str(li), arr, "int8_t", 20))
            total_bias += len(arr)
        gq = gain_q16(ex, li, cfg.head_dim)
        assert 0 < gq < (1 << 30), f"attention gain out of range: {gq}"
        specs.append((li, ex, gq))

    assert total_packed == packed_bytes(cfg), (total_packed, packed_bytes(cfg))
    assert total_scales == rowscale_bytes(cfg), (total_scales, rowscale_bytes(cfg))
    assert total_bias == bias_bytes(cfg), (total_bias, bias_bytes(cfg))
    total_arrays = (total_packed + embed_bytes(cfg) + embed_scale_bytes(cfg)
                    + total_bias + total_scales + 64)
    if total_arrays > 25200:
        print("WARNING: model arrays total", total_arrays)

    out = []
    out.append("// Auto-generated by train_export.py -- DO NOT EDIT BY HAND.")
    out.append("// int4 packed linear weights + int4 packed token/position embeddings,")
    out.append("// per-row power-of-two scales in PROGMEM; int8 KV cache/activations.")
    out.append(f"// word-level architecture: L={L} d={d} heads={cfg.n_heads} head_dim={cfg.head_dim} kv_dim={kv} d_ff={ff} seq_len={T} vocab={V}")
    out.append(f"// packed int4 weights: {total_packed} bytes; packed int4 embeddings: {embed_bytes(cfg)} bytes; emb scales: {embed_scale_bytes(cfg)} bytes;")
    out.append(f"// int8 biases: {total_bias} bytes; packed int4 row scales: {total_scales} bytes; total arrays: {total_arrays} bytes")
    out.append(f"// parameter count (packed weights + embeddings + biases): {param_count(cfg)}")
    out.append("#ifndef MODEL_WEIGHTS_H")
    out.append("#define MODEL_WEIGHTS_H")
    out.append("#include <stdint.h>")
    out.append("#include <avr/pgmspace.h>")
    out.append("")
    out.append(f"#define MODEL_VOCAB {V}")
    out.append(f"#define MODEL_D {d}")
    out.append(f"#define MODEL_LAYERS {L}")
    out.append(f"#define MODEL_HEADS {cfg.n_heads}")
    out.append(f"#define MODEL_HEAD_DIM {cfg.head_dim}")
    out.append(f"#define MODEL_KV_DIM {kv}")
    out.append(f"#define MODEL_FF {ff}")
    out.append(f"#define MODEL_SEQ_LEN {T}")
    out.append(f"#define MODEL_PACKED_BYTES {total_packed}")
    out.append(f"#define MODEL_KV_BYTES {2 * L * T * kv}")
    out.append(f"#define MODEL_EMBED_BYTES {embed_bytes(cfg)}")
    out.append(f"#define MODEL_EMB_SCALE_BYTES {embed_scale_bytes(cfg)}")
    out.append(f"#define MODEL_EMB4 1")
    out.append(f"#define MODEL_SC4 1")
    out.append(f"#define MODEL_BIAS_BYTES {total_bias}")
    out.append(f"#define MODEL_SCALE_BYTES {total_scales}")
    out.append(f"#define MODEL_E_EMB {ex.e_x}")
    out.append(f"#define MODEL_E_POS {ex.e_x}")
    out.append(f"#define MODEL_E_X {ex.e_x}")
    out.append(f"#define MODEL_E_NORM {ex.e_norm}")
    out.append("")
    out.append("typedef struct {")
    out.append("  const uint8_t *wq; const uint8_t *wk; const uint8_t *wv; const uint8_t *wo; const uint8_t *w1; const uint8_t *w2;")
    out.append("  const uint8_t *swq; const uint8_t *swk; const uint8_t *swv; const uint8_t *swo; const uint8_t *sw1; const uint8_t *sw2;")
    out.append("  const int8_t *bq; const int8_t *bk; const int8_t *bv; const int8_t *bo; const int8_t *b1; const int8_t *b2;")
    out.append("  int8_t eq, ek, ev, eh;                 // activation scales 2^e (ctx scale = ev)")
    out.append("  uint32_t gain;                         // attention softmax gain, Q16, idx units = 1/32 bit")
    out.append("} LayerSpec;")
    out.append("")
    out.extend(arrays)
    out.append("")
    out.append("static const LayerSpec LAYERS[] PROGMEM = {")
    for li, exl, gq in specs:
        out.append("  { WQ%d, WK%d, WV%d, WO%d, W1%d, W2%d, SWQ%d, SWK%d, SWV%d, SWO%d, SW1%d, SW2%d, IQ%d, IK%d, IV%d, IO%d, IF1%d, IF2%d, %d,%d,%d,%d, %d }," % (
            li, li, li, li, li, li,
            li, li, li, li, li, li,
            li, li, li, li, li, li,
            exl.e_q[li], exl.e_k[li], exl.e_v[li], exl.e_h[li], gq))
    out.append("};")
    out.append("")
    out.append("#endif")
    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")

    meta = {
        "config": asdict(cfg), "exponents": ex.to_dict(),
        "packed_bytes": total_packed, "embed_bytes": embed_bytes(cfg),
        "embed_scale_bytes": embed_scale_bytes(cfg),
        "bias_bytes": total_bias, "scale_bytes": total_scales,
        "param_count": param_count(cfg),
        "gains_q16": [gain_q16(ex, li, cfg.head_dim) for li in range(L)],
        "metrics": metrics, "vocab_size": V,
        "header_bytes": os.path.getsize(out_path),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {out_path}: {os.path.getsize(out_path)} bytes header, packed4={total_packed}, emb8={embed_bytes(cfg)}, biases={total_bias}, rowscales={total_scales}, arrays={total_arrays}")
    print(f"wrote {meta_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="w48_l2_d32_ff112", choices=sorted(CONFIGS))
    ap.add_argument("--dataset", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.txt"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm"))
    ap.add_argument("--checkpoint-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints"))
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=700)
    ap.add_argument("--qat-epochs", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--qat-lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--exact-every", type=int, default=200)
    ap.add_argument("--qat-eval-every", type=int, default=75)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--verbose-misses", action="store_true")
    ap.add_argument("--torch-threads", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.0)
    args = ap.parse_args()

    torch.set_num_threads(args.torch_threads)
    cfg = CONFIGS[args.config]
    rows, skipped = parse_dataset(args.dataset, cfg.seq_len)
    if args.val_frac > 0:
        train_rows, val_rows = split_rows(rows, val_frac=args.val_frac, seed=args.seed)
    else:
        train_rows, val_rows = list(rows), list(rows)
    print(f"dataset: {len(rows)} usable rows, {skipped} skipped (too long for seq_len={cfg.seq_len}); train={len(train_rows)} val={len(val_rows)}")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, args.config + ".pt")

    if args.eval_only and os.path.exists(ckpt_path):
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = TinyTransformer(cfg)
        model.load_state_dict(blob["state_dict"])
        ex = Exponents.from_dict(blob["exponents"])
        metrics = blob.get("metrics", {})
        model.eval()
        acc, ok, n, per_kind, _ = eval_exact(model, ex, val_rows, qat=True, max_new=args.max_new, verbose=args.verbose_misses)
        print("loaded checkpoint; val exact %d/%d = %.3f %s" % (ok, n, acc, {k: "%d/%d" % v for k, v in sorted(per_kind.items())}))
        if not args.no_export:
            export_header(model, ex, os.path.join(args.out_dir, "model_weights.h"), os.path.join(args.out_dir, "model_meta.json"), metrics, args)
        return

    model, ex, metrics = train_model(cfg, train_rows, val_rows, args)
    blob = {
        "config": asdict(cfg), "state_dict": model.state_dict(), "exponents": ex.to_dict(),
        "metrics": metrics, "args": vars(args),
    }
    torch.save(blob, ckpt_path)
    print("saved checkpoint", ckpt_path)
    if not args.no_export:
        export_header(model, ex, os.path.join(args.out_dir, "model_weights.h"), os.path.join(args.out_dir, "model_meta.json"), metrics, args)


if __name__ == "__main__":
    main()

