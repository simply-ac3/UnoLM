#!/usr/bin/env python3
"""
sim_uno.py -- bit-exact integer reference model of the UnoLM v5.0 AVR firmware.

It parses the generated model_weights.h so that the Python simulation uses the
exact same packed 3-bit linear weights, packed embeddings (1-bit sign, 2-bit
codebook, 3-bit or 4-bit), per-row power-of-two scales, exponents and softmax
LUT as the Arduino sketch.  All arithmetic (rounding, clipping, integer square
root, Q15 softmax, int8 KV cache/activations, per-row scaled weights and
embeddings) mirrors uno_llm.ino.
"""
import re
import math
import sys

import os

VOCAB_HEADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "vocab.h")


def _load_vocab(path=VOCAB_HEADER):
    txt = open(path).read()
    m = re.search(r"VOCAB_STR\[\]\s+PROGMEM\s*=\s*(.*?);", txt, re.S)
    if not m:
        raise ValueError("VOCAB_STR not found in " + path)
    body = "".join(re.findall(r'"((?:\\.|[^"\\])*)"', m.group(1)))
    body = body.replace("\\0", "\x00")
    raw = [x for x in body.split("\x00") if x != ""]
    cm = re.search(r"#define\s+VOCAB_COUNT\s+(\d+)", txt)
    expected = int(cm.group(1)) if cm else 344
    if len(raw) != expected:
        raise ValueError("expected %d vocab entries, got %d" % (expected, len(raw)))
    return raw


RAW_TOKENS = _load_vocab()
CLEAN_TOKENS = [r[1:] if r.startswith(" ") else r for r in RAW_TOKENS]
STOI = {c: i for i, c in enumerate(CLEAN_TOKENS)}
ITOS = {i: c for i, c in enumerate(CLEAN_TOKENS)}
PAD_ID = 0
EOS_ID = 1
UNK_ID = 2
DIGIT_IDS = {str(d): STOI[str(d)] for d in range(10)}
_IS_DIGIT = [i in set(DIGIT_IDS.values()) for i in range(len(RAW_TOKENS))]
_MULTI = sorted([t for t in CLEAN_TOKENS if len(t) > 1 and t not in ("<pad>", "<eos>", "<unk>")],
                key=len, reverse=True)
_PUNCT = set(t for t in CLEAN_TOKENS if len(t) == 1 and not t.isalnum())


def encode(text):
    s = text.lower()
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
            ids.append(STOI.get(s[i:j], UNK_ID))
            i = j
            continue
        if c.isdigit():
            ids.append(DIGIT_IDS[c])
            i += 1
            continue
        matched = False
        for tag in _MULTI:
            if tag[0] == c and s.startswith(tag, i):
                ids.append(STOI[tag])
                i += len(tag)
                matched = True
                break
        if matched:
            continue
        if c in _PUNCT:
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
        if i in (EOS_ID, PAD_ID):
            break
        if i == UNK_ID:
            continue
        t = RAW_TOKENS[i]
        is_digit = _IS_DIGIT[i]
        if i >= 13 and not first and not (is_digit and prev_digit):
            t = " " + t
        out.append(t)
        first = False
        prev_digit = is_digit
    return "".join(out)

# Attention exp2 LUT: round(32768 * 2^(-f/32)), f = 0..31
ATTN_LUT = [int(round(32768.0 * (2.0 ** (-f / 32.0)))) for f in range(32)]


def s8(v):
    v &= 0xFF
    return v - 256 if v >= 128 else v


def nib_signed(n):
    n &= 0xF
    return n - 16 if n >= 8 else n


def rshift_round(v, s):
    """Sign-aware rounding right shift, identical to firmware rshift_round()."""
    if s <= 0:
        return v << (-s)
    half = 1 << (s - 1)
    if v >= 0:
        return (v + half) >> s
    return -(((-v) + half) >> s)


def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def isqrt_int(n):
    """Restoring integer square root, same result as C isqrt32()."""
    if n <= 0:
        return 0
    res = 0
    bit = 1 << 18
    while bit > n:
        bit >>= 2
    while bit:
        if n >= res + bit:
            n -= res + bit
            res = (res >> 1) + bit
        else:
            res >>= 1
        bit >>= 2
    return res


def parse_header(path):
    txt = open(path).read()
    macros = {}
    for m in re.finditer(r"^#define\s+(\w+)\s+(-?\d+)\s*$", txt, re.M):
        macros[m.group(1)] = int(m.group(2))

    arrays = {}
    for m in re.finditer(r"static const\s+(uint8_t|int8_t|uint16_t)\s+(\w+)\[\]\s+PROGMEM\s*=\s*\{(.*?)\};", txt, re.S):
        ctype, name, body = m.group(1), m.group(2), m.group(3)
        vals = [int(x) for x in re.findall(r"-?\d+", body)]
        if ctype == "int8_t":
            vals = [s8(v) for v in vals]
        arrays[name] = vals

    layers = []
    has_bias = bool(macros.get("MODEL_HAS_BIAS", 1))
    nptrs = 18 if has_bias else 12
    lm = re.search(r"LAYERS\[\]\s+PROGMEM\s*=\s*\{(.*?)\};", txt, re.S)
    if not lm:
        raise ValueError("no LAYERS table in header")
    for line in re.findall(r"\{([^{}]*)\}", lm.group(1)):
        parts = [p.strip() for p in line.split(",") if p.strip()]
        # 18 pointers (6 weights, 6 row-scale arrays, 6 biases) or 12, then 4 exps, gain
        if len(parts) < nptrs + 5:
            raise ValueError("bad layer spec: " + line)
        ptrs = parts[:nptrs]
        nums = [int(x) for x in parts[nptrs:]]
        ly = {
            "wq": ptrs[0], "wk": ptrs[1], "wv": ptrs[2], "wo": ptrs[3],
            "w1": ptrs[4], "w2": ptrs[5],
            "swq": ptrs[6], "swk": ptrs[7], "swv": ptrs[8], "swo": ptrs[9],
            "sw1": ptrs[10], "sw2": ptrs[11],
            "eq": nums[0], "ek": nums[1], "ev": nums[2], "eh": nums[3],
            "gain": nums[4],
        }
        if has_bias:
            ly.update({
                "bq": ptrs[12], "bk": ptrs[13], "bv": ptrs[14], "bo": ptrs[15],
                "b1": ptrs[16], "b2": ptrs[17],
            })
        layers.append(ly)
    lut = arrays.get("ATTN_LUT", ATTN_LUT)
    return macros, arrays, layers, lut


class ModelSpec:
    def __init__(self, header_path):
        self.macros, self.arrays, self.layers, self.lut = parse_header(header_path)
        M = self.macros
        self.vocab = M["MODEL_VOCAB"]
        self.d = M["MODEL_D"]
        self.L = M["MODEL_LAYERS"]
        self.H = M["MODEL_HEADS"]
        self.hd = M["MODEL_HEAD_DIM"]
        self.kv = M["MODEL_KV_DIM"]
        self.ff = M["MODEL_FF"]
        self.T = M["MODEL_SEQ_LEN"]
        self.e_x = M["MODEL_E_X"]
        self.e_norm = M["MODEL_E_NORM"]
        self.e_e = M["MODEL_E_EMB"]
        self.e_pos = M["MODEL_E_POS"]
        self.emb4 = bool(M.get("MODEL_EMB4", 0))
        self.qbits = int(M.get("MODEL_QBITS", 4))
        self.emb_qbits = int(M.get("MODEL_EMB_BITS", 4))
        self.pos_qbits = int(M.get("MODEL_POS_BITS", self.emb_qbits))
        self.has_bias = bool(M.get("MODEL_HAS_BIAS", 1))
        if M.get("MODEL_SC4", 0):
            for nm in list(self.arrays):
                if (nm in ("TOK_SCALE", "POS_SCALE") or
                        re.match(r"^S(WQ|WK|WV|WO|W1|W2)\d+$", nm)):
                    packed = self.arrays[nm]
                    vals = []
                    for byte in packed:
                        vals.append(s8((byte & 0xF) << 4) >> 4)
                        vals.append(s8((byte & 0xF0)) >> 4)
                    self.arrays[nm] = vals
        assert self.H * self.hd == self.d
        assert self.hd == self.kv, "shared K/V assumes head_dim == kv_dim"
        assert len(self.layers) == self.L

    def _row_bytes(self, in_dim):
        return (in_dim * self.qbits + 7) // 8

    def _row_weights(self, arr, row, in_dim):
        """Unpack one weight row (qbits 3 or 4) exactly like the firmware."""
        if self.qbits == 4:
            nb = in_dim // 2
            base = row * nb
            out = []
            for bi in range(nb):
                byte = arr[base + bi]
                out.append(nib_signed(byte & 0xF))
                out.append(nib_signed(byte >> 4))
            return out
        if self.qbits == 2:
            nb = (in_dim * 2 + 7) // 8
            base = row * nb
            out = []
            for i in range(in_dim):
                c = (arr[base + (i >> 2)] >> (2 * (i & 3))) & 3
                out.append(c - 4 if c >= 2 else c)
            return out
        if self.qbits == 3:
            nb = self._row_bytes(in_dim)
            base = row * nb
            buf = 0
            nbits = 0
            p = base
            out = []
            for _ in range(in_dim):
                if nbits < 3:
                    buf |= arr[p] << nbits
                    p += 1
                    nbits += 8
                v = buf & 7
                out.append(v - 8 if v >= 4 else v)
                buf >>= 3
                nbits -= 3
            return out
        raise ValueError("unsupported qbits %r" % self.qbits)

    def _decode_row(self, arr, row, in_dim, qbits, codebook=False):
        nbytes = (in_dim * qbits + 7) // 8
        base = row * nbytes
        out = []
        if qbits == 1:
            for i in range(in_dim):
                out.append(1 if ((arr[base + (i >> 3)] >> (i & 7)) & 1) else -1)
        elif qbits == 2 and codebook:
            for i in range(in_dim):
                c = (arr[base + (i >> 2)] >> (2 * (i & 3))) & 3
                out.append(2 * c - 3)
        elif qbits == 2:
            for i in range(in_dim):
                c = (arr[base + (i >> 2)] >> (2 * (i & 3))) & 3
                out.append(c - 4 if c >= 2 else c)
        elif qbits == 3:
            buf = 0; nb = 0; p = base
            for _ in range(in_dim):
                if nb < 3:
                    buf |= arr[p] << nb; p += 1; nb += 8
                v = buf & 7
                out.append(v - 8 if v >= 4 else v)
                buf >>= 3; nb -= 3
        elif qbits == 4:
            for bi in range(nbytes):
                byte = arr[base + bi]
                out.append(nib_signed(byte & 0xF))
                out.append(nib_signed(byte >> 4))
        else:
            raise ValueError("unsupported qbits %r" % qbits)
        return out[:in_dim]

    def build_kv(self, tok, pos):
        ta = self.arrays["W_TOK"]
        pa = self.arrays["W_POS"]
        qmax = (1 << (self.qbits - 1)) - 1
        # Token rows use emb_qbits; position rows use pos_qbits (default same).
        tq = self._decode_row(ta, tok, self.d, self.emb_qbits, codebook=(self.emb_qbits == 2))
        pq = self._decode_row(pa, pos, self.d, self.pos_qbits, codebook=(self.pos_qbits == 2))
        # legacy 8-bit embedding header support
        if self.emb_qbits == 8:
            tq = ta[tok * self.d:(tok + 1) * self.d]
            pq = pa[pos * self.d:(pos + 1) * self.d]
        et = self.arrays["TOK_SCALE"][tok]
        ep = self.e_pos
        eb = min(et, ep, self.e_x)
        x = [0] * self.d
        for i in range(self.d):
            s = (tq[i] << (et - eb)) + (pq[i] << (ep - eb))
            x[i] = clamp(rshift_round(s, self.e_x - eb), -127, 127)
        return x

    def _dot_packed(self, inp, arr, row, in_dim):
        if self.qbits != 4:
            w = self._row_weights(arr, row, in_dim)
            return sum(inp[i] * w[i] for i in range(in_dim))
        nbytes = in_dim >> 1
        base = row * nbytes
        acc = 0
        for bi in range(nbytes):
            byte = arr[base + bi]
            acc += inp[2 * bi] * nib_signed(byte & 0xF)
            acc += inp[2 * bi + 1] * nib_signed(byte >> 4)
        return acc

    def _row_linear(self, inp, arr, out_idx, in_dim):
        return self._dot_packed(inp, arr, out_idx, in_dim)

    def rmsnorm(self, x):
        s = 0
        for v in x:
            s += v * v
        if s == 0:
            return [0] * self.d
        u = (s + (self.d // 2)) // self.d
        if u == 0:
            u = 1
        rms4 = isqrt_int(u << 6)  # 8 * sqrt(mean square)
        if rms4 == 0:
            rms4 = 1
        factor = (32768 + (rms4 >> 1)) // rms4  # Q8: 256 * 16 / rms
        out = []
        for v in x:
            q = rshift_round(v * factor, 8)
            out.append(clamp(q, -127, 127))
        return out

    def forward(self, tok, pos, kv, x_state):
        """
        Process one token at position pos.  kv is a bytearray of length
        2*L*T*kv (int8 K then int8 V per layer).  Returns updated x list.
        """
        d, kv_dim, T, L = self.d, self.kv, self.T, self.L
        x = self.build_kv(tok, pos)

        def lin_row(inp, arr, sarr, oi, in_dim, in_e, out_e, qmax, bias, relu=False):
            a = self._row_linear(inp, arr, oi, in_dim)
            sh = out_e - (in_e + sarr[oi])
            y = rshift_round(a, sh) + bias[oi]
            return clamp(y, 0 if relu else -qmax, qmax)

        for li, ly in enumerate(self.layers):
            xn = self.rmsnorm(x)
            eq, ek, ev, eh = ly["eq"], ly["ek"], ly["ev"], ly["eh"]
            wq, wk, wv = self.arrays[ly["wq"]], self.arrays[ly["wk"]], self.arrays[ly["wv"]]
            swq, swk, swv = self.arrays[ly["swq"]], self.arrays[ly["swk"]], self.arrays[ly["swv"]]
            if self.has_bias:
                bq, bk, bv = self.arrays[ly["bq"]], self.arrays[ly["bk"]], self.arrays[ly["bv"]]
            else:
                bq, bk, bv = [0] * d, [0] * kv_dim, [0] * kv_dim
            q = [0] * d
            for i in range(d):
                q[i] = lin_row(xn, wq, swq, i, d, self.e_norm, eq, 127, bq)
            layer_kv_base = li * T * kv_dim * 2
            k_base = layer_kv_base
            v_base = layer_kv_base + T * kv_dim
            for i in range(kv_dim):
                kv[k_base + pos * kv_dim + i] = lin_row(xn, wk, swk, i, d, self.e_norm, ek, 127, bk) & 0xFF
            for i in range(kv_dim):
                kv[v_base + pos * kv_dim + i] = lin_row(xn, wv, swv, i, d, self.e_norm, ev, 127, bv) & 0xFF

            gain = ly["gain"]
            lut = self.lut
            npos = pos + 1
            kvals = [[s8(kv[k_base + s * kv_dim + dd]) for dd in range(kv_dim)] for s in range(npos)]
            vvals = [[s8(kv[v_base + s * kv_dim + dd]) for dd in range(kv_dim)] for s in range(npos)]
            for h in range(self.H):
                qoff = h * self.hd
                qh = q[qoff:qoff + self.hd]
                dots = []
                for s in range(npos):
                    dots.append(sum(qh[dd] * kvals[s][dd] for dd in range(self.hd)))
                max_dot = max(dots)
                weights = []
                sum_w = 0
                for s in range(npos):
                    delta = max_dot - dots[s]
                    idx = (delta * gain + 32768) >> 16
                    kk = idx >> 5
                    ff = idx & 31
                    if kk >= 17:
                        w = 0
                    elif kk > 0:
                        w = (lut[ff] + (1 << (kk - 1))) >> kk
                    else:
                        w = lut[ff]
                    weights.append(w)
                    sum_w += w
                for dd in range(self.hd):
                    acc32 = 0
                    for s in range(npos):
                        p = (weights[s] * 32768 + (sum_w >> 1)) // sum_w
                        acc32 += p * vvals[s][dd]
                    q[qoff + dd] = clamp(rshift_round(acc32, 15), -127, 127)

            swo = self.arrays[ly["swo"]]
            wo = self.arrays[ly["wo"]]
            bo = self.arrays[ly["bo"]] if self.has_bias else [0] * d
            for i in range(d):
                a = self._row_linear(q, wo, i, d)
                sh = self.e_x - (ev + swo[i])
                y = clamp(rshift_round(a, sh) + bo[i], -127, 127)
                x[i] = clamp(x[i] + y, -127, 127)

            xn2 = self.rmsnorm(x)
            sw1, sw2 = self.arrays[ly["sw1"]], self.arrays[ly["sw2"]]
            w1, w2 = self.arrays[ly["w1"]], self.arrays[ly["w2"]]
            if self.has_bias:
                b1, b2 = self.arrays[ly["b1"]], self.arrays[ly["b2"]]
            else:
                b1, b2 = [0] * self.ff, [0] * d
            acc_out = [0] * d
            nbytes = d >> 1
            for j in range(self.ff):
                hj = lin_row(xn2, w1, sw1, j, d, self.e_norm, eh, 127, b1, relu=True)
                if hj:
                    if self.qbits == 4:
                        wbase = j * nbytes
                        for bi in range(nbytes):
                            byte = w2[wbase + bi]
                            acc_out[2 * bi] += hj * nib_signed(byte & 0xF)
                            acc_out[2 * bi + 1] += hj * nib_signed(byte >> 4)
                    else:
                        wrow = self._row_weights(w2, j, d)
                        for i in range(d):
                            acc_out[i] += hj * wrow[i]
            for i in range(d):
                sh = self.e_x - (eh + sw2[i])
                y = clamp(rshift_round(acc_out[i], sh) + b2[i], -127, 127)
                x[i] = clamp(x[i] + y, -127, 127)

        return x

    def predict(self, x):
        xf = self.rmsnorm(x)
        tok_arr = self.arrays["W_TOK"]
        best_id = 0
        best_val = None
        if self.emb_qbits == 1:
            sc = self.arrays["TOK_SCALE"]
            nb = (self.d + 7) // 8
            for v in range(self.vocab):
                base = v * nb
                dot = 0
                for i in range(self.d):
                    b = (tok_arr[base + (i >> 3)] >> (i & 7)) & 1
                    dot += xf[i] * (1 if b else -1)
                a = rshift_round(dot, self.e_x - sc[v])
                if best_val is None or a > best_val:
                    best_val = a
                    best_id = v
            return best_id
        if self.emb_qbits in (2, 3, 4):
            sc = self.arrays["TOK_SCALE"]
            for v in range(self.vocab):
                if self.emb_qbits == 2:
                    nb = (self.d * 2 + 7) // 8
                    base = v * nb
                    dot = 0
                    for i in range(self.d):
                        c = (tok_arr[base + (i >> 2)] >> (2 * (i & 3))) & 3
                        dot += xf[i] * (2 * c - 3)
                else:
                    dot = self._dot_packed(xf, tok_arr, v, self.d)
                a = rshift_round(dot, self.e_x - sc[v])
                if best_val is None or a > best_val:
                    best_val = a
                    best_id = v
            return best_id
        for v in range(self.vocab):
            base = v * self.d
            a = sum(xf[i] * tok_arr[base + i] for i in range(self.d))
            if best_val is None or a > best_val:
                best_val = a
                best_id = v
        return best_id

    def predict_with_margin(self, x):
        """Return (best_id, margin, alt_id) using the firmware's integer scoring."""
        xf = self.rmsnorm(x)
        tok_arr = self.arrays["W_TOK"]
        sc = self.arrays["TOK_SCALE"]
        best = second = None
        bid = aid = 0
        if self.emb_qbits != 1:
            bid = self.predict(x)
            return bid, 9999, bid
        base_v = 0
        for v in range(self.vocab):
            dot = 0
            base = v * 6
            for i in range(self.d):
                b = (tok_arr[base + (i >> 3)] >> (i & 7)) & 1
                dot += xf[i] * (1 if b else -1)
            a = rshift_round(dot, self.e_x - sc[v])
            if best is None or a > best:
                second, aid = best, bid
                best, bid = a, v
            elif second is None or a > second:
                second, aid = a, v
        return bid, best - second, aid

    def generate_prompt_ids(self, prompt_ids, max_new=64, safety_cb=None):
        """
        Full greedy generation from a list of token ids.  Returns a list of
        generated token ids excluding the terminating ']' EOS token.
        safety_cb(prefix_ids) may return True to abort (unsafe output).
        """
        T = self.T
        assert 1 <= len(prompt_ids) <= T
        kv = bytearray(self.L * T * self.kv * 2)
        x = None
        pos = 0
        for tok in prompt_ids:
            x = self.forward(tok, pos, kv, None)
            pos += 1
        out = []
        while pos < T and len(out) < max_new:
            tok = self.predict(x)
            if tok == EOS_ID:
                break
            out.append(tok)
            if safety_cb is not None and safety_cb(out):
                return None
            x = self.forward(tok, pos, kv, None)
            pos += 1
        return out

    def generate_text(self, prompt, max_new=64, safety_cb=None):
        ids = encode(prompt)
        out = self.generate_prompt_ids(ids, max_new=max_new, safety_cb=safety_cb)
        if out is None:
            return None
        return decode(out)


def load_default(header=None):
    import os
    if header is None:
        header = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "model_weights.h")
    return ModelSpec(header)


if __name__ == "__main__":
    sim = load_default(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"loaded: d={sim.d} L={sim.L} H={sim.H} hd={sim.hd} kv={sim.kv} ff={sim.ff} T={sim.T} packed={sim.macros['MODEL_PACKED_BYTES']}")
    if len(sys.argv) > 2:
        prompt = sys.argv[2].lower()
        import time
        t0 = time.time()
        out = sim.generate_text(prompt, max_new=64)
        print("prompt:", repr(prompt))
        print("output:", repr(out), f"({time.time()-t0:.2f}s)")
