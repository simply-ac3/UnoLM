#!/usr/bin/env python3
"""gen_v5_data.py -- build the v5 datasets from the v4 corpus + v5 schema.

Outputs:
  * dataset_v5_full.txt -- the full 1,730-row synthetic v5 schema (kept for
    experiments): base QA/context rows plus rows for the math co-processor,
    host telemetry, silicon self-sense, briefing mode, clipboard pulls,
    streamed definitions, coreference focus hints, scratchpad tokens and
    style conditioning.  The v5 firmware answers those subsystems
    deterministically on-chip, so the shipped model does not need them.
  * dataset_v5.txt -- the 441-row runtime prompt set the firmware actually
    sends to the model: plain ``q: <style> ... a:`` chat / offline-QA /
    refusal rows (434 offline QA + 7 refusal).

The transformations here mirror the firmware's normalizer/tokenizer
(contraction/slang expansion, suffix stemming, consonant-skeleton fuzzy
lookup, dynamic <dynN> + role slot binding, OOV focus hints, style tokens);
any change must be made in both places.

Usage: .venv/bin/python gen_v5_data.py
"""
import os
import random
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_HEADER = os.path.join(BASE_DIR, "uno_llm", "vocab.h")
BASE_DATASET = os.path.join(BASE_DIR, "dataset.txt")
OUT_DATASET = os.path.join(BASE_DIR, "dataset_v5_full.txt")
OUT_RUNTIME_DATASET = os.path.join(BASE_DIR, "dataset_v5.txt")
SEQ_LEN = 48

# ---------------------------------------------------------------------------
# vocab.h parsing (same layout as train_export.py)
# ---------------------------------------------------------------------------
def load_vocab(path=VOCAB_HEADER):
    txt = open(path).read()
    m = re.search(r"VOCAB_STR\[\]\s+PROGMEM\s*=\s*(.*?);", txt, re.S)
    flat = "".join(re.findall(r'"((?:\\.|[^"\\])*)"', m.group(1))).replace("\\0", "\x00")
    raw = [x for x in flat.split("\x00") if x != ""]
    clean = [r[1:] if r.startswith(" ") else r for r in raw]
    defines = {k: int(v) for k, v in re.findall(r"#define\s+(VOCAB_\w+_ID)\s+(\d+)", txt)}
    return raw, clean, defines


RAW_TOKENS, CLEAN_TOKENS, DEFINES = load_vocab()
STOI = {c: i for i, c in enumerate(CLEAN_TOKENS)}
VOCAB_COUNT = len(CLEAN_TOKENS)
ALPHA_WORDS = [t for t in CLEAN_TOKENS if t.isalpha() and t.islower() and t.isascii()]
ALPHA_SET = set(ALPHA_WORDS)
DYN0_ID = DEFINES["VOCAB_DYN0_ID"]
ROLE_IDS = {n: DEFINES["VOCAB_%s_ID" % n] for n in ("NOUN0", "NOUN1", "VERB", "ADJ")}
ROLE_NAMES = {v: k for k, v in ROLE_IDS.items()}
T_STYLE = {n: "<%s>" % n.lower() for n in ("CASUAL", "TERSE", "HYPE")}
T_THINK, T_PLAN, T_ENDTHINK = "<think>", "<plan>", "<endthink>"
T_CALC = "<calc>"
T_HOST = {k: "<host_%s>" % k for k in ("cpu", "ram", "bat", "net")}
T_SYS = {k: "<sys_%s>" % k for k in ("temp", "volt", "ram", "uptime")}
T_BRIEF = "<brief>"
T_CONFIRM = "<confirm>"
T_CLARIFY = "<clarify>"
FOCUS_TOK = {0: "<fsg>", 1: "<fpl>", 2: "<fper>", 3: "<floc>"}

# ---------------------------------------------------------------------------
# Firmware-mirror language tables and helpers
# ---------------------------------------------------------------------------
# v5.0 firmware carries no contraction/slang table (flash moved to the on-chip
# query builder / router); runtime and training tokenization both stay literal.
EXPANSIONS = []
EXP = dict(EXPANSIONS)
MATH_WORDS = {"+": "plus", "-": "minus", "*": "times", "/": "divided by",
              "%": "percent", "^": "power"}
PUNCT = "?.,:!"
VOWELS = "aeiou"


def style_of(raw):
    """Mirror of the firmwares style classifier on the raw input line."""
    letters = [c for c in raw if c.isalpha() and c.isascii()]
    caps = [c for c in letters if c.isupper()]
    words = re.findall(r"[A-Za-z0-9]+", raw)
    if raw.count("!") >= 2 or (len(letters) >= 4 and len(caps) * 2 >= len(letters)):
        return T_STYLE["HYPE"]
    if len(words) <= 3 or len(raw.strip()) <= 12:
        return T_STYLE["TERSE"]
    return T_STYLE["CASUAL"]


def skel(w):
    if not w:
        return ""
    out = w[0]
    for ch in w[1:]:
        if ch in VOWELS or ch == out[-1]:
            continue
        out += ch
    return out


def stem_candidates(w):
    """Mirror of the firmware suffix stemmer: s, es, ed, ing, ly, er, ies."""
    cands = []
    n = len(w)
    if n > 2 and w.endswith("s") and not w.endswith("ss"):
        cands.append(w[:-1])
    if n > 3 and w.endswith("es"):
        cands.append(w[:-2])
    if n > 3 and w.endswith("ed"):
        cands += [w[:-2], w[:-2] + "e"]
    if n > 4 and w.endswith("ing"):
        cands += [w[:-3], w[:-3] + "e"]
    if n > 3 and w.endswith("ly"):
        cands.append(w[:-2])
    if n > 3 and w.endswith("er"):
        cands.append(w[:-2])
    if n > 4 and w.endswith("ies"):
        cands.append(w[:-3] + "y")
    out = []
    for c in cands:
        if len(c) >= 2 and c not in out:
            out.append(c)
    return out


def fuzzy_match(w):
    """Consonant-skeleton fuzzy lookup over the alpha vocabulary."""
    if len(w) < 4:
        return None
    sw = skel(w)
    if len(sw) < 2:
        return None
    for t in ALPHA_WORDS:
        if len(t) >= 3 and skel(t) == sw:
            return t
    return None


def lookup_word_v5(w):
    """Exact / stem / fuzzy lookup; returns vocab word string or None.

    NOTE: the shipped firmware maps exact + stem only (fuzzy skeleton lookup
    was dropped to fit the 240-byte 2-sentence buffer); fuzzy_match is kept
    here so the generated datasets stay byte-reproducible.
    """
    if w in ALPHA_SET:
        return w
    for c in stem_candidates(w):
        if c in ALPHA_SET:
            return c
    return fuzzy_match(w)


def lookup_word_fw(w):
    """Firmware-exact mapping: exact word or suffix-stem only."""
    if w in ALPHA_SET:
        return w
    for c in stem_candidates(w):
        if c in ALPHA_SET:
            return c
    return None


class Dyn:
    """SRAM dynamic slot binder state (6 slots x 19 chars)."""
    def __init__(self):
        self.texts = []
        self.count = 0
        self.rr = 0

    def bind(self, w):
        w = w[:19]
        for i, t in enumerate(self.texts):
            if t == w:
                return i
        if self.count < 6:
            k = self.count
            self.count += 1
            self.texts.append(w)
        else:
            k = self.rr
            self.rr = (self.rr + 1) % 6
            self.texts[k] = w
        return k

    def find(self, w):
        for i, t in enumerate(self.texts):
            if t == w:
                return i
        return None


def role_of(w, slot):
    if len(w) > 4 and w.endswith("ing"):
        return "VERB"
    if len(w) > 3 and w.endswith("ed"):
        return "VERB"
    if len(w) > 3 and w.endswith("ly"):
        return "ADJ"
    return "NOUN1" if (slot & 1) else "NOUN0"


def word_tokens(w, dyn):
    hit = lookup_word_v5(w)
    if hit is not None:
        return [hit]
    k = dyn.bind(w)
    return ["<dyn%d>" % k, "<%s>" % role_of(w, k).lower()]


def tokenize_v5(raw, dyn=None, with_style=True):
    """Return the canonical v5 token-string list for a raw question.

    Mirrors the firmware normalizer/tokenizer: lowercase, apostrophe merge,
    contractions/slang expansion, math symbol -> word, punctuation collapse,
    exact/stem/fuzzy/word -> vocab or <dynN>+role binding, style token first.
    """
    dyn = dyn if dyn is not None else Dyn()
    toks = []
    if with_style:
        toks.append(style_of(raw))
    s = raw.lower()
    i, n = 0, len(s)
    last_punct = None

    def add_word(w):
        nonlocal last_punct
        for sub in EXP.get(w, w).split():
            toks.extend(word_tokens(sub, dyn))
            last_punct = None

    while i < n:
        c = s[i]
        if c.isalpha() and c.isascii():
            j = i
            while j < n and ((s[j].isalpha() and s[j].isascii()) or s[j] == "'"):
                j += 1
            add_word(s[i:j].replace("'", ""))
            i = j
            continue
        if c.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            for d in s[i:j]:
                toks.append(d)
            last_punct = None
            i = j
            continue
        if c in MATH_WORDS:
            for sub in MATH_WORDS[c].split():
                toks.extend(word_tokens(sub, dyn))
            last_punct = None
            i += 1
            continue
        if c in "()":
            i += 1
            continue
        if c in PUNCT:
            if c != last_punct:
                toks.append(c)
                last_punct = c
            i += 1
            continue
        if c.isspace():
            last_punct = None
            i += 1
            continue
        last_punct = None
        i += 1
    return toks


def _special_start():
    multi = sorted([t for t in CLEAN_TOKENS if len(t) > 1 and t not in ("<pad>", "<eos>", "<unk>")], key=len, reverse=True)
    return sorted([t for t in multi if not t[0].isalnum()], key=len, reverse=True)


SPECIAL_START = _special_start()


def ctx_tokens(text, dyn):
    """Map a context string into canonical token strings using dyn bindings.

    Known vocab tokens are kept; unknown words that were bound as <dynN> by
    the question mapping reuse that token; any other unknown word is dropped
    (the firmware skips it too, so prompt token streams match exactly).
    """
    toks = []
    s = text.lower()
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        matched = False
        for tag in SPECIAL_START:
            if tag[0] == c and s.startswith(tag, i):
                toks.append(tag)
                i += len(tag)
                matched = True
                break
        if matched:
            continue
        if c.isalpha() and c.isascii():
            j = i
            while j < n and s[j].isalpha() and s[j].isascii():
                j += 1
            w = s[i:j]
            hit = lookup_word_v5(w)
            if hit is not None:
                toks.append(hit)
            else:
                k = dyn.find(w)
                if k is not None:
                    toks.append("<dyn%d>" % k)
            i = j
            continue
        if c.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            toks.extend(s[i:j])
            i = j
            continue
        if c in STOI:
            toks.append(c)
        i += 1
    return toks


def render(toks):
    """Render token strings to canonical prompt text (decode-compatible)."""
    out = ""
    for t in toks:
        if t in PUNCT:
            out += t
        elif t in ("[search:", "[pc_task:", "[hid:", "[see_screen]"):
            out += t
        else:
            if out and not out.endswith((" ", "[search:", "[pc_task:", "[hid:", "[see_screen]")):
                out += " "
            out += t
    return out


# ---------------------------------------------------------------------------
# minimal encoder to verify rows fit seq_len exactly as train_export.py sees them
# ---------------------------------------------------------------------------
DIGIT_IDS = {str(d): STOI[str(d)] for d in range(10)}
MULTI = sorted([t for t in CLEAN_TOKENS if len(t) > 1 and t not in ("<pad>", "<eos>", "<unk>")], key=len, reverse=True)
PUNCT_SET = set(t for t in CLEAN_TOKENS if len(t) == 1 and not t.isalnum())


def normalize_train(s):
    s = s.lower()
    out = []
    for ch in s:
        if ch.isascii() and (ch.isalnum() or ch in " ?.!:,:[]<>_"):
            out.append(ch)
        else:
            out.append(" ")
    return re.sub(r" +", " ", "".join(out)).strip()


def encode_train(s):
    s = s.lower()
    ids, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif c.isascii() and c.isalpha():
            j = i + 1
            while j < n and s[j].isascii() and s[j].isalpha():
                j += 1
            ids.append(STOI.get(s[i:j], 2))
            i = j
        elif c.isdigit():
            ids.append(DIGIT_IDS[c])
            i += 1
        else:
            matched = False
            for tag in MULTI:
                if tag[0] == c and s.startswith(tag, i):
                    ids.append(STOI[tag])
                    i += len(tag)
                    matched = True
                    break
            if not matched:
                if c in PUNCT_SET:
                    ids.append(STOI[c])
                i += 1
    return ids


def fits(q_toks, a_toks, c_toks=None):
    if c_toks is not None:
        prompt = "ctx: %s q: %s a: " % (render(c_toks), render(q_toks))
    else:
        prompt = "q: %s a: " % render(q_toks)
    p = encode_train(normalize_train(prompt))
    t = encode_train(normalize_train(render(a_toks))) + [1]
    return len(p) + len(t) <= SEQ_LEN and 2 not in t


# ---------------------------------------------------------------------------
# Corpus generation
# ---------------------------------------------------------------------------
# content-word pool for clipboard / streamed-definition keyword triples
# (runtime takes the first 3 non-stop vocab tokens from the streamed window)
_STOPISH = set("""the is are an of to in on for and or it this that with as by was were has have from at which who what when where why how can will not be do did but if so than then there their they them its into out up down over about more most any all some such only own same very just also
q a ctx my your me you i we us am no yes hello hi bye thanks thank please okay good well sure maybe really going get go
i it he she his her him our ours""".split())
CAT_WORDS = ["animal", "food", "person", "place", "computer", "science", "feeling",
             "water", "color", "number", "sound", "star", "thing", "good", "nice",
             "real", "old", "great", "smart", "kind"]
DESC_WORDS = []
CONCEPT_WORDS = []
BRIEF_KW = CAT_WORDS


OOV_WORDS = ["photosynthesis", "quantum", "gravity", "entropy", "algorithm", "democracy",
             "mitochondria", "catalyst", "neutrino", "enzyme", "galaxy", "electron",
             "molecule", "ecosystem", "paradox", "symmetry", "inflation", "bacteria",
             "hormone", "protein", "neutron", "fractal", "resonance", "turbulence"]
BRIEF_KW = CAT_WORDS + DESC_WORDS + CONCEPT_WORDS


# ---------------------------------------------------------------------------
# Firmware routing mirror: which prompts actually reach the model at runtime?
# ---------------------------------------------------------------------------
# The v5 firmware intercepts math, memory capture, timers, actions, telemetry,
# self-sense, briefing, clipboard and streamed definitions before the model.
# Runtime training rows for intercepted prompts are dead weight (and some
# conflict with the deterministic answers), so dataset_v5.txt keeps only
# model-routed prompts.
ROLE_TOKENS = {"<noun0>", "<noun1>", "<verb>", "<adj>"}
_MATH_OPS = {"plus": "+", "minus": "-", "times": "*", "divided": "/", "percent": "%", "power": "^"}


def split_punct(tok):
    out = []
    while tok and tok[-1] in "?.,:!":
        out.append(tok[-1])
        tok = tok[:-1]
    if tok:
        out.append(tok)
    return out[::-1]


def _has_any(s, words):
    for w in words.split():
        if re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", s):
            return True
    return False


def _try_math(ub):
    i = 0
    while i < len(ub) and not ub[i].isdigit():
        i += 1
    acc = term = 0
    op, ops = "+", 0
    while True:
        while i < len(ub) and ub[i] in " ,":
            i += 1
        if i >= len(ub) or not ub[i].isdigit():
            return False
        x = 0
        while i < len(ub) and ub[i].isdigit():
            x = x * 10 + int(ub[i]); i += 1
        x *= 10
        if op in "+-":
            acc += term; term = -x if op == "-" else x
        elif op == "*":
            term = (term * x) // 10
        elif op == "/":
            if not x:
                return False
            term = (term * 10) // x
        elif op == "%":
            if x < 10:
                return False
            term = ((term // 10) % (x // 10)) * 10
        else:
            e = x // 10
            if e > 8:
                return False
            r = 10
            for _ in range(e):
                r = (r * term) // 10
            term = r
        while i < len(ub) and ub[i] in " ,":
            i += 1
        if i >= len(ub) or ub[i] in "?:.":
            break
        if ub[i].isalpha():
            j = i
            while j < len(ub) and ub[j].isalpha():
                j += 1
            op = _MATH_OPS.get(ub[i:j], "")
            i = j
        else:
            op = ub[i]
            if op not in "+-*/%^":
                return False
            i += 1
        if not op:
            return False
        ops += 1
        while i < len(ub) and ub[i] == " ":
            i += 1
        if op == "/" and ub[i:i + 2] == "by":
            i += 2
            while i < len(ub) and ub[i] == " ":
                i += 1
        if i >= len(ub):
            return False
    return ops > 0


def _try_cmp(ub):
    """Mirror of firmware try_cmp(): "is <a> bigger|smaller than <b>?"."""
    if not ub.startswith("is ") or not ub[3:4].isdigit():
        return False
    i = 3
    while i < len(ub) and ub[i].isdigit():
        i += 1
    while i < len(ub) and ub[i] == " ":
        i += 1
    if ub.startswith("bigger", i):
        i += 6
    elif ub.startswith("smaller", i):
        i += 7
    else:
        return False
    while i < len(ub) and not ub[i].isdigit():
        i += 1
    if i >= len(ub):
        return False
    while i < len(ub) and ub[i].isdigit():
        i += 1
    return i == len(ub) or (i == len(ub) - 1 and ub[i] == "?")


def _capture_fact(ub):
    s = ub.rstrip(" ?.")
    if s.startswith("i like ") or s.startswith("i love "):
        rest = s[7:]
        return bool(rest) and not (len(s) == 10 and rest == "you")
    if s.startswith("my "):
        p = 3
    elif s.startswith("remember "):
        p = 9 + (5 if s[9:].startswith("that ") else 0)
    else:
        return False
    q = s.find(" is ", p)
    return q >= 0 and q > p and q + 4 < len(s)


def route_tokens(style, toks):
    """Mirror of firmware handle_question() routing; returns the flow name."""
    merged, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in ROLE_TOKENS:
            i += 1; continue
        if len(t) == 1 and t.isdigit():
            j, digits = i, ""
            while j < len(toks) and len(toks[j]) == 1 and toks[j].isdigit():
                digits += toks[j]; j += 1
            merged.append(digits); i = j; continue
        merged.append("zzword" if t.startswith("<dyn") else t)
        i += 1
    ub = ""
    for t in merged:
        if t in PUNCT:
            ub += t
        else:
            if ub and not ub.endswith(" "):
                ub += " "
            ub += t
    if _capture_fact(ub):
        return "capture"
    if (_has_any(ub, "remind") or _has_any(ub, "timer timers")):
        m = re.search(r"\d+", ub)
        if m and len(m.group(0)) <= 3 and int(m.group(0)) > 0 and ub[m.end():].lstrip(" ")[:1] in ("s", "m", "h"):
            return "timer"
    if _has_any(ub, "lock") and _has_any(ub, "screen computer pc"):
        return "action"
    if _has_any(ub, "volume mute pause play next") or ub.startswith("open "):
        return "action"
    if _try_cmp(ub):
        return "cmp"
    if _try_math(ub):
        return "math"
    if _has_any(ub, "report") and _has_any(ub, "status brief"):
        return "brief"
    if _has_any(ub, "temperature uptime chip") or (_has_any(ub, "free") and _has_any(ub, "memory ram")):
        return "selfsense"
    if ((_has_any(ub, "status") and _has_any(ub, "system pc computer")) or
            ("how is" in ub and _has_any(ub, "pc computer")) or
            _has_any(ub, "battery cpu ram") or
            (_has_any(ub, "network") and _has_any(ub, "status up down"))):
        return "telemetry"
    if _has_any(ub, "clipboard") or _has_any(ub, "this error"):
        return "clipboard"
    dyn = any(t.startswith("<dyn") for t in toks)
    words = [t for t in toks if t not in PUNCT and t not in ROLE_TOKENS]
    isdef = any(ub.startswith(p) for p in ("what is ", "what are ", "define ", "explain ", "tell me about ", "who is ")) and len(words) <= 7
    if isdef and dyn:
        return "curiosity"
    if any(ub.startswith(p) for p in ("what is my ", "who is my ", "what was my ", "what do i ",
                                      "what did i ", "do you remember", "who am i")):
        return "memory"
    return "model"


# Curated runtime-set edits (applied to model-routed base rows).
# Prompts that collide (same token prompt, different answers) keep the first
# occurrence; the answer of the first occurrence is set explicitly.
RUNTIME_ANSWER_FIX = {
    # the arbitrary "i am <oov noun>" template: neutral reply
    "q: <terse> i am <dyn0> <noun0>?": "i see. tell me more.",
    # subject-led, short definitions (avoid tail garbling / cross-row swaps)
    "q: <casual> what is the world?": "the world is where we live.",
    "q: <casual> what is an animal?": "an animal can live and feel.",
    "q: <casual> what is the sky?": "the sky is a great space with light.",
    "q: <casual> what is a virus?": "a virus can make you sick.",
    "q: <casual> what is an llm?": "an llm is a model that can chat.",
    "q: <casual> what is a place?": "a place is where a thing is.",
    "q: <casual> what is a thing?": "a thing is what we can see.",
    "q: <casual> what is a color?": "a color is a kind of light.",
    "q: <terse> what is truth?": "truth is what is real.",
    "q: <casual> what is the truth?": "truth is what is real.",
    "q: <casual> what is a heart?": "a heart is a thing in the body.",
    "q: <terse> what is love?": "love is a good feeling.",
    "q: <terse> what is memory?": "memory is data for a computer.",
    "q: <terse> what is data?": "data is information for a computer.",
    "q: <casual> how many days are in a week?": "a week is 7 days.",
    "q: <casual> why do we need food?": "we need food to live.",
    "q: <casual> what can we chat about?": "we can chat about space, music, and food.",
    "q: <casual> how is it going?": "it is going well.",
    "q: <casual> how is your day?": "my day is good.",
    "q: <casual> what are you doing?": "i am here to chat with you.",
    # unify near-identical greeting variants
    "q: <terse> hi there?": "hello. how can i help?",
    "q: <terse> hey there?": "hello. how can i help?",
    "q: <terse> hi there": "hello. how can i help?",
    "q: <terse> hello there?": "hello. how can i help?",
    "q: <terse> hello there": "hello. how can i help?",
    "q: <terse> hi friend?": "hello friend. how are you today?",
    "q: <terse> hi friend": "hello friend. how are you today?",
    "q: <terse> hello friend?": "hello friend. how are you today?",
    "q: <terse> hello friend": "hello friend. how are you today?",
    "q: <terse> good night": "good night. sleep well.",
    "q: <terse> good night uno": "good night. sleep well.",
    "q: <terse> good night uno?": "good night. sleep well.",
    "q: <terse> thanks!": "you are welcome.",
}
RUNTIME_DROP = {
    "q: <casual> when was you <dyn0> <noun0>?",   # v4 corpus leaked a build date into this answer
}
# High-value canonical prompts missing from the v4-derived corpus
# (mostly no-question-mark and plain variants of intents already present).
RUNTIME_ADDITIONS = [
    ("hello", "hello."),
    ("hey", "hey. how are you doing today?"),
    ("hey uno", "hey. how can i help?"),
    ("hi uno", "hello. how can i help?"),
    ("hello uno", "hello. i am uno. how can i help?"),
    ("hey there", "hello. how can i help?"),
    ("hello there", "hello. how can i help?"),
    ("hi there", "hello. how can i help?"),
    ("good night", "good night. sleep well."),
    ("good afternoon", "good day. how can i help you?"),
    ("good evening", "hello. how can i help you today?"),
    ("good morning!", "good morning! i am happy and ready to help!"),
    ("goodbye", "goodbye. have a good day."),
    ("see you later", "see you later. have a nice day."),
    ("thank you", "you are welcome. happy to help."),
    ("thank you so much", "you are welcome. i am glad to help."),
    ("thank you!", "you are welcome. happy to help."),
    ("thanks", "you are welcome."),
    ("thanks!", "you are welcome."),
    ("thanks a lot", "you are welcome. i am happy to help."),
    ("hi friend", "hello friend. how are you today?"),
    ("hello friend", "hello friend. how are you today?"),
    ("good morning uno", "good morning. i hope you have a good day."),
    ("who are you", "i am uno, a tiny bot on an arduino uno board."),
    ("how old are you?", "i am a tiny bot. i am not old."),
    ("how old are you", "i am a tiny bot. i am not old."),
    ("are you a robot", "i am a tiny bot on an arduino."),
    ("are you human?", "no. i am a bot. i am not a human."),
    ("are you a human?", "no. i am a bot. i am not a human."),
    ("are you okay", "yes. i am okay. thanks."),
    ("are you happy", "yes. i am happy when we chat."),
    ("tell me a joke", "why did the robot sleep? it was tired."),
    ("can you tell me a joke", "why did the robot sleep? it was tired."),
    ("tell me a story", "a tiny bot made a friend and was happy."),
    ("tell me something funny?", "why did the computer sleep? it was tired."),
    ("tell me about you", "i am a tiny llm on an arduino uno."),
    ("i am sad", "i am sorry you are sad. i am here for you."),
    ("i am very sad", "i am sorry you are sad. i am here for you."),
    ("i am happy", "great. i am happy for you."),
    ("i am very happy", "great. i am happy for you."),
    ("i am tired", "please rest. you work hard."),
    ("i am fine?", "good. how can i help?"),
    ("i am great?", "great. i am happy for you."),
    ("i am good today?", "that is great. i am happy for you."),
    ("i am fine thanks?", "good. how can i help?"),
    ("i am not sure?", "that is okay. we can chat together."),
    ("i do not know?", "that is okay. we can chat together."),
    ("i need a friend?", "i am here for you. we can chat together."),
    ("i love you", "thanks. i like you too."),
    ("i like you", "thanks. i like you too."),
    ("you are smart", "thanks. i try my best."),
    ("you are funny", "thanks. i am glad you think so."),
    ("you are great", "thanks. you are great too."),
    ("you are the best", "thanks. you are the best too."),
    ("say something nice", "you are a good friend and i am happy to know you."),
    ("tell me something nice", "you are a good friend and i am happy to chat with you."),
    ("nice to meet you", "nice to meet you too."),
    ("is that true?", "yes. i think so."),
    ("what is the capital of france", "paris."),
    ("what is the capital of japan", "tokyo."),
    ("what is the capital of italy", "rome."),
    ("what is the capital of england", "london."),
    ("what is your favorite color", "i like blue."),
    ("what is your favorite food", "i like simple food."),
    ("what is your favorite animal", "i like fish."),
    ("what is your favorite number", "i like 42."),
    ("what is your favorite thing", "i like to learn and chat with you."),
    ("do you like science", "yes. science is great."),
    ("do you like math", "yes. i like math."),
    ("do you like music", "yes. i like music. it can make us happy."),
    ("what time is it?", "i cannot check live information without web access."),
    ("what time is it now?", "i cannot check live information without web access."),
    ("what is the weather today?", "i cannot check live information without web access."),
    ("what is the weather like today?", "i cannot check live information without web access."),
    ("what is the weather in london?", "i cannot check live information without web access."),
    ("what is the weather in paris?", "i cannot check live information without web access."),
    ("what is the date today?", "i cannot check live information without web access."),
    ("what is the latest news?", "i cannot check live information without web access."),
    ("what is the price of bitcoin?", "i cannot check live information without web access."),
]


def parse_prompt_line(line):
    p, a = line.rsplit(" a: ", 1)
    parts = p.split()
    style, toks = parts[1], []
    for t in parts[2:]:
        toks.extend(split_punct(t))
    return style, toks, a


def curate_runtime(base_lines):
    """Filter/dedupe the v4-derived runtime rows and add canonical prompts."""
    kept, dropped = [], {}
    seen = {}
    for line in base_lines:
        style, toks, ans = parse_prompt_line(line)
        r = route_tokens(style, toks)
        if r != "model":
            dropped[r] = dropped.get(r, 0) + 1
            continue
        prompt = "q: %s %s" % (style, render(toks))
        if prompt in RUNTIME_DROP:
            dropped["curated_drop"] = dropped.get("curated_drop", 0) + 1
            continue
        if prompt in seen:
            dropped["duplicate"] = dropped.get("duplicate", 0) + 1
            continue
        ans = RUNTIME_ANSWER_FIX.get(prompt, ans)
        if re.match(r"^q: <\w+> is [\d ]+(bigger|smaller) than [\d ]+\??$", prompt):
            ans = "yes." if ans.startswith("yes") else "no."
        seen[prompt] = ans
        kept.append("q: %s %s a: %s" % (style, render(toks), ans))
    added = 0
    for raw, ans in RUNTIME_ADDITIONS:
        toks = tokenize_v5(raw, with_style=True)
        style, qtoks = toks[0], toks[1:]
        prompt = "q: %s %s" % (style, render(qtoks))
        if prompt in seen:
            if seen[prompt] != ans:
                raise ValueError("addition collides with existing prompt: %r" % prompt)
            continue
        if route_tokens(style, qtoks) != "model":
            raise ValueError("addition is intercepted by a deterministic flow: %r" % raw)
        ans_toks = ans.split()
        if not fits(qtoks, ans_toks) or 2 in encode_train(normalize_train(ans)):
            print("  (skipping addition that does not fit / has OOV: %r)" % raw)
            continue
        seen[prompt] = ans
        kept.append("q: %s %s a: %s" % (style, render(qtoks), ans))
        added += 1
    return kept, dropped, added


def build_rows():
    rng = random.Random(20261229)
    rows = []
    stats = {}

    def add(kind, q_toks, a_toks, c_toks=None):
        if not fits(q_toks, a_toks, c_toks):
            stats["skipped_" + kind] = stats.get("skipped_" + kind, 0) + 1
            return False
        if c_toks is not None:
            rows.append((kind, "ctx: %s q: %s a: %s" % (render(c_toks), render(q_toks), render(a_toks))))
        else:
            rows.append((kind, "q: %s a: %s" % (render(q_toks), render(a_toks))))
        stats[kind] = stats.get(kind, 0) + 1
        return True

    def A(text):
        return text.split()

    # ---------------- 1. transform kept v4 rows ----------------
    kept = 0
    dropped = 0
    for raw in open(BASE_DATASET):
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("ctx:"):
            body = low[5:]
            c, rest = body.split(" q: ", 1)
            q, a = rest.rsplit(" a: ", 1)
            c0 = c.strip()
            if not (c0.startswith("fact ") or c0.startswith("no data")):
                dropped += 1
                continue
            dyn = Dyn()
            q_toks = tokenize_v5(q, dyn)
            a_toks = A(normalize_train(a))
            if not fits(q_toks, a_toks, ctx_tokens(c0, dyn)):
                dropped += 1
                continue
            rows.append(("base_ctx", "ctx: %s q: %s a: %s" % (render(ctx_tokens(c0, dyn)), render(q_toks), render(a_toks))))
            stats["base_ctx"] = stats.get("base_ctx", 0) + 1
            kept += 1
        else:
            q, a = low[3:].split(" a: ", 1)
            if "[search:" in a or "[pc_task:" in a or "[hid:" in a or "[see_screen]" in a:
                dropped += 1
                continue
            dyn = Dyn()
            q_toks = tokenize_v5(q, dyn)
            a_toks = A(normalize_train(a))
            if not fits(q_toks, a_toks):
                dropped += 1
                continue
            rows.append(("base_qa", "q: %s a: %s" % (render(q_toks), render(a_toks))))
            stats["base_qa"] = stats.get("base_qa", 0) + 1
            kept += 1
    print("base rows kept=%d dropped=%d" % (kept, dropped))

    # ---------------- 2. math / calc co-processor ----------------
    ops = ["plus", "minus", "times", "divided by"]
    for n in range(150):
        a, b = rng.randint(0, 999), rng.randint(1, 999)
        op = rng.choice(ops)
        if op == "minus" and b > a:
            a, b = b, a
        if op == "divided by":
            b = rng.randint(1, 20)
            a = b * rng.randint(1, 50)
        form = rng.choice([
            "what is %d %s %d", "calculate %d %s %d", "what is %d %s %d ?",
            "%d %s %d", "what is %d %s %d now", "tell me what is %d %s %d",
        ])
        raw = form % (a, op, b)
        if rng.random() < 0.35:
            c = rng.randint(1, 50)
            raw = "what is %d %s %d %s %d" % (a, op, b, rng.choice(["plus", "minus"]), c)
        q_toks = tokenize_v5(raw)
        ans = [T_CALC, "."]
        if rng.random() < 0.5:
            ans = ["the", "answer", "is", T_CALC, "."]
        if rng.random() < 0.3:
            ans = [T_THINK, T_PLAN, "use", "calc", T_ENDTHINK] + ans
        add("math", q_toks, ans, [T_CALC])

    # ---------------- 3. host telemetry ----------------
    styles = [T_STYLE["CASUAL"], T_STYLE["TERSE"], T_STYLE["HYPE"]]
    for n in range(90):
        q_toks = [rng.choice(styles), "system", "status", "?"]
        ctx = ["cpu", T_HOST["cpu"], "ram", T_HOST["ram"], T_HOST["bat"], T_HOST["net"]]
        ans = ("cpu is %s percent . ram is %s percent . %s . %s ." % (
            T_HOST["cpu"], T_HOST["ram"], T_HOST["bat"], T_HOST["net"])).split()
        if rng.random() < 0.35:
            ans = [T_THINK, T_PLAN, "check", "system", T_ENDTHINK] + ans
        add("telemetry", q_toks, ans, ctx)

    # ---------------- 4. silicon self-sense ----------------
    for n in range(70):
        q_toks = [rng.choice(styles), "how", "is", "your", "chip", "?"]
        ctx = [T_SYS["temp"], T_SYS["volt"], T_SYS["ram"], T_SYS["uptime"]]
        ans = ("temperature is %s degrees celsius . voltage is %s . "
               "free memory is %s bytes . uptime is %s seconds ." % (
                   T_SYS["temp"], T_SYS["volt"], T_SYS["ram"], T_SYS["uptime"])).split()
        if rng.random() < 0.2:
            ans = [T_THINK, T_PLAN, "check", "chip", T_ENDTHINK] + ans
        add("selfsense", q_toks, ans, ctx)

    # ---------------- 5. briefing mode ----------------
    for n in range(50):
        q_toks = [rng.choice(styles), "status", "report", "?"]
        ctx = [T_BRIEF, "cpu", T_HOST["cpu"], "ram", T_HOST["ram"], T_HOST["bat"], T_HOST["net"]]
        ans = ("cpu is %s percent . ram is %s percent . %s . %s ." % (
            T_HOST["cpu"], T_HOST["ram"], T_HOST["bat"], T_HOST["net"])).split()
        if rng.random() < 0.3:
            ans = [T_THINK, T_PLAN, "check", "system", T_ENDTHINK] + ans
        add("brief", q_toks, ans, ctx)

    # ---------------- 6. clipboard comprehension ----------------
    def kw_triple():
        return rng.sample(CAT_WORDS, 3)

    for n in range(220):
        kws = kw_triple()
        q_toks = [rng.choice(styles), "what", "is", "this", "?"]
        ans = (["this", "is", "about"] + kws + ["."])
        if rng.random() < 0.3:
            ans = [T_THINK, T_PLAN, "see", "clipboard", T_ENDTHINK] + ans
        add("clipboard", q_toks, ans, kws)

    # ---------------- 7. streamed definitions / curiosity loop ----------------
    def_forms = [
        ("what is %s", ["what", "is"]),
        ("what is a %s", ["what", "is", "a"]),
        ("define %s", ["define"]),
        ("explain %s", ["explain"]),
        ("tell me about %s", ["tell", "me", "about"]),
        ("what does %s mean", ["what", "does"]),
        ("who is %s", ["who", "is"]),
        ("what are %s", ["what", "are"]),
    ]
    for n in range(380):
        w = rng.choice(OOV_WORDS)
        tmpl, prefix = rng.choice(def_forms)
        raw = tmpl % w
        q_toks = tokenize_v5(raw)
        # keep only rows where the OOV word really bound as dyn0 (+noun0)
        if "<dyn0>" not in q_toks or "<noun0>" not in q_toks:
            continue
        kws = kw_triple()
        # pronouns in ctx are not needed; context is the keyword triple
        ans = (["<dyn0>", "is", "a"] + kws + ["."])
        if rng.random() < 0.3:
            ans = [T_THINK, T_PLAN, "define", "<dyn0>", T_ENDTHINK] + ans
        add("define", q_toks, ans, kws)

    # ---------------- 8. coreference focus hints ----------------
    focus_hint = {0: "<fsg>", 1: "<fpl>", 2: "<fper>", 3: "<floc>"}
    for n in range(80):
        etype = rng.choice(["<fper>", "<fsg>", "<fpl>", "<floc>"])
        word = rng.choice(OOV_WORDS)
        dyn = Dyn()
        k = dyn.bind(word)
        q_toks = [rng.choice(styles), "who", "is", "<dyn%d>" % k, "<noun%d>" % (k & 1), etype, "?"]
        if rng.random() < 0.5:
            c_toks = ["fact", "<dyn%d>" % k, "<value>"]
            ans = ["<value>", "."]
        else:
            c_toks = ["no", "data", "."]
            ans = ["i", "do", "not", "remember", "that", "."]
        add("coref", q_toks, ans, c_toks)
    for n in range(40):
        etype = rng.choice(["<fper>", "<fsg>", "<floc>"])
        word = rng.choice(OOV_WORDS)
        kws = kw_triple()
        dyn = Dyn()
        k = dyn.bind(word)
        q_toks = [rng.choice(styles), "what", "is", "<dyn%d>" % k, "<noun%d>" % (k & 1), etype, "?"]
        ans = ["<dyn0>", "is", "a"] + kws + ["."]
        add("coref", q_toks, ans, kws)

    # ---------------- 9. style conditioning greetings ----------------
    style_rows = [
        ("hey there how are you doing today?", "<casual>", "hello . it is good to chat with you ."),
        ("HELLO!!!", "<hype>", "hello ! it is good to chat with you !"),
        ("hi!!", "<hype>", "hello ! it is good to chat with you !"),
        ("hi", "<terse>", "hello ."),
        ("thanks so much for the help today", "<casual>", "you are welcome . i am happy to help ."),
        ("THANKS!!!", "<hype>", "you are welcome ! i am happy to help !"),
        ("thanks", "<terse>", "you are welcome ."),
        ("good morning my friend how are you?", "<casual>", "good morning . i am happy and ready to help ."),
        ("GOOD MORNING!!!", "<hype>", "good morning ! i am happy and ready to help !"),
        ("good morning", "<terse>", "good morning ."),
        ("tell me a joke please", "<casual>", "why did the robot study ? to learn to be smart !"),
        ("TELL ME A JOKE!!!", "<hype>", "why did the robot study ? to learn to be smart !"),
        ("joke", "<terse>", "why did the robot study ? to learn to be smart !"),
        ("what can you do", "<terse>", "i can chat , answer a question , do math , check the system , set a timer and remember a fact ."),
        ("WHAT CAN YOU DO???", "<hype>", "i can chat , answer a question , do math , check the system , set a timer and remember a fact !"),
        ("hello friend how is your day going?", "<casual>", "hello . my day is good . it is good to chat with you ."),
        ("how are you today my friend?", "<casual>", "i am good . i am happy to chat with you ."),
        ("HOW ARE YOU???", "<hype>", "i am good ! i am happy to chat with you !"),
        ("how are you", "<terse>", "i am good ."),
        ("bye bye see you later", "<casual>", "goodbye . it was good to chat with you ."),
        ("BYE!!!", "<hype>", "goodbye ! it was good to chat with you !"),
        ("bye", "<terse>", "goodbye ."),
        ("what is your name", "<terse>", "my name is uno llm ."),
        ("WHO ARE YOU???", "<hype>", "i am uno llm ! a tiny llm in flash memory !"),
    ]
    for raw, sty, ans in style_rows:
        qt = tokenize_v5(raw)
        assert qt[0] == style_of(raw), (raw, qt[:2], sty)
        add("style", qt, A(ans))

    # ---------------- 10. memory capture ack rows (firmware also acks raw) ----------------
    for n in range(30):
        r = rng.choice(["remember %s is my friend", "remember my %s is blue",
                        "my %s is great", "i like %s", "remember %s is good"])
        w = rng.choice(OOV_WORDS[:12])
        raw = (r % (w + "s")) if "%s" in r else r
        q_toks = tokenize_v5(raw)
        add("memack", q_toks, A("okay . i will remember that ."))

    return rows, stats


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", action="store_true", help="write the full synthetic schema dataset")
    args = ap.parse_args()
    pairs, stats = build_rows()
    schema = [line for _k, line in pairs]
    rng = random.Random(7)
    rng.shuffle(schema)
    with open(OUT_DATASET, "w") as f:
        f.write("\n".join(schema) + "\n")
    print("wrote %s (full QAT schema): %d rows" % (OUT_DATASET, len(schema)))
    # runtime training set: only prompts that actually reach the model in the
    # v5 firmware (deterministic subsystems answer math/memory/timers/actions/
    # telemetry/self-sense/briefing/clipboard/definitions on-chip), deduped and
    # topped up with canonical conversational prompts.
    base_lines = [line for k, line in pairs if k in ("base_qa", "style")]
    runtime, dropped, added = curate_runtime(base_lines)
    rng.shuffle(runtime)
    with open(OUT_RUNTIME_DATASET, "w") as f:
        f.write("\n".join(runtime) + "\n")
    print("wrote %s (runtime model training set): %d rows (%d base kept, %d added, dropped %s)" % (
        OUT_RUNTIME_DATASET, len(runtime), len(runtime) - added, added, dropped))
    for k in sorted(stats):
        print("  %-22s %d" % (k, stats[k]))


if __name__ == "__main__":
    main()
