#!/usr/bin/env python3
"""Generate uno_llm/vocab.h for UnoLM v5 (344 tokens -- 49,920 parameters).

Layout (ids are emitted as #defines for firmware / dataset generator):
  0..2    pad / eos / unk
  3..7    ?  .  ,  :  !
  8..12   (  )  {  }  "            (delimiter-balance tokens)
  13..45  <value> + 32 v5 special tokens (dyn slots, calc, role hints,
          scratchpad, focus, style, clarify, silicon self-sense, host
          telemetry, confirm, brief)
  46..55  digits 0..9
  56..343 288 alpha words, packed as a 5-bit letter stream (NUL-terminated)
          = q, a, ctx + 249 kept v4 words + 36 v5 assistant words

Dropped from v4: <name>/<word> specials, the 5 tool-tag tokens, 'offline',
and 66 low-value v4 alpha words (mostly the 24 web-search extras and
unused geography/news words) to keep the 344-token / 49,920-parameter
budget while adding the v5 tokens.

Run:  python3 gen_vocab.py
"""
import os
import re

PUNCT = ['?', '.', ',', ':', '!']
DELIMS = ['(', ')', '{', '}', '"']
VALUE = '<value>'

# 32 v5 special tokens (order defines their ids: 14..45 after <value>).
V5_SPECIALS = [
    ('DYN0', '<dyn0>'), ('DYN1', '<dyn1>'), ('DYN2', '<dyn2>'),
    ('DYN3', '<dyn3>'), ('DYN4', '<dyn4>'), ('DYN5', '<dyn5>'),
    ('CALC', '<calc>'),
    ('NOUN0', '<noun0>'), ('NOUN1', '<noun1>'), ('VERB', '<verb>'), ('ADJ', '<adj>'),
    ('THINK', '<think>'), ('PLAN', '<plan>'), ('ENDTHINK', '<endthink>'),
    ('FSG', '<fsg>'), ('FPL', '<fpl>'), ('FPER', '<fper>'), ('FLOC', '<floc>'),
    ('CASUAL', '<casual>'), ('TERSE', '<terse>'), ('HYPE', '<hype>'),
    ('CLARIFY', '<clarify>'),
    ('SYS_TEMP', '<sys_temp>'), ('SYS_VOLT', '<sys_volt>'), ('SYS_RAM', '<sys_ram>'),
    ('SYS_UPTIME', '<sys_uptime>'),
    ('HOST_CPU', '<host_cpu>'), ('HOST_RAM', '<host_ram>'), ('HOST_BAT', '<host_bat>'),
    ('HOST_NET', '<host_net>'),
    ('CONFIRM', '<confirm>'), ('BRIEF', '<brief>'),
]

# ---------------------------------------------------------------------------
# Alpha words (288 total = 3 control + 36 v5 + 249 kept v4 words)
# ---------------------------------------------------------------------------
CONTROL = ['q', 'a', 'ctx']

# 36 v5 assistant words (telemetry, self-sense, timers, briefing, clips,
# actions, coreference). Must all stay.
V5_WORDS = [
    'cpu', 'battery', 'percent', 'down', 'temperature', 'volts', 'free',
    'bytes', 'seconds', 'chip', 'timer', 'timers', 'reminder', 'hour',
    'hours', 'set', 'done', 'next', 'report', 'clipboard', 'error', 'volume',
    'voltage', 'uptime',
    'this', 'they', 'them', 'which', 'play', 'pause', 'stop', 'lock', 'mute',
    'confirm', 'cancel', 'song',
]

# exact v4 alpha vocabulary (318 words incl. q/a/ctx and REPLACE words)
V4_ALPHA_RAW = [
    'q', 'a', 'ctx', 'population', 'offline', 'i', 'you', 'me', 'my', 'your',
    'we', 'us', 'it', 'the', 'an', 'is', 'are', 'am', 'was', 'do',
    'did', 'can', 'cannot', 'will', 'have', 'wrote', 'what', 'who', 'where', 'why',
    'how', 'more', 'that', 'there', 'here', 'and', 'or', 'no', 'yes', 'to',
    'of', 'in', 'on', 'for', 'with', 'from', 'about', 'by', 'now', 'today',
    'too', 'many', 'please', 'thanks', 'thank', 'hello', 'hi', 'not', 'bye', 'goodbye',
    'does', 'good', 'nice', 'great', 'fine', 'okay', 'happy', 'sad', 'sorry', 'tired',
    'food', 'color', 'well', 'status', 'best', 'love', 'like', 'want', 'need', 'learn',
    'know', 'think', 'feel', 'tell', 'ask', 'answer', 'question', 'help', 'work', 'make',
    'made', 'use', 'live', 'doing', 'get', 'see', 'look', 'try', 'ready', 'real',
    'country', 'king', 'screen', 'sleep', 'day', 'night', 'morning', 'born', 'remember', 'time',
    'welcome', 'name', 'old', 'drink', 'friend', 'favorite', 'something', 'funny', 'another', 'hard',
    'chat', 'music', 'blue', 'hope', 'rest', 'smaller', 'bigger', 'smart', 'meet', 'say',
    'up', 'uno', 'llm', 'arduino', 'bot', 'computer', 'robot', 'human', 'tiny', 'board',
    'code', 'flash', 'memory', 'data', 'model', 'open', 'than', 'our', 'number', 'body',
    'wifi', 'minute', 'network', 'internet', 'needs', 'speed', 'light', 'meters', 'per', 'second',
    'water', 'degrees', 'celsius', 'boiling', 'freezing', 'point', 'minutes', 'remind', 'largest', 'planet',
    'jupiter', 'star', 'sun', 'moon', 'define', 'search', 'plus', 'minus', 'times', 'divided',
    'when', 'happens', 'meaning', 'gets', 'very', 'turns', 'capital', 'france', 'paris', 'japan',
    'tokyo', 'england', 'london', 'italy', 'rome', 'world', 'latest', 'news', 'weather', 'current',
    'price', 'bitcoin', 'results', 'election', 'president', 'match', 'won', 'tech', 'pope', 'check',
    'information', 'without', 'web', 'access', 'space', 'science', 'joke', 'people', 'ice', 'fish',
    'land', 'age', 'math', 'days', 'cold', 'date', 'person', 'place', 'virus', 'thing',
    'animal', 'system', 'leader', 'study', 'really', 'later', 'right', 'kind', 'weird', 'crazy',
    'worry', 'glad', 'type', 'double', 'sure', 'maybe', 'going', 'click', 'feelings', 'everything',
    'hey', 'lot', 'language', 'because', 'so', 'much', 'awesome', 'cool', 'sick', 'again',
    'feeling', 'mind', 'heart', 'life', 'story', 'idea', 'reason', 'fact', 'truth', 'word',
    'yourself', 'understand', 'explain', 'show', 'find', 'sound', 'mean', 'simple', 'together', 'browser',
    'calculator', 'year', 'birthday', 'sky', 'week', 'ago', 'earth', 'ram', 'take', 'screenshot',
    'disk', 'update', 'move', 'dark', 'invented', 'discovered', 'painted', 'founded', 'built', 'created',
    'author', 'tallest', 'highest', 'longest', 'smallest', 'oldest', 'fastest', 'mountain', 'queen', 'far',
    'tall', 'long', 'high', 'big', 'deep', 'heavy', 'cost', 'died',
]

# 66 v4 alpha words retired to keep the 344-token / 49,920-param budget.
DROP_WORDS = {
    'big', 'cost', 'country', 'created', 'deep', 'died', 'discovered', 'far',
    'fastest', 'founded', 'heavy', 'high', 'highest', 'invented', 'language',
    'leader', 'long', 'longest', 'mountain', 'oldest', 'painted', 'people',
    'queen', 'results', 'smallest', 'age', 'another', 'boiling', 'crazy',
    'double', 'election', 'freezing', 'internet', 'land', 'match', 'meaning',
    'minute', 'yourself', 'author', 'born', 'browser', 'built', 'calculator',
    'happens', 'lot', 'move', 'screen', 'tall', 'tallest', 'tech', 'thank',
    'won', 'year', 'ago', 'because', 'dark', 'date', 'king', 'point', 'pope',
    'population', 'president', 'speed', 'study', 'type', 'wrote',
}


def build_alpha():
    v4 = [t for t in V4_ALPHA_RAW if t not in DROP_WORDS]
    # control words q/a/ctx come first, then the kept v4 words, then v5 words
    rest = [w for w in v4 if w not in CONTROL]
    alpha = CONTROL + rest + list(V5_WORDS)
    return alpha


ALPHA = build_alpha()
SPECIAL_STRINGS = PUNCT + DELIMS + [VALUE] + [s for _n, s in V5_SPECIALS]
NAME_ID = None
VALUE_ID = 3 + len(PUNCT) + len(DELIMS)                    # 13
DYN0_ID = VALUE_ID + 1                                     # 14
ALPHA_BASE = VALUE_ID + len(V5_SPECIALS) + 1 + 10          # 56
DIGIT0_ID = ALPHA_BASE - 10                                # 46
VOCAB_COUNT = ALPHA_BASE + len(ALPHA)
V5_SPECIAL_IDS = {name: VALUE_ID + 1 + i for i, (name, _s) in enumerate(V5_SPECIALS)}

assert 3 + len(PUNCT) + len(DELIMS) == VALUE_ID
assert len(V5_SPECIALS) == 32
assert len(ALPHA) == 288, len(ALPHA)
assert VOCAB_COUNT == 344, VOCAB_COUNT
assert len(SPECIAL_STRINGS) == 43, len(SPECIAL_STRINGS)
assert 3 + len(SPECIAL_STRINGS) == ALPHA_BASE - 10
assert 3 + len(set(ALPHA + SPECIAL_STRINGS + [str(d) for d in range(10)])) == 344
assert len(set(ALPHA)) == len(ALPHA)

ALPHA_INDEX = {w: i for i, w in enumerate(ALPHA)}
ALPHA_SET = set(ALPHA)

# ---------------------------------------------------------------------------
# Model-anchor whitelist, auto-generated from dataset_v5.txt
# ---------------------------------------------------------------------------
# Non-factual conversational / identity / joke / empathy prompts in the runtime
# dataset are answered by the on-chip 49,920-parameter model (it answers as
# itself and tells its own jokes) even when they contain '?' or a question-word
# prefix.  Everything here is recomputed from dataset_v5.txt on every run, so
# future chat/identity rows never need manual C++ hash edits:
#   MODEL_ANCHOR_HASHES : 16-bit normalized-prompt hashes of every chat /
#                         identity / joke / empathy prompt (no <dyn> slots).
#   MODEL_ANCHOR_EXC    : low-margin whitelist -- plain anchors (no '?', no
#                         question-word prefix) whose first-token logit margin
#                         is below ANCHOR_MARGIN (600), measured with the
#                         shipped weights through sim_uno.py.
ANCHOR_MARGIN = 600
# 36-byte stop-word bitmap (STOPB in vocab.h): question/chat filler words that
# build_query() drops before asking ?q.  Single source of truth: gen_vocab.py
# emits STOPB and uses the same set to decide whether a '?' anchor would
# produce a non-empty on-chip query (empty queries already fall back to the model).
STOP_WORDS = [
    "a", "i", "you", "me", "my", "your", "we", "us", "it", "the", "an", "is", "are", "am",
    "was", "do", "did", "can", "will", "have", "what", "who", "where", "why", "how", "more",
    "that", "there", "here", "and", "or", "no", "yes", "to", "of", "in", "on", "for", "with",
    "from", "about", "by", "now", "today", "too", "many", "please", "hello", "hi", "not",
    "does", "okay", "like", "want", "need", "know", "tell", "get", "say", "than", "our",
    "define", "when", "very", "kind", "hey", "so", "much", "explain", "show", "done", "this",
    "they", "them", "which",
]
QUESTION_WORDS = {"who", "what", "when", "where", "why", "how", "which", "explain", "define",
                  "tell", "is", "are", "can", "does", "did", "do", "will"}
_GREET = {"hello", "hi", "hey", "bye", "goodbye", "good", "thanks", "thank", "think", "nice",
          "please", "okay", "ok", "yes", "no", "maybe", "cool", "awesome", "sorry", "welcome",
          "sleep", "see", "help"}
_LIVE = ("weather", "time", "price", "news", "latest", "offline", "current", "bitcoin")
_ANCHOR_PHRASES = ("what is up", "how is it going", "everything is", "we are together",
                   "we can chat", "can we chat", "what can we chat", "find the answer",
                   "can a computer chat", "say hi")
_ANCHOR_STARTS = ("i am", "i feel", "i like", "i love", "i need", "i have", "i do not",
                  "i learn", "i worry", "that is")
_ANCHOR_VERBS = ("tell me", "say", "show me", "ask me")
_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(_ROOT, "dataset_v5.txt")
MODEL_HEADER = os.path.join(_ROOT, "uno_llm", "model_weights.h")


def _norm_tokens(body):
    """Prompt body -> tokens with punctuation split off (mirrors norm_q + map_question)."""
    return re.sub(r"([?.!,:])", r" \1 ", body).split()


def is_chat_anchor_prompt(body, answer):
    """True for non-factual conversational / identity / joke / empathy prompts."""
    b = " " + " ".join(_norm_tokens(body)) + " "
    if any(t in b for t in ("<dyn", "<noun", "<verb", "<adj")):
        return False                       # dynamic slots can never match (dyn_n == 0 gate)
    if answer.startswith("i cannot help with that."):
        return True                        # safety refusals stay on the model
    toks = b.split()
    if any(w in toks for w in _LIVE):
        return False                       # live-info prompts belong to the ?q waterfall
    if toks[0] in _GREET:
        return True
    if " you " in b or " your " in b:
        return True
    if any(b.startswith(" " + p + " ") for p in _ANCHOR_STARTS + _ANCHOR_VERBS):
        return True
    return any((" " + p + " ") in b for p in _ANCHOR_PHRASES)


def anchor_prompt_ids(body):
    """Mapped token ids after the style token, or None if a word is OOV (dyn slot)."""
    ids = []
    for t in _norm_tokens(body.lower()):
        if t in PUNCT:
            ids.append(3 + PUNCT.index(t))
        elif t in ALPHA_SET:
            ids.append(ALPHA_BASE + ALPHA_INDEX[t])
        elif t.isdigit():
            ids.extend(DIGIT0_ID + int(ch) for ch in t)
        else:
            return None
    return ids


def anchor_hash(ids):
    """16-bit djb2 over token ids (matches qtok_hash() in uno_llm.ino)."""
    h = 5381
    for t in ids:
        h = ((h << 5) + h + (t & 0xFF)) & 0xFFFF
        h = ((h << 5) + h + ((t >> 8) & 0xFF)) & 0xFFFF
    return h


def _first_token_margin(sim, prompt_text):
    """First-token top-1 minus top-2 logit margin for a rendered 'q: ... a:' prompt."""
    import sim_uno
    ids = sim_uno.encode(prompt_text)
    kv = bytearray(sim.L * sim.T * sim.kv * 2)
    x = None
    pos = 0
    for t in ids:
        x = sim.forward(t, pos, kv, x)
        pos += 1
    _bid, margin, _aid = sim.predict_with_margin(x)
    return margin


def _is_content_word(t):
    return t.isalnum() and t not in STOP_WORDS


def build_anchor_tables(dataset_path=DATASET_PATH):
    """Return (anchor_hashes, exc_hashes, stats) generated from dataset_v5.txt.

    Every non-factual conversational / identity / joke / empathy row is
    classified.  MODEL_ANCHOR_HASHES holds the rows that would otherwise reach
    the ?q branch -- '?' or a question-word prefix AND at least one content
    word (all-stop-word prompts already fall back to the model because
    build_query() is empty).  MODEL_ANCHOR_EXC holds the plain anchors (no '?',
    no question-word prefix) whose first-token margin is below ANCHOR_MARGIN;
    the other plain anchors pass the on-chip margin gate directly.
    """
    rows = []
    if not os.path.exists(dataset_path):
        return [], [], {}
    with open(dataset_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            prompt, answer = line.rsplit(" a: ", 1)
            parts = prompt.split()
            rows.append((parts[1], " ".join(parts[2:]), answer, prompt))
    whitelist, plain, n_chat = [], [], 0
    for style, body, answer, prompt in rows:
        if not is_chat_anchor_prompt(body, answer):
            continue
        ids = anchor_prompt_ids(body)
        if not ids:
            continue
        n_chat += 1
        toks = _norm_tokens(body.lower())
        if "?" not in toks and toks[0] not in QUESTION_WORDS:
            plain.append((anchor_hash(ids), prompt))
        elif any(_is_content_word(t) for t in toks):
            whitelist.append(anchor_hash(ids))
    hashes = sorted(set(whitelist))
    exc = []
    if plain and os.path.exists(MODEL_HEADER):
        import sim_uno
        sim = sim_uno.load_default(MODEL_HEADER)
        for h, prompt in plain:
            if _first_token_margin(sim, prompt + " a:") < ANCHOR_MARGIN and h not in exc:
                exc.append(h)
    stats = {"chat": n_chat, "plain": len(plain), "whitelist": len(whitelist), "exc": len(exc)}
    return hashes, sorted(exc), stats


def stop_bitmap():
    """36-byte stop-word bitmap over ALPHA order (words not in ALPHA are ignored)."""
    bits = [0] * ((len(ALPHA) + 7) // 8)
    for w in STOP_WORDS:
        assert w in ALPHA_SET, "stop word missing from ALPHA: %r" % w
        r = ALPHA_INDEX[w]
        bits[r >> 3] |= 1 << (r & 7)
    return bits


def pack_alpha(tokens):
    bits = 0
    nbits = 0
    out = bytearray()
    for w in tokens:
        for ch in w + "\0":
            code = 0 if ch == "\0" else ord(ch) - 96
            bits |= code << nbits
            nbits += 5
            while nbits >= 8:
                out.append(bits & 0xFF)
                bits >>= 8
                nbits -= 8
    if nbits:
        out.append(bits & 0xFF)
    return bytes(out)


def c_bytes(name, data, per_line=24):
    rows = []
    for i in range(0, len(data), per_line):
        rows.append("  " + ",".join(str(b) for b in data[i:i + per_line]) + ",")
    return "static const uint8_t %s[] PROGMEM = {\n%s\n};" % (name, "\n".join(rows))


def c_u16(name, vals, per_line=12):
    rows = []
    for i in range(0, len(vals), per_line):
        rows.append("  " + ",".join(str(v) for v in vals[i:i + per_line]) + ",")
    return "static const uint16_t %s[] PROGMEM = {\n%s\n};" % (name, "\n".join(rows))


def c_strings(items, per_line=8):
    chunks = ['"' + s.replace("\\", "\\\\").replace('"', '\\"') + '\\0"' for s in items]
    rows = []
    for i in range(0, len(chunks), per_line):
        rows.append("  " + " ".join(chunks[i:i + per_line]))
    return "\n".join(rows)


def main():
    packed = pack_alpha(ALPHA)
    tokens = (['<pad>', '<eos>', '<unk>'] + SPECIAL_STRINGS[:10] +
              SPECIAL_STRINGS[10:] + [str(d) for d in range(10)] + ALPHA)
    assert len(tokens) == VOCAB_COUNT, len(tokens)
    out = []
    out.append("// Auto-generated by gen_vocab.py -- UnoLM v5 %d-entry vocabulary." % VOCAB_COUNT)
    out.append("// Firmware defines VOCAB_USE_PACKED: 5-bit alpha stream + special table.")
    out.append("#ifndef VOCAB_H")
    out.append("#define VOCAB_H")
    out.append("#include <stdint.h>")
    out.append("#include <avr/pgmspace.h>")
    out.append("")
    out.append("#define VOCAB_COUNT %d" % VOCAB_COUNT)
    out.append("#define PAD_ID 0")
    out.append("#define EOS_ID 1")
    out.append("#define UNK_ID 2")
    out.append("#define VOCAB_Q_ID %d" % ALPHA_BASE)
    out.append("#define VOCAB_A_ID %d" % (ALPHA_BASE + 1))
    out.append("#define VOCAB_CTX_ID %d" % (ALPHA_BASE + 2))
    out.append("#define VOCAB_DIGIT0_ID %d" % DIGIT0_ID)
    out.append("#define VOCAB_ALPHA_BASE %d" % ALPHA_BASE)
    out.append("#define VOCAB_ALPHA_COUNT %d" % len(ALPHA))
    out.append("#define VOCAB_VALUE_ID %d" % VALUE_ID)
    for name, _s in V5_SPECIALS:
        out.append("#define VOCAB_%s_ID %d" % (name, V5_SPECIAL_IDS[name]))
    out.append("")
    for i, w in enumerate(ALPHA):
        out.append("#define VW_%s %d" % (w.upper(), ALPHA_BASE + i))
    out.append("#define VOCAB_SPECIAL_COUNT %d" % len(SPECIAL_STRINGS))
    out.append(c_bytes("VOCAB_PACKED", packed))
    out.append("#ifdef VOCAB_FW_COMPACT")
    out.append("// Firmware tok_text() maps punctuation tokens 3..7 directly (? . , : !);")
    out.append("// tokens 13..45 have dedicated handlers, so no specials table is emitted.")
    out.append("#else")
    out.append("static const char VOCAB_SPECIALS[] PROGMEM =")
    out.append(c_strings(SPECIAL_STRINGS))
    out.append(";")
    out.append("#endif")
    out.append("")
    out.append("// 36-byte stop-word bitmap (ALPHA order) used by build_query()")
    out.append(c_bytes("STOPB", stop_bitmap()))
    anchor_hashes, anchor_exc, anchor_stats = build_anchor_tables()
    out.append("// ---- auto-generated model-anchor whitelist (gen_vocab.py + dataset_v5.txt) ----")
    out.append("#define MODEL_ANCHOR_COUNT %d" % len(anchor_hashes))
    out.append(c_u16("MODEL_ANCHOR_HASHES", anchor_hashes))
    out.append("#define MODEL_ANCHOR_EXC_COUNT %d" % len(anchor_exc))
    out.append(c_u16("MODEL_ANCHOR_EXC", anchor_exc))
    out.append("")
    out.append("#ifndef VOCAB_USE_PACKED")
    out.append("static const char VOCAB_STR[] PROGMEM =")
    out.append(c_strings(tokens))
    out.append(";")
    out.append("#endif")
    out.append("")
    out.append("#endif // VOCAB_H")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "vocab.h")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote %s: %d tokens (%d alpha, %d specials), packed=%d bytes, value=%d dyn0=%d alpha_base=%d" % (
        path, VOCAB_COUNT, len(ALPHA), len(SPECIAL_STRINGS), len(packed), VALUE_ID, DYN0_ID, ALPHA_BASE))
    print("model anchor whitelist: %d hashes (%d B), low-margin exceptions: %d, chat rows classified: %s" % (
        len(anchor_hashes), 2 * len(anchor_hashes), len(anchor_exc), anchor_stats))


if __name__ == "__main__":
    main()
