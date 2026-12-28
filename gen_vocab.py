#!/usr/bin/env python3
"""Generate uno_llm/vocab.h from the canonical UnoLM word vocabulary.

Layout is derived from the token list (kept stable for the firmware):
  0..2    pad / eos / unk
  3..12   punctuation + tool tags
  13..17  q a ctx <word> offline
  18..27  digits 0-9
  then    alpha words (packed as a 5-bit letter stream), with <name> placed
          after the original 294-word block and <word>/<value> at the end.

`VOCAB_NAME_ID`, `VOCAB_WORD_ID` and `VOCAB_VALUE_ID` are emitted so the
firmware and simulators never hard-code the shifted slot ids.

Run:  python3 gen_vocab.py
"""
import os

# The original 320-token release layout (slot ids 232 / 318 / 319).
BASE_TOKENS = [
    '<pad>', '<eos>', '<unk>', '?', '.', ',', ':', '!', '[search:', '[see_screen]',
    '[pc_task:', '[hid:', ']', 'q', 'a', 'ctx', 'mem', 'offline', '0', '1',
    '2', '3', '4', '5', '6', '7', '8', '9', 'i', 'you',
    'me', 'my', 'your', 'we', 'us', 'it', 'the', 'an', 'is', 'are',
    'am', 'was', 'do', 'did', 'can', 'cannot', 'will', 'have', 'down', 'what',
    'who', 'where', 'why', 'how', 'more', 'that', 'there', 'here', 'and', 'or',
    'no', 'yes', 'to', 'of', 'in', 'on', 'for', 'with', 'from', 'about',
    'by', 'now', 'today', 'too', 'many', 'please', 'thanks', 'thank', 'hello', 'hi',
    'not', 'bye', 'goodbye', 'does', 'good', 'nice', 'great', 'fine', 'okay', 'happy',
    'sad', 'sorry', 'tired', 'food', 'color', 'well', 'status', 'best', 'love', 'like',
    'want', 'need', 'learn', 'know', 'think', 'feel', 'tell', 'ask', 'answer', 'question',
    'help', 'work', 'make', 'made', 'use', 'live', 'doing', 'get', 'see', 'look',
    'try', 'ready', 'real', 'always', 'let', 'screen', 'sleep', 'day', 'night', 'morning',
    'born', 'remember', 'time', 'welcome', 'name', 'old', 'drink', 'friend', 'favorite', 'something',
    'funny', 'another', 'hard', 'chat', 'music', 'blue', 'hope', 'rest', 'smaller', 'bigger',
    'smart', 'meet', 'say', 'up', 'uno', 'llm', 'arduino', 'bot', 'computer', 'robot',
    'human', 'tiny', 'board', 'code', 'flash', 'memory', 'data', 'model', 'open', 'than',
    'our', 'number', 'body', 'wifi', 'minute', 'network', 'internet', 'needs', 'speed', 'light',
    'meters', 'per', 'second', 'water', 'degrees', 'celsius', 'boiling', 'freezing', 'point', 'minutes',
    'remind', 'largest', 'planet', 'jupiter', 'star', 'sun', 'moon', 'define', 'search', 'plus',
    'minus', 'times', 'divided', 'when', 'happens', 'meaning', 'gets', 'very', 'turns', 'capital',
    'france', 'paris', 'japan', 'tokyo', 'england', 'london', 'italy', 'rome', 'world', 'latest',
    'news', 'weather', 'current', 'price', 'bitcoin', 'results', 'election', 'president', 'match', 'won',
    'tech', 'pope', '<name>', 'check', 'information', 'without', 'web', 'access', 'space', 'science',
    'joke', 'people', 'ice', 'fish', 'land', 'age', 'math', 'days', 'cold', 'date',
    'person', 'place', 'virus', 'thing', 'animal', 'system', 'talk', 'study', 'really', 'later',
    'right', 'kind', 'weird', 'crazy', 'worry', 'glad', 'type', 'double', 'sure', 'maybe',
    'going', 'click', 'feelings', 'everything', 'hey', 'lot', 'be', 'because', 'so', 'much',
    'awesome', 'cool', 'sick', 'again', 'feeling', 'mind', 'heart', 'life', 'story', 'idea',
    'reason', 'fact', 'truth', 'word', 'yourself', 'understand', 'explain', 'show', 'find', 'sound',
    'mean', 'simple', 'together', 'browser', 'calculator', 'year', 'birthday', 'sky', 'week', 'ago',
    'cpu', 'ram', 'take', 'screenshot', 'disk', 'update', 'move', 'dark', '<word>', '<value>',
]

# Repurpose seven never-trained tokens (0 occurrences in dataset.txt) as
# high-value question words, keeping ids/count stable for those slots.
REPLACE = {
    'mem': 'population',
    'down': 'wrote',
    'cpu': 'earth',
    'always': 'country',
    'let': 'king',
    'talk': 'leader',
    'be': 'language',
}

# New alpha words appended just before <word>/<value>.  Keep the count even
# (embedding scale nibbles are packed two per byte).  Add/remove words here
# and rerun this generator; train_export.py and sim_uno.py read vocab.h.
EXTRA_WORDS = [
    'invented', 'discovered', 'painted', 'founded', 'built', 'created',
    'author', 'tallest', 'highest', 'longest', 'smallest', 'oldest',
    'fastest', 'mountain', 'queen', 'far', 'tall', 'long', 'high', 'big',
    'deep', 'heavy', 'cost', 'died',
]


def build_tokens():
    toks = [REPLACE.get(t, t) for t in BASE_TOKENS]
    pos = toks.index('<word>')
    # Insert extras after the last regular alpha word, before the slot specials.
    toks[pos:pos] = list(EXTRA_WORDS)
    return toks


TOKENS = build_tokens()
VOCAB_COUNT = len(TOKENS)
NAME_ID = TOKENS.index('<name>')
WORD_ID = TOKENS.index('<word>')
VALUE_ID = TOKENS.index('<value>')
SPECIAL_STRINGS = ["?", ".", ",", ":", "!", "[search:", "[see_screen]",
                   "[pc_task:", "[hid:", "]", "<name>", "<word>", "<value>"]
SPECIAL_IDS = list(range(3, 13)) + [NAME_ID, WORD_ID, VALUE_ID]
ALPHA_IDS = [i for i, t in enumerate(TOKENS)
             if t.isalpha() and t.islower() and t.isascii()]
assert len(ALPHA_IDS) == VOCAB_COUNT - 26, (len(ALPHA_IDS), VOCAB_COUNT)
assert len(TOKENS) % 2 == 0, "vocab count must be even for packed scale nibbles"
assert len(set(TOKENS)) == len(TOKENS), "duplicate tokens"
assert TOKENS[:18] == ["<pad>", "<eos>", "<unk>", "?", ".", ",", ":", "!", "[search:",
                       "[see_screen]", "[pc_task:", "[hid:", "]", "q", "a", "ctx",
                       "population", "offline"]
assert TOKENS[18:28] == [str(d) for d in range(10)]
assert NAME_ID == 232 and WORD_ID >= 318


def pack_alpha(tokens):
    bits = 0
    nbits = 0
    out = bytearray()
    for i in ALPHA_IDS:
        w = tokens[i]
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


def c_strings(items, per_line=8):
    chunks = ['"' + s.replace("\\", "\\\\").replace('"', '\\"') + '\\0"' for s in items]
    rows = []
    for i in range(0, len(chunks), per_line):
        rows.append("  " + " ".join(chunks[i:i + per_line]))
    return "\n".join(rows)


def c_ids(items, per_line=13):
    rows = []
    for i in range(0, len(items), per_line):
        rows.append("  " + ",".join(str(x) for x in items[i:i + per_line]) + ",")
    return "\n".join(rows)


def main():
    packed = pack_alpha(TOKENS)
    alpha_count = len(ALPHA_IDS)
    out = []
    out.append("// Auto-generated by gen_vocab.py -- %d-entry word vocabulary." % VOCAB_COUNT)
    out.append("// Raw token list is kept for train_export.py / sim_uno.py parsers.")
    out.append("// Firmware defines VOCAB_USE_PACKED to use the 5-bit alpha table +")
    out.append("// raw special-token table, saving flash on the Uno R3.")
    out.append("#ifndef VOCAB_H")
    out.append("#define VOCAB_H")
    out.append("#include <stdint.h>")
    out.append("#include <avr/pgmspace.h>")
    out.append("")
    out.append("#define VOCAB_COUNT %d" % VOCAB_COUNT)
    out.append("#define PAD_ID 0")
    out.append("#define EOS_ID 1")
    out.append("#define UNK_ID 2")
    out.append("#define VOCAB_NAME_ID %d" % NAME_ID)
    out.append("#define VOCAB_WORD_ID %d" % WORD_ID)
    out.append("#define VOCAB_VALUE_ID %d" % VALUE_ID)
    out.append("")
    out.append("#ifdef VOCAB_USE_PACKED")
    out.append("#define VOCAB_ALPHA_COUNT %d" % alpha_count)
    out.append("#define VOCAB_SPECIAL_COUNT %d" % len(SPECIAL_STRINGS))
    out.append(c_bytes("VOCAB_PACKED", packed))
    out.append("static const uint16_t VOCAB_SPECIAL_IDS[] PROGMEM = {")
    out.append(c_ids(SPECIAL_IDS))
    out.append("};")
    out.append("static const char VOCAB_SPECIALS[] PROGMEM =")
    out.append(c_strings(SPECIAL_STRINGS))
    out.append(";")
    out.append("")
    out.append("#else")
    out.append("static const char VOCAB_STR[] PROGMEM =")
    out.append(c_strings(TOKENS))
    out.append(";")
    out.append("#endif // VOCAB_USE_PACKED")
    out.append("")
    out.append("#endif // VOCAB_H")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "vocab.h")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote %s: %d tokens (%d alpha, %d specials), packed=%d bytes, name=%d word=%d value=%d" % (
        path, VOCAB_COUNT, alpha_count, len(SPECIAL_STRINGS), len(packed), NAME_ID, WORD_ID, VALUE_ID))


if __name__ == "__main__":
    main()
