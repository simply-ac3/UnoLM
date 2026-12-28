#!/usr/bin/env python3
"""Generate uno_llm/vocab.h from the canonical 320-token vocabulary.

Layout (fixed, firmware relies on these ID ranges):
  0..2    special ids (never emitted; pad/eos/unk)
  3..12   punctuation + tool tags
  13..17  q a ctx mem offline
  18..27  digits 0-9
  28..231 204 alpha words
  232     <name>
  233..317 85 alpha words
  318     <word>
  319     <value>

Firmware packs the 294 alpha words as a 5-bit letter stream (1..26 = a..z,
0 = terminator) and keeps only the 13 special strings in VOCAB_SPECIALS.
Run:  python3 gen_vocab.py
"""
import os

TOKENS = [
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

SPECIAL_STRINGS = ["?", ".", ",", ":", "!", "[search:", "[see_screen]",
                   "[pc_task:", "[hid:", "]", "<name>", "<word>", "<value>"]
SPECIAL_IDS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 232, 318, 319]


def alpha_ids():
    return list(range(13, 18)) + list(range(28, 232)) + list(range(233, 318))


def pack_alpha(tokens):
    bits = 0
    nbits = 0
    out = bytearray()
    for i in alpha_ids():
        w = tokens[i]
        assert w.isalpha() and w.islower() and w.isascii(), w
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
    chunks = ['"?"' if False else '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '\\0"' for s in items]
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
    assert len(TOKENS) == 320
    assert len(set(TOKENS)) == 320, "duplicate tokens"
    assert TOKENS[:18] == ["<pad>", "<eos>", "<unk>", "?", ".", ",", ":", "!", "[search:",
                            "[see_screen]", "[pc_task:", "[hid:", "]", "q", "a", "ctx", "mem", "offline"]
    assert TOKENS[18:28] == [str(d) for d in range(10)]
    assert TOKENS[232] == "<name>" and TOKENS[318] == "<word>" and TOKENS[319] == "<value>"
    assert len(alpha_ids()) == 294
    packed = pack_alpha(TOKENS)
    out = []
    out.append("// Auto-generated by gen_vocab.py -- 320-entry word vocabulary.")
    out.append("// Raw token list is kept for train_export.py / sim_uno.py parsers.")
    out.append("// Firmware defines VOCAB_USE_PACKED to use the 5-bit alpha table +")
    out.append("// raw special-token table, saving ~650 bytes of PROGMEM.")
    out.append("#ifndef VOCAB_H")
    out.append("#define VOCAB_H")
    out.append("#include <stdint.h>")
    out.append("#include <avr/pgmspace.h>")
    out.append("#define VOCAB_COUNT 320")
    out.append("#define PAD_ID 0")
    out.append("#define EOS_ID 1")
    out.append("#define UNK_ID 2")
    out.append("")
    out.append("#ifdef VOCAB_USE_PACKED")
    out.append("#define VOCAB_ALPHA_COUNT 294")
    out.append("#define VOCAB_SPECIAL_COUNT 13")
    out.append(c_bytes("VOCAB_PACKED", packed))
    out.append("static const uint16_t VOCAB_SPECIAL_IDS[] PROGMEM = {")
    out.append(c_ids(SPECIAL_IDS))
    out.append("};")
    out.append("static const char VOCAB_SPECIALS[] PROGMEM =")
    out.append(c_strings(SPECIAL_STRINGS, 5))
    out.append(";")
    out.append("")
    out.append("#else")
    out.append("static const char VOCAB_STR[] PROGMEM =")
    out.append(c_strings(TOKENS, 8))
    out.append(";")
    out.append("#endif // VOCAB_USE_PACKED")
    out.append("")
    out.append("#endif // VOCAB_H")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "vocab.h")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", path, "packed bytes", len(packed), "total bits", sum(5 * (len(TOKENS[i]) + 1) for i in alpha_ids()))


if __name__ == "__main__":
    main()
