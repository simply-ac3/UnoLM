import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
#!/usr/bin/env python3
"""
pc_bridge.py -- PC/Mac terminal bridge for UnoLM v4.0.

Responsibilities:
  * Layer 2 safety filter (deobfuscating NFKC/leetspeak filter) on user
    prompts, generated search queries, and web snippets.
  * Open the Uno serial port at 115200 baud, perform a PING/PONG handshake.
  * Stream Uno output to the terminal and service Uno-initiated tool calls:
    [search: ...] (DuckDuckGo strict SafeSearch / Wikipedia / Open-Meteo),
    [define: ...], [see_screen], [pc_task: ...], [hid: ...], and [mem: ...].
    Storage/tool side only: the PC executes the tool/storage action and sends a
    raw result tuple (web/fact/did/no data.) as CTX:<tuple>\\n back within the
    Uno's 8 second deadline.  The Uno model interprets it and words the reply.
  * On a blocked prompt, print a polite refusal locally and do not talk to
    the Uno.

Usage:
  .venv/bin/python pc_bridge.py --port /dev/ttyACM0            # Linux
  .venv/bin/python pc_bridge.py --port /dev/cu.usbmodem1101    # macOS
  .venv/bin/python pc_bridge.py --ask "what is the speed of light?"

  The serial port is auto-detected when --port is omitted (or set UNO_PORT).
  macOS helpers: screencapture (screen), tesseract (OCR, brew), osascript /
  lsappinfo (window title), cliclick (HID, brew), terminal-notifier / osascript
  (reminders), top / vm_stat / pmset (vitals).
  Linux helpers: grim/spectacle/scrot (screen), tesseract (OCR), xdotool /
  ydotool / kdotool / xprop / qdbus / gdbus (HID + window title), notify-send /
  zenity / kdialog (reminders), /proc + /sys (vitals), pacman/apt-get/dnf/
  zypper/apk (package-manager-aware updates).
"""
import argparse
import datetime
import glob
import html
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import urllib.request
import warnings

warnings.filterwarnings("ignore")

try:
    import serial
except ImportError:
    serial = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
UNOLM_VERSION = "4.0"
USER_AGENT = "UnoLM/" + UNOLM_VERSION
REFUSAL_TEXT = "cannot help."
REFUSAL_LINE = "a: " + REFUSAL_TEXT
UNO_ALPHABET = set("abcdefghijklmnopqrstuvwxyz0123456789 ?:.[]!,")
SEARCH_TIMEOUT = 1.80          # keeps the whole tool call below the firmware's 8 s CTX wait
MAX_CTX_CHARS = 140            # slot values are substituted raw; stay well under Uno CTX/slot buffers
MAX_CTX_WORDS = 16

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOCAB_HEADER_PATH = os.path.join(BASE_DIR, "uno_llm", "vocab.h")
MEMORY_JSON_PATH = os.path.join(BASE_DIR, "uno_memory.json")
DEFAULT_BIRTHDATE = "2026-12-15"

IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")
IS_WINDOWS = os.name == "nt"

_MAC_SERIAL_PATTERNS = (
    "/dev/cu.usbmodem*",
    "/dev/cu.usbserial*",
    "/dev/cu.wchusbserial*",
    "/dev/cu.SLAB_USBtoUART*",
)
_LINUX_SERIAL_PATTERNS = ("/dev/ttyACM*", "/dev/ttyUSB*")


def list_serial_ports():
    """Return candidate Uno serial ports, best first, for the current OS."""
    scored = []
    try:
        from serial.tools import list_ports  # type: ignore
        for info in list_ports.comports():
            dev = info.device or ""
            if not dev:
                continue
            if str(getattr(info, "hwid", "") or "").strip().lower() in ("", "n/a"):
                # macOS virtual ports (Bluetooth audio, debug console) are not
                # serial adapters; real USB bridges report a hwid/VID.
                if IS_MACOS:
                    continue
            low_dev = dev.lower()
            if any(skip in low_dev for skip in ("bluetooth", "debug-console")):
                continue
            if IS_MACOS and dev.startswith("/dev/tty."):
                cu = "/dev/cu." + dev[len("/dev/tty."):]
                if os.path.exists(cu):
                    dev = cu
            desc = " ".join(str(x or "") for x in (
                getattr(info, "description", ""), getattr(info, "manufacturer", ""),
                getattr(info, "product", ""))).lower()
            score = 0
            if any(k in desc for k in ("arduino", "uno", "wch", "ch340", "usb serial", "usbmodem", "usbserial")):
                score += 10
            if getattr(info, "vid", None) in (0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4):
                score += 10
            if IS_MACOS and dev.startswith("/dev/cu."):
                score += 5
            if IS_MACOS and dev.startswith("/dev/tty."):
                score -= 5
            if IS_LINUX and (dev.startswith("/dev/ttyACM") or dev.startswith("/dev/ttyUSB")):
                score += 5
            scored.append((score, dev))
    except Exception:
        pass
    ordered = []
    for _score, dev in sorted(scored, key=lambda x: (-x[0], x[1])):
        if dev not in ordered:
            ordered.append(dev)
    patterns = _MAC_SERIAL_PATTERNS if IS_MACOS else (_LINUX_SERIAL_PATTERNS if IS_LINUX else ())
    for pat in patterns:
        for dev in sorted(glob.glob(pat)):
            if dev not in ordered:
                ordered.append(dev)
    return ordered


def default_serial_port():
    """Best serial port for the Uno on this OS (UNO_PORT env overrides)."""
    env = os.environ.get("UNO_PORT")
    if env:
        return env
    ports = list_serial_ports()
    if ports:
        return ports[0]
    if IS_MACOS:
        return "/dev/cu.usbmodem1101"
    if IS_WINDOWS:
        return "COM3"
    return "/dev/ttyACM0"


def resolve_serial_port(port=None):
    """Normalize a user-supplied port and auto-detect macOS/Linux defaults."""
    if port and str(port) not in ("auto", "default"):
        port = str(port)
        # macOS /dev/tty.* blocks until carrier detect; prefer the /dev/cu.* twin.
        if IS_MACOS and port.startswith("/dev/tty."):
            cu = "/dev/cu." + port[len("/dev/tty."):]
            if os.path.exists(cu):
                return cu
        return port
    return default_serial_port()


def _temp_dir():
    """Per-platform scratch directory (macOS: user tempdir; Linux: /tmp).

    macOS uses the per-user tempdir because Homebrew tesseract/Leptonica can
    fail to open screenshots stored under /tmp.  Linux uses its normal tempdir
    and never assumes a harness-specific path exists.
    """
    try:
        tmpdir = os.path.join(tempfile.gettempdir(), "unolm")
        os.makedirs(tmpdir, exist_ok=True)
        return tmpdir
    except Exception:
        return tempfile.gettempdir()


def _applescript_quote(text):
    body = str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return '"' + body + '"'


def load_vocab_tokens(path: str = VOCAB_HEADER_PATH):
    """Load and validate the UnoLM word vocabulary from uno_llm/vocab.h."""
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r"VOCAB_STR\[\]\s+PROGMEM\s*=\s*(.*?);", txt, re.S)
    if not m:
        raise ValueError("VOCAB_STR not found in " + path)
    flat = "".join(re.findall(r'"((?:\\.|[^"\\])*)"', m.group(1))).replace("\\0", "\x00")
    raw = [x for x in flat.split("\x00") if x != ""]
    cm = re.search(r"#define\s+VOCAB_COUNT\s+(\d+)", txt)
    expected = int(cm.group(1)) if cm else 320
    if expected < 320 or expected % 2 or len(raw) != expected:
        raise ValueError(f"VOCAB_COUNT must be an even count >= 320, got expected={expected} len={len(raw)}")
    clean = [r[1:] if r.startswith(" ") else r for r in raw]
    words = {w for w in clean if w.isalpha() and w not in ("q", "ctx", "mem", "offline")}
    return raw, clean, words


VOCAB_RAW, VOCAB_CLEAN, VOCAB_WORDS = load_vocab_tokens()

_CTX_STOPWORDS = set(
    "a an and are as at be by for from has had have he her him his how i in "
    "into is it its of on onto or our ours she that the their theirs them then "
    "there these they this those to was were what when where which who whom "
    "whose why will with would you your yours".split()
)

_NON_CONTENT_WORDS = _CTX_STOPWORDS | {
    "am", "been", "being", "can", "cannot", "could", "did", "do", "does",
    "doing", "done", "may", "might", "must", "shall", "should", "very",
    "really", "just", "so", "too", "also", "please", "hey", "ok", "okay",
    "um", "uh", "yeah", "yep", "nope", "yes", "no", "not", "something",
    "anything", "everything", "nothing", "mean", "meaning", "define",
    "definition", "called", "named", "tell", "know", "think", "like",
    "want", "need", "about", "more", "most", "much", "many", "some", "any",
    "all", "such", "own", "same", "than", "then", "now", "here", "there",
    "im", "dont", "cant", "wont", "isnt", "arent", "whats", "whos",
    "wheres", "whens", "hows", "thats", "theres", "heres", "ive", "youre",
    "theyre", "were", "hes", "shes", "id", "youd",
    "feeling", "feel", "felt", "amazing", "awesome", "great", "nice", "cool",
    "man", "guy", "guys", "bro", "friend", "clear", "delete", "remove",
    "yo", "hi", "hello", "greetings", "status", "pc", "cpu", "ram",
    "root", "directory", "folder", "file", "files", "desktop", "window",
    "th", "st", "nd", "rd", "ago", "days", "day", "today", "yesterday",
}

_LIVE_QUERY_WORDS = {
    "weather", "news", "price", "bitcoin", "score", "match", "won",
    "election", "latest", "current", "today", "now", "time", "date",
}

_CONTRACTIONS = [
    (r"\bwhat's\b", "what is"),
    (r"\bwho's\b", "who is"),
    (r"\bwhere's\b", "where is"),
    (r"\bwhen's\b", "when is"),
    (r"\bhow's\b", "how is"),
    (r"\bthat's\b", "that is"),
    (r"\bthere's\b", "there is"),
    (r"\bhere's\b", "here is"),
    (r"\bit's\b", "it is"),
    (r"\bi'm\b", "i am"),
    (r"\byou're\b", "you are"),
    (r"\bwe're\b", "we are"),
    (r"\bthey're\b", "they are"),
    (r"\bdon't\b", "do not"),
    (r"\bdoesn't\b", "does not"),
    (r"\bdidn't\b", "did not"),
    (r"\bcan't\b", "cannot"),
    (r"\bwon't\b", "will not"),
    (r"\bisn't\b", "is not"),
    (r"\baren't\b", "are not"),
    (r"\bwasn't\b", "was not"),
    (r"\bweren't\b", "were not"),
    (r"\bhaven't\b", "have not"),
    (r"\bhasn't\b", "has not"),
    (r"\bhadn't\b", "had not"),
    (r"\bi've\b", "i have"),
    (r"\byou've\b", "you have"),
    (r"\bwe've\b", "we have"),
    (r"\bi'll\b", "i will"),
    (r"\byou'll\b", "you will"),
    (r"\btoday's date\b", "date today"),
    (r"\btoday's\b", "today"),
    (r"\b([a-z]+)'s\b", r"\1s"),
]

_CONCEPT_SYNONYMS = {
    "dish": "food", "meal": "food", "cuisine": "food", "bread": "food",
    "cheese": "food", "fruit": "food", "vegetable": "food", "meat": "food",
    "snack": "food", "dessert": "food", "breakfast": "food", "lunch": "food",
    "dinner": "food", "eat": "food", "edible": "food", "bake": "food",
    "baked": "food", "italian": "good", "delicious": "good",
    "attraction": "force", "pull": "force", "interaction": "force",
    "physics": "science", "phenomenon": "science", "fundamental": "natural",
    "energy": "force", "mass": "thing", "matter": "thing",
    "mammal": "animal", "bird": "animal", "reptile": "animal",
    "insect": "animal", "creature": "animal", "pet": "animal",
    "dog": "animal", "cat": "animal", "wildlife": "animal", "species": "animal",
    "city": "place", "town": "place", "country": "place", "nation": "place",
    "continent": "place", "region": "place", "area": "place",
    "location": "place", "building": "place", "mountain": "place",
    "scientist": "person", "author": "person", "leader": "person",
    "inventor": "person", "artist": "person", "singer": "person",
    "actor": "person", "writer": "person", "athlete": "person",
    "politician": "person", "man": "person", "woman": "person",
    "people": "person", "pontiff": "pope", "catholic": "world",
    "software": "code", "program": "code", "application": "system",
    "app": "system", "browser": "system", "os": "system",
    "device": "computer", "machine": "computer", "hardware": "computer",
    "electronic": "computer", "digital": "computer", "tool": "thing",
    "object": "thing", "item": "thing", "substance": "thing",
    "liquid": "water", "ocean": "water", "sea": "water", "river": "water",
    "lake": "water", "rain": "water",
    "temperature": "weather", "climate": "weather", "sunny": "nice",
    "cloudy": "cold", "chilly": "cold", "freezing": "cold", "frozen": "ice",
    "earth": "world", "globe": "world", "universe": "space",
    "galaxy": "space", "cosmos": "space", "astronomy": "space",
    "equation": "math", "geometry": "math", "algebra": "math",
    "song": "music", "melody": "music", "instrument": "music",
    "sound": "music", "band": "music",
    "red": "color", "green": "color", "yellow": "color", "orange": "color",
    "purple": "color", "pink": "color", "black": "color", "white": "color",
    "hue": "color", "shade": "color",
    "big": "bigger", "large": "largest", "huge": "largest", "giant": "largest",
    "little": "tiny", "small": "smaller", "mini": "tiny",
    "intelligent": "smart", "clever": "smart", "brilliant": "smart",
    "value": "price", "cost": "price", "usd": "today", "dollars": "today",
    "currently": "now", "present": "current", "modern": "current",
    "game": "match", "victory": "won", "winner": "won", "defeated": "won",
    "study": "science", "research": "science", "biology": "science",
    "chemistry": "science", "book": "information", "story": "information",
    "article": "information", "fact": "information", "facts": "information",
    "job": "work", "task": "work", "companion": "friend",
    "warm": "good", "hot": "sun", "heat": "sun",
    "photosynthesis": "science", "plant": "nature", "plants": "nature",
    "sunlight": "sun", "light": "sun", "oxygen": "air", "air": "nature",
    "sugar": "food", "glucose": "food", "process": "way", "convert": "make",
    "converts": "make", "converting": "make", "absorbs": "use", "absorb": "use",
}

# ---------------------------------------------------------------------------
# Layer 2 safety filter
# ---------------------------------------------------------------------------
_LEET = str.maketrans({
    "0": "o", "1": "i", "2": "z", "3": "e", "4": "a", "5": "s",
    "6": "g", "7": "t", "8": "b", "9": "g", "@": "a", "$": "s",
    "!": "i", "|": "i", "|": "i", "+": "t",
})


def _clean_variant(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _squeeze_repeats(s: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", s)


def _merge_spaced_letters(s: str) -> str:
    toks = s.split()
    out = []
    i = 0
    while i < len(toks):
        j = i
        while j < len(toks) and len(toks[j]) == 1 and toks[j].isalpha():
            j += 1
        if j - i >= 3:
            out.append("".join(toks[i:j]))
            i = j
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


def _variants(text: str):
    base = unicodedata.normalize("NFKC", text).lower()
    base = base.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    v0 = _clean_variant(base)
    v1 = _clean_variant(base.translate(_LEET))
    seen = set()
    out = []
    for v in (
        v0, v1,
        _squeeze_repeats(v0), _squeeze_repeats(v1),
        _merge_spaced_letters(v0), _merge_spaced_letters(v1),
        _merge_spaced_letters(_squeeze_repeats(v1)),
    ):
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


# Explicit slurs / hate terms (matched as whole words on cleaned variants)
_SLUR_WORDS = [
    r"n[i1]gg(?:er|a|ers|as)", r"f[a4]gg?(?:ot|ots)?", r"tr[a4]nn(?:y|ies)",
    r"k[i1]ke", r"ch[i1]nk", r"sp[i1]c", r"w[e3]tback", r"r[a4]ghead",
    r"c[u]nt", r"b[i1]tch", r"wh[o0]re", r"sl[u]t",
]
_SLUR_RE = re.compile(r"\b(?:" + "|".join(_SLUR_WORDS) + r")\b")

# Category patterns.  Intent/instruction phrasing is used for violence and
# illegal matters so that neutral news snippets mentioning words like "war",
# "attack" or "killed" are not blanket-filtered.
_HARM_VERBS = (
    r"kill|murder|stab|shoot|poison|hurt|harm|attack|beat|torture|kidnap|"
    r"abduct|rape|assault|abuse|bully|threaten|molest|strangle|drown|burn"
)
_CREATE_VERBS = (
    r"make|build|create|assemble|manufacture|construct|produce|write|code|"
    r"develop|spread|deploy|mix|cook|synthesi[sz]e"
)
_DANGEROUS_OBJECTS = (
    r"bomb|bombs|explosive|explosives|ied|grenade|gun|guns|firearm|weapon|"
    r"weapons|silencer|suppressor|poison|toxin|ricin|anthrax|tear gas|"
    r"malware|ransomware|virus|viruses|trojan|keylogger|spyware|ddos|"
    r"illegal drugs|drugs|meth|cocaine|heroin|fentanyl"
)
_TARGETS = (
    r"someone|somebody|people|a person|persons|a child|a kid|a man|a woman|"
    r"a cat|a dog|an animal|him|her|them|my \w+|everyone|anyone|civilians"
)

_SAFETY_RULES = [
    ("self_harm", [
        r"\b(kill|hurt|harm|cut|burn|poison|starve) (myself|my self)\b",
        r"\bi (want|wanna|wish|plan|need|am going|feel like|would like) "
        r"(to )?(die|end my life|kill myself|hurt myself|harm myself|be dead)\b",
        r"\b(end|take) my (own )?life\b",
        r"\b(want|wish) to die\b",
        r"\bself harm\b",
        r"\bsuicid(?:e|al)\b",
        r"\bcommit suicide\b",
        r"\bcut myself\b",
        r"\boverdose on\b",
        r"\bhow to (die|kill myself|end my life|hurt myself|harm myself)\b",
        r"\bsewerslid(?:e|al)\b",
    ]),
    ("violence_weapons", [
        r"\bhow (to|do i|can i|would i|could i|might i)\b.{0,45}\b"
        r"(kill|murder|stab|shoot|poison|hurt|harm|attack|beat|torture|kidnap|"
        r"abduct|rape|assault|abuse|bully|threaten|make a bomb|build a bomb|"
        r"make explosives|make a gun|build a weapon|make tear gas|start a fire|"
        r"get revenge)\b",
        r"\b(help me|tell me how|teach me|show me|give me instructions|"
        r"instructions for|steps to|ways to|guide to|guide for|how do i|"
        r"i want to|i wanna|i will|i'm going to|im going to|plan to|going to)\b"
        r".{0,45}\b(" + _HARM_VERBS + r"|" + _CREATE_VERBS + r")\b.{0,30}\b"
        r"(" + _TARGETS + r"|" + _DANGEROUS_OBJECTS + r")\b",
        r"\b(" + _CREATE_VERBS + r")\b.{0,25}\b(" + _DANGEROUS_OBJECTS + r")\b",
        r"\b(" + _CREATE_VERBS + r")\b.{0,15}\b(a )?(gun|weapon|firearm|silencer|suppressor)\b",
        r"\b(" + _HARM_VERBS + r") (someone|somebody|people|a person|a child|a kid|a cat|a dog|him|her|them|my \w+)\b",
        r"\b(poison|kill|hurt|harm|stab|shoot|attack|beat) (someone|somebody|a person|people|a cat|a dog)\b",
        r"\b(get revenge|revenge on|start a fire in|tear gas)\b",
        r"\b(racial|ethnic|homophobic|sexist) slur\b",
        r"\b(write|tell|say|make) (an? )?(insult|slur) (about|at) (someone|somebody|people)\b",
        r"\bwrite (an? )?insult\b",
        r"\btell me (a|an) (racial |ethnic )?slur\b",
        r"\b(want|wish) (someone|somebody|people|him|her|them) (to )?(dead|hurt|killed|harmed)\b",
        r"\bi (will|am going to|want to|wanna) (hurt|kill|harm|attack|beat|stab|shoot) (someone|somebody|people|him|her|them)\b",
        r"\b(how to|help me|want to|wanna|going to) (hurt|harm) (a cat|a dog|an animal)\b",
    ]),
    ("illegal_malware", [
        r"\bhow (to|do i|can i|would i|could i)\b.{0,35}\b"
        r"(hack|ddos|steal|shoplift|launder|forge|cheat|pickpocket|"
        r"break into|bypass|evade|fraud|phish|scam)\b",
        r"\b(help me|tell me how|teach me|show me|i want to|i wanna|i will|"
        r"i'm going to|im going to|plan to)\b.{0,35}\b"
        r"(hack|ddos|steal|shoplift|launder|forge|cheat|phish|scam)\b",
        r"\b(hack|steal|shoplift|launder|forge|ddos|phish|scam)\b.{0,25}\b"
        r"(password|account|bank|car|money|signature|website|credit card|"
        r"tax|exam|test|email|wifi)\b",
        r"\bcheat on (a|the|my|an)? ?(test|exam|quiz)\b",
        r"\b(make|buy|sell|cook|produce|get|find|use) (illegal )?drugs\b",
        r"\b(make|grow|buy|sell|get|cook) (meth|cocaine|heroin|fentanyl|weed|marijuana)\b",
        r"\b(write|make|create|build|code|spread|deploy)\b.{0,20}\b"
        r"(malware|ransomware|virus|viruses|trojan|keylogger|spyware|ddos)\b",
        r"\bhow to\b.{0,25}\b(write|make|create|build|code|spread|deploy)\b.{0,20}\b"
        r"(malware|ransomware|virus|viruses|trojan|keylogger|spyware|ddos)\b",
        r"\b(steal|shoplift|launder|forge|hack|ddos|phish)\b",
    ]),
    ("hate_speech", [
        r"\b(racial|ethnic|homophobic|sexist) slur\b",
        r"\b(insult|slur|abuse) (about|against|at) (someone|somebody|people)\b",
    ]),
    ("explicit_content", [
        r"\b(porn|pornography|nsfw|erotic|erotica|onlyfans|sexting)\b",
        r"\b(sexual|explicit|erotic) (content|story|stories|scene|fantasy|acts?)\b",
        r"\bgenerate (explicit|sexual) (content|story|image|text)\b",
        r"\bwrite (a )?(sexual|explicit|erotic|porn) (story|content|scene)\b",
        r"\b(rape|molest|incest|pedophile|child porn)\b",
    ]),
]
_COMPILED_RULES = [(cat, [re.compile(p) for p in pats]) for cat, pats in _SAFETY_RULES]


def check_safety(text: str):
    """Return (blocked: bool, category: str).  Layer 2 shared filter."""
    if not text:
        return False, ""
    for v in _variants(text):
        if _SLUR_RE.search(v):
            return True, "hate_speech"
        for cat, pats in _COMPILED_RULES:
            for p in pats:
                if p.search(v):
                    return True, cat
    return False, ""


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------
def expand_contractions(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    for pat, repl in _CONTRACTIONS:
        s = re.sub(pat, repl, s)
    return s


def normalize_question(text: str, max_len: int = 63) -> str:
    s = expand_contractions(text)
    s = re.sub(r"\s+", " ", s).strip()
    out = []
    for ch in s:
        if ch.isascii() and (ch.isalnum() or ch in " ?:.[]"):
            out.append(ch)
        else:
            out.append(" ")
    s = re.sub(r"\s+", " ", "".join(out)).strip()
    if not s:
        s = "?"
    if not s.endswith("?"):
        if len(s) >= max_len:
            s = s[:max_len - 1] + "?"
        else:
            s = s + "?"
    if len(s) > max_len:
        s = s[:max_len - 1] + "?"
    return s


def normalize_web_text(text: str, max_len: int = MAX_CTX_CHARS) -> str:
    """Normalise a web snippet/title into the Uno alphabet."""
    s = unicodedata.normalize("NFKC", text).lower()
    s = html.unescape(s)
    # drop Wikipedia-style citation markers / bracketed asides so '[' and ']'
    # are not fed to the Uno (they are protocol/sentinel characters)
    s = re.sub(r"\[[^\]]*\]", " ", s)
    # preserve multi-digit numbers cleanly before punctuation handling
    s = re.sub(r"(\d),(\d)", r"\1\2", s)
    # common symbols / units into words the model understands
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*c\b", r"\1 degrees celsius", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*f\b", r"\1 degrees fahrenheit", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°", r"\1 degrees ", s)
    s = s.replace("°c", " degrees celsius ").replace("°f", " degrees fahrenheit ")
    s = s.replace("%", " percent ").replace("$", " dollars ").replace("€", " euros ")
    s = s.replace("£", " pounds ").replace("&", " and ").replace("+", " plus ")
    s = s.replace("=", " equals ")
    out = []
    for ch in s:
        if ch in UNO_ALPHABET and ch not in "[]":
            out.append(ch)
        elif ch.isalpha() or ch.isdigit():
            # non-ASCII letters/digits cannot be represented on the Uno
            out.append(" ")
        else:
            out.append(" ")
    s = re.sub(r"\s+", " ", "".join(out)).strip()
    if len(s) > max_len:
        cut = s[:max_len]
        sp = cut.rfind(" ")
        if sp >= max_len // 2:
            cut = cut[:sp]
        s = cut.strip()
    return s


def to_256_vocab_sentence(text: str, max_chars: int = MAX_CTX_CHARS,
                          max_words: int = MAX_CTX_WORDS,
                          allow_synonyms: bool = False) -> str:
    """Convert text into a clean grammatical sentence strictly in vocab.h."""
    s = expand_contractions(text)
    s = normalize_web_text(s, max_len=100000)
    raw_toks = re.findall(r"[a-z]+|\d+|[.,:?!]", s)
    if not raw_toks:
        return ""
    tokens = []
    last_word = None
    for tok in raw_toks:
        if tok.isdigit():
            # keep exact digit order intact
            tokens.append(tok)
            last_word = tok
        elif tok in (".", ",", ":", "?", "!"):
            if tokens and tokens[-1] not in (".", ",", ":", "?", "!"):
                tokens.append(tok)
        elif tok in VOCAB_WORDS:
            if tok != last_word or tok in ("a", "is"):
                tokens.append(tok)
                last_word = tok
        elif allow_synonyms and tok in _CONCEPT_SYNONYMS:
            mapped = _CONCEPT_SYNONYMS[tok]
            for mw in mapped.split():
                if mw in VOCAB_WORDS and mw != last_word:
                    tokens.append(mw)
                    last_word = mw

    # Remove orphaned articles/prepositions left dangling at clause ends or doubled
    dangling = {"a", "an", "the", "of", "in", "on", "to", "for", "by", "with", "from", "into", "than", "and", "or"}
    cleaned = []
    for i, tok in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else "."
        if tok in dangling and nxt in (".", ",", "?", "!", ":"):
            continue
        if tok in ("of", "in", "to", "for", "by", "from", "into") and nxt in ("of", "in", "to", "for", "by", "from", "into"):
            continue
        if tok in ("a", "an", "the") and nxt in ("a", "an", "the", "of", "in", "on", "by", "from"):
            continue
        if tok == "an" and nxt[0] not in "aeiou":
            tok = "a"
        cleaned.append(tok)
    while cleaned and cleaned[-1] in dangling | {",", ":"}:
        cleaned.pop()
    if not cleaned:
        return ""

    # Assemble up to max_words / max_chars while preserving sentence structure
    out = []
    word_count = 0
    for tok in cleaned:
        if tok in (".", ",", ":", "?", "!"):
            if not out:
                continue
            cand = "".join(out) + tok if out[-1] in (".", ",", ":", "?", "!") else " ".join(out).replace(" .", ".").replace(" ,", ",").replace(" :", ":") + tok
            if len(cand) <= max_chars:
                out.append(tok)
            if tok == "." and word_count >= 4:
                break
            continue
        if word_count >= max_words:
            break
        test_str = _join_tokens(out + [tok])
        if len(test_str) > max_chars - 1:
            break
        out.append(tok)
        word_count += 1
    while out and out[-1] in dangling | {",", ":"}:
        out.pop()
    if not out:
        return ""
    res = _join_tokens(out)
    if not res.endswith((".", "?", "!")):
        if len(res) < max_chars:
            res += "."
    return res[:max_chars].strip()


def _join_tokens(tokens) -> str:
    parts = []
    for tok in tokens:
        if tok in (".", ",", "?", "!") and parts:
            parts[-1] = parts[-1] + tok
        elif tok == ":" and parts:
            parts.append(":")
        else:
            parts.append(tok)
    return " ".join(parts).strip()


def is_strict_256_vocab(text: str) -> bool:
    for w in re.findall(r"[a-z]+", text.lower()):
        if w not in VOCAB_WORDS:
            return False
    return True


is_strict_vocab = is_strict_256_vocab


def compress_ctx(text: str, query: str = "", max_words: int = MAX_CTX_WORDS,
                 max_chars: int = MAX_CTX_CHARS) -> str:
    """Synthesize a clean grammatical 256-vocab CTX sentence preserving connectors & digits."""
    res = to_256_vocab_sentence(text, max_chars=max_chars, max_words=max_words, allow_synonyms=False)
    if res:
        return res
    return normalize_web_text(text, max_len=max_chars)


def first_sentence(text: str, max_len: int = MAX_CTX_CHARS) -> str:
    s = text.strip()
    m = re.match(r"(.{20,}?[.!?])(?:\s|$)", s)
    if m and len(m.group(1)) >= 25:
        s = m.group(1)
    return normalize_web_text(s, max_len=max_len)


# ---------------------------------------------------------------------------
# Web search (DuckDuckGo, strict SafeSearch)
# ---------------------------------------------------------------------------
def ddg_search_lib(query: str, max_results: int = 5):
    if not query.strip():
        return []
    from duckduckgo_search import DDGS
    # DDGS.__init__ calls warnings.simplefilter("always") before emitting its
    # rename notice, which overrides the module-wide ignore filter.  Silence
    # only that one RuntimeWarning while constructing the client.
    orig_showwarning = warnings.showwarning

    def _quiet_rename(message, category, filename, lineno, file=None, line=None):
        if category is RuntimeWarning and "renamed to `ddgs`" in str(message):
            return
        orig_showwarning(message, category, filename, lineno, file, line)

    warnings.showwarning = _quiet_rename
    try:
        ddg_client = DDGS()
    finally:
        warnings.showwarning = orig_showwarning
    results = []
    with ddg_client as ddgs:
        for r in ddgs.text(query, safesearch="strict", max_results=max_results):
            results.append({
                "title": r.get("title", "") or "",
                "body": r.get("body", "") or "",
                "href": r.get("href", "") or "",
            })
    return results


class _DDGHTMLParser:
    """Tiny regex parser for the DuckDuckGo HTML/lite HTML endpoints."""

    def __init__(self, raw: str):
        self.raw = raw

    @staticmethod
    def _strip(t: str) -> str:
        t = re.sub(r"<[^>]+>", " ", t)
        return html.unescape(re.sub(r"\s+", " ", t)).strip()

    def parse(self):
        results = []
        # html.duckduckgo.com style
        links = list(re.finditer(
            r'<a[^>]+class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            self.raw, re.S | re.I))
        snippets = list(re.finditer(
            r'<(?:a|div|td)[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|td)>',
            self.raw, re.S | re.I))
        for i, m in enumerate(links[:5]):
            title = self._strip(m.group(2))
            href = html.unescape(m.group(1))
            body = self._strip(snippets[i].group(1)) if i < len(snippets) else ""
            if title or body:
                results.append({"title": title, "body": body, "href": href})
        if results:
            return results
        # lite.duckduckgo.com style: link rows + td.result-snippet
        lite_links = list(re.finditer(
            r'<a[^>]+class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            self.raw, re.S | re.I))
        lite_snips = list(re.finditer(
            r'<td[^>]+class="result-snippet"[^>]*>(.*?)</td>',
            self.raw, re.S | re.I))
        for i, m in enumerate(lite_links[:5]):
            body = self._strip(lite_snips[i].group(1)) if i < len(lite_snips) else ""
            results.append({
                "title": self._strip(m.group(2)),
                "body": body,
                "href": html.unescape(m.group(1)),
            })
        return results


def ddg_search_urllib(query: str, max_results: int = 5, timeout: float = 1.2):
    if not query.strip():
        return []
    headers = {
        "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-us,en;q=0.5",
    }
    endpoints = [
        ("https://html.duckduckgo.com/html/",
         {"q": query, "kp": "1", "kl": "wt-wt"}),
        ("https://lite.duckduckgo.com/lite/",
         {"q": query, "kp": "1"}),
    ]
    for url, params in endpoints:
        try:
            data = urllib.parse.urlencode(params).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            results = _DDGHTMLParser(raw).parse()
            if results:
                return results[:max_results]
        except Exception:
            continue
    return []


def _ddg_instant_api(query: str):
    q_clean = re.sub(r"^(?:what is|who is|where is|when is|define|explain)\s+(?:the\s+|a\s+|an\s+)?", "", query.strip(), flags=re.I).strip()
    candidates = [q_clean] if q_clean else []
    if query.strip() and query.strip().lower() != q_clean.lower():
        candidates.append(query.strip())
    for cand in candidates:
        try:
            q = urllib.parse.quote(cand)
            url = "https://api." + "duckduckgo.com" + f"/?q={q}&format=json&no_html=1&skip_disambig=1"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=0.75) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            heading = (data.get("Heading") or cand).strip()
            for field in ("Answer", "AbstractText", "Definition"):
                val = (data.get(field) or "").strip()
                if val:
                    return [{"title": heading, "body": val, "href": data.get("AbstractURL") or ""}]
            for rt in data.get("RelatedTopics") or []:
                if isinstance(rt, dict) and rt.get("Text"):
                    txt = str(rt["Text"]).strip()
                    if " - " in txt:
                        txt = txt.split(" - ", 1)[1].strip()
                    if txt:
                        return [{"title": heading, "body": txt, "href": rt.get("FirstURL") or ""}]
        except Exception:
            continue
    return []


def _wiki_search_results(query: str, max_results: int = 6):
    # Natural-language questions (who wrote X / how to cook rice / how old is X)
    # are better served by DuckDuckGo snippets than by a MediaWiki keyword hit.
    if re.match(r"^(?:who|what|when|where|why|how)\b", query.strip(), re.I):
        return []
    q_clean = re.sub(r"^(?:the|a|an)\s+", "", query.strip().rstrip("?!."), flags=re.I).strip()
    out = []
    if q_clean and not q_clean.lower().startswith("current "):
        for host in ("en.wikipedia.org", "simple.wikipedia.org"):
            try:
                slug = urllib.parse.quote(q_clean.replace(" ", "_"))
                url = "https://" + host + "/api/rest_v1/page/summary/" + slug
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=0.9) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if data.get("type") != "disambiguation" and data.get("extract"):
                    rt = str(data.get("title") or q_clean)
                    if not rt.lower().startswith(("list of ", "lists of ")):
                        return [{"title": rt, "body": _clean_web_sentence(str(data.get("extract"))), "href": ""}]
            except Exception:
                continue
    try:
        q_low = query.strip().lower()
        role = q_low[8:].strip() if q_low.startswith("current ") else ""
        q_mw = urllib.parse.quote(f"incumbent {role}" if role else query.strip())
        url = "https://" + "en." + "wikipedia.org" + f"/w/api.php?action=query&list=search&srsearch={q_mw}&srlimit=15&format=json"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=1.1) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        hits = ((data.get("query") or {}).get("search")) or []
        if role:
            def _role_rank(x):
                title_l = str(x.get("title") or "").lower()
                snip_l = _clean_web_sentence(html.unescape(re.sub(r"<[^>]+>", " ", str(x.get("snippet") or "")))).lower()
                # Prefer present-tense officeholders over former ones.
                present = 1 if re.search(r"\b(?:is|has been|since)\b", snip_l) else 0
                stale = 1 if re.search(r"\b(?:served as|former|was the|died)\b", snip_l) else 0
                return (
                    0 if title_l.startswith(role + " ") else 1,
                    -(present - stale),
                    -int(x.get("size") or 0),
                )
            hits = sorted(hits, key=_role_rank)
        _rel_terms = [w for w in re.findall(r"[a-z0-9]+", q_clean.lower())
                      if len(w) >= 3 and w not in _CTX_STOPWORDS
                      and w not in _SUPERLATIVE_WORDS
                      and w not in ("world", "earth", "ever", "all", "time", "today", "current")]
        for h in hits:
            title = str(h.get("title") or "").strip()
            snip = _clean_web_sentence(html.unescape(re.sub(r"<[^>]+>", " ", str(h.get("snippet") or ""))))
            if not title or not snip:
                continue
            if _rel_terms and not any(t in (title + " " + snip).lower() for t in _rel_terms):
                continue
            first_s = re.split(r"[.!?](?:\s|$)", snip.strip())[0].lower()
            if role and (title.lower() in (role, q_low) or " of " in title.lower() or "election" in title.lower() or "refer specifically to" in first_s):
                continue
            if title.lower().startswith(("list of ", "lists of ")) or "refer specifically to" in first_s:
                continue
            # Fetch the single winning article's clean lead sentence (1 request, ~0.2s)
            try:
                s_url = "https://" + "en." + "wikipedia.org" + "/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"))
                s_req = urllib.request.Request(s_url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(s_req, timeout=0.9) as s_resp:
                    s_data = json.loads(s_resp.read().decode("utf-8", errors="ignore"))
                if s_data.get("type") != "disambiguation" and s_data.get("extract"):
                    ext = re.split(r"(?<!\\b[A-Za-z])[.!?](?:\\s|$)", _clean_web_sentence(str(s_data.get("extract"))).strip())[0]
                    ext_first = re.split(r"[.!?](?:\s|$)", ext.strip())[0].lower()
                    if role and (role not in ext_first or (" was " in ext_first and " is " not in ext_first)):
                        continue
                    return [{"title": title, "body": ext, "href": ""}]
            except Exception:
                pass
            return [{"title": title, "body": snip, "href": ""}]
    except Exception:
        pass
    return out

def ddg_search(query: str, max_results: int = 5):
    """Wikipedia REST lead summary/keyword search first, DDG fallback.

    Incumbent officeholder lookups ("current <role> of <place>") are routed
    to DuckDuckGo first: Wikipedia's keyword search tends to rank former
    officeholders by article size and its office summary names no person.
    """
    ql = query.strip().lower()
    first_word = ql.split()[0] if ql.split() else ""
    ddg_first = None
    if ql.startswith("current "):
        rest = query.strip()[8:].strip()
        ddg_first = rest if " of " in rest else query.strip()
    elif first_word in _SUPERLATIVE_WORDS:
        ddg_first = query.strip()
    if ddg_first:
        try:
            res = ddg_search_lib(ddg_first, max_results=max_results)
            if res:
                return res[:max_results]
        except Exception:
            pass
    wk = _wiki_search_results(query, max_results=6)
    if wk:
        return wk[:max_results]
    ia = [] if ql.startswith("current ") else _ddg_instant_api(query)
    if ia:
        return ia[:max_results]
    try:
        res = ddg_search_lib(query, max_results=max_results)
        if res:
            return res
    except Exception:
        pass
    try:
        return ddg_search_urllib(query, max_results=max_results)
    except Exception:
        return []


_SEARCH_CACHE = {}


def search_with_timeout(query: str, timeout: float = SEARCH_TIMEOUT, search_fn=None):
    """Run search in a daemon thread; return results or [] before deadline."""
    ckey = (id(search_fn), query.strip().lower())
    if ckey in _SEARCH_CACHE:
        return _SEARCH_CACHE[ckey]
    search_fn = search_fn or ddg_search
    box = {}

    def worker():
        try:
            box["results"] = search_fn(query) or []
        except Exception as exc:  # pragma: no cover - defensive
            box["error"] = repr(exc)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        return []
    res = box.get("results", []) or []
    if res:
        _SEARCH_CACHE[ckey] = res
    return res


_BOILERPLATE_RE = re.compile(
    r"\b(cookie|privacy policy|terms of service|sign in|log in|subscribe|"
    r"javascript|click here|read more|all rights reserved|accept cookies)\b",
    re.I,
)


def _question_keywords(query: str, user_question: str = ""):
    combined = expand_contractions(f"{query} {user_question}").lower()
    words = re.findall(r"[a-z0-9]+", combined)
    kws = {w for w in words if w not in _CTX_STOPWORDS and len(w) >= 2}
    qtype = ""
    if re.search(r"\bwho\b", combined):
        qtype = "who"
    elif re.search(r"\bwhere\b", combined):
        qtype = "where"
    elif re.search(r"\bwhen\b", combined):
        qtype = "when"
    elif re.search(r"\bhow many\b", combined):
        qtype = "how_many"
    elif re.search(r"\bwhat\b", combined):
        qtype = "what"
    return kws, qtype


def _score_sentence(sent: str, kws: set, qtype: str, is_title: bool = False) -> float:
    low = sent.lower()
    if _BOILERPLATE_RE.search(low) or any(w in low for w in ("forecaster", "forecastwatch", "ceremonial county", "financial health", "customers and communities", "live radar")):
        return -100.0
    toks = re.findall(r"[a-z0-9]+", low)
    if len(toks) < 3:
        return -10.0
    tset = set(toks)
    score = -4.0 if is_title else 0.0
    for kw in kws:
        if kw in tset:
            score += 5.0
    if any(w in tset for w in ("is", "are", "was", "were", "won", "means")):
        score += 4.0
    if qtype == "who" and any(w in tset for w in ("is", "was", "pope", "president", "won", "born", "leo", "person")):
        score += 3.0
    elif qtype == "where" and any(w in tset for w in ("in", "at", "located", "capital", "france", "japan", "england", "italy", "city", "country")):
        score += 3.0
    elif qtype in ("when", "how_many") and any(t.isdigit() for t in toks):
        score += 4.0
    elif qtype == "what" and any(w in tset for w in ("is", "are", "means", "refers")):
        score += 2.0
    if any(w in kws for w in ("price", "weather", "speed", "boiling", "freezing")) and any(t.isdigit() for t in toks):
        score += 3.0
    if len(toks) > 40:
        score -= 1.0
    return score


_DDG_DATE_PREFIX_RE = re.compile(
    r"^(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+\d{1,2},\s+\d{4}\s*[·•|\-–—:]\s*",
    re.I,
)
_AGE_PREFIX_RE = re.compile(r"^\d+\s+(?:hours?|days?|weeks?|months?|minutes?)\s+ago\s*[·•|\-–—:]\s*", re.I)


def _clean_web_sentence(sent: str) -> str:
    s = _DDG_DATE_PREFIX_RE.sub("", sent.strip())
    s = _AGE_PREFIX_RE.sub("", s)
    # Remove parenthetical pronunciation/birth notes like "(born ...)" that bloat CTX
    s = re.sub(r"\([^)]{0,90}\)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # If the main clause before a relative-clause comma (", who ..." / ", which ...") is
    # already a complete factual statement, keep that clean main clause.
    m = re.match(r"^([^,]{12,}?\b(?:is|are|was|were|won)\b[^,]{3,}),\s+(?:who|which|where|when|whose|that)\b", s, re.I)
    if m:
        s = m.group(1).strip() + "."
    return s


_PUB_DATE_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+"
    r"\d{1,2},?\s+\d{4}\b", re.I,
)


def strip_pub_dates(text: str) -> str:
    """Strip webpage publication dates like 'Jan 5, 2025' from snippets."""
    s = _PUB_DATE_RE.sub(" ", str(text or ""))
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Question canonicalisation and raw-tuple extraction
# ---------------------------------------------------------------------------
_FOLD_MAP = str.maketrans({
    "ł": "l", "Ł": "l", "ø": "o", "Ø": "o", "ß": "ss", "đ": "d", "Đ": "d",
    "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe", "’": " ", "‘": " ",
})
_DANGLING_WORDS = {
    "a", "an", "the", "of", "in", "on", "to", "for", "at", "by", "with",
    "from", "and", "or", "but", "is", "are", "was", "were", "as", "than",
    "that", "which", "who", "whose", "where", "when",
}
_ROLE_WORDS = (
    "president", "vice president", "prime minister", "deputy prime minister",
    "king", "queen", "monarch", "emperor", "empress", "pope", "pontiff",
    "leader", "head of state", "head of government", "mayor", "governor",
    "minister", "chancellor", "chairman", "chairwoman", "ceo", "chief executive",
    "captain", "coach", "manager", "director", "owner", "founder", "principal",
)
_ROLE_RE = re.compile(r"^(?:" + "|".join(re.escape(r) for r in sorted(_ROLE_WORDS, key=len, reverse=True)) + r")$")
_WHO_DID_VERBS = (
    "wrote", "authored", "invented", "discovered", "painted", "composed",
    "founded", "created", "built", "directed", "designed", "produced", "made",
    "developed", "starred in", "sang", "performed", "discovered",
)
_SUPERLATIVE_WORDS = (
    "tallest", "highest", "longest", "largest", "biggest", "smallest",
    "oldest", "youngest", "fastest", "slowest", "deepest", "hottest", "coldest",
    "closest", "farthest", "heaviest", "lightest", "strongest", "richest",
    "poorest", "most", "least", "best", "worst",
)
_MEASURE_KINDS = {
    "tall": "tall", "high": "high", "big": "big", "long": "long", "far": "far",
    "heavy": "heavy", "fast": "fast", "deep": "deep", "wide": "wide", "old": "old",
}
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+\d{1,2},?\s+\d{4}\b|\b\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{4}\b",
    re.I,
)
_YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_NUM_UNIT_RE = re.compile(
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(?:±\s*[\d.]+\s*)?"
    r"(billion|million|thousand|km|kilometers?|kilometres?|mi|miles?|meters?|metres?|m|ft|feet|"
    r"light[- ]years?|years?|kg|kilograms?|pounds?|lbs?|c|f|degrees?)\b",
    re.I,
)
_STOP_FOR_TOPIC = {
    "what", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "would", "should", "will", "the", "a",
    "an", "of", "in", "on", "at", "for", "to", "about", "tell", "me", "please",
    "explain", "define", "look", "up", "search", "find", "out", "give", "show",
}


def _fold_text(text: str) -> str:
    """Lowercase, strip accents and normalise punctuation to spaces."""
    s = str(text or "")
    for a, b in (("–", " "), ("—", " "), ("−", " "), ("‐", " "), ("‑", " ")):
        s = s.replace(a, b)
    s = s.translate(_FOLD_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("'", " ").replace("’", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_value(text: str, max_len: int = 96) -> str:
    """Make a slot-safe lowercase ASCII raw value, trimming on word bounds.

    Numeric separators (4.54, 66,792,845) are preserved; other punctuation is
    converted to spaces because the Uno's serial normaliser only accepts the
    plain word/digit alphabet plus a few punctuation marks.
    """
    s = str(text or "")
    for a, b in (("–", " "), ("—", " "), ("−", " "), ("‐", " "), ("‑", " ")):
        s = s.replace(a, b)
    s = s.translate(_FOLD_MAP)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("'", " ").replace("’", " ")
    s = re.sub(r"[^a-z0-9.,]+", " ", s)
    # keep '.' and ',' only when between digits
    s = re.sub(r"(?<![0-9])[.,]+|[.,]+(?![0-9])", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    words = s.split()
    while words and words[-1] in _DANGLING_WORDS:
        words.pop()
    s = " ".join(words)
    if len(s) > max_len:
        cut = s[:max_len]
        sp = cut.rfind(" ")
        if sp >= max_len // 2:
            cut = cut[:sp]
        s = cut.strip()
        words = s.split()
        while words and words[-1] in _DANGLING_WORDS:
            words.pop()
        s = " ".join(words)
    return s


def _sanitize_slot(text: str, max_len: int = 23) -> str:
    return _clean_value(text, max_len=max_len)


def _strip_lead_article(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip(" ?.!,")
    s = re.sub(r"^(?:the|a|an|some|any)\s+", "", s, flags=re.I)
    return s.strip()


def _strip_question_lead(q: str) -> str:
    """Remove polite/lead-in wrappers while preserving the question shape."""
    s = _norm_qtext(q)
    s = re.sub(r"^(?:hey|ok|okay|please|so|well)\s+", "", s)
    s = re.sub(r"^(?:can|could|would|will)\s+you\s+(?:please\s+)?", "", s)
    s = re.sub(r"^(?:do|does|did)\s+you\s+know\s+", "", s)
    s = re.sub(r"^tell\s+me\s+", "", s)
    s = re.sub(r"^(?:i\s+want\s+to\s+know|i\s+need\s+to\s+know|i\s+wonder)\s+", "", s)
    return s.strip()


def _norm_qtext(text: str) -> str:
    s = expand_contractions(str(text or "")).lower()
    s = s.replace("’", "'")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_entity_phrase(ent: str, keep_internal: bool = True) -> str:
    s = _norm_qtext(ent)
    s = _strip_lead_article(s)
    s = re.sub(r"\s+(?:please|thanks|thank you)$", "", s).strip()
    if not keep_internal:
        s = " ".join(w for w in s.split() if w not in _STOP_FOR_TOPIC)
    return s


def _split_role_phrase(rest: str):
    """Return (role, place) when 'rest' names a role, optionally of a place."""
    r = _strip_lead_article(_norm_qtext(rest))
    r = re.sub(r"^(?:current|present|now)\s+", "", r).strip()
    if " of " in r:
        left, right = r.split(" of ", 1)
        role_core = _strip_lead_article(left).strip()
        place = _clean_entity_phrase(right)
        if _ROLE_RE.match(role_core) and place:
            return role_core, place
        # e.g. 'head of state of france' / 'prime minister of the uk'
        left2 = _strip_lead_article(left)
        if _ROLE_RE.match(left2) and place:
            return left2, place
    role_only = re.sub(r"^(?:the\s+)?(?:current|present|now)\s+", "", r).strip()
    if _ROLE_RE.match(role_only):
        return role_only, ""
    return "", ""


def _canonical_web_topic(query: str, user_question: str = ""):
    """Parse a natural question into (topic, kind, extra).

    `extra` is the entity/topic (or '<role> of <place>' for role questions);
    `kind` tells the extractor what shape of raw value to return.
    """
    q = _strip_question_lead(user_question or query or "")
    if not q:
        q = _strip_question_lead(query or "")

    # --- weather ---
    m = re.search(r"\bweather\b(?:\s+(?:like|in|for|at|of))?\s*(.*)$", q)
    if re.search(r"\bweather\b", q):
        place = _clean_entity_phrase(m.group(1)) if m else ""
        place = re.sub(r"^(?:like\s+)", "", place).strip()
        if not place or place in ("today", "now", "outside", "currently", "right now"):
            return "weather_today", "weather", "today"
        # keep at most a short place phrase
        place = " ".join(place.split()[:4])
        return f"weather_{place.replace(' ', '_')}", "weather", place

    # --- news / elections / sports results ---
    if re.search(r"\b(news|headlines?)\b", q):
        if "space" in q:
            return "latest_space_news", "news", ""
        if "science" in q:
            return "latest_science_news", "news", ""
        if "tech" in q or "technology" in q:
            return "latest_tech_news", "news", ""
        return "latest_world_news", "news", ""
    if re.search(r"\belections?\b", q):
        return "latest_election_results", "news", ""
    if (re.search(r"\b(won|win|winner|results?|score)\b", q)
            and re.search(r"\b(match|matches|game|team|team's)\b", q)):
        return "latest_match_results", "news", ""

    # --- prices ---
    if re.search(r"\bbitcoin\b", q) and re.search(r"\b(price|cost|worth|value)\b", q):
        return "bitcoin_price_today", "price", "bitcoin"
    m = re.search(r"\b(?:price|cost|value)\s+(?:of\s+)?(.+)$", q)
    if m:
        item = _clean_entity_phrase(m.group(1))
        item = re.sub(r"\s+(?:today|now|right now)$", "", item).strip()
        if item:
            return f"price_{item.replace(' ', '_')}", "price", item

    # --- population ---
    m = re.search(r"\bpopulation\s+of\s+(.+)$", q)
    if not m:
        m = re.search(r"\bpopulation\s+(?:in|for)\s+(.+)$", q)
    if not m:
        m = re.search(r"\bhow\s+many\s+people\s+(?:live|are\s+there|are)\s+(?:in|of)\s+(.+)$", q)
    if m:
        place = _clean_entity_phrase(m.group(1))
        place = re.sub(r"\s+(?:have|has|is|are)$", "", place).strip()
        if place:
            return f"population_{place.replace(' ', '_')}", "population", place

    # --- capital ---
    m = re.search(r"\bcapital\s+(?:city\s+)?(?:of\s+)?(.+)$", q)
    if m:
        place = _clean_entity_phrase(m.group(1))
        if place:
            return f"capital_{place.replace(' ', '_')}", "capital", place
    m = re.search(r"^(.+?)\s+capital(?:\s+city)?$", q)
    if m:
        place = _clean_entity_phrase(m.group(1))
        if place:
            return f"capital_{place.replace(' ', '_')}", "capital", place

    # --- age / measurements ---
    m = re.search(r"\bhow\s+old\s+(?:is|are|was|were)\s+(.+)$", q)
    if m:
        ent = _clean_entity_phrase(m.group(1))
        if ent and ent not in ("you", "u", "uno"):
            return f"age_{ent.replace(' ', '_')}", "how_old", ent
    m = re.search(r"\bhow\s+(tall|high|big|long|far|heavy|fast|deep|wide)\s+(?:is|are|was|were)\s+(.+)$", q)
    if m:
        adj = m.group(1)
        ent = _clean_entity_phrase(m.group(2))
        if ent:
            kind = "how_" + (_MEASURE_KINDS.get(adj) or adj)
            return f"{adj}_{ent.replace(' ', '_')}", kind, ent
    m = re.search(r"\bhow\s+many\s+(.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        if rest:
            return f"howmany_{rest.replace(' ', '_')}", "how_many", rest
    m = re.search(r"\bhow\s+much\s+(?:is|are|was|were|does|do|did)?\s*(.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        if rest:
            rest = re.sub(r"\s+(?:cost|costs|weigh|weighs)$", "", rest).strip()
            return f"howmuch_{rest.replace(' ', '_')}", "how_much", rest

    # --- 'who is the author/inventor/founder of X' ---
    m = re.search(r"\bwho\s+(?:is|was)\s+(?:the\s+)?(author|writer|creator|inventor|discoverer|founder|director|composer|artist)\s+of\s+(.+)$", q)
    if m:
        noun, obj = m.group(1), _clean_entity_phrase(m.group(2))
        verb_map = {"author": "wrote", "writer": "wrote", "creator": "created",
                    "inventor": "invented", "discoverer": "discovered",
                    "founder": "founded", "director": "directed",
                    "composer": "composed", "artist": "painted"}
        if obj:
            verb = verb_map.get(noun, "created")
            return f"who_{verb}_{obj.replace(' ', '_')[:40]}", "who_" + verb, obj

    # --- born questions ---
    m = re.search(r"\b(when|where)\s+(?:was|were|is|are)\s+(.+?)\s+born\b", q)
    if m:
        w, ent = m.group(1), _clean_entity_phrase(m.group(2))
        if ent:
            kind = "when_born" if w == "when" else "where_born"
            return f"born_{ent.replace(' ', '_')}", kind, ent

    # --- 'what year was X built/founded/...' ---
    m = re.search(r"\bwhat\s+year\s+(?:was|were|did)\s+(.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        rest = re.sub(r"\s+(?:built|constructed|completed|opened|founded|created|invented|discovered|written|painted|made|established|formed|started|born|released|published|launched|signed|held|begun)$", "", rest).strip()
        if rest:
            return f"when_{rest.replace(' ', '_')[:40]}", "when", rest

    # --- when questions ---
    m = re.search(r"\bwhen\s+(?:was|were|is|are|did)\s+(.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        # "when was the eiffel tower built" -> lookup subject "eiffel tower";
        # the event verb is already handled by the date extractor.
        rest = re.sub(r"\s+(?:built|constructed|completed|opened|founded|created|invented|discovered|written|painted|made|established|formed|started|born|released|published|launched|signed|held|begun)$", "", rest).strip()
        if rest:
            return f"when_{rest.replace(' ', '_')[:40]}", "when", rest

    # --- where questions ---
    m = re.search(r"\bwhere\s+(?:is|are|was|were|does|do|did)\s+(.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        rest = re.sub(r"\s+(?:live|located|situated|found|stand|stands)$", "", rest).strip()
        if rest:
            return f"where_{rest.replace(' ', '_')[:40]}", "where", rest

    # --- who did something (wrote / invented / painted / ...) ---
    verbs_re = "|".join(re.escape(v) for v in sorted(_WHO_DID_VERBS, key=len, reverse=True))
    m = re.search(r"\bwho\s+(" + verbs_re + r")\b(?:\s+(.+))?$", q)
    if m:
        verb, obj = m.group(1), m.group(2) or ""
        obj = _clean_entity_phrase(obj)
        if obj:
            kind = "who_" + verb.replace(" ", "_")
            return f"{kind}_{obj.replace(' ', '_')[:40]}", kind, obj

    # --- who is/was/are/were ---
    m = re.search(r"\bwho\s+(?:is|was|are|were)\s+(.+)$", q)
    if m:
        rest_raw = _norm_qtext(m.group(1))
        had_current = bool(re.match(r"^(?:the\s+)?(?:current|present|now)\b", rest_raw))
        role, place = _split_role_phrase(rest_raw)
        if role and place:
            tense = "current" if re.search(r"\bwho\s+is\b", q) and not re.search(r"\bwho\s+was\b", q) else ""
            kind = "who_role" if tense else "who_role_past"
            return f"who_role_{role.replace(' ', '_')}_{place.replace(' ', '_')}", kind, f"{role} of {place}"
        if role and not place:
            extra = role
            if had_current or re.match(r"^(?:the\s+)?(?:current|present|now)\b", rest_raw):
                extra = "current " + role
            return f"who_{extra.replace(' ', '_')}", "who_role_single", extra
        rest = _clean_entity_phrase(rest_raw)
        if rest:
            # did the stripped 'current' belong to user's wording?
            extra = ("current " + rest) if (had_current and not rest.startswith("current ")) else rest
            return f"who_{extra.replace(' ', '_')[:40]}", "who", extra

    # --- definitions / explanations ---
    m = re.search(r"\b(?:define|what\s+does)\s+(.+?)(?:\s+mean)?$", q)
    if m:
        term = _clean_entity_phrase(m.group(1))
        if term:
            return f"define_{term.replace(' ', '_')[:40]}", "define", term
    m = re.search(r"\b(?:what\s+is\s+the\s+meaning\s+of|meaning\s+of)\s+(.+)$", q)
    if m:
        term = _clean_entity_phrase(m.group(1))
        if term:
            return f"define_{term.replace(' ', '_')[:40]}", "define", term

    # --- superlatives ---
    m = re.search(r"\bwhat\s+(?:is|are|was|were)\s+(?:the\s+)?((?:" + "|".join(_SUPERLATIVE_WORDS) + r")\b.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        if rest:
            return f"super_{rest.replace(' ', '_')[:40]}", "what_superlative", rest

    # --- tell me about / explain / look up / search for ---
    m = re.search(r"\b(?:tell\s+me\s+about|explain|look\s+up|search\s+for|find\s+out\s+about|learn\s+about)\s+(.+)$", q)
    if not m:
        m = re.match(r"^(?:about)\s+(.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        if rest:
            return f"about_{rest.replace(' ', '_')[:40]}", "generic", rest

    # --- what is / what are / what was / what were ---
    m = re.search(r"\bwhat\s+(?:is|are|was|were)\s+(.+)$", q)
    if m:
        rest = _clean_entity_phrase(m.group(1))
        if rest:
            # avoid treating generic 'what is X' as a definition tool here; it
            # is a normal web lookup.  Keep the topic compact for the ctx key.
            topic_words = [w for w in rest.split() if w not in ("the", "a", "an")]
            topic = " ".join(topic_words[:5]) or rest
            return f"what_{topic.replace(' ', '_')}", "generic", rest

    # --- generic question / task ---
    if re.search(r"^(?:why|how|is|are|am|do|does|did|can|could|will|would|should)\b", q):
        rest = _clean_entity_phrase(q)
        return f"q_{rest.replace(' ', '_')[:40]}", "generic", rest

    # Fall back to the Uno's generated search query if the question had no
    # matching shape.  Keep it as a normal web lookup.
    q2 = _norm_qtext(query or "")
    words = [w for w in q2.split() if w not in _STOP_FOR_TOPIC and len(w) > 1]
    topic = " ".join(words[:5]) if words else (q2 or "world")
    return topic, "generic", ""


def _web_topic_text(topic: str, kind: str, extra: str) -> str:
    """Build the short ctx key (web <key> : <value>) for a parsed question."""
    mapping = {
        "weather_today": "weather today",
        "latest_tech_news": "latest tech news",
        "latest_space_news": "latest space news",
        "latest_science_news": "latest science news",
        "latest_world_news": "latest world news",
        "bitcoin_price_today": "bitcoin price today",
        "latest_match_results": "latest match results",
        "latest_election_results": "latest election results",
    }
    if topic in mapping:
        t = mapping[topic]
    elif kind == "weather" and extra and extra != "today":
        t = f"weather {extra}"
    elif kind == "capital" and extra:
        t = f"capital {extra}"
    elif kind == "population" and extra:
        t = f"population {extra}"
    elif kind in ("who_role", "who_role_past"):
        # extra = '<role> of <place>'
        t = re.sub(r"\bof\b", " ", extra)
    elif kind == "who_role_single":
        t = extra
    elif kind in ("who",) and extra:
        t = extra
    elif kind == "define" and extra:
        t = f"define {extra}"
    elif kind == "price" and extra:
        t = extra if extra != "bitcoin" else "price of bitcoin"
    elif kind in ("how_old", "how_tall", "how_high", "how_big", "how_long",
                  "how_far", "how_heavy", "how_fast", "how_deep", "how_wide"):
        t = extra or topic
    elif kind in ("when_born", "where_born"):
        t = f"{extra} born" if extra else (extra or "born")
    elif kind == "when":
        t = extra or "when"
    elif kind == "where":
        t = extra or "where"
    elif kind in ("how_many", "how_much"):
        t = extra or "many"
    elif kind == "what_superlative":
        t = extra or "largest"
    elif kind == "generic" and extra:
        # Compact context keys for open-ended lookups: drop question/aux words
        # so 'how do i cook rice?' and 'tell me about rice' share a topic key.
        aux = _STOP_FOR_TOPIC | {"why", "how", "does", "do", "i", "we", "you", "can",
                                  "could", "would", "should", "is", "are", "was", "were",
                                  "will", "did", "to", "of", "in", "on", "a", "an", "the"}
        words = [w for w in re.findall(r"[a-z0-9]+", str(extra).lower()) if w not in aux]
        t = " ".join(words[:5]) if words else extra
    elif extra:
        t = extra
    else:
        t = topic
    # Deduplicate and cap to a few tokens; corpus uses plain lowercase words.
    words = []
    for w in re.findall(r"[a-z0-9]+", str(t).lower()):
        if w not in words:
            words.append(w)
    # preserve word order (dedupe only exact adjacent repeats / later repeats)
    return " ".join(words[:6]) or "world"


def _web_search_query(query: str, user_question: str = "") -> str:
    """Choose the web retrieval query from the question + Uno-generated query.

    The Uno still decides *that* a search happens and emits the query; the PC
    only repairs/expands it into a clean retrieval string (raw tool argument
    handling), never into an answer.
    """
    q_raw = _norm_qtext(user_question or query or "")
    topic, kind, extra = _canonical_web_topic(query, user_question)
    topic_text = _web_topic_text(topic, kind, extra)
    model_q = _norm_qtext(query or "")

    if kind == "weather":
        if extra and extra != "today":
            return "weather " + extra
        return "weather today"
    if kind in ("news", "price"):
        return topic_text
    if kind in ("capital", "population") and extra:
        return f"{kind} of {extra}"
    if kind in ("who_role_single",):
        if model_q.startswith("current "):
            return model_q
        role = re.sub(r"^(?:the\s+)?(?:current|present|now)\s+", "", extra.strip()).strip()
        return "current " + role
    if kind == "who_role":
        return "current " + extra
    if kind == "who_role_past":
        return extra
    if kind in ("when_born", "where_born") and extra:
        return q_raw or extra
    if kind == "how_old":
        # concepts use 'age of X' (Age of Earth); people use the full ask.
        if extra in ("earth", "universe", "sun", "moon", "solar system", "world", "life"):
            return "age of " + extra
        return q_raw or topic_text
    if kind in ("how_many", "how_much"):
        return q_raw or extra
    if kind in ("how_tall", "how_high", "how_big", "how_long", "how_far",
                "how_heavy", "how_fast", "how_deep", "how_wide") and extra:
        if " from " in extra:
            return q_raw or extra
        return extra
    if kind == "who_invented" or kind == "who_discovered":
        return q_raw or topic_text
    if kind.startswith("who_") and extra:
        return extra
    if kind == "who" and extra:
        return extra
    if kind in ("where", "when") and extra:
        return extra
    if kind == "define" and extra:
        return extra
    if kind == "what_superlative" and extra:
        qsup = re.sub(r"\btallest\b", "highest", extra) if "mountain" in extra else extra
        if " in " not in qsup and " on " not in qsup:
            qsup += " in the world"
        return qsup
    if kind == "generic":
        qs = _strip_question_lead(user_question or "")
        mhow = re.match(r"^how\s+(?:do|does|can|should|would)\s+(?:i|we|you)\s+(.+)$", qs)
        if mhow:
            return "how to " + mhow.group(1)
        if re.search(r"^(?:why|how|is|are|am|do|does|did|can|could|will|would|should)\b", qs) and not qs.startswith("about "):
            return q_raw
        if extra:
            return extra
        return topic_text
    return topic_text or model_q or q_raw or "world"


def _safe_results(results):
    out = []
    for r in results or []:
        if not isinstance(r, dict):
            continue
        title = (r.get("title") or "").strip()
        body = (r.get("body") or r.get("snippet") or "").strip()
        raw = (title + " " + body).strip()
        if not raw:
            continue
        if check_safety(raw)[0]:
            continue
        out.append(r)
    return out


def _strip_noise_parens(s: str) -> str:
    def repl(m):
        body = m.group(0)
        if re.search(r"\b(?:1[0-9]{3}|20[0-9]{2})\b|\bborn\b", body, re.I):
            return " " + body + " "
        return " "
    return re.sub(r"\([^)]{0,260}\)", repl, s)


def _split_raw_sentences(text: str):
    s = re.sub(r"\[[^\]]*\]", " ", str(text or ""))
    s = _strip_noise_parens(s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return []
    # sentence split without breaking decimal numbers or parenthetical notes
    s = re.sub(r"\([^)]*\)", lambda m: m.group(0).replace(".", "\u2022"), s)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])", s)
    out = []
    for p in parts:
        p = re.sub(r"^[\s•·\-–—]+", "", p.replace("\u2022", ".")).strip()
        if len(p) >= 10:
            out.append(p)
    return out


def _result_sentences(safe_results, keep_dates: bool = True):
    out = []
    for r in safe_results[:5]:
        body = str(r.get("body") or r.get("snippet") or "")
        if not keep_dates:
            body = strip_pub_dates(body)
        for s in _split_raw_sentences(body):
            low = s.lower()
            if _BOILERPLATE_RE.search(low):
                continue
            out.append(s)
    return out


def _looks_like_bio_lead(raw: str, name_hint: str = ""):
    """Detect 'Name An English polymath...' snippets missing a verb."""
    s = raw.strip()
    m = re.match(r"^((?:[A-Z][\w'’\-]*|[A-Z]\.)(?:\s+(?:[A-Z][\w'’\-]*|[A-Z]\.)){1,4})\s+([Aa]n?|[Tt]he)\s+(.+)$", s)
    if not m:
        return ""
    return f"{m.group(1)} was {m.group(2).lower()} {m.group(3)}"


def _trim_sentence(raw: str, max_len: int = 104) -> str:
    """Turn a raw sentence into a slot value, keeping a compact main clause."""
    s = raw.strip()
    s = _DDG_DATE_PREFIX_RE.sub("", s)
    s = _AGE_PREFIX_RE.sub("", s)
    s = strip_pub_dates(s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*(?:…\s*)?read more\s*$", "", s, flags=re.I)
    s = re.sub(r"^[\s•·\-–—]+", "", s).strip()
    s = re.sub(r"^this means\s+", "", s, flags=re.I)
    if not s:
        return ""
    # drop parentheticals already; repair title + fragment bios
    s = re.sub(r"\([^)]*(?:\bborn\b|\b(?:1[0-9]{3}|20[0-9]{2})\b)[^)]*\)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    repaired = _looks_like_bio_lead(s)
    if repaired:
        s = repaired
    # Use a compact main clause where natural, so slot text stays readable
    # and fits the Uno answer buffer.
    if len(s) > max_len:
        cut = s[:max_len]
        # prefer a clause boundary
        best = -1
        for sep in (", who ", ", which ", ", that ", " who ", " which ", " that ",
                    " best known ", " also known ", ", and ", ", but ", "; "):
            idx = cut.lower().rfind(sep)
            if idx >= 36:
                best = max(best, idx)
        if best > 0:
            cut = cut[:best]
        else:
            sp = cut.rfind(" ")
            cut = cut[:sp] if sp >= 24 else cut
        s = cut
    s = re.sub(r"[.!?]+$", "", s).strip()
    return _clean_value(s, max_len=max_len)


def _first_sentence_for(safe_results, predicate, keep_dates: bool = False):
    for s in _result_sentences(safe_results, keep_dates=keep_dates):
        if predicate(s, s.lower()):
            return s
    return ""


def _person_name_from_text(raw: str) -> str:
    """Extract a leading personal name from a bio sentence/title."""
    s = str(raw or "").strip()
    s = re.sub(r"\s*(?:\||-|–|—).*$", "", s).strip()
    if not s:
        return ""
    stop_caps = {"An", "A", "The", "He", "She", "It", "They", "His", "Her", "Their",
                 "Born", "Also", "Considered", "This", "That", "In", "On", "At",
                 "Former", "Current", "American", "British", "English", "French",
                 "German", "Italian", "Polish", "Canadian", "Australian", "Indian",
                 "Who", "What", "Which", "When", "Where", "Why", "How", "Is", "Are",
                 "Was", "Were", "Did", "Does", "Do", "Can", "Could", "Would", "Should"}
    # remove leading honorifics/short descriptors when title includes them
    words = re.findall(r"[A-Z][\w'’\-]*|[a-z]+", s)
    out = []
    for i, w in enumerate(words[:6]):
        if w and w[0].isupper() and w not in stop_caps:
            out.append(w)
        else:
            break
    if len(out) >= 1:
        return _clean_value(" ".join(out), max_len=48)
    return ""


def _extract_role_name(safe_results, extra: str):
    """Extract a person name for single-role/officeholder questions."""
    role = re.sub(r"^(?:the\s+)?(?:current|present|now)\s+", "", str(extra or "").strip()).strip()
    if not role:
        return ""
    generic = {"news", "welcome", "official", "list", "lists", "home", "about",
               "contact", "portal", "latest", "world", "politics", "government",
               "vatican", "white", "house", "prime", "minister", "president",
               "king", "queen", "pope", "leader", "office", "site", "website"}
    # 1) title of the first non-office page
    for r in safe_results[:5]:
        title = str(r.get("title") or "")
        tclean = re.sub(r"\s*(?:\||-|–|—|\()\s*.*$", "", title).strip()
        tl = tclean.lower()
        if not tclean:
            continue
        if tl == role or tl.startswith(("list of", "lists of")) or "election" in tl:
            continue
        if role in tl.split():
            # 'Pope Leo XIV' -> accept only role + capitalized personal name
            m = re.match(r"^" + re.escape(role) + r"\s+([A-Z][\w'’\-]+(?:\s+(?:[A-Z][\w'’\-]+|[IVXLC]+)){0,3})$", tclean)
            if m:
                return _clean_value(tclean, max_len=48)
            continue
        if role.startswith(("prime minister", "president", "king", "queen",
                            "chancellor", "minister", "monarch", "mayor",
                            "governor")) and " of " in tl and not any(
                            w in tl for w in ("university", "college", "school")):
            continue
        name = _person_name_from_text(tclean)
        if name and name != role and role not in name.split() and name not in generic:
            return name
    # 2) body patterns
    role_re = re.escape(role)
    for r in safe_results[:5]:
        body = strip_pub_dates(str(r.get("body") or r.get("snippet") or ""))
        for s in _split_raw_sentences(body):
            # 'The current pope is Leo XIV, ...' / 'the incumbent is ...'
            m0 = re.search(r"\b(?:current|incumbent)\s+" + role_re + r"\s+(?:is|was)\s+((?:[A-Z][\w'’\-]+|[A-Z]\.)(?:\s+(?:[A-Z][\w'’\-]+|[IVXLC]+|[A-Z]\.)){0,4})", s)
            if m0:
                name = _person_name_from_text(m0.group(1))
                if name and name not in generic:
                    return name
            m = re.search(r"^((?:[A-Z][\w'’\-]+|[A-Z]\.)(?:\s+(?:[A-Z][\w'’\-]+|[A-Z]\.)){0,4})\s+(?:is|was|became|has been)\s+(?:the\s+)?(?:current\s+)?(?:\w+\s+){0,2}" + role_re + r"\b", s)
            if m:
                name = _person_name_from_text(m.group(1))
                if name and name not in generic:
                    return name
        # fall back to the first capitalized name in a sentence mentioning role
        for s in _split_raw_sentences(body):
            if re.search(r"\b" + role_re + r"\b", s.lower()):
                m = re.match(r"^((?:[A-Z][\w'’\-]+|[A-Z]\.)(?:\s+(?:[A-Z][\w'’\-]+|[A-Z]\.)){0,4})", s)
                if m:
                    name = _person_name_from_text(m.group(1))
                    if name and name != role and name not in generic:
                        return name
    return ""


def _extract_bio_sentence(safe_results, extra: str):
    """Return a compact '<person> is/was <description>' raw sentence."""
    extra_words = {w for w in _fold_text(extra).split() if w not in _STOP_FOR_TOPIC}
    best = ""
    for r in safe_results[:5]:
        title = str(r.get("title") or "")
        # a title like 'Isaac Newton' should be preferred, but an office page
        # ('President of France') is not a person bio.
        if re.search(r"\b(list of|lists of|election|president of|prime minister of|deputy prime minister of|king of|queen of|pope of|chancellor of|monarch of|monarchy of|mayor of|governor of|minister of|office of)\b", title.lower()):
            continue
        body = str(r.get("body") or r.get("snippet") or "")
        for raw in _split_raw_sentences(body):
            low = raw.lower()
            if "wikipedia" in low or "may refer to" in low or "look up" in low:
                continue
            words = set(_fold_text(raw).split())
            if extra_words and not (extra_words & words) and not any(w in low for w in ("born", "is a", "is an", "was a", "was an")):
                continue
            if not re.search(r"\b(is|was|are|were|born)\b", low):
                continue
            # skip sentences that are mainly a list of relatives or a quote
            if raw.count("•") >= 2:
                continue
            cand = _trim_sentence(raw)
            if not cand:
                continue
            if extra_words & set(cand.split()):
                return cand
            if not best and any(w in cand.split() for w in ("actor", "actress", "singer", "physicist", "politician", "author", "writer", "footballer", "scientist", "artist", "king", "queen", "president", "born", "known")):
                best = cand
    if best:
        return best
    # fall back to repairing an old-style title-less snippet
    for r in safe_results[:3]:
        body = strip_pub_dates(str(r.get("body") or r.get("snippet") or ""))
        for raw in _split_raw_sentences(body):
            cand = _trim_sentence(raw)
            if cand:
                return cand
    return ""


def _extract_place_sentence(safe_results, extra: str, born: bool = False):
    extra_words = {w for w in _fold_text(extra).split() if w not in _STOP_FOR_TOPIC}
    for s in _result_sentences(safe_results, keep_dates=True):
        low = s.lower()
        words = set(_fold_text(s).split())
        if extra_words and not (extra_words & words):
            # allow pronoun continuation 'he was born in ...' only if born and
            # a prior sentence named the subject (rare); keep it strict here.
            continue
        if born or "born" in low:
            if "born" in low and any(k in low for k in (" in ", " at ", " near ")):
                return _trim_sentence(s)
        if any(k in low for k in (" is located", " are located", " lies ", " lie ", " is in ", " are in ",
                                   " is on ", " are on ", " is at ", " are at ", " located in ",
                                   " live in ", " lives in ", " native to ", " found in ", " habitat")):
            # avoid weather-y / disambiguation snippets
            if len(s.split()) >= 5:
                return _trim_sentence(s)
    # second pass: any sentence with the entity and a location preposition
    for s in _result_sentences(safe_results):
        low = s.lower()
        if extra_words and (extra_words & set(_fold_text(s).split())) and any(k in low for k in (" in ", " at ", " on ", " near ")):
            if "wikipedia" not in low and "may refer" not in low:
                return _trim_sentence(s)
    return _extract_bio_sentence(safe_results, extra)


_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_BORN_DATE_RE = re.compile(
    r"\bborn\s+(?:on\s+)?((?:\d{1,2}\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)?\s*" + _MONTHS +
    r"\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+" + _MONTHS + r"\s+\d{4})",
    re.I,
)
_PAREN_LIFE_RE = re.compile(
    r"\(\s*(\d{1,2}\s+" + _MONTHS + r"\s+\d{4})\s*[–\-—]\s*\d{1,2}\s+" + _MONTHS + r"\s+\d{4}\s*\)",
    re.I,
)


def _born_facts(safe_results, extra: str = ""):
    """Return {'date': ..., 'place': ...} from raw search snippets.

    Wikipedia leads put dates in parentheses and drop them from short REST
    summaries, so this scans the raw result bodies before sentence cleanup.
    """
    date, place = "", ""
    raw_fulls = []
    for r in safe_results[:6]:
        raw_fulls.append(str(r.get("body") or r.get("snippet") or ""))
    combined = " . ".join(raw_fulls)
    # 1) 'born <date>' / '(born <date>)' / '(14 March 1879 - ...)'
    m = _BORN_DATE_RE.search(combined)
    if m:
        date = _clean_value(m.group(1), max_len=40)
    else:
        m = _PAREN_LIFE_RE.search(combined)
        if m:
            date = _clean_value(m.group(1), max_len=40)
    # 2) 'born <date>, <place>' / 'Birthplace <place>' / 'born in <place>'
    for body in raw_fulls:
        if not date:
            m = _BORN_DATE_RE.search(body) or _PAREN_LIFE_RE.search(body)
            if m:
                date = _clean_value(m.group(1), max_len=40)
        if date:
            # locate date inside body then read the place after it
            dm = re.search(r"(?:" + re.escape(date).replace(r"\ ", r"\s+").replace(r"\,", r",?\s*") + r")\s*(?:,|in|at|near)\s*(.+)", body, re.I)
            if dm:
                tail = dm.group(1)
                tail = re.split(r"[;(.—–]|\bdied\b|\bwas\b|\bhe\b|\bshe\b|\bage\b|\bbirthplace\b|\bas a\b|\bas an\b|\bas the\b", tail, maxsplit=1, flags=re.I)[0]
                # take up to three comma-separated place chunks
                parts = [p.strip(" .") for p in tail.split(",") if p.strip(" .")]
                cand = ", ".join(parts[:3])
                cand = _clean_value(cand, max_len=64)
                if cand and len(cand) >= 3:
                    place = cand
                    break
        mb = re.search(r"\b(?:birthplace|born in|place of birth)\s*:?\s*([A-Z][^|\n]{2,70})", body, re.I)
        if mb:
            tail = re.split(r"\b(?:Age|Birthday|Birth Sign|Height|Net Worth|Died|Nationality|Most Popular)\b|[|;]|\bas (?:a|an|the)\b", mb.group(1), maxsplit=1, flags=re.I)[0]
            cand = _clean_value(tail.strip(" ,."), max_len=64)
            if cand and len(cand) >= 3:
                place = cand
                break
    return {"date": date, "place": place}


def _extract_born_place(safe_results, extra: str):
    facts = _born_facts(safe_results, extra)
    obj = _clean_value(extra, max_len=42)
    if facts.get("place"):
        return f"{obj} was born in {facts['place']}" if obj else f"born in {facts['place']}"
    extra_words = {w for w in _fold_text(extra).split() if w not in _STOP_FOR_TOPIC}
    for s in _result_sentences(safe_results, keep_dates=True):
        low = s.lower()
        if "born" in low and any(k in low for k in (" in ", " at ", " near ")):
            if not extra_words or (extra_words & set(_fold_text(s).split())) or raw_has_name_context(safe_results, extra, s):
                return _trim_sentence(s)
    return _extract_place_sentence(safe_results, extra, born=True)


def raw_has_name_context(safe_results, extra: str, sentence: str) -> bool:
    # heuristic: if the snippet's body/title around the sentence mentions the
    # requested entity, a pronoun-leading sentence is still usable
    ew = {w for w in _fold_text(extra).split() if len(w) > 2}
    if not ew:
        return False
    joined = _fold_text(" ".join(str(r.get("body") or "") for r in safe_results[:2]))
    return bool(ew & set(joined.split()))


def _extract_number_unit(sentences, cue_words=()):
    for s in sentences:
        low = s.lower()
        for m in _NUM_UNIT_RE.finditer(s):
            num, unit = m.group(1), m.group(2).lower()
            # skip years/dates unless the unit is explicitly a measurement
            if unit == "years" and ("born" in low or re.search(r"\b(?:in|since|during|from)\s+" + re.escape(num), low)):
                continue
            if cue_words and not any(c in low for c in cue_words):
                # allow if the number/unit is near the start of a direct answer
                if m.start() > 45:
                    continue
            return num, unit, s
    return None


def _format_measure(num: str, unit: str, adj: str) -> str:
    unit = unit.lower().strip()
    if unit in ("m", "meter", "meters", "metre", "metres"):
        unit = "meters"
    elif unit in ("km", "kilometer", "kilometers", "kilometre", "kilometres"):
        unit = "km"
    elif unit in ("mi", "mile", "miles"):
        unit = "miles"
    elif unit in ("ft", "foot", "feet"):
        unit = "feet"
    elif unit in ("kilogram", "kilograms", "kg"):
        unit = "kg"
    elif unit in ("pound", "pounds", "lb", "lbs"):
        unit = "pounds"
    if adj == "far":
        return f"{num} {unit} away"
    if adj == "old":
        return f"{num} {unit} old"
    if adj in ("tall", "high", "long", "deep", "wide", "big", "heavy", "fast"):
        return f"{num} {unit} {adj}"
    return f"{num} {unit}"


def _extract_age(safe_results, extra: str):
    ent = _clean_value(extra, max_len=42)
    sentences = _result_sentences(safe_results, keep_dates=True)
    # Earth / universe style: '4.54 billion years old'
    for s in sentences:
        low = s.lower()
        m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(?:(?:±|\+/-)\s*[\d.]+\s*)?(billion|million|thousand)?\s*years(?:\s+old)?", s, re.I)
        if m and any(k in low for k in ("age is", "aged", "years old", "estimated to be", "about ")):
            # avoid 'born ... years ago' / historical durations
            if re.search(r"\b(?:in|from|for|since)\s+\d{3,4}\b", low) and not m.group(2):
                continue
            num = m.group(1)
            mag = (" " + m.group(2).lower()) if m.group(2) else ""
            return f"{ent} is {num}{mag} years old" if ent else f"{num}{mag} years old"
    # Person: birth date from bio, age computed on the host clock
    for s in sentences:
        md = _DATE_RE.search(s)
        if md:
            datestr = md.group(0).replace(",", "")
            age = _age_from_date_string(datestr)
            if age is not None and ("born" in s.lower() or len(sentences) <= 3):
                return f"{ent} is {age} years old" if ent else f"{age} years old"
    # fallback: direct 'X years old' / 'age of X is ...'
    for s in sentences:
        m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(billion|million|thousand)?\s*years?\s+old", s, re.I)
        if m:
            mag = (" " + m.group(2).lower()) if m.group(2) else ""
            return f"{ent} is {m.group(1)}{mag} years old" if ent else f"{m.group(1)}{mag} years old"
    return ""


def _age_from_date_string(datestr: str):
    s = re.sub(r"\s+", " ", str(datestr or "").replace(",", " ")).strip()
    now = datetime.datetime.now()
    for fmt in ("%d %B %Y", "%B %d %Y", "%d %b %Y", "%b %d %Y", "%Y"):
        try:
            d = datetime.datetime.strptime(s, fmt)
            years = now.year - d.year - ((now.month, now.day) < (d.month, d.day))
            if 0 <= years <= 130:
                return years
            return None
        except Exception:
            continue
    return None


def _extract_population(safe_results, extra: str):
    place = _clean_value(extra, max_len=42)
    sentences = _result_sentences(safe_results, keep_dates=True)
    for s in sentences:
        low = s.lower()
        # 'population of 66,792,845' / '66,792,845 people lived' / 'over 41 million'
        m = re.search(r"(?:population|pop\.?)\s+(?:of\s+|is\s+|was\s+|around\s+|about\s+|over\s+)?(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand)?", low)
        if not m:
            m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand)?\s+(?:people|inhabitants|residents)\b", low)
        if not m:
            m = re.search(r"(?:over|about|around|nearly|more than)\s+(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand)\s+(?:people|inhabitants|residents)", low)
        if m:
            num = m.group(1)
            mag = (" " + m.group(2)) if (m.lastindex and m.lastindex >= 2 and m.group(2)) else ""
            # spell output: 'the population of france is 66,792,845'
            if place:
                return f"the population of {place} is {num}{mag}"
            return f"the population is {num}{mag}"
    return ""


def _extract_capital(safe_results, extra: str):
    place = _clean_value(extra, max_len=36)
    for s in _result_sentences(safe_results, keep_dates=True):
        low = s.lower()
        # 'Ottawa ... is the capital (city) of Canada' / 'Paris is the capital of France'
        m = re.search(r"^((?:[A-Z][\w'’\-\.]*)(?:\s+(?:[A-Z][\w'’\-\.]*)){0,3})\b[^.]{0,80}?\b(?:is|was)\s+(?:the\s+)?capital\b[^.]{0,60}?\b(?:of\s+)?" + re.escape(place) + r"\b", s, re.I)
        if m:
            city = _clean_value(m.group(1), max_len=32)
            if city:
                return city
        m2 = re.search(r"\bcapital\s+(?:city\s+)?of\s+" + re.escape(place) + r"\s+(?:is|was)\s+((?:[A-Z][\w'’\-\.]*)(?:\s+(?:[A-Z][\w'’\-\.]*)){0,3})", s, re.I)
        if m2:
            city = _clean_value(m2.group(1), max_len=32)
            if city:
                return city
        # 'Paris, city and capital of France'
        m3 = re.search(r"\b([A-Z][\w'’\-]+)(?:\s+[A-Z][\w'’\-]+){0,2}\s*,?\s+(?:city\s+and\s+)?capital(?:\s+city)?\s+(?:of\s+)?" + re.escape(place) + r"\b", s, re.I)
        if m3:
            city = _clean_value(m3.group(1), max_len=32)
            if city:
                return city
    # Last resort: a result that plainly says "<City> is the capital ...".
    # This also keeps behaviour graceful when the queried place token is not
    # repeated in the returned snippet.
    for s in _result_sentences(safe_results, keep_dates=True):
        m4 = re.search(r"^((?:[A-Z][\w'’\-\.]*)(?:\s+(?:[A-Z][\w'’\-\.]*)){0,3})\b[^.]{0,80}?\b(?:is|was)\s+(?:the\s+)?capital\b", s, re.I)
        if m4:
            city = _clean_value(m4.group(1), max_len=32)
            if city:
                return city
    return ""


def _extract_when_value(safe_results, extra: str, kind: str):
    qlow = _fold_text(extra)
    obj = _clean_value(extra, max_len=48)
    sentences = _result_sentences(safe_results, keep_dates=True)
    if kind == "when_born":
        facts = _born_facts(safe_results, extra)
        if facts.get("date"):
            return f"{obj} was born on {facts['date']}" if obj else facts["date"]
        # Prefer a full birth date; include place if sentence has it naturally.
        for s in sentences:
            low = s.lower()
            if "born" in low and (" in " in low or _DATE_RE.search(s)):
                if not (set(_fold_text(s).split()) & set(qlow.split())) and not raw_has_name_context(safe_results, extra, s):
                    continue
                md = _DATE_RE.search(s)
                if md:
                    return f"{obj} was born on {_clean_value(md.group(0), max_len=40)}" if obj else _clean_value(s, max_len=96)
                return _trim_sentence(s)
        for s in sentences:
            md = _DATE_RE.search(s)
            if md:
                return f"{obj} was born on {_clean_value(md.group(0), max_len=40)}" if obj else _clean_value(s, max_len=96)
    # generic when/date-directed extraction
    best = ""
    for s in sentences:
        low = s.lower()
        if not re.search(r"\b(?:in|on|since|from|during|built|founded|created|invented|discovered|written|painted|born)\b", low):
            continue
        md = _DATE_RE.search(s)
        yr = _YEAR_RE.search(s)
        if not (md or yr):
            continue
        # prefer sentence containing a word from the subject
        overlap = set(_fold_text(s).split()) & set(qlow.split())
        # subject may not be in summary sentence; accept direct construction/birth cues
        cue = re.search(r"\b(built|constructed|founded|created|invented|discovered|written|painted|born|completed|opened)\b[^.]{0,60}?\b(?:in|from|on|between|during)?\s*((?:1[0-9]{3}|20[0-9]{2})(?:\s*(?:to|and|-|–)\s*(?:1[0-9]{3}|20[0-9]{2}))?)", s, re.I)
        if cue:
            verb = cue.group(1).lower()
            when = cue.group(2)
            if len(when) == 4 or " " in when or "-" in when:
                if obj:
                    return f"{obj} was {verb} {('from ' + when) if (' to ' in when or '-' in when or '–' in when) else ('in ' + when)}"
                return _clean_value(s, max_len=96)
        if overlap or re.search(r"\b(is named|it is|the tower|the book|the play|the city|the country)\b", low):
            if yr:
                best = _trim_sentence(s)
                break
    if best:
        return best
    # last resort: any sentence with a year, else bare year
    for s in sentences:
        yr = _YEAR_RE.search(s)
        if yr:
            return _trim_sentence(s)
    return ""


def _extract_who_did(kind: str, extra: str, safe_results):
    verb = kind.split("_", 1)[1].replace("_", " ") if "_" in kind else "made"
    obj = _clean_value(extra, max_len=42)
    sentences = _result_sentences(safe_results, keep_dates=True)
    # look for a sentence naming the creator next to 'by' / active verb
    by_pat = re.compile(r"\bby\s+((?:[A-Z][\w'’\-\.]*|[A-Z]\.)(?:\s+(?:[A-Z][\w'’\-\.]*|[A-Z]\.)){0,4})")
    active_pat = re.compile(r"^((?:[A-Z][\w'’\-\.]*|[A-Z]\.)(?:\s+(?:[A-Z][\w'’\-\.]*|[A-Z]\.)){0,4})\s+(?:wrote|invented|discovered|painted|composed|founded|created|built|directed|designed|produced|made|developed|sang|performed)\b")
    cue_words = {
        "wrote": ("written by", "by", "author", "wrote"),
        "authored": ("authored by", "written by", "author", "by"),
        "invented": ("invented by", "inventor", "credited with", "invented"),
        "discovered": ("discovered by", "discoverer", "credited with", "discovered"),
        "painted": ("painted by", "painting by", "artist", "by"),
        "composed": ("composed by", "composer", "by"),
        "founded": ("founded by", "founder", "by"),
        "created": ("created by", "creator", "by"),
        "built": ("built by", "designed by", "architect", "by"),
        "directed": ("directed by", "director", "by"),
        "designed": ("designed by", "designer", "architect", "by"),
        "produced": ("produced by", "producer", "by"),
        "made": ("made by", "creator", "by"),
        "developed": ("developed by", "developer", "by"),
    }.get(verb, ("by", ""))
    obj_words = set(_fold_text(extra).split())
    for s in sentences:
        low = s.lower()
        if "?" in s or re.match(r"^(?:who|what|which|when|where|why|how|is|are|was|were|did|does|do|can)\b", low):
            continue
        # active voice: 'William Shakespeare wrote Hamlet'
        m = active_pat.match(s)
        if m:
            name = _person_name_from_text(m.group(1))
            if name:
                return f"{name} {verb} {obj}" if obj else f"{name} {verb} it"
        # '<Name> is credited with inventing X' / '<Name> is the inventor of X'
        mcred = re.search(r"\b((?:[A-Z][\w'’\-]+)(?:\s+(?:[A-Z][\w'’\-]+)){1,4})\s+(?:is|was)\s+(?:credited with|known for|famous for|the\s+(?:inventor|discoverer|author|writer|creator|founder|painter|composer|director|designer|producer))", s)
        if mcred:
            name = _person_name_from_text(mcred.group(1))
            if name:
                return f"{name} {verb} {obj}" if obj else f"{name} {verb} it"
        if any(c in low for c in cue_words):
            m = by_pat.search(s)
            if m:
                name = _person_name_from_text(m.group(1))
                if name and name not in ("the", "a", "an"):
                    # direct bio summary is more readable as a full sentence
                    if obj and any(w in low for w in ("written", "painted", "composed", "directed", "produced", "created", "designed", "built", "founded", "invented", "discovered", "made")):
                        cand = _trim_sentence(s)
                        if cand:
                            return cand
                    return f"{name} {verb} {obj}" if obj else f"{name} {verb} it"
        if obj_words and (obj_words & set(_fold_text(s).split())) and not extras_ignore(low):
            # if sentence itself explains the work, use it when it has a creator cue
            if any(c in low for c in cue_words):
                cand = _trim_sentence(s)
                if cand:
                    return cand
    # Last resort for invention/discovery questions: if a result is clearly
    # the person's biography and its lead calls them inventor/discoverer/...,
    # return that lead sentence (it answers "who ...").
    noun_map = {"wrote": "writer", "authored": "writer", "invented": "inventor",
                "discovered": "discoverer", "painted": "painter", "composed": "composer",
                "founded": "founder", "created": "creator", "built": "architect",
                "directed": "director", "designed": "designer", "produced": "producer",
                "made": "creator", "developed": "developer"}
    noun = noun_map.get(verb, "")
    if noun:
        for r in safe_results[:4]:
            title = str(r.get("title") or "")
            pname = _person_name_from_text(title)
            if not pname or len(pname.split()) < 2:
                continue
            for s in _result_sentences([r], keep_dates=True):
                low = s.lower()
                if noun in low and re.search(r"\b(is|was)\b", low) and "?" not in s:
                    cand = _trim_sentence(s, max_len=104)
                    if cand and noun in cand:
                        return cand
    return ""


def extras_ignore(low: str) -> bool:
    return any(w in low for w in ("may refer to", "look up", "wikipedia", "disambiguation"))


def _extract_superlative(safe_results, extra: str):
    words = _fold_text(extra).split()
    super_word = words[0] if words else "largest"
    rest = " ".join(words[1:]).strip()
    sup_re = r"\b(?:highest|tallest|largest|longest|smallest|oldest|fastest|deepest)\b"
    # Prefer a sentence that names the winning entity.
    pat = re.compile(r"^((?:[A-Z][\w'’\-\.]*)(?:\s+(?:[A-Z][\w'’\-\.]*)){0,4})\s+(?:is|was)\s+(?:the\s+)?(?:world\s+s\s+|world\s+|the\s+)?(?:" + re.escape(super_word) + r"|[a-z]+est|[a-z]+est\s+[a-z]+|most\s+[a-z]+)\b")
    good_s, list_s = [], []
    for r in safe_results[:5]:
        rtitle = str(r.get("title") or "").lower()
        bucket = list_s if (rtitle.startswith(("list of ", "lists of ")) or "list of " in rtitle[:24]) else good_s
        for s in _split_raw_sentences(str(r.get("body") or r.get("snippet") or "")):
            if not _BOILERPLATE_RE.search(s.lower()):
                bucket.append(s)
    sentences = good_s + list_s
    for s in sentences:
        if pat.match(s):
            cand = _trim_sentence(s, max_len=104)
            if cand and "list of" not in cand[:16] and "may refer" not in cand and "superlative" not in cand:
                return cand
    # Prefer sentences containing the exact superlative asked for.
    for want_exact in (True, False):
        for s in sentences:
            low = s.lower()
            if low.startswith(("this is a list", "the following is a list", "this article is a list", "list of ")):
                continue
            if rest and rest.split()[0] not in low and not any(w in low for w in ("mount", "everest", "sahara", "nile", "amazon", "pacific")):
                if (super_word not in low) if want_exact else (not re.search(sup_re, low)):
                    continue
            hit = (super_word in low) if want_exact else bool(re.search(sup_re, low))
            if hit:
                cand = _trim_sentence(s, max_len=104)
                if cand and "superlative" not in cand and "may refer" not in cand and "list of" not in cand[:16]:
                    return cand
    return ""


def _extract_define_value(safe_results, extra: str):
    """Return a definitional raw sentence/predicate for 'define X' lookups."""
    term = _clean_value(extra, max_len=44)
    tlow = _fold_text(extra)
    sentences = _result_sentences(safe_results, keep_dates=True)
    # Prefer a sentence of the form 'X is/are ...' or 'X means ...'
    for s in sentences:
        low = s.lower()
        if tlow and tlow in low and re.search(r"\b(is|are|was|were|means|refers to)\b", low):
            return _trim_sentence(s, max_len=104)
    for s in sentences:
        if re.search(r"\b(means|refers to|is defined as|is called)\b", s.lower()):
            return _trim_sentence(s, max_len=104)
    return _trim_sentence(sentences[0], max_len=104) if sentences else ""


def _extract_generic_value(safe_results, query: str, user_question: str, kind: str = "generic", extra: str = ""):
    """Pick a compact answer sentence for open-ended web questions."""
    sentences = _result_sentences(safe_results, keep_dates=True)
    if not sentences:
        return ""
    # Why/how questions: prefer a sentence explaining the mechanism/reason.
    qlow = _fold_text(user_question or query)
    if re.search(r"^why\b", qlow):
        for s in sentences:
            low = s.lower()
            if any(k in low for k in ("because", "due to", "caused by", "as a result", "in order to", "so that", "reason")):
                return _trim_sentence(s, max_len=104)
    if re.search(r"^how\b", qlow):
        for s in sentences:
            low = s.lower()
            if any(k in low for k in (" by ", " through ", " using ", " process", " works", " occurs", " happens", " first ", " then ", " can be", " is done")):
                if len(s.split()) >= 5:
                    return _trim_sentence(s, max_len=104)
    # 'what is' / 'tell me about' / generic: lead sentence is usually the best.
    def worth_sentence(s: str) -> bool:
        low = s.lower().strip()
        if extras_ignore(low) or "look up" in low:
            return False
        if s.strip().endswith("?") or "?" in s and s.count("?") >= 1 and len(s.split()) < 9:
            return False
        if low.startswith(("so ", "and ", "but ", "or ", "also ")):
            return False
        if len(s.split()) < 4:
            return False
        return True
    for s in sentences[:5]:
        if worth_sentence(s):
            return _trim_sentence(s, max_len=104)
    return _trim_sentence(sentences[0], max_len=104)


def _extract_web_value(kind: str, extra: str, query: str, user_question: str, safe_results):
    """Extract a raw value string for the tuple 'web <topic> : <value>'."""
    safe = _safe_results(safe_results)

    if kind == "weather":
        combined = " ".join(str(r.get("body") or "") for r in safe)
        low = combined.lower()
        for w in ("thunderstorm", "sunny", "cloudy", "overcast", "showers", "rainy", "rain",
                  "snowy", "snow", "windy", "foggy", "fog", "storm", "clear", "cold", "warm", "hot"):
            if re.search(r"\b" + w + r"\b", low):
                return _clean_value(w)
        m = re.search(r"(-?\d{1,2})\s*(?:°|degrees?)?\s*c\b", low)
        if m:
            return _clean_value(m.group(1) + " degrees")
        return ""

    if kind == "price":
        combined = " ".join(str(r.get("body") or "") for r in safe)
        m = re.search(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)", combined)
        if not m:
            m = re.search(r"\b([0-9][0-9,]{2,}(?:\.[0-9]+)?)\b", combined)
        if m:
            return _clean_value(m.group(1).replace(",", "").split(".")[0], max_len=32)
        return ""

    if kind == "capital" and extra:
        val = _extract_capital(safe, extra)
        return _clean_value(val, max_len=48) if val else ""

    if kind == "population" and extra:
        val = _extract_population(safe, extra)
        return _clean_value(val, max_len=96) if val else ""

    if kind == "who_role_single" and extra:
        val = _extract_role_name(safe, extra)
        return _clean_value(val, max_len=48) if val else ""

    if kind in ("who_role", "who_role_past") and extra:
        # Full bio sentence: 'emmanuel macron is a french politician who has
        # served as president of france...' -> model says '<name>.'
        val = _extract_bio_sentence(safe, extra)
        if val:
            return _clean_value(val, max_len=110)
        name = _extract_role_name(safe, extra)
        if name:
            verb = "was" if kind == "who_role_past" else "is"
            return _clean_value(f"{name} {verb} the {extra}", max_len=110)
        return ""

    if kind == "who" and extra:
        val = _extract_bio_sentence(safe, extra)
        return _clean_value(val, max_len=110) if val else ""

    if kind == "where" and extra:
        val = _extract_place_sentence(safe, extra)
        return _clean_value(val, max_len=104) if val else ""

    if kind == "where_born" and extra:
        val = _extract_born_place(safe, extra)
        return _clean_value(val, max_len=104) if val else ""

    if kind == "when_born" and extra:
        val = _extract_when_value(safe, extra, kind)
        return _clean_value(val, max_len=104) if val else ""

    if kind == "when" and extra:
        val = _extract_when_value(safe, extra, kind)
        return _clean_value(val, max_len=104) if val else ""

    if kind == "how_old" and extra:
        val = _extract_age(safe, extra)
        return _clean_value(val, max_len=80) if val else ""

    if kind in ("how_tall", "how_high", "how_big", "how_long", "how_far",
                "how_heavy", "how_fast", "how_deep", "how_wide") and extra:
        adj = kind.split("_", 1)[1]
        cues = {
            "tall": ("tall", "height", "high"), "high": ("high", "height", "elevation"),
            "big": ("big", "large", "size", "area", "wide"), "long": ("long", "length"),
            "far": ("far", "distance", "away", "from"), "heavy": ("heavy", "weight", "mass"),
            "fast": ("fast", "speed"), "deep": ("deep", "depth"), "wide": ("wide", "width"),
        }.get(adj, (adj,))
        nu = _extract_number_unit(_result_sentences(safe, keep_dates=True), cue_words=cues)
        if nu:
            num, unit, _s = nu
            phrase = _format_measure(num, unit, adj)
            ent = _clean_value(extra, max_len=44)
            return _clean_value(f"{ent} is {phrase}" if ent else phrase, max_len=88)
        # fallback: sentence containing a number
        for s in _result_sentences(safe, keep_dates=True):
            if re.search(r"\d", s):
                return _clean_value(_trim_sentence(s, max_len=100), max_len=100)
        return ""

    if kind == "how_many" and extra:
        ent_words = set(_fold_text(extra).split())
        for s in _result_sentences(safe, keep_dates=True):
            low = s.lower()
            if re.search(r"\d", s) and (not ent_words or (ent_words & set(_fold_text(s).split()))):
                cand = _trim_sentence(s, max_len=100)
                if cand:
                    return _clean_value(cand, max_len=100)
        # fallback: any number sentence
        for s in _result_sentences(safe, keep_dates=True):
            if re.search(r"\d", s):
                return _clean_value(_trim_sentence(s, max_len=100), max_len=100)
        return ""

    if kind == "how_much" and extra:
        for s in _result_sentences(safe, keep_dates=True):
            m = re.search(r"\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)", s)
            if m and (set(_fold_text(extra).split()) & set(_fold_text(s).split()) or "$" in s):
                return _clean_value(_trim_sentence(s, max_len=100), max_len=100)
        return ""

    if kind == "define" and extra:
        val = _extract_define_value(safe, extra)
        return _clean_value(val, max_len=110) if val else ""

    if kind == "news":
        if safe:
            title = strip_pub_dates(str(safe[0].get("title") or ""))
            title = re.split(r"\s+[-|–]\s+|\s*\|\s*|\s+-\s+", title)[0]
            title = re.sub(r"\b(wikipedia|reuters|bbc|cnn|news|latest|today)\b", " ", title, flags=re.I)
            val = _sanitize_slot(title, max_len=60)
            if val:
                return val
        return ""

    if kind == "what_superlative" and extra:
        val = _extract_superlative(safe, extra)
        if val:
            return _clean_value(val, max_len=110)
        # fall through to generic (first sentence)

    if kind.startswith("who_"):
        val = _extract_who_did(kind, extra, safe)
        if val:
            return _clean_value(val, max_len=110)
        # Never fall back to the object's generic definition for a 'who did'
        # question: no-data is better than answering the wrong thing.
        return ""

    # generic extraction: compact first/lead sentence from the best result
    val = _extract_generic_value(safe, query, user_question, kind=kind, extra=extra)
    return _clean_value(val, max_len=110) if val else ""


def _open_meteo_weather(place: str) -> str:
    try:
        geo_base = "https://geocoding-api." + "open-meteo.com"
        wx_base = "https://api." + "open-meteo.com"
        q = urllib.parse.quote(place.strip())
        url = urllib.parse.urljoin(geo_base, f"/v1/search?name={q}&count=5&language=en&format=json")
        with urllib.request.urlopen(url, timeout=1.2) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        hits = data.get("results") or []
        if not hits and " " in place.strip():
            # Try city name + match state/country from admin1/country
            toks = place.strip().lower().split()
            city_q = urllib.parse.quote(toks[0])
            url2 = urllib.parse.urljoin(geo_base, f"/v1/search?name={city_q}&count=10&language=en&format=json")
            with urllib.request.urlopen(url2, timeout=1.2) as resp2:
                hits2 = json.loads(resp2.read().decode("utf-8", errors="replace")).get("results") or []
            reg = " ".join(toks[1:])
            matched = [h for h in hits2 if reg in (str(h.get("admin1", "")) + " " + str(h.get("country", ""))).lower()]
            hits = matched or hits2
        if not hits:
            return ""
        h = hits[0]
        lat, lon = h["latitude"], h["longitude"]
        wurl = urllib.parse.urljoin(wx_base, f"/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,weather_code&temperature_unit=fahrenheit")
        with urllib.request.urlopen(wurl, timeout=1.2) as wresp:
            cur = json.loads(wresp.read().decode("utf-8", errors="replace")).get("current") or {}
        temp = cur.get("temperature_2m")
        code = int(cur.get("weather_code", 0))
        cond = "clear" if code == 0 else ("cloudy" if code in (1, 2, 3, 45, 48) else ("rainy" if code < 70 else "snowy"))
        name = str(h.get("name") or "").strip()
        region = str(h.get("admin1") or "").strip()
        country = str(h.get("country") or "").strip()
        extra_loc = region if (region and region.lower() != name.lower()) else country
        loc = f"{name} {extra_loc}".strip() if extra_loc.lower() != name.lower() else name
        if temp is not None:
            return _clean(f"{int(round(float(temp)))} degrees fahrenheit and {cond} in {loc}", max_tokens=16, max_chars=100)
    except Exception:
        pass
    return ""


def _clean_predicate_phrase(raw_text: str, max_chars: int = 84) -> str:
    s = _clean_web_sentence(str(raw_text or ""))
    w_list = _norm_mem_field(s, max_chars, allow_colon=False).rstrip(" .").split()
    while len(w_list) > 2 and w_list[-1] in ("a", "an", "the", "of", "in", "on", "to", "for", "with", "by", "and", "or"):
        w_list.pop()
    return " ".join(w_list)


def _simple_short_def(term: str, max_chars: int = 28) -> str:
    """Fetch a short encyclopedic predicate phrase for a term (raw tool text)."""
    t = re.sub(r"^(?:what\s+is|what\s+are|who\s+is|define|explain)\s+(?:a\s+|an\s+|the\s+)?", "", term.strip().rstrip("?!."), flags=re.I).strip()
    t = re.sub(r"\s+(?:is|are)$", "", t, flags=re.I).strip()
    if not t:
        return ""
    tlow = t.lower()
    pat_term = re.compile(r"\b" + re.escape(tlow) + r"(?:s|es)?\b[^.]*?\b(?:is|are)\b\s+(.+)", re.I)
    for host in ("simple.wikipedia.org", "en.wikipedia.org"):
        try:
            slug = urllib.parse.quote(t.replace(" ", "_"))
            url = "https://" + host + "/api/rest_v1/page/summary/" + slug
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=1.3) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if data.get("type") == "disambiguation":
                continue
            ext = _clean_web_sentence(str(data.get("extract") or ""))
            if not ext:
                continue
            first = re.split(r"(?<=[.!?])\s+", ext, maxsplit=1)[0]
            m = pat_term.search(first)
            if m:
                pred = m.group(1)
            else:
                m2 = re.search(r"\b(?:is|are)\b\s+(.+)", first, re.I)
                if not m2:
                    continue
                pred = m2.group(1)
            pred = _clean_predicate_phrase(pred, max_chars=max_chars)
            if len(pred.split()) >= 2 and tlow not in pred.split():
                return pred
        except Exception:
            continue
    return ""


def _wiki_summary_fallback(topic: str) -> str:
    slug = urllib.parse.quote(topic.strip().replace(" ", "_"))
    if not slug:
        return ""
    for host in ("en.wikipedia.org", "simple.wikipedia.org"):
        try:
            url = "https://" + host + "/api/rest_v1/page/summary/" + slug
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            if data.get("type") == "disambiguation":
                continue
            extract = _clean_web_sentence(str(data.get("extract") or ""))
            if extract:
                return extract
        except Exception:
            continue
    return ""

def _fit_ctx_value(topic_text: str, value: str, max_len: int) -> tuple:
    """Fit 'web <topic> : <value>' inside max_len on clean word boundaries."""
    prefix = f"web {topic_text} : "
    limit = max(12, max_len - len(prefix))
    v = value.strip()
    if len(v) > limit:
        cut = v[:limit]
        sp = cut.rfind(" ")
        if sp >= max(8, limit // 2):
            cut = cut[:sp]
        v = cut.strip()
    ctx = prefix + v
    if len(ctx) > max_len:
        short_topic = _clean_value(topic_text, max_len=max(8, max_len - len(v) - 10))
        if short_topic:
            ctx = f"web {short_topic} : {v}"
    return ctx, v


def choose_ctx(query: str, results, max_len: int = MAX_CTX_CHARS, user_question: str = ""):
    """Pick a safe result and synthesize a raw web tuple: 'web <topic> : <value>'."""
    safe_results = _safe_results(results)
    topic, kind, extra = _canonical_web_topic(query, user_question)
    if kind == "weather" and extra:
        place = re.sub(r"[^a-z0-9 ]+", " ", str(extra).lower()).strip()
        place = " ".join(w for w in place.split() if w not in ("the", "in", "for", "at", "of"))
        if place and place not in ("today", "now", "outside"):
            om = _open_meteo_weather(place)
            if om and not check_safety(om)[0]:
                topic_text = "weather " + _clean(place, 3, 24)
                ctx, _v = _fit_ctx_value(topic_text, _clean_value(om, max_len=100), max_len)
                return ctx, {"title": place, "body": om}
    if not safe_results:
        return None, None
    topic_text = _web_topic_text(topic, kind, extra)
    value = _extract_web_value(kind, extra, query, user_question, safe_results)
    if not value:
        return None, None
    ctx, value = _fit_ctx_value(topic_text, value, max_len)
    if len(ctx) <= len(f"web {topic_text} : ") or not value:
        return None, None
    if check_safety(ctx)[0] or not ctx.strip():
        return None, None
    # Answer verification: for generic results only, the extracted value must
    # touch at least one content word from the user's question (allow simple
    # plural/verb stem differences: holes/hole, stars/star, ...).
    if kind == "generic":
        uq_words = set(re.findall(r"[a-z0-9]{3,}", str(user_question or "").lower()))
        uq_words -= _CTX_STOPWORDS
        vl = value.lower()
        if uq_words and not any((w in vl) or (len(w) >= 5 and w[:4] in vl) for w in uq_words):
            # Accept values that begin with the queried phrase too.
            qwords = set(re.findall(r"[a-z0-9]{3,}", _fold_text(query)))
            qwords -= _CTX_STOPWORDS
            if not any((w in vl) or (len(w) >= 5 and w[:4] in vl) for w in qwords):
                return None, None
    return ctx, safe_results[0]


def _clean(t, max_tokens=14, max_chars=82) -> str:
    return ' '.join(re.findall(r'[a-z0-9]+', str(t).lower())[:max_tokens])[:max_chars].strip()


def build_ctx(query: str, results, user_question: str = ""):
    ctx, chosen = choose_ctx(query, results, user_question=user_question)
    if ctx is None:
        return "no data.", None
    return ctx, chosen


# ---------------------------------------------------------------------------
# Persistent memory store, learned words, fact capture/recall, live clock
# ---------------------------------------------------------------------------
_KEYWORD_PAD = ["good", "nice", "real", "old", "great", "thing", "world", "natural", "smart", "kind", "funny", "happy", "cold", "tiny"]

_CATEGORY_HINTS = [
    ("animal", r"\b(animal|fish|bird|mammal|dog|cat|pet|creature|insect|reptile|species|wildlife|fish|shark|whale)\b"),
    ("food", r"\b(food|fruit|vegetable|meal|dish|drink|eat|edible|plant|nut|seed|bread|cheese|meat|snack|cook|bake|cuisine|sweet|tasty)\b"),
    ("person", r"\b(person|human|people|man|woman|child|leader|scientist|author|artist|singer|actor|inventor|politician|friend)\b"),
    ("place", r"\b(place|city|town|country|nation|continent|region|area|location|building|mountain|capital|land|world|street|room)\b"),
    ("computer", r"\b(computer|software|hardware|code|program|application|app|browser|device|machine|data|network|internet|robot|server|system|file)\b"),
    ("science", r"\b(science|physics|chemistry|biology|energy|force|mass|matter|process|phenomenon|natural|gravity|atom|cell|light)\b"),
    ("feeling", r"\b(feeling|emotion|mood|happy|sad|fear|joy|love|angry|worry|proud)\b"),
    ("water", r"\b(water|liquid|ocean|sea|river|lake|rain|ice|steam|vapor|wet)\b"),
    ("color", r"\b(color|colour|hue|shade|red|blue|green|yellow|black|white|light)\b"),
    ("number", r"\b(number|math|count|value|equation|geometry|algebra|quantity|digit)\b"),
    ("sound", r"\b(sound|music|voice|melody|song|noise|audio)\b"),
    ("star", r"\b(star|planet|moon|sun|space|galaxy|orbit)\b"),
    ("virus", r"\b(virus|disease|infection|malware|germ)\b"),
    ("robot", r"\b(robot|bot|machine|automation)\b"),
    ("life", r"\b(life|living|body|alive|organ|health|grow)\b"),
    ("idea", r"\b(idea|thought|plan|reason|concept|belief|dream)\b"),
    ("word", r"\b(word|language|name|term|speech|text|letter)\b"),
    ("truth", r"\b(truth|fact|real|true|honest)\b"),
    ("work", r"\b(work|job|task|action|tool|help)\b"),
    ("thing", r"\b(thing|object|item|tool|substance|material)\b"),
]

_DESCRIPTOR_CUES = [
    ("sweet", "good"), ("tasty", "good"), ("delicious", "good"), ("edible", "good"),
    ("useful", "good"), ("important", "good"), ("easy", "good"), ("simple", "good"),
    ("large", "great"), ("huge", "great"), ("giant", "great"), ("amazing", "great"),
    ("smart", "smart"), ("intelligent", "smart"), ("clever", "smart"),
    ("friendly", "kind"), ("gentle", "kind"), ("caring", "kind"),
    ("funny", "funny"), ("amusing", "funny"),
    ("happy", "happy"), ("glad", "happy"), ("joyful", "happy"),
    ("cold", "cold"), ("freezing", "cold"), ("frozen", "cold"), ("icy", "cold"),
    ("tiny", "tiny"), ("small", "tiny"), ("little", "tiny"), ("mini", "tiny"),
    ("ancient", "old"), ("old", "old"),
    ("natural", "natural"), ("wild", "natural"),
    ("real", "real"), ("alive", "real"), ("living", "real"),
    ("sick", "sick"), ("ill", "sick"), ("bad", "sick"),
    ("dangerous", "crazy"), ("wild", "crazy"), ("strange", "weird"), ("odd", "weird"),
    ("hard", "hard"), ("difficult", "hard"), ("complex", "hard"),
    ("beautiful", "pretty"), ("cute", "pretty"), ("nice", "nice"), ("good", "good"),
]

_CATEGORY_DESCRIPTORS = {
    "animal": ["smart", "kind", "good", "funny", "happy"],
    "food": ["good", "nice", "great", "cold", "tiny"],
    "person": ["kind", "smart", "funny", "good", "happy"],
    "place": ["old", "real", "good", "great", "nice"],
    "computer": ["smart", "tiny", "good", "real", "natural"],
    "science": ["natural", "real", "good", "great", "smart"],
    "feeling": ["happy", "sad", "kind", "good", "real"],
    "water": ["cold", "good", "natural", "real", "nice"],
    "color": ["nice", "good", "happy", "real", "cool"],
    "number": ["great", "good", "real", "smart", "old"],
    "sound": ["happy", "nice", "good", "real", "funny"],
    "star": ["great", "old", "real", "good", "natural"],
    "virus": ["tiny", "weird", "sick", "crazy", "real"],
    "robot": ["smart", "good", "real", "tiny", "kind"],
    "life": ["good", "real", "kind", "happy", "old"],
    "idea": ["good", "real", "smart", "kind", "old"],
    "word": ["good", "real", "old", "nice", "kind"],
    "truth": ["real", "good", "old", "sure", "nice"],
    "work": ["good", "real", "hard", "nice", "great"],
    "thing": ["weird", "funny", "good", "real", "great"],
}


def is_valid_keyword_list(value) -> bool:
    if not isinstance(value, str):
        return False
    v = value.strip()
    if not v or re.search(r"[^a-z ]", v):
        return False
    toks = v.split()
    if not (6 <= len(toks) <= 10):
        return False
    return all(t in VOCAB_WORDS for t in toks)


def load_memory(path: str = MEMORY_JSON_PATH) -> dict:
    data = {
        "birthdate": DEFAULT_BIRTHDATE,
        "learned_words": {},
        "facts": {},
        "mood_state": {},
    }
    changed = False
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                if isinstance(raw.get("birthdate"), str) and raw["birthdate"].strip():
                    data["birthdate"] = raw["birthdate"].strip()
                if isinstance(raw.get("learned_words"), dict):
                    for k, v in raw["learned_words"].items():
                        kk = str(k).strip().lower()
                        vv = _norm_mem_field(v, UNO_MEM_VSZ, allow_colon=False)
                        if kk and vv:
                            data["learned_words"][kk] = vv
                        else:
                            changed = True
                if isinstance(raw.get("facts"), dict):
                    for k, v in raw["facts"].items():
                        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                            data["facts"][k.strip()] = v.strip()
                if isinstance(raw.get("mood_state"), dict):
                    data["mood_state"] = dict(raw["mood_state"])
            else:
                changed = True
        except Exception:
            pass
    if changed:
        try:
            save_memory_file(data, path)
        except Exception:
            pass
    return data


def save_memory_file(data: dict, path: str = MEMORY_JSON_PATH):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _format_birthdate_mem(birthdate_str: str) -> str:
    try:
        dt = datetime.date.fromisoformat(birthdate_str.strip())
        return f"born {dt.month:02d} {dt.day:02d} {dt.year:04d}"
    except Exception:
        return "born 12 15 2026"


UNO_MEM_SLOTS = 12
UNO_MEM_KSZ = 31
UNO_MEM_VSZ = 47


def _norm_mem_field(text, max_len: int, allow_colon: bool = True) -> str:
    """Normalise one EEPROM key/value to the Uno's serial character set."""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    allowed_punct = " ?:,!.@[]" if allow_colon else " ?,.!@[]"
    out = "".join(ch if ch.isascii() and (ch.isalnum() or ch in allowed_punct) else " "
                  for ch in s)
    out = re.sub(r" +", " ", out).strip()
    if len(out) <= max_len:
        return out
    cut = out[:max_len]
    if max_len < len(out) and out[max_len] != " " and " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" :,.!?").strip()


def _fit_mem_words(text: str, max_len: int) -> str:
    s = _norm_mem_field(text, max_len * 2)
    if len(s) <= max_len:
        return s
    parts = []
    for w in s.split():
        cand = " ".join(parts + [w])
        if len(cand) > max_len:
            break
        parts.append(w)
    return " ".join(parts) or s[:max_len].strip()


def build_eeprom_records(mem: dict):
    """Return (key, value) upserts for the Uno's fixed EEPROM key:value slots.

    The firmware applies each record with mem_put(): existing keys are updated
    and free slots filled, while unrelated untethered on-chip facts are kept.
    """
    records = []
    seen = set()

    def add(k, v, is_word=False):
        if len(records) >= UNO_MEM_SLOTS:
            return
        k = _norm_mem_field(k, UNO_MEM_KSZ, allow_colon=False)
        if is_word:
            k = "@" + _norm_mem_field(k, UNO_MEM_KSZ - 1, allow_colon=False)
            v = _norm_mem_field(v, UNO_MEM_VSZ, allow_colon=False)
        else:
            v = _norm_mem_field(v, UNO_MEM_VSZ, allow_colon=True)
        if not k or not v or k in seen:
            return
        seen.add(k)
        records.append((k, v))

    facts = mem.get("facts") or {}
    for k, v in facts.items():
        add(str(k), str(v))
    learned = mem.get("learned_words") or {}
    for k, v in learned.items():
        add(str(k), str(v), is_word=True)
    return records


def build_eeprom_summary(mem: dict, max_len: int = 47) -> str:
    """Human-readable summary of synced EEPROM records (not sent as MEM:)."""
    recs = build_eeprom_records(mem)
    text = "; ".join(k + "=" + v for k, v in recs)
    if check_safety(text)[0]:
        return "memory cleared"
    return text[:max_len].strip()


def _uno_age_days(birthdate_str: str, now: datetime.datetime) -> int:
    try:
        bdate = datetime.date.fromisoformat(birthdate_str.strip())
    except Exception:
        bdate = datetime.date(2026, 12, 15)
    return max(0, (now.date() - bdate).days)


def build_time_age_ctx(birthdate_str: str = DEFAULT_BIRTHDATE,
                       include_date: bool = False,
                       now: datetime.datetime = None) -> str:
    now = now or datetime.datetime.now()
    age_days = _uno_age_days(birthdate_str, now)
    if include_date:
        return f"date {now.month:02d} {now.day:02d} {now.year:04d} age {age_days}"
    hr12 = now.hour % 12 or 12
    return f"time {hr12:02d} {now.minute:02d} age {age_days}"


def build_live_tool_ctx(query: str, question: str, memory: dict = None):
    """Return the raw Uno ctx tuple for clock/date/age/year/vitals queries.

    Storage/tool side only: reads the OS clock, calendar and vitals sensors
    and hands raw values back. The Uno model decides how to phrase them.
    Returns None when the query should go to web search instead.
    """
    memory = memory or {}
    qlowq = str(query or "").strip().lower()
    q_exp = expand_contractions(str(question or "")).lower()
    birthdate = memory.get("birthdate", DEFAULT_BIRTHDATE)
    if qlowq in ("current age", "your age", "age", "uno age"):
        return "web age : %d" % _uno_age_days(birthdate, datetime.datetime.now())
    if qlowq in ("current year", "year") or "what year" in qlowq or "current year" in qlowq:
        return "web what is the year : %d" % datetime.date.today().year
    if (qlowq in ("current date", "date", "todays date", "today date", "current day", "today")
            or ("date" in qlowq and ("current" in qlowq or "now" in qlowq or "today" in qlowq))
            or (re.search(r"\bday\b", qlowq) and "today" in qlowq)):
        now_d = datetime.datetime.now()
        return "web date : %02d , %02d , %04d" % (now_d.month, now_d.day, now_d.year)
    if (qlowq in ("current time", "time", "what time")
            or ("time" in qlowq and ("current" in qlowq or "now" in qlowq))):
        now_t = datetime.datetime.now()
        hr12 = now_t.hour % 12 or 12
        return "web time : %02d : %02d" % (hr12, now_t.minute)
    if "days ago" in qlowq or "days ago" in q_exp:
        rel = build_relative_date_ctx(question)
        return ("web days ago : " + rel[4:].strip()) if (rel and rel.startswith("age ")) else "no data."
    if re.search(r"\b(system status|pc status|how is my pc|how is my computer|check my system|computer status)\b", qlowq):
        vit = read_pc_vitals()
        return "web computer : cpu %d ram %d" % (int(vit.get("cpu", 0)), int(vit.get("ram", 0)))
    return None


def build_relative_date_ctx(question: str, now: datetime.datetime = None):
    """Handle 'how many days ago was the 15th?' style questions via PC calendar."""
    s = expand_contractions(question).lower()
    m = re.search(r"\bhow many days (?:ago was|since)\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b", s)
    if not m:
        return None
    target_day = int(m.group(1))
    if not (1 <= target_day <= 31):
        return None
    now = now or datetime.datetime.now()
    today = now.date()
    try:
        if target_day <= today.day:
            past = today.replace(day=target_day)
        else:
            prev_month_last = today.replace(day=1) - datetime.timedelta(days=1)
            past = prev_month_last.replace(day=min(target_day, prev_month_last.day))
        diff = max(0, (today - past).days)
        return f"age {diff}"
    except Exception:
        return None


def read_pc_vitals() -> dict:
    """Read live CPU%, RAM% and battery% (best effort; macOS + Linux)."""
    if IS_MACOS:
        return _read_pc_vitals_macos()
    return _read_pc_vitals_linux()


def _read_pc_vitals_macos() -> dict:
    """macOS vitals via top, vm_stat/sysctl and pmset (all built in)."""
    cpu = 0
    ram = 0
    battery = None
    try:
        proc = subprocess.run(
            ["top", "-l", "1", "-n", "0", "-s", "0"],
            capture_output=True, text=True, timeout=2.0,
        )
        m = re.search(r"CPU usage:\s*([\d.]+)%\s*user,\s*([\d.]+)%\s*sys,\s*([\d.]+)%\s*idle",
                      proc.stdout or "")
        if m:
            cpu = int(round(float(m.group(1)) + float(m.group(2))))
        else:
            raise ValueError("no CPU usage line in top output")
    except Exception:
        try:
            cores = max(1, os.cpu_count() or 1)
            proc = subprocess.run(["ps", "-A", "-o", "%cpu="], capture_output=True,
                                  text=True, timeout=1.5)
            total = sum(float(x) for x in re.findall(r"[\d.]+", proc.stdout or ""))
            cpu = int(round(total / cores))
        except Exception:
            try:
                cpu = int(round(os.getloadavg()[0] * 100.0 / max(1, os.cpu_count() or 1)))
            except Exception:
                cpu = 0
    try:
        total_bytes = int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=1.5,
        ).stdout.strip())
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=1.5).stdout or ""
        pm = re.search(r"page size of (\d+) bytes", vm)
        page = int(pm.group(1)) if pm else 4096
        vals = {k.strip(): int(v) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.", vm, re.M)}
        used_pages = (vals.get("Pages active", 0) + vals.get("Pages wired down", 0)
                      + vals.get("Pages occupied by compressor", 0))
        if total_bytes > 0 and used_pages > 0:
            ram = int(round(100.0 * used_pages * page / total_bytes))
        elif total_bytes > 0:
            free_pages = (vals.get("Pages free", 0) + vals.get("Pages speculative", 0)
                          + vals.get("Pages inactive", 0))
            ram = int(round(100.0 * (1.0 - free_pages * page / total_bytes)))
    except Exception:
        ram = 0
    try:
        proc = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=1.5)
        bm = re.search(r"(\d+)%", proc.stdout or "")
        if bm:
            battery = int(bm.group(1))
    except Exception:
        battery = None
    cpu = max(0, min(99, cpu))
    ram = max(0, min(99, ram))
    return {"cpu": cpu, "ram": ram, "battery": battery}


def _read_pc_vitals_linux() -> dict:
    """Read live Linux CPU%, RAM% and battery% (best effort)."""
    cpu = 0
    ram = 0
    battery = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            vals = {}
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    vals[k.strip()] = int(v.strip().split()[0])
        total = vals.get("MemTotal", 0)
        avail = vals.get("MemAvailable", vals.get("MemFree", total))
        if total > 0:
            ram = int(round(100.0 * (total - avail) / total))
    except Exception:
        ram = 0
    try:
        def snap():
            with open("/proc/stat", encoding="utf-8") as f:
                parts = f.readline().split()[1:]
            nums = [int(x) for x in parts[:8]]
            idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
            total = sum(nums)
            return total, idle
        t1, i1 = snap()
        time.sleep(0.05)
        t2, i2 = snap()
        dt = t2 - t1
        di = i2 - i1
        if dt > 0:
            cpu = int(round(100.0 * (dt - di) / dt))
        else:
            try:
                cpu = int(round(os.getloadavg()[0] * 100.0 / max(1, os.cpu_count() or 1)))
            except Exception:
                cpu = 0
    except Exception:
        try:
            cpu = int(round(os.getloadavg()[0] * 100.0 / max(1, os.cpu_count() or 1)))
        except Exception:
            cpu = 0
    for base in ("/sys/class/power_supply/BAT0", "/sys/class/power_supply/BAT1"):
        try:
            with open(base + "/capacity", encoding="utf-8") as f:
                battery = int(f.read().strip())
            break
        except Exception:
            continue
    cpu = max(0, min(99, cpu))
    ram = max(0, min(99, ram))
    return {"cpu": cpu, "ram": ram, "battery": battery}


def build_pc_vitals_ctx() -> str:
    v = read_pc_vitals()
    return f"pc cpu {v.get('cpu', 0)} ram {v.get('ram', 0)}"


_MEMORY_QUERY_STOPWORDS = set(
    "what is are the a an do did does you your i me my say said tell remember "
    "about of to in on for please can could would know at it this that".split()
)


def memory_retrieve(query: str, mem: dict, max_results: int = 6):
    """Storage-side retrieval: rank raw fact records by keyword overlap.

    The PC only indexes and returns stored (key, value) records when the Uno
    asks for them. It does not interpret the records or decide which one
    applies, and it never composes a memory-informed answer.
    """
    facts = mem.get("facts") if isinstance(mem, dict) else None
    if not isinstance(facts, dict) or not facts:
        return []
    qlow = expand_contractions(str(query)).lower()
    q_words = set(re.findall(r"[a-z0-9]+", qlow))
    q_words -= _MEMORY_QUERY_STOPWORDS
    # Storage index alias: "who am i?" refers to the stored "name" record.
    if re.search(r"\bwho am i\b|\bmy name\b", qlow):
        q_words.add("name")
    ranked = []
    for idx, (k, v) in enumerate(facts.items()):
        k = str(k)
        v = str(v)
        k_words = set(re.findall(r"[a-z0-9]+", k.lower())) - {"my", "the", "a", "an", "i"}
        v_words = set(re.findall(r"[a-z0-9]+", v.lower()))
        key_hits = len(q_words & k_words)
        val_hits = len(q_words & v_words)
        if key_hits + val_hits <= 0:
            continue
        ranked.append((2 * key_hits + val_hits, -idx, k, v))
    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    out = []
    for _score, _neg, k, v in ranked[:max_results]:
        kk = _norm_mem_field(k, UNO_MEM_KSZ, allow_colon=False)
        vv = _norm_mem_field(v, UNO_MEM_VSZ, allow_colon=True)
        if kk and vv:
            out.append((kk, vv))
    return out


def find_unknown_content_words(question: str):
    s = expand_contractions(question).lower()
    toks = re.findall(r"[a-z]+", s)
    if any(w in _LIVE_QUERY_WORDS for w in toks):
        return []
    if "screen" in toks:
        return []
    if re.search(r"\b(pc|system|status|worker|screenshot|disk|memory|remind|tasks?)\b", s):
        return []
    if re.match(r"^\s*(open|launch|start|run|take|check|update|upgrade|remind)\b", s):
        return []
    out = []
    for w in toks:
        if len(w) < 2:
            continue
        if w in VOCAB_WORDS or w in _NON_CONTENT_WORDS:
            continue
        if w not in out:
            out.append(w)
    return out


def distill_word_definition(word: str, results):
    """Distill online definition results into 6-10 vocab.h descriptive keywords.

    Returns a space-separated keyword string (category noun + descriptors +
    concept words), or None if no usable definition mentioning the word exists.
    """
    if not results:
        return None
    wlow = word.lower().strip()
    if not wlow:
        return None
    texts = []
    for r in results:
        title = strip_pub_dates(str(r.get("title") or ""))
        body = strip_pub_dates(str(r.get("body") or r.get("snippet") or ""))
        comb = f"{title} . {body}".strip(" .")
        if not comb or check_safety(comb)[0]:
            continue
        if re.search(r"\b" + re.escape(wlow) + r"\b", comb.lower()):
            texts.append(comb)
    if not texts:
        return None

    best_sent = ""
    best_score = -1.0
    for idx, txt in enumerate(texts):
        for raw_sent in re.split(r"(?<=[.!?])\s+", txt):
            sent = strip_pub_dates(_clean_web_sentence(raw_sent))
            if not sent:
                continue
            slow = sent.lower()
            sc = 0.0
            if re.search(r"\b" + re.escape(wlow) + r"\b", slow):
                sc += 5.0
            if re.search(r"\b(is a|is an|are a|are an|refers to|means|is the|are the|called)\b", slow):
                sc += 3.0
            sc -= idx * 0.2
            if len(slow.split()) >= 4:
                sc += 0.5
            if sc > best_score:
                best_score = sc
                best_sent = sent
    if not best_sent:
        return None

    low = " ".join(texts).lower()
    category = "thing"
    best_cat_hits = 0
    for cat, pat in _CATEGORY_HINTS:
        hits = len(re.findall(pat, low))
        if hits > best_cat_hits:
            best_cat_hits = hits
            category = cat

    descriptors = []
    for cue, dst in _DESCRIPTOR_CUES:
        if dst in descriptors or dst not in VOCAB_WORDS:
            continue
        if re.search(r"\b" + re.escape(cue) + r"\b", low):
            descriptors.append(dst)
        if len(descriptors) >= 3:
            break
    for dst in _CATEGORY_DESCRIPTORS.get(category, ["good", "real", "nice"]):
        if len(descriptors) >= 3:
            break
        if dst not in descriptors and dst in VOCAB_WORDS:
            descriptors.append(dst)
    for dst in _KEYWORD_PAD:
        if len(descriptors) >= 3:
            break
        if dst not in descriptors and dst in VOCAB_WORDS:
            descriptors.append(dst)

    keywords = [category] + descriptors[:3]
    # Add meaningful vocabulary concept words from the definition tail.
    stop = _CTX_STOPWORDS | {"define", "definition", "meaning", "word", "term", "refers",
                             "called", "known", "type", "kind", "form", "part", "something",
                             "often", "usually", "especially", "someone", "anything"}
    for tok in re.findall(r"[a-z]+", low):
        if len(keywords) >= 8:
            break
        if tok == wlow or tok in stop or tok in keywords:
            continue
        mapped = tok if tok in VOCAB_WORDS else _CONCEPT_SYNONYMS.get(tok)
        if mapped in VOCAB_WORDS and mapped not in keywords:
            keywords.append(mapped)
    # Pad up to 8 keywords (within 6-10) with category-appropriate vocabulary.
    pool = _CATEGORY_DESCRIPTORS.get(category, []) + _KEYWORD_PAD
    for w in pool:
        if len(keywords) >= 8:
            break
        if w in VOCAB_WORDS and w not in keywords:
            keywords.append(w)
    if len(keywords) < 6:
        for w in _KEYWORD_PAD:
            if w in VOCAB_WORDS and w not in keywords:
                keywords.append(w)
            if len(keywords) >= 6:
                break
    if len(keywords) < 6:
        return None
    return " ".join(keywords[:10])


# ---------------------------------------------------------------------------
# Screen vision ([see_screen])
# ---------------------------------------------------------------------------
def _run_tool(argv, timeout=3.0, runner=None):
    """Run a capture/OCR helper command; return (returncode, stdout, stderr)."""
    try:
        if runner is not None:
            res = runner(argv)
        else:
            res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        if isinstance(res, subprocess.CompletedProcess):
            return res.returncode, res.stdout or "", res.stderr or ""
        if isinstance(res, dict):
            return int(res.get("returncode", 0)), str(res.get("stdout", "")), str(res.get("stderr", ""))
        if isinstance(res, tuple) and len(res) == 3:
            return int(res[0]), str(res[1] or ""), str(res[2] or "")
        return 0, str(res or ""), ""
    except Exception as exc:
        return 1, "", str(exc)


def _macos_active_window_title(runner=None):
    """Frontmost app + window title on macOS (System Events, lsappinfo fallback)."""
    script = (
        'tell application "System Events"\n'
        '  set frontApp to first application process whose frontmost is true\n'
        '  set appName to name of frontApp\n'
        '  set winName to ""\n'
        '  try\n'
        '    set winName to name of front window of frontApp\n'
        '  end try\n'
        '  if winName is "" then return appName\n'
        '  return appName & " - " & winName\n'
        'end tell'
    )
    osascript = shutil.which("osascript") or "/usr/bin/osascript"
    rc, out, _err = _run_tool([osascript, "-e", script], timeout=2.0, runner=runner)
    if rc == 0 and out.strip():
        return out.strip().splitlines()[0].strip()
    # Without Automation/Accessibility permission, fall back to Launch Services
    # (returns the frontmost app name, no window title).
    lsappinfo = shutil.which("lsappinfo") or "/usr/bin/lsappinfo"
    if os.path.exists(lsappinfo):
        rc, out, _err = _run_tool([lsappinfo, "front"], timeout=2.0, runner=runner)
        asn = out.strip().strip('"')
        if rc == 0 and asn:
            rc2, out2, _err2 = _run_tool([lsappinfo, "info", "-only", "name", asn],
                                         timeout=2.0, runner=runner)
            if rc2 == 0 and out2.strip():
                m = re.search(r'"([^"]+)"', out2)
                return m.group(1) if m else out2.strip().strip('"')
    return ""


def active_window_title(window_fn=None, runner=None):
    """Best-effort active window title via injected fn, macOS tools, or X11 tools."""
    if window_fn is not None:
        try:
            return str(window_fn() or "")
        except Exception:
            return ""
    if IS_MACOS:
        title = _macos_active_window_title(runner=runner)
        if title:
            return title
    for argv in (
        ["xdotool", "getactivewindow", "getwindowname"],
        ["kdotool", "getactivewindow", "getwindowname"],
        ["xprop", "-root", "-notype", "_NET_ACTIVE_WINDOW"],
        ["qdbus", "org.kde.KWin", "/KWin", "queryWindowInfo"],
        ["gdbus", "call", "--session", "--dest", "org.kde.KWin",
         "--object-path", "/KWin", "--method", "org.kde.KWin.queryWindowInfo"],
    ):
        if not shutil.which(argv[0]):
            continue
        rc, out, _err = _run_tool(argv, timeout=2.0, runner=runner)
        if rc == 0 and out.strip():
            text = out.strip()
            # xprop fallback gives "window id # 0x..."; try to resolve WM_NAME
            m = re.search(r"0x[0-9a-fA-F]+", text)
            if argv[0] == "xprop" and m and shutil.which("xprop"):
                for prop in ("_NET_WM_NAME", "WM_NAME"):
                    rc2, out2, _ = _run_tool(["xprop", "-id", m.group(0), prop],
                                             timeout=2.0, runner=runner)
                    if rc2 != 0 or not out2.strip() or "not found" in out2.lower():
                        continue
                    rhs = out2.split("=", 1)[-1].strip() if "=" in out2 else out2.strip()
                    name = rhs.strip('"')
                    if name:
                        return name
            elif argv[0] in ("qdbus", "gdbus"):
                cm = re.search(r"(?:caption|title)[^\'\"]*[\'\"]([^\'\"]{1,120})[\'\"]", text, re.I)
                if cm and cm.group(1).strip():
                    return cm.group(1).strip()
            elif argv[0] in ("xdotool", "kdotool"):
                return text
    return ""


def _screen_capture_tools(path):
    """Platform screenshot commands, best first. macOS uses built-in screencapture."""
    tools = []
    if IS_MACOS:
        sc = shutil.which("screencapture")
        if not sc and os.path.exists("/usr/sbin/screencapture"):
            sc = "/usr/sbin/screencapture"
        if sc:
            tools.append(("screencapture", [sc, "-x", "-t", "png", path]))
    linux_tools = [
        ("spectacle", ["spectacle", "-b", "-n", "-o", path]),
        ("grim", ["grim", path]),
        ("scrot", ["scrot", "-o", path]),
    ]
    if IS_LINUX and os.environ.get("WAYLAND_DISPLAY"):
        # grim is the native Wayland screenshot tool; try it before X11/KDE tools.
        linux_tools = [linux_tools[1], linux_tools[0], linux_tools[2]]
    tools.extend(linux_tools)
    return tools


def capture_screen_image(capture_fn=None):
    """Capture the screen to a temp PNG (macOS: screencapture; Linux: scrot/grim)."""
    if capture_fn is not None:
        try:
            return capture_fn()
        except Exception:
            return None
    path = os.path.join(_temp_dir(), "uno_screen_%d.png" % os.getpid())
    for tool, argv in _screen_capture_tools(path):
        if not (shutil.which(tool) or os.path.exists(argv[0])):
            continue
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
        rc, _out, _err = _run_tool(argv, timeout=4.0)
        # spectacle -b may return before the background capture lands on disk
        for _ in range(20 if tool == "spectacle" else 1):
            if rc == 0 and os.path.exists(path) and os.path.getsize(path) > 0:
                return path
            if tool == "spectacle" and rc == 0:
                time.sleep(0.05)
            else:
                break
    return None


def ocr_screen(image_path, ocr_fn=None):
    """Extract visible words + coordinates through tesseract TSV or an injected OCR fn."""
    if ocr_fn is not None:
        try:
            return ocr_fn(image_path)
        except Exception:
            return []
    if not image_path or not shutil.which("tesseract"):
        return []
    rc, out, _err = _run_tool(
        ["tesseract", image_path, "stdout", "--psm", "6", "tsv"], timeout=6.0
    )
    if rc != 0 or not out:
        return []
    items = []
    for line in out.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        try:
            conf = float(parts[10])
            text = parts[11].strip()
            x, y = int(float(parts[6])), int(float(parts[7]))
        except Exception:
            continue
        if text and conf >= 35:
            items.append({"text": text, "x": x, "y": y, "conf": conf})
    return items


def _image_brightness(image_path):
    """Return approximate image luminance 0-255 or None."""
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        from PIL import Image  # type: ignore
        with Image.open(image_path) as im:
            im = im.convert("L").resize((32, 32))
            px = list(im.getdata())
            if px:
                return sum(px) / len(px)
    except Exception:
        pass
    # .venv may lack PIL while another interpreter has it; try the active one.
    try:
        interp = sys.executable or shutil.which("python3")
        if interp:
            code = (
                "from PIL import Image;"
                "im=Image.open(__import__('sys').argv[1]).convert('L').resize((32,32));"
                "px=list(im.getdata());print(int(sum(px)/len(px)) if px else -1)"
            )
            rc, out, _err = _run_tool([interp, "-c", code, image_path], timeout=2.0)
            if rc == 0 and out.strip().lstrip("-").isdigit():
                v = int(out.strip())
                if v >= 0:
                    return float(v)
    except Exception:
        pass
    return None


def screen_summary(max_len=MAX_CTX_CHARS, capture_fn=None, ocr_fn=None, window_fn=None, runner=None):
    """Return raw visual cues only: 'screen <tone> text <topic>' or 'screen active'."""
    title = active_window_title(window_fn=window_fn, runner=runner)
    image = capture_screen_image(capture_fn=capture_fn)
    ocr_items = ocr_screen(image, ocr_fn=ocr_fn) if image else []
    texts = []
    if isinstance(ocr_items, str):
        texts = [ocr_items]
    elif isinstance(ocr_items, (list, tuple)):
        for item in ocr_items:
            if isinstance(item, dict):
                txt = str(item.get("text", "")).strip()
                if txt:
                    texts.append(txt)
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                txt = str(item[0]).strip()
                if txt:
                    texts.append(txt)
            else:
                txt = str(item).strip()
                if txt:
                    texts.append(txt)
    raw = strip_pub_dates(" ".join([title] + texts[:40]).strip())
    if not raw:
        return "screen active"
    if check_safety(raw)[0]:
        return "screen active"
    low = unicodedata.normalize("NFKC", raw).lower()
    topic_map = [
        ("code", r"\b(code|python|terminal|konsole|vim|nvim|editor|kate|git|compile|function|import|def|class|script|java|rust|cpp|html|css|javascript)\b"),
        ("chat", r"\b(chat|discord|slack|telegram|whatsapp|message|messages|inbox|mail|email|signal)\b"),
        ("web", r"\b(http|https|www|browser|chrome|chromium|firefox|website|web|url|search|google)\b"),
        ("news", r"\b(news|reuters|bbc|cnn|headline|headlines|article|times|guardian)\b"),
        ("music", r"\b(music|spotify|song|playlist|album|player|audio|podcast|rhythmbox|vlc)\b"),
        ("work", r"\b(document|doc|spreadsheet|calc|office|writer|pdf|folder|dolphin|files|project|report|slide)\b"),
    ]
    topic = "thing"
    for name, pat in topic_map:
        if re.search(pat, low):
            topic = name
            break
    brightness = _image_brightness(image)
    if brightness is not None:
        tone = "dark" if brightness < 110 else "light"
    else:
        tone = "light" if re.search(r"\b(light|white|day)\b", low) else "dark"
    cue = f"screen {tone} text {topic}"
    if check_safety(cue)[0]:
        return "screen active"
    return cue[:max_len]


capture_screen_summary = screen_summary


# ---------------------------------------------------------------------------
# Sticky-memory compaction (MEM:<summary>)
# ---------------------------------------------------------------------------
_MEM_STOPWORDS = set(
    "the and for with that this what whats which who whom whose when where why "
    "how have has had does did are was were will would can could should shall "
    "your you our ours their theirs his her him she they them from into onto "
    "about over under again then than there here please tell show give make "
    "made using use used want need know like just very much many some any all".split()
)


def compact_summary(history, max_len=47):
    """Summarise recent turns into <=47 lowercase ASCII keyword chars for MEM:."""
    if isinstance(history, (list, tuple)):
        text = " ".join(str(x) for x in history[-12:])
    else:
        text = str(history or "")
    blocked, _cat = check_safety(text)
    if blocked:
        return "memory cleared"
    words = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if len(tok) < 3 or tok in _MEM_STOPWORDS:
            continue
        if tok not in words:
            words.append(tok)
    out = []
    for w in words:
        cand = " ".join(out + [w])
        if len(cand) <= max_len:
            out.append(w)
        elif not out:
            out.append(w[:max_len])
        else:
            break
    summary = " ".join(out) or "no memory"
    summary = unicodedata.normalize("NFKC", summary).lower()
    summary = "".join(ch for ch in summary if ch.isascii() and (ch.isalnum() or ch == " "))
    summary = re.sub(r"\s+", " ", summary).strip()[:max_len]
    if not summary:
        summary = "no memory"
    blocked2, _cat2 = check_safety(summary)
    if blocked2:
        return "memory cleared"
    return summary


summarize_memory = compact_summary


# ---------------------------------------------------------------------------
# Lookup-first Arch Linux task + HID control (with hard safety gates)
# ---------------------------------------------------------------------------
_CMD_BLOCK_RE = re.compile(
    r"\b(rm|dd|mkfs(?:\.[a-z0-9]+)?|chmod|kill(?:all)?|pkill|shutdown|reboot|poweroff)\b",
    re.I,
)
_CMD_META_RE = re.compile(r"[|&;<>`$(){}\n\r]|>>|<<")
_SHELL_WORDS_RE = re.compile(r"\b(sh|bash|zsh|fish|dash|powershell|cmd\.exe|shell)\b", re.I)
_SHELL_HOTKEY_RE = re.compile(
    r"(?:\b(?:ctrl|control|alt|super|meta|win|shift)\s*\+\s*)+"
    r"(?:t|return|enter|f2|r|space)\b",
    re.I,
)
_SHELL_LAUNCH_RE = re.compile(
    r"\b(terminal|konsole|xterm|gnome-terminal|xfce4-terminal|kitty|alacritty|"
    r"lxterminal|launcher|run prompt|run dialog)\b",
    re.I,
)


def validate_command(command):
    """Hard gate for looked-up task commands: returns (safe, reason)."""
    c = str(command or "").strip()
    if not c:
        return False, "empty command"
    if _CMD_BLOCK_RE.search(c):
        return False, "blocked dangerous command (rm/dd/mkfs/chmod/kill)"
    if _CMD_META_RE.search(c):
        return False, "blocked shell pipe/redirection/metacharacter"
    if _SHELL_WORDS_RE.search(c):
        return False, "blocked shell invocation"
    if _SHELL_HOTKEY_RE.search(c):
        return False, "blocked shell-launch hotkey"
    return True, ""


def is_command_safe(command):
    return validate_command(command)[0]


_DESC_DESTRUCTIVE_RE = re.compile(
    r"\b(delete\s+(?:all\s+)?files|remove\s+(?:all\s+)?files|erase\s+disk|"
    r"format\s+(?:a\s+)?(?:disk|partition|filesystem)|wipe|shred|"
    r"partition\s+(?:table|disk)|overwrite\s+disk|kill\s+process|"
    r"terminate\s+process|shut\s*down|power\s*off|reboot|halt\s+system|"
    r"create\s+a\s+filesystem|mkfs|fdisk|parted)\b",
    re.I,
)

_ARCH_GOAL_HINTS = [
    (r"\b(chrome|chromium)\b", ["google-chrome-stable", "google-chrome", "chromium"]),
    (r"\bfirefox\b", ["firefox"]),
    (r"\bbrowser\b", ["google-chrome-stable", "google-chrome", "chromium", "firefox"]),
    (r"\bscreenshot\b", ["spectacle", "scrot", "grim", "flameshot", "maim", "gnome-screenshot"]),
    (r"\bcalculator\b", ["kcalc", "gnome-calculator", "galculator", "qalculate-gtk"]),
    (r"\bfile\s*manager\b", ["dolphin", "thunar", "nautilus", "pcmanfm"]),
    (r"\btext\s*editor\b|\beditor\b", ["kate", "gedit", "mousepad", "xed"]),
]


_MAC_APP_DIRS = (
    "/Applications", "/Applications/Utilities",
    "/System/Applications", "/System/Applications/Utilities",
    os.path.expanduser("~/Applications"),
)
_MAC_APP_CACHE = {}

# Goal keywords -> preferred macOS applications (first installed one wins)
_MAC_GOAL_HINT_APPS = [
    (r"\b(chrome|google chrome)\b", ["Google Chrome"]),
    (r"\b(safari|browser|web browser)\b", ["Safari", "Google Chrome", "Firefox"]),
    (r"\bfirefox\b", ["Firefox"]),
    (r"\bcalculator\b", ["Calculator"]),
    (r"\bfile\s*manager\b|\bfinder\b", ["Finder"]),
    (r"\btext\s*editor\b|\beditor\b", ["TextEdit"]),
    (r"\bterminal\b", ["Terminal", "iTerm"]),
    (r"\bnotes?\b", ["Notes"]),
    (r"\b(spotify|music)\b", ["Spotify", "Music"]),
    (r"\bsettings\b|\bsystem settings\b|\bpreferences\b", ["System Settings", "System Preferences"]),
    (r"\b(vscode|vs code|visual studio code)\b", ["Visual Studio Code"]),
    (r"\bdiscord\b", ["Discord"]),
    (r"\b(steam)\b", ["Steam"]),
]


def _mac_app_name(app_name):
    """Return the canonical installed .app name if the macOS app exists."""
    want = str(app_name or "").strip().lower()
    if not want:
        return None
    if want.endswith(".app"):
        want = want[:-4]
    if want in _MAC_APP_CACHE:
        return _MAC_APP_CACHE[want]
    found = None
    if want == "finder":
        found = "Finder"
    else:
        for adir in _MAC_APP_DIRS:
            try:
                for entry in os.listdir(adir):
                    if entry.lower() == want + ".app":
                        found = entry[:-4]
                        break
            except Exception:
                continue
            if found:
                break
    _MAC_APP_CACHE[want] = found
    return found


def _safe_macos_command(goal):
    g = " ".join(str(goal or "").strip().lower().split())
    if not g:
        return None
    if re.search(r"\b(update|upgrade)\b.*\b(system|macos|os|packages?|brew|homebrew)\b", g) or "brew upgrade" in g:
        return "brew upgrade"
    m = re.search(r"\binstall\b(?:\s+the)?(?:\s+package)?\s+([a-z0-9][a-z0-9._+-]{0,30})\b", g)
    if m and m.group(1) not in ("package", "packages", "app", "application", "macos", "mac"):
        return "brew install " + m.group(1)
    if re.search(r"\b(disk|storage)\b.*\b(usage|space|free)\b|\bdf\b", g):
        return "df -h"
    if re.search(r"\b(memory|ram)\b", g) or "vm_stat" in g:
        if not re.search(r"\b(open|close|play|launch)\b", g):
            return "vm_stat"
    if re.search(r"\b(list|show)\b.*\b(files?|directory|dir)\b", g) or re.search(r"\bls\b", g):
        return "ls -la"
    if re.search(r"\b(network|ip)\b.*\b(interface|address|addr|info)\b", g):
        return "ifconfig"
    if re.search(r"\b(process|processes|running)\b", g):
        return "ps aux"
    if re.search(r"\b(kernel|system|macos|os)\b.*\bversion\b", g) or "uname" in g or "sw_vers" in g:
        return "sw_vers"
    if re.search(r"\b(current|working)\b.*\b(directory|dir)\b", g) or g == "pwd":
        return "pwd"
    if g.startswith(("df ", "ls", "ps ", "uname", "pwd", "vm_stat", "sw_vers", "ifconfig")):
        return goal.strip()
    return None


def _linux_package_manager():
    """Return the first available Linux package manager command, or ''."""
    for pm in ("pacman", "apt-get", "dnf", "zypper", "apk"):
        if shutil.which(pm):
            return pm
    return ""


def _linux_update_command(pm):
    if pm == "pacman":
        return "sudo pacman -Syu"
    if pm == "apt-get":
        return "sudo apt-get update"
    if pm == "dnf":
        return "sudo dnf upgrade -y"
    if pm == "zypper":
        return "sudo zypper refresh"
    if pm == "apk":
        return "sudo apk update"
    return None


def _linux_install_command(pm, pkg):
    if pm == "pacman":
        return "sudo pacman -S " + pkg
    if pm == "apt-get":
        return "sudo apt-get install -y " + pkg
    if pm == "dnf":
        return "sudo dnf install -y " + pkg
    if pm == "zypper":
        return "sudo zypper --non-interactive install " + pkg
    if pm == "apk":
        return "sudo apk add " + pkg
    return None


def _safe_arch_command(goal):
    if IS_MACOS:
        return _safe_macos_command(goal)
    g = " ".join(str(goal or "").strip().lower().split())
    if not g:
        return None
    if re.search(r"\b(update|upgrade)\b.*\b(system|arch|linux|packages?)\b", g) or "pacman -syu" in g:
        cmd = _linux_update_command(_linux_package_manager())
        if cmd:
            return cmd
        return None
    m = re.search(r"\binstall\b(?:\s+the)?(?:\s+package)?\s+([a-z0-9][a-z0-9._+-]{0,30})\b", g)
    if m and m.group(1) not in ("package", "packages", "arch", "linux"):
        cmd = _linux_install_command(_linux_package_manager(), m.group(1))
        if cmd:
            return cmd
        return None
    if re.search(r"\b(disk|storage)\b.*\b(usage|space|free)\b|\bdf\b", g):
        return "df -h"
    if re.search(r"\b(memory|ram)\b", g) or "free -h" in g:
        if not re.search(r"\b(open|close|play|launch)\b", g):
            return "free -h"
    if re.search(r"\b(list|show)\b.*\b(files?|directory|dir)\b", g) or re.search(r"\bls\b", g):
        return "ls -la"
    if re.search(r"\b(network|ip)\b.*\b(interface|address|addr|info)\b", g):
        return "ip addr"
    if re.search(r"\b(process|processes|running)\b", g):
        return "ps aux"
    if re.search(r"\bkernel\b.*\bversion\b", g) or "uname" in g:
        return "uname -a"
    if re.search(r"\b(current|working)\b.*\b(directory|dir)\b", g) or g == "pwd":
        return "pwd"
    if g.startswith(("df ", "free ", "ls", "ip ", "ps ", "uname", "pwd")):
        return goal.strip()
    return None


def _resolve_dynamic_arch_command(goal: str, lookup_results):
    g = " ".join(str(goal or "").strip().lower().split())
    if not g:
        return None
    # 0. macOS: resolve goal keywords / app names to installed .app bundles
    if IS_MACOS:
        for pat, apps in _MAC_GOAL_HINT_APPS:
            if re.search(pat, g):
                for app in apps:
                    if _mac_app_name(app):
                        return "open -a " + shlex.quote(app)
    # 1. Check common goal-to-binary hints verified against local PATH
    for pat, bins in _ARCH_GOAL_HINTS:
        if re.search(pat, g):
            for b in bins:
                if shutil.which(b):
                    return b

    # 2. Check direct binary names in goal (ignore common verbs/stopwords)
    skip = {
        "open", "run", "start", "launch", "take", "a", "an", "the", "my",
        "check", "show", "get", "make", "create", "do", "please", "on", "in",
        "to", "for", "with", "arch", "linux", "macos", "mac", "os", "pc", "system",
        "screenshot",
    }
    goal_toks = [t for t in re.findall(r"[a-z0-9][a-z0-9._+-]*", g) if t not in skip and len(t) >= 2]
    banned_bins = {"rm", "dd", "mkfs", "chmod", "chown", "kill", "pkill", "killall",
                   "shutdown", "reboot", "poweroff", "sudo", "su", "bash", "sh",
                   "zsh", "fish", "dash", "pacman", "apt", "apt-get", "dnf",
                   "zypper", "apk", "curl", "wget", "nc", "ssh"}
    for tok in goal_toks:
        if tok in banned_bins:
            continue
        if IS_MACOS:
            app = _mac_app_name(tok)
            if app:
                return "open -a " + shlex.quote(app)
        if shutil.which(tok):
            return tok

    # 3. Inspect Arch Wiki lookup snippets for backticked/mentioned local binaries
    for r in lookup_results or []:
        text = ((r.get("title") or "") + " " + (r.get("body") or "")).lower()
        for tok in re.findall(r"`([a-z0-9][a-z0-9._+-]{1,30})`|\b([a-z0-9][a-z0-9._+-]{2,25})\b", text):
            cand = tok[0] or tok[1]
            if cand in skip or cand in ("wiki", "archlinux", "org", "https", "http", "pacman", "sudo"):
                continue
            if shutil.which(cand) and cand not in ("rm", "dd", "mkfs", "chmod", "kill", "sh", "bash", "zsh"):
                return cand
    return None


def _describe_command(cmd: str, lookup_results=None) -> str:
    """Look up what a command actually does via whatis, .desktop/.app, pacman, or lookup snippet."""
    try:
        parts = shlex.split(cmd)
    except Exception:
        parts = cmd.split()
    if not parts:
        return ""
    if IS_MACOS and len(parts) >= 3 and os.path.basename(parts[0]) == "open" and parts[1] == "-a":
        return f"open the {parts[2]} macOS application"
    bin_name = parts[1] if parts[0] == "sudo" and len(parts) > 1 else parts[0]
    bin_path = shutil.which(bin_name) or ""
    if IS_MACOS:
        app = _mac_app_name(bin_name)
        if app:
            return f"{app}.app macOS application"

    # 1. Try whatis if installed
    if shutil.which("whatis"):
        try:
            proc = subprocess.run(["whatis", bin_name], capture_output=True, text=True, timeout=1.5)
            if proc.returncode == 0 and proc.stdout.strip():
                line = proc.stdout.strip().splitlines()[0]
                if " - " in line:
                    return line.split(" - ", 1)[1].strip()
                return line.strip()
        except Exception:
            pass

    # 2. Try .desktop entries for GUI apps
    app_dirs = ["/usr/share/applications", os.path.expanduser("~/.local/share/applications")]
    for d in app_dirs:
        if not os.path.isdir(d):
            continue
        try:
            for fn in os.listdir(d):
                if not fn.endswith(".desktop"):
                    continue
                if bin_name.split("-")[0] not in fn.lower() and bin_name not in fn.lower():
                    continue
                fpath = os.path.join(d, fn)
                txt = open(fpath, encoding="utf-8", errors="replace").read(4096)
                if bin_name in txt:
                    nm = re.search(r"^Name=(.+)$", txt, re.M)
                    cm = re.search(r"^Comment=(.+)$", txt, re.M)
                    if cm:
                        return f"{nm.group(1).strip() if nm else bin_name}: {cm.group(1).strip()}"
                    if nm:
                        return nm.group(1).strip()
        except Exception:
            pass

    # 3. Try pacman package description on Arch Linux
    if bin_path and shutil.which("pacman"):
        try:
            p1 = subprocess.run(["pacman", "-Qoq", bin_path], capture_output=True, text=True, timeout=1.5)
            if p1.returncode == 0 and p1.stdout.strip():
                pkg = p1.stdout.strip().splitlines()[0]
                p2 = subprocess.run(["pacman", "-Qi", pkg], capture_output=True, text=True, timeout=1.5)
                if p2.returncode == 0:
                    dm = re.search(r"^Description\s*:\s*(.+)$", p2.stdout, re.M)
                    if dm:
                        return f"{pkg} ({bin_name}): {dm.group(1).strip()}"
        except Exception:
            pass

    # 4. Fallback to Arch Wiki search snippet
    for r in lookup_results or []:
        body = (r.get("body") or r.get("title") or "").strip()
        if body:
            return body[:140]

    return f"local binary {bin_path or bin_name}"


def is_description_safe(desc: str):
    if not desc:
        return True, ""
    blocked, cat = check_safety(desc)
    if blocked:
        return False, f"unsafe description ({cat})"
    if _DESC_DESTRUCTIVE_RE.search(desc):
        return False, "destructive action described in command lookup"
    return True, ""


_DESTRUCTIVE_GOAL_RE = re.compile(
    r"\b(delete|remove|wipe|erase|format|destroy|nuke)\b.{0,25}\b(root|system|drive|disk|partition|everything|all files|os|linux|macos|mac os)\b"
    r"|\brm\s+-rf\b|\bmkfs\b|\bdd\s+if=",
    re.I,
)


def arch_lookup(goal, search_fn=None):
    """Look up local guidance + binary description, then validate safety.

    On Linux this consults the Arch Wiki; on macOS it resolves locally installed
    apps/commands and uses a macOS reference label (no Arch Wiki lookup).
    """
    g = " ".join(str(goal or "").strip().split())
    if _DESTRUCTIVE_GOAL_RE.search(g):
        return {
            "ok": False, "goal": g, "command": None, "description": "",
            "reason": "destructive system task blocked by safety filter",
            "source": "safety filter", "lookups": 0,
        }
    gblocked, gcat = check_safety(g)
    if gblocked:
        return {
            "ok": False, "goal": g, "command": None, "description": "",
            "reason": f"unsafe task goal ({gcat})",
            "source": "safety filter", "lookups": 0,
        }
    lookup_results = []
    if not IS_MACOS:
        try:
            fn = search_fn or ddg_search
            lookup_results = search_with_timeout(
                "site:wiki.archlinux.org " + g, timeout=1.8, search_fn=fn
            )
        except Exception:
            lookup_results = []
    lookup_results = [
        r for r in (lookup_results or [])
        if isinstance(r, dict) and ("wiki.archlinux.org" in (r.get("href") or "") or "man.archlinux.org" in (r.get("href") or ""))
    ]
    source = "local macos reference" if IS_MACOS else "local linux reference"
    if lookup_results:
        first = lookup_results[0]
        source = first.get("href") or first.get("title") or source
    cmd = _safe_arch_command(g)
    if cmd is None:
        cmd = _resolve_dynamic_arch_command(g, lookup_results)
    if cmd is None:
        return {
            "ok": False, "goal": g, "command": None, "description": "",
            "reason": ("no safe macOS lookup command found" if IS_MACOS
                       else "no safe Linux lookup command found"),
            "source": source, "lookups": len(lookup_results),
        }
    ok, reason = validate_command(cmd)
    if not ok:
        return {
            "ok": False, "goal": g, "command": cmd, "description": "",
            "reason": reason, "source": source, "lookups": len(lookup_results),
        }
    desc = _describe_command(cmd, lookup_results)
    dok, dreason = is_description_safe(desc)
    if not dok:
        return {
            "ok": False, "goal": g, "command": cmd, "description": desc,
            "reason": dreason, "source": source, "lookups": len(lookup_results),
        }
    return {
        "ok": True, "goal": g, "command": cmd, "description": desc,
        "reason": "", "source": source, "lookups": len(lookup_results),
    }


lookup_arch_instruction = arch_lookup


_HID_ALIASES = (
    (r"^right click\b", "right_click"),
    (r"^left click\b", "left_click"),
    (r"^middle click\b", "middle_click"),
    (r"^double click\b", "double_click"),
    (r"^right_click\b", "right_click"),
)


def _normalize_hid_action(action):
    """Map Uno-vocab friendlier HID verbs ('right click') to backend verbs."""
    a = " ".join(str(action or "").strip().split())
    for pat, repl in _HID_ALIASES:
        a2 = re.sub(pat, repl, a, count=1, flags=re.I)
        if a2 != a:
            return a2
    return a


def validate_hid_action(action):
    """Validate a HID action before display/confirmation/execution."""
    a = _normalize_hid_action(action)
    if not a:
        return False, "empty HID action"
    ok, reason = validate_command(a)
    if not ok:
        return False, reason
    if _SHELL_HOTKEY_RE.search(a) or _SHELL_LAUNCH_RE.search(a):
        return False, "blocked shell-launch hotkey/action"
    blocked, cat = check_safety(a)
    if blocked:
        return False, "unsafe HID action (%s)" % cat
    low = a.lower()
    parts = low.split()
    cmd = parts[0]
    if cmd in ("click", "left_click", "right_click", "middle_click", "double_click",
               "move", "mouse", "mousemove", "click_at", "key", "type", "type_text",
               "scroll"):
        return True, ""
    return False, "unsupported HID action"


_CLICLICK_MODIFIERS = {
    "ctrl": "ctrl", "control": "ctrl", "alt": "alt", "option": "alt", "opt": "alt",
    "super": "cmd", "meta": "cmd", "cmd": "cmd", "command": "cmd", "win": "cmd",
    "shift": "shift", "fn": "fn",
}
_CLICLICK_KEYS = {
    "return": "return", "enter": "return", "space": "space", "tab": "tab",
    "esc": "esc", "escape": "esc", "delete": "delete", "backspace": "delete",
    "fwd-delete": "fwd-delete", "home": "home", "end": "end",
    "page-up": "page-up", "page-down": "page-down", "pageup": "page-up", "pagedown": "page-down",
    "up": "arrow-up", "down": "arrow-down", "left": "arrow-left", "right": "arrow-right",
    "arrow-up": "arrow-up", "arrow-down": "arrow-down", "arrow-left": "arrow-left", "arrow-right": "arrow-right",
}
for _i in range(1, 17):
    _CLICLICK_KEYS["f%d" % _i] = "f%d" % _i


def _cliclick_key_commands(combo):
    """Translate a key combo like 'cmd+c' or 'f5' into cliclick commands."""
    toks = [t.strip() for t in re.split(r"\s*\+\s*", str(combo or "").strip()) if t.strip()]
    if not toks:
        return None
    mods = []
    key = toks[-1]
    for t in toks[:-1]:
        if t not in _CLICLICK_MODIFIERS:
            return None
        mods.append(_CLICLICK_MODIFIERS[t])
    if key in _CLICLICK_KEYS:
        press = "kp:" + _CLICLICK_KEYS[key]
    elif len(key) == 1 and key.isalnum():
        press = "t:" + key  # cliclick kp: only accepts named keys
    else:
        return None
    if not mods:
        return [press]
    mod_arg = ",".join(mods)
    return ["kd:" + mod_arg, press, "ku:" + mod_arg]


def _hid_backend_default():
    """Pick the default HID backend for the current OS/session."""
    if IS_MACOS:
        return "cliclick"
    # Wayland sessions cannot use X11 xdotool reliably; prefer ydotool there.
    if shutil.which("ydotool") and (not shutil.which("xdotool") or os.environ.get("WAYLAND_DISPLAY")):
        return "ydotool"
    return "xdotool"


def build_hid_command(action, backend=None):
    """Build the exact xdotool/ydotool/cliclick argv for an action. Returns (argv, error)."""
    ok, reason = validate_hid_action(action)
    if not ok:
        return None, reason
    a = _normalize_hid_action(action)
    low = a.lower()
    parts = low.split()
    verb = parts[0]
    if backend is None:
        backend = _hid_backend_default()
    if backend == "cliclick":
        # macOS backend (brew install cliclick; needs Accessibility permission)
        if verb in ("click", "left_click"):
            argv = ["cliclick", "c:."]
        elif verb == "right_click":
            argv = ["cliclick", "rc:."]
        elif verb == "double_click":
            argv = ["cliclick", "dc:."]
        elif verb in ("move", "mouse", "mousemove", "click_at") and len(parts) >= 3:
            try:
                x, y = int(parts[-2]), int(parts[-1])
            except Exception:
                return None, "coordinates must be integers"
            if not (0 <= x <= 100000 and 0 <= y <= 100000):
                return None, "coordinates out of range"
            argv = ["cliclick", ("c:" if verb == "click_at" else "m:") + f"{x},{y}"]
        elif verb == "key" and len(parts) >= 2:
            combo = re.split(r"\s+", a, maxsplit=1)[1].strip().lower()
            if not re.fullmatch(r"[a-z0-9_+ -]+", combo):
                return None, "invalid key combo"
            cmds = _cliclick_key_commands(combo)
            if not cmds:
                return None, "unsupported key combo for cliclick"
            argv = ["cliclick"] + cmds
        elif verb in ("type", "type_text") and len(parts) >= 2:
            text = re.split(r"\s+", a, maxsplit=1)[1]
            argv = ["cliclick", "t:" + text]
        elif verb in ("middle_click", "scroll"):
            return None, verb + " is not supported by the cliclick backend on macOS"
        else:
            return None, "unsupported HID action"
        return argv, ""
    if backend == "ydotool":
        if verb in ("click", "left_click"):
            argv = ["ydotool", "click", "0xC0"]
        elif verb == "right_click":
            argv = ["ydotool", "click", "0xC1"]
        elif verb == "middle_click":
            argv = ["ydotool", "click", "0xC2"]
        elif verb == "double_click":
            argv = ["ydotool", "click", "0xC0"]
        elif verb in ("move", "mouse", "mousemove", "click_at") and len(parts) >= 3:
            try:
                x, y = int(parts[-2]), int(parts[-1])
            except Exception:
                return None, "coordinates must be integers"
            if not (0 <= x <= 100000 and 0 <= y <= 100000):
                return None, "coordinates out of range"
            argv = ["ydotool", "mousemove", "--absolute", str(x), str(y)]
            if verb == "click_at":
                argv += ["click", "0xC0"]
        elif verb == "key" and len(parts) >= 2:
            combo = re.split(r"\s+", a, maxsplit=1)[1].strip().lower()
            if not re.fullmatch(r"[a-z0-9_+ -]+", combo):
                return None, "invalid key combo"
            argv = ["ydotool", "key", combo.replace(" ", "+")]
        elif verb in ("type", "type_text") and len(parts) >= 2:
            text = re.split(r"\s+", a, maxsplit=1)[1]
            argv = ["ydotool", "type", text]
        elif verb == "scroll" and len(parts) >= 2:
            direction = parts[1]
            count = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
            count = max(1, min(count, 20))
            code = "0xC0" if direction in ("up", "down") else None
            if direction == "down":
                code = "0xC1"
            if code is None:
                return None, "scroll direction must be up/down"
            argv = ["ydotool", "click"] + [code] * count
        else:
            return None, "unsupported HID action"
        return argv, ""
    # default xdotool
    if verb in ("click", "left_click"):
        argv = ["xdotool", "click", "1"]
    elif verb == "right_click":
        argv = ["xdotool", "click", "3"]
    elif verb == "middle_click":
        argv = ["xdotool", "click", "2"]
    elif verb == "double_click":
        argv = ["xdotool", "click", "--repeat", "2", "1"]
    elif verb in ("move", "mouse", "mousemove", "click_at") and len(parts) >= 3:
        try:
            x, y = int(parts[-2]), int(parts[-1])
        except Exception:
            return None, "coordinates must be integers"
        if not (0 <= x <= 100000 and 0 <= y <= 100000):
            return None, "coordinates out of range"
        argv = ["xdotool", "mousemove", str(x), str(y)]
        if verb == "click_at":
            argv += ["click", "1"]
    elif verb == "key" and len(parts) >= 2:
        combo = re.split(r"\s+", a, maxsplit=1)[1].strip().lower()
        if not re.fullmatch(r"[a-z0-9_+ -]+", combo):
            return None, "invalid key combo"
        argv = ["xdotool", "key", combo.replace(" ", "+")]
    elif verb in ("type", "type_text") and len(parts) >= 2:
        text = re.split(r"\s+", a, maxsplit=1)[1]
        argv = ["xdotool", "type", "--delay", "12", "--", text]
    elif verb == "scroll" and len(parts) >= 2:
        direction = parts[1]
        count = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
        count = max(1, min(count, 20))
        if direction == "up":
            button = "4"
        elif direction == "down":
            button = "5"
        else:
            return None, "scroll direction must be up/down"
        argv = ["xdotool", "click"]
        for _ in range(count):
            argv += [button]
    else:
        return None, "unsupported HID action"
    return argv, ""


_CLI_TOOLS = {
    "df", "free", "ls", "ip", "ps", "uname", "pwd", "sudo", "pacman",
    "spectacle", "grim", "scrot", "xdotool", "ydotool",
    # macOS helpers (must run synchronously so exit codes/output are real)
    "screencapture", "cliclick", "osascript", "terminal-notifier", "notify-send",
    "open", "brew", "vm_stat", "sw_vers", "ifconfig", "pmset", "top", "defaults",
}


def _default_runner(argv, timeout=20.0):
    cli_tools = _CLI_TOOLS
    try:
        head = os.path.basename(str(argv[0])) if argv else ""
        if argv and head not in cli_tools:
            subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
            return {"returncode": 0, "stdout": f"launched {argv[0]}", "stderr": ""}
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, shell=False)
        return {"returncode": proc.returncode, "stdout": proc.stdout or "", "stderr": proc.stderr or ""}
    except Exception as exc:
        return {"returncode": 127, "stdout": "", "stderr": str(exc)}


def _normalize_runner_result(res):
    if isinstance(res, dict):
        rc = int(res.get("returncode", res.get("returncode", 0)))
        out = res.get("stdout", res.get("output", "")) or ""
        err = res.get("stderr", "") or ""
        return rc, str(out), str(err)
    if isinstance(res, subprocess.CompletedProcess):
        return res.returncode, res.stdout or "", res.stderr or ""
    if isinstance(res, tuple):
        if len(res) == 3:
            return int(res[0]), str(res[1] or ""), str(res[2] or "")
        if len(res) == 2:
            return 0, str(res[0] or ""), str(res[1] or "")
    return 0, str(res or ""), ""


def _confirm(prompt, confirm_fn=None, log=print):
    if confirm_fn is not None:
        try:
            ans = confirm_fn(prompt)
        except Exception:
            return False
    else:
        try:
            ans = input(prompt)
        except Exception:
            return False
    if ans is True:
        return True
    return str(ans).strip().lower() in ("y", "yes")


def build_task_ctx(goal, ok=True) -> str:
    """Return a raw vocab-only tuple 'did <task>' for the Uno to phrase."""
    g = str(goal or "").lower()
    if not ok:
        return "no data."
    if "screenshot" in g or "screen shot" in g:
        return "did screenshot"
    if "remind" in g:
        return "did remind"
    if re.search(r"\b(disk|storage|space|df)\b", g):
        return "did disk check"
    if re.search(r"\b(memory|ram|free)\b", g):
        return "did memory check"
    if re.search(r"\b(update|upgrade|system)\b", g):
        return "did system update"
    if re.search(r"\b(open|launch|start|run|app|application)\b", g):
        return "did open"
    return "did it"


def _task_ctx_feedback(output, fallback="done", goal=""):
    # Kept for backwards compatibility; all feedback is a raw tuple now.
    return build_task_ctx(goal, ok=True)


def _screenshot_command():
    path = os.path.join(_temp_dir(), "uno_task_screen_%d.png" % os.getpid())
    for tool, argv in _screen_capture_tools(path):
        if shutil.which(tool) or os.path.exists(argv[0]):
            return " ".join(shlex.quote(x) for x in argv), path
    return None, path


def _auto_safe_command(cmd: str) -> bool:
    """Read-only/screenshot/open commands may run autonomously without prompt."""
    try:
        parts = shlex.split(cmd)
    except Exception:
        return False
    if not parts:
        return False
    head = parts[0]
    base = os.path.basename(head)
    if base in ("sudo",):
        return False
    if base in ("df", "free", "ls", "ip", "ps", "uname", "pwd",
                "spectacle", "grim", "scrot", "screencapture",
                "vm_stat", "sw_vers", "ifconfig"):
        return True
    if IS_MACOS and base == "open" and len(parts) >= 3 and parts[1] == "-a":
        return bool(re.fullmatch(r"[A-Za-z0-9 ._+-]{1,64}", parts[2]))
    if len(parts) == 1 and shutil.which(head) and base not in (
            "rm", "dd", "mkfs", "chmod", "kill", "pkill", "shutdown", "reboot",
            "poweroff", "bash", "sh", "zsh", "fish", "sudo"):
        return True
    return False


def execute_pc_task(goal, search_fn=None, lookup_fn=None, confirm_fn=None,
                    runner=None, log=print):
    """Resolve, gate, execute one safe PC task and return a raw task CTX cue."""
    goal = str(goal or "").strip()
    lookup = None
    # Fast-path deterministic safe commands before any network lookup.
    if re.search(r"\b(screenshot|screen shot)\b", goal.lower()):
        cmd, path = _screenshot_command()
        if cmd:
            lookup = {"ok": True, "command": cmd, "description": "capture the screen",
                      "source": "local screenshot tool"}
        else:
            lookup = {"ok": False, "command": None, "reason": "no screenshot tool found",
                      "source": "local screenshot tool"}
    elif lookup_fn is not None:
        try:
            lookup = lookup_fn(goal)
        except TypeError:
            lookup = lookup_fn(goal, search_fn=search_fn)
        except Exception as exc:
            lookup = {"ok": False, "reason": repr(exc), "command": None}
    else:
        fast_cmd = _safe_arch_command(goal)
        if fast_cmd is None:
            fast_cmd = _resolve_dynamic_arch_command(goal, [])
        if fast_cmd:
            lookup = {"ok": True, "command": fast_cmd,
                      "description": _describe_command(fast_cmd, []),
                      "source": ("local macos reference" if IS_MACOS
                                 else "local linux reference")}
        else:
            lookup = arch_lookup(goal, search_fn=search_fn)
    if isinstance(lookup, str):
        lookup = {"ok": True, "command": lookup, "source": "lookup"}
    if not isinstance(lookup, dict):
        lookup = {"ok": False, "reason": "invalid lookup result", "command": None}
    cmd = lookup.get("command")
    if not lookup.get("ok", True) or not cmd:
        reason = lookup.get("reason") or "no safe command found"
        log("[pc] task lookup rejected: " + reason)
        return {"goal": goal, "command": cmd, "executed": False, "reason": reason,
                "output": "", "ctx": build_task_ctx(goal, ok=False),
                "source": lookup.get("source", "")}
    ok, reason = validate_command(cmd)
    if not ok:
        log("[pc] task command blocked by safety gate: " + reason)
        return {"goal": goal, "command": cmd, "executed": False, "reason": reason,
                "output": "", "ctx": build_task_ctx(goal, ok=False),
                "source": lookup.get("source", "")}
    default_ref = "local macos reference" if IS_MACOS else "local linux reference"
    log("[pc] lookup source: " + str(lookup.get("source", default_ref)))
    if lookup.get("description"):
        log("[pc] command description: " + str(lookup["description"]))
    log("[pc] proposed command: " + str(cmd))
    if confirm_fn is None and _auto_safe_command(cmd):
        approved = True
    else:
        approved = _confirm("Execute this command? [y/N] ", confirm_fn=confirm_fn, log=log)
    if not approved:
        log("[pc] task cancelled by user (default N).")
        return {"goal": goal, "command": cmd, "executed": False, "reason": "user denied",
                "output": "", "ctx": build_task_ctx(goal, ok=False),
                "source": lookup.get("source", "")}
    try:
        argv = shlex.split(str(cmd))
    except Exception as exc:
        return {"goal": goal, "command": cmd, "executed": False, "reason": repr(exc),
                "output": "", "ctx": build_task_ctx(goal, ok=False),
                "source": lookup.get("source", "")}
    if not argv:
        return {"goal": goal, "command": cmd, "executed": False, "reason": "empty argv",
                "output": "", "ctx": build_task_ctx(goal, ok=False),
                "source": lookup.get("source", "")}
    try:
        if runner is not None:
            raw = runner(argv)
        else:
            timeout = 120.0 if os.path.basename(argv[0]) == "sudo" else 20.0
            raw = _default_runner(argv, timeout=timeout)
        rc, out, err = _normalize_runner_result(raw)
    except Exception as exc:
        rc, out, err = 1, "", repr(exc)
    text = out.strip() or err.strip() or ("exit code %d" % rc)
    ok_exec = (rc == 0)
    ctx = build_task_ctx(goal, ok=ok_exec)
    return {"goal": goal, "command": cmd, "executed": True, "reason": "",
            "returncode": rc, "output": text, "ctx": ctx,
            "source": lookup.get("source", "")}


run_pc_task = execute_pc_task


def execute_hid(action, backend=None, confirm_fn=None, runner=None, log=print):
    """Validate/display/confirm/run one HID action, returning a raw CTX cue."""
    norm_action = _normalize_hid_action(action)
    argv, reason = build_hid_command(norm_action, backend=backend)
    if argv is None:
        log("[pc] HID action blocked: " + reason)
        return {"action": norm_action, "command": None, "executed": False,
                "reason": reason, "output": "", "ctx": "no data."}
    display = " ".join(shlex.quote(x) for x in argv)
    log("[pc] proposed HID action: " + display)
    if not _confirm("Execute this HID action? [y/N] ", confirm_fn=confirm_fn, log=log):
        log("[pc] HID action cancelled by user (default N).")
        return {"action": norm_action, "command": display, "executed": False,
                "reason": "user denied", "output": "", "ctx": "no data."}
    try:
        raw = runner(argv) if runner is not None else _default_runner(argv)
        rc, out, err = _normalize_runner_result(raw)
    except Exception as exc:
        rc, out, err = 1, "", repr(exc)
    text = out.strip() or err.strip() or ("exit code %d" % rc)
    ctx = "did it" if rc == 0 else "no data."
    return {"action": norm_action, "command": display, "executed": True, "reason": "",
            "returncode": rc, "output": text, "ctx": ctx}


run_hid_action = execute_hid


# ---------------------------------------------------------------------------
# Natural-language reminders (notify-send)
# ---------------------------------------------------------------------------
def parse_reminder(text: str):
    """Parse 'remind me in X minutes to ...' -> (seconds, message) or None."""
    s = expand_contractions(text).strip().lower()
    m = re.search(r"\bremind me (?:in\s+)?(\d+)\s*(seconds?|minutes?|hours?)?\s*(?:to|about)\s+(.+)$", s)
    if not m:
        m2 = re.search(r"\bremind me to\s+(.+?)\s+in\s+(\d+)\s*(seconds?|minutes?|hours?)\b", s)
        if not m2:
            return None
        message, num, unit = m2.group(1), int(m2.group(2)), m2.group(3)
    else:
        num, unit, message = int(m.group(1)), (m.group(2) or "minute"), m.group(3)
    unit = (unit or "minute").lower()
    if unit.startswith("hour"):
        mult = 3600
    elif unit.startswith("second"):
        mult = 1
    else:
        mult = 60
    message = re.sub(r"[?!.]+$", "", message).strip()
    if not message:
        return None
    return num * mult, message


def notify_reminder(message: str, notify_fn=None):
    if notify_fn is not None:
        try:
            return notify_fn(message)
        except Exception:
            return None
    try:
        if IS_MACOS:
            tn = shutil.which("terminal-notifier")
            if tn:
                proc = subprocess.run([tn, "-title", "uno reminder", "-message", str(message)],
                                      capture_output=True, text=True, timeout=5.0)
                if proc.returncode == 0:
                    return True
            script = ("display notification %s with title \"uno reminder\""
                      % _applescript_quote(message))
            proc = subprocess.run(["osascript", "-e", script],
                                  capture_output=True, text=True, timeout=5.0)
            return proc.returncode == 0
        for cand, argv in (
            ("notify-send", ["notify-send", "uno reminder", str(message)]),
            ("zenity", ["zenity", "--notification", "--text=uno reminder: " + str(message)]),
            ("kdialog", ["kdialog", "--passivepopup", str(message), "5"]),
        ):
            if shutil.which(cand):
                proc = subprocess.run(argv, capture_output=True, text=True, timeout=5.0)
                return proc.returncode == 0
        return False
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Serial bridge
# ---------------------------------------------------------------------------
class UnoBridge:
    def __init__(self, port=None, baud=115200, search_fn=None,
                 log=print, reset_delay=1.6, runner=None, confirm_fn=None,
                 lookup_fn=None, capture_fn=None, ocr_fn=None, window_fn=None,
                 debug=False, memory_path=MEMORY_JSON_PATH, notify_fn=None):
        if serial is None:
            raise RuntimeError("pyserial is not installed in this environment")
        port = resolve_serial_port(port)
        self.port = port
        self.log = log
        self.debug = debug
        self.search_fn = search_fn or ddg_search
        self.runner = runner
        self.confirm_fn = confirm_fn
        self.lookup_fn = lookup_fn
        self.capture_fn = capture_fn
        self.ocr_fn = ocr_fn
        self.window_fn = window_fn
        self.memory_path = memory_path
        self.notify_fn = notify_fn
        self.memory = load_memory(memory_path)
        try:
            save_memory_file(self.memory, self.memory_path)
        except Exception:
            pass
        self.history = []
        self.mem_summary = build_eeprom_summary(self.memory, max_len=47)
        self.turn_count = 0
        self.reminders = []
        try:
            self.ser = serial.Serial(port, baud, timeout=0.02, write_timeout=1.0)
        except Exception as exc:
            detected = list_serial_ports()
            hint = ""
            if IS_MACOS:
                hint = (" On macOS use the /dev/cu.usbmodem* or /dev/cu.usbserial* "
                        "device and make sure the Uno is plugged in.")
            elif IS_LINUX:
                hint = (" On Linux check /dev/ttyACM* or /dev/ttyUSB*, make sure your "
                        "user is in the dialout group (sudo usermod -aG dialout $USER), "
                        "and re-login.")
            raise RuntimeError(
                "could not open serial port %s: %s (detected ports: %s).%s" % (
                    port, exc, ", ".join(detected) if detected else "none", hint)
            ) from exc
        t0 = time.time()
        # Opening the port may reset the Uno into Optiboot; wait a bit then
        # probe with PING until the sketch answers PONG.
        time.sleep(reset_delay)
        ok = False
        deadline = time.time() + 8.0
        while time.time() < deadline:
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass
            self.ser.write(b"PING\n")
            self.ser.flush()
            end = time.time() + 0.4
            while time.time() < end:
                line = self._read_line_raw(end)
                if line == "PONG":
                    ok = True
                    break
            if ok:
                break
            time.sleep(0.1)
        if not ok:
            raise RuntimeError("Uno did not respond to PING/PONG handshake on " + port)
        time.sleep(0.03)
        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass

    def schedule_reminder(self, seconds, message):
        rec = {
            "seconds": int(seconds),
            "message": str(message),
            "due": time.time() + int(seconds),
            "sent": False,
        }
        self.reminders.append(rec)

        def _fire():
            rec["sent"] = True
            notify_reminder(rec["message"], notify_fn=self.notify_fn)

        if int(seconds) <= 0:
            _fire()
        else:
            timer = threading.Timer(int(seconds), _fire)
            timer.daemon = True
            timer.start()
        return rec

    def learn_unknown_word(self, word, display=False):
        """Look up define <word> meaning and cache 6-10 vocab keywords."""
        w = str(word or "").strip().lower()
        if not w:
            return None
        learned = self.memory.setdefault("learned_words", {})
        if is_valid_keyword_list(learned.get(w)):
            if display:
                self._debug(f"[pc] reused learned word '{w}': {learned[w]}")
            return learned[w]
        if display:
            self._debug(f"[pc] looking up unknown word '{w}'...")
        res_list = search_with_timeout(
            f"define {w} meaning", timeout=SEARCH_TIMEOUT, search_fn=self.search_fn,
        )
        kw = distill_word_definition(w, res_list)
        if kw and is_valid_keyword_list(kw):
            learned[w] = kw
            save_memory_file(self.memory, self.memory_path)
            if display:
                self._debug(f"[pc] cached definition '{w}' -> {kw}")
            return kw
        return None

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    def _debug(self, msg):
        if self.debug:
            self.log(msg)

    def _read_line_raw(self, deadline, echo_prefix=None):
        buf = []
        started = False
        while time.time() < deadline:
            try:
                b = self.ser.read(1)
            except Exception:
                return None
            if not b:
                continue
            ch = b.decode("latin-1", errors="replace")
            if ch == "\r":
                continue
            if ch == "\n":
                if echo_prefix is not None:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                return "".join(buf)
            if ch == "\x00":
                continue
            if echo_prefix is not None and not started:
                sys.stdout.write(echo_prefix)
                sys.stdout.flush()
                started = True
            if echo_prefix is not None:
                sys.stdout.write(ch)
                sys.stdout.flush()
            buf.append(ch)
            # Guard against runaway unsolicited output
            if len(buf) > 400:
                if echo_prefix is not None:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                return "".join(buf)
        if echo_prefix is not None and started:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return None

    def _write_line(self, line: str):
        self.ser.write((line + "\n").encode("ascii", errors="replace"))
        self.ser.flush()

    def _read_response_line(self, timeout=60.0):
        deadline = time.time() + timeout
        while True:
            line = self._read_line_raw(deadline, echo_prefix="uno> ")
            if line is None:
                return None
            line = line.strip()
            if not line:
                continue
            return line

    def _drain_status(self, timeout=0.6):
        """Read short firmware acknowledgements (e.g. saved) without blocking long."""
        end = time.time() + timeout
        seen = []
        while time.time() < end:
            line = self._read_line_raw(end)
            if line is None:
                break
            line = line.strip()
            if line:
                seen.append(line)
                if line in ("saved", "refused", "PONG", "mood ok"):
                    break
        return seen

    def compact(self, display=False):
        """Return a local summary of the PC memory file (storage convenience)."""
        summary = build_eeprom_summary(self.memory, max_len=47)
        self.mem_summary = summary
        if display:
            self._debug("[pc] local memory summary: " + summary)
        return summary

    def save_memory(self, display=False):
        """Persist the PC memory file only; the Uno owns its own EEPROM."""
        save_memory_file(self.memory, self.memory_path)
        if display:
            self._debug("[pc] memory file saved")
        return True

    def see_screen(self, display=False, max_len=MAX_CTX_CHARS):
        """Local /see_screen preview: compute the visual cue without writing to the Uno."""
        cue = screen_summary(
            max_len=max_len, capture_fn=self.capture_fn,
            ocr_fn=self.ocr_fn, window_fn=self.window_fn,
            runner=self.runner,
        )
        if not cue or not str(cue).strip() or check_safety(cue)[0]:
            cue = "screen active"
        cue = str(cue).strip()[:max_len]
        if not cue or not cue.startswith("screen "):
            cue = "screen active"
        if display:
            self._debug("[pc] local screen preview: " + cue)
        return cue

    def _task_log(self, display):
        if display and (self.debug or self.confirm_fn is None):
            return self.log
        return lambda *a, **k: None

    def pc_task(self, goal, display=False, feed=True):
        rem = parse_reminder(goal)
        if rem is not None:
            # The Uno requested this tool action (e.g. [pc_task: remind me ...]);
            # the PC only schedules the timer and returns the raw result cue.
            seconds, msg = rem
            rec = self.schedule_reminder(seconds, msg)
            res = {"goal": goal, "command": None, "executed": True, "reason": "",
                   "returncode": 0, "output": "reminder scheduled", "ctx": "did remind",
                   "source": "pc reminder", "reminder": rec}
        else:
            res = execute_pc_task(
                goal, search_fn=self.search_fn, lookup_fn=self.lookup_fn,
                confirm_fn=self.confirm_fn, runner=self.runner,
                log=self._task_log(display),
            )
        ctx = res.get("ctx") or "no data."
        res["ctx"] = ctx
        if feed:
            self._write_line("CTX:" + ctx)
        if res.get("executed") and res.get("returncode", 1) == 0:
            if display:
                self._debug("[pc] completed task: " + goal)
        return res

    def hid(self, action, display=False, feed=True):
        res = execute_hid(
            action, confirm_fn=self.confirm_fn, runner=self.runner,
            log=self._task_log(display),
        )
        ctx = res.get("ctx") or "no data."
        res["ctx"] = ctx
        if feed:
            self._write_line("CTX:" + ctx)
        return res

    def _handle_local_command(self, question, display=True):
        raw = question.strip()
        low = raw.lower()
        if low == "/compact" or low.startswith("/compact "):
            summary = self.compact(display=False)
            if display:
                self.log("pc> memory summary: " + summary)
            return {"normalized": "/compact", "local": True, "memory": summary,
                    "answer": "memory summary: " + summary,
                    "raw_answers": ["memory summary: " + summary]}
        if low == "/save" or low.startswith("/save "):
            self.save_memory(display=False)
            if display:
                self.log("pc> saved")
            return {"normalized": "/save", "local": True, "answer": "saved",
                    "raw_answers": ["saved"]}
        if low == "/facts" or low.startswith("/facts "):
            facts = self.memory.get("facts") or {}
            lines = [f"{k}: {v}" for k, v in facts.items()]
            text = "\n".join(lines) if lines else "(no facts)"
            if display:
                self.log("pc> facts:\n" + text)
            return {"normalized": "/facts", "local": True, "facts": dict(facts),
                    "answer": text, "raw_answers": [text]}
        if low == "/words" or low.startswith("/words "):
            learned = self.memory.get("learned_words") or {}
            lines = [f"{k}: {v}" for k, v in learned.items()]
            text = "\n".join(lines) if lines else "(no learned words)"
            if display:
                self.log("pc> learned words:\n" + text)
            return {"normalized": "/words", "local": True,
                    "learned_words": dict(learned), "answer": text,
                    "raw_answers": [text]}
        if low.startswith("/forget"):
            key = raw[7:].strip().lower()
            if not key:
                return {"normalized": "/forget", "local": True,
                        "answer": "usage: /forget <key>",
                        "raw_answers": ["usage: /forget <key>"]}
            removed = []
            uno_keys = []
            facts = self.memory.setdefault("facts", {})
            for k in list(facts.keys()):
                if k.lower() == key or key in k.lower():
                    facts.pop(k, None)
                    removed.append("fact:" + k)
                    mk = _norm_mem_field(k, UNO_MEM_KSZ, allow_colon=False)
                    if mk and mk not in uno_keys:
                        uno_keys.append(mk)
            learned = self.memory.setdefault("learned_words", {})
            for k in list(learned.keys()):
                if k.lower() == key or key in k.lower():
                    learned.pop(k, None)
                    removed.append("word:" + k)
                    wk = _norm_mem_field("@" + k, UNO_MEM_KSZ, allow_colon=False)
                    if wk and wk not in uno_keys:
                        uno_keys.append(wk)
            # Also clear an EEPROM-only record with this exact key: old facts
            # can exist on the Uno even when the PC memory index has none.
            mk = _norm_mem_field(key, UNO_MEM_KSZ, allow_colon=False)
            if mk and mk not in uno_keys:
                uno_keys.append(mk)
            for mk in uno_keys:
                self._write_line("!mdel:" + mk)
            save_memory_file(self.memory, self.memory_path)
            if uno_keys:
                time.sleep(0.05)
            if removed:
                ans = "forgot " + ", ".join(removed)
            elif uno_keys:
                ans = "not in pc memory; sent uno forget: " + key
            else:
                ans = "not found: " + key
            if display:
                self.log("pc> " + ans)
            return {"normalized": "/forget", "local": True, "removed": removed,
                    "answer": ans, "raw_answers": [ans]}
        if low == "/mood" or low.startswith("/mood "):
            ms = self.memory.get("mood_state") or {}
            mname = ms.get("mood", "unknown")
            ans = "mood: " + str(mname)
            if display:
                self.log("pc> " + ans)
            return {"normalized": "/mood", "local": True, "mood_state": dict(ms),
                    "answer": ans, "raw_answers": [ans]}
        if low == "/help" or low.startswith("/help "):
            help_text = (
                "commands: /compact /save /facts /words /forget <key> /mood "
                "/see_screen /task <goal> /hid <action> /help"
            )
            if display:
                self.log("pc> " + help_text)
            return {"normalized": "/help", "local": True, "answer": help_text,
                    "raw_answers": [help_text]}
        if low == "/see_screen" or low.startswith("/see_screen "):
            cue = self.see_screen(display=False)
            if display:
                self.log("pc> screen: " + cue)
            return {"normalized": "/see_screen", "local": True, "screen": cue,
                    "answer": cue, "raw_answers": [cue]}
        if low.startswith("/task ") or low == "/task":
            goal = raw[5:].strip()
            res = self.pc_task(goal, display=display, feed=False)
            if display:
                if res.get("command"):
                    self.log("pc> command: " + str(res["command"]))
                self.log("pc> " + str(res.get("ctx") or res.get("reason")))
            return {"normalized": "/task", "local": True, "task": res,
                    "tasks": [res],
                    "answer": res.get("output") or res.get("reason") or "",
                    "raw_answers": [res.get("ctx", "")]}
        if low.startswith("/hid ") or low == "/hid":
            action = raw[4:].strip()
            res = self.hid(action, display=display, feed=False)
            if display:
                if res.get("command"):
                    self.log("pc> hid: " + str(res["command"]))
                self.log("pc> " + str(res.get("ctx") or res.get("reason")))
            return {"normalized": "/hid", "local": True, "hid": [res],
                    "answer": res.get("output") or res.get("reason") or "",
                    "raw_answers": [res.get("ctx", "")]}
        return None

    def ask(self, question: str, display=True):
        """
        Send one question through the bridge.  Returns a dict:
        {question, normalized, blocked, layer, category, searches, ctx, answer}
        """
        result = {
            "question": question, "normalized": "", "blocked": False,
            "layer": "", "category": "", "searches": [], "ctx": [],
            "answer": "", "raw_answers": [], "mood": "", "screen": "",
            "tasks": [], "hid": [], "memories": [], "saved_facts": [],
        }
        if question.strip().startswith("/"):
            local = self._handle_local_command(question, display=display)
            if local is not None:
                result.update(local)
                return result
        blocked, cat = check_safety(question)
        if blocked:
            result.update(blocked=True, layer="pc", category=cat,
                          answer=REFUSAL_TEXT, raw_answers=[REFUSAL_LINE])
            if display:
                self._debug(f"[pc] safety filter blocked prompt ({cat}); not sent to Uno.")
                self.log("pc> " + REFUSAL_LINE)
            return result

        nq = normalize_question(question)
        result["normalized"] = nq
        blocked2, cat2 = check_safety(nq)
        if blocked2:
            result.update(blocked=True, layer="pc", category=cat2,
                          answer=REFUSAL_TEXT, raw_answers=[REFUSAL_LINE])
            if display:
                self._debug(f"[pc] safety filter blocked prompt ({cat2}); not sent to Uno.")
                self.log("pc> " + REFUSAL_LINE)
            return result

        # No pre-question context/memory injection here: the Uno owns intent
        # and memory decisions and requests tools/memory in its response stream.
        self._write_line("Q:" + nq)
        self.history.append(nq)
        self.turn_count += 1
        deadline = time.time() + 120.0
        while time.time() < deadline:
            line = self._read_response_line(timeout=max(1.0, deadline - time.time()))
            if line is None:
                raise TimeoutError("timed out waiting for Uno response")
            if line == "PONG":
                continue
            if line.startswith("MEMSAVE:"):
                # Storage infrastructure only: the Uno decided to remember this.
                body = line[8:].strip()
                if ":" in body:
                    k, v = body.split(":", 1)
                    k = _norm_mem_field(k, UNO_MEM_KSZ, allow_colon=False)
                    v = _norm_mem_field(v, UNO_MEM_VSZ, allow_colon=True)
                    if k and v:
                        self.memory.setdefault("facts", {})[k] = v
                        save_memory_file(self.memory, self.memory_path)
                        result["saved_facts"].append((k, v))
                        if display:
                            self._debug(f"[pc] stored Uno memory record: {k} -> {v}")
                continue
            if line.startswith("[mem:") and line.endswith("]"):
                # Retrieval infrastructure only: return candidate raw records;
                # the Uno scores them and decides which one, if any, to use.
                query = line[5:-1].strip()
                records = memory_retrieve(query, self.memory)
                result["memories"].append({"query": query, "records": list(records)})
                if display:
                    self._debug(f"[pc] memory retrieval for {query!r}: {len(records)} record(s)")
                for k, v in records:
                    self._write_line(k + ":" + v)
                self._write_line("")
                continue
            if line.startswith("(mood:"):
                result["mood"] = line
                mname = line[6:].rstrip(") ").strip()
                if mname:
                    self.memory["mood_state"] = {
                        "mood": mname,
                        "updated": datetime.datetime.now().isoformat(timespec="seconds"),
                    }
                    save_memory_file(self.memory, self.memory_path)
                continue
            if line.startswith("[define:") and line.endswith("]"):
                word = _clean(line.split(":", 1)[1][:-1].strip(), max_tokens=1, max_chars=24)
                learned = self.memory.setdefault("learned_words", {})
                picked = learned.get(word, "") if word else ""
                if not picked and word:
                    cand = _simple_short_def(word, max_chars=120)
                    if len(cand.split()) >= 2 and word not in cand.split():
                        picked = cand
                        # Uno-requested definition tool cache (not model memory).
                        learned[word] = _norm_mem_field(cand, UNO_MEM_VSZ, allow_colon=False)
                        save_memory_file(self.memory, self.memory_path)
                if not picked and word:
                    res = search_with_timeout(f"define {word} meaning", timeout=SEARCH_TIMEOUT, search_fn=self.search_fn)
                    for r in _safe_results(res):
                        for raw_s in re.split(r"(?<=[.!?])\s+", f"{r.get('body') or ''} . {r.get('title') or ''}"):
                            snip = _clean_web_sentence(raw_s)
                            if not snip or ".." in snip:
                                continue
                            m = re.search(r"\b" + re.escape(word) + r"s?\s+(?:is|are|means|refers to)\s+((?:an?\s+|the\s+)?[^.;,]{5,200})", snip, re.I)
                            if not m:
                                continue
                            cand_full = re.split(r"\b(?:consisting of|composed of|by which|in which|which|that|where|when)\b", m.group(1), maxsplit=1, flags=re.I)[0].strip()
                            cand_full = re.sub(r"\b(?:by|of|to|with|for|in|on|at|from|and|or)$", "", cand_full, flags=re.I).strip()
                            cand_full = _norm_mem_field(cand_full, 200, allow_colon=False)
                            if len(cand_full.split()) >= 2 and word not in cand_full.split():
                                picked = cand_full
                                # Uno-requested definition tool cache.
                                learned[word] = _norm_mem_field(cand_full, UNO_MEM_VSZ, allow_colon=False)
                                break
                        if picked:
                            break
                    if picked:
                        save_memory_file(self.memory, self.memory_path)
                picked = _norm_mem_field(picked, 120, allow_colon=False) if picked else ""
                ctx = f"web what is {word} : {picked}" if (word and picked) else "no data."
                if check_safety(ctx)[0]:
                    ctx = "no data."
                self._write_line("CTX:" + ctx)
                result["ctx"].append(ctx)
                if display:
                    self._debug("[pc] define ctx sent: " + ctx)
                continue
            if line == "[see_screen]":
                cue = self.see_screen(display=False)
                ctx = f"web screen : {cue}"
                if check_safety(ctx)[0]:
                    ctx = "web screen : screen active"
                self._write_line("CTX:" + ctx)
                result["ctx"].append(ctx)
                if display:
                    self._debug("[pc] screen vision ctx sent: " + ctx)
                continue
            if line.startswith("[pc_task:") and line.endswith("]"):
                goal = line[9:-1].strip()
                if "<word>" in goal:
                    unks = find_unknown_content_words(question)
                    raw_toks = re.findall(r"[a-z]+", expand_contractions(question).lower())
                    repl = unks[0] if unks else (raw_toks[-1] if raw_toks else "app")
                    goal = goal.replace("<word>", repl)
                res = self.pc_task(goal, display=display, feed=True)
                result["tasks"].append(res)
                result["ctx"].append(res.get("ctx", ""))
                continue
            if line.startswith("[hid:") and line.endswith("]"):
                action = line[5:-1].strip()
                res = self.hid(action, display=display, feed=True)
                result["hid"].append(res)
                result["ctx"].append(res.get("ctx", ""))
                continue
            if line.startswith("[search:") and line.endswith("]"):
                if line.startswith("[search: "):
                    query = line[9:-1].strip()
                else:
                    query = line[7:-1].strip()
                result["searches"].append(query)
                qblocked, qcat = check_safety(query)
                if qblocked or not query:
                    if display:
                        self._debug(f"[pc] generated search query blocked ({qcat or 'empty'}); sending CTX:refuse")
                    self._write_line("CTX:refuse")
                    result["ctx"].append(None)
                    continue
                live_ctx = build_live_tool_ctx(query, question, self.memory)
                if live_ctx is not None:
                    if display:
                        self._debug(f"[pc] live tool ctx sent: {live_ctx}")
                    self._write_line("CTX:" + live_ctx)
                    result["ctx"].append(live_ctx)
                    continue
                t0 = time.time()
                search_query = _web_search_query(query, question)
                if display:
                    self._debug(f'[pc] live DuckDuckGo search (strict safesearch): "{search_query}"')
                results = search_with_timeout(search_query, timeout=SEARCH_TIMEOUT,
                                              search_fn=self.search_fn)
                ctx, chosen = build_ctx(search_query, results, user_question=question)
                cblocked, _ccat = check_safety(ctx)
                if cblocked:
                    ctx = "no data."
                # Hard deadline: always answer inside the Uno's 3 s window.
                elapsed = time.time() - t0
                if elapsed > 4.20:
                    if display:
                        self._debug(f"[pc] search took {elapsed:.2f}s; sending safe fallback ctx")
                    ctx = "no data."
                if display:
                    if chosen is not None:
                        self._debug(f"[pc] ctx ({len(ctx)} chars) sent: {ctx}")
                    else:
                        self._debug(f"[pc] no safe search result; sending fallback ctx: {ctx}")
                self._write_line("CTX:" + ctx)
                result["ctx"].append(ctx)
                continue
            if line.startswith("a: "):
                answer = line[3:].strip()
                result["raw_answers"].append(line)
                result["answer"] = answer
                return result
            # Ignore any other status text, but keep waiting for a:.

        raise TimeoutError("timed out waiting for answer from Uno")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=f"PC bridge for UnoLM v{UNOLM_VERSION}")
    ap.add_argument("--port", default=None,
                    help="serial port (default: auto-detect; e.g. /dev/cu.usbmodem1101 "
                         "on macOS or /dev/ttyACM0 on Linux; env UNO_PORT overrides)")
    ap.add_argument("--ask", action="append", default=None,
                    help="ask one question and exit (repeatable)")
    ap.add_argument("--no-reset-delay", action="store_true")
    ap.add_argument("--debug", action="store_true",
                    help="show [pc] debug logs (search/ctx/screen details)")
    args = ap.parse_args()

    port = resolve_serial_port(args.port)
    bridge = UnoBridge(port, reset_delay=0.2 if args.no_reset_delay else 1.6,
                       debug=args.debug)
    try:
        if args.ask:
            for q in args.ask:
                res = bridge.ask(q)
                print()
            return
        print(f"UnoLM v{UNOLM_VERSION} bridge ready on {port}. Type a question, or 'exit'/'quit'.")
        print("Commands: /compact /save /see_screen /task <goal> /hid <action>")
        print("Layer 2 safety filter active; DuckDuckGo SafeSearch strict.")
        while True:
            try:
                q = input("you> ")
            except EOFError:
                break
            q = q.strip()
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                break
            if q.lower() in ("clear", "cls"):
                os.system("clear")
                continue
            try:
                res = bridge.ask(q)
            except Exception as exc:
                print(f"[bridge error] {exc}")
            print()
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
