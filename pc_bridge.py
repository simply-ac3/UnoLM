#!/usr/bin/env python3
"""pc_bridge.py -- dumb execution / I/O pipe for UnoLM v5.

The bridge does ZERO NLP, zero prompt formatting, zero scoring, zero text
generation and zero answer composition.  All parsing, intent routing, math,
memory, timers, sentence scoring and response wording run on the Arduino Uno
R3.  This process only moves bytes over the serial port and services the
atomic primitives the Uno asks for:

    ?q <query>         -> raw retrieval waterfall for the Uno's own fact
                          scorer: Open-Meteo weather (city / --location /
                          IP geolocation), local clock (time/date/day),
                          DuckDuckGo Instant Answer, Wikipedia OpenSearch +
                          REST summary, DuckDuckGo HTML/Lite snippets; raw
                          sentence lines (HTML stripped, wrapped <= 176 chars)
                          are accumulated until at least two sentences exist;
                          the Uno scores them, picks two and phrases the reply
    ?word <term>       -> raw dictionary/web snippet ASCII lines, blank line
    ?def <word>        -> raw dictionaryapi.dev definition sentences, blank line
                          (only for one unknown word the ?q waterfall could not
                          resolve; the Uno scores/phrases the lines itself)
    !mem save <line>   -> append one raw memory line to memory.tsv -> ok | err
    !mem find <kw>     -> stream every memory.tsv line raw, blank line (Uno scores)
    !sys               -> CPU:xx RAM:xx BAT:xx NET:x   (one raw line)
    !clip              -> raw clipboard ASCII lines, blank line
    !act run <request> -> execute one on-chip-approved canonical request
                          (open/volume/mute/play/pause/next/lock/screenshot/
                          suspend/type/quit/close/kill/delete/move/run) -> ok | err
    !act <id> <arg>    -> legacy numeric whitelist -> ok | err

Uno -> PC lines printed to the terminal:
    a: <answer>            visible answer (also used for timers / briefing)
    PING / PONG            handshake

Usage:
    python pc_bridge.py [--port DEV] [--location CITY] [--ask "question"]
    (serial port auto-detected: macOS /dev/cu.usbmodem*, Linux /dev/ttyACM*;
     UNO_PORT env overrides; UNOLM_LOCATION sets the default weather city)
"""
import argparse
import glob
import html as _html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    serial = None
    list_ports = None

UNOLM_VERSION = "5.0"
USER_AGENT = "UnoLM/" + UNOLM_VERSION
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")
IS_WINDOWS = os.name == "nt"

_MAC_PATTERNS = ("/dev/cu.usbmodem*", "/dev/cu.usbserial*", "/dev/cu.wchusbserial*", "/dev/cu.SLAB_USBtoUART*")
_LINUX_PATTERNS = ("/dev/ttyACM*", "/dev/ttyUSB*")

# ---------------------------------------------------------------------------
# Serial port selection (macOS + Linux)
# ---------------------------------------------------------------------------
def list_serial_ports():
    """Return candidate Uno serial ports, best first."""
    scored = []
    try:
        for info in list_ports.comports() if list_ports else []:
            dev = info.device or ""
            if not dev:
                continue
            if IS_MACOS and str(getattr(info, "hwid", "") or "").strip().lower() in ("", "n/a"):
                continue
            low = dev.lower()
            if any(x in low for x in ("bluetooth", "debug-console")):
                continue
            if IS_MACOS and dev.startswith("/dev/tty."):
                cu = "/dev/cu." + dev[len("/dev/tty."):]
                if os.path.exists(cu):
                    dev = cu
            desc = " ".join(str(x or "") for x in (getattr(info, "description", ""),
                                                   getattr(info, "manufacturer", ""),
                                                   getattr(info, "product", ""))).lower()
            score = 0
            if any(k in desc for k in ("arduino", "uno", "wch", "ch340", "usb serial", "usbmodem", "usbserial")):
                score += 10
            if getattr(info, "vid", None) in (0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4):
                score += 10
            if IS_MACOS and dev.startswith("/dev/cu."):
                score += 5
            if IS_LINUX and (dev.startswith("/dev/ttyACM") or dev.startswith("/dev/ttyUSB")):
                score += 5
            scored.append((score, dev))
    except Exception:
        pass
    ordered = []
    for _s, dev in sorted(scored, key=lambda x: (-x[0], x[1])):
        if dev not in ordered:
            ordered.append(dev)
    patterns = _MAC_PATTERNS if IS_MACOS else (_LINUX_PATTERNS if IS_LINUX else ())
    for pat in patterns:
        for dev in sorted(glob.glob(pat)):
            if dev not in ordered:
                ordered.append(dev)
    return ordered


def default_serial_port():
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
    if port and str(port) not in ("auto", "default"):
        port = str(port)
        if IS_MACOS and port.startswith("/dev/tty."):
            cu = "/dev/cu." + port[len("/dev/tty."):]
            if os.path.exists(cu):
                return cu
        return port
    return default_serial_port()


# ---------------------------------------------------------------------------
# Helper: run a command without a shell (monkeypatchable in tests)
# ---------------------------------------------------------------------------
def _run(argv, timeout=4.0):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or ""
    except Exception as exc:
        return 1, "", str(exc)


def _ascii_lines(text, max_lines=24, max_chars=900, width=110):
    """Transport hygiene only: keep printable ASCII, wrap long text to lines."""
    if not text:
        return []
    out = []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for raw in text.split("\n"):
        line = "".join(ch if (32 <= ord(ch) < 127 or ch == "\t") else " " for ch in raw).strip()
        if not line:
            continue
        while len(line) > width:
            cut = line.rfind(" ", 0, width + 1)
            if cut < width // 2:
                cut = width
            out.append(line[:cut].strip())
            line = line[cut:].strip()
        if line:
            out.append(line)
        if len(out) >= max_lines:
            break
    res, used = [], 0
    for ln in out[:max_lines]:
        if used + len(ln) > max_chars:
            break
        res.append(ln)
        used += len(ln)
    return res


# ---------------------------------------------------------------------------
# ?word  -> raw dictionary / web snippet ASCII
# ---------------------------------------------------------------------------
def _wiki_raw(term):
    slug = urllib.parse.quote(term.strip().replace(" ", "_"))
    for host in ("en.wikipedia.org", "simple.wikipedia.org"):
        try:
            url = "https://" + host + "/api/rest_v1/page/summary/" + slug
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=2.0) as r:
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
            if data.get("type") != "disambiguation" and data.get("extract"):
                return str(data.get("extract"))
        except Exception:
            continue
    return ""


def _ddg_raw(term):
    return "\n".join(_ddg_html(term))


def word_lookup(term):
    """Return raw ASCII lines for ?word <term> (no text processing)."""
    term = str(term or "").strip()
    if not term:
        return []
    raw = _wiki_raw(term)
    if not raw:
        raw = _ddg_raw(term)
    return _ascii_lines(raw, max_lines=14, max_chars=700)


# ---------------------------------------------------------------------------
# ?q <query> -> raw text lines only (?q is built and scored on the Uno)
# ---------------------------------------------------------------------------
def _http_json(url, timeout=2.5):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def _sentences(text):
    """Mechanical ASCII line split on sentence punctuation (transport format)."""
    text = " ".join(str(text or "").split())
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _html_text(s):
    """Transport hygiene only: strip tags, citation markers and entities."""
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = _html.unescape(s)
    s = re.sub(r"\[\d+\]|\[[a-z]\]", "", s)          # [1], [a], [b] citation markers
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)            # "China ." -> "China."
    return " ".join(s.split())


def _ddg_html(query):
    """DuckDuckGo HTML/Lite fallback: raw HTML-stripped result snippets."""
    data = urllib.parse.urlencode({"q": query, "kp": "1"}).encode()
    hdr = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
    out = []
    pages = (("https://lite.duckduckgo.com/lite/",
              r"class=['\"][^'\"]*result-snippet[^'\"]*['\"][^>]*>(.*?)</td>"),
             ("https://html.duckduckgo.com/html/",
              r"class=['\"][^'\"]*result__snippet[^'\"]*['\"][^>]*>(.*?)</(?:a|div|td|span)>"))
    for url, pat in pages:
        try:
            req = urllib.request.Request(url, data=data, headers=hdr)
            with urllib.request.urlopen(req, timeout=2.5) as r:
                raw = r.read().decode("utf-8", errors="replace")
        except Exception:
            continue
        snips = 0
        for m in re.finditer(pat, raw, re.S | re.I):
            txt = _html_text(m.group(1))
            if len(txt) < 15:
                continue
            out.extend(_sentences(txt))
            snips += 1
            if snips >= 2 or len(out) >= 4:
                break
        if len(out) >= 2:
            break
    return out[:4]


def _single_token(query):
    """True for a one-word query (the only case that needs the title gate)."""
    return len(re.findall(r"[a-z0-9]+", str(query or "").lower())) == 1


def _term_match(term, title):
    """Mechanical source-acceptance gate for single-token queries: the returned
    Wikipedia title / DuckDuckGo Instant Answer heading must match the queried
    word (exact, prefix, or simple plural/-ed/-ing lemma).  No fuzzy matching:
    a gibberish term cannot be 'corrected' into an unrelated entity."""
    t = re.sub(r"[^a-z0-9]+", "", str(term or "").lower())
    words = re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).split()
    if not t or not words:
        return False
    for w in words:
        if w == t or (len(t) >= 3 and w.startswith(t)) or (len(w) >= 3 and t.startswith(w)):
            return True
        for a, b in ((t, w), (w, t)):
            if b in (a + "s", a + "es", a + "ed", a + "ing", a + "d", a + "r") or (a.endswith("e") and b == a[:-1] + "ing"):
                return True
    return False


def _ddg_instant(query):
    """DuckDuckGo Instant Answer API -> raw answer/abstract/related strings."""
    url = ("https://api.duckduckgo.com/?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"}))
    d = _http_json(url)
    if not isinstance(d, dict):
        return []
    single = _single_token(query)
    if single and not _term_match(query, d.get("Heading")):
        return []
    for key in ("Answer", "AbstractText", "Definition"):
        v = d.get(key)
        if isinstance(v, str) and v.strip():
            out = _sentences(v)
            if out:
                return out[:8]
    if single:
        return []                      # RelatedTopics are other entities (Constanze/Indira...): let Wikipedia answer
    out = []
    for item in (d.get("RelatedTopics") or [])[:2]:
        if isinstance(item, dict) and isinstance(item.get("Text"), str):
            out.extend(_sentences(item["Text"]))
        if len(out) >= 4:
            break
    return out[:4]


def _wiki_search(query):
    """Wikipedia OpenSearch -> first title -> REST summary extract sentences."""
    url = ("https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "opensearch", "search": query, "limit": "1", "format": "json"}))
    d = _http_json(url)
    title = ""
    try:
        if isinstance(d, list) and len(d) > 1 and d[1]:
            title = str(d[1][0])
    except Exception:
        title = ""
    if not title:
        return []
    if _single_token(query) and not _term_match(query, title):
        return []                      # reject OpenSearch fuzzy matches (florbnic -> Florence)
    slug = urllib.parse.quote(title.replace(" ", "_"))
    for host in ("en.wikipedia.org", "simple.wikipedia.org"):
        try:
            req = urllib.request.Request("https://%s/api/rest_v1/page/summary/%s" % (host, slug),
                                         headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=2.5) as r:
                j = json.loads(r.read().decode("utf-8", errors="ignore"))
            if j.get("type") != "disambiguation" and j.get("extract"):
                return _sentences(str(j["extract"]))[:6]
        except Exception:
            continue
    return []


_LOOKUP_CACHE = {}          # raw line cache: query -> (expiry, lines); cuts repeat API calls
_LOOKUP_TTL = 300.0

_WX_WORDS = ("weather", "forecast", "temp", "temperature", "rain", "snow")
_WX_FILLER = {"weather", "forecast", "temp", "temperature", "rain", "snow", "what", "whats",
              "is", "are", "the", "in", "at", "of", "for", "on", "today", "now", "current",
              "currently", "like", "how", "it", "a", "an", "and", "please", "s"}
_TIME_WORDS = ("time", "date", "day", "clock")
DEFAULT_LOCATION = None  # --location / UNOLM_LOCATION override for "weather" without a city

# WMO weather interpretation codes -> plain words (raw data mapping)
_WMO = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog",
        48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "dense drizzle",
        56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
        65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
        73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
        81: "rain showers", 82: "heavy rain showers", 85: "snow showers", 86: "snow showers",
        95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail"}


def _geocode(name):
    g = _http_json("https://geocoding-api.open-meteo.com/v1/search?" +
                   urllib.parse.urlencode({"name": name, "count": "1", "language": "en", "format": "json"}))
    try:
        loc = g["results"][0]
        return loc["latitude"], loc["longitude"], (loc.get("name") or name)
    except Exception:
        return None


def _ip_location():
    """Raw IP geolocation for a weather query with no city word."""
    for url in ("http://ip-api.com/json/", "https://ipinfo.io/json"):
        d = _http_json(url, timeout=2.0)
        if not isinstance(d, dict):
            continue
        lat, lon = d.get("lat"), d.get("lon")
        if lat is None and d.get("loc"):
            try:
                lat, lon = str(d["loc"]).split(",")[:2]
            except Exception:
                continue
        if lat is None or lon is None:
            continue
        city = d.get("city") or d.get("region") or d.get("country") or ""
        try:
            return float(lat), float(lon), str(city)
        except Exception:
            continue
    return None


def _weather(query):
    """Open-Meteo raw weather text (only when weather/forecast/temp/rain/snow was asked)."""
    raw_words = re.findall(r"[a-z]+", str(query or "").lower())
    city_words = [w for w in raw_words if w not in _WX_FILLER]
    if city_words:
        loc = _geocode(" ".join(city_words))
    else:
        loc = _geocode(DEFAULT_LOCATION) if DEFAULT_LOCATION else _ip_location()
        if not loc and DEFAULT_LOCATION:
            loc = _ip_location()
    if not loc:
        return []
    lat, lon, name = loc
    f = _http_json("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(
        {"latitude": lat, "longitude": lon,
         "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
         "daily": "temperature_2m_max,temperature_2m_min",
         "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
         "timezone": "auto", "forecast_days": "1"}))
    try:
        cur, day = f["current"], f["daily"]
        desc = _WMO.get(int(cur.get("weather_code", 0)), "unclear")
        low = str(name).lower()
        return ["Current weather in %s is %dF and %s with %d mph wind." %
                (low, round(float(cur["temperature_2m"])), desc, round(float(cur["wind_speed_10m"]))),
                "Today's high in %s is %dF and the low is %dF." %
                (low, round(float(day["temperature_2m_max"][0])), round(float(day["temperature_2m_min"][0])))]
    except Exception:
        return []


def _time_raw():
    return ["time is %s." % time.strftime("%H:%M"),
            "date is %s." % time.strftime("%Y-%m-%d"),
            "day is %s." % time.strftime("%A").lower()]


def query_lookup(query):
    """Raw pipe for ?q: forwards the Uno-built query, returns raw text lines.

    No NLP, no query rewriting, no scoring and no summarization: mechanical
    keyword dispatch (weather -> Open-Meteo, time/date/day -> clock) then the
    raw waterfall DuckDuckGo Instant Answer -> Wikipedia OpenSearch/summary ->
    DuckDuckGo HTML/Lite snippets, accumulated until at least two sentences
    are available.  For a single-token query the first two sources are gated
    on a title/heading match (exact/prefix/lemma) and the fuzzy HTML/Lite
    snippet fallback is skipped.  Sentence splitting / HTML stripping / ASCII
    wrapping are pure transport framing; the Uno scores the lines, picks the
    best two sentences and phrases the answer.
    """
    q = " ".join(str(query or "").split())
    if not q:
        return []
    words = re.findall(r"[a-z0-9]+", q.lower())
    wx = any(w in _WX_WORDS for w in words)
    tm = (not wx) and any(w in _TIME_WORDS for w in words) and len(words) <= 2
    lines = []
    if wx:
        lines = _weather(q)
    elif tm:
        lines = _time_raw()
    else:
        hit = _LOOKUP_CACHE.get(q.lower())
        if hit and hit[0] > time.time():
            return list(hit[1])
    # Single-token queries are gated on an exact/prefix/lemma title or heading
    # match (see _term_match) and never fall back to fuzzy DuckDuckGo HTML/Lite
    # guesses, so a gibberish word returns zero lines and the Uno says
    # "i do not know." instead of answering with an unrelated entity.
    sources = [_ddg_instant, _wiki_search] + ([] if _single_token(q) else [_ddg_html])
    for src in sources:
        if len(lines) >= 2:
            break
        try:
            lines.extend(src(q) or [])
        except Exception:
            continue
    out = _ascii_lines("\n".join(lines), max_lines=20, max_chars=1500, width=176)
    if not wx and not tm:
        if len(_LOOKUP_CACHE) >= 48:
            _LOOKUP_CACHE.clear()
        _LOOKUP_CACHE[q.lower()] = (time.time() + _LOOKUP_TTL, list(out))
    return out


def dict_lookup(term):
    """Raw pipe for ?def: dictionaryapi.dev definitions for one word.

    No NLP: raw definition sentences (HTML stripped, wrapped <= 176 chars) are
    returned for the Uno's own ?q scorer to pick and phrase.
    """
    w = re.sub(r"[^a-z0-9' -]", "", str(term or "").lower()).strip()
    if not w:
        return []
    key = "def:" + w
    hit = _LOOKUP_CACHE.get(key)
    if hit and hit[0] > time.time():
        return list(hit[1])
    out = []
    data = _http_json("https://api.dictionaryapi.dev/api/v2/entries/en/" + urllib.parse.quote(w), timeout=2.5)
    if isinstance(data, list):
        lines = []
        for entry in data[:2]:
            if not isinstance(entry, dict):
                continue
            for m in (entry.get("meanings") or [])[:3]:
                for d in (m.get("definitions") or [])[:3]:
                    t = str(d.get("definition") or "").strip()
                    if t:
                        lines.append(t[:180])
        out = _ascii_lines("\n".join(lines), max_lines=12, max_chars=1200, width=176)
    if len(_LOOKUP_CACHE) >= 48:
        _LOOKUP_CACHE.clear()
    _LOOKUP_CACHE[key] = (time.time() + _LOOKUP_TTL, list(out))
    return out


# ---------------------------------------------------------------------------
# Host-backed storage (!mem / !todo / !pref): raw TSV lines only, no parsing
# ---------------------------------------------------------------------------
DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def _tsv_path(name):
    return os.path.join(DATA_DIR, name)


def _tsv_read(name, max_lines=200, max_chars=4000, width=110):
    """Return every stored raw line of a TSV store (storage read only)."""
    try:
        p = _tsv_path(name)
        if not os.path.exists(p):
            return []
        with open(p) as f:
            lines = [l.rstrip("\n") for l in f if l.strip()]
    except Exception:
        return []
    return _ascii_lines("\n".join(lines), max_lines=max_lines, max_chars=max_chars, width=width)


def mem_save(text):
    """Append one raw memory line to memory.tsv (deduplicated exact-line append)."""
    t = " ".join(str(text or "").split())
    if not t:
        return False
    try:
        p = _tsv_path("memory.tsv")
        if os.path.exists(p):
            with open(p) as f:
                if any(l.rstrip("\n") == t for l in f):
                    return True
        with open(p, "a") as f:
            f.write(t + "\n")
        return True
    except Exception:
        return False


def mem_find(keywords=""):
    """Stream every stored memory line (no filtering/ranking: the Uno scores)."""
    return _tsv_read("memory.tsv", max_lines=160, max_chars=3600, width=110)


# ---------------------------------------------------------------------------
# !clip -> raw clipboard ASCII
# ---------------------------------------------------------------------------
def read_clipboard():
    if IS_MACOS:
        cands = [["pbpaste"]]
    else:
        cands = [["wl-paste", "-n"], ["xclip", "-selection", "clipboard", "-o"],
                 ["xsel", "--clipboard", "--output"]]
    for argv in cands:
        if not shutil.which(argv[0]):
            continue
        rc, out, _ = _run(argv, timeout=2.0)
        if rc == 0:
            return out
    return ""


# ---------------------------------------------------------------------------
# !sys -> CPU:xx RAM:xx BAT:xx NET:x  (fixed 2-digit fields)
# ---------------------------------------------------------------------------
def _cpu_percent():
    if IS_MACOS:
        rc, out, _ = _run(["top", "-l", "1", "-n", "0", "-s", "0"], timeout=2.0)
        m = re.search(r"CPU usage:\s*([\d.]+)%\s*user,\s*([\d.]+)%\s*sys", out or "")
        if m:
            return int(round(float(m.group(1)) + float(m.group(2))))
        rc, out, _ = _run(["ps", "-A", "-o", "%cpu="], timeout=1.5)
        vals = [float(x) for x in re.findall(r"[\d.]+", out or "")]
        return int(round(sum(vals) / max(1, os.cpu_count() or 1))) if vals else 0
    try:
        def snap():
            with open("/proc/stat") as f:
                parts = [int(x) for x in f.readline().split()[1:9]]
            idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
            return sum(parts), idle
        t1, i1 = snap()
        time.sleep(0.08)
        t2, i2 = snap()
        dt, di = t2 - t1, i2 - i1
        if dt > 0:
            return int(round(100.0 * (dt - di) / dt))
    except Exception:
        pass
    try:
        return int(round(os.getloadavg()[0] * 100.0 / max(1, os.cpu_count() or 1)))
    except Exception:
        return 0


def _ram_percent():
    if IS_MACOS:
        try:
            rc, out, _ = _run(["sysctl", "-n", "hw.memsize"], timeout=1.5)
            total = int(out.strip())
            rc, vm, _ = _run(["vm_stat"], timeout=1.5)
            pm = re.search(r"page size of (\d+) bytes", vm)
            page = int(pm.group(1)) if pm else 4096
            vals = {k.strip(): int(v) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.", vm, re.M)}
            used = (vals.get("Pages active", 0) + vals.get("Pages wired down", 0)
                    + vals.get("Pages occupied by compressor", 0))
            if total > 0 and used > 0:
                return int(round(100.0 * used * page / total))
        except Exception:
            pass
        return 0
    try:
        vals = {}
        with open("/proc/meminfo") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    vals[k.strip()] = int(v.strip().split()[0])
        total = vals.get("MemTotal", 0)
        avail = vals.get("MemAvailable", vals.get("MemFree", total))
        if total > 0:
            return int(round(100.0 * (total - avail) / total))
    except Exception:
        pass
    return 0


def _battery_percent():
    if IS_MACOS:
        rc, out, _ = _run(["pmset", "-g", "batt"], timeout=1.5)
        m = re.search(r"(\d+)%", out or "")
        return int(m.group(1)) if m else -1
    for base in sorted(glob.glob("/sys/class/power_supply/BAT*")):
        try:
            with open(base + "/capacity") as f:
                return int(f.read().strip())
        except Exception:
            continue
    return -1


def _network_up():
    if IS_MACOS:
        rc, _o, _e = _run(["route", "-n", "get", "default"], timeout=1.5)
        return 1 if rc == 0 else 0
    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                parts = line.split()
                if len(parts) >= 2 and parts[1] == "00000000":
                    return 1
    except Exception:
        pass
    return 0


def sys_line():
    """Raw fixed-width metrics line: CPU:xx RAM:xx BAT:xx NET:x (BAT:-- if none)."""
    cpu = max(0, min(99, int(_cpu_percent())))
    ram = max(0, min(99, int(_ram_percent())))
    bat = int(_battery_percent())
    net = 1 if _network_up() else 0
    bat_s = "--" if bat < 0 else "%02d" % max(0, min(99, bat))
    return "CPU:%02d RAM:%02d BAT:%s NET:%d" % (cpu, ram, bat_s, net)


# ---------------------------------------------------------------------------
# !act <id> <arg> -> whitelisted desktop actions (ok | err)
# ---------------------------------------------------------------------------
_LINUX_APP_HINTS = {
    "calculator": ["gnome-calculator", "kcalc", "galculator", "qalculate-gtk"],
    "browser": ["google-chrome", "chromium", "firefox"],
    "chrome": ["google-chrome", "google-chrome-stable", "chromium"],
    "firefox": ["firefox"],
    "terminal": ["x-terminal-emulator", "gnome-terminal", "konsole", "xterm"],
    "files": ["nautilus", "dolphin", "thunar"],
    "editor": ["gedit", "kate", "mousepad"],
    "notes": ["gedit", "kate"],
}
_MAC_APP_ALIASES = {"calculator": "Calculator", "browser": "Safari", "chrome": "Google Chrome",
                    "firefox": "Firefox", "terminal": "Terminal", "files": "Finder",
                    "editor": "TextEdit", "notes": "Notes", "music": "Music", "spotify": "Spotify",
                    "vscode": "Visual Studio Code", "discord": "Discord", "steam": "Steam"}


def _clean_arg(arg):
    a = " ".join(str(arg or "").split())
    return a[:64]


def _spawn_ok(argv, timeout=4.0):
    rc, _o, _e = _run(argv, timeout=timeout)
    return rc == 0


def _spawn_detached(argv):
    """Start a GUI app detached (monkeypatched in unit tests)."""
    subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def execute_action(action_id, arg=""):
    """Execute one whitelisted desktop action.  Returns True on success."""
    try:
        aid = int(action_id)
    except Exception:
        return False
    arg = _clean_arg(arg)
    if aid == 1:  # open app
        if not arg:
            return False
        if IS_MACOS:
            app = _MAC_APP_ALIASES.get(arg.lower(), " ".join(w.capitalize() for w in arg.split()))
            return _spawn_ok(["open", "-a", app])
        low = arg.lower()
        for cand in _LINUX_APP_HINTS.get(low, []) + [low, low.replace(" ", "-"), low.replace(" ", "_")]:
            if shutil.which(cand):
                try:
                    _spawn_detached([cand])
                    return True
                except Exception:
                    continue
        if shutil.which("gtk-launch"):
            return _spawn_ok(["gtk-launch", low])
        return False
    if aid == 2:  # open URL
        if not arg or not re.fullmatch(r"[A-Za-z0-9./:_?=&%+-]+", arg):
            return False
        url = arg if re.match(r"^https?://", arg) else "https://" + arg
        return _spawn_ok(["open", url] if IS_MACOS else ["xdg-open", url])
    if aid == 3:  # media play/pause
        if IS_MACOS:
            return _spawn_ok(["osascript", "-e", 'tell application "Music" to playpause'])
        return _spawn_ok(["playerctl", "play-pause"])
    if aid == 4:  # media next
        if IS_MACOS:
            return _spawn_ok(["osascript", "-e", 'tell application "Music" to next track'])
        return _spawn_ok(["playerctl", "next"])
    if aid == 5:  # media previous
        if IS_MACOS:
            return _spawn_ok(["osascript", "-e", 'tell application "Music" to previous track'])
        return _spawn_ok(["playerctl", "previous"])
    if aid in (6, 7):  # volume up / down
        delta = 10 if aid == 6 else -10
        if IS_MACOS:
            return _spawn_ok(["osascript", "-e",
                              "set volume output volume ((output volume of (get volume settings)) + %d)" % delta])
        if shutil.which("pactl"):
            return _spawn_ok(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "%+d%%" % delta])
        if shutil.which("amixer"):
            return _spawn_ok(["amixer", "-q", "sset", "Master", "%d%%%s" % (abs(delta), "+" if delta > 0 else "-")])
        return False
    if aid == 8:  # mute toggle
        if IS_MACOS:
            return _spawn_ok(["osascript", "-e",
                              "set volume output muted (not (output muted of (get volume settings)))"])
        if shutil.which("pactl"):
            return _spawn_ok(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"])
        if shutil.which("amixer"):
            return _spawn_ok(["amixer", "-q", "sset", "Master", "toggle"])
        return False
    if aid == 9:  # file lookup
        if not arg or not re.fullmatch(r"[A-Za-z0-9._ -]+", arg):
            return False
        if IS_MACOS:
            return _spawn_ok(["mdfind", "-name", arg])
        return _spawn_ok(["find", os.path.expanduser("~"), "-maxdepth", "4", "-iname", "*%s*" % arg])
    if aid == 10:  # lock screen (firmware gates with confirmation)
        if IS_MACOS:
            rc, _o, _e = _run(["osascript", "-e",
                               'tell application "System Events" to keystroke "q" using {command down, control down}'])
            return rc == 0
        for argv in (["loginctl", "lock-session"], ["xdg-screensaver", "lock"],
                     ["gnome-screensaver-command", "-l"]):
            if shutil.which(argv[0]):
                return _spawn_ok(argv)
        return False
    return False


_SHELL_ALLOW = {"date", "uptime", "uname", "df", "free", "ls", "pwd", "whoami", "hostname"}
_SHELL_ALLOW2 = {("ip", "addr"), ("ip", "a"), ("ip", "route"), ("sw_vers",), ("uname", "-a")}


def _screenshot():
    if IS_MACOS:
        path = os.path.join(os.path.expanduser("~"), "Desktop", "unolM_screenshot.png")
        return _spawn_ok(["screencapture", "-x", path], timeout=5.0)
    for argv in (["grim"], ["gnome-screenshot", "-f", "/tmp/unolm_screenshot.png"], ["scrot", "/tmp/unolm_screenshot.png"]):
        if shutil.which(argv[0]):
            return _spawn_ok(argv, timeout=5.0)
    return False


def _quit_app(arg):
    name = _clean_arg(arg)
    if not name:
        return False
    if IS_MACOS:
        esc = name.replace('"', '\\"')
        rc, _o, _e = _run(["osascript", "-e", 'tell application "%s" to quit' % esc], timeout=4.0)
        if rc == 0:
            return True
    rc, _o, _e = _run(["pkill", "-x", name.split()[0]], timeout=3.0)
    return rc == 0


def _trash_path(arg):
    p = os.path.expanduser(_clean_arg(arg))
    if not p or not os.path.exists(p):
        return False
    if IS_MACOS:
        esc = p.replace("\\", "\\\\").replace('"', '\\"')
        rc, _o, _e = _run(["osascript", "-e",
                           'tell application "Finder" to delete POSIX file "%s"' % esc], timeout=5.0)
        if rc == 0:
            return True
    for argv in (["gio", "trash", p], ["trash-put", p]):
        if shutil.which(argv[0]):
            return _spawn_ok(argv, timeout=5.0)
    return False


def _move_src_dst(arg):
    parts = re.split(r"\s+to\s+", _clean_arg(arg), maxsplit=1)

    
    if len(parts) != 2:
        return False
    src, dst = os.path.expanduser(parts[0]), os.path.expanduser(parts[1])
    if not src or not dst or not os.path.exists(src):
        return False
    if IS_MACOS or IS_LINUX:
        rc, _o, _e = _run(["mv", "--", src, dst], timeout=4.0)
        return rc == 0
    return False


def _type_text(arg):
    text = str(arg or "")[:80]
    if not text:
        return False
    if IS_MACOS:
        esc = text.replace("\\", "\\\\").replace('"', '\\"')
        rc, _o, _e = _run(["osascript", "-e",
                           'tell application "System Events" to keystroke "%s"' % esc], timeout=4.0)
        return rc == 0
    if shutil.which("xdotool"):
        return _spawn_ok(["xdotool", "type", "--delay", "12", "--", text], timeout=5.0)
    return False


def _shell_readonly(cmd):
    toks = [t for t in str(cmd or "").split() if t]
    if not toks:
        return False
    if toks[0] not in _SHELL_ALLOW and tuple(toks[:2]) not in _SHELL_ALLOW2 and tuple(toks[:1]) not in _SHELL_ALLOW2:
        return False
    if any(ch in ";&|`$><" or ch.isspace() for t in toks for ch in t):
        return False
    rc, _o, _e = _run(toks, timeout=3.0)
    return rc == 0


def execute_run(request):
    """Execute one canonical !act run request (approved on-chip).  Returns bool."""
    req = " ".join(str(request or "").split())
    if not req:
        return False
    toks = req.split(" ")
    verb, arg = toks[0], " ".join(toks[1:])
    if verb == "open":
        if not arg:
            return False
        if "." in arg and " " not in arg:
            return execute_action(2, arg)
        return execute_action(1, arg)
    if verb == "volume":
        return arg in ("up", "down") and execute_action(6 if arg == "up" else 7, "")
    if verb == "mute":
        return execute_action(8, "")
    if verb == "play":
        return _spawn_ok(["osascript", "-e", 'tell application "Music" to play'] if IS_MACOS
                         else ["playerctl", "play"], timeout=4.0) if (IS_MACOS or shutil.which("playerctl")) else False
    if verb == "pause":
        return _spawn_ok(["osascript", "-e", 'tell application "Music" to pause'] if IS_MACOS
                         else ["playerctl", "pause"], timeout=4.0) if (IS_MACOS or shutil.which("playerctl")) else False
    if verb == "next":
        return execute_action(4, "")
    if verb == "lock":
        return execute_action(10, "")
    if verb == "screenshot":
        return _screenshot()
    if verb == "suspend":
        if IS_MACOS:
            return _spawn_ok(["pmset", "sleepnow"], timeout=4.0)
        return _spawn_ok(["systemctl", "suspend"], timeout=4.0)
    if verb == "type":
        return _type_text(arg)
    if verb in ("quit", "close", "kill"):
        return _quit_app(arg)
    if verb == "delete":
        return _trash_path(arg)
    if verb == "move":
        return _move_src_dst(arg)
    if verb in ("run", "execute"):
        return _shell_readonly(arg)
    return False


# ---------------------------------------------------------------------------
# Bridge: serial transport + primitive servicing
# ---------------------------------------------------------------------------
class UnoBridge:
    def __init__(self, port=None, baud=115200, reset_delay=1.6, log=print, on_answer=None):
        if serial is None:
            raise RuntimeError("pyserial is not installed in this environment")
        self.port = resolve_serial_port(port)
        self.baud = baud
        self.log = log
        self.on_answer = on_answer
        self._pong_seen = False
        self._boot_seen = False
        self._out_lock = threading.Lock()
        self._answer_ev = threading.Event()
        self._answers = []
        self._stop = threading.Event()
        self.ser = serial.Serial(self.port, baud, timeout=0.05, write_timeout=1.0)
        time.sleep(reset_delay)
        # PING/PONG handshake; the thread services primitives that may arrive
        # during/after the handshake (the first PING triggers the briefing).
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        ok = False
        deadline = time.time() + 8.0
        while time.time() < deadline and not ok:
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass
            self._write_line("PING")
            end = time.time() + 0.5
            while time.time() < end:
                if self._pong_seen:
                    ok = True
                    break
                time.sleep(0.02)
        if not ok:
            self._stop.set()
            raise RuntimeError("Uno did not respond to PING/PONG handshake on " + self.port)
        # The first PING also triggers the Uno's boot briefing: it requests
        # !sys (serviced by the reader thread) and then prints an `a:` line.
        # Wait for that line so the first question cannot race its !sys I/O.
        boot_deadline = time.time() + 5.0
        while time.time() < boot_deadline and not self._boot_seen:
            time.sleep(0.02)

    def _write_line(self, line):
        with self._out_lock:
            self.ser.write((line + "\n").encode("ascii", errors="replace"))
            self.ser.flush()

    def _send_block(self, lines, gap=0.0):
        # gap paces lines so the Uno (2-byte UART RX buffer) can score each
        # line before the next arrives; it is pure transport pacing.  The
        # line's own wire time is added because ser.write() returns once the
        # bytes are queued, not once they have been transmitted.
        baud = getattr(self, "baud", 115200) or 115200
        for ln in lines:
            self._write_line(ln)
            time.sleep(gap + (len(ln) + 1) * 10.0 / baud)
        self._write_line("")

    def _read_loop(self):
        buf = bytearray()
        while not self._stop.is_set():
            try:
                b = self.ser.read(1)
            except Exception:
                break
            if not b:
                continue
            if b == b"\n":
                line = buf.decode("latin-1", errors="replace").strip("\r")
                buf.clear()
                if line:
                    self._handle_uno_line(line)
            elif b != b"\r":
                buf.extend(b)
                if len(buf) > 600:
                    buf.clear()

    def _handle_uno_line(self, line):
        if line == "PONG":
            self._pong_seen = True
            return
        if line.startswith("?q "):
            self._send_block(query_lookup(line[3:].strip()), gap=0.012)
            return
        if line.startswith("?word "):
            term = line[6:].strip()
            self._send_block(word_lookup(term), gap=0.008)
            return
        if line.startswith("?def "):
            self._send_block(dict_lookup(line[5:].strip()), gap=0.008)
            return
        if line == "!sys":
            self._write_line(sys_line())
            return
        if line == "!clip":
            self._send_block(_ascii_lines(read_clipboard(), max_lines=14, max_chars=700), gap=0.012)
            return
        if line.startswith("!mem "):
            rest = line[5:].strip()
            if rest.startswith("save "):
                self._write_line("ok" if mem_save(rest[5:]) else "err")
            elif rest.startswith("find "):
                self._send_block(mem_find(rest[5:]), gap=0.006)
            else:
                self._write_line("err")
            return
        if line.startswith("!act run "):
            self._write_line("ok" if execute_run(line[9:].strip()) else "err")
            return
        if line.startswith("!act"):
            parts = line[4:].strip().split(" ", 1)
            aid = parts[0] if parts else ""
            arg = parts[1] if len(parts) > 1 else ""
            self._write_line("ok" if execute_action(aid, arg) else "err")
            return
        if line.startswith("a: "):
            ans = line[3:].strip()
            self._boot_seen = True
            self._answers.append(ans)
            self._answer_ev.set()
            if self.on_answer is not None:
                self.on_answer(ans)
            else:
                print("uno> " + ans, flush=True)
            return
        # ignore anything else on the wire

    def ask(self, question, timeout=120.0):
        """Send raw Q:<question> and wait for the next 'a:' answer."""
        self._answer_ev.clear()
        n0 = len(self._answers)
        self._write_line("Q:" + str(question))
        end = time.time() + timeout
        while time.time() < end:
            if len(self._answers) > n0:
                return self._answers[-1]
            self._answer_ev.wait(0.2)
        raise TimeoutError("timed out waiting for Uno answer")

    def close(self):
        self._stop.set()
        try:
            self.ser.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Dumb I/O pipe for UnoLM v" + UNOLM_VERSION)
    ap.add_argument("--port", default=None, help="serial port (default: auto-detect; UNO_PORT env overrides)")
    ap.add_argument("--location", default=None, help="default city for weather queries with no city word (or UNOLM_LOCATION env)")
    ap.add_argument("--ask", action="append", default=None, help="send one question and exit (repeatable)")
    ap.add_argument("--no-reset-delay", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    global DEFAULT_LOCATION
    DEFAULT_LOCATION = args.location or os.environ.get("UNOLM_LOCATION") or None
    port = resolve_serial_port(args.port)
    bridge = UnoBridge(port, reset_delay=0.2 if args.no_reset_delay else 1.6,
                       on_answer=(lambda a: None) if args.ask else None)
    try:
        if args.ask:
            for q in args.ask:
                ans = bridge.ask(q)
                print("a: " + ans, flush=True)
            return 0
        print("UnoLM v%s dumb bridge ready on %s. Type a question, or 'exit'/'quit'." % (UNOLM_VERSION, port))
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
            try:
                bridge.ask(q)
            except Exception as exc:
                print("[bridge error] %s" % exc)
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
