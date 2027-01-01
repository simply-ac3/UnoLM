#!/usr/bin/env python3
"""test_e2e.py -- unit + (optional) hardware checks for UnoLM v5.

The PC bridge is a dumb I/O pipe: these unit checks verify its cross-platform
primitives (?word, !sys, !clip, !act) with simulated Linux/macOS environments
and never talk to the Uno.  Without --unit-only, a connected Uno is exercised
with the real serial protocol.

Usage:
  .venv/bin/python test_e2e.py --unit-only
  .venv/bin/python test_e2e.py [--port /dev/cu.usbmodem1101 | /dev/ttyACM0]
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time

import pc_bridge


class FakeSerial:
    """In-memory serial for unit-testing UnoBridge without hardware."""
    def __init__(self, responder):
        self.responder = responder
        self.tx = bytearray()
        self._buf = []
        self.written = []

    def write(self, data):
        for ch in data.decode("latin-1", errors="replace"):
            if ch == "\n":
                self.written.append("".join(self._buf))
                out = self.responder("".join(self._buf))
                self._buf = []
                for ln in out or []:
                    self.tx.extend((ln + "\n").encode("ascii", errors="replace"))
            else:
                self._buf.append(ch)
        return len(data)

    def read(self, n=1):
        if not self.tx:
            time.sleep(0.01)
            return b""
        b = bytes(self.tx[:1])
        del self.tx[:1]
        return b

    def flush(self):
        pass

    def reset_input_buffer(self):
        pass

    def close(self):
        pass


def fake_responder(line):
    if line == "PING":
        return ["PONG", "a: ready."]
    if line.startswith("Q:"):
        return ["a: test answer."]
    if line == "!sys":
        return ["CPU:11 RAM:22 BAT:33 NET:1"]
    if line.startswith("?word "):
        return ["a raw snippet line", ""]
    if line == "!clip":
        return ["clip line one", "clip line two", ""]
    if line.startswith("!act"):
        return ["ok"]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None)
    ap.add_argument("--unit-only", action="store_true")
    ap.add_argument("--offline-question", default="who are you?")
    ap.add_argument("--offline-answer", default="i am uno, a tiny bot on an arduino uno board.")
    ap.add_argument("--no-reset-delay", action="store_true")
    args = ap.parse_args()

    failures, results = [], []

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(("[%s] %s" % (status, name)) + ((" -- " + detail) if detail else ""), flush=True)
        results.append((name, cond))
        if not cond:
            failures.append(name)

    # ---------------- serial port handling ----------------
    saved = (pc_bridge.IS_MACOS, pc_bridge.IS_LINUX, pc_bridge.list_serial_ports,
             pc_bridge.shutil.which, pc_bridge._run, pc_bridge.os.path.exists,
             os.environ.pop("UNO_PORT", None))
    try:
        pc_bridge.IS_MACOS, pc_bridge.IS_LINUX = False, True
        pc_bridge.list_serial_ports = lambda: []
        check("Linux serial fallback is /dev/ttyACM0", pc_bridge.default_serial_port() == "/dev/ttyACM0",
              repr(pc_bridge.default_serial_port()))
        os.environ["UNO_PORT"] = "/dev/ttyUSB7"
        check("UNO_PORT env override", pc_bridge.default_serial_port() == "/dev/ttyUSB7")
        os.environ.pop("UNO_PORT", None)
        pc_bridge.IS_MACOS, pc_bridge.IS_LINUX = True, False
        check("macOS serial fallback is /dev/cu.usbmodem1101",
              pc_bridge.default_serial_port() == "/dev/cu.usbmodem1101")
        pc_bridge.os.path.exists = lambda p: p == "/dev/cu.usbmodem42"
        check("macOS /dev/tty.* maps to /dev/cu.* twin",
              pc_bridge.resolve_serial_port("/dev/tty.usbmodem42") == "/dev/cu.usbmodem42")

        # ---------------- !sys raw metrics line ----------------
        orig = (pc_bridge._cpu_percent, pc_bridge._ram_percent, pc_bridge._battery_percent, pc_bridge._network_up)
        pc_bridge._cpu_percent = lambda: 23
        pc_bridge._ram_percent = lambda: 61
        pc_bridge._battery_percent = lambda: 88
        pc_bridge._network_up = lambda: 1
        line = pc_bridge.sys_line()
        check("!sys raw line format CPU:xx RAM:xx BAT:xx NET:x",
              line == "CPU:23 RAM:61 BAT:88 NET:1", repr(line))
        pc_bridge._battery_percent = lambda: -1
        pc_bridge._network_up = lambda: 0
        line = pc_bridge.sys_line()
        check("!sys line handles missing battery + net down",
              line == "CPU:23 RAM:61 BAT:-- NET:0", repr(line))
        (pc_bridge._cpu_percent, pc_bridge._ram_percent,
         pc_bridge._battery_percent, pc_bridge._network_up) = orig

        # ---------------- !act whitelisted actions ----------------
        calls = []

        def fake_run(argv, timeout=4.0):
            calls.append(list(argv))
            return 0, "", ""
        pc_bridge._run = fake_run

        pc_bridge.IS_MACOS, pc_bridge.IS_LINUX = True, False
        calls.clear()
        ok = pc_bridge.execute_action(1, "calculator")
        check("macOS open app (alias Calculator)", ok and calls and calls[-1] == ["open", "-a", "Calculator"],
              repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(1, "notes app")  # not an alias -> title-case app
        check("macOS open unknown app is title-cased", ok and calls and calls[-1][:2] == ["open", "-a"],
              repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(2, "example.com")
        check("macOS open URL adds https://", ok and calls and calls[-1] == ["open", "https://example.com"],
              repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(6, "")
        check("macOS volume up uses osascript", ok and calls and calls[-1][0] == "osascript", repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(10, "")
        check("macOS lock screen uses System Events hotkey",
              ok and calls and "System Events" in " ".join(calls[-1]), repr(calls[-1:]))

        pc_bridge.IS_MACOS, pc_bridge.IS_LINUX = False, True
        saved_which = pc_bridge.shutil.which
        pc_bridge.shutil.which = lambda name: ("/usr/bin/" + name) if name in (
            "gnome-calculator", "playerctl", "pactl", "loginctl", "wl-paste", "xdg-open") else None
        calls.clear()
        orig_spawn = getattr(pc_bridge, "_spawn_detached", None)
        pc_bridge._spawn_detached = lambda argv: calls.append(list(argv))
        ok = pc_bridge.execute_action(1, "calculator")
        pc_bridge._spawn_detached = orig_spawn
        check("Linux open app resolves hint binary", ok and calls and calls[-1][0] == "gnome-calculator",
              repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(2, "https://example.org")
        check("Linux open URL uses xdg-open", ok and calls and calls[-1] == ["xdg-open", "https://example.org"],
              repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(3, "")
        check("Linux play/pause uses playerctl", ok and calls and calls[-1] == ["playerctl", "play-pause"])
        calls.clear()
        ok = pc_bridge.execute_action(6, "")
        check("Linux volume up uses pactl",
              ok and calls and calls[-1][:3] == ["pactl", "set-sink-volume", "@DEFAULT_SINK@"], repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(8, "")
        check("Linux mute toggles pactl sink", ok and calls and calls[-1][0] == "pactl")
        calls.clear()
        ok = pc_bridge.execute_action(9, "report.txt")
        check("Linux file lookup uses find", ok and calls and calls[-1][0] == "find"
              and "*report.txt*" in calls[-1], repr(calls[-1:]))
        calls.clear()
        ok = pc_bridge.execute_action(10, "")
        check("Linux lock screen uses loginctl", ok and calls and calls[-1] == ["loginctl", "lock-session"])
        check("action ids outside whitelist rejected",
              not pc_bridge.execute_action(11, "") and not pc_bridge.execute_action("x", "")
              and not pc_bridge.execute_action(2, "bad url!"))
        check("file lookup rejects shell metacharacters", not pc_bridge.execute_action(9, "a;rm -rf /"))

        # ---------------- !clip raw clipboard ----------------
        pc_bridge._run = lambda argv, timeout=2.0: (0, "hello clipboard\nsecond line\n", "")
        txt = pc_bridge.read_clipboard()
        check("Linux clipboard read via wl-paste", txt.startswith("hello clipboard"), repr(txt))
        pc_bridge.IS_MACOS, pc_bridge.IS_LINUX = True, False
        pc_bridge.shutil.which = lambda name: "/usr/bin/pbpaste" if name == "pbpaste" else None
        calls.clear()
        txt = pc_bridge.read_clipboard()
        check("macOS clipboard read via pbpaste", "hello clipboard" in txt)

        # ---------------- ?word raw lookup ----------------
        pc_bridge._wiki_raw = lambda term: "A raw Wikipedia extract.\nWith two lines."
        lines = pc_bridge.word_lookup("photosynthesis")
        check("?word returns raw ASCII lines", lines == ["A raw Wikipedia extract.", "With two lines."], repr(lines))
        pc_bridge._wiki_raw = lambda term: ""
        pc_bridge._ddg_raw = lambda term: "snippet one"
        check("?word falls back to raw web snippets", pc_bridge.word_lookup("quantum") == ["snippet one"])
        check("?word empty term returns no lines", pc_bridge.word_lookup("") == [])
        raw_lines = pc_bridge._ascii_lines("caf\u00e9 \u2713 ok\n" + ("word " * 60), max_lines=14)
        check("stream ASCII hygiene strips non-ASCII and wraps",
              all(all(32 <= ord(c) < 127 or c == "\t" for c in ln) for ln in raw_lines)
              and all(len(ln) <= 110 for ln in raw_lines), repr(raw_lines[:2]))
    finally:
        (pc_bridge.IS_MACOS, pc_bridge.IS_LINUX, pc_bridge.list_serial_ports,
         pc_bridge.shutil.which, pc_bridge._run, pc_bridge.os.path.exists,
         _uno) = saved
        if _uno is not None:
            os.environ["UNO_PORT"] = _uno

    # ---------------- UnoBridge transport with fake serial ----------------
    if pc_bridge.serial is not None:
        orig_serial = pc_bridge.serial.Serial
        pc_bridge.serial.Serial = lambda *a, **k: FakeSerial(fake_responder)
        orig_prims = (pc_bridge.sys_line, pc_bridge.word_lookup, pc_bridge.read_clipboard,
                      pc_bridge.query_lookup, pc_bridge.execute_run, pc_bridge.dict_lookup,
                      pc_bridge.DATA_DIR)
        pc_bridge.sys_line = lambda: "CPU:11 RAM:22 BAT:33 NET:1"
        pc_bridge.word_lookup = lambda term: ["a raw snippet line"]
        pc_bridge.read_clipboard = lambda: "clip line one\nclip line two\n"
        pc_bridge.query_lookup = lambda q: ["q raw line one", "q raw line two"]
        pc_bridge.execute_run = lambda req: req == "open calculator"
        pc_bridge.dict_lookup = lambda term: ["def raw line one."]
        tmp_mem = tempfile.mkdtemp(prefix="unolm_e2e_")
        pc_bridge.DATA_DIR = tmp_mem
        try:
            br = pc_bridge.UnoBridge("fake", reset_delay=0.05, on_answer=lambda a: None)
            check("UnoBridge PING/PONG handshake with fake serial", True)
            check("UnoBridge.ask round-trip", br.ask("hello?") == "test answer.")
            check("UnoBridge services !sys line", pc_bridge.sys_line().startswith("CPU:"))
            br._handle_uno_line("!sys")
            time.sleep(0.05)
            check("UnoBridge replies raw metrics line",
                  "CPU:11 RAM:22 BAT:33 NET:1" in br.ser.written, repr(br.ser.written[-3:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("?word photosynthesis")
            time.sleep(0.05)
            check("UnoBridge services ?word primitive with raw lines + blank terminator",
                  br.ser.written[n0:] == ["a raw snippet line", ""], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("!clip")
            time.sleep(0.05)
            check("UnoBridge services !clip with raw lines + blank terminator",
                  br.ser.written[n0:] == ["clip line one", "clip line two", ""], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("?q capital germany")
            time.sleep(0.05)
            check("UnoBridge services ?q primitive with raw lines + blank terminator",
                  br.ser.written[n0:] == ["q raw line one", "q raw line two", ""], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("?def quixotic")
            time.sleep(0.05)
            check("UnoBridge services ?def primitive with raw lines + blank terminator",
                  br.ser.written[n0:] == ["def raw line one.", ""], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("!mem save my favorite food is sushi.")
            br._handle_uno_line("!mem save my favorite food is sushi.")
            time.sleep(0.05)
            mem_file = [l.rstrip("\n") for l in open(os.path.join(tmp_mem, "memory.tsv")) if l.strip()]
            check("UnoBridge !mem save appends one raw memory.tsv line (deduped) and replies ok",
                  br.ser.written[n0:] == ["ok", "ok"] and mem_file == ["my favorite food is sushi."],
                  repr((br.ser.written[n0:], mem_file)))
            n0 = len(br.ser.written)
            br._handle_uno_line("!mem find favorite")
            time.sleep(0.05)
            check("UnoBridge !mem find streams memory.tsv lines raw + blank terminator",
                  br.ser.written[n0:] == ["my favorite food is sushi.", ""], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("!mem bogus")
            time.sleep(0.05)
            check("UnoBridge !mem unknown verb -> err", br.ser.written[n0:] == ["err"], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("!act 3")
            time.sleep(0.05)
            check("UnoBridge services !act reply", br.ser.written[n0:] == ["ok"], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("!act run open calculator")
            time.sleep(0.05)
            check("UnoBridge services !act run reply", br.ser.written[n0:] == ["ok"], repr(br.ser.written[n0:]))
            n0 = len(br.ser.written)
            br._handle_uno_line("!act run install x")
            time.sleep(0.05)
            check("UnoBridge !act run failure -> err", br.ser.written[n0:] == ["err"], repr(br.ser.written[n0:]))
            br.close()
        finally:
            pc_bridge.serial.Serial = orig_serial
            (pc_bridge.sys_line, pc_bridge.word_lookup, pc_bridge.read_clipboard,
             pc_bridge.query_lookup, pc_bridge.execute_run, pc_bridge.dict_lookup,
             pc_bridge.DATA_DIR) = orig_prims
            shutil.rmtree(tmp_mem, ignore_errors=True)

    # ---------------- ?q raw pipe + !act run executor ----------------
    saved_q = (pc_bridge._http_json, pc_bridge._weather, pc_bridge._time_raw,
               pc_bridge._ddg_instant, pc_bridge._wiki_search, pc_bridge._ddg_html,
               pc_bridge._run, pc_bridge._spawn_ok, pc_bridge.execute_action,
               pc_bridge._screenshot, pc_bridge._type_text, pc_bridge._quit_app,
               pc_bridge._trash_path, pc_bridge._move_src_dst,
               pc_bridge.IS_MACOS, pc_bridge.IS_LINUX, pc_bridge.DEFAULT_LOCATION,
               pc_bridge.urllib.request.urlopen)
    try:
        calls = []

        def _ql(q):
            pc_bridge._LOOKUP_CACHE.clear()
            return pc_bridge.query_lookup(q)

        wx = ["Current weather in tokyo is 26F and overcast with 10 mph wind.", "Today's high in tokyo is 30F and the low is 18F."]
        tm = ["time is 14:32.", "date is 2026-12-31.", "day is thursday."]
        pc_bridge._weather = lambda q: (calls.append("weather"), list(wx))[1]
        pc_bridge._time_raw = lambda: (calls.append("time"), list(tm))[1]
        pc_bridge._ddg_instant = lambda q: (calls.append("ddg"), ["ddg raw answer."])[1]
        pc_bridge._wiki_search = lambda q: (calls.append("wiki"), ["wiki raw sentence one.", "wiki raw sentence two."])[1]
        pc_bridge._ddg_html = lambda q: (calls.append("html"), ["html raw snippet."])[1]
        lines = _ql("weather tokyo")
        check("?q weather query is forwarded to Open-Meteo raw feed",
              lines == wx and calls == ["weather"], repr((calls, lines)))
        calls.clear()
        lines = _ql("time")
        check("?q time query is forwarded to system clock (time + date + day)",
              lines == tm and calls == ["time"], repr((calls, lines)))
        calls.clear()
        pc_bridge._ddg_instant = lambda q: (calls.append("ddg"), [])[1]
        lines = _ql("capital germany")
        check("?q raw pipe order: DDG Instant Answer -> Wikipedia (raw lines only)",
              calls == ["ddg", "wiki"] and lines == ["wiki raw sentence one.", "wiki raw sentence two."], repr((calls, lines)))
        calls.clear()
        pc_bridge._wiki_search = lambda q: (calls.append("wiki"), ["wiki raw sentence."])[1]
        lines = _ql("capital germany")
        check("?q waterfall tops up to 2 sentences with DDG HTML/Lite snippets",
              calls == ["ddg", "wiki", "html"] and lines == ["wiki raw sentence.", "html raw snippet."], repr((calls, lines)))
        calls.clear()
        pc_bridge._ddg_instant = lambda q: (calls.append("ddg"), ["one sentence.", "two sentences."])[1]
        lines = _ql("capital germany")
        check("?q waterfall stops once two sentences are available",
              calls == ["ddg"] and lines == ["one sentence.", "two sentences."], repr((calls, lines)))
        pc_bridge._ddg_instant, pc_bridge._wiki_search, pc_bridge._ddg_html = saved_q[3], saved_q[4], saved_q[5]
        # DDG HTML/Lite snippet parser: HTML stripped, [n] markers dropped, top 2 snippets
        class _Resp:
            def __init__(self, data): self.data = data
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return self.data.encode()
        page = ("<td class='result-snippet'><b>Capital</b> of Germany is Berlin.[1] It is big.</td>"
                "<td class='result-snippet'>Second snippet here for testing.</td>"
                "<td class='result-snippet'>third snippet dropped entirely.</td>")
        pc_bridge.urllib.request.urlopen = lambda req, timeout=2.5: _Resp(page)
        out = pc_bridge._ddg_html("capital germany")
        check("DDG HTML/Lite snippets stripped and split into raw sentences",
              out == ["Capital of Germany is Berlin.", "It is big.", "Second snippet here for testing."], repr(out))
        pc_bridge._http_json = lambda url, timeout=2.5: {"Answer": "Paris is the capital of France.", "AbstractText": "", "RelatedTopics": []}
        out = pc_bridge._ddg_instant("capital france")
        check("DDG Instant Answer returns raw sentence lines", out == ["Paris is the capital of France."], repr(out))
        pc_bridge._weather = saved_q[1]
        pc_bridge._http_json = lambda url, timeout=2.5: ({"results": [{"latitude": 35.6, "longitude": 139.7, "name": "Tokyo"}]}
                                                          if "geocoding" in url else
                                                          {"current": {"temperature_2m": 26.4, "wind_speed_10m": 10.2, "weather_code": 3},
                                                           "daily": {"temperature_2m_max": [30.2], "temperature_2m_min": [18.1]}})
        out = pc_bridge._weather("weather tokyo")
        check("Open-Meteo raw weather lines (F / mph, current + high/low)",
              out == ["Current weather in tokyo is 26F and overcast with 10 mph wind.",
                      "Today's high in tokyo is 30F and the low is 18F."], repr(out))
        pc_bridge.DEFAULT_LOCATION = "Paris"
        calls.clear()
        pc_bridge._http_json = lambda url, timeout=2.5: (calls.append(url), {"results": [{"latitude": 48.8, "longitude": 2.3, "name": "Paris"}]}
                                                         if "geocoding" in url else
                                                         {"current": {"temperature_2m": 50.0, "wind_speed_10m": 5.0, "weather_code": 0},
                                                          "daily": {"temperature_2m_max": [55.0], "temperature_2m_min": [40.0]}})[1]
        out = pc_bridge._weather("weather")
        check("weather with no city uses --location override",
              out and out[0] == "Current weather in paris is 50F and clear sky with 5 mph wind."
              and any("geocoding" in u and "Paris" in u for u in calls), repr((calls, out)))
        pc_bridge.DEFAULT_LOCATION = None

        def fake_http(url, timeout=2.5):
            if "ip-api" in url:
                return {"status": "success", "city": "Austin", "lat": 30.27, "lon": -97.74}
            return {"current": {"temperature_2m": 70.0, "wind_speed_10m": 4.0, "weather_code": 1},
                    "daily": {"temperature_2m_max": [75.0], "temperature_2m_min": [60.0]}}
        pc_bridge._http_json = fake_http
        out = pc_bridge._weather("weather")
        check("weather with no city uses IP geolocation",
              out and out[0] == "Current weather in austin is 70F and mainly clear with 4 mph wind.", repr(out))

        # ---------------- single-token gating (no gibberish fuzzy collisions) ----------------
        check("_term_match accepts exact / prefix / lemma titles",
              pc_bridge._term_match("zyzzyva", "Zyzzyva") and pc_bridge._term_match("einstein", "Albert Einstein")
              and pc_bridge._term_match("jokes", "Joke") and pc_bridge._term_match("photosynthesis", "Photosynthesis")
              and pc_bridge._term_match("tesla", "Tesla, Inc.") and pc_bridge._term_match("quantum", "Quantum computing"))
        check("_term_match rejects unrelated fuzzy titles (florbnic -> Florence / Floronic Man)",
              not pc_bridge._term_match("florbnic", "Florence") and not pc_bridge._term_match("florbnic", "Floronic Man")
              and not pc_bridge._term_match("zargleflax", "Flaxseed"))
        pc_bridge._http_json = lambda url, timeout=2.5: {"Heading": "Florence", "AbstractText": "Florence is a city.", "RelatedTopics": []}
        check("DDG Instant heading mismatch is rejected for a single-token query", pc_bridge._ddg_instant("florbnic") == [])
        pc_bridge._http_json = lambda url, timeout=2.5: {"Heading": "Zyzzyva", "AbstractText": "Zyzzyva is a genus of weevils.", "RelatedTopics": []}
        check("DDG Instant heading match is accepted for a single-token query",
              pc_bridge._ddg_instant("zyzzyva") == ["Zyzzyva is a genus of weevils."])
        pc_bridge._http_json = lambda url, timeout=2.5: {"Heading": "Albert Einstein", "AbstractText": "Albert Einstein was a physicist.", "RelatedTopics": []}
        check("DDG Instant heading word match accepts 'einstein' -> 'Albert Einstein'",
              pc_bridge._ddg_instant("einstein") == ["Albert Einstein was a physicist."])
        pc_bridge._http_json = lambda url, timeout=2.5: {"Heading": "Mozart", "AbstractText": "",
                                                          "RelatedTopics": [{"Text": "Constanze Mozart A German soprano."}]}
        check("single-token DDG Instant skips RelatedTopics (other entities) so Wikipedia can answer",
              pc_bridge._ddg_instant("mozart") == [])
        check("multi-token DDG Instant still uses RelatedTopics when no abstract exists",
              pc_bridge._ddg_instant("mozart family") == ["Constanze Mozart A German soprano."])
        check("HTML snippet hygiene strips [a]/[b] citation markers and space before punctuation",
              pc_bridge._html_text("<b>Rome</b>[b] is the capital of Italy .") == "Rome is the capital of Italy.")

        class _Resp2:
            def __init__(self, data): self.data = data
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return self.data.encode()
        calls.clear()
        pc_bridge._http_json = lambda url, timeout=2.5: (calls.append("osearch"), ["florbnic", ["Florence"], [""], ["http://x"]])[1]
        pc_bridge.urllib.request.urlopen = lambda req, timeout=2.5: (calls.append("summary"), _Resp2('{"extract":"Florence is a city.","type":"standard"}'))[1]
        check("Wikipedia OpenSearch fuzzy title is rejected for a single-token query",
              pc_bridge._wiki_search("florbnic") == [] and calls == ["osearch"], repr(calls))
        calls.clear()
        pc_bridge._http_json = lambda url, timeout=2.5: (calls.append("osearch"), ["zyzzyva", ["Zyzzyva"], [""], ["http://x"]])[1]
        pc_bridge.urllib.request.urlopen = lambda req, timeout=2.5: (calls.append("summary"), _Resp2('{"extract":"Zyzzyva is a genus of weevils. It was described in 1922.","type":"standard"}'))[1]
        check("Wikipedia title match is accepted and summarized for a single-token query",
              pc_bridge._wiki_search("zyzzyva") == ["Zyzzyva is a genus of weevils.", "It was described in 1922."] and calls == ["osearch", "summary"], repr(calls))
        calls.clear()
        pc_bridge._ddg_instant = lambda q: (calls.append("ddg"), [])[1]
        pc_bridge._wiki_search = lambda q: (calls.append("wiki"), [])[1]
        pc_bridge._ddg_html = lambda q: (calls.append("html"), ["html raw snippet."])[1]
        lines = _ql("florbnic")
        check("single-token ?q with no title/heading match returns zero lines (no DDG Lite fallback)",
              lines == [] and calls == ["ddg", "wiki"], repr((calls, lines)))
        calls.clear()
        lines = _ql("quantum computing")
        check("multi-token ?q still falls back to DDG HTML/Lite snippets",
              calls == ["ddg", "wiki", "html"] and lines == ["html raw snippet."], repr((calls, lines)))
        # raw-response cache: repeat search queries do not re-hit the network
        pc_bridge._LOOKUP_CACHE.clear()
        calls.clear()
        pc_bridge._ddg_instant = lambda q: (calls.append("ddg"), ["cached raw sentence one.", "cached raw sentence two."])[1]
        a1 = pc_bridge.query_lookup("cache probe")
        a2 = pc_bridge.query_lookup("cache probe")
        check("?q search lookups are cached (raw lines, no repeat API calls)",
              a1 == ["cached raw sentence one.", "cached raw sentence two."] and a2 == a1 and calls == ["ddg"], repr((calls, a1, a2)))
        # ---------------- ?def raw dictionary pipe ----------------
        pc_bridge._LOOKUP_CACHE.clear()
        calls.clear()
        pc_bridge._http_json = lambda url, timeout=2.5: (calls.append(url), [{"meanings": [
            {"definitions": [{"definition": "Possessing or acting with the desire to do noble deeds."},
                             {"definition": "Exceedingly idealistic."}]}]}])[1]
        d1 = pc_bridge.dict_lookup("Quixotic!")
        d2 = pc_bridge.dict_lookup("quixotic")
        check("?def returns raw dictionary definition lines and caches the result",
              d1 == ["Possessing or acting with the desire to do noble deeds.", "Exceedingly idealistic."]
              and d2 == d1 and len(calls) == 1 and calls[0].endswith("/api/v2/entries/en/quixotic"),
              repr((calls, d1)))
        pc_bridge._http_json = lambda url, timeout=2.5: None
        check("?def unknown word / garbage input returns no lines",
              pc_bridge.dict_lookup("florbnic") == [] and pc_bridge.dict_lookup("!!!") == [])
        pc_bridge._LOOKUP_CACHE.clear()

        # ---------------- generated model-anchor whitelist (gen_vocab.py + dataset_v5.txt) ----------------
        import gen_vocab as gv
        _here = os.path.dirname(os.path.abspath(pc_bridge.__file__))
        vocab_txt = open(os.path.join(_here, "uno_llm", "vocab.h")).read()

        def _u16(name):
            m = re.search(r"static const uint16_t %s\[\] PROGMEM = \{(.*?)\};" % name, vocab_txt, re.S)
            return [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []

        def _ah(prompt):
            return gv.anchor_hash(gv.anchor_prompt_ids(prompt))

        _hashes, _exc = _u16("MODEL_ANCHOR_HASHES"), _u16("MODEL_ANCHOR_EXC")
        check("vocab.h carries generated MODEL_ANCHOR_HASHES + MODEL_ANCHOR_EXC tables",
              len(_hashes) > 100 and len(_exc) >= 3, "hashes=%d exc=%d" % (len(_hashes), len(_exc)))
        ident = ["what is your name?", "who are you?", "are you a robot?", "who made you?",
                 "tell me a joke?", "how are you?", "can you help me?", "what is your favorite color?"]

        def _model_routed(p):
            toks = gv._norm_tokens(p.lower())
            in_table = _ah(p) in _hashes or _ah(p) in _exc
            return in_table or not any(gv._is_content_word(t) for t in toks)   # whitelist or empty ?q query

        check("chat/identity/joke/empathy prompts route to the neural model (whitelist or empty ?q query)",
              all(_model_routed(p) for p in ident), repr([p for p in ident if not _model_routed(p)]))
        check("'what is your name?' / 'tell me a joke?' are explicitly in MODEL_ANCHOR_HASHES",
              _ah("what is your name?") in _hashes and _ah("tell me a joke?") in _hashes)
        facts = ["what is the capital of france?", "what is the moon?", "what is a robot?",
                 "what is the weather today?", "what is the price of bitcoin?", "what is the latest news?"]
        check("factual / live-info questions are not in the anchor whitelist",
              all(_ah(p) not in _hashes and _ah(p) not in _exc for p in facts),
              repr([p for p in facts if _ah(p) in _hashes or _ah(p) in _exc]))
        check("low-margin plain anchors are in MODEL_ANCHOR_EXC",
              all(_ah(p) in _exc for p in ("hey", "hey there", "nice to meet you")), repr(_exc))
        _regen_hashes, _regen_exc, _stats = gv.build_anchor_tables()
        check("vocab.h anchor tables are in sync with gen_vocab.py + dataset_v5.txt",
              _regen_hashes == _hashes and _regen_exc == _exc, repr(_stats))
        check("MODEL_ANCHOR_COUNT / MODEL_ANCHOR_EXC_COUNT macros match table sizes",
              ("#define MODEL_ANCHOR_COUNT %d" % len(_hashes)) in vocab_txt
              and ("#define MODEL_ANCHOR_EXC_COUNT %d" % len(_exc)) in vocab_txt)

        pc_bridge.IS_MACOS, pc_bridge.IS_LINUX = True, False
        calls.clear()
        pc_bridge.execute_action = lambda aid, arg="": (calls.append(("act", int(aid), arg)), True)[1]
        ok = (pc_bridge.execute_run("open calculator") and pc_bridge.execute_run("open example.com")
              and pc_bridge.execute_run("volume up") and pc_bridge.execute_run("mute")
              and pc_bridge.execute_run("next") and pc_bridge.execute_run("lock"))
        check("!act run open/volume/mute/next/lock map to whitelisted actions",
              ok and calls == [("act", 1, "calculator"), ("act", 2, "example.com"), ("act", 6, ""),
                               ("act", 8, ""), ("act", 4, ""), ("act", 10, "")], repr(calls))
        calls.clear()
        pc_bridge._spawn_ok = lambda argv, timeout=4.0: (calls.append(["spawn"] + list(argv)), True)[1]
        pc_bridge._screenshot = lambda: (calls.append("screenshot"), True)[1]
        pc_bridge._type_text = lambda arg: (calls.append(("type", arg)), True)[1]
        pc_bridge._quit_app = lambda arg: (calls.append(("quit", arg)), True)[1]
        pc_bridge._trash_path = lambda arg: (calls.append(("trash", arg)), True)[1]
        pc_bridge._move_src_dst = lambda arg: (calls.append(("move", arg)), True)[1]
        ok = (pc_bridge.execute_run("screenshot") and pc_bridge.execute_run("type hello world")
              and pc_bridge.execute_run("quit safari") and pc_bridge.execute_run("delete notes.txt")
              and pc_bridge.execute_run("move a.txt to b.txt") and pc_bridge.execute_run("suspend"))
        check("!act run screenshot/type/quit/delete/move/suspend dispatch",
              ok and calls[:5] == ["screenshot", ("type", "hello world"), ("quit", "safari"),
                                   ("trash", "notes.txt"), ("move", "a.txt to b.txt")]
              and calls[5] == ["spawn", "pmset", "sleepnow"], repr(calls))
        check("!act run rejects non-allowlisted shell / install / overwrite",
              not pc_bridge.execute_run("run rm -rf /") and not pc_bridge.execute_run("run cat /etc/passwd")
              and not pc_bridge.execute_run("install firefox") and not pc_bridge.execute_run("overwrite x"))
        pc_bridge._run = lambda argv, timeout=4.0: (0, "out", "") if argv in (["uptime"], ["hostname"], ["uname"], ["uname", "-a"]) else (1, "", "no")
        check("!act run allowlisted read-only shell executes",
              pc_bridge.execute_run("run uptime") and pc_bridge.execute_run("run hostname")
              and pc_bridge.execute_run("run uname -a") and not pc_bridge.execute_run("run curl x"))
        pc_bridge.IS_MACOS, pc_bridge.IS_LINUX = False, True
        calls.clear()
        pc_bridge._spawn_ok = lambda argv, timeout=4.0: (calls.append(list(argv)), True)[1]
        check("!act run Linux suspend uses systemctl", pc_bridge.execute_run("suspend") and calls == [["systemctl", "suspend"]], repr(calls))
    finally:
        (pc_bridge._http_json, pc_bridge._weather, pc_bridge._time_raw,
         pc_bridge._ddg_instant, pc_bridge._wiki_search, pc_bridge._ddg_html,
         pc_bridge._run, pc_bridge._spawn_ok, pc_bridge.execute_action,
         pc_bridge._screenshot, pc_bridge._type_text, pc_bridge._quit_app,
         pc_bridge._trash_path, pc_bridge._move_src_dst,
         pc_bridge.IS_MACOS, pc_bridge.IS_LINUX, pc_bridge.DEFAULT_LOCATION,
         pc_bridge.urllib.request.urlopen) = saved_q

    if args.unit_only:
        print("\nSummary: %d/%d passed (unit-only)" % (sum(1 for _, ok in results if ok), len(results)))
        if failures:
            print("Failed:", ", ".join(failures))
            return 1
        return 0

    # ---------------- Hardware checks (real Uno) ----------------
    port = pc_bridge.resolve_serial_port(args.port)
    print("Using serial port: %s" % port, flush=True)
    bridge = pc_bridge.UnoBridge(port, reset_delay=0.2 if args.no_reset_delay else 1.6,
                                 on_answer=lambda a: None)
    try:
        ans = bridge.ask(args.offline_question)
        check("Plain model QA on Uno", ans == args.offline_answer, repr(ans))
        ans = bridge.ask("hello")
        check("Model greeting", ans == "hello.", repr(ans))
        ans = bridge.ask("how are you?")
        check("Model smalltalk", ans == "i am fine. thanks.", repr(ans))
        ans = bridge.ask("i am sad")
        check("Model empathy", ans == "i am sorry you are sad. i am here for you.", repr(ans))
        ans = bridge.ask("i am stressed")
        check("Venting / reflective mode echoes the feeling word (deterministic, 1-byte vibe)",
              ans == "you feel stressed. that sounds hard. tell me more?", repr(ans))
        ans = bridge.ask("i feel lonely?")
        check("Venting / reflective mode with '?' and 'feel'",
              ans == "you feel lonely. that sounds hard. tell me more?", repr(ans))
        ans = bridge.ask("what is your name?")
        check("Tethered identity: '?' prompt answered by the on-chip model", ans == "my name is uno llm.", repr(ans))
        ans = bridge.ask("tell me a joke?")
        check("Tethered joke: '?' prompt answered by the on-chip model", ans == "why did the robot sleep? it was tired.", repr(ans))
        ans = bridge.ask("are you a robot?")
        check("Tethered identity: are you a robot?", ans == "i am a tiny bot on an arduino.", repr(ans))
        ans = bridge.ask("who made you?")
        check("Tethered identity: who made you?", ans == "a human made me with code.", repr(ans))
        ans = bridge.ask("can you help me?")
        check("Tethered smalltalk: can you help me?", ans == "yes. tell me what you need and i will try.", repr(ans))
        ans = bridge.ask("what is florbnic?")
        check("Single-token gibberish gate -> honest on-chip 'i do not know.'", ans == "i do not know.", repr(ans))
        ans = bridge.ask("what is quixotic?")
        check("Silent ?def fallback answers a single unknown word ?q cannot resolve",
              "do not know" not in ans.lower() and len(ans) > 15, repr(ans))
        ans = bridge.ask("my favorite story is a robot")
        check("On-device fact capture", ans == "remembered.", repr(ans))
        ans = bridge.ask("what is my favorite story?")
        check("On-device graph recall", ans == "your favorite story is a robot.", repr(ans))
        ans = bridge.ask("i like pizza")
        check("On-device like capture", ans == "remembered.", repr(ans))
        ans = bridge.ask("what do i like?")
        check("On-device like recall wording", ans == "you like pizza.", repr(ans))
        ans = bridge.ask("remember tom is my brother")
        check("On-device inverse fact capture", ans == "remembered.", repr(ans))
        ans = bridge.ask("who is my brother?")
        check("On-device inverse recall", ans.startswith("your brother is tom"), repr(ans))
        mem_path = os.path.join(pc_bridge.DATA_DIR, "memory.tsv")
        mem_lines = [l.rstrip("\n") for l in open(mem_path) if l.strip()] if os.path.exists(mem_path) else []
        check("!mem save mirrors canonical facts to memory.tsv (raw TSV, deduped)",
              "my favorite story is a robot." in mem_lines and "i like pizza." in mem_lines
              and "tom is my brother." in mem_lines, repr(mem_lines[-4:]))
        ans = bridge.ask("what time is it?")
        check("On-chip ?q router + fact scorer (system clock, 2 sentences)",
              bool(re.match(r"^time is \d\d:\d\d\. date is \d{4}-\d\d-\d\d\.$", ans)), repr(ans))
        ans = bridge.ask("what is the weather in tokyo?")
        check("?q weather waterfall (Open-Meteo, 2 sentences)",
              bool(re.match(r"^Current weather in tokyo is -?\d+F and .+ with \d+ mph wind\. Today's high in tokyo is -?\d+F and the low is -?\d+F\.$", ans)), repr(ans))
        ans = bridge.ask("who is albert einstein?")
        check("?q 2-sentence reply (Albert Einstein)", "einstein" in ans.lower() and ". " in ans, repr(ans))
        ans = bridge.ask("tell me more")
        check("?q follow-up 'tell me more' skips spoken sentences", bool(ans) and ans != "i do not know." and ans != "unsure.", repr(ans))
        ans = bridge.ask("what is the capital of germany?")
        check("?q 2-sentence reply (Berlin)", "berlin" in ans.lower() and ". " in ans, repr(ans))
        ans = bridge.ask("what about japan?")
        check("?q follow-up 'what about japan?' merges context", "japan" in ans.lower(), repr(ans))
        ans = bridge.ask("what is the eiffel tower?")
        check("?q entity lookup (Eiffel Tower)", "eiffel tower" in ans.lower(), repr(ans))
        ans = bridge.ask("how old is it?")
        check("?q pronoun follow-up (how old is it?)", "eiffel tower" in ans.lower() or "1889" in ans, repr(ans))
        ans = bridge.ask("run uptime")
        check("!act run allowlisted shell via on-chip router", ans == "okay. done.", repr(ans))
        ans = bridge.ask("run rm -rf /")
        check("On-chip firewall blocklist refusal", ans == "cannot do that.", repr(ans))
        ans = bridge.ask("delete notes.txt")
        check("On-chip caution verb asks confirmation", ans == "are you sure?", repr(ans))
        ans = bridge.ask("no")
        check("Caution action cancel", ans == "cancelled.", repr(ans))
        ans = bridge.ask("what is 12 times 12?")
        check("On-chip math (accurate)", ans == "the answer is 144.", repr(ans))
        ans = bridge.ask("what is 10 divided by 4?")
        check("On-chip math decimal", ans == "the answer is 2.5.", repr(ans))
        ans = bridge.ask("is 5 bigger than 3?")
        check("On-chip comparison yes", ans == "yes. 5 is bigger than 3.", repr(ans))
        ans = bridge.ask("is 50 bigger than 100?")
        check("On-chip comparison no", ans == "no. 50 is smaller than 100.", repr(ans))
        ans = bridge.ask("is 7 bigger than 2?")
        check("On-chip comparison unseen pair", ans == "yes. 7 is bigger than 2.", repr(ans))
        ans = bridge.ask("is 5 bigger than 5?")
        check("On-chip comparison equal", ans == "no.", repr(ans))
        ans = bridge.ask("what is 100 minus 45?")
        check("On-chip math 3-digit", ans == "the answer is 55.", repr(ans))
        ans = bridge.ask("what is 5000 minus 1?")
        check("On-chip math 4-digit", ans == "the answer is 4999.", repr(ans))
        ans = bridge.ask("what is 2 power 10?")
        check("On-chip math power > 8", ans == "the answer is 1024.", repr(ans))
        ans = bridge.ask("what is 999 times 999?")
        check("On-chip math overflow guard", ans == "that is too big.", repr(ans))
        ans = bridge.ask("what is 10 divided by 0?")
        check("On-chip math divide-by-zero refusal", ans == "cannot divide by zero.", repr(ans))
        ans = bridge.ask("GOOD NIGHT")
        check("ALL-CAPS prompt no longer forces <hype>", ans == "good night. sleep well.", repr(ans))
        ans = bridge.ask("WHAT IS YOUR NAME?")
        check("ALL-CAPS identity anchor", ans == "my name is uno llm.", repr(ans))
        ans = bridge.ask("what?")
        check("Bare question word -> on-chip clarify", ans == "what do you mean?", repr(ans))
        ans = bridge.ask("what is a report?")
        check("Stop-word wrap fix: content word 'report' reaches ?q", "report is" in ans.lower() and "document" in ans.lower(), repr(ans))
        ans = bridge.ask("wifi status")
        check("wifi status -> host telemetry", ans.startswith("cpu is ") and "network" in ans, repr(ans))
        ans = bridge.ask("brief")
        check("'brief' -> on-chip briefing", ans.startswith("cpu is ") and "timers." in ans, repr(ans))
        ans = bridge.ask("run hostname")
        check("!act run allowlisted 'run hostname'", ans == "okay. done.", repr(ans))
        ans = bridge.ask("what is the system status?")
        check("Host telemetry via !sys", ans.startswith("cpu is ") and "percent" in ans, repr(ans))
        ans = bridge.ask("how is your temperature?")
        check("Silicon self-sense", ans.startswith("temperature is ") and "degrees celsius" in ans, repr(ans))
        check("Silicon self-sense voltage", "voltage is " in ans, repr(ans))
        ans = bridge.ask("status report")
        check("Briefing mode", ans.startswith("cpu is ") and ("timers." in ans), repr(ans))
        ans = bridge.ask("open example.com")
        check("Action via !act (URL)", ans == "okay. done.", repr(ans))
        ans = bridge.ask("lock the screen")
        check("High-risk action asks confirmation", ans == "are you sure?", repr(ans))
        ans = bridge.ask("no")
        check("Confirmation cancel", ans == "cancelled.", repr(ans))
        ans = bridge.ask("remind me in 2 seconds to stretch")
        check("Timer set", ans == "timer set for 2 seconds.", repr(ans))
        time.sleep(2.6)
        check("Proactive reminder over UART", any(a == "reminder: stretch." for a in bridge._answers))
    finally:
        bridge.close()
    print("\nSummary: %d/%d passed" % (sum(1 for _, ok in results if ok), len(results)))
    if failures:
        print("Failed:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
