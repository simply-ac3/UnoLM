#!/usr/bin/env python3
"""
test_flow_offline.py -- hardware-free conversational flow tests.

Wires the real `pc_bridge.UnoBridge` to a simulated Uno (`sim_uno.py` + a
firmware-equivalent protocol loop) over an in-memory serial link.  This checks
the full chain without a board: question normalization -> on-chip fact/tool
decision -> PC tool/search/memory handler -> raw ctx tuple -> on-chip answer.

Usage:
  .venv/bin/python test_flow_offline.py
"""
import json
import os
import queue
import re
import sys
import tempfile
import threading
import time

import pc_bridge as pb
import sim_uno

HEADER = os.environ.get(
    "UNOLM_HEADER",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "model_weights.h"))

SPEECH = {"u": "you", "r": "are", "im": "i am", "dont": "do not",
          "cant": "cannot", "whats": "what is", "hows": "how is"}


def canon_q(line):
    """PC normalize_question() + firmware canonicalize_speech/parse_question."""
    s = line.lower()
    out = []
    i = 0
    while i < len(s) and len(out) < 63:
        c = s[i]
        if not (c.isalnum() and c.isascii()):
            if c == "?" and len(out) < 63:
                out.append("?")
            elif c == " " and out and out[-1] != " " and len(out) < 63:
                out.append(" ")
            i += 1
            continue
        j = i
        while j < len(s) and s[j].isalnum() and s[j].isascii():
            j += 1
        w = s[i:j]
        i = j
        repl = SPEECH.get(w)
        if repl:
            for ch in repl:
                if ch == " " and (not out or out[-1] == " "):
                    continue
                if len(out) < 63:
                    out.append(ch)
            if out and out[-1] != " " and len(out) < 63:
                out.append(" ")
        else:
            for ch in w:
                if len(out) < 63:
                    out.append(ch)
            if len(out) < 63:
                out.append(" ")
    s = "".join(out).strip()
    s = re.sub(r"\?+$", "", s).rstrip()
    if not s:
        s = "?"
    else:
        s += "?"
    return s


class FakeUno(threading.Thread):
    def __init__(self, header, facts=None):
        super().__init__(daemon=True)
        self.sim = sim_uno.load_default(header)
        self.facts = dict(facts or {})
        self.in_lines = queue.Queue()
        self.out = bytearray()
        self.cv = threading.Condition()

    # --- byte stream emulation -------------------------------------------
    def write_from_pc(self, data: bytes):
        text = data.decode("ascii", errors="replace")
        if text.endswith("\n"):
            text = text[:-1]
        for ln in text.split("\n"):
            self.in_lines.put(ln)

    def read_to_pc(self, n=1, timeout=0.05):
        with self.cv:
            if not self.out:
                self.cv.wait(timeout)
            if not self.out:
                return b""
            b = bytes(self.out[:n])
            del self.out[:n]
            return b

    def emit(self, line):
        with self.cv:
            self.out.extend((line + "\n").encode("ascii", errors="replace"))
            self.cv.notify_all()

    def read_line_block(self, timeout=15.0):
        try:
            return self.in_lines.get(timeout=timeout)
        except queue.Empty:
            return None

    # --- model inference over the firmware prompt layout ------------------
    def gen(self, ctx, qbuf, unkword=None):
        slot = None
        if ctx:
            if ctx.startswith(("web ", "fact ")) and ":" in ctx:
                key, val = ctx.split(":", 1)
                slot = ("<value>", val.strip()) if ctx.startswith("fact ") else ("<name>", val.strip())
                ph = slot[0]
                prompt = "ctx: %s %s q: %s a:" % (key.strip(), ph, qbuf)
            else:
                prompt = "ctx: %s q: %s a:" % (ctx.strip(), qbuf)
        else:
            prompt = "q: %s a:" % qbuf
        out = self.sim.generate_text(prompt, max_new=32) or ""
        out = out.strip()
        if slot:
            out = out.replace(slot[0], slot[1])
        if unkword:
            out = out.replace("<word>", unkword)
        return out

    # --- firmware-equivalent flow ----------------------------------------
    def handle_question(self, raw_q):
        qbuf = canon_q(raw_q)
        self._last_fact = None
        if self._capture_fact(qbuf):
            k, v = self._last_fact
            self.emit("MEMSAVE:%s:%s" % (k, v))
            self.emit("a: okay, remembered.")
            return
        ctx = self._recall_fact(qbuf)
        if ctx is None and re.search(r"(?<![a-z0-9])(my|remember|i like|am i)(?![a-z0-9])", qbuf):
            ctx = self._request_memory(qbuf)
            if ctx is None and self._is_memory_question(qbuf):
                ctx = "no data."
        if ctx is not None:
            self._emit_answer(self.gen(ctx, qbuf))
            return
        unk = self._last_unknown(qbuf)
        if unk and self._is_def_query(qbuf):
            word = unk
            if len(word) > 3 and word.endswith("s") and word[-2] != "i":
                word = word[:-1]
            if not qbuf.startswith("what is "):
                qbuf = "what is a %s?" % word
            self.emit("[define: %s]" % word)
            ctx = self._wait_ctx()
            self._emit_answer(self.gen(ctx, qbuf))
            return
        out = self.gen(None, qbuf, unk)
        self._finish_with_tools(out, qbuf, unk)

    def _emit_answer(self, out):
        if not out or out.startswith("["):
            self.emit("a: unsure.")
        else:
            self.emit("a: " + out)

    def _finish_with_tools(self, out, qbuf, unk):
        if out.startswith("[search:"):
            query = out[9:-1].strip() if out.startswith("[search: ") else out[7:-1].strip()
            self.emit("[search: " + query + "]")
            ctx = self._wait_ctx()
            if ctx is None:
                self.emit("a: unsure.")
                return
            if ctx == "refuse":
                self.emit("a: cannot help.")
                return
            self._emit_answer(self.gen(ctx, qbuf, unk))
            return
        if out.startswith("[pc_task:") or out.startswith("[hid:"):
            self.emit(out)
            ctx = self._wait_ctx()
            if ctx is None:
                self.emit("a: unsure.")
                return
            if ctx == "refuse":
                self.emit("a: cannot help.")
                return
            self._emit_answer(self.gen(ctx, qbuf, unk))
            return
        if out == "[see_screen]":
            self.emit("[see_screen]")
            ctx = self._wait_ctx()
            if ctx is None:
                self.emit("a: unsure.")
                return
            self._emit_answer(self.gen(ctx, qbuf, unk))
            return
        self._emit_answer(out)

    def _wait_ctx(self, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            ln = self.read_line_block(max(0.1, end - time.time()))
            if ln is None:
                return None
            low = " ".join(ln.lower().split())
            if low.startswith("ctx:"):
                c = low[4:].strip()
                if c == "refuse":
                    return "refuse"
                c = "".join(ch if (ch.isalnum() or ch in " ?:.,![]") else " " for ch in c)
                return " ".join(c.split())
        return None

    def _last_unknown(self, qbuf):
        unk = None
        for w in re.findall(r"[a-z0-9]+", qbuf.lower()):
            if w.isdigit():
                continue
            if w not in sim_uno.STOI:
                unk = w
        return unk

    @staticmethod
    def _is_def_query(qbuf):
        pre = ("what is ", "what are ", "what does ", "define ", "explain ", "tell me about ")
        if not qbuf.startswith(pre):
            return False
        return len(re.findall(r"[a-z0-9]+", qbuf)) <= 5

    @staticmethod
    def _is_memory_question(qbuf):
        return qbuf.startswith(("what is my ", "what was my ", "when is my ", "who is my ",
                                "what do i ", "what did i ", "what color do i ",
                                "do you remember", "who am i"))

    def _capture_fact(self, qbuf):
        self._last_fact = None
        s = qbuf.rstrip("? ").rstrip()
        if s.startswith("i "):
            p = 2
            if not (s[p:].startswith("like ") or s[p:].startswith("love ")):
                return False
            p += 5
            if len(s) <= p or s[p:] == "you":
                return False
            k, v = "i like", s[p:]
        else:
            if s.startswith(("my ", "the ")):
                p = 0
            elif s.startswith("remember "):
                p = 9
                if s[p:].startswith("that "):
                    p += 5
            else:
                return False
            idx = s.find(" is ", p)
            if idx < 0 or idx <= p:
                return False
            k, v = s[p:idx], s[idx + 4:]
            if not v:
                return False
        k = k[:31].strip()
        v = v[:47].strip()
        if not k or not v:
            return False
        self.facts[k] = v
        self._last_fact = (k, v)
        return True

    @staticmethod
    def _has_word(hay, w):
        return bool(w) and re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", hay) is not None

    def _match_key(self, qbuf, key):
        if self._has_word(qbuf, key):
            return True
        lw = key.split()[-1] if key.split() else ""
        if self._has_word(qbuf, lw):
            return True
        if len(lw) == 4 and lw.startswith("na") and self._has_word(qbuf, "am i"):
            return True
        return False

    def _recall_fact(self, qbuf):
        for k, v in self.facts.items():
            if self._match_key(qbuf, k):
                return "fact %s : %s" % (k, v)
        return None

    def _request_memory(self, qbuf):
        self.emit("[mem: " + qbuf + "]")
        while True:
            ln = self.read_line_block(10.0)
            if ln is None or ln.strip() == "":
                return None
            rec = ln.strip().lower()
            c = rec.find(":")
            if c <= 0:
                continue
            key = rec[:c].strip()
            if self._match_key(qbuf, key):
                return "fact %s : %s" % (key, rec[c + 1:].strip())

    def run(self):
        while True:
            ln = self.read_line_block(3600.0)
            if ln is None:
                continue
            if ln.startswith("PING"):
                self.emit("PONG")
            elif ln.startswith("Q:"):
                self.handle_question(ln[2:])
            elif ln.startswith("!mdel:"):
                self.facts.pop(ln[6:].strip(), None)


class FakeSerial:
    def __init__(self, uno):
        self.uno = uno

    def write(self, data):
        self.uno.write_from_pc(data)
        return len(data)

    def flush(self):
        pass

    def read(self, n=1):
        return self.uno.read_to_pc(n, timeout=0.05)

    def reset_input_buffer(self):
        with self.uno.cv:
            self.uno.out.clear()

    def close(self):
        pass


class FakeBridge(pb.UnoBridge):
    def __init__(self, uno, memory_path, **kw):
        self.port = "fake"
        self.log = kw.get("log", lambda *a, **k: None)
        self.debug = kw.get("debug", False)
        self.search_fn = kw.get("search_fn", pb.ddg_search)
        self.runner = kw.get("runner")
        self.confirm_fn = kw.get("confirm_fn", lambda prompt: True)
        self.lookup_fn = kw.get("lookup_fn")
        self.capture_fn = kw.get("capture_fn")
        self.ocr_fn = kw.get("ocr_fn")
        self.window_fn = kw.get("window_fn")
        self.memory_path = memory_path
        self.notify_fn = kw.get("notify_fn")
        self.memory = pb.load_memory(memory_path)
        self.history = []
        self.mem_summary = ""
        self.turn_count = 0
        self.reminders = []
        self.ser = FakeSerial(uno)


def build_stack(**kw):
    mem_path = os.path.join(tempfile.mkdtemp(prefix="unolm_flow_"), "mem.json")
    with open(mem_path, "w") as f:
        json.dump({"birthdate": "2026-12-15", "learned_words": {}, "facts": {}, "mood_state": {}}, f)
    uno = FakeUno(HEADER, facts=kw.pop("facts", None))
    uno.start()
    return uno, FakeBridge(uno, mem_path, **kw)


def main():
    def fake_search(q, **kw):
        ql = q.lower()
        if "news" in ql:
            return [{"title": "Talks Continue in Paris - BBC News", "body": "Leaders meet today."}]
        if "pope" in ql:
            return [{"title": "Pope", "body": "Pope Leo is the current pope and leader of the church."}]
        if "capital" in ql and ("japan" in ql or "zyxw" in ql):
            return [{"title": "Tokyo", "body": "Tokyo is the capital of Japan and its largest city."}]
        return []

    def runner(argv):
        return (0, "ok", "")

    orig_weather = pb._open_meteo_weather
    orig_def = pb._simple_short_def
    pb._open_meteo_weather = lambda place: (
        "12 degrees celsius and clear in london" if "london" in place else "")
    pb._simple_short_def = lambda term, max_chars=28: ""
    try:
        uno, br = build_stack(
            search_fn=fake_search, runner=runner, confirm_fn=lambda p: True,
            capture_fn=lambda: os.path.join(tempfile.gettempdir(), "fake_screen.png"),
            ocr_fn=lambda p: [{"text": "main.py Visual Studio Code python code editor"}],
            window_fn=lambda: "Visual Studio Code - main.py",
            notify_fn=lambda m: True,
        )
        failures = []
        totals = []

        def expect(q, answer=None, startswith=None, contains=None, ctx_has=None, search=None):
            r = br.ask(q, display=False)
            ans = r["answer"]
            ok = True
            if answer is not None:
                ok = ok and ans == answer
            if startswith is not None:
                ok = ok and ans.startswith(startswith)
            if contains is not None:
                ok = ok and contains in ans
            if ctx_has is not None:
                ok = ok and any(ctx_has in str(c) for c in r["ctx"])
            if search is not None:
                ok = ok and search in r["searches"]
            print(("[PASS] " if ok else "[FAIL] ") + q + " -> " + repr(ans)
                  + (" | ctx=" + repr(r["ctx"]) if not ok else ""))
            totals.append(ok)
            if not ok:
                failures.append((q, ans, r["ctx"], r["searches"]))
            return r

        # offline conversation / QA
        expect("hello", "hello. it is good to chat with you.")
        expect("what is the speed of light?", "299792458 meters per second.")
        expect("what is 6 times 7?", "42.")
        expect("i am sad", "i am sorry you are sad. i am here for you.")
        expect("tell me a joke", contains="why did the robot")

        # on-chip EEPROM facts + PC memory index + no-data ctx
        expect("my name is bob", "okay, remembered.")
        expect("what is my name?", "your name is bob.")
        expect("who am i?", "your name is bob.")
        expect("what is my favorite food?", "i do not remember that.")
        expect("i like pizza", "okay, remembered.")
        expect("what do i like?", "you like pizza.")
        loc = br.ask("/forget my name", display=False)
        time.sleep(0.1)
        ok = "forgot" in loc["answer"] and "my name" not in uno.facts
        print(("[PASS] " if ok else "[FAIL] ") + "/forget my name -> " + repr(loc["answer"]))
        totals.append(ok)
        if not ok:
            failures.append(("/forget", loc["answer"], uno.facts, []))
        expect("what is my name?", "i do not remember that.")

        # live tuple tools
        expect("what time is it?", startswith="the time is ", ctx_has="web time : ", search="current time")
        expect("what is the date today?", startswith="today is ", ctx_has="web date : ", search="current date")
        expect("how old are you?", startswith="i am ", ctx_has="web age : ", search="current age")
        expect("what year is it?", startswith="it is ", ctx_has="web what is the year : ", search="current year")
        expect("what is the system status?", startswith="i see ", ctx_has="web computer : ", search="system status")
        expect("what is the weather in london?", startswith="the weather is 12 degrees",
               ctx_has="web weather london : ")
        expect("who is the current pope?", "the current pope is pope leo.", search="current pope")
        expect("what is the latest news?", "i see talks continue in paris in the latest news.")
        expect("what is the capital of japan?", "tokyo.")
        expect("what is the capital of zyxw?", "tokyo.", search="capital zyxw")

        # screen + PC task + HID + reminder + define
        expect("what is on my screen?", "i see screen dark text code.", ctx_has="web screen : ")
        expect("take a screenshot?", "okay. i made a screenshot for you.", ctx_has="did screenshot")
        expect("check disk space?", "i did a disk check for you.", ctx_has="did disk check")
        expect("check memory?", "i did a memory check for you.", ctx_has="did memory check")
        expect("open calculator?", "okay. i did it for you.", ctx_has="did open")
        expect("remind me in 5 minutes to drink water", "okay. i will remind you.", ctx_has="did remind")
        expect("click on the screen?", "okay. i did it.", ctx_has="did it")
        expect("type hello?", "okay. i did it.", ctx_has="did it")
        expect("what is zyxw?", "i cannot check live information without web access.", ctx_has="no data.")
        print("\nSummary: %d/%d passed" % (sum(totals), len(totals)))
        if failures:
            for f in failures:
                print("FAIL:", f)
            return 1
        return 0
    finally:
        pb._open_meteo_weather = orig_weather
        pb._simple_short_def = orig_def


if __name__ == "__main__":
    sys.exit(main())
