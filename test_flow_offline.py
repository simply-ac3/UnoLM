#!/usr/bin/env python3
"""test_flow_offline.py -- hardware-free BEHAVIORAL flow tests for UnoLM v5.

Wires the real pc_bridge.UnoBridge (dumb pipe) to a FakeUno that mirrors the
v5.0 "Answer Anything & Do Anything" on-chip firmware: token router, on-chip
query builder + ?q streaming fact scorer, 3-turn SRAM memory/follow-ups,
universal action router + firewall + confirmation gate, 45 s idle watchdog,
clipboard keyword extraction, EEPROM knowledge graph, math/comparisons,
timers, telemetry/self-sense/briefing, and the bit-exact integer simulator
sim_uno.py for the plain model path.

This suite is the behavioral evaluation: it checks that each subsystem
produces accurate, grounded answers.  It is separate from the dataset
exact-match metric reported by train_export.py.

Usage:  .venv/bin/python test_flow_offline.py
"""
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time

import pc_bridge as pb
import sim_uno
import gen_v5_data as gv

HEADER = os.environ.get(
    "UNOLM_HEADER",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "model_weights.h"),
)
STOI = gv.STOI
KWS_H = [24983, 58637, 61756, 39754, 7412, 61087, 36808, 61247]  # animal food person place computer science water thing
KWS_WORDS = ["animal", "food", "person", "place", "computer", "science", "water", "thing"]
QWORDS = {"who", "what", "when", "where", "why", "how", "which", "explain", "define", "tell",
          "is", "are", "can", "does", "did", "do", "will"}
STOP = set("""a an the is are am was do does did can will to of in on for with from about and or
please tell show explain define know now today very more what who when where why how which like
there here one get got kind okay yes no not say want need hey hi hello i you me my your we us it
that they them this""".split())
DIRECT_VERBS = {"open", "volume", "mute", "play", "pause", "next", "run", "type", "screenshot", "suspend"}
CONFIRM_VERBS = {"delete", "rm", "close", "quit", "kill", "move", "overwrite", "install", "lock"}
BLOCKED = ("rm-rf", "mkfs", "ddif", "erase", "shutdown", "reboot", "sudorm")
FACT_MAX = 238          # firmware work.buf text limit (240 B incl. NUL)
ANCHOR_MARGIN = 600     # chat anchors need a top-1 margin >= 600, else ?q
MAX_GEN = 40


def _vocab_u16_table(name):
    """Read a generated uint16_t PROGMEM table (MODEL_ANCHOR_*) from vocab.h."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uno_llm", "vocab.h")
    txt = open(path).read()
    m = re.search(r"static const uint16_t %s\[\] PROGMEM = \{(.*?)\};" % name, txt, re.S)
    return [int(x) for x in re.findall(r"\d+", m.group(1))] if m else []


MODEL_ANCHOR_HASHES = _vocab_u16_table("MODEL_ANCHOR_HASHES")   # gen_vocab.py + dataset_v5.txt
MODEL_ANCHOR_EXC = _vocab_u16_table("MODEL_ANCHOR_EXC")         # low-margin plain anchors


def hspan(s):
    """Mirror of firmware hash_span(): 16-bit djb2 over words, single space."""
    h = 5381
    pend = False
    for c in s.lower():
        if c.isalnum():
            if pend:
                h = ((h << 5) + h + 32) & 0xFFFF
                pend = False
            h = ((h << 5) + h + ord(c)) & 0xFFFF
        else:
            pend = True
    return h


def whash(w):
    h = 5381
    for c in w.lower():
        if c.isalnum():
            h = ((h << 5) + h + ord(c)) & 0xFFFF
    return h


def style_of(raw):
    letters = [c for c in raw if c.isalpha() and c.isascii()]
    caps = [c for c in letters if c.isupper()]
    words = re.findall(r"[A-Za-z0-9]+", raw)
    if raw.count("!") >= 2 or (raw.count("!") >= 1 and len(letters) >= 4 and len(caps) * 2 >= len(letters)):
        return "<hype>"
    if len(words) <= 3 or len(raw.strip()) <= 12:
        return "<terse>"
    return "<casual>"


def norm_q(raw):
    """Mirror of firmware norm_q(): lowercase, symbols, punctuation (no slang table)."""
    s = raw.lower().replace("'", "")
    out, i = [], 0
    pend, lp = False, None
    while i < len(s):
        c = s[i]
        if c.isalpha() and c.isascii():
            j = i
            while j < len(s) and s[j].isalpha() and s[j].isascii():
                j += 1
            if pend and out:
                out.append(" ")
            out.extend(s[i:j])
            pend, lp = True, None
            i = j
        elif c.isdigit():
            if pend and out:
                out.append(" ")
            while i < len(s) and s[i].isdigit():
                out.append(s[i])
                i += 1
            pend, lp = True, None
        elif c in "+-*/%^":
            if pend and out:
                out.append(" ")
            out.append(c)
            pend, lp = True, None
            i += 1
        elif c in "?.,!":
            if lp != c:
                out.append(c)
            if c in ".,":
                pend = False
            lp = c
            i += 1
        elif c in " \t":
            pend = bool(out)
            lp = None
            i += 1
        else:
            i += 1
    return "".join(out)[:93]


class FakeUno(threading.Thread):
    def __init__(self, header, idle_ms=None):
        super().__init__(daemon=True)
        self.sim = sim_uno.load_default(header)
        self.facts = {}
        self.in_lines = queue.Queue()
        self.out = bytearray()
        self.cv = threading.Condition()
        self.timers = []
        self.confirm = None
        self.host = dict(cpu=0, ram=0, bat=-1, net=0)
        self.boot_brief = True
        self.dyn = []
        self.m_q = ""
        self.m_ans = [0] * 8
        self.fresh = True                 # fresh-flash state (EEPROM[1023] build ID pending)
        self.vibe = 0                     # 1-byte vibe state (last turn was a vent)
        self.m_kw = []
        self.g_qkw = []
        self.g_qcnt = 0
        self.idle_ms = idle_ms
        self.last_act = time.time()
        self.warn_flags = 0

    # ---- fake serial plumbing ----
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

    def read_block(self, timeout=5.0):
        try:
            return self.in_lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def _wait_reply_line(self, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            ln = self.read_block(max(0.05, end - time.time()))
            if ln is not None:
                return ln
        return None

    def _wait_stream(self, timeout=3.0):
        end = time.time() + timeout
        lines = []
        while time.time() < end:
            ln = self.read_block(max(0.05, end - time.time()))
            if ln is None:
                break
            if ln.strip() == "":
                break
            lines.append(ln)
        return lines

    def say(self, line):
        self.emit("a: " + line)

    # ---- telemetry / self-sense / briefing ----
    def do_sys(self):
        self.emit("!sys")
        ln = self._wait_reply_line()
        if ln:
            m = re.match(r"CPU:(\d\d) RAM:(\d\d) BAT:(\d\d|--) NET:([01])", ln.strip())
            if m:
                self.host = dict(cpu=int(m.group(1)), ram=int(m.group(2)),
                                 bat=-1 if m.group(3) == "--" else int(m.group(3)),
                                 net=int(m.group(4)))
                return True
        return False

    def host_text(self):
        h = self.host
        s = "cpu is %d percent. ram is %d percent. " % (h["cpu"], h["ram"])
        s += "no battery. " if h["bat"] < 0 else "battery is %d percent. " % h["bat"]
        s += "network up." if h["net"] else "network down."
        return s

    def silicon_text(self):
        return "temperature is 31 degrees celsius. voltage is 4.95 volts"

    def timer_count(self):
        return sum(1 for t in self.timers if t["active"])

    def do_briefing(self):
        self.do_sys()
        c = self.timer_count()
        tail = "no timers." if not c else "%d timers." % c
        self.say(self.host_text() + " " + self.silicon_text() + ". " + tail)

    def do_telemetry(self):
        if not self.do_sys():
            self.say("no data.")
            return
        self.say(self.host_text())

    def do_selfsense(self):
        self.say(self.silicon_text() + ". free memory is 700 bytes. uptime is 12 seconds.")

    # ---- timers ----
    def schedule(self, seconds, msg):
        if len([t for t in self.timers if t["active"]]) >= 4:
            self.say("no free timer.")
            return False
        rec = {"rem": seconds, "active": True, "msg": msg}
        self.timers.append(rec)

        def fire():
            if rec["active"]:
                rec["active"] = False
                self.emit("a: reminder: " + rec["msg"] + ".")
        t = threading.Timer(seconds, fire)
        t.daemon = True
        t.start()
        return True

    def try_timer(self, qb):
        words = re.findall(r"[a-z0-9]+", qb)
        if "remind" not in words and "timer" not in words and "timers" not in words:
            return False
        m = re.search(r"(\d+)", qb)
        if not m or len(m.group(1)) > 3:
            return False
        val = int(m.group(1))
        nxt = qb[m.end():].lstrip(" ")[:1]
        mult = {"s": 1, "m": 60, "h": 3600}.get(nxt, 0)
        if not mult or not val:
            return False
        tu = {"s": "second", "m": "minute", "h": "hour"}[nxt] + ("s" if val != 1 else "")
        mt = re.search(r" to (.+)$", qb)
        msg = "timer"
        if mt:
            msg = re.sub(r" in \d+.*$", "", mt.group(1)).strip(" ?.")
            msg = msg[:11]
        if not self.schedule(val * mult, msg):
            return True
        self.say("timer set for %d %s." % (val, tu))
        return True

    # ---- math + comparisons ----
    def try_cmp(self, qb):
        if not qb.startswith("is "):
            return False
        m = re.match(r"^is (\d+) (bigger|smaller)\D*(\d+)\??$", qb)
        if not m:
            return False
        a, rel, b = int(m.group(1)), m.group(2), int(m.group(3))
        if a == b:
            self.say("no.")
        else:
            yes = (a > b) == (rel == "bigger")
            self.say(("yes. " if yes else "no. ") + "%d is %s than %d." % (a, "bigger" if a > b else "smaller", b))
        return True

    def try_math(self, qb):
        def tdiv(p, q):
            sign = -1 if (p < 0) != (q < 0) else 1
            return sign * (abs(p) // abs(q))
        wmap = {"plus": "+", "minus": "-", "times": "*", "divided": "/", "percent": "%", "power": "^"}
        i = 0
        while i < len(qb) and not qb[i].isdigit():
            i += 1
        a = t = 0
        op = "+"
        ops = 0
        while True:
            while i < len(qb) and qb[i] in " ,":
                i += 1
            j = i
            while j < len(qb) and qb[j].isdigit():
                j += 1
            nd = j - i
            x = int(qb[i:j]) if nd else 0
            i = j
            if not nd or nd > 4 or x > 6553:
                return False
            x *= 10
            if op in "+-":
                a += t
                t = x if op == "+" else -x
            elif op == "*":
                if t > 100000 or t < -100000:
                    self.say("that is too big.")
                    return True
                t = tdiv(t * x, 10)
            elif op == "/":
                if not x:
                    self.say("cannot divide by zero.")
                    return True
                t = tdiv(t * 10, x)
            elif op == "%":
                if x < 10:
                    return False
                t = ((t // 10) % (x // 10)) * 10
            else:
                e = x // 10
                r = 10
                while e > 0:
                    if r > 655359:
                        self.say("that is too big.")
                        return True
                    r = tdiv(r * t, 10)
                    e -= 1
                t = r
            while i < len(qb) and qb[i] in " ,":
                i += 1
            if i >= len(qb) or qb[i] in "?:.":
                break
            if qb[i].isalpha():
                k = i
                while k < len(qb) and qb[k].isalpha():
                    k += 1
                op = wmap.get(qb[i:k], "")
                i = k
                if not op:
                    return False
            else:
                op = qb[i]
                if op not in "+-*/%^":
                    return False
                i += 1
            ops += 1
            while i < len(qb) and qb[i] == " ":
                i += 1
            if op == "/" and qb.startswith("by", i):
                i += 2
                while i < len(qb) and qb[i] == " ":
                    i += 1
            if i >= len(qb):
                return False
        if not ops:
            return False
        r = a + t
        if r > 655359 or r < -655359:
            self.say("that is too big.")
            return True
        neg = r < 0
        r = abs(r)
        txt = ("-" if neg else "") + str(r // 10) + (("." + str(r % 10)) if r % 10 else "")
        self.say("the answer is " + txt + ".")
        return True

    # ---- universal action router + firewall ----
    def try_run(self, qb):
        words = re.findall(r"[a-z0-9]+", qb)
        if not words:
            return False
        v = words[0]
        if v not in DIRECT_VERBS and v not in CONFIRM_VERBS:
            return False
        flat = qb.replace(" ", "")
        if any(p in flat for p in BLOCKED):
            self.say("cannot do that.")
            return True
        cmd = []
        for ch in qb:
            if ch.isalnum() or ch in "._-/=":
                cmd.append(ch)
            elif ch == " " and cmd and cmd[-1] != " ":
                cmd.append(ch)
        cmd = "".join(cmd).strip()[:80]
        cf = v in CONFIRM_VERBS or any(w in CONFIRM_VERBS for w in words)
        if cf:
            self.confirm = cmd
            self.say("are you sure?")
            return True
        self.emit("!act run " + cmd)
        r = self._wait_reply_line()
        self.say("okay. done." if (r and r.startswith("ok")) else "cannot do that.")
        return True

    # ---- EEPROM knowledge graph (no focus stack in v5.0) ----
    def _mem_save(self, line):
        """Mirror of firmware capture_fact(): canonical line + '.' to memory.tsv, read 'ok'."""
        self.emit("!mem save " + line + ".")
        self._wait_reply_line(timeout=1.0)

    def capture_fact(self, qb):
        s = qb.rstrip(" ?.")[:93]
        n = len(s)
        if s.startswith("i like ") or s.startswith("i love "):
            rest = s[7:]
            if not rest or (n == 10 and rest == "you"):
                return False
            rel = "like" if s.startswith("i like ") else "love"
            self.facts[("i", rel)] = rest[:23]
            self._mem_save(s)
            return True
        if s.startswith("my "):
            p = 3
        elif s.startswith("remember "):
            p = 9
            if s[p:].startswith("that "):
                p += 5
        else:
            return False
        q = s.find(" is ", p)
        if q < 0 or q <= p or q + 4 >= n:
            return False
        o = s[q + 4:q + 27]
        if p == 3 or s[p:].startswith("my "):
            r0 = 3 if p == 3 else p + 3
            self.facts[("i", s[r0:q])] = o
        else:
            self.facts[(s[p:q], "is")] = o
            if o.startswith("my "):
                self.facts[("i", o[3:])] = s[p:q]
        self._mem_save(s[p if p >= 9 else 0:])   # strip "remember [that] " only (keep "my ...")
        return True

    def graph_recall(self, qb, words):
        has_i = ("my" in words) or ("i" in words)
        hit = None
        for L in (2, 1):
            p = 0
            while p < len(words) and hit is None:
                e = p + 1
                e2 = e
                if L == 2:
                    if e >= len(words):
                        p = e
                        continue
                    e2 = e + 1
                span = " ".join(words[p:e2])
                h = hspan(span)
                for (s, r), o in self.facts.items():
                    if s != "i" and r == "is" and hspan(s) == h:
                        hit = ("subject", span, o)
                        break
                if hit is None and has_i:
                    for (s, r), o in self.facts.items():
                        if s == "i" and hspan(r) == h:
                            lab = "i" if (words[p][0] == "l" and words[p][-1] == "e") else "my"
                            hit = (lab, span, o)
                            break
                p = e
        if hit is None and words[:3] == ["who", "am", "i"]:
            if ("i", "name") in self.facts:
                hit = ("name", "name", self.facts[("i", "name")])
        if hit is None:
            return None
        lab, span, obj = hit
        obj2 = None
        for (s, r), o in self.facts.items():
            if s != "i" and r == "is" and hspan(s) == hspan(obj):
                obj2 = o
                break
        return (lab, span, obj, obj2)

    def graph_answer(self, hit):
        lab, span, obj, obj2 = hit
        if lab == "name":
            s = "your name is %s" % obj
        elif lab == "i":
            s = "you %s %s" % (span, obj)
        elif lab == "my":
            s = "your %s is %s" % (span, obj)
        else:
            s = "%s is %s" % (span, obj)
        if obj2 is not None:
            s += ". %s is %s" % (obj, obj2)
        self.say(s + ".")

    # ---- clipboard keyword extraction (hash window) ----
    def do_clipboard(self):
        self.emit("!clip")
        lines = self._wait_stream()
        found = []
        for ln in lines:
            for w in re.findall(r"[a-z]+", ln.lower()):
                if whash(w) in KWS_H and len(found) < 3 and w not in found:
                    found.append(w)
        if not found:
            self.say("clipboard empty.")
            return
        while len(found) < 3:
            found.append("thing")
        self.say("this is about " + " ".join(found[:3]) + ".")

    # ---- ?q research + 3-turn SRAM memory (2-sentence scorer) ----
    def build_query(self, qb):
        out = []
        for w in re.findall(r"[a-z0-9]+", qb):
            if w in STOP:
                continue
            out.append(w)
        self.g_qcnt = len(out)
        return " ".join(out)[:41]

    def follow_kind(self, qb, words):
        if not self.m_q:
            return 0
        if words[:2] == ["what", "about"]:
            return 2
        if words[:3] == ["tell", "me", "more"] or (words[:1] == ["more"] and len(words) <= 2) or (words[:1] == ["why"] and len(words) <= 1):
            return 1
        if len(words) <= 8 and ("another" in words or "something else" in qb):
            return 1
        if any(w in words for w in ("weather", "time", "day")) or "date" in qb:
            return 0          # fresh clock/weather question, not a pronoun follow-up
        if any(w in words for w in ("it", "that", "they", "them")):
            return 3
        return 0

    def follow_query(self, fresh, fk):
        """Mirror of firmware follow_query(): merge the fresh content query with memory."""
        old = self.m_q
        if not fresh:
            return old if old else None
        if fk == 2:
            head = old.split(" ")[0] if " " in old else ""
            return (head + " " + fresh if head else fresh)[:41]
        tail = " ".join(old.split(" ")[-2:]) if old else ""
        return (fresh + " " + tail).strip()[:41] if tail else fresh

    def _fact_finish(self, text):
        """Mirror of firmware fact_finish(): sentence mark, else clause mark -> '.', else word cut."""
        if text and len(text) <= FACT_MAX and text[-1] in ".!?":
            return text
        lim = min(len(text), FACT_MAX)
        t = c = 0
        for i in range(1, lim + 1):
            ch = text[i - 1]
            nx = text[i] if i < lim else ""
            if nx and nx not in " \"'":
                continue
            if ch in ".!?":
                t = i
            elif ch in ",;:":
                c = i
        if t:
            return text[:t]
        if c:
            return text[:c - 1] + "."
        cut = lim
        while cut and text[cut - 1] != " ":
            cut -= 1
        if cut:
            cut -= 1
        return text[:cut]

    def do_lookup(self, query, flags):
        """2-sentence ?q scorer: best-scoring anchor + next sentence, zero-drop, clean cut."""
        if not query:
            return False
        mq = query[:43]
        self.m_q = mq
        self.g_qkw = [whash(w) for w in mq.split(" ")[:4]]
        self.emit(("!mem find " if (flags & 8) else "?def " if (flags & 16) else "?q ") + mq)
        lines = self._wait_stream()
        al = to = bsc = st = 0
        buf = ""
        skip = list(self.m_ans) if (flags & 2) else []
        for ln in lines:
            L = len(ln)
            if L < 2:
                continue
            lh = hspan(ln)
            if lh in skip:
                continue
            kw = list(self.g_qkw)
            sc = 0
            for w in re.findall(r"[a-z0-9]+", ln.lower()):
                h = whash(w)
                for k in range(len(kw)):
                    if kw[k] == h:
                        kw[k] = 0
                        sc += 1
                        break
            newa = False
            if flags & 8:
                newa = (len(kw) > 0 and sc == len(kw))   # host memory: ALL keywords must match
            elif sc > 0:
                if not (st & 1) or sc > bsc:
                    newa = True
            elif not (st & 1) and L >= 15:
                newa = True                      # zero-drop: first real sentence (>= 15 chars)
            if newa:
                buf = ln[:FACT_MAX]
                al = to = len(buf)
                bsc = sc
                st = 3                           # anchor, waiting for follower
            elif (st & 2) and not (flags & 8):
                st &= 1
                if al + 5 <= FACT_MAX:
                    avail = FACT_MAX - al - 1
                    cp = min(L, avail)
                    buf = buf[:al] + " " + ln[:cp]
                    to = al + 1 + cp
                    if cp == L:
                        st |= 4                  # follower fully stored
        if not (st & 1):
            return False
        h1 = hspan(buf[:al])
        h2 = hspan(buf[al + 1:to]) if (st & 4) else 0
        ans = self._fact_finish(buf[:to])
        if not ans:
            return False
        self.m_ans = [h1, h2 if len(ans) == to else 0] + self.m_ans[:6]
        self.m_kw = self.g_qkw[:3]
        self.say(ans)
        return True

    # ---- model path ----
    def map_prompt_q(self, qb):
        self.dyn = []
        out = []
        for w in re.findall(r"[a-z]+|\d|[?.,:!]", qb):
            if w in STOI and (w.isalpha() or w in "?.,:!"):
                out.append(w)
            elif w.isdigit():
                out.append(w)
            elif re.fullmatch(r"[a-z]+", w):
                hit = gv.lookup_word_fw(w)
                if hit:
                    out.append(hit)
                else:
                    if w not in self.dyn:
                        if len(self.dyn) < 6:
                            self.dyn.append(w)
                        else:
                            self.dyn[len(self.dyn) % 6] = w
                    k = self.dyn.index(w)
                    out.append("<dyn%d>" % k)
                    out.append("<%s>" % gv.role_of(w, k).lower())
            else:
                out.append(w)
        return out

    def qtok_hash(self, tokens):
        """Mirror of firmware qtok_hash(): 16-bit djb2 over mapped token ids after style."""
        h = 5381
        for tok in tokens:
            t = STOI.get(tok)
            if t is None:
                continue
            h = ((h << 5) + h + (t & 0xFF)) & 0xFFFF
            h = ((h << 5) + h + ((t >> 8) & 0xFF)) & 0xFFFF
        return h

    def model_anchor(self, tokens):
        """Mirror of firmware model_anchor(): generated chat/identity/joke/empathy whitelist."""
        if self.dyn:
            return False
        h = self.qtok_hash(tokens)
        return h in MODEL_ANCHOR_HASHES or h in MODEL_ANCHOR_EXC

    def anchor_prompt(self, qb, style, tokens):
        """Plain anchor: no '?', no dyn slots, not a question prefix, top-1 margin >= 600 (or MODEL_ANCHOR_EXC)."""
        if "?" in qb or self.dyn:
            return False
        words = re.findall(r"[a-z0-9]+", qb)
        if not words or words[0] in QWORDS:
            return False
        if self.qtok_hash(tokens) in MODEL_ANCHOR_EXC:
            return True
        prompt = "q: " + style + " " + " ".join(tokens) + " a:"
        ids = sim_uno.encode(prompt)
        kv = bytearray(self.sim.L * self.sim.T * self.sim.kv * 2)
        x = None
        pos = 0
        for t in ids:
            x = self.sim.forward(t, pos, kv, x)
            pos += 1
        _bid, margin, _aid = self.sim.predict_with_margin(x)
        return margin >= ANCHOR_MARGIN

    def plain_sim(self, qb, style, tokens):
        dyn_snapshot = list(self.dyn)
        prompt = "q: " + style + " " + " ".join(tokens) + " a:"
        out = self.sim.generate_text(prompt, max_new=MAX_GEN) or ""
        out = re.sub(r"<think>.*?<endthink>", " ", out)
        out = re.sub(r"<think>|<plan>|<endthink>|<casual>|<terse>|<hype>|<confirm>|<brief>", " ", out)
        out = re.sub(r"\s+", " ", out).strip()
        if not out or out.startswith("["):
            return None
        for k, w in enumerate(dyn_snapshot):
            out = out.replace("<dyn%d>" % k, w).replace("<noun%d>" % k, "")
        out = out.replace("<noun0>", "").replace("<noun1>", "").replace("<verb>", "").replace("<adj>", "")
        return re.sub(r"\s+", " ", out).strip()

    # ---- question handler (7-step on-chip routing order) ----
    def handle_question(self, raw_q):
        style = style_of(raw_q)
        qb = norm_q(raw_q)
        words = re.findall(r"[a-z0-9]+", qb)
        # 1. confirmation / safety state
        if self.confirm is not None:
            c = self.confirm
            self.confirm = None
            yes = ("yes" in words) or (qb[:1] == "y" and (len(qb) == 1 or qb[1] == "?"))
            if yes:
                self.emit("!act run " + c)
                r = self._wait_reply_line()
                self.say("okay. done." if (r and r.startswith("ok")) else "cannot do that.")
            else:
                self.say("cancelled.")
            return
        tokens = self.map_prompt_q(qb)
        # 2. deterministic math + comparisons
        if self.try_cmp(qb):
            return
        if self.try_math(qb):
            return
        # 3. timers / self-sense / telemetry / clipboard / briefing (leading action verb defers to step 5)
        first = words[0] if words else ""
        if first not in DIRECT_VERBS and first not in CONFIRM_VERBS:
            if self.try_timer(qb):
                return
            if any(w in words for w in ("temperature", "uptime", "chip")) or (
                    "free" in words and any(w in words for w in ("memory", "ram"))):
                self.do_selfsense()
                return
            if ("status" in words and any(w in words for w in ("system", "pc", "computer"))) or (
                    words[:2] == ["how", "is"] and any(w in words for w in ("pc", "computer"))) or (
                    any(w in words for w in ("battery", "cpu", "ram"))) or (
                    any(w in words for w in ("network", "wifi")) and any(w in words for w in ("status", "up", "down"))):
                self.do_telemetry()
                return
            if "clipboard" in words or (words[:1] == ["what"] and any(w in words for w in ("this", "error"))):
                self.do_clipboard()
                return
            if "brief" in qb or ("report" in words and ("status" in words or len(tokens) + 1 <= 3)):
                self.do_briefing()
                return
        # 4. EEPROM graph store / recall
        if self.capture_fact(qb):
            self.say("remembered.")
            return
        hit = self.graph_recall(qb, words)
        if hit:
            self.graph_answer(hit)
            return
        if words[:3] in (["what", "is", "my"], ["who", "is", "my"], ["what", "was", "my"],
                         ["what", "do", "i"], ["what", "did", "i"], ["do", "you", "remember"], ["who", "am", "i"]):
            q = self.build_query(qb)
            if q and self.do_lookup(q, 8):
                return
            self.say("i do not remember.")
            return
        if len(words) >= 2 and words[0] in ("who", "what") and words[1] == "is" and \
                len(tokens) > 2 and tokens[2].startswith("<dyn"):
            q = self.build_query(qb)
            if q and self.do_lookup(q, 8):
                return
        # 5. universal action router + firewall
        if self.try_run(qb):
            return
        # 6/7. follow-ups, trained chat anchors, universal ?q catch-all
        qmark = "?" in qb
        qw = first in QWORDS
        fk = self.follow_kind(qb, words)
        tried = False
        if self.fresh and self.qtok_hash(tokens) == 61690:      # "how are you feeling?" right after flashing
            self.fresh = False
            self.say("i feel better than ever. " + self.silicon_text() + ".")
            return
        if fk == 1:
            if self.do_lookup(self.m_q, 6):
                return
            self.say("i do not know.")
            return
        if fk in (2, 3):
            fresh = self.build_query(qb)
            merged = self.follow_query(fresh, fk)
            if merged:
                tried = True
                if self.do_lookup(merged, 0):
                    return
                if fk == 2 and fresh and merged != fresh:
                    if self.do_lookup(fresh[:43], 0):
                        return
        # 6. plain-chat anchor (margin >= 600 or low-margin whitelist)
        if not tried and not qmark and not qw and not self.dyn:
            if self.anchor_prompt(qb, style, tokens):
                out = self.plain_sim(qb, style, tokens)
                if out:
                    self.say(out)
                    return
                self.say("unsure.")
                return
        # 6b. generated conversational/identity/joke/empathy whitelist (before any ?q lookup)
        if not tried and self.model_anchor(tokens):
            out = self.plain_sim(qb, style, tokens)
            if out:
                self.say(out)
                return
            self.say("unsure.")
            return
        # venting / reflective mode: "i am/feel <oov>" echoes the feeling word (1-byte vibe state)
        if not tried and len(self.dyn) == 1 and len(tokens) >= 3 and tokens[0] == "i" and \
                tokens[1] in ("am", "feel") and tokens[2] == "<dyn0>":
            self.vibe = 1
            self.say("you feel " + self.dyn[0] + ". that sounds hard. tell me more?")
            return
        qq = self.build_query(qb) if not tried else ""
        if not tried and qq:
            tried = True
            if self.do_lookup(qq, 0):
                return
            if self.dyn and qw and self.g_qcnt == 1:
                if self.do_lookup(qq, 16):
                    return
                self.say("i do not know.")
                return
        if not tried and qmark and len(tokens) <= 3 and first in ("what", "who", "where", "why", "how"):
            self.say("what do you mean?")
            return
        out = self.plain_sim(qb, style, tokens)
        if out:
            self.say(out)
            return
        self.say("unsure.")

    # ---- idle watchdog ----
    def watchdog_check(self):
        if not self.idle_ms:
            return
        if (time.time() - self.last_act) * 1000.0 < self.idle_ms or self.warn_flags:
            return
        if self.do_sys():
            t = 31
            if (0 <= self.host["bat"] < 15) or t >= 60:
                self.warn_flags = 1
                if t >= 60:
                    self.say("warning. temperature is %d degrees celsius. voltage is 4.95 volts." % t)
                else:
                    self.say("warning. battery is %d percent. " % self.host["bat"])

    def run(self):
        while True:
            try:
                ln = self.in_lines.get(timeout=0.05 if self.idle_ms else 3600)
            except queue.Empty:
                self.watchdog_check()
                continue
            if ln == "PING":
                self.emit("PONG")
                if self.boot_brief:
                    self.boot_brief = False
                    self.do_briefing()
            elif ln.startswith("Q:"):
                self.last_act = time.time()
                self.warn_flags = 0
                self.handle_question(ln[2:])
            self.watchdog_check()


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
    def __init__(self, uno, **kw):
        self.port = "fake"
        self.log = kw.get("log", lambda *a, **k: None)
        self.on_answer = kw.get("on_answer", lambda a: None)
        self._pong_seen = False
        self._boot_seen = False
        self._out_lock = threading.Lock()
        self._answer_ev = threading.Event()
        self._answers = []
        self._stop = threading.Event()
        self.ser = FakeSerial(uno)
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        deadline = time.time() + 5.0
        while time.time() < deadline and not self._pong_seen:
            self._write_line("PING")
            time.sleep(0.05)
        time.sleep(0.25)


def build_stack(idle_ms=None):
    uno = FakeUno(HEADER, idle_ms=idle_ms)
    uno.start()
    return uno, FakeBridge(uno)


def main():
    action_calls = []
    run_calls = []
    orig = (pb.sys_line, pb.word_lookup, pb.read_clipboard, pb.execute_action,
            pb.execute_run, pb.query_lookup, pb.dict_lookup, pb.DATA_DIR)
    tmp_data = tempfile.mkdtemp(prefix="unolm_test_")
    pb.DATA_DIR = tmp_data
    pb.sys_line = lambda: "CPU:23 RAM:61 BAT:88 NET:1"
    pb.read_clipboard = lambda: "python computer code science data on the network"

    def fake_word(term):
        return []

    def fake_action(aid, arg=""):
        action_calls.append((int(aid), arg))
        return True

    def fake_run(req):
        run_calls.append(req)
        return not req.startswith("install")

    QMAP = {
        "albert einstein": ["albert einstein was a german born physicist.", "he developed the theory of relativity."],
        "capital germany": ["berlin is the capital and largest city of germany.", "germany is a country in europe.",
                            "berlin has about 3.8 million people.", "the city lies in northeastern germany."],
        "capital japan": ["tokyo is the capital of japan.", "japan is an island country in east asia."],
        "photosynthesis": ["photosynthesis is a science process in green plants using light and water."],
        "weather tokyo": ["tokyo weather is 12 degrees celsius.", "tokyo wind is 8 kilometers per hour."],
        "time": ["time is 14:32."],
        "eiffel tower": ["the eiffel tower is in paris.", "the eiffel tower was built in 1889."],
        "old eiffel tower": ["the eiffel tower was built in 1889."],
        "zyzzyva": [],
        "kangaroo": ["kangaroos are marsupials native to australia.", "they carry their young in a pouch."],
        "ocean": ["the ocean is a vast body of salt water that covers about seventy percent of the earth surface, and it plays a key role in climate and weather,",
                  "patterns, and it is home to countless species of fish, whales and tiny plankton that form the base of the food chain."],
        "river": ["a river is a natural flowing watercourse, usually freshwater, flowing towards an ocean, sea, lake or another river.",
                  "small rivers may also be called by several other names, including rill, brook, creek and rivulet, and some of them can dry up completely."],
        "robot": ["a robot is a machine that can move and do work.", "robots are used in factories and homes."],
        "report": ["a report is a document or a statement that presents information in an organized format."],
        "volcano": ["a volcano is an opening in the earth crust.",
                    "lava flows out of a volcano during an eruption.",
                    "volcanoes can be found on land or under the ocean.",
                    "some volcanoes are active and some are dormant."],
    }

    def fake_query(q):
        return list(QMAP.get(q.strip().lower(), []))

    DEFMAP = {"defenestration": ["the action of throwing someone out of a window."],
              "florbnic": []}

    def fake_def(term):
        return list(DEFMAP.get(str(term).strip().lower(), []))

    pb.word_lookup = fake_word
    pb.execute_action = fake_action
    pb.execute_run = fake_run
    pb.query_lookup = fake_query
    pb.dict_lookup = fake_def
    failures, totals = [], []
    try:
        uno, br = build_stack()
        time.sleep(0.1)
        brief = br._answers[0] if br._answers else ""

        def expect(q, answer=None, startswith=None, contains=None, absent=None):
            ans = br.ask(q)
            ok = True
            if answer is not None:
                ok = ok and ans == answer
            if startswith is not None:
                ok = ok and ans.startswith(startswith)
            if contains is not None:
                ok = ok and contains in ans
            if absent is not None:
                ok = ok and absent not in ans
            print(("[PASS] " if ok else "[FAIL] ") + q + " -> " + repr(ans), flush=True)
            totals.append(ok)
            if not ok:
                failures.append((q, ans))
            return ans

        # ---------------- 1. host telemetry ----------------
        host = "cpu is 23 percent. ram is 61 percent. battery is 88 percent. network up."
        expect("what is the system status?", host)
        expect("battery status", host)
        expect("how is the pc?", host)
        expect("network status", host)
        expect("wifi status", host)

        # ---------------- 2. silicon self-sense ----------------
        expect("how is your temperature?", startswith="temperature is 31 degrees celsius. voltage is 4.95 volts.",
               contains="free memory is 700 bytes. uptime is 12 seconds.")
        expect("free memory", startswith="temperature is 31 degrees celsius.")

        # ---------------- 3. briefing ----------------
        expect("status report", answer=host + " temperature is 31 degrees celsius. voltage is 4.95 volts. no timers.")
        expect("brief", answer=host + " temperature is 31 degrees celsius. voltage is 4.95 volts. no timers.")
        expect("report", answer=host + " temperature is 31 degrees celsius. voltage is 4.95 volts. no timers.")

        # ---------------- 4. math + comparisons ----------------
        expect("what is 12 times 12?", "the answer is 144.")
        expect("what is 10 divided by 4?", "the answer is 2.5.")
        expect("what is 2 power 8?", "the answer is 256.")
        expect("what is 17 % 5?", "the answer is 2.")
        expect("what is 12 plus 7 plus 1?", "the answer is 20.")
        expect("what is 5 minus 8?", "the answer is -3.")
        expect("is 5 bigger than 3?", "yes. 5 is bigger than 3.")
        expect("is 3 bigger than 5?", "no. 3 is smaller than 5.")
        expect("is 50 bigger than 100?", "no. 50 is smaller than 100.")
        expect("is 7 bigger than 2?", "yes. 7 is bigger than 2.")
        expect("is 5 bigger than 5?", "no.")
        expect("what is 100 minus 45?", "the answer is 55.")
        expect("what is 5000 minus 1?", "the answer is 4999.")
        expect("what is 2 power 10?", "the answer is 1024.")
        expect("what is 2 power 16?", "that is too big.")
        expect("what is 999 times 999?", "that is too big.")
        expect("what is 10 divided by 0?", "cannot divide by zero.")
        expect("what is 250 times 200?", "the answer is 50000.")

        # ---------------- 5. clipboard (keyword extraction) ----------------
        expect("what is this?", "this is about computer science thing.")
        expect("what is on my clipboard?", "this is about computer science thing.")

        # ---------------- 6. EEPROM knowledge graph ----------------
        expect("my favorite color is blue", "remembered.")
        expect("what is my favorite color?", "your favorite color is blue.")
        expect("i like pizza", "remembered.")
        expect("what do i like?", "you like pizza.")
        expect("my sister is lisa", "remembered.")
        expect("remember lisa is a doctor", "remembered.")
        expect("who is my sister?", "your sister is lisa. lisa is a doctor.")
        expect("my name is bob", "remembered.")
        expect("who am i?", "your name is bob.")
        expect("what is my favorite food?", "i do not remember.")
        expect("remember tom is my brother", "remembered.")
        expect("who is my brother?", "your brother is tom. tom is my brother.")
        expect("what is my dog?", "i do not remember.")
        # host-backed unlimited memory: every capture is mirrored to memory.tsv (raw TSV)
        expect("my favorite food is sushi", "remembered.")
        expect("remember anna is my friend", "remembered.")
        expect("my favorite food is sushi", "remembered.")       # duplicate capture: deduped append
        mem_lines = [l.rstrip("\n") for l in open(os.path.join(pb.DATA_DIR, "memory.tsv")) if l.strip()]
        ok = mem_lines == ["my favorite color is blue.", "i like pizza.", "my sister is lisa.",
                           "lisa is a doctor.", "my name is bob.", "tom is my brother.",
                           "my favorite food is sushi.", "anna is my friend."]
        print(("[PASS] " if ok else "[FAIL] ") + "memory.tsv mirrors canonical capture lines (deduped) -> " + repr(mem_lines), flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("memory.tsv", mem_lines))
        # simulate EEPROM eviction: the Uno's graph is empty, host memory answers
        uno.facts.clear()
        expect("what is my favorite food?", "my favorite food is sushi.")
        expect("what is my favorite color?", "my favorite color is blue.")
        expect("what is my favorite drink?", "i do not remember.")   # ALL keywords must match: no false hit
        expect("who is anna?", "anna is my friend.")
        expect("what do i like?", "i do not remember.")   # "like" is a stop word -> no content query
        expect("who am i?", "i do not remember.")

        # ---------------- 7. universal action router + firewall + confirm ----------------
        run_calls.clear()
        expect("open calculator", "okay. done.")
        expect("open example.com", "okay. done.")
        expect("volume up", "okay. done.")
        expect("mute", "okay. done.")
        expect("pause", "okay. done.")
        expect("next", "okay. done.")
        expect("screenshot", "okay. done.")
        expect("run uptime", "okay. done.")
        expect("run rm -rf /", "cannot do that.")
        expect("delete notes.txt", "are you sure?")
        expect("no", "cancelled.")
        expect("delete notes.txt", "are you sure?")
        expect("yes", "okay. done.")
        expect("install firefox", "are you sure?")
        expect("yes", "cannot do that.")
        expect("lock the screen", "are you sure?")
        expect("yes", "okay. done.")
        got = list(run_calls)
        want = ["open calculator", "open example.com", "volume up", "mute", "pause", "next",
                "screenshot", "run uptime", "delete notes.txt", "install firefox", "lock the screen"]
        ok = got == want
        print(("[PASS] " if ok else "[FAIL] ") + "!act run requests -> " + repr(got), flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("run requests", got))

        # ---------------- 8. ?q research scorer (2-sentence replies) + follow-up memory ----------------
        expect("what is photosynthesis?", "photosynthesis is a science process in green plants using light and water.")
        expect("who is albert einstein?",
               "albert einstein was a german born physicist. he developed the theory of relativity.")
        expect("what is the capital of germany?",
               "berlin is the capital and largest city of germany. germany is a country in europe.")
        # tell-me-more: re-query last query, skip the two spoken sentences
        expect("tell me more", "the city lies in northeastern germany.")
        # what-about: previous head word (capital) + fresh query (japan)
        expect("what about japan?", "tokyo is the capital of japan. japan is an island country in east asia.")
        # a fresh clock question containing "it" must not merge with the previous topic
        expect("what time is it?", "time is 14:32.")
        expect("what is the weather in tokyo?", "tokyo weather is 12 degrees celsius. tokyo wind is 8 kilometers per hour.")
        expect("what is zyzzyva?", "i do not know.")
        # zero-drop: no keyword matches at all -> first real sentence (+ follower) is kept
        expect("what is a kangaroo?", "kangaroos are marsupials native to australia. they carry their young in a pouch.")
        # clean clause cut: joined text exceeds 238 chars with no sentence end -> last clause mark becomes '.'
        expect("what is the ocean?",
               "the ocean is a vast body of salt water that covers about seventy percent of the earth surface, and it plays a key role in climate and weather, patterns, and it is home to countless species of fish.")
        # clean sentence cut: second sentence does not fit in 238 chars -> only the complete first sentence
        expect("what is the river?",
               "a river is a natural flowing watercourse, usually freshwater, flowing towards an ocean, sea, lake or another river.")
        # pronoun follow-up: merge last two query words (eiffel tower) with fresh content word (old)
        expect("what is the eiffel tower?", "the eiffel tower is in paris. the eiffel tower was built in 1889.")
        expect("how old is it?", "the eiffel tower was built in 1889.")
        # brainstorming follow-ups: "another one" / "something else" re-query and skip spoken sentences
        expect("what is a volcano?", "a volcano is an opening in the earth crust. lava flows out of a volcano during an eruption.")
        expect("another one", "volcanoes can be found on land or under the ocean. some volcanoes are active and some are dormant.")
        expect("something else", "i do not know.")

        # ---------------- 9. tethered identity / smalltalk / joke anchors + ?q safety ----------------
        expect("hello", "hello.")
        expect("hi", "hello.")
        expect("good morning", "good morning.")
        expect("how are you?", "i am fine. thanks.")
        expect("thanks", "you are welcome.")
        expect("who are you?", "i am uno, a tiny bot on an arduino uno board.")
        expect("what is your name?", "my name is uno llm.")
        expect("are you a robot?", "i am a tiny bot on an arduino.")
        expect("who made you?", "a human made me with code.")
        expect("can you help me?", "yes. tell me what you need and i will try.")
        expect("tell me a joke?", "why did the robot sleep? it was tired.")
        expect("what is your favorite color?", "i like blue.")
        expect("nice to meet you", "nice to meet you too.")
        expect("hey", "hey. how are you doing today?")
        expect("GOOD NIGHT", "good night. sleep well.")
        expect("WHAT IS YOUR NAME?", "my name is uno llm.")
        expect("how are you??", "i am fine. thanks.")
        expect("what?", "what do you mean?")
        # factual 'what is ...?' prompts are NOT anchors: they still go to ?q when tethered
        expect("what is a robot?", "a robot is a machine that can move and do work. robots are used in factories and homes.")
        expect("what is a report?", "a report is a document or a statement that presents information in an organized format.")
        expect("what is the capital of france?", "paris.")   # fake ?q returns nothing -> model fallback
        # fresh-flash build ID: first "how are you feeling?" after flashing is special
        expect("how are you feeling?", "i feel better than ever. temperature is 31 degrees celsius. voltage is 4.95 volts.")
        a2 = br.ask("how are you feeling?")
        ok = bool(a2) and a2 != "i feel better than ever. temperature is 31 degrees celsius. voltage is 4.95 volts." and "unsure." not in a2
        print(("[PASS] " if ok else "[FAIL] ") + "second 'how are you feeling?' uses the trained anchor -> " + repr(a2), flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("feeling 2", a2))
        # silent ?def fallback for a single unknown content word (?q missed, dictionary hit)
        expect("what is defenestration?", "the action of throwing someone out of a window.")
        expect("what is florbnic?", "i do not know.")
        # venting / reflective mode + 1-byte vibe state: "i am/feel <oov>" echoes the feeling
        expect("i am stressed", "you feel stressed. that sounds hard. tell me more?")
        ok = (uno.vibe == 1)
        print(("[PASS] " if ok else "[FAIL] ") + "vibe state set by vent detection -> " + repr(uno.vibe), flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("vibe", uno.vibe))
        expect("i feel lonely?", "you feel lonely. that sounds hard. tell me more?")
        a3 = br.ask("i am sad")
        ok = a3 == "i am sorry you are sad. i am here for you."
        print(("[PASS] " if ok else "[FAIL] ") + "anchored empathy 'i am sad' unchanged (not hijacked by vent mode) -> " + repr(a3), flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("i am sad anchored", a3))
        for q in ("i am sad?", "goodbye"):
            a = br.ask(q)
            print("[MODEL] " + q + " -> " + repr(a), flush=True)
            ok = bool(a) and a != "unsure." and "[" not in a and "<" not in a and ">" not in a
            print(("[PASS] " if ok else "[FAIL] ") + "model answer well-formed for " + q, flush=True)
            totals.append(ok)
            if not ok:
                failures.append((q, a))

        # ---------------- 10. startup briefing ----------------
        ok = (brief == "cpu is 23 percent. ram is 61 percent. battery is 88 percent. network up. "
                        "temperature is 31 degrees celsius. voltage is 4.95 volts. no timers.")
        print(("[PASS] " if ok else "[FAIL] ") + "startup briefing on first PING -> " + repr(brief), flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("briefing", brief))

        # ---------------- 11. timers ----------------
        expect("remind me in 2 hours to call mom", "timer set for 2 hours.")
        expect("set a timer for 5 minutes", "timer set for 5 minutes.")
        expect("timer 10 minutes", "timer set for 10 minutes.")
        expect("remind me in 3 seconds to stretch", "timer set for 3 seconds.")
        expect("remind me in 2 minutes to check the oven", "no free timer.")
        expect("status report", startswith=host, contains=". 4 timers.")
        time.sleep(3.4)
        ok = any(a == "reminder: stretch." for a in list(br._answers))
        print(("[PASS] " if ok else "[FAIL] ") + "timer reminder fired at 3 s", flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("timer 3s", list(br._answers)))
        expect("remind me in 1 second to drink water", "timer set for 1 second.")
        time.sleep(1.5)
        ok = any(a == "reminder: drink water." for a in list(br._answers))
        print(("[PASS] " if ok else "[FAIL] ") + "proactive timer reminder fired over UART", flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("timer fire", list(br._answers)))

        # ---------------- 12. idle watchdog alert (accelerated FakeUno) ----------------
        pb.sys_line = lambda: "CPU:23 RAM:61 BAT:12 NET:1"
        uno2, br2 = build_stack(idle_ms=250)
        time.sleep(1.0)
        got_warn = [a for a in list(br2._answers) if a.startswith("warning. battery is 12 percent.")]
        ok = len(got_warn) >= 1
        print(("[PASS] " if ok else "[FAIL] ") + "idle watchdog low-battery alert -> " + repr(got_warn[:1]), flush=True)
        totals.append(ok)
        if not ok:
            failures.append(("watchdog", list(br2._answers)))

        print("\nSummary: %d/%d passed" % (sum(totals), len(totals)))
        if failures:
            for f in failures:
                print("FAIL:", f)
            return 1
        return 0
    finally:
        (pb.sys_line, pb.word_lookup, pb.read_clipboard, pb.execute_action,
         pb.execute_run, pb.query_lookup, pb.dict_lookup, pb.DATA_DIR) = orig
        shutil.rmtree(tmp_data, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
