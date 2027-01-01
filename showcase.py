#!/usr/bin/env python3
"""showcase.py -- narrated live showcase + acceptance test for UnoLM v5.0.

Run with:  unolm -showcase   (or: .venv/bin/python showcase.py [--port DEV])

Drives the real Arduino Uno over USB serial through the verified keynote
chain (see SHOWCASE.md).  Before every question it announces what is being
tested, prints the Uno's answer and checks it (PASS/FAIL).  Everything is
answered by the Uno; this script only sends Q: lines and prints replies.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

import pc_bridge as pb

USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(code, text):
    return ("\033[%sm%s\033[0m" % (code, text)) if USE_COLOR else text


def bold(t):
    return c("1", t)


def cyan(t):
    return c("36", t)


def green(t):
    return c("32", t)


def red(t):
    return c("31", t)


def dim(t):
    return c("2", t)


# ---------------------------------------------------------------------------
# Clipboard preparation (raw OS clipboard tools only)
# ---------------------------------------------------------------------------
def _clip_get():
    try:
        if pb.IS_MACOS:
            if not shutil.which("pbpaste"):
                return None
            return pb._run(["pbpaste"], timeout=2.0)[1]
        for argv in (["wl-paste", "-n"], ["xclip", "-selection", "clipboard", "-o"],
                     ["xsel", "--clipboard", "--output"]):
            if shutil.which(argv[0]):
                rc, out, _ = pb._run(argv, timeout=2.0)
                if rc == 0:
                    return out
    except Exception:
        pass
    return None


def _clip_set(text):
    try:
        if pb.IS_MACOS:
            if not shutil.which("pbcopy"):
                return False
            p = subprocess.run(["pbcopy"], input=text, text=True, timeout=2.0)
            return p.returncode == 0
        for argv in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
            if shutil.which(argv[0]):
                p = subprocess.run(argv, input=text, text=True, timeout=2.0)
                if p.returncode == 0:
                    return True
    except Exception:
        pass
    return False


# ---------------------------------------------------------------------------
# Answer helper: ignore unsolicited reminder/warning lines when waiting
# ---------------------------------------------------------------------------
def _is_async_line(a):
    return a.startswith("reminder: ") or a.startswith("warning. ")


def ask(bridge, question, timeout=30.0):
    n0 = len(bridge._answers)
    bridge._write_line("Q:" + question)
    end = time.time() + timeout
    while time.time() < end:
        for a in list(bridge._answers)[n0:]:
            if not _is_async_line(a):
                return a
        time.sleep(0.02)
    return "(timeout)"


def ask_expect_exact(bridge, question, expected):
    return ask(bridge, question) == expected, "exactly: " + expected


def ask_expect_contains(bridge, question, needle):
    return needle.lower() in ask(bridge, question).lower(), "contains: " + needle


def ask_expect_regex(bridge, question, pattern, desc):
    return re.search(pattern, ask(bridge, question)) is not None, desc


def ask_live(bridge, question, predicate, desc):
    return predicate(ask(bridge, question)), desc


def main():
    ap = argparse.ArgumentParser(description="UnoLM v5.0 narrated showcase + live acceptance test")
    ap.add_argument("--port", default=None, help="serial port (default: auto-detect; UNO_PORT overrides)")
    args = ap.parse_args()

    port = pb.resolve_serial_port(args.port)
    old_clip = _clip_get()
    clip_ok = _clip_set("computer science notes for the demo")
    t_start = time.time()
    results = []

    print(bold("\nUnoLM v5.0 — Answer Anything & Do Anything · live showcase"))
    print(dim("49,920 parameters · 32,214 B flash · 1,797 B SRAM · 17 on-chip subsystems"))
    print("Serial port: %s   (clipboard %s)\n" % (port, "prepared" if clip_ok else "unavailable"))
    sys.stdout.flush()

    bridge = pb.UnoBridge(port, reset_delay=1.6, on_answer=lambda a: None)
    try:
        time.sleep(0.3)
        boot = bridge._answers[0] if bridge._answers else ""

        def section(title, subtitle):
            print("\n" + cyan("━━ " + title + " ━━"))
            print(dim("   " + subtitle))
            sys.stdout.flush()

        def check(num, total, what, expected_desc, question, ok, answer, live=False):
            results.append((what, ok))
            tag = green("PASS") if ok else red("FAIL")
            kind = "LIVE" if live else "TEST"
            print("  %s  %s" % (dim("[%02d/%d]" % (num, total)), bold(what)))
            print("         %s  %s" % (kind, what))
            if expected_desc:
                print("         %s %s" % (dim("expect:"), expected_desc))
            if question is not None:
                print("         %s %s" % (dim("you>"), question))
            print("         %s %s   %s" % (dim("uno>"), answer, tag))
            sys.stdout.flush()

        # ------------------------------------------------------------------
        # The chain: (act, what is tested, expected desc, question, checker)
        # checker(answer) -> bool ; question None = automatic boot line
        # ------------------------------------------------------------------
        chain = [
            ("Act 1 · Personality (on-chip 49,920-param model)", None,
             "boot briefing: live host telemetry + chip self-sense + timer count (automatic on first PING)",
             'starts "cpu is " + temperature/voltage + "timers."', None,
             lambda a: a.startswith("cpu is ") and "temperature is " in a and "voltage is " in a and "timers." in a),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "greeting — the quantized model replies on-chip", "exactly: hello.",
             "hello", lambda a: a == "hello."),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "identity — model self-description", "exactly: i am uno, a tiny bot on an arduino uno board.",
             "who are you?", lambda a: a == "i am uno, a tiny bot on an arduino uno board."),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "identity — '?' prompt answered by the model via generated MODEL_ANCHOR_HASHES", "exactly: my name is uno llm.",
             "what is your name?", lambda a: a == "my name is uno llm."),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "warm greeting — trained low-margin chat anchor (MODEL_ANCHOR_EXC)", "exactly: nice to meet you too.",
             "nice to meet you", lambda a: a == "nice to meet you too."),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "smalltalk — model reply", "exactly: i am fine. thanks.",
             "how are you?", lambda a: a == "i am fine. thanks."),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "humour — '?' prompt answered by the model via generated MODEL_ANCHOR_HASHES", "exactly: why did the robot sleep? it was tired.",
             "tell me a joke?", lambda a: a == "why did the robot sleep? it was tired."),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "empathy — supportive reply", "exactly: i am sorry you are sad. i am here for you.",
             "i am sad", lambda a: a == "i am sorry you are sad. i am here for you."),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "venting / reflective mode — 'i am/feel <oov>' echoes the feeling word (deterministic, 1-byte vibe state)",
             "exactly: you feel stressed. that sounds hard. tell me more?",
             "i am stressed", lambda a: a == "you feel stressed. that sounds hard. tell me more?"),
            ("Act 1 · Personality (on-chip 49,920-param model)",
             "briefing mode — host telemetry + silicon self-sense + timers", 'starts "cpu is " + temperature + "timers."',
             "status report",
             lambda a: a.startswith("cpu is ") and "temperature is " in a and "timers." in a),

            ("Act 2 · Math + comparisons (100% deterministic on-chip)", None,
             "math — multiplication evaluator", "exactly: the answer is 144.",
             "what is 12 times 12?", lambda a: a == "the answer is 144."),
            ("Act 2 · Math + comparisons (100% deterministic on-chip)", None,
             "math — decimal division", "exactly: the answer is 2.5.",
             "what is 10 divided by 4?", lambda a: a == "the answer is 2.5."),
            ("Act 2 · Math + comparisons (100% deterministic on-chip)", None,
             "math — power operator", "exactly: the answer is 256.",
             "what is 2 power 8?", lambda a: a == "the answer is 256."),
            ("Act 2 · Math + comparisons (100% deterministic on-chip)", None,
             "comparison — true case", "exactly: yes. 5 is bigger than 3.",
             "is 5 bigger than 3?", lambda a: a == "yes. 5 is bigger than 3."),
            ("Act 2 · Math + comparisons (100% deterministic on-chip)", None,
             "comparison — false case rewrites relation", "exactly: no. 50 is smaller than 100.",
             "is 50 bigger than 100?", lambda a: a == "no. 50 is smaller than 100."),
            ("Act 2 · Math + comparisons (100% deterministic on-chip)", None,
             "comparison — unseen number pair", "exactly: yes. 7 is bigger than 2.",
             "is 7 bigger than 2?", lambda a: a == "yes. 7 is bigger than 2."),
            ("Act 2 · Math + comparisons (100% deterministic on-chip)", None,
             "comparison — equality", "exactly: no.",
             "is 5 bigger than 5?", lambda a: a == "no."),

            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "fact capture — store <key> is <value>", "exactly: remembered.",
             "my favorite color is blue", lambda a: a == "remembered."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "graph recall — 2-word key lookup", "exactly: your favorite color is blue.",
             "what is my favorite color?", lambda a: a == "your favorite color is blue."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "like capture", "exactly: remembered.",
             "i like pizza", lambda a: a == "remembered."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "like recall wording", "exactly: you like pizza.",
             "what do i like?", lambda a: a == "you like pizza."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "fact capture — subject fact", "exactly: remembered.",
             "my sister is lisa", lambda a: a == "remembered."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "second-hop fact", "exactly: remembered.",
             "remember lisa is a doctor", lambda a: a == "remembered."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "two-hop graph recall", "exactly: your sister is lisa. lisa is a doctor.",
             "who is my sister?", lambda a: a == "your sister is lisa. lisa is a doctor."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "inverse fact capture (X is my Y)", "exactly: remembered.",
             "remember tom is my brother", lambda a: a == "remembered."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "inverse recall", "exactly: your brother is tom. tom is my brother.",
             "who is my brother?", lambda a: a == "your brother is tom. tom is my brother."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "name capture", "exactly: remembered.",
             "my name is bob", lambda a: a == "remembered."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "who-am-i recall", "exactly: your name is bob.",
             "who am i?", lambda a: a == "your name is bob."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "honest miss for an unknown key", "exactly: i do not remember.",
             "what is my favorite drink?", lambda a: a == "i do not remember."),
            ("Act 3 · Memory graph (EEPROM — survives unplugging)", None,
             "HOST MEMORY", None, None, None),

            ("Act 4 · Action router + on-chip firewall", None,
             "desktop action — !act run open calculator (opens Calculator)", "exactly: okay. done.",
             "open calculator", lambda a: a == "okay. done."),
            ("Act 4 · Action router + on-chip firewall", None,
             "desktop action — !act run screenshot (saves screenshot)", "exactly: okay. done.",
             "screenshot", lambda a: a == "okay. done."),
            ("Act 4 · Action router + on-chip firewall", None,
             "allowlisted read-only shell command", "exactly: okay. done.",
             "run uptime", lambda a: a == "okay. done."),
            ("Act 4 · Action router + on-chip firewall", None,
             "on-chip firewall — destructive command refused before UART TX", "exactly: cannot do that.",
             "run rm -rf /", lambda a: a == "cannot do that."),
            ("Act 4 · Action router + on-chip firewall", None,
             "caution verb gated behind on-chip confirmation", "exactly: are you sure?",
             "delete notes.txt", lambda a: a == "are you sure?"),
            ("Act 4 · Action router + on-chip firewall", None,
             "confirmation cancel", "exactly: cancelled.",
             "no", lambda a: a == "cancelled."),
            ("Act 4 · Action router + on-chip firewall", None,
             "lock-screen action gated behind confirmation", "exactly: are you sure?",
             "lock the screen", lambda a: a == "are you sure?"),
            ("Act 4 · Action router + on-chip firewall", None,
             "lock-screen cancel", "exactly: cancelled.",
             "no", lambda a: a == "cancelled."),

            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "clipboard pull — on-chip hash keyword extraction (!clip)", "exactly: this is about computer science thing.",
             "what is on my clipboard?", lambda a: a == "this is about computer science thing."),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "?q router — 2-sentence reply, best-scoring anchor + next sentence (capital of germany)",
             "live: 2 sentences, contains berlin",
             "what is the capital of germany?", lambda a: "berlin" in a.lower() and ". " in a),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "?q router — 2-sentence reply (albert einstein)", "live: mentions einstein + relativity",
             "who is albert einstein?", lambda a: "einstein" in a.lower() and "relativity" in a.lower()),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "?q weather — Open-Meteo current + high/low scored on-chip (tokyo)",
             "live: current weather in tokyo ... today's high ...",
             "what is the weather in tokyo?",
             lambda a: a.lower().startswith("current weather in tokyo is ") and "today's high in tokyo is " in a.lower() and "mph" in a.lower()),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "?q clock — host time + date via bridge", "live: time is HH:MM. date is YYYY-MM-DD.",
             "what time is it?", lambda a: re.match(r"^time is \d\d:\d\d\. date is \d{4}-\d\d-\d\d\.$", a) is not None),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "?q obscure word — zyzzyva", "live: mentions zyzzyva / weevils",
             "what is zyzzyva?", lambda a: "weevil" in a.lower() or "zyzzyva" in a.lower()),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "single-token gibberish gate — no fuzzy title/heading match, zero lines -> honest on-chip miss",
             "exactly: i do not know.",
             "what is florbnic?", lambda a: a == "i do not know."),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "silent ?def fallback — single unknown content word, ?q missed, raw dictionary definition scored on-chip",
             "live: a dictionary definition (not 'i do not know.')",
             "what is quixotic?", lambda a: "do not know" not in a.lower() and len(a) > 15),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "follow-up memory — ask germany again, then 'what about japan?' merges context", "live: 2 sentences, mentions japan",
             "what is the capital of germany?", lambda a: "berlin" in a.lower()),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "follow-up 'what about japan?' — previous head word (capital) + japan", "live: mentions japan",
             "what about japan?", lambda a: "japan" in a.lower() and a != "i do not know."),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "?q entity — eiffel tower", "live: 2 sentences, mentions eiffel tower + paris",
             "what is the eiffel tower?", lambda a: "eiffel tower" in a.lower() and "paris" in a.lower()),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "follow-up 'tell me more' — skips the two spoken sentences and speaks the next ones", "live: new eiffel tower facts",
             "tell me more", lambda a: "tower" in a.lower() and "champ de mars" not in a.lower() and a != "i do not know."),
            ("Act 5 · Clipboard + on-chip ?q research (needs internet)", None,
             "brainstorming follow-up 'another one' — re-queries the topic and skips every spoken sentence pair", "live: more eiffel tower facts",
             "another one", lambda a: a != "i do not know." and len(a) > 20),

            ("Act 6 · Proactive timer (unsolicited reminder over UART)", None,
             "timer set — journaled in EEPROM", "exactly: timer set for 12 seconds.",
             "remind me in 12 seconds to stretch", lambda a: a == "timer set for 12 seconds."),
            ("Act 6 · Proactive timer (unsolicited reminder over UART)", None,
             "model chat while the timer counts down (favorite color — tethered identity anchor)", "exactly: i like blue.",
             "what is your favorite color?", lambda a: a == "i like blue."),
            ("Act 6 · Proactive timer (unsolicited reminder over UART)", None,
             "model chat while the timer counts down (joke — tethered via MODEL_ANCHOR_HASHES)", "exactly: why did the robot sleep? it was tired.",
             "tell me a joke?", lambda a: a == "why did the robot sleep? it was tired."),
            ("Act 6 · Proactive timer (unsolicited reminder over UART)", None,
             "model chat while the timer counts down (thanks)", "exactly: you are welcome.",
             "thanks", lambda a: a == "you are welcome."),
            ("Act 6 · Proactive timer (unsolicited reminder over UART)", None,
             "PROACTIVE REMINDER fires unsolicited over UART", "exactly: reminder: stretch.",
             None, None),   # handled specially below
            ("Act 6 · Proactive timer (unsolicited reminder over UART)", None,
             "farewell", "exactly: goodbye. have a good day.",
             "goodbye", lambda a: a == "goodbye. have a good day."),
        ]

        total = len(chain)
        current_act = None
        for idx, item in enumerate(chain, 1):
            if len(item) == 5:
                act, what, exp_desc, q, chk = item
            else:
                act, _unused, what, exp_desc, q, chk = item
            if act != current_act:
                current_act = act
                if "Act 1" in act:
                    section(act, "The 49,920-parameter model runs entirely on the Arduino Uno; identity & jokes are routed by generated MODEL_ANCHOR_HASHES.")
                elif "Act 2" in act:
                    section(act, "Deterministic on-chip evaluators — instant, no model, no network.")
                elif "Act 3" in act:
                    section(act, "EEPROM knowledge graph + unlimited host-backed memory.tsv mirror; two-hop + inverse recall.")
                elif "Act 4" in act:
                    section(act, "Universal action router, on-chip firewall and confirmation gate (!act run).")
                elif "Act 5" in act:
                    section(act, "The Uno builds ?q itself, scores streamed sentences on-chip and speaks the best two.")
                elif "Act 6" in act:
                    section(act, "Set a 12 s timer, keep chatting — the reminder interrupts on its own.")

            if what == "HOST MEMORY":
                # special check: every canonical capture above is mirrored as a raw line in memory.tsv
                mem_path = os.path.join(pb.DATA_DIR, "memory.tsv")
                try:
                    mem_lines = [l.rstrip("\n") for l in open(mem_path) if l.strip()]
                except Exception:
                    mem_lines = []
                want = ["my favorite color is blue.", "i like pizza.", "my sister is lisa.",
                        "lisa is a doctor.", "tom is my brother.", "my name is bob."]
                ans2 = " | ".join(l for l in mem_lines if l in want)
                ok2 = all(w in mem_lines for w in want)
                check(idx, total, "unlimited host memory — every capture is mirrored raw to memory.tsv (deduped, no parsing)",
                      "host memory.tsv contains all six canonical lines above", None, ok2, ans2 or "(memory.tsv missing lines)")
                continue

            if what.startswith("PROACTIVE REMINDER"):
                # wait for the unsolicited reminder line
                end = time.time() + 14.0
                found = None
                while time.time() < end:
                    for a in list(bridge._answers):
                        if a == "reminder: stretch.":
                            found = a
                            break
                    if found:
                        break
                    time.sleep(0.05)
                ans = found or "(no reminder within 14 s)"
                ok = found is not None
                check(idx, total, what, exp_desc, None, ok, ans)
                continue

            if q is None:
                ans = boot
                ok = chk(ans)
                check(idx, total, what, exp_desc, "(automatic boot briefing)", ok, ans)
                continue

            ans = ask(bridge, q)
            ok = bool(chk(ans))
            check(idx, total, what, exp_desc, q, ok, ans, live=("live:" in exp_desc or "live " in exp_desc))

        passed = sum(1 for _, ok in results if ok)
        dt = time.time() - t_start
        print("\n" + cyan("━━ Showcase result ━━"))
        if passed == len(results):
            print("  " + green(bold("ALL %d/%d CHECKS PASSED" % (passed, len(results)))) + "  (%.1f s)" % dt)
        else:
            print("  " + red(bold("%d/%d checks passed" % (passed, len(results)))) + "  (%.1f s)" % dt)
            for name, ok in results:
                if not ok:
                    print("   " + red("FAILED: " + name))
        return 0 if passed == len(results) else 1
    finally:
        bridge.close()
        if old_clip is not None and clip_ok:
            _clip_set(old_clip)


if __name__ == "__main__":
    sys.exit(main())
