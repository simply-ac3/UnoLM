# UnoLM v4.0 — a 49,920-Parameter 3-Bit Experimental Embedded Assistant on an Arduino Uno R3

**Release:** UnoLM **v4.0** (experimental).

**UnoLM** runs the entire assistant model — understanding, reply generation, tool
decisions, tool-result interpretation, memory decisions and final wording — on an
**Arduino Uno Rev 3 (ATmega328P: 16 MHz, 32 KB Flash, 2 KB SRAM)**. All inference
is integer-only on the 8-bit microcontroller; there is no cloud LLM and no
off-chip inference.

The optional PC/Mac bridge (`pc_bridge.py`) is deliberately limited to
infrastructure: internet/web search, persistent storage and memory indexing,
reading the host clock/sensors, and executing OS/app tools. It returns **raw
result tuples** to the Uno, which decides what they mean and how to say the
answer.

> **Experimental release — not production-ready:** this is a thoroughly tested
> experimental embedded assistant, not a production-ready general-purpose AI.
> It is a 49K-parameter, 344-token-vocabulary model squeezed into 32 KB of
> flash: coherent for what it was trained on, able to route tools, ground
> answers in raw slots, and hold simple EEPROM-backed facts, but not a
> general-purpose chatbot. See [Honest limitations](#honest-limitations).

---

## What's in v4.0

- **Model build:** 49,920-parameter `w48_l2_d32_ff256_q3p2` — 2 layers, `d_model=32`, 8 heads, `d_ff=256`, `seq_len=48`, **344-token vocabulary**, 3-bit linear weights and token embeddings, 2-bit codebook position embeddings, bias-free, int8 activations/KV cache. This replaces the 49,152-parameter / 320-token v4.0 build while still fitting on the Uno R3.
- **On-chip greedy decoding:** pure argmax decoding with no sampling/repetition-penalty mismatch between training, simulator and Uno firmware.
- **Slot-based grounding and tools:** model-generated `[search:]`, `[pc_task:]`, `[hid:]`, `[see_screen]`, `[define:]` and `[mem:]`; PC returns raw tuples (`web …`, `fact …`, `did …`, `no data.`) and the Uno interprets them and words the answer. `<name>`, `<value>` and `<word>` slots substitute raw text on-chip — whichever slot placeholder the model emits resolves to the active raw slot, so a persisted fact recalled in a `who is…` question is spoken instead of printing a literal `<name>`. The `<word>` slot now captures the **last consecutive run of out-of-vocabulary words** (e.g. `albert einstein`, `black holes`), so arbitrary multi-word names/topics travel intact in tool queries; auto-define fires only for single-word unknown definition requests.
- **Broad web-grounded question coverage:** arbitrary `who is <person>`, `who wrote/invented/discovered/painted/founded/built/created …`, `who is the king/president/prime minister/… of <place>`, `where/when was X born`, `when was X built`, `how old/tall/high/far/big …`, population, capital, definitions, superlatives, weather by place and open `why/how` questions. The bridge canonicalizes the retrieval query from the original human question (e.g. `einstein` → `albert einstein`, `president of france` → incumbent lookup, `tallest mountain` → `highest mountain in the world`) and still returns only raw `web <topic> : <value>` tuples; the Uno decides that a search is needed and phrases the final answer from its trained templates (`<name>.` or a specialized context pattern).
- **Memory ownership stays on-chip:** Uno captures/recalls 12-slot EEPROM facts, requests PC memory candidates when needed, judges which record applies, and falls back to `no data.` (“i do not remember that.”) when nothing matches. `/forget` deletes PC records and sends `!mdel:<key>` to the Uno, including EEPROM-only records that are missing from the PC memory index.
- **Physical/OS tools:** live Wikipedia/DuckDuckGo/Open-Meteo search, screen cues, PC tasks/reminders, and HID actions with allowlists, confirmation gates and on-chip + PC safety layers.
- **Cross-platform bridge:** macOS support (screencapture, cliclick, osascript/lsappinfo, terminal-notifier, vm_stat/pmset, brew) and Linux support (grim/spectacle/scrot, xdotool/ydotool, kdotool/xprop/qdbus/gdbus, notify-send/zenity/kdialog, /proc+/sys vitals, pacman/apt-get/dnf/zypper/apk), with Wayland-aware screen/HID selection.
- **Curated 1,580-row dataset and honest tests:** `test_e2e.py` (unit + real hardware), `test_flow_offline.py` (hardware-free flow), `sim_uno.py` bit-exact simulator; 39/39 unit checks, 62/62 offline flows, 50/50 real Uno checks, 20/20 hardware-vs-simulator parity, 1522/1580 QAT exact and 1521/1580 integer-simulator exact.
- **Removed legacy baggage:** old emotion engine/string-bank shortcuts and the stale `pc_bridge.py.bak`/`checkpoints_word.pt` artifacts (which contained local temp paths) are gone.

---

## Architecture

| Item | Value |
| :--- | :--- |
| Release | **UnoLM v4.0** (344-token build; experimental embedded assistant; not production-ready) |
| Target | Arduino Uno R3, ATmega328P @ 16 MHz (32,256 B usable flash, 2,048 B SRAM) |
| Config | `w48_l2_d32_ff256_q3p2` |
| Layers / width / heads | 2 layers, `d_model = 32`, 8 heads, `head_dim = 4`, `kv_dim = 4` |
| Feed-forward / context | `d_ff = 256`, `seq_len = 48` |
| Vocabulary | 344 tokens: 13 specials (incl. slot tokens `<name>`, `<word>`, `<value>`), 10 digits, 3 control tokens, 318 word tokens |
| Quantization | 3-bit linear weights, 3-bit token embeddings, 2-bit codebook position embeddings; per-row power-of-two scales; bias-free; int8 activations and K/V cache |
| Parameters | **49,920** trainable parameters |
| Packed arrays | 14,016 B linear weights + 4,512 B embeddings + 172 B embedding scales + 360 B row scales = **19,060 B** (0 B biases; 19,124 B including layer structs/LUT) |
| Decoding | Pure greedy argmax, matching training/simulator |
| Flash / SRAM | **32,116 bytes (99%; 140 bytes free) / 1,610 bytes (78%; 438 bytes free)** |

`73,918`-byte `PROGMEM` header exported by `train_export.py`; the firmware
reads every weight, embedding, scale and the packed vocabulary directly from
flash. The Uno's only large SRAM structures are the int8 K/V cache and the fixed
point work buffers.

### Strict on-chip / PC split

| Stays on the Uno (model + rules) | PC bridge only (no intelligence/answer generation) |
| :--- | :--- |
| Tokenizing the question, unknown-word detection, definition-query detection | Send serialized question; relay raw context lines |
| Choosing whether to answer, remember, recall, search, define, look at screen, run a PC task, HID action or reminder | Perform DuckDuckGo/Wikipedia/Open-Meteo lookup, screenshot/OCR cue, allowlisted command, HID action, or timer |
| Interpreting returned tuples (`web …`, `fact …`, `did …`, `no data.`) and wording the reply | Rank/return raw `key:value` fact candidates; the Uno judges relevance |
| Substituting raw slot values (`<name>`, `<value>`, `<word>`) into its generated sentence | Never phrase conversational answers, never calls a cloud LLM |

---

## What It Can Do

### Standalone (no PC bridge required)
- **Conversational replies** — greetings, identity, mood/empathy, compliments,
  follow-ups, jokes and short stories generated by the model from its weights.
- **Offline factual/math Q&A** — a compact curated set of science, geography,
  space and arithmetic answers (344-token vocabulary; see limitations).
- **On-chip fact capture & recall (12-slot EEPROM)** — captures
  `"my <key> is <value>"`, `"remember [that] <key> is <value>"`,
  `"i like/love <value>"`; recalls facts directly from EEPROM first. The Uno
  decides what to save, which saved record applies and how to phrase it.
- **PC-backed memory with Uno-side relevance filtering** — if EEPROM misses, the
  Uno emits `[mem: <question>]`; the PC returns candidate raw records and the Uno
  scores each (full key, last key word, or `am i` → name) and selects the record
  to ground the answer. If none fits, the Uno answers from a `no data.` context
  (`"i do not remember that."`) instead of inventing an answer.
- **On-chip safety (Layer 1)** — `unsafe_text` scanner (including digit
  de-obfuscation) refuses harmful prompts before the model runs.

### Tethered tools (Uno decides, PC executes, Uno phrases)
- **Live web search** — the model emits `[search: …]`; the PC runs strict-SafeSearch
  DuckDuckGo/Wikipedia/Open-Meteo lookups and returns a raw tuple such as
  `web capital japan : tokyo`, `web weather london : 12 degrees celsius …`, or
  `web population france : the population of france is 66,792,845`.
- **Broad web-grounded questions** — the Uno handles arbitrary natural questions
  by matching the on-chip pattern (with OOV words mapped to `<unk>` and the last
  OOV run kept in the `<word>` slot) to a trained search intent or context
  template; the bridge repairs the retrieval query from the original question
  and returns only the raw value sentence. Examples verified live:
  `who is albert einstein?` → `web albert einstein : albert einstein was a german
  born theoretical physicist`; `who wrote hamlet?` → `hamlet is a tragedy written
  by william shakespeare …`; `who is the prime minister of canada?` → `mark
  carney is the prime minister of canada`; `when was the eiffel tower built?` →
  `eiffel tower was built from 1887 to 1889`; `how tall is mount everest?` →
  `mount everest is 8,848.86 meters tall`; `what is the capital of canada?` →
  `ottawa.` The Uno emits the final wording from its trained `<name>.` or
  specialized context template.
- **Unknown-word definitions** — for definition-style questions
  (`what is/are/does`, `define`, `explain`, `tell me about`, ≤5 words) containing
  a **single** out-of-vocabulary word, the Uno emits `[define: <word>]`; the PC
  returns a simple-English Wikipedia/DuckDuckGo predicate phrase as
  `web what is <word> : <phrase>`. Multi-word unknown phrases (e.g. `black
  holes`) stay in the `<word>` slot and flow through the normal search path.
- **Clock / date / age / year / days-ago / PC vitals** — PC returns raw tuples
  (`web time : HH : MM`, `web date : MM , DD , YYYY`, `web age : N`,
  `web what is the year : YYYY`, `web days ago : N`,
  `web computer : cpu X ram Y`); the Uno words the answer.
- **Screen vision** — `[see_screen]` returns a raw cue
  (`screen dark text code`, `screen active`) via screenshot + OCR/window analysis;
  the Uno answers with its phrase, e.g. `i see screen dark text code.`
- **PC tasks & reminders** — `[pc_task: take screenshot]`, `check disk space`,
  `check memory`, `update system`, `open calculator`, `open <word>`, and
  `remind me in N minutes to <task>`; results return as raw `did …` / `no data.`
  tuples. Reminders are scheduled by the PC, but the request is generated and
  phrased by the Uno.
- **HID actions** — `[hid: click]`, `right click`, `double click`, `type …`,
  `move X Y` (validated and executed by the bridge; confirmation required).
- **macOS and Linux support** — Open-Meteo/DDG/Wikipedia search, plus
  platform-native screen cues, window titles, HID, reminders, vitals and safe
  system tasks:
  - **macOS:** `screencapture` + `tesseract`, `cliclick`, `osascript`/`lsappinfo`,
    `terminal-notifier`/`osascript`, `top`/`vm_stat`/`sysctl`/`pmset`, and
    commands such as `open -a <app>`, `df`, `vm_stat`, `sw_vers`, `ifconfig`,
    `brew upgrade`.
  - **Linux:** `grim`/`spectacle`/`scrot` + `tesseract`,
    `xdotool`/`ydotool`/`kdotool`/`xprop`/`qdbus`/`gdbus`,
    `notify-send`/`zenity`/`kdialog`, `/proc` + `/sys` vitals, and
    package-manager-aware commands (`df`, `free -h`, `ip addr`, `uname -a`,
    plus `pacman`/`apt-get`/`dnf`/`zypper`/`apk` for update/install).

### Safety
- **Layer 1 (on-chip):** prompt and returned-context scanning in firmware.
- **Layer 2 (PC bridge):** NFKC/leet normalization safety filter on questions,
  search queries and snippets; strict SafeSearch; allowlisted commands.
  Auto-safe read-only/screenshot/open commands run without prompting; other PC
  tasks and all HID actions require confirmation.

---

## Serial Protocol (115200 baud, 8N1)

```
PC -> Uno : PING\n                       Uno -> PC : PONG\n
PC -> Uno : Q:<question>?\n              (raw question lines are also accepted)
Uno -> PC : MEMSAVE:<key>:<value>\n       (Uno chose to remember a fact)
Uno -> PC : [mem: <question>]\n           PC -> Uno : <key>:<value>\n ... blank line
Uno -> PC : [search: <query>]\n  [pc_task: <goal>]\n  [hid: <action>]\n
            [see_screen]\n  [define: <word>]\n
PC -> Uno : CTX:<raw tuple>\n  or  CTX:refuse\n    (Uno CTX deadline: 8000 ms)
Uno -> PC : a: <answer>\n
PC -> Uno : !mdel:<key>\n                 (delete one EEPROM fact, e.g. /forget)
```

Context tuples are `web <key> : <value>`, `fact <key> : <value>`, raw `did <task>`
or `no data.`. Training and runtime share the same token-exact prompt layout
`ctx: <tuple with slot token> q: <question>? a:`; the raw slot text is substituted
into the generated answer on-chip. Prompt tokens are capped at 24 so context plus
question plus answer fit in the 48-token window.

---

## Repository Files

| File | Purpose |
| :--- | :--- |
| `uno_llm/uno_llm.ino` | AVR firmware: integer Transformer, tokenizer, slot/context handling, tool tags, EEPROM facts, safety, serial protocol |
| `uno_llm/model_weights.h` | Exported 49,920-parameter 3-bit weights/embeddings/scales in `PROGMEM` (`w48_l2_d32_ff256_q3p2`, 344-token vocab) |
| `uno_llm/model_meta.json` | Config, exponents, parameter count, metrics for the exported model |
| `uno_llm/vocab.h` | Generated canonical 344-token vocabulary (raw strings + packed 5-bit stream + specials) |
| `gen_vocab.py` | Generator for `uno_llm/vocab.h` (dynamic `VOCAB_COUNT` and slot IDs) |
| `train_export.py` | PyTorch float training + QAT + integer-mirror evaluation + header export |
| `sim_uno.py` | Bit-exact Python integer simulator for the firmware inference path |
| `dataset.txt` | Curated 1,580-row training set (offline Q&A, context-grounded replies, search/tool intents, refusals) |
| `pc_bridge.py` | PC/Mac bridge: serial I/O, search/tools/screen/HID/reminders, storage and memory index, safety Layer 2 |
| `test_e2e.py` | PC unit tests plus full hardware E2E suite (`--unit-only` runs PC checks without a board) |
| `test_flow_offline.py` | Hardware-free flow suite: real `pc_bridge` wired to `sim_uno` through a firmware-equivalent serial loop |
| `Brewfile`, `requirements.txt`, `setup_macos.sh`, `setup_linux.sh` | macOS and Linux dev setup |
| `uno_memory.example.json` | Generic example PC memory JSON (never commit the live `uno_memory.json`; it is gitignored) |

---

## Quickstart

### macOS (Homebrew)

```bash
./setup_macos.sh        # brew bundle + .venv deps + arduino:avr core + compile check
cp uno_memory.example.json uno_memory.json

# Retrain and export the shipped config (optional; weights are already in tree)
.venv/bin/python train_export.py --config w48_l2_d32_ff256_q3p2 \
    --dataset dataset.txt --epochs 400 --qat-epochs 1600 --qat-lr 6e-4

arduino-cli compile --fqbn arduino:avr:uno uno_llm
arduino-cli upload -p /dev/cu.usbmodem1101 --fqbn arduino:avr:uno uno_llm

.venv/bin/python test_e2e.py --unit-only
.venv/bin/python test_flow_offline.py  # hardware-free full flow simulation
.venv/bin/python test_e2e.py           # serial port auto-detected
.venv/bin/python pc_bridge.py
```

### Linux (Debian/Ubuntu, Arch, Fedora, openSUSE)

```bash
./setup_linux.sh        # .venv + requirements + arduino:avr core + compile check
cp uno_memory.example.json uno_memory.json

# Optional desktop helpers for full tethered features (examples):
#   Debian/Ubuntu: sudo apt-get install -y tesseract-ocr xdotool scrot grim libnotify-bin
#   Arch:          sudo pacman -S tesseract xdotool scrot grim libnotify
#   Fedora:        sudo dnf install -y tesseract xdotool scrot grim libnotify
#   openSUSE:      sudo zypper install tesseract-ocr xdotool scrot grim libnotify-tools

arduino-cli compile --fqbn arduino:avr:uno uno_llm
arduino-cli upload -p /dev/ttyACM0 --fqbn arduino:avr:uno uno_llm   # or /dev/ttyUSB0

.venv/bin/python test_e2e.py --unit-only
.venv/bin/python test_flow_offline.py
.venv/bin/python test_e2e.py --port /dev/ttyACM0
.venv/bin/python pc_bridge.py --port /dev/ttyACM0
```

If `arduino-cli` or Python venv support is missing, install them first (for
example `sudo apt-get install python3 python3-venv python3-pip` and the
[`arduino-cli` install instructions](https://arduino.github.io/arduino-cli/)).
On Linux add your user to the serial group if opening `/dev/ttyACM*` fails:
`sudo usermod -aG dialout $USER`, then log out/in.

`gen_vocab.py` regenerates `uno_llm/vocab.h` from its single vocabulary list;
`train_export.py` and `sim_uno.py` both parse that header, so vocabulary changes
stay in sync across training, simulation and firmware. The bridge prints
`UnoLM v4.0 bridge ready ...` on startup and uses `UnoLM/4.0` as its HTTP
User-Agent. `uno_memory.json` is local runtime state (facts + learned words) and
is gitignored; do not stage it.

**macOS notes:** the Uno appears as `/dev/cu.usbmodem*` or `/dev/cu.usbserial*`
(auto-detected; pass `--port` or set `UNO_PORT`). `/dev/tty.*` is mapped to its
`/dev/cu.*` twin. Screen vision uses `screencapture` + `tesseract`; HID uses
`cliclick`; window titles use `osascript`/`lsappinfo`; reminders use
`terminal-notifier`/`osascript`; vitals use `top`/`vm_stat`/`sysctl`/`pmset`;
tasks resolve native commands/apps (`open -a <app>`, `df`, `vm_stat`,
`sw_vers`, `ifconfig`, `brew upgrade`, …). Screen Recording, Accessibility and
Automation permissions are required for those features; without them the bridge
degrades gracefully (`screen active`, frontmost app name).

**Linux notes:** the Uno is auto-detected from `/dev/ttyACM*` / `/dev/ttyUSB*`
(override with `--port` or `UNO_PORT`; `ttyACM`/`ttyUSB` devices score above
motherboard `ttyS*` ports). Screen vision uses `grim` (Wayland), `spectacle`,
or `scrot` + `tesseract`; window titles use `kdotool`/`xprop`/`xdotool`/
`qdbus`/`gdbus`; HID uses `xdotool` on X11 or `ydotool` on Wayland/X11 (Wayland
sessions prefer `ydotool` when installed); reminders use
`notify-send`/`zenity`/`kdialog`; vitals come from `/proc` and
`/sys/class/power_supply`; tasks use `df -h`, `free -h`, `ip addr`, `uname -a`
and detect the installed package manager for update/install (`pacman`,
`apt-get`, `dnf`, `zypper`, `apk`). `sudo` package commands always require
confirmation. Without optional desktop tools the bridge still handles chat,
offline QA, memory, web search/definitions, clock/date/age, and disk/memory
tasks.

**Bridge local commands:** `/help`, `/compact`, `/save`, `/facts`, `/words`,
`/forget <key>` (also clears a matching Uno EEPROM record, including
EEPROM-only facts not in the PC index), `/mood`, `/see_screen`, `/task <goal>`,
`/hid <action>`, plus `clear`/`exit`.

---

## Benchmarks and Verification

Measured during development (macOS host for training, real Arduino Uno R3 for
hardware tests):

| Metric | Result |
| :--- | :--- |
| Compiled firmware flash | **32,116 bytes (99%; 140 bytes free)** |
| Compiled firmware SRAM | **1,610 bytes (78%; 438 bytes free)** |
| Trainable parameters | **49,920** (`w48_l2_d32_ff256_q3p2`, 344-token vocabulary) |
| Exported header size | 73,918 bytes |
| Training set | 1,580 rows (682 context, 462 offline QA, 421 search, 8 offline fallback, 7 refusal); 0 skipped, 0 UNK answers, 0 exact duplicates (one token-level collision group: 8 `i am <oov>` emotion rows) |
| Float-phase exact (PyTorch) | 1573/1581 = 99.5% (on the 1581-row set used for the float/QAT base run) |
| Pre-QAT PTQ exact | 545/1581 = 34.5% |
| QAT exact (PyTorch, full 1580-row dataset) | **1522/1580 = 96.33% (context 679/682, offline QA 411/462, search 418/421, fallback 8/8, refusal 6/7)** |
| Integer simulator exact (`sim_uno.py`, full 1580-row dataset) | **1521/1580 = 96.27% (context 679/682, offline QA 411/462, search 417/421, fallback 8/8, refusal 6/7)** |
| Held-out 10% split (separate model, 158 unseen rows / 1423 train rows) | **99/158 = 62.7%** exact (context 61/68, offline QA 4/46, search 33/42, fallback 1/1, refusal 0/1); training split 1140/1423 = 80.1% (context 577/614, offline QA 212/416, search 341/379, fallback 4/7, refusal 6/7) |
| Hardware E2E (`test_e2e.py`) | **50/50 passed on a real Uno R3** (39 PC unit checks incl. simulated Linux/macOS checks + 11 hardware tests) |
| Hardware-free flow suite (`test_flow_offline.py`) | **62/62 passed** |
| Hardware-vs-simulator parity (real Uno vs `sim_uno.py`) | **20/20 answers matched** |
| On-device answer latency (Uno) | ~0.19–0.24 s per forward step (prefill + decode), e.g. `"hello"` 3.5 s, `"what is the speed of light?"` 5.2 s; live web round-trip (search + answer) ~7–9 s |

### Local validation (macOS host + real Uno R3, 2026-12-28)

- `test_e2e.py --unit-only`: **39/39** (includes simulated Linux/macOS command, HID, screen, serial, vitals, Wayland, and new web-extraction/canonicalization checks).
- `test_flow_offline.py`: **62/62** hardware-free conversational flows, including broad web contexts (any-name `who is`, `who wrote/painted/invented`, `where/when born`, built dates, population, capital, measurements, definitions, weather, role/officeholder, no-data fallback), slot fallback for a person-keyed EEPROM fact recalled by a `who is…` question, and `/forget` of an EEPROM-only record.
- `test_e2e.py` on the board: **50/50** (unit checks + 11 hardware tests: safety, offline QA, live Wikipedia/DDG search for the current pope, live clock slot, EEPROM memory save/recall/forget/no-data, timeout fallback, unsafe CTX refusal). Follow-up live checks on the board verified that a saved person-keyed EEPROM fact recalled by a `who is…` question answers from the saved fact (`president.`) instead of leaking a literal `<name>`, that a temporary person-keyed fact substituted correctly and `/forget` cleared it, and that EEPROM-only `/forget` plus live web lookup still work.
- Live 20-question web smoke through `sim_uno` + real `pc_bridge` search on this host: `who is albert einstein?`, `who wrote hamlet?`, `who invented the telephone?`, `who painted the mona lisa?`, `who is the prime minister of canada?` (Mark Carney), `who is the king of england?`, `who is the president of france?`, `who is the current pope?` (Pope Leo XIV), `where/when was albert einstein born?`, `when was the eiffel tower built?`, `what is the population of france?`, `what is the capital of canada?`, `how tall is mount everest?`, `how old is the earth?`, `what is the tallest mountain?`, `what is the weather in tokyo?`, `what is a black hole?`, `how do i cook rice?` and an unresolvable lookup (`no data.` fallback) all returned grounded answers. Live search still depends on remote providers being reachable (DuckDuckGo/Wikipedia occasionally rate-limit with HTTP 429).
- Hardware-vs-simulator parity: **20/20** offline answers matched `sim_uno.py` on the real Uno (re-run after the slot-substitution fix).
- `pc_bridge.py --ask` one-shot CLI works with the auto-detected macOS serial port (`/dev/cu.usbmodem*`).
- Linux compatibility is covered by the simulated platform unit checks and code audit above; no physical Linux host/container was available in this workspace for an end-to-end board run.

### Vocabulary scaling study (512 / 768 / 1024 tokens — not adopted)

After the 344-token build, nested curated vocabularies of 512, 768 and 1024
tokens were evaluated (keeping all 344 base tokens and adding common English
words, names/places, question phrasing, technical terms and health words). On a
150-question probe (836 alphabetic tokens, 277 unique), token UNK dropped
steadily:

| Vocabulary | 344 | 512 | 768 | 1024 |
| :--- | ---: | ---: | ---: | ---: |
| Probe UNK tokens | 190/836 (22.7%) | 114/836 (13.6%) | 74/836 (8.9%) | 51/836 (6.1%) |
| Unique OOV probe words | 148 | 95 | 62 | 40 |

At 512 tokens the legacy 1,580-row dataset has no real-word OOV left (the
remaining out-of-vocabulary tokens are intentional placeholders such as
`zyxw`/`qwer` plus ordinal fragments). Every larger-vocabulary config keeps the
same on-chip architecture (2 layers, 3-bit linear weights and token embeddings,
2-bit codebook positions, bias-free, `seq_len=48`); only `d_model`/`d_ff` trade
against flash.

Each config was trained on the same 1,580-row dataset with the fixed
1,423-train / 157-val split (300 float + 1,000 QAT epochs). The table reports
hardware-faithful integer-simulator held-out exact, train-split fit, and
compiled flash/SRAM:

| Vocabulary | Best flash-feasible config | Held-out sim exact | Train fit (1,423 rows) | Flash used (free) | SRAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 344 (release config) | d32 / ff256 | 102/157 (65.0%) | 1,290/1,423 (90.7%) | 32,086 B (170 B) | 1,610 B |
| 512 | d32 / ff192 | 93/157 (59.2%) | 1,083/1,423 (76.1%) | 31,732 B (524 B) | 1,610 B |
| 512 | d24 / ff320 | 91/157 (57.9%) | 1,073/1,423 (75.4%) | 31,794 B (462 B) | 1,594 B |
| 768 | d32 / ff96 | 92/157 (58.6%) | 1,063/1,423 (74.7%) | 31,390 B (866 B) | 1,610 B |
| 768 | d32 / ff104 | 83/157 (52.9%) | 1,055/1,423 (74.1%) | 31,782 B (474 B) | 1,610 B |
| 1024 | d24 / ff128 | 77/157 (49.0%) | 887/1,423 (62.3%) | 31,894 B (362 B) | 1,594 B |

Other screened builds landed lower still: 512 d24/ff256 84/157; 768 d24/ff224
83/157 and d24/ff192 82/157; 1024 d16/ff320 69/157. `d_model=32` gave the best
accuracy at each vocabulary size (at 768, d24/ff224 scored 83/157 vs 92/157 for
d32/ff96), and no practical d32/1024 build fits in flash. The shipped 344
release model was then retrained on all 1,580 rows (see the main benchmark
table above).

Training the added words on extended datasets (1,784 train rows for 512, 2,299
for 768, 2,929 for 1,024; scored on the legacy 157-row slice plus new held-out
rows) did not close the gap:

- 512 d32/ff192: 98/157 legacy val (25/34 new val; 123/191 combined), legacy
  train fit 1,176/1,423 (82.6%), 49/56 hardware-free flow tests.
- A 512 d32/ff192 full-data fit (1,975 rows, 400 float + 1,600 QAT epochs)
  plateaued at 1,577/1,975 (79.8%, integer simulator) and 45/56 flow tests,
  versus 1,521/1,580 (96.27%) and 56/56 on the same flow suite for the
  344-token release.
- 768 d32/ff96: 82/157 legacy val (120/241 combined), legacy train fit
  946/1,423 (66.5%).
- 1024 d24/ff128: 72/157 legacy val (143/308 combined), legacy train fit
  776/1,423 (54.5%).

The extra vocabulary reduced UNK sharply, but under the fixed 32 KB / 2 KB
budget every larger vocabulary traded away offline-QA recall and overall
accuracy. **The 344-token build is therefore kept as the release**; the studied
configs remain in `train_export.py` for reproduction.

### Honest limitations

- **Small vocabulary & small model.** 344 tokens (318 words) and 49.9K parameters
  mean open-ended reasoning and free-form language are severely limited. Many
  user prompts containing out-of-vocabulary words collapse to `<unk>` unless the
  word is handled as a slot (definitions or tool arguments). The model was
  trained on a curated 1,580-row dataset; scores on that dataset are training-set
  fit, not open-domain accuracy. The separate 10% held-out run above is the
  realistic generalization number (context/search intents generalize well because
  the dataset contains placeholder templates; offline QA is largely
  memorization-bound, and 8 `i am <oov-emotion>` rows collide on the same token
  pattern under the 344-token vocabulary). A 512/768/1024-token scaling study
  (see above) cut UNK sharply but lost 6–16 held-out points on the fixed split
  and much of the offline-QA training fit under the 32 KB flash limit, so the
  344-token build was kept.
- **QAT vs integer tie sensitivity.** PyTorch QAT mirrors quantization but uses
  floating-point RMSNorm/rounding, while the Uno uses fixed-point integer math.
  They land close (1522 vs 1521 exact of 1,580 rows) but near-tied logits can
  flip a token on individual rows; `sim_uno.py` is the bit-exact integer
  reference and the integer exact score above is the hardware-faithful metric.
- **PC-assisted parts need the bridge.** Search, weather, definitions, screen
  cues, PC tasks, HID, reminders and the PC memory index require `pc_bridge.py`;
  without it the Uno only answers from its own weights/EEPROM. Search/weather
  also need internet and depend on the remote providers' rate limits.
- **Tight resources.** Firmware uses nearly all flash (140 bytes free) and most
  SRAM (438 bytes free); the stack headroom is small. Adding features or
  vocabulary requires freeing flash/SRAM.
- **RTC/clock:** the Uno has no clock; time/date/age come from PC tuples.
- **Not a safety-certified system.** The two-layer filter and command allowlist
  are best-effort; review commands before approving interactive prompts.
