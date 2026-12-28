# UnoLM v4.0 — a 49,152-Parameter 3-Bit Experimental Embedded Assistant on an Arduino Uno R3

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
> It is a 49K-parameter, 320-token-vocabulary model squeezed into 32 KB of
> flash: coherent for what it was trained on, able to route tools, ground
> answers in raw slots, and hold simple EEPROM-backed facts, but not a
> general-purpose chatbot. See [Honest limitations](#honest-limitations).

---

## What's in v4.0

- **New model build:** 49,152-parameter `w48_l2_d32_ff256_q3` — 2 layers, `d_model=32`, 8 heads, `d_ff=256`, `seq_len=48`, 320-token vocabulary, 3-bit linear weights/token embeddings/position embeddings, bias-free, int8 activations/KV cache. This replaces the earlier v3 31K-parameter 4-bit build.
- **On-chip greedy decoding:** pure argmax decoding with no sampling/repetition-penalty mismatch between training, simulator and Uno firmware.
- **Slot-based grounding and tools:** model-generated `[search:]`, `[pc_task:]`, `[hid:]`, `[see_screen]`, `[define:]` and `[mem:]`; PC returns raw tuples (`web …`, `fact …`, `did …`, `no data.`) and the Uno interprets them and words the answer. `<name>`, `<value>` and `<word>` slots substitute raw text on-chip.
- **Memory ownership stays on-chip:** Uno captures/recalls 12-slot EEPROM facts, requests PC memory candidates when needed, judges which record applies, and falls back to `no data.` (“i do not remember that.”) when nothing matches. `/forget` deletes PC records and sends `!mdel:<key>` to the Uno.
- **Physical/OS tools:** live Wikipedia/DuckDuckGo/Open-Meteo search, screen cues, PC tasks/reminders, and HID actions with allowlists, confirmation gates and on-chip + PC safety layers.
- **Cross-platform bridge:** macOS support (screencapture, cliclick, osascript/lsappinfo, terminal-notifier, vm_stat/pmset, brew) and Linux support (grim/spectacle/scrot, xdotool/ydotool, kdotool/xprop/qdbus/gdbus, notify-send/zenity/kdialog, /proc+/sys vitals, pacman/apt-get/dnf/zypper/apk), with Wayland-aware screen/HID selection.
- **Curated 870-row dataset and honest tests:** `test_e2e.py` (unit + real hardware), `test_flow_offline.py` (hardware-free flow), `sim_uno.py` bit-exact simulator; 29/29 unit checks, 32/32 offline flows, 40/40 real Uno checks, 25/25 hardware-vs-simulator parity.
- **Removed legacy baggage:** old emotion engine/string-bank shortcuts and the stale `pc_bridge.py.bak`/`checkpoints_word.pt` artifacts (which contained local temp paths) are gone.

---

## Architecture

| Item | Value |
| :--- | :--- |
| Release | **UnoLM v4.0** (experimental embedded assistant; not production-ready) |
| Target | Arduino Uno R3, ATmega328P @ 16 MHz (32,256 B usable flash, 2,048 B SRAM) |
| Config | `w48_l2_d32_ff256_q3` |
| Layers / width / heads | 2 layers, `d_model = 32`, 8 heads, `head_dim = 4`, `kv_dim = 4` |
| Feed-forward / context | `d_ff = 256`, `seq_len = 48` |
| Vocabulary | 320 tokens: 13 specials (incl. slot tokens `<name>`, `<word>`, `<value>`), digits, punctuation, 294 words |
| Quantization | 3-bit linear weights, 3-bit token embeddings, 3-bit position embeddings; per-row power-of-two scales; bias-free; int8 activations and K/V cache |
| Parameters | **49,152** trainable parameters |
| Packed arrays | 14,016 B linear weights + 4,416 B embeddings + 160 B embedding scales + 360 B row scales = **19,016 B** (0 B biases) |
| Decoding | Pure greedy argmax, matching training/simulator |
| Flash / SRAM | **31,994 bytes (99%; 262 bytes free) / 1,620 bytes (79%; 428 bytes free)** |

`72,955`-byte `PROGMEM` header exported by `train_export.py`; the firmware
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
  space and arithmetic answers (320-token vocabulary; see limitations).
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
  `web capital japan : tokyo` or `web weather london : 12 degrees celsius …`.
- **Unknown-word definitions** — for definition-style questions
  (`what is/are/does`, `define`, `explain`, `tell me about`, ≤5 words) containing
  an out-of-vocabulary word, the Uno emits `[define: <word>]`; the PC returns a
  simple-English Wikipedia/DuckDuckGo predicate phrase as
  `web what is <word> : <phrase>`. For other questions the unknown word is kept
  as a `<word>` slot in tool tags (e.g. `[search: weather <word>]`).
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
| `uno_llm/model_weights.h` | Exported 49,152-parameter 3-bit weights/embeddings/scales in `PROGMEM` |
| `uno_llm/model_meta.json` | Config, exponents, parameter count, metrics for the exported model |
| `uno_llm/vocab.h` | Generated canonical 320-token vocabulary (raw strings + packed 5-bit stream + specials) |
| `gen_vocab.py` | Generator for `uno_llm/vocab.h` |
| `train_export.py` | PyTorch float training + QAT + integer-mirror evaluation + header export |
| `sim_uno.py` | Bit-exact Python integer simulator for the firmware inference path |
| `dataset.txt` | Curated 870-row training set (offline Q&A, context-grounded replies, search/tool intents, refusals) |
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
.venv/bin/python train_export.py --config w48_l2_d32_ff256_q3 \
    --dataset dataset.txt --epochs 500 --qat-epochs 2000 --qat-lr 6e-4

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
`/forget <key>`, `/mood`, `/see_screen`, `/task <goal>`, `/hid <action>`,
plus `clear`/`exit`.

---

## Benchmarks and Verification

Measured during development (macOS host for training, real Arduino Uno R3 for
hardware tests):

| Metric | Result |
| :--- | :--- |
| Compiled firmware flash | **31,994 bytes (99%; 262 bytes free)** |
| Compiled firmware SRAM | **1,620 bytes (79%; 428 bytes free)** |
| Trainable parameters | **49,152** |
| Exported header size | 72,955 |
| Training set | 870 rows (462 offline QA/tool-intent, 324 context, 68 search, 8 offline fallback, 8 refusal); 0 skipped, 0 UNK answers, 0 conflicts |
| Float-phase exact (PyTorch) | 859/870 = 98.7% |
| Pre-QAT PTQ exact | 151/870 = 17.4% |
| QAT exact (PyTorch, full dataset) | **816/870 = 93.8% (context 319/324, offline QA 418/462, search 63/68, fallback 8/8, refusal 8/8)** |
| Integer simulator exact (`sim_uno.py`, full dataset) | **809/870 = 93.0% (context 319/324, offline QA 411/462, search 63/68, fallback 8/8, refusal 8/8)** |
| Held-out 10% split (separate model, 87 unseen rows) | 35/87 = 40.2% exact (context 27/32, offline QA 3/46, search 3/7, fallback 1/1, refusal 1/1); training split was 744/783 = 95.0% |
| Hardware E2E (`test_e2e.py`) | 40/40 passed on a real Uno R3 (29 PC unit checks incl. simulated Linux/macOS checks + 11 hardware tests) |
| Hardware-free flow suite (`test_flow_offline.py`) | 32/32 passed |
| Hardware-vs-simulator parity (real Uno vs `sim_uno.py`) | 25/25 answers matched |
| On-device answer latency (Uno) | ~0.19–0.22 s per forward step (prefill + decode), e.g. `"hello"` 3.40 s, `"what is 6 times 7?"` 2.60 s, `"what is the speed of light?"` 5.39 s |

### Local validation (macOS host + real Uno R3, 2026-12-28)

- `test_e2e.py --unit-only`: **29/29** (includes simulated Linux/macOS command, HID, screen, serial, vitals and Wayland checks).
- `test_flow_offline.py`: **32/32** hardware-free conversational flows.
- `test_e2e.py` on the board: **40/40** (unit checks + 11 hardware tests: safety, offline QA, live Wikipedia search, live clock slot, EEPROM memory save/recall/forget/no-data, timeout fallback, unsafe CTX refusal).
- Real-host smoke test through `pc_bridge.py` on the Mac: offline chat/QA, memory save/recall/forget, missing-memory fallback, clock/date/age/vitals, Wikipedia-backed current pope, Open-Meteo weather, online definition (`photosynthesis`), real screen capture cue, and safe tasks (`df -h`, `vm_stat`, `screencapture`) all worked. One live-news query returned the graceful no-data fallback because DuckDuckGo was rate-limiting this host (HTTP 429); live search therefore depends on the remote providers being reachable.
- Hardware-vs-simulator parity: **25/25** answers matched `sim_uno.py`.
- `pc_bridge.py --ask` one-shot CLI works with the auto-detected macOS serial port (`/dev/cu.usbmodem*`).
- Linux compatibility is covered by the simulated platform unit checks and code audit above; no physical Linux host/container was available in this workspace for an end-to-end board run.

### Honest limitations

- **Small vocabulary & small model.** 320 tokens (294 words) and 49K parameters
  mean open-ended reasoning and free-form language are severely limited. Many
  user prompts containing out-of-vocabulary words collapse to `<unk>` unless the
  word is handled as a slot (definitions or tool arguments). The model was
  trained on a curated 870-row dataset; scores on that dataset are training-set
  fit, not open-domain accuracy. The separate 10% held-out run above is the
  realistic generalization number.
- **QAT vs integer tie sensitivity.** PyTorch QAT mirrors quantization but uses
  floating-point RMSNorm/rounding, while the Uno uses fixed-point integer math.
  They agreed on most rows, but near-tied logits can flip a token; `sim_uno.py`
  is the bit-exact integer reference and the integer exact score above is the
  hardware-faithful metric.
- **PC-assisted parts need the bridge.** Search, weather, definitions, screen
  cues, PC tasks, HID, reminders and the PC memory index require `pc_bridge.py`;
  without it the Uno only answers from its own weights/EEPROM. Search/weather
  also need internet.
- **Tight resources.** Firmware uses nearly all flash and most SRAM; the stack
  headroom is small (~400 B). Adding features requires freeing flash/SRAM.
- **RTC/clock:** the Uno has no clock; time/date/age come from PC tuples.
- **Not a safety-certified system.** The two-layer filter and command allowlist
  are best-effort; review commands before approving interactive prompts.
