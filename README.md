# UnoLM — 31.1K-Parameter 4-Bit Transformer on an Arduino Uno R3

**UnoLM** is a bare-metal, 4-bit quantized, 2-layer Transformer language model running **100% on-chip** on an **Arduino Uno Rev 3 (ATmega328P — 16 MHz, 32 KB Flash, 2 KB SRAM)** with zero external inference offload.

Every token is predicted directly on the 8-bit microcontroller using fixed-point integer arithmetic, nibble-packed 4-bit weights and embeddings in `PROGMEM`, and a shared K/V cache inside 2 KB of SRAM.

> **Heads up:** This is an experiment, so not everything works 100% of the time. The Uno is just a 16 MHz 8-bit chip with 32 KB of flash and 2 KB of SRAM, so squeezing a transformer onto it is rough, and honestly it's a miracle it runs at all. Expect weird answers, rough edges, and some tethered features failing if the right tool or web access isn't there.

> **About the LED:** The onboard LED on pin 13 is meant to blink. It's just a heartbeat tied to the emotion engine's energy level, not an error. It blinks faster when energy is high and slows down as it gets sleepy.

---

## What UnoLM Can Do

**Legend:**
- **Untethered:** Runs entirely on the Uno with only power + serial I/O; no PC bridge required.
- **Tethered:** Requires the Uno connected to a PC running `pc_bridge.py`. Some tethered features also need an internet connection; those are noted in the feature lists below.

### Standalone On-Chip Capabilities (No PC Required)
- **Offline Factual & Science Q&A:** Answers core math, physics, astronomy, and general knowledge questions directly from its 4-bit on-chip weights.
- **On-Chip Input Normalization & Word-Boundary Routing:** Collapses apostrophes (`today's` -> `todays`, `what's` -> `whats`), expands contractions, strips redundant query prefixes, and applies word-boundary routing (`date`, `time` vs. `times`, `open`/`launch` -> `[pc_task:]`, and `who`/`where`/`when`/`capital` -> `[search:]`) directly on the ATmega328P.
- **On-Chip Subject-vs-Predicate Extraction & Relevance Guard:** Parses `<subject> is/was <predicate>` context tuples directly on-chip—extracting subjects when the query term is echoed or predicates otherwise—while rejecting role-echoing definitions on `current ...` queries and zero-overlap snippets.
- **On-Chip Unknown-Word Detection, Stemming & Learned-Word Recall:** Detects out-of-vocabulary words on-chip, stems regular plurals, normalizes unknown-word questions into a standard definition prompt, emits `[define: <word>]` when uncached, and recalls learned definitions from EEPROM (`@word` records).
- **12-Slot Persistent Internal EEPROM Memory:** Stores and recalls up to 12 fixed-slot `key:value` records directly inside the ATmega328P's non-volatile EEPROM using wear-leveled updates. Untethered conversation facts such as "my favorite color is green", "remember that ...", and "i like ..." as well as learned words are captured and recalled entirely on-chip. The optional PC bridge can also upsert synced records via `MEM:<key>:<value>` without wiping untethered facts.
- **4-Axis On-Chip Emotion Engine:** Tracks and updates mood states across conversational turns, including idle decay and local mood boosts from user text and answered questions. *(The optional PC bridge can send extra `MOOD:+` boosts while tethered.)*
- **Conversational Replies & Jokes:** Handles everyday greetings (`hi`, `hello`, `hey`, `howdy`, `greetings`, `hi there`, `hello friend`), identity questions (`who are you`, `what is your name`, `who are you really`, `what are you made of`, `tell me about yourself`), mood-aware `how are you` replies (`how are you`, `hows it going`, `how are you feeling`, `how is your day going`, `what is your mood`), jokes (4 variants), a `help` capability summary (3 variants), and friendly `unsure.`/`not sure.`/`i haven't learned that yet.` fallbacks when the model generates nothing — all answered natively on-chip from `PROGMEM` string banks without model inference.
- **Two-Layer Safety — Layer 1:** On-chip trained refusal weights, `PROGMEM` gating, and a compact leetspeak/deobfuscation scanner run both tethered and untethered.
- **Offline Tool Awareness:** Recognizes when a request requires live web access and reports that it is offline/untethered when no PC bridge supplies context.

### Chip-Initiated Live Knowledge & Disambiguated Search (Tethered)
*The Uno decides on-chip when to issue a tool request; the PC bridge executes it and returns a context tuple.*
- **Autonomous Tool Routing:** Decides on-chip when to emit search or definition tool requests; the PC bridge performs the lookup and the Uno synthesizes the final response from returned context tuples.
- **Disambiguated City/State & International Town Lookups:** Resolves same-name cities and towns across both city-region and region-city query formats.
- **Live Local Weather:** Retrieves real-time temperature and weather conditions for specific cities, states, and countries.
- **On-Demand Web Lookup & Topic Sentences:** Searches arbitrary user-requested topics and composes factual sentences from live summaries. The PC bridge now canonicalizes question types (`capital of X`, `weather in X`, `who is X`, `where is X`, `when`, `how many`, `define`, `price of X`) and extracts targeted answers from DuckDuckGo/Wikipedia results, with off-topic rejection so irrelevant snippets are not sent to the Uno.
- **Chip-Initiated Unknown-Word Definitions & Live Summaries:** Responds to chip-issued `[define: <word>]` and `[search: ...]` requests using Simple English & English Wikipedia REST/MediaWiki lead-sentence lookup with DuckDuckGo fallback (plus optional private `GEMINI_API_KEY` env-var support). The PC bridge now extracts fuller definitions (~200 chars) into the Uno's expanded 200-char slot buffer, caching learned words in `uno_memory.json` and syncing them to Uno EEPROM.
- **Live Date, Year & Exact Day-Age Calculation:** Tracks the current date, year, and exact elapsed days since the model's creation date. *(The Uno has no RTC; the bridge supplies clock/age context from the PC clock.)*

**Internet needed for:** search and definition lookups, disambiguated city/state and town lookups, live weather, and web lookup. Live date/year/age only needs the PC clock, so it works without internet.

### Screen Vision & OS Automation (Tethered)
*Requires `pc_bridge.py` plus optional Linux desktop tools (`scrot`/`grim`/`spectacle`, `tesseract`, `Pillow`, `xprop`/`xdotool`/`ydotool`, `notify-send`). These local features do not need internet.*
- **Screen Window & Color Recognition:** Inspects the active screen to identify open windows and dominant or accent colors.
- **Detached Desktop App Launching & System Tasks:** Launches GUI applications as independent background processes and runs allowlisted system diagnostics and screenshots.
- **HID / Keyboard & Mouse Control:** Chip-issued `[hid:]` actions are executed by the PC bridge through `xdotool` or `ydotool`.

### Two-Layer Safety Architecture
- **Layer 1 (On-Chip, Tethered & Untethered):** Trained refusal weights, `PROGMEM` safety gating, and the compact on-chip leetspeak scanner run directly on the ATmega328P.
- **Layer 2 (Tethered):** Host-side NFKC/leetspeak deobfuscation filter on prompts, generated queries, and web snippets; strict SafeSearch enforcement for web searches (needs internet); and command allowlists for PC tasks (local). *(Without the bridge, no web searches or PC tasks are executed by the host.)*

---

## Hardware & Model Specifications

| Metric | Value | Hardware Limit |
| :--- | :--- | :--- |
| **Microcontroller** | ATmega328P (8-bit AVR, 16 MHz) | Arduino Uno Rev 3 |
| **Compiled Flash** | **31,848 bytes** (98%) | 32,256 bytes max |
| **Compiled SRAM** | **1,640 bytes** (80%) | 2,048 bytes max |
| **Parameters** | **31,152 parameters** (`w48_l2_d32_ff112`) | 4-bit weights, embeddings & row scales |
| **Architecture** | 2 layers, `D_MODEL=32`, 8 heads (`hd=4`), `FF=112`, `SEQ_LEN=48` | Shared K/V cache, folded RMSNorm |
| **Vocabulary** | **320 tokens** (`uint16_t` IDs + 200-byte dynamic slot buffer `<slot>`) | 5-bit packed `PROGMEM` bitstream |
| **QAT Accuracy** | **96.6%+ exact match** (805 unique rows) | PyTorch Quantization-Aware Training |

**Balanced longer-answer training data** is pre-staged in `dataset.txt` (805 rows across greetings, identity, mood, jokes, knowledge, help/capabilities, and fallback categories). Retrain with `train_export.py` when you want the model weights to reflect these additions.

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install torch pyserial duckduckgo-search
.venv/bin/python train_export.py --config w48_l2_d32_ff112 --epochs 800 --qat-epochs 600 --qat-lr 3e-4
arduino-cli compile --fqbn arduino:avr:uno uno_llm
arduino-cli upload -p /dev/ttyACM0 --fqbn arduino:avr:uno uno_llm
cp uno_memory.example.json uno_memory.json
.venv/bin/python test_e2e.py --port /dev/ttyACM0 --no-reset-delay
.venv/bin/python pc_bridge.py --port /dev/ttyACM0
```

*(In the interactive REPL, type `clear` or `cls` to clear the terminal locally, or `exit` / `quit` to exit. Type `/help` to list available PC bridge commands.)*
(note: torch is only required for training the model)
