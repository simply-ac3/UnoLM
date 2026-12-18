# UnoLM — 33.2K-Parameter 4-Bit Transformer on an Arduino Uno R3

**UnoLM** is a bare-metal, 4-bit quantized, 2-layer Transformer language model running **100% on-chip** on an **Arduino Uno Rev 3 (ATmega328P — 16 MHz, 32 KB Flash, 2 KB SRAM)** with zero external inference offload.

Every token is predicted directly on the 8-bit microcontroller using fixed-point integer arithmetic, nibble-packed 4-bit weights and embeddings in `PROGMEM`, and a shared K/V cache inside 2 KB of SRAM.

> **Heads up:** This is an experiment, so not everything works 100% of the time. The Uno is just a 16 MHz 8-bit chip with 32 KB of flash and 2 KB of SRAM, so squeezing a transformer onto it is rough, and honestly it's a miracle it runs at all. Expect weird answers, rough edges, and some tethered features failing if the right tool or web access isn't there.

> **About the LED:** The onboard LED on pin 13 is meant to blink. It's just a heartbeat tied to the emotion engine's energy level, not an error. It blinks faster when energy is high and slows down as it gets sleepy.

---

## What UnoLM Can Do

**Legend:**
- **Untethered:** Runs entirely on the Uno with only power + serial I/O; no PC bridge required.
- **Tethered (offline OK):** Requires the Uno connected to a PC running `pc_bridge.py`, but no internet connection.
- **Tethered + online:** Requires `pc_bridge.py` on a PC **and** an internet connection.

### Standalone On-Chip Capabilities (No PC Required)
- **Offline Factual & Science Q&A:** Answers core math, physics, astronomy, and general knowledge questions directly from its 4-bit on-chip weights.
- **Context-Clue Unknown-Word Deduction:** Detects out-of-vocabulary words on-chip, infers their category from surrounding sentence clues, and reuses them dynamically in replies.
- **Persistent Internal EEPROM Memory:** Stores and recalls user facts and mood state directly inside the ATmega328P's non-volatile EEPROM. *(Saving new facts conversationally is tethered, offline OK: the PC bridge captures them and syncs them to EEPROM via `MEM:`.)*
- **4-Axis On-Chip Emotion Engine:** Tracks and updates mood states across conversational turns. *(Idle decay and mood boosts from user text work untethered; the automatic positive `MOOD:+` boost after each answered question is tethered, offline OK.)*
- **Conversational Replies & Jokes:** Handles everyday greetings, follow-ups, creative sentence generation, and jokes natively on-chip.
- **Two-Layer Safety — Layer 1:** On-chip trained refusal weights and `PROGMEM` safety gating work both tethered and untethered.
- **Offline Tool Awareness:** Recognizes when a request requires live web access and reports that it is offline/untethered when no PC bridge supplies context.

### Chip-Initiated Live Knowledge & Disambiguated Search
*The Uno decides on-chip when to issue a tool request; the PC bridge executes it and returns a context tuple.*
- **Autonomous Tool Routing (Tethered + online for web tools):** Decides on-chip when to emit search or definition tool requests; the PC bridge performs the lookup and the Uno synthesizes the final response from returned context tuples. Search/definition lookups need a PC with internet access.
- **Disambiguated City/State & International Town Lookups (Tethered + online):** Resolves same-name cities and towns across both city-region and region-city query formats.
- **Live Local Weather (Tethered + online):** Retrieves real-time temperature and weather conditions for specific cities, states, and countries.
- **On-Demand Web Lookup & Topic Sentences (Tethered + online):** Searches arbitrary user-requested topics and composes factual sentences from live summaries.
- **Live Date, Year & Exact Day-Age Calculation (Tethered, offline OK):** Tracks the current date, year, and exact elapsed days since the model's creation date. *(The Uno has no RTC; the bridge supplies clock/age context from the PC clock, so no internet is needed.)*

### Screen Vision & OS Automation (Tethered, offline OK)
*Requires `pc_bridge.py` plus optional Linux desktop tools (`scrot`/`grim`/`spectacle`, `tesseract`, `Pillow`, `xprop`/`xdotool`/`ydotool`, `notify-send`). No internet connection is needed for these local features.*
- **Screen Window & Color Recognition:** Inspects the active screen to identify open windows and dominant or accent colors.
- **Detached Desktop App Launching & System Tasks:** Launches GUI applications as independent background processes and runs allowlisted system diagnostics and screenshots.
- **HID / Keyboard & Mouse Control:** Chip-issued `[hid:]` actions are executed by the PC bridge through `xdotool` or `ydotool`.

### Two-Layer Safety Architecture
- **Layer 1 (On-Chip, Tethered & Untethered):** Trained refusal weights and `PROGMEM` safety gating run directly on the ATmega328P.
- **Layer 2 (Tethered; offline OK for local tasks, online for web filtering):** Host-side NFKC/leetspeak deobfuscation filter on prompts, generated queries, and web snippets; strict SafeSearch enforcement for web searches (needs internet); and command allowlists for PC tasks (local, no internet needed). *(Without the bridge, no web searches or PC tasks are executed by the host.)*

---

## Hardware & Model Specifications

| Metric | Value | Hardware Limit |
| :--- | :--- | :--- |
| **Microcontroller** | ATmega328P (8-bit AVR, 16 MHz) | Arduino Uno Rev 3 |
| **Compiled Flash** | **32,200 bytes** (99%) | 32,256 bytes max |
| **Compiled SRAM** | **1,523 bytes** (74%) | 2,048 bytes max |
| **Parameters** | **33,232 parameters** (`w48_l2_d32_ff128`) | 4-bit weights, embeddings & row scales |
| **Architecture** | 2 layers, `D_MODEL=32`, 8 heads (`hd=4`), `FF=128`, `SEQ_LEN=48` | Shared K/V cache, folded RMSNorm |
| **Vocabulary** | **320 tokens** (`uint16_t` IDs + 88-byte dynamic slots `<word>`, `<name>`, `<value>`) | `PROGMEM` lookup table |
| **QAT Accuracy** | **97.6% exact match** (848/869) | PyTorch Quantization-Aware Training |

---

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install torch pyserial duckduckgo-search
.venv/bin/python train_export.py --config w48_l2_d32_ff128 --epochs 800 --qat-epochs 600 --qat-lr 3e-4
arduino-cli compile --fqbn arduino:avr:uno uno_llm
arduino-cli upload -p /dev/ttyACM0 --fqbn arduino:avr:uno uno_llm
cp uno_memory.example.json uno_memory.json
.venv/bin/python test_e2e.py --port /dev/ttyACM0 --no-reset-delay
.venv/bin/python pc_bridge.py --port /dev/ttyACM0
```
(note: torch is only required for training the model)
