# UnoLM v3.0 — 33.2K-Parameter 4-Bit Transformer on an Arduino Uno R3

**UnoLM v3.0** is a bare-metal, 4-bit quantized, 2-layer Transformer language model running **100% on-chip** on an **Arduino Uno Rev 3 (ATmega328P — 16 MHz, 32 KB Flash, 2 KB SRAM)** with zero external inference offload.

## Hardware & Model Specifications

| Metric | Value | Budget / Limit |
| :--- | :--- | :--- |
| **Microcontroller** | ATmega328P (8-bit AVR, 16 MHz) | Arduino Uno Rev 3 |
| **Compiled Flash** | **32,200 bytes** (99%) | 32,256 bytes max |
| **Compiled SRAM** | **1,523 bytes** (74%) | 2,048 bytes max |
| **Parameters** | **33,232 parameters** (`w48_l2_d32_ff128`) | 4-bit weights, embeddings & scales |
| **Architecture** | 2 layers, `D_MODEL=32`, 8 heads (`hd=4`), `FF=128`, `SEQ_LEN=48` | Shared K/V cache, folded RMSNorm |
| **Vocabulary** | **320 tokens** (`uint16_t` IDs + 88-byte dynamic slots `<word>`, `<name>`, `<value>`) | `PROGMEM` lookup table |
| **QAT Accuracy** | **97.6% exact match** (848/869) | PyTorch Quantization-Aware Training |

## Key Capabilities

- **On-Chip Cognitive Autonomy:** Speech canonicalization, unknown-word detection (`capture_unknown_word`), context-clue deduction, semantic anchor reasoning, internal EEPROM fact recall, and 4-axis emotion state tracking execute directly on the ATmega328P—even when untethered from a PC.
- **2-Step Tool & OS Execution Loop:** Chip-initiated `[define:]`, `[search:]`, `[pc_task:]`, `[see_screen]`, and `[hid:]` calls with on-chip safety gating before execution.
- **Two-Layer Safety Architecture:** Layer 1 trained refusal weights on-chip + Layer 2 NFKC/leetspeak filter, SafeSearch enforcement, and command allowlist on the PC bridge.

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
