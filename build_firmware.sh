#!/usr/bin/env bash
# Build (and optionally upload) the UnoLM v5 firmware for the Arduino Uno R3.
# The v5 sketch uses almost the whole 32,256-byte flash budget, so these AVR
# size flags are required to fit:
#   -mcall-prologues -fno-inline-small-functions -fno-split-wide-types
#   -fno-move-loop-invariants -fno-tree-sink -fno-tree-loop-im
#   -fno-ssa-phiopt -fno-tree-dce -fno-tree-tail-merge -fno-tree-scev-cprop
#   -fno-ipa-pure-const  + link -Wl,--relax
# Historical reference on earlier trees: bare compile 32,862 B; --relax alone
# 32,654 B; with the first three flags 32,212 B.  The final tree (generated
# MODEL_ANCHOR_HASHES whitelist + 7-step routing + 240-byte 2-sentence ?q
# scorer + build-ID/fresh-flash reply + host-backed memory.tsv mirror +
# brainstorming follow-ups + ?def fallback + venting/reflective mode +
# stress-test fixes) compiles to 32,214 B (42 B free) and 1,797 B SRAM
# (251 B free for stack) with all of them.
#
# Usage:
#   ./build_firmware.sh                 # compile only
#   ./build_firmware.sh /dev/ttyACM0    # compile and upload to that port
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-}"
FLAGS=(
  --fqbn arduino:avr:uno
  --build-property "compiler.cpp.extra_flags=-mcall-prologues -fno-inline-small-functions -fno-split-wide-types -fno-move-loop-invariants -fno-tree-sink -fno-tree-loop-im -fno-ssa-phiopt -fno-tree-dce -fno-tree-tail-merge -fno-tree-scev-cprop -fno-ipa-pure-const"
  --build-property "compiler.c.extra_flags=-mcall-prologues -fno-inline-small-functions -fno-split-wide-types -fno-move-loop-invariants -fno-tree-sink -fno-tree-loop-im -fno-ssa-phiopt -fno-tree-dce -fno-tree-tail-merge -fno-tree-scev-cprop -fno-ipa-pure-const"
  --build-property "compiler.c.elf.extra_flags=-Wl,--relax"
)
if ! command -v arduino-cli >/dev/null 2>&1; then
  echo "arduino-cli not found; install it from https://arduino.github.io/arduino-cli/" >&2
  exit 1
fi
arduino-cli compile "${FLAGS[@]}" uno_llm
if [ -n "$PORT" ]; then
  arduino-cli upload -p "$PORT" --fqbn arduino:avr:uno uno_llm
fi
