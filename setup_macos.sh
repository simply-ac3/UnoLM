#!/usr/bin/env bash
# One-shot macOS dev setup for UnoLM v4.0.
# Installs Homebrew system tools, Python deps in .venv, the Arduino AVR core,
# and does a compile check of the sketch.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required: https://brew.sh" >&2
  exit 1
fi

echo "==> Installing Homebrew dependencies (Brewfile)"
brew bundle --file=./Brewfile

BREW_PREFIX="$(brew --prefix)"
PYTHON="${PYTHON:-$BREW_PREFIX/bin/python3}"
ARDUINO_CLI="$BREW_PREFIX/bin/arduino-cli"
export PATH="$BREW_PREFIX/bin:$PATH"

echo "==> Creating .venv with $PYTHON"
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "==> Installing Arduino AVR core"
"$ARDUINO_CLI" core update-index
"$ARDUINO_CLI" core install arduino:avr

echo "==> Compiling sketch (arduino:avr:uno)"
"$ARDUINO_CLI" compile --fqbn arduino:avr:uno uno_llm

cat <<'EOF'

macOS setup complete.

Next steps:
  cp uno_memory.example.json uno_memory.json
  .venv/bin/python test_e2e.py            # serial port is auto-detected
  .venv/bin/python pc_bridge.py           # interactive bridge

Notes:
  * The Uno appears as /dev/cu.usbmodem* or /dev/cu.usbserial* (auto-detected;
    override with --port or UNO_PORT).
  * Screen vision needs Screen Recording permission for your terminal app.
  * Window titles and cliclick HID actions need Accessibility/Automation
    permission (System Settings > Privacy & Security).
EOF
