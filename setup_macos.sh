#!/usr/bin/env bash
# One-shot macOS dev setup for UnoLM v5.0.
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
./build_firmware.sh

echo "==> Installing 'unolm' launcher into $BREW_PREFIX/bin"
printf '#!/usr/bin/env bash\nexec "%s/unolm" "$@"\n' "$PWD" > "$BREW_PREFIX/bin/unolm"
chmod +x "$BREW_PREFIX/bin/unolm"

cat <<'EOF'

macOS setup complete.

Next steps:
  unolm                                   # start the assistant
  unolm -showcase                         # narrated live showcase + acceptance test
  unolm --ask "hello"                     # one-shot question
  .venv/bin/python test_e2e.py            # serial port is auto-detected

Notes:
  * The Uno appears as /dev/cu.usbmodem* or /dev/cu.usbserial* (auto-detected;
    override with --port or UNO_PORT).
  * The bridge only transports bytes and runs the four whitelisted atomic
    primitives (?word, !sys, !clip, !act); all intelligence runs on the Uno.
EOF
