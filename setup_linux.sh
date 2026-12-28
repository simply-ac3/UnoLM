#!/usr/bin/env bash
# One-shot Linux dev setup for UnoLM v4.0 (Debian/Ubuntu, Arch, Fedora, openSUSE).
# Creates .venv with Python requirements, installs the Arduino AVR core via
# arduino-cli when available, compiles the sketch, and prints optional desktop
# helper install commands for the current distro.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "Python 3 is required (e.g. sudo apt install python3 python3-venv python3-pip)" >&2
  exit 1
fi

echo "==> Creating .venv with $PYTHON"
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if command -v arduino-cli >/dev/null 2>&1; then
  echo "==> Installing Arduino AVR core"
  arduino-cli core update-index
  arduino-cli core install arduino:avr
  echo "==> Compiling sketch (arduino:avr:uno)"
  arduino-cli compile --fqbn arduino:avr:uno uno_llm
else
  echo "==> arduino-cli not found; install it from https://arduino.github.io/arduino-cli/ then run:"
  echo "    arduino-cli core install arduino:avr && arduino-cli compile --fqbn arduino:avr:uno uno_llm"
fi

echo "==> Optional desktop helpers for full tethered features:"
if command -v apt-get >/dev/null 2>&1; then
  echo "    sudo apt-get install -y tesseract-ocr xdotool scrot grim libnotify-bin"
elif command -v pacman >/dev/null 2>&1; then
  echo "    sudo pacman -S tesseract xdotool scrot grim libnotify"
elif command -v dnf >/dev/null 2>&1; then
  echo "    sudo dnf install -y tesseract xdotool scrot grim libnotify"
elif command -v zypper >/dev/null 2>&1; then
  echo "    sudo zypper install tesseract-ocr xdotool scrot grim libnotify-tools"
fi
echo "    (Wayland: add grim for screenshots and ydotool for HID; kdotool helps window titles.)"
echo "    (Add your user to the serial group if needed: sudo usermod -aG dialout \$USER then re-login.)"

cat <<'EOT'

Linux setup complete.

Next steps:
  cp uno_memory.example.json uno_memory.json
  .venv/bin/python test_e2e.py --unit-only
  .venv/bin/python test_flow_offline.py
  .venv/bin/python test_e2e.py            # board on /dev/ttyACM* or /dev/ttyUSB*
  .venv/bin/python pc_bridge.py           # interactive bridge
EOT
