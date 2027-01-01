#!/usr/bin/env bash
# One-shot Linux dev setup for UnoLM v5.0 (Debian/Ubuntu, Arch, Fedora, openSUSE).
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
  ./build_firmware.sh
else
  echo "==> arduino-cli not found; install it from https://arduino.github.io/arduino-cli/ then run:"
  echo "    arduino-cli core install arduino:avr && ./build_firmware.sh"
fi

BIN_DIR="$HOME/.local/bin"
mkdir -p "$BIN_DIR"
printf '#!/usr/bin/env bash\nexec "%s/unolm" "$@"\n' "$PWD" > "$BIN_DIR/unolm"
chmod +x "$BIN_DIR/unolm"
echo "==> Installed $BIN_DIR/unolm (make sure ~/.local/bin is on your PATH)"

echo "==> Optional desktop helpers for !clip / !act primitives:"
if command -v apt-get >/dev/null 2>&1; then
  echo "    sudo apt-get install -y xclip playerctl"
elif command -v pacman >/dev/null 2>&1; then
  echo "    sudo pacman -S xclip playerctl"
elif command -v dnf >/dev/null 2>&1; then
  echo "    sudo dnf install -y xclip playerctl"
elif command -v zypper >/dev/null 2>&1; then
  echo "    sudo zypper install xclip playerctl"
fi
echo "    (Wayland clipboard uses wl-paste; add your user to the serial group if needed:"
echo "     sudo usermod -aG dialout \$USER then re-login.)"

cat <<'EOT'

Linux setup complete.

Next steps:
  unolm                                   # start the assistant (~/.local/bin/unolm)
  unolm -showcase                         # narrated live showcase + acceptance test
  unolm --ask "hello"                     # one-shot question
  .venv/bin/python test_e2e.py --unit-only
  .venv/bin/python test_flow_offline.py
  .venv/bin/python test_e2e.py            # board on /dev/ttyACM* or /dev/ttyUSB*
EOT
