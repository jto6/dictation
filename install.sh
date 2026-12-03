#!/bin/bash
# Installation script for Whisper Dictation
# Safe to run multiple times - will update existing installation

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================="
echo "Whisper Dictation - Install/Update"
echo "=================================="
echo ""

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is required but not installed."
    echo "Install with: sudo apt install python3 python3-venv python3-pip"
    exit 1
fi

# Check for typing tools (ydotool for Wayland, xdotool for X11)
SESSION_TYPE="${XDG_SESSION_TYPE:-unknown}"
echo "Session type: $SESSION_TYPE"

if [[ "$SESSION_TYPE" == "wayland" ]]; then
    echo ""
    echo "Wayland detected - checking for ydotool..."
    if ! command -v ydotool &> /dev/null; then
        echo "Warning: ydotool not found (needed for typing on Wayland)"
        echo "Install with: sudo apt install ydotool"
        read -p "Install ydotool now? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            sudo apt install -y ydotool
        fi
    fi

    # The ydotoold daemon ships as a SEPARATE package on Debian/Ubuntu - the
    # 'ydotool' package only provides the client. Without it, ydotool falls back
    # to opening /dev/uinput per-call (slow, drops leading characters).
    if ! command -v ydotoold &> /dev/null; then
        echo "Warning: ydotoold not found (daemon needed for reliable typing on Wayland)"
        echo "Install with: sudo apt install ydotoold"
        read -p "Install ydotoold now? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            sudo apt install -y ydotoold
        fi
    fi

    if command -v ydotool &> /dev/null && command -v ydotoold &> /dev/null; then
        echo "✓ ydotool found"

        # Check if ydotoold is running
        if ! pgrep -x ydotoold > /dev/null; then
            echo ""
            echo "Setting up ydotool permissions..."

            # Check if user is in input group
            if ! groups | grep -q '\binput\b'; then
                echo "Adding user to 'input' group for uinput access..."
                sudo usermod -aG input "$USER"
                NEED_RELOGIN=true
            fi

            # Create udev rule for uinput
            if [ ! -f /etc/udev/rules.d/99-uinput.rules ]; then
                echo "Creating udev rule for uinput access..."
                echo 'KERNEL=="uinput", GROUP="input", MODE="0660"' | sudo tee /etc/udev/rules.d/99-uinput.rules > /dev/null
                sudo udevadm control --reload-rules
                sudo udevadm trigger
            fi

            # Set up ydotoold autostart
            echo "Setting up ydotoold autostart..."
            mkdir -p ~/.config/autostart
            cp "$SCRIPT_DIR/ydotoold.desktop" ~/.config/autostart/
            echo "✓ ydotoold autostart configured"

            if [ "$NEED_RELOGIN" = true ]; then
                echo ""
                echo "⚠ IMPORTANT: You need to log out and log back in for group membership to take effect!"
                echo "After logging back in, ydotoold will start automatically on login."
                echo "The dictation daemon will also start automatically."
            else
                # Try to start ydotoold now
                echo "Starting ydotoold daemon..."
                ydotoold > /dev/null 2>&1 &
                sleep 1
                if pgrep -x ydotoold > /dev/null; then
                    echo "✓ ydotoold started"
                else
                    echo "⚠ Could not start ydotoold - it will start automatically on next login"
                fi
            fi
        else
            echo "✓ ydotoold is running"
        fi
    elif command -v ydotool &> /dev/null; then
        echo "⚠ ydotool client is installed but the ydotoold daemon is missing."
        echo "  Typing will be unreliable until you run: sudo apt install ydotoold"
    fi
    # Wayland - check for wl-clipboard (wl-copy)
    if ! command -v wl-copy &> /dev/null; then
        echo "Warning: wl-copy not found (needed for clipboard paste)"
        echo "Install with: sudo apt install wl-clipboard"
        read -p "Install wl-clipboard now? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            sudo apt install -y wl-clipboard
        fi
    else
        echo "✓ wl-copy found"
    fi
else
    # X11 - check for xdotool and xclip
    MISSING_X11=""
    if ! command -v xdotool &> /dev/null; then
        MISSING_X11="xdotool"
    fi
    if ! command -v xclip &> /dev/null; then
        if [ -n "$MISSING_X11" ]; then
            MISSING_X11="$MISSING_X11 xclip"
        else
            MISSING_X11="xclip"
        fi
    fi

    if [ -n "$MISSING_X11" ]; then
        echo "Warning: Missing X11 tools: $MISSING_X11"
        echo "Install with: sudo apt install $MISSING_X11"
        read -p "Install now? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            sudo apt install -y $MISSING_X11
        fi
    fi

    if command -v xdotool &> /dev/null; then
        echo "✓ xdotool found"
    fi
    if command -v xclip &> /dev/null; then
        echo "✓ xclip found"
    fi
fi
echo ""

# Check for NVIDIA GPU
HAS_GPU=false
if command -v nvidia-smi &> /dev/null; then
    if nvidia-smi &> /dev/null; then
        HAS_GPU=true
        echo "✓ NVIDIA GPU detected"
        nvidia-smi --query-gpu=name --format=csv,noheader | head -1
    fi
else
    echo "! No NVIDIA GPU detected - will use CPU mode"
fi
echo ""

# Create virtual environment (or recreate if incomplete)
if [ ! -f "venv/bin/activate" ]; then
    if [ -d "venv" ]; then
        echo "Removing incomplete virtual environment..."
        rm -rf venv
    fi
    echo "Creating virtual environment..."
    python3 -m venv venv
else
    echo "✓ Virtual environment exists"
fi

# Activate venv
source venv/bin/activate

# Install/update base dependencies
echo ""
echo "Installing/updating Python dependencies..."
pip install --upgrade pip -q
pip install --upgrade faster-whisper sounddevice soundfile numpy -q
echo "✓ Base dependencies installed/updated"

# Install GPU support if available
if [ "$HAS_GPU" = true ]; then
    echo ""
    echo "Installing/updating GPU support (nvidia-cudnn-cu12)..."
    pip install --upgrade nvidia-cudnn-cu12 -q
    echo "✓ GPU support installed"
    echo "  (Device/compute type will be auto-detected at runtime)"
else
    echo "  (Will use CPU mode - auto-detected at runtime)"
fi

# Make scripts executable
chmod +x dictate-daemon.py dictate-toggle.py dictate-server.py
chmod +x start-dictation-daemon.sh start-dictation-toggle.sh start-dictation-server.sh
chmod +x setup-shortcut.sh

# Check for GNOME
echo ""
if [[ "$XDG_CURRENT_DESKTOP" == *"GNOME"* ]]; then
    echo "GNOME desktop detected - setting up keyboard shortcut..."
    ./setup-shortcut.sh
else
    echo "Non-GNOME desktop detected: $XDG_CURRENT_DESKTOP"
    echo "Skipping keyboard shortcut setup."
    echo ""
    echo "To set up manually, bind this command to a shortcut:"
    echo "  $SCRIPT_DIR/start-dictation-daemon.sh toggle"
    echo ""
    echo "Desktop launchers installed to ~/.local/share/applications/"
    mkdir -p ~/.local/share/applications
    sed "s|__INSTALL_DIR__|$SCRIPT_DIR|g" dictate-toggle.desktop > ~/.local/share/applications/dictate-toggle.desktop
    sed "s|__INSTALL_DIR__|$SCRIPT_DIR|g" dictate-daemon-start.desktop > ~/.local/share/applications/dictate-daemon-start.desktop
    update-desktop-database ~/.local/share/applications/ 2>/dev/null || true
fi

# GNOME Wayland: install the focused-window extension.
# GNOME exposes focus to no other client (XWayland never sets _NET_ACTIVE_WINDOW,
# Shell's Introspect/Eval are access-denied), so without this the daemon cannot
# tell a terminal from any other app and falls back to simulated typing.
EXT_UUID="dictation-focus@local"
if [[ "$SESSION_TYPE" == "wayland" && "$XDG_CURRENT_DESKTOP" == *"GNOME"* ]]; then
    echo ""
    echo "GNOME Wayland detected - installing focused-window extension..."
    EXT_DIR="$HOME/.local/share/gnome-shell/extensions/$EXT_UUID"
    mkdir -p "$EXT_DIR"
    cp "gnome-extension/$EXT_UUID/metadata.json" "gnome-extension/$EXT_UUID/extension.js" "$EXT_DIR/"
    if gnome-extensions enable "$EXT_UUID" 2>/dev/null; then
        echo "✓ Extension enabled"
    else
        echo "  Extension files installed to $EXT_DIR"
        echo "  GNOME Shell only picks up new extensions at login, and it cannot"
        echo "  be restarted on Wayland. Log out and back in, then run:"
        echo "    gnome-extensions enable $EXT_UUID"
        echo "  Until then dictation still works, using simulated typing."
    fi
fi

# Whisper server (dev-notes/remote-gpu.md). The daemon never loads Whisper;
# it sends recordings to this server, or to the GPU machine's when it can
# reach it. systemd listens on 127.0.0.1:8765 and starts the server on the
# first request. On a GPU machine it is also started at login and stays
# loaded; without one it exits after 10 idle minutes so the model's memory
# (~1.2 GB) is returned until it is needed again.
SERVER_UNIT_DIR="$HOME/.config/systemd/user"
if [ "$HAS_GPU" = true ]; then
    SERVER_ARGS="--port 8765"
else
    SERVER_ARGS="--port 8765 --idle-exit 600"
fi
echo ""
echo "Installing the Whisper server (dictation-server.socket/.service)..."
mkdir -p "$SERVER_UNIT_DIR"
sed -e "s|__INSTALL_DIR__|$SCRIPT_DIR|g" -e "s|__SERVER_ARGS__|$SERVER_ARGS|g" \
    systemd/dictation-server.service > "$SERVER_UNIT_DIR/dictation-server.service"
cp systemd/dictation-server.socket "$SERVER_UNIT_DIR/dictation-server.socket"
systemctl --user daemon-reload
systemctl --user enable --now dictation-server.socket > /dev/null 2>&1 \
    || echo "⚠ Could not enable dictation-server.socket"
if [ "$HAS_GPU" = true ]; then
    systemctl --user enable dictation-server.service > /dev/null 2>&1 || true
else
    systemctl --user disable dictation-server.service > /dev/null 2>&1 || true
fi
# A running server must pick up the updated code; a stopped one starts on demand.
if [ "$HAS_GPU" = true ] || systemctl --user is-active --quiet dictation-server.service; then
    systemctl --user restart dictation-server.service || echo "⚠ Could not restart dictation-server.service"
fi

# Ask it for /health; on a machine without a GPU this starts it and loads the model.
HEALTH=$(python3 -c 'import urllib.request as u; print(u.urlopen("http://127.0.0.1:8765/health", timeout=120).read().decode())' 2>/dev/null) || HEALTH=""
if [ -n "$HEALTH" ]; then
    echo "✓ Whisper server answers: $HEALTH"
else
    echo "⚠ Whisper server did not answer on 127.0.0.1:8765. Dictation needs it."
    echo "  Check: journalctl --user -u dictation-server -n 30"
fi
if [ "$HAS_GPU" = true ] && ! loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q 'Linger=yes'; then
    echo "  Note: linger is off, so other machines can't use this server while"
    echo "  you are logged out. To change that: sudo loginctl enable-linger $USER"
fi

# Restart daemon if running (to pick up updates)
if [ -f "/tmp/whisper-dictation/daemon.pid" ]; then
    echo ""
    echo "Restarting daemon to apply updates..."
    ./start-dictation-daemon.sh stop 2>/dev/null || true
    sleep 1
    ./start-dictation-daemon.sh start
    echo "✓ Daemon restarted"
fi

echo ""
echo "=================================="
echo "Installation complete!"
echo "=================================="
echo ""
echo "Usage:"
echo "  1. Press Super+Z to start recording"
echo "  2. Speak your message"
echo "  3. Press Super+Z again to stop and transcribe"
echo ""
echo "The daemon will auto-start on login."
echo "For manual control: $SCRIPT_DIR/start-dictation-daemon.sh [start|stop|toggle|status]"
echo ""
echo "See CLAUDE.md for configuration options."
