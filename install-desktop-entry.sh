#!/bin/sh
# Adds "AR2 Key Map" to your app launcher. Run it again if you move this folder.
set -e
dir="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HOME/.local/share/applications"
cat > "$HOME/.local/share/applications/ar2-keymap.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=AR2 Key Map
Comment=Apocalypse Rising 2 key map with an in-game overlay
Exec=python3 "$dir/ar2keymap.py"
Icon=map
Terminal=false
Categories=Game;Utility;
EOF
echo "Added AR2 Key Map to your app launcher."
