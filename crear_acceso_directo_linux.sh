#!/usr/bin/env bash
# Agrega "Video Collage" al menú de aplicaciones (Linux Mint, Ubuntu, etc.).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
chmod +x "$DIR/iniciar_linux.sh"
mkdir -p "$HOME/.local/share/applications"
cat > "$HOME/.local/share/applications/videocollage.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Video Collage
Comment=Une escenas parecidas de varios videos en una historia
Exec="$DIR/iniciar_linux.sh" %F
Path=$DIR
Icon=video-x-generic
Terminal=false
Categories=AudioVideo;Video;AudioVideoEditing;
MimeType=video/mp4;video/x-matroska;video/quicktime;video/webm;
EOF
update-desktop-database "$HOME/.local/share/applications" >/dev/null 2>&1 || true
echo "Listo: busca «Video Collage» en el menú."
echo "(Abre la app una vez con ./iniciar_linux.sh desde la terminal para que termine de instalarse.)"
