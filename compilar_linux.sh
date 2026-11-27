#!/usr/bin/env bash
# Crea dist/VideoCollage/VideoCollage (no necesita Python para usarse)
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m pip install pyinstaller
EXTRA=""
if .venv/bin/python -c "import faster_whisper" 2>/dev/null; then EXTRA="--collect-all faster_whisper --collect-all ctranslate2 --hidden-import platformdirs"; fi
.venv/bin/pyinstaller --noconfirm --windowed --name VideoCollage \
  --collect-data imageio_ffmpeg --collect-binaries imageio_ffmpeg --add-data "collage/modelos:collage/modelos" $EXTRA main.py
echo "Listo: dist/VideoCollage/VideoCollage"
