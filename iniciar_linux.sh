#!/usr/bin/env bash
# Primera vez: crea un entorno de Python e instala lo necesario. Luego abre la app.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Preparando por primera vez, puede tardar unos minutos..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  echo "Instalando transcripción de voz (Whisper)..."
  .venv/bin/python -m pip install -r requirements-voz.txt || echo "(Whisper no se pudo instalar; la app funciona igual sin transcripción)"
fi
exec .venv/bin/python main.py "$@"
