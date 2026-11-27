#!/usr/bin/env bash
# Primera vez: revisa el sistema, crea un entorno de Python e instala lo necesario.
# Luego abre la app. Pensado para Ubuntu / Linux Mint / Debian (sirve en otras distros).
set -e
cd "$(dirname "$0")"

# --- 1. Python 3.9 o superior
if ! command -v python3 >/dev/null 2>&1; then
  echo "No se encontró Python 3. En Mint/Ubuntu: sudo apt install python3"
  exit 1
fi
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
  echo "Se necesita Python 3.9 o superior (tienes $(python3 --version))."
  echo "En Linux Mint eso significa Mint 21 o más nuevo."
  exit 1
fi

# --- 2. Paquetes del sistema que Mint/Ubuntu no traen de fábrica
FALTAN=""
python3 -c 'import ensurepip, venv' >/dev/null 2>&1 || FALTAN="$FALTAN python3-venv"
if command -v ldconfig >/dev/null 2>&1; then
  ldconfig -p 2>/dev/null | grep -q libxcb-cursor.so.0 || FALTAN="$FALTAN libxcb-cursor0"
fi
if [ -n "$FALTAN" ]; then
  echo "Faltan algunos paquetes del sistema:$FALTAN"
  if command -v apt-get >/dev/null 2>&1; then
    read -r -p "¿Instalarlos ahora? (te pedirá tu contraseña) [S/n] " r
    if [ -z "$r" ] || [ "$r" = "s" ] || [ "$r" = "S" ]; then
      sudo apt-get update && sudo apt-get install -y $FALTAN
    else
      echo "Instálalos con: sudo apt install$FALTAN"
      exit 1
    fi
  else
    echo "Instálalos con el gestor de paquetes de tu distribución (venv de Python y libxcb-cursor)."
    exit 1
  fi
fi

# --- 3. Entorno de Python (se rehace si una instalación anterior quedó a medias)
if [ -d .venv ] && [ ! -f .venv/.listo ]; then
  rm -rf .venv
fi
if [ ! -d .venv ]; then
  echo "Preparando por primera vez, puede tardar unos minutos..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  echo "Instalando transcripción de voz (Whisper)..."
  .venv/bin/python -m pip install -r requirements-voz.txt \
    || echo "(Whisper no se pudo instalar; la app funciona igual sin transcripción)"
  touch .venv/.listo
fi
exec .venv/bin/python main.py "$@"
