@echo off
REM Primera vez: crea un entorno de Python e instala lo necesario. Luego abre la app.
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel% neq 0 (
  echo No se encontro Python. Instalalo desde https://www.python.org/downloads/ ^(marca "Add Python to PATH"^)
  pause
  exit /b 1
)
if not exist .venv (
  echo Preparando por primera vez, puede tardar unos minutos...
  py -3 -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
  echo Instalando transcripcion de voz ^(Whisper^)...
  .venv\Scripts\python -m pip install -r requirements-voz.txt
)
start "" .venv\Scripts\pythonw main.py %*
