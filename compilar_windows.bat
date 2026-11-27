@echo off
REM Crea dist\VideoCollage\VideoCollage.exe (no necesita Python para usarse)
cd /d "%~dp0"
if not exist .venv (
  py -3 -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python -m pip install pyinstaller
set EXTRA=
.venv\Scripts\python -c "import faster_whisper" 2>nul && set EXTRA=--collect-all faster_whisper --collect-all ctranslate2 --hidden-import platformdirs
.venv\Scripts\pyinstaller --noconfirm --windowed --name VideoCollage --collect-data imageio_ffmpeg --collect-binaries imageio_ffmpeg --add-data "collage/modelos;collage/modelos" %EXTRA% main.py
echo.
echo Listo: dist\VideoCollage\VideoCollage.exe
pause
