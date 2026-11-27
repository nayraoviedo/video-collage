# Video Collage — memoria del proyecto para agentes

Documento de traspaso. Léelo completo antes de tocar código. Describe qué es la app,
cómo está hecha, por qué se tomaron ciertas decisiones, las trampas ya descubiertas
y cómo comprobar que no rompiste nada.

## 1. Qué es y para quién

App de escritorio (**Windows y Linux**, Python + Qt) que recibe varios videos,
detecta sus escenas, encuentra las que se parecen y las une en un solo MP4 que
cuenta una "historia" tipo collage.

La usuaria es hispanohablante y la usa sobre todo para:
- **Fanmades / edits:** unir clips de fuentes distintas con colores parejos y cortes al ritmo de una canción.
- **Vlogs:** juntar vlogs de dos personas y que parezca grabado por **una sola** (modo "un solo creador").

Versión actual: **2.2** (`collage/__init__.py`). Repo: `nayraoviedo/video-collage`, rama `main`.

## 2. Reglas del proyecto (respétalas)

- **Todo en español:** interfaz, mensajes, logs, README, comentarios y docstrings.
- **Commits a nombre de la usuaria, sin créditos de IA:** nada de `Co-Authored-By`,
  "Generated with" ni enlaces de sesión. Lo pidió explícitamente. Autor: `nayraoviedo
  <nayraoviedo@users.noreply.github.com>`.
- **Multiplataforma:** cada cambio debe funcionar en Windows y Linux (rutas, subprocess
  sin ventana de consola en Windows, nada de shell).
- **Dependencias mínimas en la base.** Lo pesado es opcional y la app debe funcionar
  sin ello: Whisper (`requirements-voz.txt`), CLIP y sentence-transformers (`requirements-ia.txt`).
- **Antes de subir, corre `python tests/prueba_completa.py`** y que diga "Todo OK".
- Mantén actualizados el README (para la usuaria) y este archivo (para agentes).

## 3. Cómo se ejecuta

```bash
python main.py                         # interfaz (PySide6)
python -m collage.cli a.mp4 b.mp4 ...  # línea de comandos (ver --help)
python tests/prueba_completa.py        # prueba de punta a punta (~1,5 min)
```

Lanzadores para la usuaria: `iniciar_windows.bat`, `iniciar_linux.sh` (crean `.venv`
e instalan dependencias; el de Linux instala `python3-venv` y `libxcb-cursor0` vía apt si
faltan, pensado para Linux Mint 21+). `crear_acceso_directo_linux.sh` agrega la app al menú.
Ejecutables: `compilar_windows.bat` / `compilar_linux.sh` (PyInstaller, modo carpeta).

## 4. Arquitectura

Flujo: **audio → escenas → voz (Whisper) → caras → huellas → historia → [ritmo] → exportación**.

| Módulo | Qué hace | Funciones clave |
|---|---|---|
| `scenes.py` | Cortes de plano por histograma HSV muestreando a 5 fps; cada corte se **precisa al fotograma**; tomas largas se parten (en pausas de voz si hay `snap`). Guarda 3 fotogramas clave de 320×180 por escena. | `detect_scenes`, `_refine_cut`, dataclass `Scene` |
| `audio.py` | Voz y pausas: energía en ventanas de 20 ms con umbral adaptativo. | `analyze_audio` → `AudioInfo` (`snap`, `speech_ratio`, `pauses`) |
| `transcribe.py` | Whisper vía `faster-whisper` (opcional), con marcas de tiempo por palabra y **caché JSON** en `~/.cache/videocollage` o `%LOCALAPPDATA%`. | `transcribe`, `assign_to_scenes` (marca frases `partial`) |
| `textsim.py` | Parecido entre lo que se dice: sentence-transformers si existe; si no, TF-IDF propio (sin acentos, stopwords ES/EN, "raíz" = 6 letras). | `embed`, `keywords` (títulos de capítulo) |
| `faces.py` | Caras con Haar cascade **incluido en `collage/modelos/`**. Da la fracción del cuadro de la cara más grande. | `face_size`; `Scene.talking_head` = cara ≥ 1,5 % y voz ≥ 30 % |
| `features.py` | Huella visual (color HSV + composición 16×9 + rejilla Lab 3×3) u opcional CLIP ViT-B-32 ("semántico"). | `compute_features`, `text_feature` |
| `story.py` | Arma la historia: puntúa escenas que tienen pareja en otro video, reparte entre videos, ordena con codicioso + 2-opt (premio por cambiar de video y por alternar caras/ambiente), capítulos = cortes en los enlaces más débiles. | `build_story`, `similarity_matrix`, `choose_span`, `name_chapters`, dataclass `Clip` |
| `onecreator.py` | Modo "un solo creador": narrador en **orden cronológico** con huecos; entre sus clips, tomas de apoyo de los otros vlogs (sin caras), con la **voz del narrador** de ese hueco encima. | `build_one_creator`, `guess_narrator`, `allowed`, `_voice` |
| `color.py` | Igualar colores con **LUT 3D .cube** (transferencia de media/desvío en Lab, con límites) y estilos (filtros ffmpeg). | `plan`, `write_lut`, `video_filter`, `preview`, `STYLES`, `MODES` |
| `beats.py` | Ritmo: spectral flux → tempo (autocorrelación + búsqueda fina por peine) → beats por programación dinámica → corrección fina al ataque → golpes fuertes (bajos) y energía. Ajusta los clips a la rejilla. | `analyze_music` → `BeatInfo`, `fit_clips`, `EVERY` |
| `render.py` | Exporta con ffmpeg: cada clip a una parte idéntica (H.264/AAC, misma resolución y fps) → concat sin recodificar → pasada final opcional (música con duck, subtítulos quemados). | `render`, `build_srt`, `ffmpeg_exe`, `RESOLUTIONS` |
| `pipeline.py` | Orquesta el análisis y elige entre historia normal y un solo creador. | `analyze`, `AnalysisOptions`, `make_story`, `theme_scores` |
| `gui.py` | Interfaz Qt: panel de ajustes con scroll, storyboard de miniaturas (arrastrar = reordenar), vista previa con QMediaPlayer, trabajos en QThread, proyectos `.vcollage` (JSON). | `MainWindow`, `Worker`, `load_clips` |
| `cli.py` | Mismas funciones por línea de comandos. | `main` |

### Datos que viajan entre módulos
- `Scene`: `video, start, end, keyframes, feature, thumb, segments, face, speech, audio, text_vec`.
- `Clip`: `scene, start, end, chapter, link, chapter_title`, audio alternativo
  (`audio_video, audio_start, audio_mute, audio_segments`) para la voz en off, `want`
  (duración natural antes de ajustarla al ritmo) y `flash`.
  `Clip.subtitle_words()` devuelve las palabras **que realmente se oyen** (respeta la voz en off).

## 5. Decisiones de diseño (y por qué)

- **No cortar frases:** con transcripción, `choose_span` elige frases completas cerca de
  `clip_len` (hasta +60 %) y penaliza frases `partial`; sin transcripción, mueve los bordes a pausas.
- **Un solo creador = técnica de editor:** solo habla y sale a cámara el narrador, sus
  clips en orden cronológico (la historia avanza como su vlog), se dejan huecos de ≥ 2 s
  para tener voz libre, y la toma de apoyo se elige por parecido con lo que el narrador
  **dice en ese momento**. Nunca se oye la voz del otro (`audio_mute`); la voz del
  narrador no se repite.
- **Color con límites:** `MAX_SHIFT` y `RATIO_*` en `color.py`. Sin ellos, "clip por clip"
  convertía un cielo azul en magenta. Corrige balance de blancos, brillo y contraste, no el contenido.
- **Ritmo:** los cortes de 4 y 8 golpes se alinean al golpe fuerte. El flash solo va en
  golpes fuertes de partes intensas (energía ≥ 0,5). Con ritmo activo se desactivan los
  fundidos. La GUI vuelve a ajustar todo al reordenar o quitar clips (`_refit_board`).
  Si la música es más corta, se repite en bucle (`BeatInfo.grid`).
- **Exportación precisa al fotograma:** la duración de cada parte sale de la suma
  acumulada redondeada a fotogramas (sin acumular error), `-frames:v` exacto, `tpad` por si
  falta un fotograma y `setpts=N/(fps*TB)` para que cada parte empiece en 0.

## 6. Trampas ya descubiertas (no las repitas)

1. **OpenCV 5 ya no trae los Haar cascades** en `cv2.data` → van incluidos en
   `collage/modelos/` (sacados de opencv-python 4.10; licencia BSD).
2. **`cap.get(CAP_PROP_POS_MSEC)` hay que leerlo DESPUÉS de `cap.read()`**: antes da el
   tiempo del fotograma anterior (los cortes quedaban un fotograma antes = "flash" del plano anterior).
3. **Medir tiempos con seek de OpenCV es impreciso** (decenas de ms). Para verificar cortes
   exportados, decodifica secuencialmente y usa índice/fps (`tests/prueba_completa.py`).
4. **Partes que no empiezan en pts 0** (por `-ss` + `fps`) desplazan los cortes al unir con
   el concat demuxer → `setpts=N/(fps*TB)` y `asetpts=PTS-STARTPTS`.
5. **Subtítulos quemados en Windows:** el filtro `subtitles` no tolera bien rutas `C:\`.
   Por eso ffmpeg corre con `cwd=tmp` y rutas relativas (igual con `lut3d`). Si falla la
   fuente, se exporta sin quemar y se guarda el `.srt`.
6. **`QAudioOutput` se cuelga (segfault) en sistemas sin servidor de audio** (contenedores,
   algunos Linux) → el reproductor se crea perezosamente al primer "Ver". Opciones de escape:
   `VIDEOCOLLAGE_NO_AUDIO=1` o `--sin-vista-previa`.
7. **Señales de QThread conectadas a lambdas o closures se ejecutan en el hilo del worker**
   → siempre conectar a métodos de la ventana (`_on_progress`, `_on_done`).
8. **PyInstaller + faster-whisper:** hace falta `--collect-all faster_whisper --collect-all
   ctranslate2 --hidden-import platformdirs` (el hook de pkg_resources falla sin platformdirs)
   y `--add-data collage/modelos` (`;` en Windows, `:` en Linux). Ya está en los scripts de compilación.
9. **ffmpeg:** se usa el del sistema si existe; si no, el binario de `imageio-ffmpeg`
   (incluye `subtitles`, `lut3d`, `sidechaincompress`, `loudnorm`, `afftdn`). En Windows,
   `subprocess` con `CREATE_NO_WINDOW` (`render._NO_WINDOW`).
10. **Tempo:** en canciones muy rápidas (174 BPM) se detecta la mitad (87). Es aceptable,
    porque los cortes siguen cayendo en golpes reales, y no lo "arregles" forzando el doble.
11. **Linux Mint/Ubuntu** no traen `python3-venv` ni `libxcb-cursor0` (Qt ≥ 6.5 no arranca
    sin él). El lanzador lo resuelve. Mint 20 (Python 3.8) no es compatible con PySide6 actual.

## 7. Pruebas

`tests/prueba_completa.py` genera todo lo que necesita (no usa internet) y comprueba con
números: cortes de escena exactos, pausas, capítulos coherentes por tema, frases sin
cortar, reglas del modo un solo creador, igualación de color sin dañar el contenido,
tempo y golpes (~6 ms), cortes del video exportado en el beat (≤ 16 ms) y exportación
completa con subtítulos. `--rapida` salta las exportaciones pesadas.

- `tests/generar_vlogs.py CARPETA [--largo]`: vlogs sintéticos (color por escena + "voz"
  con pausas) y un `.json` con las frases que devolvería Whisper.
- `tests/generar_musica.py BPM INICIO SALIDA.wav [N]`: canción sintética y un `.json` con los beats reales.
- Whisper se simula reemplazando `transcribe.transcribe` (ver el inicio de `prueba_completa.py`).
- Para la GUI sin pantalla: `QT_QPA_PLATFORM=offscreen` y `VIDEOCOLLAGE_NO_AUDIO=1`.

## 8. Lo que NO está verificado

- **Whisper real** (en el entorno de desarrollo no se podía descargar el modelo) y
  **CLIP real**: el código se probó con datos simulados y pesos aleatorios.
- **Detección de caras con personas reales:** el Haar es básico y falla de perfil o con
  caras pequeñas. Un detector mejor (YuNet / `cv2.FaceDetectorYN`) sería la mejora natural.
- **Windows** (todo se probó en Linux). El ejecutable de Linux sí se compiló y abrió.
- **Música real:** el ritmo se probó con canciones sintéticas de 95, 128 y 174 BPM; en
  baladas o acústicas sin batería la detección puede fallar.
- En la vista previa dentro de la app no se ven la voz en off, los colores ni la música;
  para eso está "⚡ Vista previa rápida", que exporta un video pequeño.

## 9. Ideas pendientes (de mayor a menor interés para la usuaria)

1. Transiciones de fanmade en el golpe: zoom, temblor, desenfoque; cámara lenta en momentos elegidos.
2. Opción "solo tomas hacia afuera" para tomas de apoyo (CLIP: interior de auto vs. ventana),
   pedida a raíz de vlogs en autos distintos.
3. Detector de caras mejor (YuNet) y elegir qué persona es "la otra" con reconocimiento facial.
4. J-cut / L-cut: que la voz del narrador entre medio segundo antes del cambio de imagen.
5. Recortar clips a mano desde la vista previa; textos y títulos sobre el video;
   estabilización; vista previa con música en vivo.
