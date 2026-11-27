# Video Collage 🎬  v2.2

Sube varios videos y la app encuentra las **escenas que se parecen entre sí** (por imagen
y por **lo que se dice**) y las une en una **historia** en un solo MP4.

Pensada también para **vlogs**: no corta frases, transcribe la voz, agrupa por tema,
pone subtítulos y puede hacer que **dos vlogs de personas distintas parezcan grabados
por una sola**.

Funciona en **Windows** y **Linux**.

## Cómo abrirla

**Windows:** instala [Python 3.10 o superior](https://www.python.org/downloads/)
(marca *"Add Python to PATH"*) y haz doble clic en `iniciar_windows.bat`.

**Linux (Linux Mint, Ubuntu, Debian…):** descomprime la carpeta, ábrela, haz clic
derecho → *Abrir en una terminal* y escribe:

```bash
chmod +x *.sh
./iniciar_linux.sh
```

- La primera vez revisa el sistema y, si faltan, ofrece instalar `python3-venv` y
  `libxcb-cursor0` (Mint y Ubuntu no los traen de fábrica). Te pedirá tu contraseña.
- Requiere **Linux Mint 21 o más nuevo** (o Ubuntu 22.04+), por la versión de Python.
- Para tenerla en el **menú de aplicaciones**: `./crear_acceso_directo_linux.sh`

La primera vez tarda unos minutos: instala la app y la transcripción de voz (Whisper).

## Uso básico

1. **Videos:** *Agregar videos…* o arrástralos a la lista.
2. **Ajustes:** duración total, duración de cada clip, cuánto alternar entre videos.
3. **Analizar y armar historia** → aparece el *storyboard* (franja de color = capítulo).
   Arrastra para reordenar, **Supr** para quitar, doble clic para ver, **▶ Ver historia**
   para verla completa. Al seleccionar un clip se muestra lo que se dice en él.
4. **Otra versión** arma una historia distinta sin volver a analizar.
5. **Exportar video…** (horizontal, HD, vertical para reels o cuadrado).
6. **Guardar proyecto** para seguir editando otro día.

El **número de capítulos** es automático. Solo marca *Fijar* si quieres un número exacto.

## Vlogs y voz

| Opción | Qué hace |
|---|---|
| **No cortar frases** | Los cortes caen en las pausas de la voz, nunca a mitad de palabra. |
| **Transcribir (Whisper)** | Escribe lo que dicen. Con eso los clips son frases completas, los capítulos se nombran solos ("playa, atardecer") y hay subtítulos. |
| **Agrupar por: imagen ↔ tema** | A la izquierda junta lo que *se ve* parecido; a la derecha, lo que *se habla* de lo mismo. |
| **Alternar caras/ambiente** | Da ritmo intercalando "persona hablando a cámara" (🗣) con tomas de ambiente. |
| **Tema (opcional)** | Escribe "comida callejera" y la historia empieza y gira alrededor de eso. |

Al exportar: **subtítulos** (archivo .srt o dentro del video), **igualar volumen** entre
clips y **bajar la música automáticamente cuando alguien habla**.

**Modelo de voz:** *equilibrado (small)* va bien en una PC normal. *rápido (base)* para PCs
lentas, *preciso (medium)* si hay mucho ruido o acento marcado. Con tarjeta NVIDIA es
mucho más rápido. Las transcripciones se guardan: volver a analizar es instantáneo.

## Que parezca grabado por una sola persona

Activa el cuadro **"Que parezca grabado por una sola persona"** y elige al **narrador**:

- El **narrador** es el único que sale hablando a cámara y el único que se escucha. Sus
  clips van **en orden cronológico**, así la historia avanza como su propio vlog.
- Los otros vlogs aportan **tomas de apoyo** (lugares, comida, paisaje…). Se descartan
  las escenas donde **sale la cara de la otra persona** y nunca se oye su voz.
- **Voz en off:** mientras se ven esas tomas, sigue sonando el narrador, contando lo
  que corresponde a ese momento. La app elige la toma que mejor encaja con lo que dice.
- **Igualar colores:** las otras cámaras se corrigen (LUT de color) para parecerse a la
  del narrador.
- **Limpiar ruido:** el ruido de fondo queda parecido en todas las grabaciones.

En el storyboard: 🎙 = toma con voz en off del narrador · 🔇 = toma sin voz (la cubre la
música) · 🗣 = persona hablando a cámara.

**Consejos para que el efecto funcione:**
- Pon **música de fondo**: tapa los cambios de ambiente entre una grabación y otra.
- Revisa el storyboard: si en alguna toma se ve a la otra persona y la app no la
  detectó (de perfil, lejos, con lentes oscuros), quítala con **Supr**.
- Funciona mejor si los dos vlogs son del **mismo viaje o lugar**.
- Usa la misma **resolución vertical u horizontal** que el narrador.
- En la vista previa las tomas 🎙 se ven sin sonido; la voz en off aparece en el video
  exportado.

## Cortes al ritmo de la música (fanmades)

En **Música y ritmo** elige la canción y deja marcado **Cortar al ritmo de la música**:

- La app detecta el **tempo (BPM)** y cada **golpe** de la canción, y ajusta la duración
  de cada clip para que **todos los cambios de imagen caigan justo en un beat**.
- **Cambiar de clip:**
  - *Automático (según la energía)*: en las partes intensas cortes rápidos (1–2 golpes),
    en las tranquilas planos largos (4–8 golpes). Es lo que más se parece a un edit hecho a mano.
  - *Cada golpe / cada 2 / cada 4 (un compás) / cada 8*: ritmo fijo.
- Los cortes de 4 y 8 golpes caen en el **"1" del compás** (el golpe fuerte).
- **Flash blanco en los golpes fuertes:** el clásico destello de los edits, solo en las
  partes intensas para que no canse.
- Si reordenas o quitas clips, todo se **vuelve a ajustar al ritmo** solo.
- **⚡ Vista previa rápida (con música):** genera en segundos un video pequeño para
  revisar la sincronía y los colores antes de exportar en alta calidad.

Con el ritmo activado no se usan fundidos (los cortes secos marcan mejor el beat).
Si la canción es más corta que el video, se repite y los cortes siguen al ritmo.

## Colores parejos y estilos (ideal para fanmades)

En **3 · Exportar → Igualar colores** (funciona en cualquier modo):

| Opción | Cuándo usarla |
|---|---|
| **Entre todos los videos (punto medio)** | La opción por defecto y la más segura: cada video se acerca a un tono común. |
| **Igual a un video elegido** | Cuando un video se ve mejor que el otro: todos se corrigen para parecerse a ese. |
| **Clip por clip (lo más parejo)** | Cuando incluso dentro de un mismo video cambia mucho la luz. Es el más fuerte. |

- **Intensidad:** cuánto se corrige (bájala si notas los colores raros).
- **Estilo de color:** un "filtro" común encima de todo: *Cálido, Frío, Cine (azul y
  naranja), Vintage, Suave / pastel, Intenso, Oscuro / dramático, Blanco y negro*.
  Aplicar el mismo estilo a todo es lo que más hace que videos distintos parezcan uno.
- **👁 Ver antes / después:** compara varios clips sin exportar.

La corrección arregla balance de blancos, brillo y contraste, pero **no cambia los
colores de lo que se ve** (un cielo azul sigue azul, una camiseta roja sigue roja).
La vista previa del storyboard muestra el video original; los colores se aplican al exportar.

## Modo semántico con IA (opcional)

Compara escenas por **lo que se ve** (gente, playa, perros…), no solo por colores:

```bash
.venv\Scripts\python -m pip install -r requirements-ia.txt     # Windows
.venv/bin/python -m pip install -r requirements-ia.txt          # Linux
```

Descarga unos 600 MB de modelo la primera vez. Incluye también un modelo que entiende
**sinónimos** al agrupar por tema ("almuerzo" ≈ "comida").

## Crear un ejecutable para compartir

- Windows: `compilar_windows.bat` → `dist\VideoCollage\VideoCollage.exe`
- Linux: `./compilar_linux.sh` → `dist/VideoCollage/VideoCollage`

Copia la carpeta `dist/VideoCollage` completa; no necesita Python. Se compila en el
mismo sistema donde se usará.

## Línea de comandos

```bash
python -m collage.cli a.mp4 b.mp4 -o historia.mp4 --duracion 90 --transcribir
python -m collage.cli ana.mp4 luis.mp4 --narrador ana.mp4 --transcribir \
       --musica cancion.mp3 --subtitulos quemados --resolucion "1080x1920 (vertical / reels)"
python -m collage.cli *.mp4 --musica cancion.mp3 --al-ritmo --flash --estilo "Cine (azul y naranja)"
python -m collage.cli --help
```

## Problemas comunes

- **Pocas escenas:** sube *Sensibilidad de cortes*.
- **Clips muy cortos o muy largos:** cambia *Máx. por clip*. Con "No cortar frases"
  un clip puede durar hasta un 60 % más para terminar la frase.
- **Los subtítulos no salen dentro del video:** la app avisa y los guarda igual en .srt.
- **Linux sin sonido y la app se cierra al previsualizar:**
  `VIDEOCOLLAGE_NO_AUDIO=1 ./iniciar_linux.sh` o `./iniciar_linux.sh --sin-vista-previa`.

## Estructura

```
collage/scenes.py      cortes de escena (precisos al fotograma)
collage/audio.py       voz y pausas
collage/transcribe.py  Whisper
collage/textsim.py     parecido entre lo que se dice
collage/faces.py       detección de caras
collage/features.py    huella visual / IA (CLIP)
collage/story.py       selección, orden y capítulos
collage/onecreator.py  modo "una sola persona": narrador y voz en off
collage/color.py       igualar colores (LUT 3D) y estilos
collage/beats.py       tempo, golpes y cortes al ritmo
collage/render.py      exportación con ffmpeg
collage/gui.py         interfaz (PySide6)
collage/cli.py         línea de comandos
collage/modelos/       detector de caras de OpenCV (licencia BSD)
```

## Para desarrolladores

La memoria técnica del proyecto (arquitectura, decisiones, trampas conocidas y pruebas) está en
[`AGENTS.md`](AGENTS.md). Prueba automática: `python tests/prueba_completa.py`.
