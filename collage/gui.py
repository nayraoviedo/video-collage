"""Interfaz gráfica (PySide6 / Qt) – funciona en Windows y Linux."""
from __future__ import annotations

import os
import sys
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSlider, QSplitter, QVBoxLayout, QWidget,
)

import json

from . import __version__, beats, color, features, transcribe
from .pipeline import AnalysisOptions, analyze, make_story
from .render import RESOLUTIONS, render
from .scenes import fmt_time
from .story import Clip

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".3gp")
CHAPTER_COLORS = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4",
                  "#46f0f0", "#f032e6", "#bcf60c", "#fabebe", "#008080", "#e6beff"]

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget
    HAS_PLAYER = True
except Exception:  # Qt Multimedia no disponible
    HAS_PLAYER = False


# ---------------------------------------------------------------- trabajos en segundo plano
class Worker(QObject):
    progress = Signal(float)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kw):
        super().__init__()
        self.fn, self.args, self.kw = fn, args, kw

    def run(self):
        try:
            res = self.fn(*self.args, log=self.log.emit, progress=self.progress.emit, **self.kw)
            self.done.emit(res)
        except Exception as e:
            self.failed.emit(f"{e}\n\n{traceback.format_exc()}")


def bgr_to_pixmap(img, w=192, h=108, color: str | None = None, text: str = "") -> QPixmap:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    qi = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
    pm = QPixmap.fromImage(qi).scaled(w, h, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    if color:
        p = QPainter(pm)
        p.fillRect(0, 0, pm.width(), 6, QColor(color))
        if text:
            p.fillRect(0, pm.height() - 20, pm.width(), 20, QColor(0, 0, 0, 160))
            p.setPen(Qt.white)
            p.drawText(6, pm.height() - 6, text)
        p.end()
    return pm


# ---------------------------------------------------------------- lista de videos con arrastrar y soltar
class VideoList(QListWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            paths = []
            for u in e.mimeData().urls():
                p = u.toLocalFile()
                if os.path.isdir(p):
                    paths += [os.path.join(p, f) for f in sorted(os.listdir(p))]
                else:
                    paths.append(p)
            self.add_paths(paths)
            e.acceptProposedAction()
        else:
            super().dropEvent(e)

    def paths(self) -> list[str]:
        return [self.item(i).data(Qt.UserRole) for i in range(self.count())]

    def add_paths(self, paths):
        have = set(self.paths())
        for p in paths:
            if p.lower().endswith(VIDEO_EXT) and p not in have:
                it = QListWidgetItem(os.path.basename(p))
                it.setToolTip(p)
                it.setData(Qt.UserRole, p)
                self.addItem(it)
                have.add(p)
        self.changed.emit()


# ---------------------------------------------------------------- ventana principal
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Video Collage – historias con escenas parecidas  v{__version__}")
        self.resize(1300, 820)
        self.scenes = None
        self.analyzed_for = None
        self._thread = None
        self._stop_at = None

        # --- columna izquierda: videos y ajustes
        self.videos = VideoList()
        self.videos.changed.connect(self._update_buttons)
        b_add = QPushButton("➕ Agregar videos…")
        b_add.clicked.connect(self._add_videos)
        b_del = QPushButton("Quitar")
        b_del.clicked.connect(self._remove_videos)
        row = QHBoxLayout()
        row.addWidget(b_add)
        row.addWidget(b_del)
        g_vid = QGroupBox("1 · Videos  (también puedes arrastrarlos aquí)")
        lv = QVBoxLayout(g_vid)
        lv.addWidget(self.videos)
        lv.addLayout(row)

        g_set = QGroupBox("2 · Ajustes de la historia")
        form = QFormLayout(g_set)
        self.dur = QDoubleSpinBox(); self.dur.setRange(5, 3600); self.dur.setValue(60); self.dur.setSuffix(" s")
        self.clip = QDoubleSpinBox(); self.clip.setRange(0.5, 30); self.clip.setValue(3); self.clip.setSingleStep(0.5); self.clip.setSuffix(" s")
        self.sens = QSlider(Qt.Horizontal); self.sens.setRange(0, 100); self.sens.setValue(50)
        self.mix = QSlider(Qt.Horizontal); self.mix.setRange(0, 100); self.mix.setValue(70)
        self.chap = QDoubleSpinBox(); self.chap.setDecimals(0); self.chap.setRange(1, 30); self.chap.setValue(4)
        self.chap_on = QCheckBox("Fijar"); self.chap_on.setToolTip("Si no lo marcas, se decide solo según el contenido")
        self.chap_on.toggled.connect(self.chap.setEnabled); self.chap.setEnabled(False)
        chrow = QHBoxLayout(); chrow.addWidget(self.chap_on); chrow.addWidget(self.chap, 1)
        self.mode = QComboBox()
        self.mode.addItem("Visual (color y composición)", "visual")
        self.mode.addItem("Semántico con IA (contenido)", "semantico")
        if not features.clip_available():
            self.mode.model().item(1).setEnabled(False)
            self.mode.setItemText(1, "Semántico con IA (instala torch + open_clip_torch)")
        self.mode.currentIndexChanged.connect(self._update_buttons)
        self.theme = QLineEdit(); self.theme.setPlaceholderText("ej.: un día en la playa, atardecer…")
        form.addRow("Duración total", self.dur)
        form.addRow("Máx. por clip", self.clip)
        form.addRow("Sensibilidad de cortes", self.sens)
        form.addRow("Alternar entre videos", self.mix)
        form.addRow("Nº de capítulos", chrow)
        form.addRow("Comparar por", self.mode)
        form.addRow("Tema (opcional)", self.theme)

        g_vlog = QGroupBox("Vlogs y voz")
        fv = QFormLayout(g_vlog)
        self.respect = QCheckBox("No cortar frases (cortar en las pausas)"); self.respect.setChecked(True)
        self.do_tr = QCheckBox("Transcribir lo que dicen (Whisper)")
        self.wmodel = QComboBox(); self.wmodel.addItems(list(transcribe.MODELS)); self.wmodel.setCurrentIndex(1)
        self.wlang = QComboBox(); self.wlang.addItems(list(transcribe.LANGUAGES)); self.wlang.setCurrentIndex(1)
        if not transcribe.available():
            self.do_tr.setEnabled(False)
            self.do_tr.setText("Transcribir (instala faster-whisper)")
        self.do_tr.toggled.connect(self._update_buttons)
        self.topic = QSlider(Qt.Horizontal); self.topic.setRange(0, 100); self.topic.setValue(60)
        self.topic.setToolTip("Izquierda: junta escenas que se VEN parecidas.\nDerecha: junta escenas donde se HABLA de lo mismo.")
        trow = QHBoxLayout(); trow.addWidget(QLabel("imagen")); trow.addWidget(self.topic, 1); trow.addWidget(QLabel("tema"))
        self.rhythm = QSlider(Qt.Horizontal); self.rhythm.setRange(0, 100); self.rhythm.setValue(50)
        self.rhythm.setToolTip("Premia alternar persona hablando a cámara con tomas de ambiente")
        fv.addRow(self.respect)
        fv.addRow(self.do_tr)
        fv.addRow("Modelo de voz", self.wmodel)
        fv.addRow("Idioma", self.wlang)
        fv.addRow("Agrupar por", trow)
        fv.addRow("Alternar caras/ambiente", self.rhythm)

        self.g_one = QGroupBox("Que parezca grabado por una sola persona")
        self.g_one.setCheckable(True); self.g_one.setChecked(False)
        self.g_one.setToolTip("Una persona narra (sale a cámara y se escucha su voz).\n"
                              "Los otros vlogs aportan tomas de apoyo, sin su cara ni su voz.")
        fo1 = QFormLayout(self.g_one)
        self.narr = QComboBox()
        self.broll = QSlider(Qt.Horizontal); self.broll.setRange(10, 80); self.broll.setValue(45)
        self.broll.setToolTip("Cuánto del video final son tomas de los otros vlogs")
        self.vo = QCheckBox("Voz del narrador sobre las otras tomas"); self.vo.setChecked(True)
        self.clean = QCheckBox("Limpiar ruido de fondo del audio"); self.clean.setChecked(True)
        fo1.addRow("Narrador", self.narr)
        fo1.addRow("Tomas de apoyo", self.broll)
        fo1.addRow("", self.vo)
        fo1.addRow("", self.clean)
        self.videos.changed.connect(self._refresh_narrators)
        self._refresh_narrators()

        g_out = QGroupBox("3 · Exportar")
        fo = QFormLayout(g_out)
        self.res = QComboBox(); self.res.addItems(list(RESOLUTIONS))
        self.fill = QCheckBox("Recortar para llenar el cuadro"); self.fill.setChecked(True)
        self.fade = QDoubleSpinBox(); self.fade.setRange(0, 2); self.fade.setValue(0.25); self.fade.setSingleStep(0.05); self.fade.setSuffix(" s")
        self.music = QLineEdit(); self.music.setPlaceholderText("sin música")
        b_mus = QPushButton("…"); b_mus.setFixedWidth(32); b_mus.clicked.connect(self._pick_music)
        mrow = QHBoxLayout(); mrow.addWidget(self.music); mrow.addWidget(b_mus)
        self.ovol = QSlider(Qt.Horizontal); self.ovol.setRange(0, 100); self.ovol.setValue(100)
        self.duck = QCheckBox("Bajar la música cuando hablan"); self.duck.setChecked(True)
        self.norm = QCheckBox("Igualar volumen entre clips"); self.norm.setChecked(True)
        self.subs = QComboBox()
        self.subs.addItem("No", "no")
        self.subs.addItem("Archivo .srt aparte", "archivo")
        self.subs.addItem("Dentro del video (quemados) + .srt", "quemados")
        self.subs.setCurrentIndex(1)
        self.cmode = QComboBox()
        for k, v in color.MODES.items():
            self.cmode.addItem(v, k)
        self.cmode.setCurrentIndex(1)
        self.cref = QComboBox()
        self.cstr = QSlider(Qt.Horizontal); self.cstr.setRange(20, 100); self.cstr.setValue(85)
        self.style = QComboBox(); self.style.addItems(list(color.STYLES))
        self.b_cprev = QPushButton("👁 Ver antes / después"); self.b_cprev.clicked.connect(self._color_preview)
        self.cmode.currentIndexChanged.connect(self._update_buttons)
        self.videos.changed.connect(self._refresh_cref)
        self._refresh_cref()
        fo.addRow("Igualar colores", self.cmode)
        fo.addRow("Referencia", self.cref)
        fo.addRow("Intensidad", self.cstr)
        fo.addRow("Estilo de color", self.style)
        fo.addRow("", self.b_cprev)
        fo.addRow("Resolución", self.res)
        fo.addRow("", self.fill)
        fo.addRow("Fundido entre clips", self.fade)
        fo.addRow("", self.norm)
        fo.addRow("Subtítulos", self.subs)

        self.b_analyze = QPushButton("🔍  Analizar y armar historia")
        self.b_analyze.setMinimumHeight(38)
        self.b_analyze.clicked.connect(self._analyze)
        self.b_remix = QPushButton("🔀  Otra versión (sin volver a analizar)")
        self.b_remix.clicked.connect(self._remix)
        self._variation = 0
        self.b_quick = QPushButton("⚡ Vista previa rápida (con música)")
        self.b_quick.setToolTip("Genera un video pequeño en pocos segundos para revisar ritmo y colores")
        self.b_quick.clicked.connect(self._quick_preview)
        self.b_export = QPushButton("💾  Exportar video…")
        self.b_export.setMinimumHeight(38)
        self.b_export.clicked.connect(self._export)

        g_mus = QGroupBox("Música y ritmo")
        fm = QFormLayout(g_mus)
        self.beat_on = QCheckBox("Cortar al ritmo de la música"); self.beat_on.setChecked(True)
        self.beat_every = QComboBox(); self.beat_every.addItems(list(beats.EVERY))
        self.flash = QCheckBox("Flash blanco en los golpes fuertes")
        self.bpm_label = QLabel("")
        self.bpm_label.setStyleSheet("color: gray")
        for w_ in (self.beat_on, self.flash):
            w_.toggled.connect(self._beat_settings_changed)
        self.beat_every.currentIndexChanged.connect(self._beat_settings_changed)
        self.music.textChanged.connect(self._beat_settings_changed)
        fm.addRow("Canción", mrow)
        fm.addRow("", self.bpm_label)
        fm.addRow("", self.beat_on)
        fm.addRow("Cambiar de clip", self.beat_every)
        fm.addRow("", self.flash)
        fm.addRow("Volumen de las voces", self.ovol)
        fm.addRow("", self.duck)

        self.b_save = QPushButton("Guardar proyecto…"); self.b_save.clicked.connect(self._save_project)
        self.b_open = QPushButton("Abrir proyecto…"); self.b_open.clicked.connect(self._open_project)
        prow = QHBoxLayout(); prow.addWidget(self.b_open); prow.addWidget(self.b_save)

        inner = QWidget()
        ll = QVBoxLayout(inner)
        ll.addWidget(g_vid, 2)
        ll.addWidget(g_set)
        ll.addWidget(g_vlog)
        ll.addWidget(self.g_one)
        ll.addWidget(g_mus)
        ll.addWidget(g_out)
        ll.addWidget(self.b_analyze)
        ll.addWidget(self.b_remix)
        ll.addWidget(self.b_quick)
        ll.addWidget(self.b_export)
        ll.addLayout(prow)
        from PySide6.QtWidgets import QScrollArea
        left = QScrollArea(); left.setWidgetResizable(True); left.setWidget(inner)
        left.setMinimumWidth(400)

        # --- derecha: storyboard + vista previa
        self.board = QListWidget()
        self.board.setViewMode(QListView.IconMode)
        self.board.setIconSize(QSize(192, 108))
        self.board.setGridSize(QSize(208, 150))
        self.board.setResizeMode(QListView.Adjust)
        self.board.setMovement(QListView.Snap)
        self.board.setDragDropMode(QAbstractItemView.InternalMove)
        self.board.setDefaultDropAction(Qt.MoveAction)
        self.board.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.board.setWordWrap(True)
        self.board.itemDoubleClicked.connect(self._preview_item)
        self.board.model().rowsMoved.connect(lambda *a: QTimer.singleShot(0, self._refit_board))
        QShortcut(QKeySequence.Delete, self.board, activated=self._remove_clips)
        self.summary = QLabel("Agrega videos y pulsa «Analizar».")
        hint = QLabel("Arrastra para reordenar · Supr para quitar · doble clic para ver")
        hint.setStyleSheet("color: gray")
        b_rm = QPushButton("Quitar seleccionados"); b_rm.clicked.connect(self._remove_clips)
        b_play = QPushButton("▶ Ver historia"); b_play.clicked.connect(self._play_all)
        top = QHBoxLayout(); top.addWidget(self.summary, 1); top.addWidget(b_play); top.addWidget(b_rm)
        bwrap = QWidget(); bl = QVBoxLayout(bwrap); bl.setContentsMargins(0, 0, 0, 0)
        self.said = QLabel(""); self.said.setWordWrap(True)
        self.said.setStyleSheet("padding:6px; background: palette(alternate-base); border-radius:4px")
        self.said.setVisible(False)
        self.board.currentItemChanged.connect(self._show_said)
        bl.addLayout(top); bl.addWidget(self.board, 1); bl.addWidget(self.said); bl.addWidget(hint)

        right = QSplitter(Qt.Vertical)
        right.addWidget(bwrap)
        self.player = None
        self._pending_seek = None
        self._queue: list[Clip] = []
        if HAS_PLAYER:
            self.vw = QVideoWidget()
            self.vw.setMinimumHeight(220)
            right.addWidget(self.vw)
            right.setSizes([520, 300])

        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumHeight(110)
        self.bar = QProgressBar(); self.bar.setRange(0, 1000)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([380, 920])
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.addWidget(split, 1)
        cl.addWidget(self.bar)
        cl.addWidget(self.log)
        self.setCentralWidget(central)
        self._update_buttons()

    # ---------------------------------------------------------------- utilidades
    def _log(self, msg):
        self.log.appendPlainText(msg)

    def _busy(self) -> bool:
        return self._thread is not None

    def _update_buttons(self):
        busy = self._busy()
        self.b_analyze.setEnabled(not busy and self.videos.count() > 0)
        self.b_remix.setEnabled(not busy and self.scenes is not None)
        self.b_export.setEnabled(not busy and self.board.count() > 0)
        if hasattr(self, "b_quick"):
            self.b_quick.setEnabled(not busy and self.board.count() > 0)
            has_m = bool(self.music.text().strip())
            self.beat_on.setEnabled(has_m)
            self.beat_every.setEnabled(has_m and self.beat_on.isChecked())
            self.flash.setEnabled(has_m and self.beat_on.isChecked())
        tr = self.do_tr.isChecked()
        self.theme.setEnabled(self.mode.currentData() == "semantico" or tr)
        self.wmodel.setEnabled(tr); self.wlang.setEnabled(tr); self.topic.setEnabled(tr)
        self.b_save.setEnabled(not busy and self.board.count() > 0)
        if hasattr(self, "cref"):
            self.cref.setEnabled(self.cmode.currentData() == "video")
            self.cstr.setEnabled(self.cmode.currentData() != "no")
            self.b_cprev.setEnabled(not busy and self.board.count() > 0)
        self.b_open.setEnabled(not busy)

    def _run(self, fn, on_done, *args, **kw):
        self._thread = QThread()
        self._worker = Worker(fn, *args, **kw)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.log.connect(self._log)
        self._on_done_cb = on_done
        self._worker.progress.connect(self._on_progress)
        self._worker.done.connect(self._on_done)
        self._worker.failed.connect(self._failed)
        for sig in (self._worker.done, self._worker.failed):
            sig.connect(self._thread.quit)
        self._thread.finished.connect(self._finished)
        self._thread.start()
        self._update_buttons()

    # Slots como métodos para que Qt los ejecute en el hilo de la interfaz
    def _on_progress(self, p):
        self.bar.setValue(int(p * 1000))

    def _on_done(self, res):
        self._on_done_cb(res)

    def _finished(self):
        self._thread.deleteLater()
        self._thread = None
        self._update_buttons()

    def _failed(self, msg):
        self._log("ERROR: " + msg.splitlines()[0])
        QMessageBox.critical(self, "Error", msg[:2000])

    # ---------------------------------------------------------------- acciones
    def _add_videos(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Elegir videos", "", "Videos (" + " ".join("*" + e for e in VIDEO_EXT) + ");;Todos (*)")
        self.videos.add_paths(files)

    def _remove_videos(self):
        for it in self.videos.selectedItems():
            self.videos.takeItem(self.videos.row(it))
        self._update_buttons()

    def _pick_music(self):
        f, _ = QFileDialog.getOpenFileName(self, "Música", "", "Audio (*.mp3 *.wav *.m4a *.aac *.ogg *.flac);;Todos (*)")
        if f:
            self.music.setText(f)

    def _analyze(self):
        vids = self.videos.paths()
        opts = AnalysisOptions(sensitivity=self.sens.value() / 100, mode=self.mode.currentData(),
                               respect_speech=self.respect.isChecked(), transcribe=self.do_tr.isChecked(),
                               whisper_model=transcribe.MODELS[self.wmodel.currentText()],
                               language=transcribe.LANGUAGES[self.wlang.currentText()],
                               clip_len=self.clip.value())
        key = (tuple(vids), opts.key())
        self._opts = opts
        if self.scenes is not None and key == self.analyzed_for:
            self._build()
            return
        self.log.clear()
        self._variation = 0

        def done(scenes):
            self.scenes = scenes
            self.analyzed_for = key
            self._log(f"Total: {len(scenes)} escenas.")
            self._build()

        self._run(analyze, done, vids, opts)

    def _refresh_narrators(self):
        cur = self.narr.currentData()
        self.narr.clear()
        self.narr.addItem("Automático (quien más habla a cámara)", None)
        for p in self.videos.paths():
            self.narr.addItem(os.path.basename(p), p)
        i = self.narr.findData(cur)
        if i >= 0:
            self.narr.setCurrentIndex(i)

    def _refresh_cref(self):
        cur = self.cref.currentData()
        self.cref.clear()
        self.cref.addItem("Narrador (o el primer video)", None)
        for p in self.videos.paths():
            self.cref.addItem(os.path.basename(p), p)
        i = self.cref.findData(cur)
        if i >= 0:
            self.cref.setCurrentIndex(i)

    def _color_settings(self):
        mode = self.cmode.currentData()
        ref = self.cref.currentData()
        if ref is None:
            narr = getattr(self, "_narr_set", None)
            ref_set = set(narr) if narr else ({self._clips()[0].scene.video} if self.board.count() else set())
        else:
            ref_set = {os.path.abspath(ref)}
        return dict(color_mode=mode, color_ref=ref_set, color_strength=self.cstr.value() / 100,
                    style=self.style.currentText())

    def _color_preview(self):
        clips = self._clips()
        if not clips:
            return
        cs = self._color_settings()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            pairs = color.preview(clips, cs["color_mode"], cs["color_ref"], cs["color_strength"], cs["style"])
        finally:
            QApplication.restoreOverrideCursor()
        from PySide6.QtWidgets import QDialog, QGridLayout
        dlg = QDialog(self)
        dlg.setWindowTitle("Colores: antes / después")
        grid = QGridLayout(dlg)
        h1, h2 = QLabel("<b>Antes</b>"), QLabel("<b>Después</b>")
        grid.addWidget(h1, 0, 1, Qt.AlignCenter)
        grid.addWidget(h2, 0, 2, Qt.AlignCenter)
        for r, (c, a, b) in enumerate(pairs, 1):
            grid.addWidget(QLabel(c.scene.video_name), r, 0)
            for col, img in ((1, a), (2, b)):
                lb = QLabel()
                lb.setPixmap(bgr_to_pixmap(img, 256, 144))
                grid.addWidget(lb, r, col)
        dlg.exec()

    def _narrators(self):
        if not self.g_one.isChecked() or self.scenes is None:
            return None
        if len({s.video for s in self.scenes}) < 2:
            return None
        v = self.narr.currentData()
        if v is None:
            from .onecreator import guess_narrator
            v = guess_narrator(self.scenes)
            self._log(f"Narrador elegido automáticamente: {os.path.basename(v)}")
        return {os.path.abspath(v)}

    def _remix(self):
        self._variation += 1
        self._build()

    def _build(self):
        if self.scenes is None:
            return
        mode = self._opts.mode
        theme = self.theme.text().strip() or None
        self._narr_set = self._narrators()
        try:
            clips = make_story(self.scenes, theme=theme, mode=mode, narrators=self._narr_set,
                               voiceover=self.vo.isChecked(), broll=self.broll.value() / 100, log=self._log, target_duration=self.dur.value(),
                               clip_len=self.clip.value(), mix=self.mix.value() / 100,
                               chapters=int(self.chap.value()) if self.chap_on.isChecked() else None,
                               variation=self._variation,
                               topic_weight=self.topic.value() / 100 if self.do_tr.isChecked() else 0.0,
                               rhythm=self.rhythm.value() / 100, respect_speech=self._opts.respect_speech)
        except Exception as e:
            self._failed(f"{e}\n\n{traceback.format_exc()}")
            return
        clips = self._beat_fit(clips)
        self._fill_board(clips)
        self._log(f"Historia armada: {len(clips)} clips.")

    def _fill_board(self, clips):
        self.board.clear()
        for c in clips:
            color = CHAPTER_COLORS[c.chapter % len(CHAPTER_COLORS)]
            title = f"Cap. {c.chapter + 1}" + (f" · {c.chapter_title}" if c.chapter_title else "")
            if c.scene.talking_head:
                title = "🗣 " + title
            if c.audio_video:
                title = "🎙 " + title
            elif c.audio_mute:
                title = "🔇 " + title
            pm = bgr_to_pixmap(c.scene.thumb, color=color, text=title)
            said = clip_text(c)
            it = QListWidgetItem(QIcon(pm), f"{c.scene.video_name}\n{fmt_time(c.start)} · {c.duration:.1f}s")
            it.setToolTip(f"{c.scene.video}\n{fmt_time(c.start)} – {fmt_time(c.end)}\n"
                          f"Parecido con el anterior: {max(0, c.link) * 100:.0f}%"
                          + (f"\n\n«{said}»" if said else ""))
            it.setData(Qt.UserRole, c)
            self.board.addItem(it)
        self._update_summary()
        self._update_buttons()

    def _show_said(self, it, *_):
        if it is None:
            self.said.setVisible(False)
            return
        t = clip_text(it.data(Qt.UserRole))
        self.said.setText(f"<i>«{t}»</i>" if t else "")
        self.said.setVisible(bool(t))

    def _clips(self) -> list[Clip]:
        return [self.board.item(i).data(Qt.UserRole) for i in range(self.board.count())]

    def _update_summary(self, *a):
        cl = self._clips()
        if cl:
            self.summary.setText(f"<b>{len(cl)} clips</b> · {sum(c.duration for c in cl):.1f} s · "
                                 f"{len({c.chapter for c in cl})} capítulos · {len({c.scene.video for c in cl})} videos")

    def _remove_clips(self):
        for it in self.board.selectedItems():
            self.board.takeItem(self.board.row(it))
        self._refit_board()
        self._update_summary()
        self._update_buttons()

    # ---------------------------------------------------------------- ritmo
    def _beat_active(self) -> bool:
        return self.beat_on.isChecked() and bool(self.music.text().strip())

    def _beat_info(self):
        music = self.music.text().strip()
        if not music or not os.path.exists(music):
            return None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            info = beats.analyze_music(music)
            self.bpm_label.setText(f"{info.bpm:.0f} BPM · {len(info.beats)} golpes · {info.duration:.0f} s")
            return info
        except Exception as e:
            self.bpm_label.setText(f"No se pudo analizar la música: {e}")
            return None
        finally:
            QApplication.restoreOverrideCursor()

    def _beat_fit(self, clips):
        if not self._beat_active():
            for c in clips:  # volver a la duración natural
                if c.want is not None and abs(c.duration - c.want) > 1e-3:
                    mid = (c.start + c.end) / 2
                    a = min(max(c.scene.start, mid - c.want / 2), max(c.scene.start, c.scene.end - c.want))
                    c.start, c.end = a, min(c.scene.end, a + c.want)
                c.flash = False
            return clips
        info = self._beat_info()
        if info is None:
            return clips
        every = beats.EVERY[self.beat_every.currentText()]
        fitted = beats.fit_clips(clips, info, every=every, flash=self.flash.isChecked())
        if len(fitted) < len(clips):
            self._log(f"Al ritmo: se quitaron {len(clips) - len(fitted)} clips demasiado cortos para un golpe.")
        return fitted

    def _refit_board(self):
        if self.board.count() == 0:
            return
        sel = self.board.currentRow()
        clips = self._beat_fit(self._clips())
        self._fill_board(clips)
        if 0 <= sel < self.board.count():
            self.board.setCurrentRow(sel)

    def _beat_settings_changed(self, *a):
        self._update_buttons()
        if self._busy():
            return
        if self.music.text().strip():
            self._beat_info()
        else:
            self.bpm_label.setText("")
        if self.board.count():
            self._refit_board()

    def _render_kwargs(self):
        music = self.music.text().strip() or None
        narr = getattr(self, "_narr_set", None)
        return dict(fade=0.0 if self._beat_active() else self.fade.value(), fill=self.fill.isChecked(),
                    music=music, original_volume=(self.ovol.value() / 100) if music else 1.0,
                    normalize=self.norm.isChecked(), duck=self.duck.isChecked(),
                    subtitles=self.subs.currentData(), clean_audio=bool(narr) and self.clean.isChecked(),
                    **self._color_settings())

    def _quick_preview(self):
        self._refit_board()
        clips = self._clips()
        import tempfile
        out = os.path.join(tempfile.gettempdir(), "videocollage_vista_previa.mp4")
        W, H = RESOLUTIONS[self.res.currentText()]
        k = 360 / min(W, H)
        size = (int(W * k) // 2 * 2, int(H * k) // 2 * 2)
        kw = self._render_kwargs()
        kw["subtitles"] = "quemados" if kw["subtitles"] == "quemados" else "no"

        def job(log, progress):
            log("Generando vista previa rápida…")
            return render(clips, out, size=size, quick=True, log=log, progress=progress, **kw)

        def done(path):
            self._log("Vista previa lista.")
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

        self._run(job, done)

    def _export(self):
        clips = self._clips()
        out, _ = QFileDialog.getSaveFileName(self, "Guardar collage", "historia.mp4", "MP4 (*.mp4)")
        if not out:
            return
        if not out.lower().endswith(".mp4"):
            out += ".mp4"
        self._refit_board()
        clips = self._clips()
        kw = self._render_kwargs()

        def job(log, progress):
            log(f"Exportando {len(clips)} clips…")
            return render(clips, out, size=RESOLUTIONS[self.res.currentText()], log=log, progress=progress, **kw)

        def done(path):
            self._log(f"Listo: {path}")
            if QMessageBox.question(self, "Listo", f"Video guardado en:\n{path}\n\n¿Abrirlo?") == QMessageBox.Yes:
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))

        self._run(job, done)

    # ---------------------------------------------------------------- proyectos
    def _save_project(self):
        out, _ = QFileDialog.getSaveFileName(self, "Guardar proyecto", "historia.vcollage",
                                             "Proyecto Video Collage (*.vcollage)")
        if not out:
            return
        if not out.endswith(".vcollage"):
            out += ".vcollage"
        narr = getattr(self, "_narr_set", None)
        data = {"version": 1, "videos": self.videos.paths(), "narradores": sorted(narr) if narr else [],
                "musica": self.music.text().strip(),
                "clips": [c.to_dict() for c in self._clips()]}
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        self._log(f"Proyecto guardado: {out}")

    def _open_project(self):
        f, _ = QFileDialog.getOpenFileName(self, "Abrir proyecto", "", "Proyecto Video Collage (*.vcollage)")
        if not f:
            return
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            clips = load_clips(data["clips"])
        except Exception as e:
            self._failed(f"No se pudo abrir el proyecto: {e}")
            return
        self.videos.clear()
        self.videos.add_paths(data.get("videos", []))
        self.scenes = None
        self._narr_set = set(data.get("narradores", [])) or None
        if data.get("musica"):
            self.music.blockSignals(True)
            self.music.setText(data["musica"])
            self.music.blockSignals(False)
        self._fill_board(clips)
        missing = {c["video"] for c in data["clips"]} - {c.scene.video for c in clips}
        self._log(f"Proyecto abierto: {len(clips)} clips." +
                  (f" Faltan {len(missing)} videos: {', '.join(missing)}" if missing else ""))

    # ---------------------------------------------------------------- vista previa
    def _preview_item(self, it):
        self._play([it.data(Qt.UserRole)])

    def _play_all(self):
        sel = self.board.selectedItems()
        start = self.board.row(sel[0]) if sel else 0
        self._play(self._clips()[start:])

    def _ensure_player(self):
        # Se crea al primer uso: así la app abre aunque el sistema no tenga audio
        if self.player is None:
            self.player = QMediaPlayer(self)
            self.player.setVideoOutput(self.vw)
            if os.environ.get("VIDEOCOLLAGE_NO_AUDIO") != "1":
                self.audio = QAudioOutput(self)
                self.player.setAudioOutput(self.audio)
            self.player.positionChanged.connect(self._on_pos)
            self.player.mediaStatusChanged.connect(self._on_status)

    def _play(self, clips):
        if not HAS_PLAYER or not clips:
            return
        self._ensure_player()
        self._queue = list(clips)
        self._next_clip()

    def _next_clip(self):
        if not self._queue:
            self.player.pause()
            self._stop_at = None
            return
        c = self._queue.pop(0)
        self._stop_at = c.end * 1000
        if getattr(self, "audio", None) is not None:
            # En la vista previa no se puede poner la voz en off: al menos no se oye al otro vlogger
            self.audio.setMuted(bool(c.audio_mute or c.audio_video))
        url = QUrl.fromLocalFile(c.scene.video)
        if self.player.source() != url:
            self._pending_seek = int(c.start * 1000)
            self.player.setSource(url)
        else:
            self.player.setPosition(int(c.start * 1000))
        self.player.play()

    def _on_status(self, st):
        if self._pending_seek is not None and st in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            self.player.setPosition(self._pending_seek)
            self._pending_seek = None
        if st == QMediaPlayer.EndOfMedia:
            self._next_clip()

    def _on_pos(self, pos):
        if self._stop_at is not None and self._pending_seek is None and pos >= self._stop_at:
            self._next_clip()


def clip_text(c: Clip) -> str:
    return " ".join(w for _, _, w in c.subtitle_words()).replace("  ", " ").strip()


def load_clips(items: list[dict]) -> list[Clip]:
    """Reconstruye los clips de un proyecto guardado (leyendo una miniatura de cada uno)."""
    from .scenes import Scene
    out = []
    for d in items:
        if not os.path.exists(d["video"]):
            continue
        cap = cv2.VideoCapture(d["video"])
        cap.set(cv2.CAP_PROP_POS_MSEC, (d["start"] + d["end"]) / 2 * 1000)
        ok, fr = cap.read()
        cap.release()
        thumb = cv2.resize(fr, (320, 180)) if ok else np.zeros((180, 320, 3), np.uint8)
        sc = Scene(video=d["video"], start=d["scene_start"], end=d["scene_end"], keyframes=[thumb])
        sc.thumb = thumb
        sc.segments = d.get("segments", [])
        sc.face = d.get("face", 0.0)
        c = Clip(sc, d["start"], d["end"], d["chapter"], d.get("link", 0.0), d.get("chapter_title", ""))
        c.audio_video, c.audio_start = d.get("audio_video"), d.get("audio_start")
        c.audio_mute, c.audio_segments = d.get("audio_mute", False), d.get("audio_segments")
        c.want, c.flash = d.get("want"), d.get("flash", False)
        out.append(c)
    return out


def main():
    if "--sin-vista-previa" in sys.argv:
        global HAS_PLAYER
        HAS_PLAYER = False
        sys.argv.remove("--sin-vista-previa")
    app = QApplication(sys.argv)
    app.setApplicationName("Video Collage")
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        w.videos.add_paths(sys.argv[1:])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
