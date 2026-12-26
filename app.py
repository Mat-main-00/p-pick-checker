"""
2026-12-26
P pick checker

GUI to visually check and correct P-wave picks made from theoretical travel times and
automatic picking, and to mark each record as accept / reject.

Usage:
    uv run python app.py -i <base.csv> [-o <checked.csv>] [options]
    (if -o is omitted, choose the output file with Browse… / Save in the GUI)
    With --list <ids.csv>, only the records whose smrec_id is listed in that CSV (e.g.
    reject candidates) are shown, in the order of the list.
    0 / 1 writes the decision and the "checked in this list" mark (checked_list column)
    and moves on to the next record in the list.
    The next run with the same list starts at the first record without the mark

Key bindings (disabled while typing in a text field):
    0 / 1         accept / reject and go to the next record (cannot accept without a P position)
    F / B         next / previous record (the decision is not changed)
    N             next unchecked record (with --list: the next one without 0/1 in that list)
    M             next record with a comment (skips the others, wraps around; Shift+M: backwards)
    G             go to a given smrec_id (or #position)
    X             go to the P position field (Enter / Esc to return)
    V             go to the cut-off time field (drops the tail); Shift+double-click also sets it
    I             go to the comment box (Enter / Esc to return; no line breaks in a comment)
    ← / →         move the P position by 1 sample (Shift: 10, Ctrl: 100 samples)
    double-click  set the P position to the clicked time
    C             adopt the automatic pick (records held for review: highest-score candidate) as the P position
    D / Delete    clear the P position (Shift+D clears the cut)
    Z             zoom in around the P position (--zoom-window seconds)
    A / S         zoom in / out around the P position (the center of the view if there is none)
    Q / W         zoom in / out around the center of the view
    Y             refit the amplitude axis to the time range currently shown
    E             toggle raw / band-pass filtered waveforms (cutoff frequencies: fields below the plots)
    T / U         show / hide the theoretical P/S lines / the search-range and input-window bands
    R             reset the view range
    Ctrl+S        save to the CSV (a dialog opens if the output file is not set)
    Ctrl+Shift+S  choose the output file in a dialog and save (same as the Browse… button)
    Ctrl+O        open an existing result CSV and continue from it (same as Open results…)
    H / F1        help
    Esc           quit (asks for confirmation if there are unsaved changes)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import html
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq

from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtGui import QDoubleValidator, QFont, QGuiApplication, QTextCursor
from PySide6.QtCore import QEvent, Qt
import pyqtgraph as pg

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import knet_ascii_reader

import geodesy
import smoothing
from butterworth import band_pass_filter
from check_table import (
    EQ_TYPE_NAME,
    NETWORK_NAME,
    P_STATUS_ALL,
    Dataset,
    component_files,
    index_to_sec,
    sec_to_index,
)


COMPS = ("NS", "EW", "UD")
COMP_COLOR = {"NS": (0, 0, 255), "EW": (255, 0, 0), "UD": (0, 160, 0)}

# Colors of the lines and bands
COLOR_MANUAL = (160, 0, 160)  # manual P position: purple, dashed
COLOR_AUTO = (255, 140, 0)  # automatic pick: orange, solid
COLOR_CAND = (255, 140, 0)  # candidate: orange, dotted
COLOR_THEORY = (110, 110, 110)  # theoretical P/S: gray
COLOR_CUT = (0, 0, 0)  # cut position: black, dashed; the rest is shaded light red
BRUSH_CUT = (255, 0, 0, 18)
WIDTH_PICK = 3.0  # line width of manual / auto / candidate
WIDTH_THEORY = 1.5  # line width of theoretical P/S
X_MARGIN = 0.02  # margin on each side in the full view (ratio to record length), to show how the record starts
# Bands: the search range always lies inside the input window, so the input window is
# light gray and the search range blue, to read as "blue inside gray" (with yellow +
# blue the overlap looked gray and was confusing)
BRUSH_SEARCH = (
    70,
    130,
    255,
    60,
)  # candidate search range (theoretical P ±10 s ∩ record ∩ real-waveform part of the input window)
BRUSH_WINDOW = (
    0,
    0,
    0,
    22,
)  # real-waveform part of the model input (p_window_start_s – p_window_end_s)
BANDPASS_DEFAULT = (
    0.1,
    20.0,
)  # default band-pass cutoff frequencies [Hz] (low, high); can be changed in the GUI

STATUS_COLOR = {
    "picked": "#1a9e1a",
    "review_edge": "#d08000",
    "review_multiple": "#d08000",
    "no_peak": "#b00000",
    "no_search_overlap": "#b00000",
    "error": "#b00000",
}

HELP_TEXT = __doc__.split("Key bindings", 1)[1] if __doc__ else ""


def fmt(v, nd: int = 2, unit: str = "") -> str:
    """For display. A missing value becomes '-'."""
    if v is None:
        return "-"
    try:
        if pd.isna(v):
            return "-"
    except (TypeError, ValueError):
        pass
    if isinstance(v, (float, np.floating)):
        s = f"{float(v):.{nd}f}"
    else:
        s = str(v)
    if s == "":
        return "-"
    return html.escape(s) + (f" {unit}" if unit else "")


def table_html(rows) -> str:
    cells = "".join(
        f"<tr><td style='padding-right:14px; color:#444;'>{html.escape(k)}</td>"
        f"<td>{v}</td></tr>"
        for k, v in rows
    )
    return f"<table cellspacing='0' cellpadding='1'>{cells}</table>"


class Record:
    """Waveforms of one record (3 components).

    A component that could not be read is None, and the reason goes into errors.
    """

    def __init__(self, files: dict[str, Path]):
        self.files = files
        self.waves: dict[str, np.ndarray | None] = {}
        self.errors: dict[str, str] = {}
        self.header: dict | None = (
            None  # header of the first readable component (read_ascii's header_info)
        )
        self.fs: float | None = None

        for c in COMPS:
            try:
                wave, info = knet_ascii_reader.read_ascii(files[c])
            except Exception as e:  # missing file, invalid format, etc.
                self.waves[c] = None
                self.errors[c] = f"{type(e).__name__}: {e}"
                continue
            fs = float(info["Sampling Freq(Hz)"])
            if self.header is None:
                self.header = info
                self.fs = fs
            elif not math.isclose(fs, self.fs):
                # Components with different sampling frequencies cannot share one time
                # axis, so this component is treated as unreadable
                self.errors[c] = (
                    f"ValueError: sampling frequency {fs:g} Hz differs from {self.fs:g} Hz"
                )
                self.waves[c] = None
                continue
            self.waves[c] = wave

    @property
    def ok(self) -> bool:
        return self.fs is not None and any(w is not None for w in self.waves.values())

    @property
    def n_max(self) -> int:
        return max((len(w) for w in self.waves.values() if w is not None), default=0)

    @property
    def t_last(self) -> float:
        """Time of the last sample of the longest component [s]."""
        if not self.ok or self.n_max == 0:
            return 0.0
        return (self.n_max - 1) / self.fs

    @property
    def ymax(self) -> float:
        m = max(
            (float(np.abs(w).max()) for w in self.waves.values() if w is not None),
            default=1.0,
        )
        if m <= 0.0 or not np.isfinite(m):
            m = 1.0
        return m * 1.05


class Main(QMainWindow):
    def __init__(self, ds: Dataset, opts: argparse.Namespace):
        super().__init__()

        self.ds = ds
        self.opts = opts
        self.font_pt = int(opts.font_size)
        self.zoom_window_sec = float(opts.zoom_window)
        self.autosave_every = int(opts.autosave)

        QApplication.setFont(QFont("Arial", self.font_pt))

        pg.setConfigOption("background", "w")
        pg.setConfigOption("foreground", "k")
        pg.setConfigOption("antialias", True)

        # Current position (within the view)
        self.pos = 0
        self.rec: Record | None = None
        self.cache: dict[int, Record] = {}

        # P position (seconds), its source, and the editing state
        self.manual_sec: float | None = None
        self.manual_source: str = ""
        self.cut_sec: float | None = None  # cut position (s); None: use up to the end
        self.record_dirty = False  # P position / note changed for the shown record
        self.unsaved = 0  # number of records written to df since the last save
        self._updating = False  # ignore textChanged during programmatic setText
        self.fas_dirty = True

        # Display toggles
        self.show_theory = not bool(getattr(opts, "hide_theory", False))
        self.show_ranges = not bool(getattr(opts, "hide_ranges", False))
        self.view_waves: dict[
            str, np.ndarray | None
        ] = {}  # waveforms on display (raw or band-passed); set by _update_waves

        self._primary = QGuiApplication.primaryScreen()
        ag = self._primary.availableGeometry()
        w, h = int(ag.width() * 0.9), int(ag.height() * 0.9)
        self.resize(w, h)
        self.move(ag.x() + (ag.width() - w) // 2, ag.y() + (ag.height() - h) // 2)

        self._build_ui()
        self._update_title()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Start position: the smrec_id of --start, otherwise the first unchecked record
        start = None
        if opts.start is not None:
            try:
                start = self.ds.find_smrec(int(opts.start))
            except ValueError:
                start = None
            if start is None:
                print(
                    f"--start {opts.start}: not in the current view; starting at first unchecked"
                )
        if start is None:
            start = self.ds.first_unchecked(0)
        self.pos = 0 if start is None else start

        self._show_record()

    # ======================================================================
    # UI
    # ======================================================================
    def _build_ui(self):
        fp = self.font_pt
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # ------------------------------------------------------------ left
        self.tabs = QTabWidget()

        tab_wave = QWidget()
        lay_wave = QVBoxLayout(tab_wave)

        tick_font = QFont("Arial", fp)
        label_style = {
            "color": "#000000",
            "font-size": f"{fp}pt",
            "font-family": "Arial",
        }
        self.title_style = {"color": "#000000", "size": f"{fp}pt"}

        self.plots: dict[str, pg.PlotWidget] = {}
        self.curves: dict[str, pg.PlotDataItem] = {}
        self.nodata: dict[str, pg.TextItem] = {}
        self.line_manual: dict[str, pg.InfiniteLine] = {}
        self.line_cut: dict[str, pg.InfiniteLine] = {}
        self.reg_cut: dict[str, pg.LinearRegionItem] = {}
        self.line_auto: dict[str, pg.InfiniteLine] = {}
        self.line_cand: dict[str, pg.InfiniteLine] = {}
        self.line_pth: dict[str, pg.InfiniteLine] = {}
        self.line_sth: dict[str, pg.InfiniteLine] = {}
        self.reg_search: dict[str, pg.LinearRegionItem] = {}
        self.reg_window: dict[str, pg.LinearRegionItem] = {}

        for c in COMPS:
            pw = pg.PlotWidget()
            pw.setTitle(c, **self.title_style)
            pi = pw.getPlotItem()
            pi.setLabel("left", "Acc. (cm/s<sup>2</sup>)", **label_style)
            for ax_name in ("left", "bottom"):
                ax = pi.getAxis(ax_name)
                ax.setPen(pg.mkPen(color="k", width=2))
                ax.setTextPen("k")
                ax.setStyle(tickLength=-10)
                ax.setTickFont(tick_font)
                ax.enableAutoSIPrefix(False)  # avoid "(x0.001)" when zoomed in
            pi.setDownsampling(auto=True, mode="peak")
            pi.setClipToView(True)
            pi.showGrid(x=False, y=False)

            # Bands (search range, input window) go behind the waveform
            self.reg_window[c] = pg.LinearRegionItem(
                values=(0, 1),
                brush=pg.mkBrush(*BRUSH_WINDOW),
                pen=pg.mkPen(None),
                movable=False,
            )
            self.reg_window[c].setZValue(-20)
            self.reg_search[c] = pg.LinearRegionItem(
                values=(0, 1),
                brush=pg.mkBrush(*BRUSH_SEARCH),
                pen=pg.mkPen(None),
                movable=False,
            )
            self.reg_search[c].setZValue(-10)
            pw.addItem(self.reg_window[c])
            pw.addItem(self.reg_search[c])

            pw.addItem(
                pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen((150, 150, 150), width=1))
            )

            self.curves[c] = pi.plot(
                [0.0, 1.0], [0.0, 0.0], pen=pg.mkPen(COMP_COLOR[c], width=1.0)
            )

            txt = pg.TextItem("No data", anchor=(0.5, 0.5), color="k")
            txt.setFont(QFont("Arial", fp + 10))
            txt.setVisible(False)
            pw.addItem(txt)
            self.nodata[c] = txt

            # Vertical lines; labels only on the top plot (NS), at different heights to
            # avoid overlap
            def _line(color, style, z, label, ypos, width):
                opts = {}
                if c == "NS" and label:
                    opts = dict(
                        label=label,
                        labelOpts={
                            "position": ypos,
                            "color": color,
                            "fill": (255, 255, 255, 170),
                            "movable": False,
                        },
                    )
                ln = pg.InfiniteLine(
                    angle=90,
                    movable=False,
                    pen=pg.mkPen(color, width=width, style=style),
                    **opts,
                )
                ln.setZValue(z)
                ln.setVisible(False)
                pw.addItem(ln)
                return ln

            self.line_pth[c] = _line(
                COLOR_THEORY, Qt.PenStyle.DashLine, 800, "P theory", 0.08, WIDTH_THEORY
            )
            self.line_sth[c] = _line(
                COLOR_THEORY,
                Qt.PenStyle.DashDotLine,
                800,
                "S theory",
                0.08,
                WIDTH_THEORY,
            )
            self.line_cand[c] = _line(
                COLOR_CAND, Qt.PenStyle.DotLine, 890, "candidate", 0.84, WIDTH_PICK
            )
            self.line_auto[c] = _line(
                COLOR_AUTO, Qt.PenStyle.SolidLine, 900, "auto", 0.84, WIDTH_PICK
            )
            self.line_manual[c] = _line(
                COLOR_MANUAL, Qt.PenStyle.DashLine, 1000, "manual", 0.95, WIDTH_PICK
            )
            self.line_cut[c] = _line(
                COLOR_CUT, Qt.PenStyle.DashLine, 950, "cut", 0.72, WIDTH_PICK
            )
            self.reg_cut[c] = pg.LinearRegionItem(
                values=(0, 1),
                brush=pg.mkBrush(*BRUSH_CUT),
                pen=pg.mkPen(None),
                movable=False,
            )
            self.reg_cut[c].setZValue(-5)
            self.reg_cut[c].setVisible(False)
            pw.addItem(self.reg_cut[c])

            # Double-click sets the P position
            pw.scene().sigMouseClicked.connect(
                lambda ev, comp=c: self._on_scene_clicked(ev, comp)
            )

            lay_wave.addWidget(pw)
            self.plots[c] = pw

        self.plots["UD"].getPlotItem().setLabel("bottom", "Time (s)", **label_style)
        for c in ("EW", "UD"):
            self.plots[c].setXLink(self.plots["NS"])
            self.plots[c].setYLink(self.plots["NS"])

        # Band-pass display toggle and the cutoff frequency fields (only the displayed
        # waveform changes)
        hbp = QHBoxLayout()
        self.chkBandpass = QCheckBox("Band-pass (E)")
        self.chkBandpass.setToolTip("Show band-pass filtered waveforms (display only)")
        self.chkBandpass.toggled.connect(self._update_waves)
        hbp.addWidget(self.chkBandpass)
        self.leBpLow = QLineEdit(f"{BANDPASS_DEFAULT[0]:g}")
        self.leBpHigh = QLineEdit(f"{BANDPASS_DEFAULT[1]:g}")
        for le, name in ((self.leBpLow, "low"), (self.leBpHigh, "high")):
            le.setPlaceholderText(name)
            le.setToolTip(f"{name.capitalize()} cutoff frequency (Hz)")
            le.setFixedWidth(fp * 6)
            le.editingFinished.connect(
                self._update_waves
            )  # redraw on Enter / when the focus leaves
            # Enter gives the focus back so that the shortcuts work again (eventFilter
            # does the same for Esc)
            le.returnPressed.connect(
                lambda: self.setFocus(Qt.FocusReason.ShortcutFocusReason)
            )
        hbp.addWidget(self.leBpLow)
        hbp.addWidget(QLabel("–"))
        hbp.addWidget(self.leBpHigh)
        hbp.addWidget(QLabel("Hz"))
        self.lblBandpass = QLabel()  # reason why the filter was not applied (red text)
        self.lblBandpass.setTextFormat(Qt.TextFormat.PlainText)
        self.lblBandpass.setWordWrap(True)
        self.lblBandpass.setStyleSheet(
            f"font-size: {max(fp - 4, 8)}pt; color: #c00000;"
        )
        hbp.addWidget(self.lblBandpass, stretch=1)
        lay_wave.addLayout(hbp)

        self.tabs.addTab(tab_wave, "Waveform")

        # FAS tab
        tab_fas = QWidget()
        lay_fas = QVBoxLayout(tab_fas)
        # Fixed dpi (so that figure.dpi of matplotlibrc has no effect); the constrained
        # layout keeps the labels from being cut off
        self.fig_fas = Figure(figsize=(5, 4), dpi=100, layout="constrained")
        self.canvas_fas = FigureCanvas(self.fig_fas)
        self.ax_fas = self.fig_fas.add_subplot()
        lay_fas.addWidget(self.canvas_fas)
        self.tabs.addTab(tab_fas, "FAS")
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # ------------------------------------------------------------ right
        right = QWidget()
        rl = QVBoxLayout(right)
        small = f"font-size: {max(fp - 4, 8)}pt;"

        # 1. Check
        g_check = QGroupBox("Check")
        lc = QVBoxLayout()
        hl = QHBoxLayout()
        self.lblDecision = QLabel()
        self.lblDecision.setWordWrap(True)
        hl.addWidget(self.lblDecision, stretch=1)
        self.lblProgress = QLabel("0 / 0")
        self.lblProgress.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )
        self.lblProgress.setStyleSheet(small)
        hl.addWidget(self.lblProgress)
        lc.addLayout(hl)

        self.txtNote = QPlainTextEdit()
        self.txtNote.setPlaceholderText("Comment (I to type, Enter to finish) ...")
        self.txtNote.setFont(QFont("Noto Sans CJK JP", fp - 2))
        self.txtNote.setFixedHeight(int(fp * 5.5))
        self.txtNote.textChanged.connect(self._on_note_changed)
        lc.addWidget(self.txtNote)

        hn = QHBoxLayout()
        self.btnSkip = QPushButton("Next unchecked (N)")
        self.btnSkip.clicked.connect(self._skip_to_next_unchecked)
        hn.addWidget(self.btnSkip)
        self.btnNote = QPushButton("Next comment (M)")
        self.btnNote.setToolTip(
            "Jump to the next record that has a comment, skipping the ones without; "
            "after the last one it goes back to the first (Shift+M: previous)"
        )
        self.btnNote.clicked.connect(lambda: self._goto_note(1))
        hn.addWidget(self.btnNote)
        lc.addLayout(hn)

        # Output file: a field to type the path in + a file dialog (Browse…)
        ho = QHBoxLayout()
        lbl_out = QLabel("Output CSV")
        lbl_out.setStyleSheet(small)
        ho.addWidget(lbl_out)
        self.leOut = QLineEdit()
        self.leOut.setPlaceholderText("not set — type a path or click Browse…")
        self.leOut.setStyleSheet(small)
        self.leOut.setText("" if self.ds.out_path is None else str(self.ds.out_path))
        self.leOut.editingFinished.connect(self._on_out_path_edited)
        ho.addWidget(self.leOut, stretch=1)
        b = QPushButton("Browse…")
        b.setToolTip("Choose the output CSV in a file dialog (Ctrl+Shift+S)")
        b.clicked.connect(self._save_as)
        ho.addWidget(b)
        lc.addLayout(ho)

        hb = QHBoxLayout()
        b = QPushButton("Open results… (Ctrl+O)")
        b.setToolTip(
            "Load accept/reject and manual picks from an existing output CSV and continue it"
        )
        b.clicked.connect(self._open_results)
        hb.addWidget(b)
        self.btnSave = QPushButton("Save CSV (Ctrl+S)")
        self.btnSave.clicked.connect(self._save)
        hb.addWidget(self.btnSave)
        lc.addLayout(hb)

        self.lblSave = QLabel()
        self.lblSave.setWordWrap(True)
        self.lblSave.setStyleSheet(small)
        lc.addWidget(self.lblSave)
        g_check.setLayout(lc)
        rl.addWidget(g_check)

        # 2. Manual P pick
        g_man = QGroupBox("Manual P pick")
        lm = QVBoxLayout()
        hm = QHBoxLayout()
        self.lePick = QLineEdit()
        self.lePick.setPlaceholderText("P time from record start, e.g. 10.44")
        v = QDoubleValidator(-1e4, 1e5, 6, self)
        v.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.lePick.setValidator(v)
        self.lePick.textChanged.connect(self._on_pick_text_changed)
        self.lePick.returnPressed.connect(self._finish_pick_edit)
        self.lePick.editingFinished.connect(self._finish_pick_edit)
        hm.addWidget(self.lePick, stretch=1)
        hm.addWidget(QLabel("s"))
        lm.addLayout(hm)

        self.lblManual = QLabel("-")
        self.lblManual.setWordWrap(True)
        lm.addWidget(self.lblManual)

        hb2 = QHBoxLayout()
        b = QPushButton("Use auto / candidate (C)")
        b.clicked.connect(self._adopt_auto)
        hb2.addWidget(b)
        b = QPushButton("Clear (D)")
        b.clicked.connect(self._clear_manual)
        hb2.addWidget(b)
        lm.addLayout(hb2)
        hb3 = QHBoxLayout()
        b = QPushButton("Zoom to pick (Z)")
        b.clicked.connect(self._zoom_to_pick)
        hb3.addWidget(b)
        b = QPushButton("Reset zoom (R)")
        b.clicked.connect(self._reset_zoom)
        hb3.addWidget(b)
        lm.addLayout(hb3)
        g_man.setLayout(lm)
        rl.addWidget(g_man)

        # 2b. Cut-off time (everything after this time is dropped; for records that have
        # shaking from another event later on)
        g_cut = QGroupBox("Cut-off time (drop everything after)")
        lcut = QVBoxLayout()
        hcut = QHBoxLayout()
        self.leCut = QLineEdit()
        self.leCut.setPlaceholderText(
            "end of usable record, e.g. 150.0 (empty: keep to the end)"
        )
        v2 = QDoubleValidator(-1e4, 1e5, 6, self)
        v2.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.leCut.setValidator(v2)
        self.leCut.textChanged.connect(self._on_cut_text_changed)
        self.leCut.returnPressed.connect(self._finish_cut_edit)
        self.leCut.editingFinished.connect(self._finish_cut_edit)
        hcut.addWidget(self.leCut, stretch=1)
        hcut.addWidget(QLabel("s"))
        b = QPushButton("Clear cut (Shift+D)")
        b.clicked.connect(self._clear_cut)
        hcut.addWidget(b)
        lcut.addLayout(hcut)
        self.lblCut = QLabel("-")
        self.lblCut.setWordWrap(True)
        lcut.addWidget(self.lblCut)
        g_cut.setLayout(lcut)
        rl.addWidget(g_cut)

        # 3. Auto pick
        g_auto = QGroupBox("Auto P pick")
        la = QVBoxLayout()
        self.lblAuto = QLabel("-")
        self.lblAuto.setWordWrap(True)
        self.lblAuto.setTextFormat(Qt.TextFormat.RichText)
        la.addWidget(self.lblAuto)
        hc = QHBoxLayout()
        self.chkTheory = QCheckBox("Theory P/S lines (T)")
        self.chkTheory.setChecked(self.show_theory)
        self.chkTheory.toggled.connect(self._on_toggle_lines)
        hc.addWidget(self.chkTheory)
        self.chkRanges = QCheckBox("Search / window bands (U)")
        self.chkRanges.setChecked(self.show_ranges)
        self.chkRanges.toggled.connect(self._on_toggle_lines)
        hc.addWidget(self.chkRanges)
        la.addLayout(hc)
        g_auto.setLayout(la)
        rl.addWidget(g_auto)

        # 4. Source / 5. Site
        g_src = QGroupBox("Source info")
        ls = QVBoxLayout()
        self.lblSource = QLabel("-")
        self.lblSource.setWordWrap(True)
        self.lblSource.setTextFormat(Qt.TextFormat.RichText)
        ls.addWidget(self.lblSource)
        g_src.setLayout(ls)
        rl.addWidget(g_src)

        g_site = QGroupBox("Site info")
        lsite = QVBoxLayout()
        self.lblSite = QLabel("-")
        self.lblSite.setWordWrap(True)
        self.lblSite.setTextFormat(Qt.TextFormat.RichText)
        lsite.addWidget(self.lblSite)
        g_site.setLayout(lsite)
        rl.addWidget(g_site)

        lbl_keys = QLabel(
            "0/1 accept/reject  F/B next/prev  N next unchecked  M next comment  I edit comment  X edit pick  V edit cut  "
            "←/→ nudge  C use auto  D clear  Z/A/S/Q/W zoom  Y fit y  R reset  E band-pass  T/U toggle lines  G goto  "
            "Ctrl+S save  Ctrl+Shift+S save as  Ctrl+O open results  H help  Esc quit"
        )
        lbl_keys.setWordWrap(True)
        lbl_keys.setStyleSheet(small + " color: #555;")
        rl.addWidget(lbl_keys)
        rl.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        splitter.addWidget(self.tabs)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([int(self.width() * 0.62), int(self.width() * 0.38)])

    # ======================================================================
    # record display
    # ======================================================================
    def _load_record(self, row: pd.Series) -> Record:
        key = int(row.name)
        rec = self.cache.get(key)
        if rec is None:
            rec = Record(component_files(row, self.ds.mapper))
            self.cache[key] = rec
            if len(self.cache) > 12:
                self.cache.pop(next(iter(self.cache)))
        return rec

    def _show_record(self):
        row = self.ds.row(self.pos)
        rec = self._load_record(row)
        self.rec = rec

        # ---- waveforms (the curves of the readable components and full_ymax are set by
        # _update_waves below: raw or band-passed)
        if rec.ok:
            dt = 1.0 / rec.fs
            for c in COMPS:
                w = rec.waves[c]
                if w is None:
                    self.curves[c].setData([0.0, rec.t_last], [0.0, 0.0])
                    self.nodata[c].setPos(rec.t_last / 2.0, 0.0)
                    self.nodata[c].setVisible(True)
                else:
                    self.nodata[c].setVisible(False)
            self.full_xrange = (0.0, max(rec.t_last, dt))
        else:
            for c in COMPS:
                self.curves[c].setData([0.0, 1.0], [0.0, 0.0])
                self.nodata[c].setText(
                    "No data" if c != "NS" else "Failed to load record"
                )
                self.nodata[c].setPos(0.5, 0.0)
                self.nodata[c].setVisible(True)
            self.full_xrange = (0.0, 1.0)
            self.full_ymax = 1.0
        self._update_waves()
        self._reset_zoom()
        self.lePick.setEnabled(rec.ok)
        self.leCut.setEnabled(rec.ok)

        # ---- manual pick (restore)
        self.manual_sec, self.manual_source = None, ""
        if rec.ok:
            m_idx = row["manual_p_index"]
            if pd.notna(m_idx):
                self.manual_sec = index_to_sec(int(m_idx), rec.fs)
                src = row["manual_p_source"]
                self.manual_source = (
                    str(src) if pd.notna(src) and str(src) else "manual"
                )
            elif pd.isna(row["accept_or_reject"]) and str(row["p_status"]) == "picked":
                # For an unchecked record the automatic pick is the initial value (a
                # checked record keeps what was saved)
                off = row["p_pick_offset_s"]
                if pd.notna(off):
                    self.manual_sec = float(off)
                    self.manual_source = "auto"
        self._set_pick_text(self.manual_sec)

        # ---- cut-off (restore)
        self.cut_sec = None
        if rec.ok and pd.notna(row["cut_index"]):
            self.cut_sec = index_to_sec(int(row["cut_index"]), rec.fs)
        self._set_cut_text(self.cut_sec)

        # ---- note
        self._updating = True
        note = row["note"]
        self.txtNote.setPlainText("" if pd.isna(note) else str(note))
        self._updating = False
        self._update_progress_label()  # uses the comment box, so call after filling it

        self.record_dirty = False
        self.fas_dirty = True

        self._update_marker_lines()
        self._update_decision_label(row)
        self._update_manual_label()
        self._update_cut_label()
        self._update_auto_panel(row, rec)
        self._update_info_panels(row, rec)
        if self.tabs.currentIndex() == 1:
            self._draw_fas()

    # ------------------------------------------------------------ waveforms (raw / band-pass)
    def _update_waves(self):
        """Set the curves of the readable components (filtered ones if Band-pass is on).

        The view range is not changed. The filter is for display only: the P position,
        the cut position (sample indices), the FAS and the saved results all refer to
        the raw waveform.
        """
        rec = self.rec
        self.view_waves = {}
        tag = ""  # text appended to the plot titles
        err = ""  # reason why the filter was not applied
        if rec is not None and rec.ok:
            dt = 1.0 / rec.fs
            self.view_waves = rec.waves
            self.full_ymax = rec.ymax
            if self.chkBandpass.isChecked():
                try:
                    lo, hi = float(self.leBpLow.text()), float(self.leBpHigh.text())
                    if not (0.0 < lo < hi < rec.fs / 2.0):
                        raise ValueError(
                            f"need 0 < low < high < {rec.fs / 2.0:g} Hz (Nyquist)"
                        )
                    filt = {
                        c: None if w is None else band_pass_filter(w, dt, lo, hi)
                        for c, w in rec.waves.items()
                    }
                    m = max(
                        float(np.abs(w).max()) for w in filt.values() if w is not None
                    )
                    if m > 0.0 and np.isfinite(m):
                        self.full_ymax = m * 1.05
                    self.view_waves = filt
                    tag = f" &nbsp; (band-pass {lo:g}–{hi:g} Hz)"
                except Exception as e:  # bad number / range, too short, etc. → keep raw
                    err = f"Not applied: {e}"
                    tag = " &nbsp; <span style='color:#c00000;'>(band-pass not applied)</span>"
            for c in COMPS:
                w = self.view_waves[c]
                if w is not None:
                    self.curves[c].setData(np.arange(len(w)) * dt, w)
        for c in COMPS:
            self.plots[c].setTitle(c + tag, **self.title_style)
        self.lblBandpass.setText(err)

    # ------------------------------------------------------------ markers
    def _set_line(self, lines: dict, sec, visible: bool):
        if sec is None or self.rec is None or not self.rec.ok:
            visible = False
        else:
            sec = float(sec)
            if not np.isfinite(sec) or not (0.0 <= sec <= self.rec.t_last):
                visible = False
        for ln in lines.values():
            if visible:
                ln.setPos(sec)
            ln.setVisible(visible)

    def _set_region(self, regs: dict, a, b, visible: bool):
        try:
            ok = visible and pd.notna(a) and pd.notna(b) and float(b) > float(a)
        except (TypeError, ValueError):
            ok = False
        for rg in regs.values():
            if ok:
                rg.setRegion((float(a), float(b)))
            rg.setVisible(bool(ok))

    def _update_marker_lines(self):
        row = self.ds.row(self.pos)
        status = str(row["p_status"])

        self._set_line(self.line_manual, self.manual_sec, True)
        self._set_line(self.line_cut, self.cut_sec, True)
        t_last = self.rec.t_last if (self.rec is not None and self.rec.ok) else None
        self._set_region(
            self.reg_cut,
            self.cut_sec,
            t_last,
            self.cut_sec is not None and t_last is not None,
        )
        self._set_line(self.line_auto, row["p_pick_offset_s"], status == "picked")
        self._set_line(
            self.line_cand,
            row["p_candidate_offset_s"],
            status != "picked" and pd.notna(row["p_candidate_offset_s"]),
        )
        self._set_line(self.line_pth, row["p_theory_offset_s"], self.show_theory)
        self._set_line(self.line_sth, row["s_theory_offset_s"], self.show_theory)
        self._set_region(
            self.reg_search,
            row["p_search_start_s"],
            row["p_search_end_s"],
            self.show_ranges,
        )
        self._set_region(
            self.reg_window,
            row["p_window_start_s"],
            row["p_window_end_s"],
            self.show_ranges,
        )

    def _on_toggle_lines(self, _checked: bool):
        self.show_theory = self.chkTheory.isChecked()
        self.show_ranges = self.chkRanges.isChecked()
        self._update_marker_lines()

    # ------------------------------------------------------------ panels
    def _update_progress_label(self):
        """Upper right: position / number of records, number unchecked, accept / reject
        counts and accept rate (in the view; while filtered, also over all rows), and
        the number of records with a comment.
        """
        n_acc, n_rej, n_un = self.ds.counts()
        rate = f"{100.0 * n_acc / (n_acc + n_rej):.1f} %" if (n_acc + n_rej) else "-"
        lines = [
            ("list " if self.ds.list_name else "")
            + f"{self.pos + 1} / {len(self.ds.view)}",
            f"unchecked {n_un}",
            f"<span style='color:#1a9e1a;'>accept {n_acc}</span> &nbsp;"
            f"<span style='color:#c00000;'>reject {n_rej}</span> &nbsp; {rate}",
        ]
        if len(self.ds.view) != len(self.ds.df):
            a, r, _ = self.ds.counts(whole=True)
            all_rate = f"{100.0 * a / (a + r):.1f} %" if (a + r) else "-"
            lines.append(
                f"<span style='color:#666;'>all rows: {a} / {r} &nbsp; {all_rate}</span>"
            )
        # Number of records with a comment: "comment 3 / 17" (the 3rd of 17) if the
        # shown record has one, otherwise "comments 17". The shown record is counted by
        # what is in the box, including text typed but not yet written to df
        flags = self.ds.note_flags()
        flags[self.pos] = bool(self.txtNote.toPlainText().strip())
        n_note = int(flags.sum())
        if flags[self.pos]:
            lines.append(f"comment {int(flags[: self.pos].sum()) + 1} / {n_note}")
        else:
            lines.append(f"comments {n_note}")
        self.lblProgress.setText("<br>".join(lines))

    def _update_decision_label(self, row: pd.Series):
        code = row["accept_or_reject"]
        if pd.isna(code):
            s = "Status: <b>Not determined</b>"
        elif int(code) == 0:
            s = "Status: <b style='color:#1a9e1a;'>Accept</b>"
        else:
            s = "Status: <b style='color:#c00000;'>Reject</b>"
        when = row["checked_at"]
        if pd.notna(when) and str(when):
            s += f"<br><span style='color:#666;'>{html.escape(str(when))}</span>"
        if self.ds.list_name:
            # With --list: whether 0/1 has been pressed in this list (the Accept /
            # Reject above may be the decision of the first pass)
            done = (
                pd.notna(row["checked_list"])
                and row["checked_list"] == self.ds.list_name
            )
            s += (
                "<br><span style='color:#1a9e1a;'>checked in this list</span>"
                if done
                else "<br><b style='color:#d08000;'>not checked in this list yet</b>"
            )
        s += "<br><span style='color:#666;'>(0: accept, 1: reject)</span>"
        self.lblDecision.setText(s)

    def _update_manual_label(self):
        if self.rec is None or not self.rec.ok:
            self.lblManual.setText("-")
            return
        if self.manual_sec is None:
            self.lblManual.setText(
                "No P position (record will be saved without a P pick)"
            )
            return
        idx = self._manual_index()
        src = self.manual_source or "manual"
        extra = ""
        if idx is not None and not (0.0 <= self.manual_sec <= self.rec.t_last):
            extra = (
                " <span style='color:#c00000;'>(out of record; clamped on save)</span>"
            )
        elif self.cut_sec is not None and self.manual_sec >= self.cut_sec:
            extra = (
                " <span style='color:#c00000;'>(P pick is at or after the cut!)</span>"
            )
        self.lblManual.setText(
            f"index <b>{idx}</b> @ {self.rec.fs:g} Hz &nbsp; source: <b>{html.escape(src)}</b>{extra}"
        )

    def _update_auto_panel(self, row: pd.Series, rec: Record):
        status = str(row["p_status"])
        color = STATUS_COLOR.get(status, "#000")
        rows = [
            ("Status", f"<b style='color:{color};'>{html.escape(status or '-')}</b>")
        ]
        msg = row["p_message"]
        if pd.notna(msg) and str(msg):
            rows.append(
                ("Message", f"<span style='color:#666;'>{html.escape(str(msg))}</span>")
            )

        fs_hdr = rec.fs if rec.ok else None
        if status == "picked":
            rows.append(
                (
                    "Auto pick",
                    f"{fmt(row['p_pick_offset_s'], 2, 's')} &nbsp; idx {fmt(row['p_pick_index_ns'], 0)}"
                    f" &nbsp; score {fmt(row['p_pick_score'], 3)}",
                )
            )
            rows.append(("Pick − theory", fmt(row["p_pick_minus_theory_s"], 2, "s")))
        rows.append(
            (
                "Candidates",
                f"{fmt(row['p_candidate_count'], 0)}"
                + (
                    f" &nbsp; best {fmt(row['p_candidate_offset_s'], 2, 's')} (score {fmt(row['p_candidate_score'], 3)})"
                    if pd.notna(row["p_candidate_offset_s"])
                    else ""
                ),
            )
        )
        rows.append(
            (
                "Theory P",
                f"{fmt(row['p_theory_offset_s'], 2, 's')} &nbsp; {html.escape(str(row['p_theory_position'] or ''))}"
                f" &nbsp; <span style='color:#666;'>{html.escape(str(row['p_theory_table'] or ''))}</span>",
            )
        )
        rows.append(("Theory S", fmt(row["s_theory_offset_s"], 2, "s")))
        rows.append(
            (
                "Search range",
                f"{fmt(row['p_search_start_s'])} – {fmt(row['p_search_end_s'])} s"
                " &nbsp;<span style='color:#4682ff;'>■</span>",
            )
        )
        rows.append(
            (
                "Input window",
                f"{fmt(row['p_window_start_s'])} – {fmt(row['p_window_end_s'])} s"
                " &nbsp;<span style='color:#b0b0b0;'>■</span>",
            )
        )
        native = row["p_native_fs_hz"]
        if (
            fs_hdr is not None
            and pd.notna(native)
            and not math.isclose(float(native), fs_hdr)
        ):
            rows.append(
                (
                    "Warning",
                    f"<span style='color:#c00000;'>header fs {fs_hdr:g} Hz ≠ p_native_fs_hz {float(native):g} Hz</span>",
                )
            )
        self.lblAuto.setText(table_html(rows))

    def _update_info_panels(self, row: pd.Series, rec: Record):
        # ---- source
        eq_id = str(row["eq_location_type_id"])
        src_rows = [
            ("Origin time", fmt(row["jem_origin_time"])),
            ("Mw / Mjma", f"{fmt(row['mw'], 1)} / {fmt(row['mjma'], 1)}"),
            ("Depth", fmt(row["jem_depth"], 1, "km")),
            ("(Lat, Lon)", f"({fmt(row['jem_lat'], 3)}, {fmt(row['jem_lon'], 3)})"),
            (
                "EQ type",
                f"{html.escape(EQ_TYPE_NAME.get(eq_id, '-'))} "
                f"<span style='color:#666;'>(id {html.escape(eq_id)}, source {fmt(row['eq_location_type_id_source'])})</span>",
            ),
            ("eq_source_id", fmt(row["eq_source_id"])),
        ]
        self.lblSource.setText(table_html(src_rows))

        # ---- site
        hyp = "-"
        try:
            if all(
                pd.notna(row[k])
                for k in ("jem_lat", "jem_lon", "jem_depth", "lat", "lon")
            ):
                d = geodesy.distance(
                    float(row["jem_lat"]),
                    float(row["jem_lon"]),
                    -float(row["jem_depth"]),
                    float(row["lat"]),
                    float(row["lon"]),
                    0.0,
                )
                hyp = f"{d:.1f} km"
        except Exception:
            hyp = "-"

        net = str(row["obs_network_id"])
        ext = row["ascii_ext"]
        ext = "" if pd.isna(ext) else str(ext)
        files = ", ".join(f".{c}{ext}" for c in COMPS)
        fs_txt = fmt(row["samplefreq"], 0, "Hz")
        if rec.ok:
            fs_txt += f" &nbsp; <span style='color:#666;'>(header {rec.fs:g} Hz, {rec.n_max} samples, {rec.t_last:.2f} s)</span>"
        missing = [c for c in COMPS if rec.waves.get(c) is None]
        site_rows = [
            (
                "File",
                f"{fmt(row['filebasename'])} <span style='color:#666;'>{html.escape(files)}</span>",
            ),
            ("smrec_id", fmt(row["smrec_id"])),
            (
                "Station",
                f"{fmt(row['site_code'])} &nbsp; <span style='color:#666;'>{html.escape(NETWORK_NAME.get(net, net))}</span>",
            ),
            ("(Lat, Lon)", f"({fmt(row['lat'], 4)}, {fmt(row['lon'], 4)})"),
            ("Hyp. distance", hyp),
            ("Fault distance", fmt(row["fault_dist"], 1, "km")),
            (
                "Vs30 / D1400",
                f"{fmt(row['vs30'], 0, 'm/s')} / {fmt(row['d1400'], 0, 'm')}",
            ),
            ("Sampling", fs_txt),
            ("Record start", fmt(row["p_record_start_time"])),
        ]
        if missing:
            err = "; ".join(
                f"{c}: {html.escape(rec.errors.get(c, ''))}" for c in missing
            )
            site_rows.append(
                (
                    "Missing",
                    f"<span style='color:#c00000;'>{', '.join(missing)}</span><br><span style='color:#666; font-size:{max(self.font_pt - 6, 8)}pt;'>{err}</span>",
                )
            )
        self.lblSite.setText(table_html(site_rows))

    def _update_save_label(self):
        if self.unsaved:
            s = f"<span style='color:#c00000;'>Unsaved: {self.unsaved} record(s)</span>"
        else:
            when = getattr(self, "_last_saved", None)
            s = f"Saved {when}" if when else "No unsaved changes"
        if self.ds.out_path is None:
            s += " &nbsp; <span style='color:#c00000;'>(output CSV not set)</span>"
        self.lblSave.setText(s)
        self._update_title()

    def _update_title(self):
        name = "(no output file)" if self.ds.out_path is None else self.ds.out_path.name
        tag = f"  [list: {self.ds.list_name}]" if self.ds.list_name else ""
        self.setWindowTitle(
            f"P pick checker — {name}{tag}{'  *' if self.unsaved else ''}"
        )

    def _set_out_path(self, path: Path | None):
        self.ds.out_path = path
        self._updating = True
        self.leOut.setText("" if path is None else str(path))
        self._updating = False
        self._update_save_label()

    def _on_out_path_edited(self):
        """Output path field edited by hand (on Enter / when the focus leaves)."""
        if self._updating:
            return
        t = self.leOut.text().strip()
        self.ds.out_path = Path(t).expanduser().resolve() if t else None
        self._update_save_label()

    # ======================================================================
    # FAS
    # ======================================================================
    def _on_tab_changed(self, idx: int):
        if idx == 1 and self.fas_dirty:
            self._draw_fas()

    def _draw_fas(self):
        ax = self.ax_fas
        ax.clear()
        fp = self.font_pt
        ax.tick_params(which="both", direction="out", labelsize=fp, width=2)
        ax.tick_params(length=10)
        ax.tick_params(which="minor", length=5)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        ax.grid(which="major", color="gray", linestyle="--", linewidth=1)
        ax.grid(which="minor", color="gray", linestyle="--", linewidth=0.5)
        ax.set_xlim(0.05, 40)
        ax.set_xlabel("Frequency (Hz)", size=fp)
        ax.set_ylabel("Amplitude (cm/s)", size=fp)
        ax.set_title("FAS (Parzen window, bandwidth 0.5 Hz)", size=fp)
        ax.set_xscale("log")
        ax.set_yscale("log")

        rec = self.rec
        if rec is not None and rec.ok:
            dt = 1.0 / rec.fs
            amps = []
            for c in COMPS:
                w = rec.waves[c]
                if w is None:
                    continue
                n = len(w)
                freq = fftfreq(n, dt)[: (n + 1) // 2]
                if len(freq) < 2:
                    continue
                xk = np.abs(fft(w)[: (n + 1) // 2]) * dt
                xk = smoothing.parzen(xk, 0.5, freq[1] - freq[0])
                sel = (0.05 <= freq) & (freq <= 40) & (xk > 0)
                if sel.any():
                    amps.append((xk[sel].min(), xk[sel].max()))
                ax.plot(
                    freq, xk, color=np.array(COMP_COLOR[c]) / 255.0, label=c, lw=1.0
                )
            if amps:
                ax.set_ylim(min(a for a, _ in amps) * 0.5, max(b for _, b in amps) * 2)
            if ax.lines:
                ax.legend(fontsize=fp)
        self.canvas_fas.draw_idle()
        self.fas_dirty = False

    # ======================================================================
    # manual pick editing
    # ======================================================================
    def _manual_index(self) -> int | None:
        if self.manual_sec is None or self.rec is None or not self.rec.ok:
            return None
        return sec_to_index(self.manual_sec, self.rec.fs)

    def _clamp_snap(self, sec: float) -> float:
        """Clamp to the record range and snap to a sample position."""
        rec = self.rec
        sec = min(max(float(sec), 0.0), rec.t_last)
        return index_to_sec(sec_to_index(sec, rec.fs), rec.fs)

    def _set_pick_text(self, sec: float | None):
        self._updating = True
        self.lePick.setText("" if sec is None else f"{sec:.6f}".rstrip("0").rstrip("."))
        self._updating = False

    def _on_pick_text_changed(self, text: str):
        if self._updating:
            return
        t = text.strip()
        try:
            self.manual_sec = float(t) if t else None
        except ValueError:
            self.manual_sec = None
        self.manual_source = "manual" if self.manual_sec is not None else ""
        self.record_dirty = True
        self._update_marker_lines()
        self._update_manual_label()

    def _finish_pick_edit(self):
        """On Enter / focus out: snap the value, put it back, re-enable shortcuts."""
        if self.rec is not None and self.rec.ok and self.manual_sec is not None:
            snapped = self._clamp_snap(self.manual_sec)
            if not math.isclose(snapped, self.manual_sec, abs_tol=1e-9):
                self.manual_sec = snapped
                self._set_pick_text(snapped)
                self._update_marker_lines()
                self._update_manual_label()
        self.lePick.setStyleSheet("")
        if self.lePick.hasFocus():
            self.lePick.clearFocus()
            self.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _enter_pick_edit(self):
        if not self.lePick.isEnabled():
            return
        self.lePick.setStyleSheet("background-color: #fff2b2;")
        self.lePick.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.lePick.selectAll()

    def _apply_manual_sec(self, sec: float | None, source: str):
        """Set the P position from code (double-click, arrow keys, adopt, clear)."""
        if self.rec is None or not self.rec.ok:
            return
        if sec is not None:
            sec = self._clamp_snap(sec)
        self.manual_sec = sec
        self.manual_source = source if sec is not None else ""
        self.record_dirty = True
        self._set_pick_text(sec)
        self._update_marker_lines()
        self._update_manual_label()

    def _nudge(self, n_samples: int):
        if self.rec is None or not self.rec.ok or self.manual_sec is None:
            QApplication.beep()
            return
        idx = sec_to_index(self.manual_sec, self.rec.fs) + n_samples
        self._apply_manual_sec(index_to_sec(idx, self.rec.fs), "manual")

    def _adopt_auto(self):
        row = self.ds.row(self.pos)
        if str(row["p_status"]) == "picked" and pd.notna(row["p_pick_offset_s"]):
            self._apply_manual_sec(float(row["p_pick_offset_s"]), "auto")
        elif pd.notna(row["p_candidate_offset_s"]):
            self._apply_manual_sec(float(row["p_candidate_offset_s"]), "candidate")
        else:
            QMessageBox.information(
                self, "Info", "This record has neither an auto pick nor a candidate."
            )

    def _clear_manual(self):
        self._apply_manual_sec(None, "")

    # ---------------------------------------------------------------- cut-off
    def _set_cut_text(self, sec: float | None):
        self._updating = True
        self.leCut.setText("" if sec is None else f"{sec:.6f}".rstrip("0").rstrip("."))
        self._updating = False

    def _update_cut_label(self):
        if self.rec is None or not self.rec.ok:
            self.lblCut.setText("-")
            return
        if self.cut_sec is None:
            self.lblCut.setText("No cut (whole record is used)")
            return
        idx = sec_to_index(self.cut_sec, self.rec.fs)
        s = f"index <b>{idx}</b> @ {self.rec.fs:g} Hz &nbsp; samples {idx}… are dropped"
        if self.manual_sec is not None and self.cut_sec <= self.manual_sec:
            s += (
                " <span style='color:#c00000;'>(cut is at or before the P pick!)</span>"
            )
        elif not (0.0 <= self.cut_sec <= self.rec.t_last):
            s += " <span style='color:#c00000;'>(out of record; clamped on save)</span>"
        self.lblCut.setText(s)

    def _on_cut_text_changed(self, text: str):
        if self._updating:
            return
        t = text.strip()
        try:
            self.cut_sec = float(t) if t else None
        except ValueError:
            self.cut_sec = None
        self.record_dirty = True
        self._update_marker_lines()
        self._update_cut_label()

    def _finish_cut_edit(self):
        if self.rec is not None and self.rec.ok and self.cut_sec is not None:
            snapped = self._clamp_snap(self.cut_sec)
            if not math.isclose(snapped, self.cut_sec, abs_tol=1e-9):
                self.cut_sec = snapped
                self._set_cut_text(snapped)
                self._update_marker_lines()
                self._update_cut_label()
        self.leCut.setStyleSheet("")
        if self.leCut.hasFocus():
            self.leCut.clearFocus()
            self.setFocus(Qt.FocusReason.ShortcutFocusReason)

    def _enter_cut_edit(self):
        if not self.leCut.isEnabled():
            return
        self.leCut.setStyleSheet("background-color: #fff2b2;")
        self.leCut.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.leCut.selectAll()

    def _apply_cut_sec(self, sec: float | None):
        """Set the cut position from code (Shift+double-click, clear)."""
        if self.rec is None or not self.rec.ok:
            return
        if sec is not None:
            sec = self._clamp_snap(sec)
        self.cut_sec = sec
        self.record_dirty = True
        self._set_cut_text(sec)
        self._update_marker_lines()
        self._update_cut_label()

    def _clear_cut(self):
        self._apply_cut_sec(None)

    def _on_scene_clicked(self, ev, comp: str):
        if not ev.double() or self.rec is None or not self.rec.ok:
            return
        vb = self.plots[comp].getPlotItem().getViewBox()
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = vb.mapSceneToView(ev.scenePos()).x()
        if ev.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._apply_cut_sec(float(x))  # Shift+double-click: cut position
        else:
            self._apply_manual_sec(float(x), "manual")
        ev.accept()

    def _on_note_changed(self):
        if not self._updating:
            self.record_dirty = True
            self._update_progress_label()  # update the count (comment added / removed)

    # ======================================================================
    # zoom
    # ======================================================================
    def _vb(self):
        return self.plots["NS"].getPlotItem().getViewBox()

    def _reset_zoom(self):
        """Full view. A margin of X_MARGIN is left on both sides so that the start and
        the end of the record do not fall on the frame.
        """
        x0, x1 = self.full_xrange
        pad = (x1 - x0) * X_MARGIN
        self._vb().setRange(
            xRange=(x0 - pad, x1 + pad),
            yRange=(-self.full_ymax, self.full_ymax),
            padding=0.0,
        )

    def _pick_center(self) -> float | None:
        """Zoom center: manual P position → automatic pick → candidate → theoretical P
        (the first of these that lies inside the record)."""
        if self.rec is None or not self.rec.ok:
            return None
        row = self.ds.row(self.pos)
        cands = [self.manual_sec]
        if str(row["p_status"]) == "picked":
            cands.append(row["p_pick_offset_s"])
        cands += [row["p_candidate_offset_s"], row["p_theory_offset_s"]]
        for v in cands:
            if v is not None and pd.notna(v) and 0.0 <= float(v) <= self.rec.t_last:
                return float(v)
        return None

    def _view_center_x(self) -> float:
        xr, _ = self._vb().viewRange()
        return float((xr[0] + xr[1]) * 0.5)

    def _zoom_by_factor(self, factor: float, cx: float):
        vb = self._vb()
        xr, yr = vb.viewRange()
        w = float(xr[1] - xr[0]) * factor
        h = float(yr[1] - yr[0]) * factor
        if w <= 0 or h <= 0 or not np.isfinite(w) or not np.isfinite(h):
            return
        vb.setRange(
            xRange=(cx - w / 2, cx + w / 2), yRange=(-h / 2, h / 2), padding=0.0
        )

    def _fit_y_to_view(self):
        """Refit the y range to the amplitudes inside the current x range (shared by the
        3 components, centered on 0)."""
        if self.rec is None or not self.rec.ok:
            return
        vb = self._vb()
        (x0, x1), _ = vb.viewRange()
        fs = self.rec.fs
        i0 = max(int(math.floor(x0 * fs)), 0)
        i1 = int(math.ceil(x1 * fs)) + 1
        m = 0.0
        for w in self.view_waves.values():
            if w is not None and i0 < len(w):
                seg = w[i0:i1]
                if seg.size:
                    m = max(m, float(np.abs(seg).max()))
        if m <= 0.0 or not np.isfinite(m):
            return
        vb.setRange(yRange=(-m * 1.05, m * 1.05), padding=0.0)

    def _zoom_to_pick(self):
        cx = self._pick_center()
        if cx is None:
            QMessageBox.information(
                self, "Info", "No P position / pick / theory time inside this record."
            )
            return
        vb = self._vb()
        xr, yr = vb.viewRange()
        old_w = float(xr[1] - xr[0])
        old_h = float(yr[1] - yr[0])
        if old_w <= 0 or old_h <= 0:
            return
        win = max(self.zoom_window_sec, 1e-3)
        new_h = old_h * (
            win / old_w
        )  # shrink y by the same factor as x (same look as zooming with the wheel)
        vb.setRange(
            xRange=(cx - win / 2, cx + win / 2),
            yRange=(-new_h / 2, new_h / 2),
            padding=0.0,
        )

    # ======================================================================
    # commit / navigation / save
    # ======================================================================
    def _commit_current(self, decision: int | None = None):
        """Write the P position and note (and the decision) of the shown record to df.

        Does nothing if nothing was changed and there is no decision.
        """
        if self.rec is None:
            return
        if decision is None and not self.record_dirty:
            return
        idx = None
        fs = None
        if self.rec.ok and self.manual_sec is not None:
            snapped = self._clamp_snap(self.manual_sec)
            if not math.isclose(snapped, self.manual_sec, abs_tol=1e-9):
                self.manual_sec = snapped
                self._set_pick_text(snapped)
            idx = sec_to_index(snapped, self.rec.fs)
            fs = self.rec.fs
        cut_idx = None
        if self.rec.ok and self.cut_sec is not None:
            snapped_cut = self._clamp_snap(self.cut_sec)
            if not math.isclose(snapped_cut, self.cut_sec, abs_tol=1e-9):
                self.cut_sec = snapped_cut
                self._set_cut_text(snapped_cut)
            cut_idx = sec_to_index(snapped_cut, self.rec.fs)
            fs = self.rec.fs
        self.ds.set_check(
            self.pos,
            manual_index=idx,
            fs=fs,
            source=self.manual_source,
            note=self.txtNote.toPlainText().strip(),
            decision=decision,
            checked_at=_dt.datetime.now().isoformat(timespec="seconds")
            if decision is not None
            else None,
            cut_index=cut_idx,
        )
        self.record_dirty = False
        self.unsaved += 1
        self._update_save_label()
        if (
            self.autosave_every > 0
            and self.unsaved >= self.autosave_every
            and self.ds.out_path is not None
        ):
            self._save()

    def _goto(self, pos: int) -> bool:
        if pos < 0 or pos >= len(self.ds.view):
            return False
        self._commit_current()
        self.pos = pos
        self._show_record()
        return True

    def _decide(self, code: int):
        # Accepting requires a P position (without one, P cannot be used downstream).
        # Rejecting is always allowed
        if code == 0:
            if self.rec is None or not self.rec.ok:
                QMessageBox.warning(
                    self,
                    "Cannot accept",
                    "This record could not be loaded, so it cannot be accepted.\nUse 1 (reject) or F to move on.",
                )
                return
            if self.manual_sec is None:
                QMessageBox.warning(
                    self,
                    "P pick required",
                    "No P position is set for this record.\n"
                    "Set it first (X to type, double-click on the waveform, C to use the auto pick / candidate),\n"
                    "or press 1 to reject.",
                )
                return
        self._commit_current(decision=code)
        if not self._goto(self.pos + 1):
            self._update_decision_label(self.ds.row(self.pos))
            self._update_progress_label()
            QMessageBox.information(
                self,
                "Info",
                f"This was the last record in the current view.\n"
                f"Unchecked records remaining in the view: {self.ds.n_unchecked()}\n"
                f"Unsaved records: {self.unsaved} (Ctrl+S to save, Esc to quit).",
            )

    def _skip_to_next_unchecked(self):
        nxt = self.ds.first_unchecked(self.pos + 1)
        if nxt is None:
            QMessageBox.information(
                self, "Info", "There is no unchecked record after the current one."
            )
            return
        self._goto(nxt)

    def _goto_note(self, step: int = 1):
        """Go to the next (previous if step < 0) record with a comment (M / Shift+M).

        Records without a comment are skipped; at either end the search wraps around
        to the other end (the last one is followed by the first).
        """
        # Write to df first, so a comment just typed for the shown record is also found
        self._commit_current()
        target = self.ds.next_with_note(self.pos, step)
        if target is None:
            QMessageBox.information(
                self, "Info", "There is no record with a comment in the current view."
            )
        elif target == self.pos:
            QMessageBox.information(
                self,
                "Info",
                "This is the only record with a comment in the current view.",
            )
        else:
            self._goto(target)

    def _goto_dialog(self):
        text, ok = QInputDialog.getText(
            self, "Go to", "smrec_id  (or #position in the current view, e.g. #120):"
        )
        if not ok or not text.strip():
            return
        t = text.strip()
        try:
            if t.startswith("#"):
                pos = int(t[1:]) - 1
                if not (0 <= pos < len(self.ds.view)):
                    raise ValueError
            else:
                pos = self.ds.find_smrec(int(t))
                if pos is None:
                    QMessageBox.information(
                        self, "Info", f"smrec_id {t} is not in the current view."
                    )
                    return
        except ValueError:
            QMessageBox.information(self, "Info", f"Invalid input: {t}")
            return
        self._goto(pos)

    def _save(self) -> bool:
        """Save to the output file; if it is not set, choose it in a dialog first."""
        self._commit_current()
        # The path typed in the field takes precedence (this also picks it up when the
        # button is pressed without pressing Enter)
        typed = self.leOut.text().strip()
        if typed:
            self.ds.out_path = Path(typed).expanduser().resolve()
        if self.ds.out_path is None:
            return self._save_as()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.ds.save()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Error", f"Failed to save csv:\n{e}")
            return False
        QApplication.restoreOverrideCursor()
        self.unsaved = 0
        self._last_saved = _dt.datetime.now().strftime("%H:%M:%S")
        self._set_out_path(self.ds.out_path)
        print(f"Saved {self.ds.out_path}")
        return True

    def _save_as(self) -> bool:
        """Choose the output file in a dialog and save (Browse… / Ctrl+Shift+S)."""
        start = (
            str(self.ds.out_path)
            if self.ds.out_path is not None
            else str(Path.cwd() / "p_pick_checked.csv")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save results CSV as", start, "CSV files (*.csv);;All files (*)"
        )
        if not path:
            return False
        p = Path(path)
        if p.suffix == "":
            p = p.with_suffix(".csv")
        self._set_out_path(p)
        return self._save()

    def _open_results(self):
        """Open an existing result CSV and take over its accept/reject and P positions;
        from then on, results are saved to that file (Ctrl+O)."""
        self._commit_current()
        if self.unsaved:
            ret = QMessageBox.question(
                self,
                "Open results",
                f"{self.unsaved} unsaved record(s) will be replaced by the contents of the opened file.\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ret != QMessageBox.StandardButton.Yes:
                return
        start = (
            str(self.ds.out_path.parent)
            if self.ds.out_path is not None
            else str(Path.cwd())
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "Open results CSV", start, "CSV files (*.csv);;All files (*)"
        )
        if not path:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.ds.reset_checks()
            log = self.ds.merge_results(path)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Error", f"Failed to open results csv:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        print(log)
        self.unsaved = 0
        self._last_saved = None
        self._set_out_path(Path(path))
        self.cache.clear()
        nxt = self.ds.first_unchecked(0)
        self.pos = 0 if nxt is None else nxt
        self._show_record()

    def _show_help(self):
        QMessageBox.information(self, "Keys", HELP_TEXT.strip())

    def closeEvent(self, event):
        self._commit_current()
        if self.unsaved == 0:
            event.accept()
            return
        box = QMessageBox(self)
        box.setWindowTitle("Exit")
        box.setText(f"{self.unsaved} record(s) are not saved yet.")
        b_save = box.addButton("Save and exit", QMessageBox.ButtonRole.AcceptRole)
        b_discard = box.addButton(
            "Exit without saving", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(b_save)
        box.exec()
        clicked = box.clickedButton()
        if clicked is b_save:
            if self._save():
                event.accept()
            else:
                event.ignore()
        elif clicked is b_discard:
            event.accept()
        else:
            event.ignore()

    # ======================================================================
    # keys
    # ======================================================================
    def eventFilter(self, obj, ev):
        # Highlight the comment box while typing (same color as the P / cut fields)
        if obj is self.txtNote and ev.type() == QEvent.Type.FocusIn:
            self.txtNote.setStyleSheet("background-color: #fff2b2;")
        elif obj is self.txtNote and ev.type() == QEvent.Type.FocusOut:
            self.txtNote.setStyleSheet("")
        if (
            ev.type() == QEvent.Type.KeyPress
            and QApplication.activeModalWidget() is None
        ):
            fw = QApplication.focusWidget()
            if isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox)):
                # Enter also ends the input in the comment box (comments are one line);
                # an Enter during an IME conversion is left to the IME
                note_enter = (
                    fw is self.txtNote
                    and ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                    and not fw.textCursor().block().layout().preeditAreaText()
                )
                if ev.key() == Qt.Key.Key_Escape or note_enter:
                    if fw is self.lePick:
                        self._finish_pick_edit()
                    elif fw is self.leCut:
                        self._finish_cut_edit()
                    else:
                        fw.clearFocus()
                        self.setFocus(Qt.FocusReason.ShortcutFocusReason)
                    return True
                return False
            if self._handle_key(ev.key(), ev.modifiers()):
                return True
        return super().eventFilter(obj, ev)

    def _handle_key(self, key, mods) -> bool:
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)

        if ctrl and shift and key == Qt.Key.Key_S:
            self._save_as()
        elif ctrl and key == Qt.Key.Key_S:
            self._save()
        elif ctrl and key == Qt.Key.Key_O:
            self._open_results()
        elif key == Qt.Key.Key_Escape:
            self.close()
        elif key == Qt.Key.Key_0:
            self._decide(0)
        elif key == Qt.Key.Key_1:
            self._decide(1)
        elif key == Qt.Key.Key_F:
            if not self._goto(self.pos + 1):
                QMessageBox.information(
                    self, "Info", "This is the last record in the current view."
                )
        elif key == Qt.Key.Key_B:
            self._goto(self.pos - 1)
        elif key == Qt.Key.Key_N:
            self._skip_to_next_unchecked()
        elif key == Qt.Key.Key_M:
            self._goto_note(-1 if shift else 1)
        elif key == Qt.Key.Key_G:
            self._goto_dialog()
        elif key == Qt.Key.Key_X:
            self._enter_pick_edit()
        elif key == Qt.Key.Key_V:
            self._enter_cut_edit()
        elif key == Qt.Key.Key_I:
            self.txtNote.setFocus(Qt.FocusReason.ShortcutFocusReason)
            self.txtNote.moveCursor(QTextCursor.MoveOperation.End)
        elif shift and key == Qt.Key.Key_D:
            self._clear_cut()
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            n = 100 if ctrl else (10 if shift else 1)
            self._nudge(n if key == Qt.Key.Key_Right else -n)
        elif key == Qt.Key.Key_C:
            self._adopt_auto()
        elif key in (Qt.Key.Key_D, Qt.Key.Key_Delete):
            self._clear_manual()
        elif key == Qt.Key.Key_Z:
            self._zoom_to_pick()
        elif key in (Qt.Key.Key_A, Qt.Key.Key_S):
            cx = self._pick_center()
            if cx is None:
                cx = self._view_center_x()
            self._zoom_by_factor(0.5 if key == Qt.Key.Key_A else 2.0, cx)
        elif key in (Qt.Key.Key_Q, Qt.Key.Key_W):
            self._zoom_by_factor(
                0.5 if key == Qt.Key.Key_Q else 2.0, self._view_center_x()
            )
        elif key == Qt.Key.Key_R:
            self._reset_zoom()
        elif key == Qt.Key.Key_Y:
            self._fit_y_to_view()
        elif key == Qt.Key.Key_E:
            self.chkBandpass.setChecked(
                not self.chkBandpass.isChecked()
            )  # toggled → _update_waves
        elif key == Qt.Key.Key_T:
            self.chkTheory.setChecked(
                not self.chkTheory.isChecked()
            )  # toggled → _on_toggle_lines
        elif key == Qt.Key.Key_U:
            self.chkRanges.setChecked(not self.chkRanges.isChecked())
        elif key in (Qt.Key.Key_H, Qt.Key.Key_F1):
            self._show_help()
        else:
            return False
        return True


# ==========================================================================
# CLI
# ==========================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="p_pick_checker/app.py",
        description="Review / correct auto P picks and accept or reject records.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_TEXT,
    )
    ap.add_argument(
        "-i",
        "--input",
        required=True,
        help="base csv",
    )
    ap.add_argument(
        "-o",
        "--output",
        default=None,
        help="output csv (optional; can also be chosen in the GUI). If it exists, its check columns are resumed",
    )
    ap.add_argument(
        "--status",
        default=None,
        help="comma-separated p_status values to show, e.g. review_edge,review_multiple  "
        f"(choices: {','.join(P_STATUS_ALL)})",
    )
    ap.add_argument(
        "--query",
        default=None,
        help="pandas query to select rows, e.g. \"mw >= 7.0 and obs_network_id == '01'\"",
    )
    ap.add_argument(
        "--unchecked-only",
        action="store_true",
        help="show only records without accept_or_reject "
        "(with --list: only the ones not checked in that list yet)",
    )
    ap.add_argument(
        "--list",
        default=None,
        metavar="CSV",
        help="csv with one smrec_id per row (e.g. reject candidates). Only these records are shown, "
        "in the order of the csv, so 0 / 1 moves on to the next one in the list. 0 / 1 also writes "
        "the file name of the csv to the checked_list column, and the next run starts at the first "
        "record that does not have it yet",
    )
    ap.add_argument(
        "--path-map",
        action="append",
        default=[],
        metavar="SRC=DST",
        help="replace the leading part of ascii_path, e.g. /mnt/e=E:  (repeatable)",
    )
    ap.add_argument(
        "--start",
        default=None,
        metavar="SMREC_ID",
        help="start at this smrec_id (default: first unchecked)",
    )
    ap.add_argument(
        "--autosave",
        type=int,
        default=0,
        metavar="N",
        help="save automatically every N decisions (0: off)",
    )
    ap.add_argument(
        "--zoom-window",
        type=float,
        default=4.0,
        metavar="SEC",
        help="width of the Z zoom window in seconds",
    )
    ap.add_argument("--font-size", type=int, default=20, metavar="PT")
    ap.add_argument(
        "--hide-theory",
        action="store_true",
        help="start with theory P/S lines hidden (toggle with T)",
    )
    ap.add_argument(
        "--hide-ranges",
        action="store_true",
        help="start with search/input range bands hidden (toggle with U)",
    )
    return ap


def main(argv=None) -> int:
    opts = build_parser().parse_args(argv)

    try:
        ds, log = Dataset.load(opts.input, opts.output, opts.path_map)
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(log)
    statuses = (
        [s.strip() for s in opts.status.split(",") if s.strip()]
        if opts.status
        else None
    )
    unknown = [s for s in statuses or [] if s not in P_STATUS_ALL]
    if unknown:
        print(f"Warning: unknown p_status in --status: {unknown}", file=sys.stderr)
    try:
        print(ds.set_view(statuses, opts.query, opts.unchecked_only, opts.list))
    except Exception as e:  # syntax error in pandas.query, unreadable --list CSV, etc.
        print(f"Error in --query / --list: {e}", file=sys.stderr)
        return 1
    if len(ds.view) == 0:
        print("No records to show with the given filters.")
        return 1

    app = QApplication(sys.argv[:1])
    w = Main(ds, opts)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
