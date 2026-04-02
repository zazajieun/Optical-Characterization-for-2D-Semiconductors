"""
Optical Characterization Pipeline — GUI
Wires directly to: Spectrometer.py, ScanPlanning.py, exportasci.py,
                   DataExport.py, visual.py, esp302.py, Test_code.py

Place this file in the same folder as all the above .py files, then run:
    pip install PyQt5 numpy matplotlib
    python pipeline_ui.py
"""

import sys
import os
import math
import time
import threading
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.cm as cm

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QComboBox,
    QDoubleSpinBox, QSpinBox, QGroupBox, QTabWidget, QTextEdit,
    QFrame, QSplitter, QSizePolicy, QProgressBar, QFormLayout,
    QFileDialog, QMessageBox, QCheckBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject
from PyQt5.QtGui import QColor, QPalette, QTextCursor
from PyQt5.QtWidgets import QApplication

# ── Import your project modules ───────────────────────────────────────────────
# All files must live in the same directory as this script.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from Spectrometer import Spectrometer
from ScanPlanning import ScanPlanner
from exportasci import MatrixExporter
from DataExport import DataExporter
from visual import HeatmapVisualizer
import esp302
from Test_code import FakeESP302

# Inject the simulator so esp302 works without real hardware
esp302.ESP_CLASS = FakeESP302

# ─── COLOURS / STYLESHEET ────────────────────────────────────────────────────
DARK_BG   = "#0f1117"
PANEL_BG  = "#161b22"
CARD_BG   = "#1c2128"
BORDER    = "#30363d"
TEXT_PRI  = "#e6edf3"
TEXT_SEC  = "#8b949e"
ACCENT    = "#58a6ff"
GREEN     = "#3fb950"
AMBER     = "#d29922"
RED       = "#f85149"
BLUE_DIM  = "#1f6feb"

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {DARK_BG}; color: {TEXT_PRI};
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 12px;
}}
QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius:6px; background:{PANEL_BG}; }}
QTabBar::tab {{ background:{PANEL_BG}; color:{TEXT_SEC}; padding:7px 18px;
    border:1px solid transparent; border-bottom:none; border-radius:4px 4px 0 0; }}
QTabBar::tab:selected {{ background:{CARD_BG}; color:{TEXT_PRI}; border-color:{BORDER}; }}
QTabBar::tab:hover:!selected {{ color:{TEXT_PRI}; }}
QGroupBox {{ border:1px solid {BORDER}; border-radius:6px; margin-top:8px;
    padding-top:4px; font-weight:600; color:{TEXT_SEC}; font-size:11px; letter-spacing:0.05em; }}
QGroupBox::title {{ subcontrol-origin:margin; left:10px; padding:0 4px;
    background:{DARK_BG}; text-transform:uppercase; }}
QPushButton {{ background-color:{CARD_BG}; color:{TEXT_PRI}; border:1px solid {BORDER};
    border-radius:6px; padding:6px 16px; font-size:12px; font-weight:500; }}
QPushButton:hover {{ background-color:#2d333b; border-color:{ACCENT}; }}
QPushButton:pressed {{ background-color:#22272e; }}
QPushButton:disabled {{ color:{TEXT_SEC}; border-color:{BORDER}; background-color:{PANEL_BG}; }}
QPushButton#run_btn {{ background-color:{BLUE_DIM}; color:white; border:none;
    font-size:13px; font-weight:600; padding:9px 20px; border-radius:6px; }}
QPushButton#run_btn:hover {{ background-color:{ACCENT}; }}
QPushButton#run_btn:disabled {{ background-color:#21262d; color:{TEXT_SEC}; }}
QPushButton#abort_btn {{ background-color:transparent; color:{RED};
    border:1px solid {RED}55; font-size:11px; font-weight:600;
    padding:4px 12px; border-radius:5px; letter-spacing:0.05em; }}
QPushButton#abort_btn:hover {{ background-color:#3d1c1c; }}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox {{
    background-color:{CARD_BG}; color:{TEXT_PRI}; border:1px solid {BORDER};
    border-radius:5px; padding:4px 8px; font-size:12px; }}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus {{ border-color:{ACCENT}; }}
QComboBox::drop-down {{ border:none; width:20px; }}
QComboBox QAbstractItemView {{ background-color:{CARD_BG}; color:{TEXT_PRI};
    border:1px solid {BORDER}; selection-background-color:{BLUE_DIM}; }}
QTextEdit {{ background-color:{PANEL_BG}; color:{TEXT_PRI}; border:1px solid {BORDER};
    border-radius:5px; font-family:'Consolas','Courier New',monospace; font-size:10px; }}
QScrollBar:vertical {{ background:{PANEL_BG}; width:8px; border-radius:4px; }}
QScrollBar::handle:vertical {{ background:{BORDER}; border-radius:4px; min-height:24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
QProgressBar {{ background-color:{CARD_BG}; border:1px solid {BORDER}; border-radius:4px;
    height:6px; text-align:center; font-size:10px; color:{TEXT_SEC}; }}
QProgressBar::chunk {{ background-color:{ACCENT}; border-radius:4px; }}
QSplitter::handle {{ background:{BORDER}; width:1px; }}
QCheckBox {{ color:{TEXT_SEC}; }}
QCheckBox::indicator {{ width:14px; height:14px; border:1px solid {BORDER};
    border-radius:3px; background:{CARD_BG}; }}
QCheckBox::indicator:checked {{ background:{BLUE_DIM}; border-color:{BLUE_DIM}; }}
"""

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def lbl(text, color=TEXT_SEC, size=11, bold=False):
    w = QLabel(text)
    w.setStyleSheet(f"color:{color};font-size:{size}px;{'font-weight:600;' if bold else ''}")
    return w

def hline():
    f = QFrame(); f.setFrameShape(QFrame.HLine)
    f.setStyleSheet(f"color:{BORDER};"); return f

class ValLabel(QLabel):
    def __init__(self, text="—"):
        super().__init__(text)
        self._base = f"font-family:'Consolas','Courier New',monospace;font-size:11px;"
        self.setStyleSheet(f"color:{TEXT_PRI};{self._base}")
    def ok(self, t):    self.setText(t); self.setStyleSheet(f"color:{GREEN};{self._base}")
    def moving(self, t):self.setText(t); self.setStyleSheet(f"color:{ACCENT};{self._base}")
    def err(self, t):   self.setText(t); self.setStyleSheet(f"color:{RED};{self._base}")
    def normal(self, t):self.setText(t); self.setStyleSheet(f"color:{TEXT_PRI};{self._base}")

# ─── SIGNALS ─────────────────────────────────────────────────────────────────
class Sig(QObject):
    spectrum    = pyqtSignal(int, float, np.ndarray, np.ndarray)  # idx, angle, wl, spec
    hw_update   = pyqtSignal(dict)
    log         = pyqtSignal(str, str)   # msg, level
    complete    = pyqtSignal()
    aborted     = pyqtSignal()
    error       = pyqtSignal(str)
    ref_captured = pyqtSignal(np.ndarray, np.ndarray)  # wl, spectrum at 0°

# ─── MATPLOTLIB CANVASES ─────────────────────────────────────────────────────
class HeatCanvas(FigureCanvas):
    """Wraps visual.HeatmapVisualizer inside a Qt canvas."""
    def __init__(self):
        # tight_layout=True clips axis labels when the canvas is small.
        # We use explicit subplots_adjust in init_viz instead.
        self.fig = Figure(facecolor=PANEL_BG, tight_layout=False)
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._viz = None
        self._ax_msg = self.fig.add_subplot(111)
        self._ax_msg.set_facecolor(CARD_BG)
        self._ax_msg.text(0.5, 0.5, "Start a scan to populate the matrix",
                          ha='center', va='center', color=TEXT_SEC, fontsize=11,
                          transform=self._ax_msg.transAxes)
        self._ax_msg.set_xticks([]); self._ax_msg.set_yticks([])
        for sp in self._ax_msg.spines.values(): sp.set_edgecolor(BORDER)
        self.draw_idle()
        self._initialized = False

    def init_viz(self, wavelengths, angles, title="Vector Compensated Spectroscopy Matrix"):
        self.fig.clear()

        # Explicit margins so axis labels and colorbar are never clipped.
        # left/right/bottom/top are figure fractions; hspace is vertical gap between rows.
        self.fig.subplots_adjust(left=0.10, right=0.88, bottom=0.08,
                                 top=0.93, hspace=0.52, wspace=0.05)

        # gridspec: heatmap takes ~65 % of height, spectrum ~35 %
        gs = self.fig.add_gridspec(2, 2,
                                   height_ratios=[2, 1],
                                   width_ratios=[20, 1],
                                   hspace=0.52, wspace=0.05)
        ax_heat = self.fig.add_subplot(gs[0, 0])
        ax_cbar = self.fig.add_subplot(gs[0, 1])
        ax_spec = self.fig.add_subplot(gs[1, :])

        for ax in (ax_heat, ax_spec):
            ax.set_facecolor(CARD_BG)
            ax.tick_params(colors=TEXT_SEC, labelsize=9, pad=3)
            for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

        self._data_matrix = np.full((len(angles), len(wavelengths)), np.nan)
        self._wavelengths = wavelengths
        self._angles      = angles
        self._ref_spectrum = None   # stores 0° reference once captured

        self._im = ax_heat.imshow(
            self._data_matrix, aspect='auto', origin='lower', cmap='viridis',
            extent=[wavelengths[0], wavelengths[-1], angles[0], angles[-1]],
            interpolation='nearest')
        ax_heat.set_xlabel('Wavelength (nm)', color=TEXT_SEC, fontsize=10, labelpad=4)
        ax_heat.set_ylabel('Angle (°)',       color=TEXT_SEC, fontsize=10, labelpad=4)
        ax_heat.set_title(title, color=TEXT_PRI, fontsize=11, fontweight='bold', pad=5)
        ax_heat.xaxis.label.set_color(TEXT_SEC)
        ax_heat.yaxis.label.set_color(TEXT_SEC)

        self._cb = self.fig.colorbar(self._im, cax=ax_cbar)
        self._cb.set_label('Intensity (counts)', color=TEXT_SEC, fontsize=9)
        self._cb.ax.yaxis.set_tick_params(color=TEXT_SEC, labelsize=8)
        plt.setp(self._cb.ax.yaxis.get_ticklabels(), color=TEXT_SEC)

        ax_spec.set_xlabel('Wavelength (nm)',    color=TEXT_SEC, fontsize=10, labelpad=4)
        ax_spec.set_ylabel('Intensity (counts)', color=TEXT_SEC, fontsize=10, labelpad=4)
        ax_spec.set_title('Current spectrum', color=TEXT_PRI, fontsize=10, pad=4)
        ax_spec.grid(True, color=BORDER, linewidth=0.5, alpha=0.5)

        self._ax_heat   = ax_heat
        self._ax_spec   = ax_spec
        self._ax_cbar   = ax_cbar
        self._title_base = title
        self._initialized = True
        self.draw_idle()

    def update_data(self, angle_idx, angle, spectrum):
        if not self._initialized:
            return
        self._data_matrix[angle_idx, :] = spectrum
        valid = self._data_matrix[~np.isnan(self._data_matrix)]
        if len(valid):
            self._im.set_data(self._data_matrix)
            self._im.set_clim(np.percentile(valid, 1), np.percentile(valid, 99))
            self._cb.update_normal(self._im)

        total = len(self._angles)
        pct = (angle_idx + 1) / total * 100
        self._ax_heat.set_title(
            f"{self._title_base} — {angle_idx+1}/{total} ({pct:.0f}%)",
            color=TEXT_PRI, fontsize=11, fontweight='bold', pad=5)

        # ── spectrum panel ────────────────────────────────────────────────────
        self._ax_spec.clear()
        self._ax_spec.set_facecolor(CARD_BG)
        self._ax_spec.tick_params(colors=TEXT_SEC, labelsize=9, pad=3)
        for sp in self._ax_spec.spines.values(): sp.set_edgecolor(BORDER)

        # Draw reference first so it sits behind the live trace
        if self._ref_spectrum is not None:
            self._ax_spec.plot(self._wavelengths, self._ref_spectrum,
                               color=AMBER, linewidth=1.0, linestyle='--',
                               alpha=0.75, label='Reference (0°)', zorder=1)

        self._ax_spec.plot(self._wavelengths, spectrum,
                           color=ACCENT, linewidth=1.4,
                           label=f'θ = {angle:.2f}°', zorder=2)

        self._ax_spec.set_xlabel('Wavelength (nm)',    color=TEXT_SEC, fontsize=10, labelpad=4)
        self._ax_spec.set_ylabel('Intensity (counts)', color=TEXT_SEC, fontsize=10, labelpad=4)
        self._ax_spec.set_title(f'Current spectrum  —  θ = {angle:.2f}°',
                                color=TEXT_PRI, fontsize=10, pad=4)
        self._ax_spec.grid(True, color=BORDER, linewidth=0.5, alpha=0.5)
        self._ax_spec.legend(loc='upper right', fontsize=8,
                             facecolor=CARD_BG, edgecolor=BORDER,
                             labelcolor=TEXT_SEC)

        # Y-axis range: accommodate both live and reference
        all_vals = list(spectrum)
        if self._ref_spectrum is not None:
            all_vals += list(self._ref_spectrum)
        mn, mx = min(all_vals), max(all_vals)
        margin = 0.1 * (mx - mn) if mx > mn else 50
        self._ax_spec.set_ylim(mn - margin, mx + margin)
        self.draw_idle()

    def set_reference(self, spectrum):
        """Store a 0° reference spectrum to overlay on every subsequent update."""
        self._ref_spectrum = np.array(spectrum, dtype=float)

    def clear_reference(self):
        self._ref_spectrum = None

    def mark_complete(self):
        if self._initialized:
            self._ax_heat.set_title(f"{self._title_base}  [COMPLETE]",
                                    color=GREEN, fontsize=11, fontweight='bold', pad=6)
            self.draw_idle()

    def save(self, filepath, dpi=300):
        if self._initialized:
            self.fig.savefig(filepath, dpi=dpi, bbox_inches='tight',
                             facecolor=self.fig.get_facecolor())

    def get_data_matrix(self):
        return self._data_matrix.copy() if self._initialized else None

    def create_summary_fig(self, selected_angles=None):
        """Delegates to visual.HeatmapVisualizer.create_summary_fig logic."""
        if not self._initialized:
            return None
        if selected_angles is None:
            n = min(6, len(self._angles))
            idxs = np.linspace(0, len(self._angles) - 1, n, dtype=int)
            selected_angles = self._angles[idxs]

        fig = plt.figure(figsize=(14, 10), facecolor='white')
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1],
                              width_ratios=[20, 1], hspace=0.3, wspace=0.05)
        ax_h = fig.add_subplot(gs[0, 0])
        ax_c = fig.add_subplot(gs[0, 1])
        valid = self._data_matrix[~np.isnan(self._data_matrix)]
        vmin = np.percentile(valid, 1) if len(valid) else 0
        vmax = np.percentile(valid, 99) if len(valid) else 1
        im = ax_h.imshow(self._data_matrix, aspect='auto', origin='lower',
                         cmap='viridis',
                         extent=[self._wavelengths[0], self._wavelengths[-1],
                                 self._angles[0], self._angles[-1]],
                         vmin=vmin, vmax=vmax)
        ax_h.set_xlabel('Wavelength (nm)', fontsize=11)
        ax_h.set_ylabel('Angle (°)', fontsize=11)
        ax_h.set_title(self._title_base, fontsize=13, fontweight='bold')
        plt.colorbar(im, cax=ax_c, label='Intensity (counts)')

        ax_s = fig.add_subplot(gs[1, :])
        colors = cm.rainbow(np.linspace(0, 1, len(selected_angles)))
        for angle, color in zip(selected_angles, colors):
            idx = np.argmin(np.abs(self._angles - angle))
            spec = self._data_matrix[idx, :]
            if not np.all(np.isnan(spec)):
                ax_s.plot(self._wavelengths, spec, color=color,
                          linewidth=1.5, label=f'{angle:.1f}°', alpha=0.8)
        ax_s.set_xlabel('Wavelength (nm)', fontsize=11)
        ax_s.set_ylabel('Intensity (counts)', fontsize=11)
        ax_s.set_title('Selected spectra', fontsize=11)
        ax_s.legend(loc='upper right', ncol=3, fontsize=9)
        ax_s.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig

    # ── Publication figures — matching generate_heatmap.py exactly ───────────

    def create_measured_fig(self, target_fig=None):
        """Raw λ–θ heatmap + all spectra overlaid (viridis). White background."""
        if not self._initialized:
            return None
        matrix = self._data_matrix
        wl     = self._wavelengths
        angles = self._angles

        if target_fig is None:
            fig = plt.figure(figsize=(12, 9))
        else:
            fig = target_fig
            fig.clear() # Clear the existing UI canvas figure

        fig.patch.set_facecolor('white')
        axes = fig.subplots(2, 1, gridspec_kw={'height_ratios': [2.2, 1], 'hspace': 0.55})

        valid = matrix[~np.isnan(matrix)]
        vmin  = np.nanpercentile(valid, 1)  if len(valid) else 0
        vmax  = np.nanpercentile(valid, 99) if len(valid) else 1

        im = axes[0].imshow(
            matrix, aspect='auto', origin='lower', cmap='viridis',
            extent=[wl[0], wl[-1], angles[0], angles[-1]],
            vmin=vmin, vmax=vmax, interpolation='nearest')
            
        cbar = fig.colorbar(im, ax=axes[0], fraction=0.03, pad=0.02)
        cbar.set_label('Intensity (counts)', fontsize=10)
        axes[0].set_xlabel('Wavelength (nm)', fontsize=11, labelpad=4)
        axes[0].set_ylabel('Angle θ (°)',     fontsize=11, labelpad=4)
        axes[0].set_title('λ–θ Intensity Matrix (measured data)',
                          fontsize=13, fontweight='bold', pad=8)
        axes[0].tick_params(labelsize=9)

        colours = cm.viridis(np.linspace(0.1, 0.9, len(angles)))
        for i, (angle, color) in enumerate(zip(angles, colours)):
            row = matrix[i, :]
            if not np.all(np.isnan(row)):
                axes[1].plot(wl, row, color=color, linewidth=1.0,
                             alpha=0.85, label=f'{angle:.0f}°')
                             
        axes[1].set_xlabel('Wavelength (nm)',    fontsize=11, labelpad=4)
        axes[1].set_ylabel('Intensity (counts)', fontsize=11, labelpad=4)
        axes[1].set_title('All spectra overlaid', fontsize=11, pad=5)
        axes[1].tick_params(labelsize=9)
        axes[1].grid(True, alpha=0.25, linewidth=0.5)
        axes[1].legend(loc='upper right', ncol=4, fontsize=8,
                       framealpha=0.85, edgecolor='#cccccc')

        fig.subplots_adjust(left=0.09, right=0.94, bottom=0.08, top=0.94)
        return fig

    def create_normalised_fig(self, ref_spectrum=None, target_fig=None):
        """λ–θ matrix divided by the 0° reference + normalised spectra (plasma)."""
        if not self._initialized:
            return None
        matrix = self._data_matrix
        wl     = self._wavelengths
        angles = self._angles

        # Determine the reference spectrum
        if ref_spectrum is not None:
            ref = np.asarray(ref_spectrum, dtype=float)
        elif self._ref_spectrum is not None:
            ref = self._ref_spectrum
        else:
            ref = None

        # SAFETY CHECK: If the reference length doesn't match the matrix length,
        # it's likely a leftover from a dry-run. Fall back to the 0° row.
        if ref is None or len(ref) != matrix.shape[1]:
            ref_idx = np.argmin(np.abs(angles - 0.0))
            ref = matrix[ref_idx, :].copy()

        # Prevent divide-by-zero errors in normalization
        ref_safe = np.where(ref <= 0, 1e-6, ref)
        norm = matrix / ref_safe[np.newaxis, :]

        if target_fig is None:
            fig = plt.figure(figsize=(12, 9))
        else:
            fig = target_fig
            fig.clear() # Clear the existing UI canvas figure

        fig.patch.set_facecolor('white')
        axes = fig.subplots(2, 1, gridspec_kw={'height_ratios': [2.2, 1], 'hspace': 0.55})

        vmin2 = np.nanpercentile(norm, 1)
        vmax2 = np.nanpercentile(norm, 99)

        im2 = axes[0].imshow(
            norm, aspect='auto', origin='lower', cmap='plasma',
            extent=[wl[0], wl[-1], angles[0], angles[-1]],
            vmin=vmin2, vmax=vmax2, interpolation='nearest')
            
        cbar2 = fig.colorbar(im2, ax=axes[0], fraction=0.03, pad=0.02)
        cbar2.set_label('Normalised intensity  (I / I₀)', fontsize=10)
        axes[0].set_xlabel('Wavelength (nm)', fontsize=11, labelpad=4)
        axes[0].set_ylabel('Angle θ (°)',     fontsize=11, labelpad=4)
        axes[0].set_title('λ–θ Normalised Matrix  (÷ 0° reference)',
                          fontsize=13, fontweight='bold', pad=8)
        axes[0].tick_params(labelsize=9)

        colours2 = cm.plasma(np.linspace(0.15, 0.85, len(angles)))
        for i, (angle, color) in enumerate(zip(angles, colours2)):
            row = norm[i, :]
            if not np.all(np.isnan(row)):
                axes[1].plot(wl, row, color=color, linewidth=1.0,
                             alpha=0.85, label=f'{angle:.0f}°')
                             
        axes[1].axhline(1.0, color='black', linewidth=0.8,
                        linestyle='--', alpha=0.5, label='Reference (1.0)')
        axes[1].set_xlabel('Wavelength (nm)',               fontsize=11, labelpad=4)
        axes[1].set_ylabel('Normalised intensity  (I / I₀)', fontsize=11, labelpad=4)
        axes[1].set_title('Normalised spectra', fontsize=11, pad=5)
        axes[1].tick_params(labelsize=9)
        axes[1].grid(True, alpha=0.25, linewidth=0.5)
        axes[1].legend(loc='upper right', ncol=4, fontsize=8,
                       framealpha=0.85, edgecolor='#cccccc')

        fig.subplots_adjust(left=0.09, right=0.94, bottom=0.08, top=0.94)
        return fig


# ─── SCAN WORKER ─────────────────────────────────────────────────────────────
class ScanWorker(threading.Thread):
    def __init__(self, cfg: dict, sig: Sig, abort: threading.Event):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.sig = sig
        self.abort = abort

    def run(self):
        cfg = self.cfg
        sig = self.sig

        try:
            # ── 1. Spectrometer ───────────────────────────────────────────────
            sig.log.emit("Initializing spectrometer…", "info")
            spec = Spectrometer(dry_run=cfg['dry_run'])
            ok = spec.configure(
                exposure_time=cfg['exposure'],
                readout_mode=1,
                grating=cfg['grating'],
                temp_setpoint=cfg['temp']
            )
            if not ok:
                sig.error.emit("Spectrometer configuration failed.")
                return
            sig.log.emit(f"Spectrometer ready  (dry_run={cfg['dry_run']}, "
                         f"exp={cfg['exposure']}s, grating={cfg['grating']})", "ok")

            # Acquire baseline wavelength axis
            wl, _ = spec.acquire_spectrum()
            if wl is None:
                sig.error.emit("Could not acquire baseline spectrum.")
                return

            # ── 2. ESP302 ─────────────────────────────────────────────────────
            sig.log.emit(f"Connecting ESP302 @ {cfg['ip']}:{cfg['port']}…", "info")
            esp302.open_instrument(cfg['ip'], cfg['port'], cfg['esp_timeout'])
            sig.log.emit("ESP302 connected.", "ok")

            # ── 3. ScanPlanner → trajectory ───────────────────────────────────
            planner = ScanPlanner(cfg['start'], cfg['end'], cfg['step'])
            trajectory = planner.get_trajectory()
            sig.log.emit(
                f"Trajectory: {len(trajectory)} pts  "
                f"({cfg['start']}°→{cfg['end']}°, step {cfg['step']}°)", "info")

            # ── 4. DataExporter (per-angle raw ASCII) ─────────────────────────
            date_str = datetime.now().strftime("%Y-%m-%d")
            ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
            export_dir = Path(cfg['output_dir']) / "Matrix_Exports" / date_str
            export_dir.mkdir(parents=True, exist_ok=True)
            raw_dir = Path(cfg['output_dir']) / "Raw_Spectra" / date_str
            raw_dir.mkdir(parents=True, exist_ok=True)

            raw_exporter = DataExporter(
                output_directory=str(raw_dir),
                base_filename=f"scan_{ts_str}"
            )
            matrix_exporter = MatrixExporter(
                wavelengths=wl,
                angles=trajectory,
                output_dir=str(export_dir)
            )

            # ── 5. Reference capture (0° transmission) ───────────────────────
            if cfg.get('capture_ref', False):
                sig.log.emit("Capturing reference spectrum at 0°…", "info")
                esp302.select_axis(3); esp302.move(0.0, timeout_ms=cfg['esp_timeout'])
                time.sleep(0.3)
                spec.current_angle = 0.0
                _, ref_intensities = spec.acquire_spectrum()
                if ref_intensities is not None:
                    ref_path = str(raw_dir / f"{ts_str}_reference_0deg.txt")
                    raw_exporter.save_raw_ascii(0.0, wl, ref_intensities)
                    sig.ref_captured.emit(wl, ref_intensities)
                    sig.log.emit("Reference spectrum captured and saved.", "ok")
                else:
                    sig.log.emit("Reference acquisition failed — continuing without.", "warn")
            else:
                # Baseline only (no reference overlay)
                sig.log.emit("Acquiring baseline spectrum…", "info")
                _, baseline = spec.acquire_spectrum()
                if baseline is not None:
                    raw_exporter.save_raw_ascii(0.0, wl, baseline)
                    sig.log.emit("Baseline saved.", "ok")

            # ── 6. Main sweep ─────────────────────────────────────────────────
            sig.log.emit("=== Starting vector-compensated sweep ===", "scan")
            L_ms = cfg['dist']
            spd  = cfg['steps_per_deg']

            for i, angle in enumerate(trajectory):
                if self.abort.is_set():
                    esp302.abort_all_axes()
                    esp302.power_off()
                    sig.aborted.emit()
                    return

                th = math.radians(angle)
                target_x = L_ms * math.sin(2 * th)
                target_z = L_ms * math.cos(2 * th)
                pico_steps = int(angle * spd)

                sig.log.emit(
                    f"Pt {i+1}/{len(trajectory)}  θ={angle:.2f}°  "
                    f"X={target_x:.3f} mm  Z={target_z:.3f} mm  "
                    f"Pico={pico_steps} steps", "scan")

                # Move ESP302 axes
                esp302.select_axis(1); esp302.move(target_x, timeout_ms=cfg['esp_timeout'])
                esp302.select_axis(2); esp302.move(target_z, timeout_ms=cfg['esp_timeout'])
                esp302.select_axis(3); esp302.move(angle,    timeout_ms=cfg['esp_timeout'])

                sig.hw_update.emit({
                    'esp1': round(target_x, 3),
                    'esp2': round(target_z, 3),
                    'esp3': round(float(angle), 3),
                    'pico3': pico_steps,
                    'idx': i,
                    'total': len(trajectory),
                })

                # Acquire spectrum
                spec.current_angle = angle
                _, intensities = spec.acquire_spectrum()
                if intensities is None:
                    sig.log.emit(f"  [WARN] Spectrum acquisition failed at θ={angle}", "warn")
                    continue

                # Feed both exporters
                matrix_exporter.add_spec(angle=angle, spectrum=intensities, angle_idx=i)
                raw_exporter.save_raw_ascii(angle, wl, intensities)

                sig.spectrum.emit(i, float(angle), wl, intensities)
                

            # ── 7. Post-scan export ───────────────────────────────────────────
            sig.log.emit("Scan complete — exporting data…", "ok")
            prefix = f"VectorScan_{ts_str}"
            exports = matrix_exporter.export_all_formats(prefix=prefix)
            for fmt, path in exports.items():
                sig.log.emit(f"  Saved {fmt}: {path}", "ok")

            # Store export info for the UI to use for figure saving
            sig.log.emit(f"__EXPORT_DIR__:{export_dir}", "info")
            sig.log.emit(f"__PREFIX__:{prefix}", "info")

            esp302.stop_polling()
            esp302.power_off()
            spec.shutdown()
            sig.complete.emit()

        except Exception as exc:
            sig.log.emit(f"ERROR in scan worker: {exc}", "err")
            sig.error.emit(str(exc))
            try:
                esp302.stop_polling()
                esp302.power_off()
            except Exception:
                pass


# ─── MAIN WINDOW ─────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Optical Characterization Pipeline")
        self.resize(1340, 800)
        self.setMinimumSize(960, 620)
        self.setStyleSheet(STYLESHEET)

        self._scanning   = False
        self._abort_evt  = threading.Event()
        self._sig        = Sig()
        self._worker     = None
        self._export_dir = None
        self._prefix     = None
        self._wl         = None
        self._trajectory = None
        self._ref_spectrum = None
        self._ref_wl       = None

        # Connect signals
        self._sig.spectrum.connect(self._on_spectrum)
        self._sig.hw_update.connect(self._on_hw)
        self._sig.log.connect(self._log)
        self._sig.complete.connect(self._on_complete)
        self._sig.aborted.connect(self._on_aborted)
        self._sig.error.connect(self._on_error)
        self._sig.ref_captured.connect(self._on_ref_captured)
        
        # Build the UI layout
        self._build_ui()
        
        self._log("Pipeline UI ready — all modules loaded.", "ok")
        self._log("Dry run mode active (FakeESP302 + Spectrometer simulation).", "warn")

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        c = QWidget(); self.setCentralWidget(c)
        root = QVBoxLayout(c)
        root.setContentsMargins(0, 0, 0, 0); root.setSpacing(0)
        root.addWidget(self._topbar())
        sp = QSplitter(Qt.Horizontal); sp.setHandleWidth(1)
        sp.addWidget(self._left())
        sp.addWidget(self._center())
        sp.addWidget(self._right())
        sp.setSizes([230, 840, 270]); sp.setStretchFactor(1, 1)
        root.addWidget(sp, 1)

    # ── TOP BAR ───────────────────────────────────────────────────────────────
    def _topbar(self):
        bar = QWidget(); bar.setFixedHeight(44)
        bar.setStyleSheet(f"background:{PANEL_BG};border-bottom:1px solid {BORDER};")
        lay = QHBoxLayout(bar); lay.setContentsMargins(16, 0, 16, 0)
        title = QLabel("Optical Characterization Pipeline")
        title.setStyleSheet(f"color:{TEXT_SEC};font-size:11px;font-weight:600;letter-spacing:0.08em;")
        lay.addWidget(title); lay.addStretch()

        # Added: Load CSV and Reset buttons
        btn_load = QPushButton("Load CSV"); btn_load.setFixedHeight(26)
        btn_load.clicked.connect(self._load_csv_data)
        btn_reset = QPushButton("Reset UI"); btn_reset.setFixedHeight(26)
        btn_reset.clicked.connect(self.reset_ui)
        lay.addWidget(btn_load); lay.addWidget(btn_reset); lay.addSpacing(16)

        self._dot  = QLabel("●"); self._dot.setStyleSheet(f"color:{GREEN};font-size:10px;")
        self._stxt = QLabel("Idle — Dry Run")
        self._stxt.setStyleSheet(f"color:{TEXT_SEC};font-size:11px;font-weight:500;")
        pill = QWidget()
        pill.setStyleSheet(f"background:{CARD_BG};border:1px solid {BORDER};border-radius:12px;")
        pl = QHBoxLayout(pill); pl.setContentsMargins(10, 3, 10, 3); pl.setSpacing(6)
        pl.addWidget(self._dot); pl.addWidget(self._stxt)

        ab = QPushButton("Abort"); ab.setObjectName("abort_btn"); ab.clicked.connect(self._abort)
        lay.addWidget(pill); lay.addSpacing(8); lay.addWidget(ab)
        return bar

    # ── LEFT PANEL ────────────────────────────────────────────────────────────
    def _left(self):
        p = QWidget(); p.setMinimumWidth(215); p.setMaximumWidth(265)
        p.setStyleSheet(f"background:{DARK_BG};border-right:1px solid {BORDER};")
        lay = QVBoxLayout(p); lay.setContentsMargins(10, 10, 10, 10); lay.setSpacing(6)

        lay.addWidget(lbl("WORKFLOW", TEXT_SEC, 9, True)); lay.addSpacing(2)
        self._cards = []
        for num, title, sub in [
            ("1", "Macro alignment", "ESP302 linear axes"),
            ("2", "Micro alignment", "Picomotor 8742"),
            ("3", "Vector sweep",    "Angular scan + spectra"),
        ]:
            card = self._step_card(num, title, sub)
            self._cards.append(card); lay.addWidget(card['w'])

        lay.addSpacing(4); lay.addWidget(hline()); lay.addSpacing(4)
        lay.addWidget(lbl("HARDWARE STATUS", TEXT_SEC, 9, True)); lay.addSpacing(2)
        lay.addWidget(self._hw_grid())

        lay.addSpacing(4); lay.addWidget(hline()); lay.addSpacing(4)
        lay.addWidget(lbl("QUICK MOVE", TEXT_SEC, 9, True)); lay.addSpacing(2)
        lay.addWidget(self._quick_move_widget())
        lay.addStretch()
        return p

    def _step_card(self, num, title, sub):
        w = QFrame()
        w.setStyleSheet(f"QFrame{{background:{CARD_BG};border:1px solid {BORDER};border-radius:6px;}}")
        vl = QVBoxLayout(w); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(0)

        hdr = QWidget()
        hdr.setStyleSheet(f"background:{PANEL_BG};border-radius:6px 6px 0 0;")
        hl = QHBoxLayout(hdr); hl.setContentsMargins(8, 6, 8, 6)
        num_lbl = QLabel(num); num_lbl.setFixedSize(20, 20); num_lbl.setAlignment(Qt.AlignCenter)
        num_lbl.setStyleSheet(
            f"background:{DARK_BG};border:1px solid {BORDER};border-radius:10px;"
            f"color:{TEXT_SEC};font-size:10px;font-weight:600;")
        tl = QVBoxLayout(); tl.setSpacing(0)
        tl.addWidget(lbl(title, TEXT_PRI, 12, True))
        tl.addWidget(lbl(sub,   TEXT_SEC, 10))
        hl.addWidget(num_lbl); hl.addSpacing(6); hl.addLayout(tl)
        vl.addWidget(hdr)

        body = QWidget(); body.setStyleSheet(f"background:{CARD_BG};")
        fl = QFormLayout(body); fl.setContentsMargins(10, 6, 10, 6); fl.setSpacing(3)
        fl.setLabelAlignment(Qt.AlignLeft)
        vals = {}
        if num == "1":
            for k, l in [('e1','Axis 1 (X)'), ('e2','Axis 2 (Z)'), ('e3','Axis 3 (Rot)')]:
                v = ValLabel("0.000"); fl.addRow(lbl(l, TEXT_SEC, 10), v); vals[k] = v
        elif num == "2":
            for k, l in [('p1','Axis 1'), ('p2','Axis 2'), ('p3','Axis 3 (tilt)')]:
                v = ValLabel("0"); fl.addRow(lbl(l, TEXT_SEC, 10), v); vals[k] = v
        else:
            for k, l in [('prog','Progress'), ('theta','Current θ'), ('pct','Completion')]:
                v = ValLabel("—"); fl.addRow(lbl(l, TEXT_SEC, 10), v); vals[k] = v
        vl.addWidget(body)
        return {'w': w, 'num': num_lbl, 'vals': vals}

    def _hw_grid(self):
        from PyQt5.QtWidgets import QGridLayout
        w = QWidget(); g = QGridLayout(w); g.setContentsMargins(0,0,0,0); g.setSpacing(4)
        self._hw = {}
        items = [('Spectrometer', GREEN, 'Dry Run', 'spec'),
                 ('ESP302',       TEXT_SEC, 'Offline', 'esp'),
                 ('Picomotor',    TEXT_SEC, 'Sim',    'pico'),
                 ('Exposure',     TEXT_SEC, '0.5 s',  'exp')]
        for i, (name, color, val, key) in enumerate(items):
            cell = QFrame()
            cell.setStyleSheet(f"QFrame{{background:{CARD_BG};border:1px solid {BORDER};border-radius:5px;}}")
            cl = QVBoxLayout(cell); cl.setContentsMargins(6,4,6,4); cl.setSpacing(1)
            cl.addWidget(lbl(name.upper(), TEXT_SEC, 9, True))
            v = QLabel(val); v.setStyleSheet(f"color:{color};font-family:'Consolas','Courier New',monospace;font-size:11px;")
            cl.addWidget(v); g.addWidget(cell, i // 2, i % 2); self._hw[key] = v
        return w

    def _quick_move_widget(self):
        w = QWidget(); v = QVBoxLayout(w); v.setContentsMargins(0,0,0,0); v.setSpacing(4)
        self._qm_axis = QComboBox()
        self._qm_axis.addItems(["ESP Ax1 X (mm)", "ESP Ax2 Z (mm)", "ESP Ax3 Rot (°)",
                                 "Pico Ax1 (steps)", "Pico Ax2 (steps)", "Pico Ax3 (steps)"])
        self._qm_axis.setFixedHeight(26)
        self._qm_target = QDoubleSpinBox()
        self._qm_target.setRange(-9999, 9999); self._qm_target.setDecimals(3)
        self._qm_target.setFixedHeight(26)
        btn = QPushButton("Move"); btn.setFixedHeight(26); btn.clicked.connect(self._quick_move)
        v.addWidget(self._qm_axis); v.addWidget(self._qm_target); v.addWidget(btn)
        return w

    # ── CENTER PANEL ──────────────────────────────────────────────────────────
    def _center(self):
        p = QWidget(); p.setStyleSheet(f"background:{PANEL_BG};")
        lay = QVBoxLayout(p); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        tabs = QTabWidget()
        tabs.addTab(self._heatmap_tab(), "Heatmap")
        tabs.addTab(self._results_tab(), "Results")
        tabs.addTab(self._config_tab(),  "Configure")
        tabs.addTab(self._export_tab(),  "Export")
        lay.addWidget(tabs, 1)
        return p

    def _heatmap_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 12, 8); lay.setSpacing(8)
        self._heat_canvas = HeatCanvas()
        lay.addWidget(self._heat_canvas, 1)
        prog_row = QHBoxLayout()
        self._prog_lbl = lbl("Ready", TEXT_SEC, 10)
        self._prog_pct = lbl("0%", TEXT_SEC, 10)
        self._prog_bar = QProgressBar(); self._prog_bar.setValue(0)
        self._prog_bar.setFixedHeight(6); self._prog_bar.setTextVisible(False)
        prog_row.addWidget(self._prog_lbl, 1)
        prog_row.addWidget(self._prog_bar, 3)
        prog_row.addWidget(self._prog_pct)
        lay.addLayout(prog_row)
        return w

    def _results_tab(self):
        """Two sub-tabs: Measured (viridis) and Normalised (plasma),
        each with an embedded FigureCanvas matching generate_heatmap.py output."""
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 0, 0, 0); outer_lay.setSpacing(0)

        sub = QTabWidget()
        sub.setStyleSheet(
            f"QTabWidget::pane{{border:0;background:{PANEL_BG};}}"
            f"QTabBar::tab{{padding:5px 14px;font-size:11px;}}")

        # ── Measured sub-tab ──────────────────────────────────────────────────
        meas_w = QWidget(); meas_lay = QVBoxLayout(meas_w)
        meas_lay.setContentsMargins(8, 8, 8, 8); meas_lay.setSpacing(6)

        meas_toolbar = QHBoxLayout()
        meas_toolbar.addWidget(lbl("Raw λ–θ intensity  +  all spectra overlaid", TEXT_SEC, 10))
        meas_toolbar.addStretch()
        refresh_meas = QPushButton("Refresh")
        refresh_meas.setFixedHeight(26); refresh_meas.setFixedWidth(72)
        refresh_meas.clicked.connect(self._refresh_measured)
        save_meas = QPushButton("Save PNG")
        save_meas.setFixedHeight(26); save_meas.setFixedWidth(80)
        save_meas.clicked.connect(lambda: self._save_result_fig('measured'))
        meas_toolbar.addWidget(refresh_meas); meas_toolbar.addWidget(save_meas)
        meas_lay.addLayout(meas_toolbar)

        self._meas_canvas = FigureCanvas(Figure(facecolor='white', tight_layout=False))
        self._meas_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._meas_fig_ready = False
        ax_placeholder = self._meas_canvas.figure.add_subplot(111)
        ax_placeholder.set_facecolor('#f8f8f8')
        ax_placeholder.text(0.5, 0.5, "Run a scan, then click  Refresh",
                            ha='center', va='center', color='#888888', fontsize=11,
                            transform=ax_placeholder.transAxes)
        ax_placeholder.set_xticks([]); ax_placeholder.set_yticks([])
        meas_lay.addWidget(self._meas_canvas, 1)
        sub.addTab(meas_w, "Measured")

        # ── Normalised sub-tab ────────────────────────────────────────────────
        norm_w = QWidget(); norm_lay = QVBoxLayout(norm_w)
        norm_lay.setContentsMargins(8, 8, 8, 8); norm_lay.setSpacing(6)

        norm_toolbar = QHBoxLayout()
        norm_toolbar.addWidget(lbl("Normalised  I / I₀  (÷ 0° reference)", TEXT_SEC, 10))
        norm_toolbar.addStretch()
        refresh_norm = QPushButton("Refresh")
        refresh_norm.setFixedHeight(26); refresh_norm.setFixedWidth(72)
        refresh_norm.clicked.connect(self._refresh_normalised)
        save_norm = QPushButton("Save PNG")
        save_norm.setFixedHeight(26); save_norm.setFixedWidth(80)
        save_norm.clicked.connect(lambda: self._save_result_fig('normalised'))
        norm_toolbar.addWidget(refresh_norm); norm_toolbar.addWidget(save_norm)
        norm_lay.addLayout(norm_toolbar)

        self._norm_canvas = FigureCanvas(Figure(facecolor='white', tight_layout=False))
        self._norm_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._norm_fig_ready = False
        ax_placeholder2 = self._norm_canvas.figure.add_subplot(111)
        ax_placeholder2.set_facecolor('#f8f8f8')
        ax_placeholder2.text(0.5, 0.5,
                             "Capture a 0° reference (Configure tab),\nrun a scan, then click  Refresh",
                             ha='center', va='center', color='#888888', fontsize=11,
                             transform=ax_placeholder2.transAxes)
        ax_placeholder2.set_xticks([]); ax_placeholder2.set_yticks([])
        norm_lay.addWidget(self._norm_canvas, 1)
        sub.addTab(norm_w, "Normalised")

        outer_lay.addWidget(sub, 1)
        return outer

    def _config_tab(self):
        from PyQt5.QtWidgets import QScrollArea
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border:none;")
        inner = QWidget(); lay = QVBoxLayout(inner)
        lay.setContentsMargins(14, 14, 14, 14); lay.setSpacing(12)

        def grp(title):
            g = QGroupBox(title)
            g.setStyleSheet(
                f"QGroupBox{{background:{CARD_BG};border:1px solid {BORDER};border-radius:6px;"
                f"margin-top:8px;padding-top:4px;color:{TEXT_SEC};font-size:11px;font-weight:600;}}")
            return g

        # Spectrometer
        gs = grp("SPECTROMETER"); fs = QFormLayout(gs)
        fs.setContentsMargins(12,14,12,10); fs.setSpacing(6); fs.setLabelAlignment(Qt.AlignLeft)
        self._exp    = QDoubleSpinBox(); self._exp.setRange(0.01, 60); self._exp.setValue(0.5); self._exp.setSuffix(" s")
        self._grat   = QComboBox(); self._grat.addItems(["1 — 300 l/mm","2 — 600 l/mm","3 — 1200 l/mm"])
        self._temp   = QSpinBox();  self._temp.setRange(-100, 0); self._temp.setValue(-60); self._temp.setSuffix(" °C")
        self._dryrun = QCheckBox("Enabled (simulation)"); self._dryrun.setChecked(True)
        self._capture_ref = QCheckBox("Capture 0° reference before sweep")
        self._capture_ref.setChecked(True)
        self._capture_ref.setToolTip(
            "Moves ESP302 Axis 3 to 0°, acquires a transmission spectrum,\n"
            "saves it as a raw file, and overlays it (dashed amber) on every\n"
            "spectrum plot during the scan.")
        fs.addRow("Exposure time", self._exp)
        fs.addRow("Grating index", self._grat)
        fs.addRow("Temperature setpoint", self._temp)
        fs.addRow("Dry run mode", self._dryrun)
        fs.addRow("Reference mode", self._capture_ref)
        lay.addWidget(gs)

        # ESP302
        ge = grp("ESP302 — MACRO STAGE"); fe = QFormLayout(ge)
        fe.setContentsMargins(12,14,12,10); fe.setSpacing(6); fe.setLabelAlignment(Qt.AlignLeft)
        self._ip      = QLineEdit("192.168.0.2")
        self._port    = QSpinBox(); self._port.setRange(1, 65535); self._port.setValue(5002)
        self._timeout = QSpinBox(); self._timeout.setRange(100, 60000); self._timeout.setValue(30000); self._timeout.setSuffix(" ms")
        fe.addRow("IP address",  self._ip)
        fe.addRow("Port",        self._port)
        fe.addRow("Timeout",     self._timeout)
        lay.addWidget(ge)

        # Angular sweep
        gsw = grp("ANGULAR SWEEP"); fsw = QFormLayout(gsw)
        fsw.setContentsMargins(12,14,12,10); fsw.setSpacing(6); fsw.setLabelAlignment(Qt.AlignLeft)
        self._start = QDoubleSpinBox(); self._start.setRange(0, 89); self._start.setValue(0);  self._start.setSuffix(" °")
        self._end   = QDoubleSpinBox(); self._end.setRange(1,  90);  self._end.setValue(60);   self._end.setSuffix(" °")
        self._step  = QDoubleSpinBox(); self._step.setRange(0.1,90); self._step.setValue(12);  self._step.setSuffix(" °"); self._step.setDecimals(2)
        self._dist  = QDoubleSpinBox(); self._dist.setRange(1,2000); self._dist.setValue(100); self._dist.setSuffix(" mm")
        self._spd   = QSpinBox(); self._spd.setRange(1,100000); self._spd.setValue(1000); self._spd.setSuffix(" steps/°")
        fsw.addRow("Start angle",           self._start)
        fsw.addRow("End angle",             self._end)
        fsw.addRow("Step size",             self._step)
        fsw.addRow("Mirror–sample dist.",   self._dist)
        fsw.addRow("Steps / degree (Pico)", self._spd)
        lay.addWidget(gsw)

        # Output directory
        gout = grp("OUTPUT"); fout = QFormLayout(gout)
        fout.setContentsMargins(12,14,12,10); fout.setSpacing(6); fout.setLabelAlignment(Qt.AlignLeft)
        dir_row = QHBoxLayout()
        self._outdir = QLineEdit("FYP_Data")
        browse_btn = QPushButton("Browse…"); browse_btn.setFixedWidth(80)
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(self._outdir); dir_row.addWidget(browse_btn)
        fout.addRow("Output directory", dir_row)
        lay.addWidget(gout)

        self._run_btn = QPushButton("Run experiment")
        self._run_btn.setObjectName("run_btn"); self._run_btn.setFixedHeight(40)
        self._run_btn.clicked.connect(self._start_scan)
        lay.addWidget(self._run_btn); lay.addStretch()
        scroll.setWidget(inner)
        return scroll

    def _export_tab(self):
        w = QWidget(); lay = QVBoxLayout(w)
        lay.setContentsMargins(14, 14, 14, 14); lay.setSpacing(6)

        self._exp_dir_lbl = lbl("No scan completed yet.", TEXT_SEC, 10)
        lay.addWidget(self._exp_dir_lbl); lay.addSpacing(4)

        fmts = [
            ("NumPy binary",      ".npy — raw matrix, fast load",                   "npy"),
            ("ASCII text",        ".txt — human-readable, axes embedded",            "txt"),
            ("CSV",               ".csv — angle rows × wavelength columns",          "csv"),
            ("NPZ archive",       ".npz — matrix + axes + metadata",                 "npz"),
            ("Metadata JSON",     ".json — scan parameters + timestamps",            "json"),
            ("Export all",        "All 5 data formats in one operation",             "all"),
            ("Save heatmap",      ".png — live λ–θ heatmap (dark theme, 300 DPI)",   "heatmap"),
            ("Measured figure",   ".png — white-bg viridis heatmap + all spectra",   "measured"),
            ("Normalised figure", ".png — white-bg plasma I/I₀ + norm. spectra",     "normalised"),
            ("Summary figure",    ".png — heatmap + selected spectra overlay",       "summary"),
            ("Reference spec",    ".txt — save 0° reference spectrum to file",       "ref"),
        ]
        for name, desc, fmt in fmts:
            row = QFrame()
            row.setStyleSheet(f"QFrame{{background:{CARD_BG};border:1px solid {BORDER};border-radius:5px;}}")
            rh = QHBoxLayout(row); rh.setContentsMargins(12, 8, 12, 8)
            info = QVBoxLayout()
            info.addWidget(lbl(name, TEXT_PRI, 12))
            info.addWidget(lbl(desc, TEXT_SEC, 10))
            btn = QPushButton("Save all" if fmt == "all" else "Save")
            btn.setFixedWidth(80)
            btn.clicked.connect(lambda _, f=fmt: self._do_export(f))
            rh.addLayout(info, 1); rh.addWidget(btn)
            lay.addWidget(row)

        lay.addSpacing(4)
        # Clear reference button
        clr_ref_row = QHBoxLayout()
        clr_ref_row.addWidget(lbl("Reference overlay", TEXT_SEC, 11), 1)
        self._ref_status_lbl = lbl("None loaded", TEXT_SEC, 10)
        clr_ref_btn = QPushButton("Clear")
        clr_ref_btn.setFixedWidth(60)
        clr_ref_btn.clicked.connect(self._clear_reference)
        clr_ref_row.addWidget(self._ref_status_lbl)
        clr_ref_row.addWidget(clr_ref_btn)
        lay.addLayout(clr_ref_row)

        lay.addSpacing(6)
        stats = QGroupBox("MATRIX STATISTICS")
        stats.setStyleSheet(
            f"QGroupBox{{background:{CARD_BG};border:1px solid {BORDER};border-radius:6px;"
            f"margin-top:8px;padding-top:4px;color:{TEXT_SEC};font-size:11px;font-weight:600;}}")
        sf = QFormLayout(stats); sf.setContentsMargins(12,14,12,10); sf.setSpacing(4)
        sf.setLabelAlignment(Qt.AlignLeft)
        self._s_angles = ValLabel("—"); self._s_wl = ValLabel("—")
        self._s_comp   = ValLabel("0%"); self._s_peak = ValLabel("—")
        sf.addRow(lbl("Angle points",    TEXT_SEC, 11), self._s_angles)
        sf.addRow(lbl("Wavelength pts",  TEXT_SEC, 11), self._s_wl)
        sf.addRow(lbl("Completion",      TEXT_SEC, 11), self._s_comp)
        sf.addRow(lbl("Peak intensity",  TEXT_SEC, 11), self._s_peak)
        lay.addWidget(stats); lay.addStretch()
        return w

    # ── RIGHT PANEL ───────────────────────────────────────────────────────────
    def _right(self):
        p = QWidget(); p.setMinimumWidth(220); p.setMaximumWidth(300)
        p.setStyleSheet(f"background:{DARK_BG};border-left:1px solid {BORDER};")
        lay = QVBoxLayout(p); lay.setContentsMargins(0,0,0,0); lay.setSpacing(0)
        head = QLabel("EVENT LOG")
        head.setStyleSheet(
            f"background:{PANEL_BG};border-bottom:1px solid {BORDER};"
            f"color:{TEXT_SEC};font-size:9px;font-weight:600;letter-spacing:0.08em;padding:8px 12px;")
        lay.addWidget(head)
        self._log_box = QTextEdit(); self._log_box.setReadOnly(True)
        self._log_box.setStyleSheet(
            f"background:{DARK_BG};border:none;"
            f"font-family:'Consolas','Courier New',monospace;font-size:10px;color:{TEXT_SEC};")
        lay.addWidget(self._log_box, 1)
        return p

    # ── LOGGING ───────────────────────────────────────────────────────────────
    def _log(self, msg, level="info"):
        # Intercept marker messages from worker
        if msg.startswith("__EXPORT_DIR__:"):
            self._export_dir = msg.split(":", 1)[1]; return
        if msg.startswith("__PREFIX__:"):
            self._prefix = msg.split(":", 1)[1]
            self._exp_dir_lbl.setText(f"Export path: {self._export_dir}/")
            return

        colours = {"info": TEXT_SEC, "ok": GREEN, "warn": AMBER, "err": RED, "scan": ACCENT}
        c = colours.get(level, TEXT_SEC)
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_box.append(
            f'<span style="color:{TEXT_SEC};">{ts}</span> '
            f'<span style="color:{c};">{msg}</span>')
        cur = self._log_box.textCursor()
        cur.movePosition(QTextCursor.End)
        self._log_box.setTextCursor(cur)

    # ── SCAN ──────────────────────────────────────────────────────────────────
    def _start_scan(self):
        if self._scanning:
            return
        start = self._start.value(); end = self._end.value(); step = self._step.value()
        if start >= end or step <= 0:
            QMessageBox.warning(self, "Invalid parameters", "Start must be < End and Step > 0.")
            return
        rng = end - start
        if abs(rng / step - round(rng / step)) > 1e-4:
            QMessageBox.warning(self, "Invalid parameters",
                                f"Range {rng}° is not evenly divisible by step {step}°.")
            return

        self._scanning = True; self._abort_evt.clear()
        self._run_btn.setEnabled(False)
        self._set_status("scanning", "Scanning…")
        self._hw['esp'].setText("Moving")
        self._hw['esp'].setStyleSheet(f"color:{ACCENT};font-family:'Consolas','Courier New',monospace;font-size:11px;")
        self._hw['exp'].setText(f"{self._exp.value()} s")

        # Pre-initialize heatmap canvas with expected trajectory
        eps = step * 0.01
        self._trajectory = np.round(np.arange(start, end + eps, step), 4)
        self._wl = np.linspace(400, 1000, 1024)  # placeholder; overwritten on first spectrum
        self._heat_canvas.init_viz(self._wl, self._trajectory)
        self._s_angles.normal(str(len(self._trajectory)))
        self._s_wl.normal("1024")

        cfg = {
            'dry_run':     self._dryrun.isChecked(),
            'exposure':    self._exp.value(),
            'grating':     self._grat.currentIndex() + 1,
            'temp':        self._temp.value(),
            'ip':          self._ip.text(),
            'port':        self._port.value(),
            'esp_timeout': self._timeout.value(),
            'start': start, 'end': end, 'step': step,
            'dist':        self._dist.value(),
            'steps_per_deg': self._spd.value(),
            'output_dir':  self._outdir.text(),
            'capture_ref': self._capture_ref.isChecked(),
        }
        self._worker = ScanWorker(cfg, self._sig, self._abort_evt)
        self._worker.start()

    def _abort(self):
        self._abort_evt.set()
        self._log("ABORT issued — all axes stopping…", "err")
        self._set_status("error", "Aborting…")

    def _refresh_measured(self):
        """Render measured figure into the Results → Measured canvas."""
        fig = self._heat_canvas.create_measured_fig(target_fig=self._meas_canvas.figure)
        if fig is None:
            self._log("No scan data yet — run a scan first.", "warn"); return
            
        self._meas_canvas.draw_idle()
        self._meas_fig_ready = True
        self._log("Measured figure refreshed.", "ok")

    def _refresh_normalised(self):
        """Render normalised figure into the Results → Normalised canvas."""
        fig = self._heat_canvas.create_normalised_fig(
            ref_spectrum=self._ref_spectrum, target_fig=self._norm_canvas.figure)
        if fig is None:
            self._log("No scan data yet — run a scan first.", "warn"); return
            
        self._norm_canvas.draw_idle()
        self._norm_fig_ready = True
        self._log("Normalised figure refreshed.", "ok")

    def _save_result_fig(self, which):
        """Save measured or normalised figure to the export directory."""
        out_dir = Path(self._export_dir) if self._export_dir else Path(self._outdir.text())
        out_dir.mkdir(parents=True, exist_ok=True)
        pre = self._prefix or f"VectorScan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        if which == 'measured':
            fig = self._heat_canvas.create_measured_fig()
            path = str(out_dir / f"{pre}_heatmap_measured.png")
        else:
            fig = self._heat_canvas.create_normalised_fig(
                ref_spectrum=self._ref_spectrum)
            path = str(out_dir / f"{pre}_heatmap_normalised.png")

        if fig is None:
            self._log("No data to save yet.", "warn"); return
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        self._log(f"Saved: {path}", "ok")

    def _on_ref_captured(self, wl, spectrum):
        """Store reference in canvas so it overlays on every spectrum update."""
        self._heat_canvas.set_reference(spectrum)
        self._ref_wl       = wl
        self._ref_spectrum = spectrum
        self._ref_status_lbl.setText("Loaded (0°)")
        self._ref_status_lbl.setStyleSheet(f"color:{AMBER};font-size:10px;")
        self._log("Reference spectrum (0°) loaded — shown as dashed amber line.", "ok")

    def _load_csv_data(self):
        """Loads historical CSV data into the UI to demonstrate interpretation."""
        path, _ = QFileDialog.getOpenFileName(self, "Load CSV Data", "", "CSV Files (*.csv)")
        if not path: return
        
        try:
            import pandas as pd
            import numpy as np
            self._log(f"Loading data from {path}...", "info")
            df = pd.read_csv(path)
            
            # Ensure expected columns exist
            if not all(c in df.columns for c in ['theta_deg', 'wavelength_nm', 'counts']):
                self._log("CSV missing required columns (theta_deg, wavelength_nm, counts).", "err")
                self._log("Please select the merged dataset (e.g., theta_lambda_light.csv).", "warn")
                return

            # Pivot data: rows = wavelength, cols = theta, then transpose for the canvas
            pivot = df.pivot(index='wavelength_nm', columns='theta_deg', values='counts')
            
            # Ensure axes are standard floats
            wl = pivot.index.values.astype(float)
            angles = pivot.columns.values.astype(float)
            
            # CRITICAL FIX: .copy() creates a writable array instead of a read-only memory view
            mat = pivot.values.T.copy()  # Shape: (len(angles), len(wl))

            # Initialize UI with historic data
            self._heat_canvas.init_viz(wl, angles)
            
            # Inject the data matrix
            self._heat_canvas._data_matrix = mat
            self._heat_canvas._initialized = True
            
            # Update the view with the final angle to force a redraw
            self._heat_canvas.update_data(len(angles)-1, angles[-1], mat[-1])
            self._heat_canvas.mark_complete()

            # Update backend state variables
            self._wl = wl
            self._trajectory = angles
            self._s_angles.normal(str(len(angles)))
            self._s_wl.normal(str(len(wl)))
            self._s_comp.ok("100%")
            self._prog_bar.setValue(100)
            self._prog_pct.setText("100%")

            self._log("Historic data loaded successfully. Switch to Results tab to view.", "ok")
            self._refresh_measured()
            
        except Exception as e:
            self._log(f"Failed to load CSV: {e}", "err")

    def _clear_reference(self):
        self._ref_spectrum = None
        self._ref_wl       = None
        self._heat_canvas.clear_reference()
        self._ref_status_lbl.setText("None loaded")
        self._ref_status_lbl.setStyleSheet(f"color:{TEXT_SEC};font-size:10px;")
        self._log("Reference spectrum cleared.", "info")

    def reset_ui(self):
        if self._scanning:
            self._log("Cannot reset while scan is in progress. Abort first.", "warn")
            return
        # Clear heatmap canvas back to blank state
        self._heat_canvas.fig.clear()
        self._heat_canvas._initialized = False
        ax = self._heat_canvas.fig.add_subplot(111)
        ax.set_facecolor(CARD_BG)
        ax.text(0.5, 0.5, "Start a scan to populate the matrix",
                ha='center', va='center', color=TEXT_SEC, fontsize=11,
                transform=ax.transAxes)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
        self._heat_canvas.draw_idle()
        # Reset state
        self._wl         = None
        self._trajectory = None
        self._export_dir = None
        self._prefix     = None
        self._ref_spectrum = None
        # Reset progress bar and labels
        self._prog_bar.setValue(0)
        self._prog_lbl.setText("Ready")
        self._prog_pct.setText("0%")
        self._s_angles.normal("—"); self._s_wl.normal("—")
        self._s_comp.normal("0%");  self._s_peak.normal("—")
        self._exp_dir_lbl.setText("No scan completed yet.")
        self._log("UI and data reset. Ready for new scan.", "ok")

    # ── SLOTS ─────────────────────────────────────────────────────────────────
    def _on_spectrum(self, idx, angle, wl, spec):
        if self._wl is None or len(self._wl) != len(wl):
            self._wl = wl
        self._heat_canvas.update_data(idx, angle, spec)

        total = len(self._trajectory)
        pct = int((idx + 1) / total * 100)
        self._prog_bar.setValue(pct)
        self._prog_lbl.setText(f"Angle {idx+1}/{total} — θ = {angle:.2f}°")
        self._prog_pct.setText(f"{pct}%")
        self._s_comp.normal(f"{pct}%")

        mat = self._heat_canvas.get_data_matrix()
        if mat is not None:
            valid = mat[~np.isnan(mat)]
            if len(valid):
                self._s_peak.normal(f"{int(np.max(valid)):,} cts")

        v3 = self._cards[2]['vals']
        v3['prog'].moving(f"{idx+1} / {total}")
        v3['theta'].moving(f"{angle:.2f}°")
        v3['pct'].moving(f"{pct}%")

    def _on_hw(self, d):
        v1 = self._cards[0]['vals']
        v1['e1'].moving(f"{d['esp1']:.3f} mm")
        v1['e2'].moving(f"{d['esp2']:.3f} mm")
        v1['e3'].moving(f"{d['esp3']:.3f}°")
        v2 = self._cards[1]['vals']
        v2['p3'].moving(f"{d['pico3']} steps")
        self._hw['esp'].setText("Moving")

    def _on_complete(self):
        self._scanning = False; self._run_btn.setEnabled(True)
        self._set_status("ok", "Complete")
        self._heat_canvas.mark_complete()
        self._prog_bar.setValue(100); self._prog_pct.setText("100%")
        self._s_comp.ok("100%")
        self._hw['esp'].setText("Idle")
        self._hw['esp'].setStyleSheet(f"color:{TEXT_SEC};font-family:'Consolas','Courier New',monospace;font-size:11px;")
        n = self._cards[2]['num']
        n.setText("✓")
        n.setStyleSheet(f"background:#052e16;border:1px solid {GREEN}44;border-radius:10px;"
                        f"color:{GREEN};font-size:10px;font-weight:600;")
        for c in self._cards[:2]:
            cn = c['num']
            cn.setStyleSheet(f"background:#052e16;border:1px solid {GREEN}44;border-radius:10px;"
                             f"color:{GREEN};font-size:10px;font-weight:600;")
        self._log("Scan complete. Switch to the Export tab to save figures and data.", "ok")
        # Auto-populate Results tab so user can see them immediately
        self._refresh_measured()
        self._refresh_normalised()

    def _on_aborted(self):
        self._scanning = False; self._run_btn.setEnabled(True)
        self._set_status("error", "Aborted")
        self._hw['esp'].setText("Aborted")
        self._hw['esp'].setStyleSheet(f"color:{RED};font-family:'Consolas','Courier New',monospace;font-size:11px;")

    def _on_error(self, msg):
        self._scanning = False; self._run_btn.setEnabled(True)
        self._set_status("error", "Error")
        QMessageBox.critical(self, "Scan error", msg)

    # ── EXPORT ────────────────────────────────────────────────────────────────
    def _do_export(self, fmt):
        mat = self._heat_canvas.get_data_matrix()
        if mat is None or self._export_dir is None:
            QMessageBox.information(self, "No data",
                "Run a scan first. Data files are saved automatically after each scan.\n"
                "Use these buttons to save figures or re-export.")
            return

        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        pre = self._prefix or f"VectorScan_{ts}"
        out = Path(self._export_dir)

        if fmt == "ref":
            if self._ref_spectrum is None or self._ref_wl is None:
                QMessageBox.information(self, "No reference",
                    "No reference spectrum loaded yet.\n"
                    "Enable 'Capture 0° reference' in Configure and run a scan.")
                return
            out2 = Path(self._export_dir) if self._export_dir else Path(self._outdir.text())
            out2.mkdir(parents=True, exist_ok=True)
            ref_path = str(out2 / f"{self._prefix or 'scan'}_reference_0deg.txt")
            de = DataExporter(output_directory=str(out2), base_filename="reference")
            de.save_raw_ascii(0.0, self._ref_wl, self._ref_spectrum)
            self._log(f"Reference spectrum saved: {ref_path}", "ok")
            return

        elif fmt == "measured":
            self._save_result_fig('measured')
            return

        elif fmt == "normalised":
            self._save_result_fig('normalised')
            return

        elif fmt == "heatmap":
            path = str(out / f"{pre}_heatmap.png")
            self._heat_canvas.save(path, dpi=300)
            self._log(f"Heatmap saved: {path}", "ok")

        elif fmt == "summary":
            fig = self._heat_canvas.create_summary_fig()
            if fig:
                path = str(out / f"{pre}_summary.png")
                fig.savefig(path, dpi=300, bbox_inches='tight')
                plt.close(fig)
                self._log(f"Summary figure saved: {path}", "ok")

        elif fmt == "all":
            # Re-build MatrixExporter from the canvas data and re-export
            me = MatrixExporter(wavelengths=self._wl,
                                angles=self._trajectory, output_dir=str(out))
            me.matrix = mat
            exports = me.export_all_formats(prefix=pre)
            for k, p in exports.items():
                self._log(f"  {k}: {p}", "ok")
            # Dark-theme live heatmap
            fig_path = str(out / f"{pre}_heatmap.png")
            self._heat_canvas.save(fig_path, dpi=300)
            self._log(f"Heatmap (dark): {fig_path}", "ok")
            # White-bg measured figure
            mfig = self._heat_canvas.create_measured_fig()
            if mfig:
                mp = str(out / f"{pre}_heatmap_measured.png")
                mfig.savefig(mp, dpi=300, bbox_inches='tight')
                plt.close(mfig)
                self._log(f"Measured: {mp}", "ok")
            # White-bg normalised figure
            nfig = self._heat_canvas.create_normalised_fig(
                ref_spectrum=self._ref_spectrum)
            if nfig:
                np_path = str(out / f"{pre}_heatmap_normalised.png")
                nfig.savefig(np_path, dpi=300, bbox_inches='tight')
                plt.close(nfig)
                self._log(f"Normalised: {np_path}", "ok")
            # Summary
            sfig = self._heat_canvas.create_summary_fig()
            if sfig:
                sp2 = str(out / f"{pre}_summary.png")
                sfig.savefig(sp2, dpi=300, bbox_inches='tight')
                plt.close(sfig)
                self._log(f"Summary: {sp2}", "ok")

        else:
            me = MatrixExporter(wavelengths=self._wl,
                                angles=self._trajectory, output_dir=str(out))
            me.matrix = mat
            method_map = {
                'npy':  lambda: me.export_numpy_binary(f"{pre}_matrix.npy"),
                'txt':  lambda: me.export_ascii_text(f"{pre}_matrix.txt"),
                'csv':  lambda: me.export_csv(f"{pre}_matrix.csv"),
                'npz':  lambda: me.export_with_axes(f"{pre}_complete.npz"),
                'json': lambda: me.export_metadata(f"{pre}_metadata.json"),
            }
            path = method_map[fmt]()
            self._log(f"Saved {fmt}: {path}", "ok")

    # ── HELPERS ───────────────────────────────────────────────────────────────
    def _set_status(self, state, text):
        self._stxt.setText(text)
        c = {"ok": GREEN, "scanning": ACCENT, "error": RED}.get(state, TEXT_SEC)
        self._dot.setStyleSheet(f"color:{c};font-size:10px;")

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select output directory",
                                              self._outdir.text())
        if d: self._outdir.setText(d)

    def _quick_move(self):
        idx    = self._qm_axis.currentIndex()
        target = self._qm_target.value()
        names  = ["ESP Ax1 X","ESP Ax2 Z","ESP Ax3 Rot","Pico Ax1","Pico Ax2","Pico Ax3"]
        self._log(f"Quick move: {names[idx]} → {target}", "info")
        val_map = {
            0: ('e1', f"{target:.3f} mm"),
            1: ('e2', f"{target:.3f} mm"),
            2: ('e3', f"{target:.3f}°"),
            3: ('p1', f"{int(target)} steps"),
            4: ('p2', f"{int(target)} steps"),
            5: ('p3', f"{int(target)} steps"),
        }
        card_idx = 0 if idx < 3 else 1
        key, display = val_map[idx]
        self._cards[card_idx]['vals'][key].ok(display)


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window,          QColor(DARK_BG))
    pal.setColor(QPalette.WindowText,      QColor(TEXT_PRI))
    pal.setColor(QPalette.Base,            QColor(CARD_BG))
    pal.setColor(QPalette.AlternateBase,   QColor(PANEL_BG))
    pal.setColor(QPalette.Text,            QColor(TEXT_PRI))
    pal.setColor(QPalette.ButtonText,      QColor(TEXT_PRI))
    pal.setColor(QPalette.Highlight,       QColor(BLUE_DIM))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    app.setPalette(pal)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
