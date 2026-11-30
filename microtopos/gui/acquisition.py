"""File-menu acquisition workflows. Expensive pixel processing runs in window-owned jobs."""

from dataclasses import replace
from pathlib import Path
from xml.etree.ElementTree import ParseError

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
)

from .. import batch, tiff_stack
from ..camera import ReplaySource


def open_recording(window):
    folder = QFileDialog.getExistingDirectory(window, "Open MicroTopos recording", window.replay or "")
    if not folder:
        return
    try:
        player = ReplaySource(folder)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        window.notify(f"Cannot open recording: {exc}", "danger")
        return
    window.replay = folder
    combo = window.cmb_source
    with QSignalBlocker(combo):
        index = combo.findData("replay")
        if index < 0:
            index = combo.count()
            combo.addItem("", "replay")
        combo.setItemText(index, f"Recording: {folder}")
        combo.setCurrentIndex(index)
    window._on_source(index, prepared_replay=player)
    window.tabs.setCurrentIndex(0)
    if player.warnings:
        window.notify("Recording opened. " + " ".join(player.warnings), "warning")


def run_batch_dialog(window):
    from .main_window import Job

    folder = QFileDialog.getExistingDirectory(window, "Recording for deterministic batch analysis", window.replay or "")
    if not folder:
        return
    dest = QFileDialog.getExistingDirectory(window, "Choose an empty folder for batch results", str(Path(folder).parent))
    if not dest:
        return
    try:
        if any(Path(dest).iterdir()):
            window.notify("Choose an empty output folder to keep each batch's results together.", "warning")
            return
    except OSError as exc:
        window.notify(str(exc), "danger")
        return
    settings = replace(window.zst, workers=1, backend="cpu", measure=window.cmb_measure.currentText(),
                       form_order=window.sp_form.value(), lam_s_um=window._lam_s(window.obj), lam_c_um=window.sp_lc.value())

    def done(summary):
        sweeps = summary["sweeps"]
        ok = sum("error" not in sweep for sweep in sweeps)
        window.notify(f"Batch processed {summary['frames']} frames ({summary['corrupt_frames']} unreadable). "
                      f"{ok} of {len(sweeps)} sweeps reconstructed. Summary: {Path(dest) / 'batch.json'}",
                      "success" if ok and ok == len(sweeps) else "warning")

    job = Job(batch.run_batch, folder, dest, window.obj.name, settings=settings, objset=window.objset,
              log=lambda _: None, label="Batch analysis")
    window._start_job(job, done, main=True)


class StackDialog(QDialog):
    def __init__(self, parent, path, info):
        super().__init__(parent)
        self.setWindowTitle("Import Z stack")
        layout = QFormLayout(self)
        layout.addRow(QLabel(Path(path).name))
        layout.addRow("TIFF axes / size", QLabel(f"{info.axes}  {' × '.join(map(str, info.shape))}"))
        layout.addRow(QLabel("Each grayscale page is one Z plane. X and Y must have the same pixel size."))
        self.pixel = self._spacing(info.pixel_um, "Enter µm/px")
        layout.addRow("Square pixel size (µm/px)", self.pixel)
        self.step = None
        if info.positions_um is None:
            self.step = self._spacing(info.step_um, "Enter signed µm/page", signed=True)
            layout.addRow("Z step (µm/page, negative for descending)", self.step)
        else:
            layout.addRow("Z coordinates", QLabel(f"OME PositionZ: {info.positions_um[0]:g} to {info.positions_um[-1]:g} µm"))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Reconstruct pages as Z")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        ok = buttons.button(QDialogButtonBox.Ok)

        def validate():
            ok.setEnabled(self.pixel.value() > 0 and (self.step is None or self.step.value() != 0))

        self.pixel.valueChanged.connect(validate)
        if self.step is not None:
            self.step.valueChanged.connect(validate)
        validate()

    @staticmethod
    def _spacing(value, placeholder, signed=False):
        field = QDoubleSpinBox()
        field.setDecimals(9)
        field.setRange(-1e9 if signed else 0, 1e9)
        if not signed:
            field.setSpecialValueText(placeholder)
        field.setValue(value or 0)
        return field


def import_stack(window):
    from .main_window import Job

    path, _ = QFileDialog.getOpenFileName(window, "Import grayscale Z stack", "", "TIFF stacks (*.tif *.tiff)")
    if not path:
        return
    try:
        info = tiff_stack.inspect_stack(path)
    except (ValueError, OSError, ParseError) as exc:
        window.notify(f"Cannot import stack: {exc}", "danger")
        return
    dialog = StackDialog(window, path, info)
    if not dialog.exec():
        return
    settings = replace(window.zst, measure=window.cmb_measure.currentText(), form_order=window.sp_form.value(),
                       lam_s_um=window._lam_s(window.obj), lam_c_um=window.sp_lc.value())
    job = Job(tiff_stack.reconstruct_stack, path, info, dialog.pixel.value(),
              dialog.step.value() if dialog.step is not None else None, window.obj, settings, label="Import Z stack")
    window._start_job(job, window._on_result, main=True)


def add_acquisition_actions(window, file_menu):
    for label, handler in (("Open &recording…", open_recording), ("Run &batch analysis…", run_batch_dialog),
                           ("Import TIFF / OME-TIFF &Z stack…", import_stack)):
        file_menu.addAction(label, lambda checked=False, fn=handler: fn(window))
