"""Dialogs and exports for the displayed measurement."""

from __future__ import annotations

import csv
import io

import numpy as np
from PySide6.QtCore import QIODevice, QSaveFile, QUrl
from PySide6.QtGui import QDesktopServices, QPdfWriter
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QVBoxLayout,
)

from .. import export, units
from .widgets import ImagePanel

LAYERS = ("sl_surface", "height", "confidence")


def save_profile(window):
    x, y = window.prof_curve.getData()
    if x is None or not len(x):
        window.notify("Move the profile line onto the map first.", "warning")
        return
    path = window._save_path("Export displayed profile", "profile.csv", "CSV (*.csv)")
    if not path:
        return
    layer = LAYERS[window.cmb_height.currentIndex()]
    unit = "1" if layer == "confidence" else units.label(window.result["z_unit"])
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("distance_um", f"{layer} [{unit}]"))
    writer.writerows(zip(x, y, strict=True))
    try:
        export._atomic_bytes(path, output.getvalue().encode("utf-8"))
    except OSError as error:
        window.notify(str(error), "danger")


def save_report_pdf(window):
    path = window._save_path("Export printable report", "report.pdf", "PDF (*.pdf)")
    if not path:
        return
    output = QSaveFile(str(path))
    if not output.open(QIODevice.WriteOnly):
        window.notify(output.errorString(), "danger")
        return
    # Keep the report readable on white paper regardless of the active display theme.
    document = window.report.document().clone()
    document.setHtml(document.toHtml().replace(window.t["text"], "#161616").replace(window.t["muted"], "#444444"))
    writer = QPdfWriter(output)
    writer.setTitle("MicroTopos measurement report")
    document.print_(writer)
    del writer
    if not output.commit():
        window.notify(output.errorString(), "danger")


def compare_maps(window):
    """Independent images can be inspected together. Subtraction also needs matching capture geometry."""
    results = list(window.history)
    if len(results) < 2:
        return
    dialog = QDialog(window)
    dialog.setWindowTitle("Compare height maps")
    layout = QVBoxLayout(dialog)
    selectors, graphs = QHBoxLayout(), QHBoxLayout()
    layout.addLayout(selectors)
    layout.addLayout(graphs)
    pickers, panels = [], []
    for name in ("Map A", "Map B"):
        picker = QComboBox()
        picker.addItems([r.get("label") or r["objective"] for r in results])
        picker.setAccessibleName(name)
        selectors.addWidget(QLabel(name))
        selectors.addWidget(picker)
        pickers.append(picker)
    for name in ("Map A", "Map B", "B − A"):
        panel = ImagePanel(window.t, "", name)
        graphs.addWidget(panel)
        panels.append(panel)
    for panel in panels[1:]:
        panel.plot.setXLink(panels[0].plot)
        panel.plot.setYLink(panels[0].plot)
    status = QLabel()
    status.setWordWrap(True)
    layout.addWidget(status)
    pickers[1].setCurrentIndex(1)

    def draw():
        a, b = (results[p.currentIndex()] for p in pickers)
        for panel, result in zip(panels[:2], (a, b), strict=True):
            panel.set_image(result["height"], result["um_per_px"], unit=units.label(result["z_unit"]))
        why = "the pixel spacing differs" if not np.isclose(a["um_per_px"], b["um_per_px"]) else ""
        if not why:
            if any(r.get("pose") is None for r in (a, b)):
                why = "the stage position is unknown"
            elif any(a.get(k) != b.get(k) for k in ("source_id", "source_generation", "mosaic_generation")):
                why = "the coordinate systems differ"
            else:
                why = window._repeat_check(a, b)
        panels[2].setVisible(not why)
        if why:
            status.setText(f"Difference unavailable because {why}.")
        else:
            delta = b["height"] - a["height"]
            panels[2].set_image(delta, a["um_per_px"], unit=units.label(a["z_unit"]))
            status.setText("B − A at corresponding pixels. No image registration is applied.")
    for picker in pickers:
        picker.currentIndexChanged.connect(draw)
    draw()
    dialog.resize(920, 470)
    dialog.exec()


def coordinates(window):
    """Enter image pixel coordinates for the active tool, or for the profile line."""
    live = window.tabs.currentIndex() == 0 and window.lat_line.isVisible()
    result = window.result
    if live:
        panel = window.p_live
        if panel.data is None:
            return
        shape, um = panel.data.shape[:2], panel.um_per_px
    elif result is not None and window.tabs.currentIndex() == 3:
        shape, um = result["height"].shape, result["um_per_px"]
    else:
        window.notify("Open Height or enable the Live micrometer line first.", "warning")
        return
    dialog = QDialog(window)
    dialog.setWindowTitle("Measurement coordinates")
    form = QFormLayout(dialog)
    fields = []

    def point(name, x, y, edge=False):
        row = QHBoxLayout()
        xy = []
        for label, value, size in zip(("X", "Y"), (x, y), shape[::-1], strict=True):
            field = QDoubleSpinBox()
            field.setRange(0, size if edge else size - 1)
            field.setDecimals(2)
            field.setValue(value)
            field.setAccessibleName(f"{name} {label} in pixels")
            row.addWidget(QLabel(label))
            row.addWidget(field)
            xy.append(field)
        form.addRow(name + " (px)", row)
        fields.append(xy)

    tool = None if live else getattr(window, "_armed_tool", None)
    rois = []
    if tool in ("mask", "step"):
        rois = [window.mask_roi] if tool == "mask" else [window.step_roi_a, window.step_roi_b]
        for i, roi in enumerate(rois):
            x0, y0, x1, y1 = window._roi_rect_px(roi, um)
            point(f"Region {i + 1} start", x0, y0, True)
            point(f"Region {i + 1} end", x1, y1, True)
    elif not live and window.level_picking:
        for i, (fx, fy) in enumerate(((0.2, 0.2), (0.8, 0.2), (0.5, 0.8))):
            point(f"Level point {i + 1}", fx * shape[1], fy * shape[0])
    else:
        line = window.lat_line if live else window.prof_roi
        for name, handle in zip(("Start", "End"), line.getHandles(), strict=True):
            pos = line.mapToParent(handle.pos())
            point(name, pos.x() / um, pos.y() / um)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if not dialog.exec():
        return
    points = [(x.value(), y.value()) for x, y in fields]
    if rois:
        pairs = list(zip(points[::2], points[1::2], strict=True))
        if any(x1 <= x0 or y1 <= y0 for (x0, y0), (x1, y1) in pairs):
            window.notify("Region ends must follow their starts in both axes.", "warning")
            return
        for roi, ((x0, y0), (x1, y1)) in zip(rois, pairs, strict=True):
            roi.setPos(x0 * um, y0 * um)
            roi.setSize(((x1 - x0) * um, (y1 - y0) * um))
    elif not live and window.level_picking:
        window.level_pts.clear()
        for x, y in points:
            window._on_height_clicked(x, y)
    else:
        from PySide6.QtCore import QPointF
        for handle, (x, y) in zip(line.getHandles(), points, strict=True):
            line.movePoint(handle, QPointF(x * um, y * um), coords="parent")


def show_shortcuts(window):
    QMessageBox.information(window, "Keyboard shortcuts",
                            "Space   Start or finish a Z capture\n1–9   Select objective\n"
                            "R   Reset mosaic\nF1   Measurement report\n"
                            "Ctrl+O   Open session\nCtrl+S   Save session\nCtrl+E   Export report bundle\n"
                            "Use Edit → Measurement coordinates to position lines, regions and levelling points.")


def open_manual():
    QDesktopServices.openUrl(QUrl("https://foadsf.github.io/microtopos/manual.html"))
