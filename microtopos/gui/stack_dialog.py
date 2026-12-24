"""File › Import TIFF focus stack: what the file does not say, or does not say reliably, is asked for here."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel

from ..tiff_stack import StackInfo


class StackDialog(QDialog):
    """Pixel size and plane spacing (filled in from the file when it states them) and the direction, which starts as
    unknown whatever the file says. The button is enabled once both lengths are positive."""

    def __init__(self, parent, path: str, info: StackInfo, objective: str, directions: dict[str, int | None]):
        super().__init__(parent)
        self.setWindowTitle("Import focus stack")
        self._directions = directions
        n, h, w = info.shape
        form = QFormLayout(self)
        form.addRow(QLabel(f"{Path(path).name}: {n} planes of {w}×{h} px"))
        form.addRow("Objective", QLabel(f"{objective} (the one selected in the Objective step; change it there first "
                                        "if the stack was taken with another)"))
        self.pixel = self._length(info.pixel_um)
        form.addRow("Pixel size (µm)", self.pixel)
        self.step: QDoubleSpinBox | None = None
        if info.travel_um is None:
            self.step = self._length(info.step_um)
            form.addRow("Distance between planes (µm)", self.step)
        else:
            form.addRow("Plane positions", QLabel(f"from the file, {info.travel_um[-1]:g} µm in total"))
        self.direction = QComboBox()
        self.direction.addItems(list(directions))
        self.direction.setToolTip("A file's Z can be the position of the stage or of the objective. They move the "
                                  "focal plane in opposite directions, so the file alone does not tell hills from pits.")
        form.addRow("From plane to plane, the focus moves", self.direction)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Reconstruct")
        form.addRow(buttons)
        for box in filter(None, (self.pixel, self.step)):
            box.valueChanged.connect(self._validate)
        self._validate()

    @staticmethod
    def _length(value: float | None) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setDecimals(6)
        box.setRange(0, 1e5)
        box.setSpecialValueText("not in the file")
        box.setValue(value or 0)
        return box

    def _validate(self):
        self.ok.setEnabled(self.pixel.value() > 0 and (self.step is None or self.step.value() > 0))

    def values(self) -> tuple[float, float | None, int | None]:
        """(µm per pixel, µm between planes or None with plane positions, direction sign or None)"""
        return (self.pixel.value(), None if self.step is None else self.step.value(),
                self._directions[self.direction.currentText()])
