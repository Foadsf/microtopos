"""The window opens in the light theme on a profile that never chose one (decided 2026-11-29, kept on request)."""

from __future__ import annotations

import os

import pytest


@pytest.mark.characterization("light is already the default; this guards the owner's request to keep it")
def test_a_new_profile_opens_in_the_light_theme(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pyqtgraph as pg
    from PySide6.QtCore import QStandardPaths
    from PySide6.QtWidgets import QApplication

    from microtopos.gui.main_window import MainWindow
    from microtopos.gui.theme import DARK, LIGHT

    QStandardPaths.setTestModeEnabled(True)
    app = QApplication.instance() or QApplication([])
    pg.setConfigOptions(imageAxisOrder="row-major")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    w = MainWindow(simulator_only=True)
    try:
        w.settings.remove("dark")  # a profile that never chose a theme, whatever an earlier test stored
        w2 = MainWindow(simulator_only=True)
        try:
            w2.timer.stop()
            app.processEvents()
            assert w2.dark is False
            css = app.styleSheet()
            assert LIGHT["bg"] in css and DARK["bg"] not in css
        finally:
            w2.close()
    finally:
        w.timer.stop()
        w.close()
        app.processEvents()
