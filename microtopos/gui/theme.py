"""Design tokens. Every colour used anywhere in the GUI comes from these two dictionaries."""

from __future__ import annotations

from pathlib import Path

DARK = {
    "bg": "#121417", "surface": "#181b20", "elevated": "#22272e", "border": "#30363d", "text": "#e6edf3",
    "muted": "#8b949e", "accent": "#4c9aff", "accent_2": "#2f81f7", "success": "#3fb950", "warning": "#d29922",
    "danger": "#f85149", "info": "#a371f7", "nan": "#2a2f36", "overlay_focus": "#3fb950", "overlay_line": "#4c9aff",
    "overlay_profile": "#f0883e", "grid": "#30363d", "on_accent": "#121417",
}
LIGHT = {
    "bg": "#f6f8fa", "surface": "#ffffff", "elevated": "#eaeef2", "border": "#d0d7de", "text": "#1f2328",
    "muted": "#57606a", "accent": "#0969da", "accent_2": "#0550ae", "success": "#1a7f37", "warning": "#9a6700",
    "danger": "#cf222e", "info": "#8250df", "nan": "#d8dee4", "overlay_focus": "#1a7f37", "overlay_line": "#0969da",
    "overlay_profile": "#bc4c00", "grid": "#d0d7de", "on_accent": "#ffffff",
}
FONT_SANS = "'Inter', 'Segoe UI', 'Cantarell', 'Ubuntu', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Mono', 'Ubuntu Mono', 'DejaVu Sans Mono', monospace"
SPACING = 8
RADIUS = 6
_ICON_DIR = Path(__file__).with_name("icons").as_posix()


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def stylesheet(t: dict) -> str:
    return f"""
    QWidget {{ background: {t['bg']}; color: {t['text']}; font-family: {FONT_SANS}; font-size: 13px;
        selection-background-color: {t['accent']}; selection-color: {t['on_accent']}; }}
    QMainWindow::separator {{ background: {t['border']}; width: 1px; height: 1px; }}
    QDockWidget::title {{ background: {t['surface']}; border-bottom: 1px solid {t['border']};
        padding: 7px 8px; font-weight: 600; }}
    QFrame#card {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: {RADIUS}px; }}
    QGroupBox {{ background: transparent; border: none; border-top: 1px solid {t['border']};
        margin-top: 18px; padding: 6px 0 0; font-weight: 600; }}
    QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; color: {t['text']}; }}
    QLabel {{ background: transparent; }}
    QLabel#muted {{ color: {t['muted']}; }}
    QLabel#title {{ font-size: 16px; font-weight: 700; }}
    QLabel#mono {{ font-family: {FONT_MONO}; }}
    QLabel#rule {{ background: {t['border']}; }}
    QLabel#guide {{ background: {t['surface']}; border-left: 3px solid {t['accent']}; padding: 6px 10px; }}
    QPushButton, QToolButton {{ background: {t['surface']}; border: 1px solid {t['border']};
        border-radius: {RADIUS}px; padding: 5px 10px; font-weight: 600; }}
    QPushButton:hover, QToolButton:hover {{ background: {t['elevated']}; }}
    QPushButton:pressed, QToolButton:pressed {{ background: {t['border']}; }}
    QPushButton:checked, QToolButton:checked {{ background: {t['elevated']}; color: {t['accent']}; }}
    QPushButton#primary, QToolButton#primary {{ background: {t['accent']}; color: {t['on_accent']};
        border-color: {t['accent']}; }}
    QPushButton#primary:hover, QToolButton#primary:hover {{ border-color: {t['on_accent']}; }}
    QPushButton#primary:pressed, QToolButton#primary:pressed {{ background: {t['accent_2']}; }}
    QPushButton#primary:disabled, QToolButton#primary:disabled, QPushButton:disabled, QToolButton:disabled {{
        background: transparent; border-color: {t['border']}; color: {t['muted']}; }}
    QPushButton#step {{ background: transparent; border-color: transparent; border-left: 3px solid transparent;
        text-align: left; padding: 6px 9px; }}
    QPushButton#step:hover {{ background: {t['surface']}; }}
    QPushButton#step:checked {{ background: {t['elevated']}; border-left-color: {t['accent']}; color: {t['text']}; }}
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {t['surface']}; border: 1px solid {t['border']};
        border-radius: {RADIUS}px; padding: 4px 8px; }}
    QSpinBox, QDoubleSpinBox {{ font-family: {FONT_MONO}; }}
    QComboBox QAbstractItemView {{ background: {t['surface']}; border: 1px solid {t['border']}; }}
    QMenuBar {{ background: {t['surface']}; border-bottom: 1px solid {t['border']}; }}
    QMenuBar::item {{ background: transparent; padding: 4px 9px; border-bottom: 2px solid transparent; }}
    QMenuBar::item:selected, QMenuBar::item:pressed {{ background: {t['elevated']};
        border-bottom-color: {t['accent']}; }}
    QMenu {{ background: {t['surface']}; border: 1px solid {t['border']};
        border-radius: {RADIUS}px; padding: 4px; }}
    QMenu::item {{ background: transparent; padding: 5px 23px; border-left: 2px solid transparent;
        border-radius: {RADIUS - 2}px; }}
    QMenu::item:selected {{ background: {t['elevated']}; border-left-color: {t['accent']}; }}
    QMenu::item:disabled {{ color: {t['muted']}; }}
    QMenu::separator {{ background: {t['border']}; height: 1px; margin: 4px; }}
    QTabWidget::pane {{ border: none; border-top: 1px solid {t['border']}; top: -1px; }}
    QTabBar::tab {{ background: transparent; color: {t['muted']}; padding: 7px 14px;
        border: 1px solid transparent; border-bottom-width: 2px; font-weight: 600; }}
    QTabBar::tab:selected {{ color: {t['text']}; border-bottom-color: {t['accent']}; }}
    QTabBar::tab:hover {{ color: {t['text']}; background: {t['surface']}; }}
    QProgressBar {{ background: {t['elevated']}; border: 1px solid {t['border']}; border-radius: {RADIUS}px;
        text-align: center; height: 18px; }}
    QProgressBar::chunk {{ background: {t['accent_2']}; border-radius: {RADIUS - 1}px; }}
    QSlider::groove:horizontal {{ height: 4px; background: {t['border']}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: {t['accent']}; width: 14px; margin: -6px 0; border-radius: 7px; }}
    QTextBrowser, QTextEdit, QPlainTextEdit {{ background: {t['surface']}; border: 1px solid {t['border']};
        border-radius: {RADIUS}px; }}
    QPlainTextEdit {{ font-family: {FONT_MONO}; font-size: 12px; }}
    QCheckBox {{ background: transparent; border: 1px solid transparent; border-radius: 4px; spacing: 6px; }}
    QCheckBox:disabled {{ color: {t['muted']}; }}
    QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {t['muted']}; border-radius: 4px;
        background: {t['surface']}; }}
    QCheckBox::indicator:hover {{ border-color: {t['accent']}; }}
    QCheckBox::indicator:checked, QCheckBox::indicator:indeterminate {{
        background: {t['accent_2']}; border-color: {t['accent_2']}; }}
    QCheckBox::indicator:checked {{ image: url("{_ICON_DIR}/check.svg"); }}
    QCheckBox::indicator:indeterminate {{ image: url("{_ICON_DIR}/dash.svg"); }}
    QCheckBox::indicator:disabled {{ border-color: {t['muted']}; }}
    QCheckBox::indicator:checked:disabled, QCheckBox::indicator:indeterminate:disabled {{
        background: {t['muted']}; }}
    QToolTip {{ background: {t['elevated']}; color: {t['text']}; border: 1px solid {t['border']}; padding: 6px; }}
    QStatusBar {{ background: {t['surface']}; color: {t['muted']}; }}
    QScrollArea {{ border: none; }}
    QPushButton:focus, QToolButton:focus, QPushButton#step:focus, QPushButton#step:checked:focus,
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus, QCheckBox:focus, QTabBar::tab:focus {{
        outline: none; border-color: {t['accent']}; }}
    QPushButton#primary:focus, QToolButton#primary:focus {{ outline: none; border-color: {t['on_accent']}; }}
    QSlider:focus {{ outline: none; }}
    QSlider::handle:horizontal:focus {{ background: {t['on_accent']}; border: 1px solid {t['accent']}; }}
    QFrame#resultcard {{ background: {t['surface']}; border-top: 1px solid {t['border']}; }}
    QLabel#ctx {{ color: {t['muted']}; font-size: 11px; font-weight: 600; }}
    """
