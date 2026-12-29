"""
widgets.py - Componentes visuais compartilhados e tema da interface (PySide6).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QFrame, QLabel, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from hand_detection import FINGERTIPS, HAND_CONNECTIONS

# ---------------------------------------------------------------------------
# Cores e tema
# ---------------------------------------------------------------------------
GREEN = "#22c55e"
AMBER = "#f59e0b"
RED = "#ef4444"
GRAY = "#64748b"
BLUE = "#3b82f6"

APP_STYLESHEET = """
QMainWindow, QDialog { background: #0f172a; }
QWidget { color: #e2e8f0; font-family: "Segoe UI", "Helvetica Neue", Arial; font-size: 10.5pt; }
QLabel { background: transparent; }
QFrame#Card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; }
QLabel#Title { font-size: 18pt; font-weight: 600; }
QLabel#Subtitle { color: #94a3b8; }
QLabel#CardTitle { color: #94a3b8; font-size: 9.5pt; font-weight: 600; letter-spacing: 1px; }
QLabel#Muted { color: #94a3b8; }

QPushButton {
    background: #334155; border: none; border-radius: 8px;
    padding: 9px 14px; font-weight: 500;
}
QPushButton:hover { background: #475569; }
QPushButton:pressed { background: #1e293b; }
QPushButton:disabled { background: #1f2937; color: #64748b; }
QPushButton[kind="primary"] { background: #2563eb; }
QPushButton[kind="primary"]:hover { background: #1d4ed8; }
QPushButton[kind="success"] { background: #16a34a; }
QPushButton[kind="success"]:hover { background: #15803d; }
QPushButton[kind="danger"] { background: #b91c1c; }
QPushButton[kind="danger"]:hover { background: #991b1b; }
QPushButton[kind="accent"] { background: #7c3aed; }
QPushButton[kind="accent"]:hover { background: #6d28d9; }
QPushButton:disabled[kind] { background: #1f2937; color: #64748b; }

QPlainTextEdit, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QListWidget, QTableWidget {
    background: #0b1220; border: 1px solid #334155; border-radius: 8px; padding: 4px;
    selection-background-color: #2563eb;
}
QPlainTextEdit:focus, QLineEdit:focus, QComboBox:focus { border: 1px solid #3b82f6; }
QComboBox QAbstractItemView { background: #0b1220; border: 1px solid #334155; }
QProgressBar {
    background: #0b1220; border: 1px solid #334155; border-radius: 6px;
    text-align: center; min-height: 18px;
}
QProgressBar::chunk { background: #22c55e; border-radius: 5px; }
QTabWidget::pane { border: 1px solid #334155; border-radius: 8px; top: -1px; }
QTabBar::tab {
    background: #1e293b; padding: 8px 16px; margin-right: 2px;
    border-top-left-radius: 8px; border-top-right-radius: 8px;
}
QTabBar::tab:selected { background: #2563eb; }
QHeaderView::section { background: #1e293b; padding: 6px; border: none; font-weight: 600; }
QTableWidget { gridline-color: #1e293b; }
QStatusBar { color: #94a3b8; }
QCheckBox { spacing: 8px; }
QToolTip { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; }
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#0f172a"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#0b1220"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#111a2e"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#334155"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#2563eb"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#1e293b"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#e2e8f0"))
    app.setPalette(pal)
    app.setStyleSheet(APP_STYLESHEET)


# ---------------------------------------------------------------------------
# Fábricas simples
# ---------------------------------------------------------------------------
def make_button(text: str, kind: str = "", tooltip: str = "") -> QPushButton:
    btn = QPushButton(text)
    if kind:
        btn.setProperty("kind", kind)
    if tooltip:
        btn.setToolTip(tooltip)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


class Card(QFrame):
    """Painel com título, usado para organizar a tela."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 14)
        self.body.setSpacing(8)
        if title:
            lbl = QLabel(title.upper())
            lbl.setObjectName("CardTitle")
            self.body.addWidget(lbl)


def set_bar_color(bar, color: str) -> None:
    """Muda a cor de uma QProgressBar só quando necessário (evita repintar à toa)."""
    if bar.property("barColor") == color:
        return
    bar.setProperty("barColor", color)
    bar.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; border-radius: 5px; }}")


# ---------------------------------------------------------------------------
# Visualização da câmera
# ---------------------------------------------------------------------------
class VideoView(QLabel):
    """Mostra os quadros da câmera mantendo a proporção."""

    def __init__(self, placeholder: str = "Câmera desligada", parent=None):
        super().__init__(parent)
        self._placeholder = placeholder
        self._pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        # "Ignored" impede que o tamanho da imagem empurre o layout (crescimento infinito)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background: #020617; border-radius: 10px; color: #64748b; font-size: 13pt;")
        self.clear_image()

    def set_image(self, image: QImage) -> None:
        self._pixmap = QPixmap.fromImage(image)
        self._rescale()

    def clear_image(self, text: str | None = None) -> None:
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText(text or self._placeholder)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt)
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is not None:
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))


# ---------------------------------------------------------------------------
# Desenho do esqueleto de uma amostra cadastrada
# ---------------------------------------------------------------------------
class HandSkeletonWidget(QWidget):
    """Desenha os 21 pontos normalizados de uma amostra (visualizar sinais cadastrados)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pts: np.ndarray | None = None
        self._caption = ""
        self.setMinimumSize(200, 200)

    def set_landmarks(self, pts: np.ndarray | None, caption: str = "") -> None:
        self._pts = None if pts is None else np.asarray(pts, dtype=float).reshape(21, 3)
        self._caption = caption
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#020617"))
        if self._pts is None:
            p.setPen(QColor(GRAY))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Sem amostra selecionada")
            p.end()
            return

        xy = self._pts[:, :2]
        mn, mx = xy.min(axis=0), xy.max(axis=0)
        span = float(max(mx[0] - mn[0], mx[1] - mn[1], 1e-6))
        margin = 24
        size = min(self.width(), self.height() - 20) - 2 * margin
        scale = size / span
        off_x = (self.width() - (mx[0] - mn[0]) * scale) / 2
        off_y = (self.height() - 20 - (mx[1] - mn[1]) * scale) / 2
        pts = [QPointF(off_x + (x - mn[0]) * scale, off_y + (y - mn[1]) * scale) for x, y in xy]

        p.setPen(QPen(QColor("#94a3b8"), 3))
        for a, b in HAND_CONNECTIONS:
            p.drawLine(pts[a], pts[b])
        for i, pt in enumerate(pts):
            color = QColor(GREEN) if i in FINGERTIPS else QColor(BLUE)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            r = 6 if i in FINGERTIPS else 4
            p.drawEllipse(pt, r, r)

        if self._caption:
            p.setPen(QColor("#cbd5e1"))
            f = QFont(self.font())
            f.setPointSizeF(9)
            p.setFont(f)
            p.drawText(self.rect().adjusted(0, 0, 0, -4),
                       Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter, self._caption)
        p.end()
