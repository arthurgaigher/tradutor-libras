"""
camera.py - Gerenciamento da webcam com OpenCV.

Camera  -> abre/lê/libera a webcam (sem dependência de interface gráfica).
VideoWorker (em video_worker.py) usa esta classe dentro de uma thread.
"""

from __future__ import annotations

import logging
import sys

import cv2
import numpy as np

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Erro ao abrir ou ler a webcam."""


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self._cap: cv2.VideoCapture | None = None

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        """Abre a câmera testando os backends mais rápidos de cada sistema."""
        if sys.platform.startswith("win"):
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        elif sys.platform == "darwin":
            backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, frame = cap.read()
            if ok and frame is not None:
                self._cap = cap
                log.info("Câmera %d aberta (%dx%d, backend %s)", self.index,
                         frame.shape[1], frame.shape[0], backend)
                return
            cap.release()

        raise CameraError(
            f"Não foi possível abrir a câmera {self.index}.\n"
            "Verifique se ela está conectada, se não está sendo usada por outro "
            "programa (Teams, Zoom, navegador...) e se o Windows permite o acesso "
            "à câmera para aplicativos da área de trabalho\n"
            "(Configurações > Privacidade e segurança > Câmera)."
        )

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            log.info("Câmera liberada")
