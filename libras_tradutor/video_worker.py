"""
video_worker.py - Pipeline em tempo real (thread separada da interface).

A cada quadro:
    câmera -> espelha (modo selfie) -> MediaPipe (mãos) -> normalização +
    movimento -> características -> classificador -> filtro de estabilidade
e emite para a interface:
    frame_ready(QImage)      imagem com o esqueleto da mão desenhado
    result_ready(FrameResult) dados do reconhecimento daquele quadro
"""

from __future__ import annotations

import logging
import threading
import time
import unicodedata
from dataclasses import dataclass, field

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from camera import Camera, CameraError
from gesture_recognition import GestureClassifier, StabilityFilter, build_feature_vector
from hand_detection import (HandDetectionError, HandDetector, MotionTracker, draw_hand,
                            normalize_landmarks)

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    hand_detected: bool = False
    handedness: str | None = None          # 'Right' / 'Left'
    label: str | None = None               # previsão bruta do quadro
    confidence: float = 0.0
    is_unknown: bool = False
    top: list = field(default_factory=list)
    candidate: str | None = None           # letra que está acumulando votos
    stable_progress: float = 0.0           # 0..1 até confirmar a letra
    committed: str | None = None           # letra confirmada neste quadro
    norm_landmarks: np.ndarray | None = None
    motion: np.ndarray | None = None
    fps: float = 0.0
    model_ready: bool = False
    frame_bgr: np.ndarray | None = field(default=None, repr=False)  # uso interno


def _ascii(text: str) -> str:
    """O cv2.putText só desenha ASCII: 'Ç' vira 'C' na sobreposição do vídeo."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode() or "?"


class VideoWorker(QThread):
    frame_ready = Signal(QImage)
    result_ready = Signal(object)
    error = Signal(str)
    started_ok = Signal(str)               # backend do MediaPipe em uso

    def __init__(self, settings: dict, parent=None):
        super().__init__(parent)
        self._settings = dict(settings)
        self._lock = threading.Lock()
        self._running = False
        self._reload_model = False
        self._settings_changed = False
        self.commit_enabled = True         # desligado enquanto a tela de treino está aberta

    # ------------------------------------------------- chamados pela interface
    def stop(self) -> None:
        self._running = False
        self.wait(4000)

    def request_model_reload(self) -> None:
        self._reload_model = True

    def update_settings(self, settings: dict) -> None:
        with self._lock:
            self._settings.update(settings)
            self._settings_changed = True

    # ------------------------------------------------------------------ thread
    def run(self) -> None:  # noqa: C901 - laço principal
        s = dict(self._settings)
        camera = Camera(s["camera_index"], s["frame_width"], s["frame_height"])
        detector = None
        try:
            camera.open()
            detector = HandDetector(
                max_hands=int(s["max_hands"]),
                min_detection=float(s["min_detection_confidence"]),
                min_tracking=float(s["min_tracking_confidence"]),
            )
        except (CameraError, HandDetectionError) as exc:
            self.error.emit(str(exc))
            camera.release()
            return
        except Exception as exc:  # erro inesperado na inicialização
            log.exception("Falha ao iniciar o vídeo")
            self.error.emit(f"Erro ao iniciar a câmera: {exc}")
            camera.release()
            return

        classifier = GestureClassifier()
        motion = MotionTracker()
        filt = StabilityFilter(**s)
        self._running = True
        self.started_ok.emit(detector.backend)

        failures = 0
        fps, last_t = 0.0, time.perf_counter()
        try:
            while self._running:
                frame = camera.read()
                if frame is None:
                    failures += 1
                    if failures > 50:
                        self.error.emit("A câmera parou de enviar imagens.")
                        break
                    self.msleep(20)
                    continue
                failures = 0

                if self._reload_model:
                    self._reload_model = False
                    classifier.load()
                    filt.reset()
                if self._settings_changed:
                    with self._lock:
                        s = dict(self._settings)
                        self._settings_changed = False
                    filt.configure(**s)

                try:
                    result = self._process(frame, detector, classifier, motion, filt, s)
                except Exception:
                    log.exception("Erro ao processar quadro")
                    continue

                now = time.perf_counter()
                dt = now - last_t
                last_t = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt
                result.fps = fps

                self.frame_ready.emit(self._to_qimage(result.frame_bgr))
                result.frame_bgr = None
                self.result_ready.emit(result)
        finally:
            if detector is not None:
                detector.close()
            camera.release()

    # ---------------------------------------------------------------- quadros
    def _process(self, frame, detector, classifier, motion, filt, s) -> FrameResult:
        frame = cv2.flip(frame, 1)                         # visão de espelho (selfie)
        h, w = frame.shape[:2]
        aspect = w / h
        res = FrameResult(model_ready=classifier.is_ready)

        hands = detector.detect(frame)
        if not hands:
            motion.reset()
            committed = filt.update(None)
            res.committed = committed if self.commit_enabled else None
            res.frame_bgr = frame
            return res

        hand = hands[0]
        res.hand_detected = True
        res.handedness = hand.handedness
        res.norm_landmarks = normalize_landmarks(hand.landmarks, hand.handedness, aspect)
        res.motion = motion.update(hand.landmarks, hand.handedness, aspect)

        color = (0, 220, 120)
        if classifier.is_ready:
            feats = build_feature_vector(res.norm_landmarks, res.motion)
            pred = classifier.predict(feats, float(s.get("unknown_factor", 1.5)))
            res.label, res.confidence = pred.label, pred.confidence
            res.is_unknown, res.top = pred.is_unknown, pred.top
            committed = filt.update(pred)
            res.committed = committed if self.commit_enabled else None
            res.candidate, res.stable_progress = filt.candidate, filt.progress
            ok = (not pred.is_unknown and pred.confidence >= filt.confidence_threshold)
            color = (0, 220, 120) if ok else (0, 170, 255)

        # desenho: outras mãos em cinza, a principal colorida
        for other in hands[1:]:
            draw_hand(frame, other, (160, 160, 160))
        draw_hand(frame, hand, color)
        x1, y1, x2, y2 = hand.bbox(w, h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if res.label:
            txt = "?" if res.is_unknown else f"{_ascii(res.label)} {res.confidence * 100:.0f}%"
            cv2.putText(frame, txt, (x1, max(y1 - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2, cv2.LINE_AA)
        res.frame_bgr = frame
        return res

    @staticmethod
    def _to_qimage(frame_bgr: np.ndarray) -> QImage:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
