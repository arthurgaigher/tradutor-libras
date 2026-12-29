"""
hand_detection.py - Detecção de mãos e landmarks com MediaPipe.

Suporta as duas APIs do MediaPipe:
  * "solutions" (mp.solutions.hands)  -> versões mais antigas, não precisa de arquivo extra;
  * "tasks"     (HandLandmarker)      -> versões novas; usa o arquivo hand_landmarker.task,
                                          baixado uma única vez para a pasta models/.

Depois que o modelo está no disco, toda a detecção roda localmente (offline).

Também contém:
  * normalize_landmarks(): deixa os pontos invariantes a posição, tamanho e
    mão usada (a mão esquerda é espelhada para o formato da direita);
  * MotionTracker: mede o movimento recente da mão (letras como J, Z, Ç);
  * draw_hand(): desenha o "esqueleto" da mão sobre o quadro da câmera.
"""

from __future__ import annotations

import logging
import time
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from config import HAND_LANDMARKER_PATH, HAND_LANDMARKER_URL

log = logging.getLogger(__name__)

# Ligações entre os 21 pontos da mão (mesma topologia do MediaPipe)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # polegar
    (0, 5), (5, 6), (6, 7), (7, 8),            # indicador
    (5, 9), (9, 10), (10, 11), (11, 12),       # médio
    (9, 13), (13, 14), (14, 15), (15, 16),     # anelar
    (13, 17), (17, 18), (18, 19), (19, 20),    # mínimo
    (0, 17),                                   # base da palma
]
FINGERTIPS = [4, 8, 12, 16, 20]


class HandDetectionError(RuntimeError):
    """Erro ao inicializar o detector de mãos."""


@dataclass
class HandResult:
    """Uma mão detectada em um quadro."""
    landmarks: np.ndarray   # (21, 3) coordenadas normalizadas da imagem (x, y em 0..1)
    handedness: str         # 'Right' ou 'Left' (do ponto de vista do usuário)
    score: float            # confiança da classificação direita/esquerda

    def bbox(self, width: int, height: int, pad: int = 20) -> tuple[int, int, int, int]:
        xs = self.landmarks[:, 0] * width
        ys = self.landmarks[:, 1] * height
        x1, y1 = int(max(xs.min() - pad, 0)), int(max(ys.min() - pad, 0))
        x2, y2 = int(min(xs.max() + pad, width - 1)), int(min(ys.max() + pad, height - 1))
        return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
def ensure_hand_landmarker_model() -> bytes:
    """Garante que o modelo do HandLandmarker está no disco e devolve seu conteúdo."""
    path = HAND_LANDMARKER_PATH
    if not path.exists() or path.stat().st_size < 1000:
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Baixando modelo do MediaPipe para %s ...", path)
        tmp = path.with_suffix(".download")
        try:
            urllib.request.urlretrieve(HAND_LANDMARKER_URL, tmp)
            tmp.replace(path)
        except Exception as exc:  # sem internet, proxy, etc.
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise HandDetectionError(
                "Não foi possível baixar o modelo de detecção de mãos do MediaPipe.\n"
                "Ele só é necessário uma vez. Conecte-se à internet e tente novamente, ou\n"
                f"baixe manualmente:\n{HAND_LANDMARKER_URL}\n"
                f"e salve em:\n{path}\n\nDetalhe: {exc}"
            ) from exc
    # Lemos em memória para evitar problemas de caminho com acentos no Windows.
    return path.read_bytes()


class HandDetector:
    """Detecta mãos em quadros BGR (já espelhados, estilo 'selfie')."""

    def __init__(self, max_hands: int = 1, min_detection: float = 0.6, min_tracking: float = 0.5):
        try:
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - depende do ambiente
            raise HandDetectionError(
                "O pacote 'mediapipe' não está instalado. Rode: pip install -r requirements.txt"
            ) from exc

        self._mp = mp
        self.backend = ""
        self._hands = None
        self._landmarker = None
        self._last_ts = 0

        # 1) Tenta a API clássica (mp.solutions.hands)
        solutions = getattr(mp, "solutions", None)
        hands_mod = getattr(solutions, "hands", None) if solutions is not None else None
        if hands_mod is not None:
            try:
                self._hands = hands_mod.Hands(
                    static_image_mode=False,
                    max_num_hands=max_hands,
                    model_complexity=1,
                    min_detection_confidence=min_detection,
                    min_tracking_confidence=min_tracking,
                )
                self.backend = "solutions"
            except Exception as exc:
                log.warning("mp.solutions.hands indisponível (%s); usando MediaPipe Tasks.", exc)

        # 2) Senão, usa a API nova (MediaPipe Tasks / HandLandmarker)
        if self._hands is None:
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision
            except ImportError as exc:
                raise HandDetectionError(f"Versão do MediaPipe não suportada: {exc}") from exc

            model_bytes = ensure_hand_landmarker_model()
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_detection,
                min_hand_presence_confidence=min_detection,
                min_tracking_confidence=min_tracking,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self.backend = "tasks"

        log.info("Detector de mãos inicializado (backend MediaPipe: %s)", self.backend)

    def detect(self, frame_bgr: np.ndarray) -> list[HandResult]:
        """Retorna as mãos encontradas, da mais confiável para a menos."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results: list[HandResult] = []

        if self.backend == "solutions":
            rgb.flags.writeable = False
            out = self._hands.process(rgb)
            if out.multi_hand_landmarks:
                for lm, hd in zip(out.multi_hand_landmarks, out.multi_handedness):
                    pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
                    cat = hd.classification[0]
                    results.append(HandResult(pts, cat.label, float(cat.score)))
        else:
            mp = self._mp
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            # O modo VIDEO exige timestamps estritamente crescentes.
            ts = int(time.monotonic() * 1000)
            if ts <= self._last_ts:
                ts = self._last_ts + 1
            self._last_ts = ts
            out = self._landmarker.detect_for_video(image, ts)
            for lm, hd in zip(out.hand_landmarks, out.handedness):
                pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
                cat = hd[0]
                results.append(HandResult(pts, cat.category_name, float(cat.score)))

        results.sort(key=lambda h: h.score, reverse=True)
        return results

    def close(self) -> None:
        try:
            if self._hands is not None:
                self._hands.close()
            if self._landmarker is not None:
                self._landmarker.close()
        except Exception:  # pragma: no cover
            pass


# ---------------------------------------------------------------------------
# Normalização e movimento
# ---------------------------------------------------------------------------
def normalize_landmarks(landmarks: np.ndarray, handedness: str, aspect: float) -> np.ndarray:
    """
    Converte os 21 pontos para um formato canônico:
      * origem no punho (ponto 0)            -> independe da posição na tela;
      * escala pelo tamanho da palma (0->9)  -> independe da distância da câmera;
      * mão esquerda espelhada no eixo X     -> mesmo sinal vale para as duas mãos.
    A orientação NÃO é normalizada, pois ela diferencia letras em LIBRAS.

    aspect = largura / altura do quadro (corrige x e y normalizados de forma diferente).
    """
    pts = np.asarray(landmarks, dtype=np.float32).copy()
    pts[:, 0] *= aspect
    pts[:, 2] *= aspect
    pts -= pts[0]
    if handedness == "Left":
        pts[:, 0] *= -1.0
    scale = float(np.linalg.norm(pts[9]))
    if scale < 1e-6:
        scale = float(np.max(np.linalg.norm(pts, axis=1))) or 1.0
    return pts / scale


MOTION_POINTS = (0, 8, 20)   # punho, ponta do indicador, ponta do mínimo
MOTION_DIM = len(MOTION_POINTS) * 3


class MotionTracker:
    """
    Guarda as posições recentes da mão e calcula, para o punho e as pontas do
    indicador e do mínimo: deslocamento (dx, dy) e caminho percorrido, tudo
    relativo ao tamanho da mão. Para sinais estáticos o vetor fica perto de zero.
    """

    def __init__(self, window_seconds: float = 0.6):
        self.window = window_seconds
        self._hist: deque = deque()

    def reset(self) -> None:
        self._hist.clear()

    def update(self, landmarks: np.ndarray, handedness: str, aspect: float) -> np.ndarray:
        now = time.monotonic()
        pts = np.asarray(landmarks, dtype=np.float32)[:, :2].copy()
        pts[:, 0] *= aspect
        palm = float(np.linalg.norm(pts[9] - pts[0])) or 1.0
        self._hist.append((now, pts[list(MOTION_POINTS)], palm))
        while self._hist and now - self._hist[0][0] > self.window:
            self._hist.popleft()

        if len(self._hist) < 2:
            return np.zeros(MOTION_DIM, dtype=np.float32)

        scale = float(np.mean([h[2] for h in self._hist])) or 1.0
        seq = np.stack([h[1] for h in self._hist])          # (T, 3, 2)
        disp = (seq[-1] - seq[0]) / scale                   # (3, 2)
        path = np.linalg.norm(np.diff(seq, axis=0), axis=2).sum(axis=0) / scale  # (3,)
        if handedness == "Left":
            disp[:, 0] *= -1.0
        feats = np.concatenate([disp, path[:, None]], axis=1).flatten()
        return np.clip(feats, -5.0, 5.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Desenho
# ---------------------------------------------------------------------------
def draw_hand(frame: np.ndarray, hand: HandResult, color=(0, 220, 120)) -> None:
    """Desenha pontos e ligações da mão diretamente no quadro BGR."""
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(frame, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for i, p in enumerate(pts):
        radius = 6 if i in FINGERTIPS else 4
        cv2.circle(frame, p, radius, color, -1, cv2.LINE_AA)
        cv2.circle(frame, p, radius, (40, 40, 40), 1, cv2.LINE_AA)
