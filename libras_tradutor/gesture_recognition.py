"""
gesture_recognition.py - Reconhecimento dos sinais a partir dos landmarks.

Componentes:
  * build_feature_vector(): transforma os pontos normalizados + movimento em
    um vetor numérico (características) para o classificador;
  * make_classifier(): cria o classificador do scikit-learn escolhido;
  * GestureClassifier: carrega o modelo treinado e classifica cada quadro,
    devolvendo a letra, a confiança e se o gesto parece "desconhecido";
  * StabilityFilter: decide QUANDO uma letra deve ser adicionada ao texto
    (votação em janela, limiar de confiança, margem entre candidatos,
    bloqueio de repetição enquanto a mão continua parada, espaço automático).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from config import MODEL_PATH
from hand_detection import FINGERTIPS, MOTION_DIM

log = logging.getLogger(__name__)

FEATURE_VERSION = 1

# pares (ponta, base) de cada dedo para medir o quanto ele está dobrado
_CURL_PAIRS = [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)]
_TIP_PAIRS = [(a, b) for i, a in enumerate(FINGERTIPS) for b in FINGERTIPS[i + 1:]]

SPACE_TOKEN = " "


# ---------------------------------------------------------------------------
# Características
# ---------------------------------------------------------------------------
def build_feature_vector(norm_landmarks: np.ndarray, motion: np.ndarray | None) -> np.ndarray:
    """
    norm_landmarks: (21, 3) já normalizados (ver hand_detection.normalize_landmarks)
    motion:         vetor do MotionTracker (ou None -> zeros)

    Vetor final = 63 coordenadas + 10 distâncias entre pontas de dedos
                  + 5 medidas de flexão dos dedos + 9 de movimento = 87 valores.
    """
    pts = np.asarray(norm_landmarks, dtype=np.float32).reshape(21, 3)
    tip_d = [np.linalg.norm(pts[a] - pts[b]) for a, b in _TIP_PAIRS]
    curl = [np.linalg.norm(pts[a] - pts[b]) for a, b in _CURL_PAIRS]
    if motion is None or len(motion) != MOTION_DIM:
        motion = np.zeros(MOTION_DIM, dtype=np.float32)
    return np.concatenate(
        [pts.flatten(), np.asarray(tip_d), np.asarray(curl), np.asarray(motion)]
    ).astype(np.float32)


def make_classifier(kind: str):
    """Fábrica de classificadores (todos com padronização das características)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if kind == "svm":
        # SVC não gera probabilidades por si; a calibração converte as margens em confiança.
        from sklearn.calibration import CalibratedClassifierCV
        clf = CalibratedClassifierCV(SVC(C=10.0, gamma="scale", class_weight="balanced"),
                                     cv=3, ensemble=False)
    elif kind == "knn":
        clf = KNeighborsClassifier(n_neighbors=7, weights="distance")
    elif kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=800, random_state=42)
    else:
        clf = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42
        )
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


# ---------------------------------------------------------------------------
# Classificação
# ---------------------------------------------------------------------------
@dataclass
class Prediction:
    label: str | None
    confidence: float
    margin: float                       # prob(1º) - prob(2º)
    is_unknown: bool = False            # gesto distante de tudo que foi treinado
    top: list[tuple[str, float]] = field(default_factory=list)


class GestureClassifier:
    """Carrega o modelo salvo pelo training.py e classifica vetores de características."""

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = Path(model_path)
        self._lock = threading.Lock()
        self._bundle: dict | None = None
        self.load_error: str | None = None
        self.load()

    @property
    def is_ready(self) -> bool:
        return self._bundle is not None

    @property
    def labels(self) -> list[str]:
        return list(self._bundle["labels"]) if self._bundle else []

    def load(self) -> bool:
        """(Re)carrega o modelo do disco. Retorna True se houver modelo válido."""
        import joblib

        with self._lock:
            self._bundle = None
            self.load_error = None
            if not self.model_path.exists():
                return False
            try:
                bundle = joblib.load(self.model_path)
                if bundle.get("feature_version") != FEATURE_VERSION:
                    raise ValueError("modelo gerado por outra versão do programa")
                self._bundle = bundle
                log.info("Modelo carregado: %d sinais", len(bundle["labels"]))
                return True
            except Exception as exc:
                self.load_error = f"Não foi possível carregar o modelo ({exc}). Treine novamente."
                log.warning(self.load_error)
                return False

    def predict(self, features: np.ndarray, unknown_factor: float = 1.5) -> Prediction:
        with self._lock:
            bundle = self._bundle
        if bundle is None:
            return Prediction(None, 0.0, 0.0)

        x = np.asarray(features, dtype=np.float32).reshape(1, -1)
        pipe = bundle["pipeline"]
        proba = pipe.predict_proba(x)[0]
        classes = pipe.classes_
        order = np.argsort(proba)[::-1]
        top = [(str(classes[i]), float(proba[i])) for i in order[:3]]
        best_label, best_p = top[0]
        second_p = top[1][1] if len(top) > 1 else 0.0

        # Rejeição de gestos desconhecidos: se o gesto estiver mais longe de
        # TODAS as amostras do que a distância típica entre sinais diferentes,
        # provavelmente não é nenhum dos sinais cadastrados.
        unknown = False
        nn = bundle.get("nn")
        ref = bundle.get("nn_reference", 0.0)
        if unknown_factor > 0 and nn is not None and ref > 0:
            xs = pipe.named_steps["scaler"].transform(x)
            dist = float(nn.kneighbors(xs, n_neighbors=1)[0][0][0])
            unknown = dist > unknown_factor * ref

        return Prediction(best_label, best_p, best_p - second_p, unknown, top)


# ---------------------------------------------------------------------------
# Estabilidade / anti-repetição
# ---------------------------------------------------------------------------
class StabilityFilter:
    """
    Recebe uma previsão por quadro e decide quando "confirmar" uma letra.

    Regras:
      1. Só conta votos de previsões confiáveis (confiança >= limiar, margem
         mínima entre 1º e 2º colocados e gesto não-desconhecido);
      2. A letra é confirmada quando aparece em pelo menos `stability_frames`
         dos últimos `vote_window` quadros;
      3. Depois de confirmada, a MESMA letra só é aceita de novo se o usuário
         tirar a mão da câmera, fizer outra letra antes, ou (opcional) segurar
         o gesto por `repeat_delay` segundos;
      4. (Opcional) após `auto_space_seconds` sem mão, emite um espaço.
    """

    def __init__(self, **settings):
        self.window: deque = deque()
        self.last_committed: str | None = None
        self.released = True
        self.last_commit_time = 0.0
        self.hand_lost_time: float | None = None
        self.space_armed = False
        self.progress = 0.0
        self.candidate: str | None = None
        self.configure(**settings)

    def configure(self, confidence_threshold=0.7, min_margin=0.15, stability_frames=12,
                  vote_window=18, repeat_delay=0.0, auto_space_seconds=0.0, **_ignored):
        self.confidence_threshold = float(confidence_threshold)
        self.min_margin = float(min_margin)
        self.stability_frames = max(1, int(stability_frames))
        self.vote_window = max(self.stability_frames, int(vote_window))
        self.repeat_delay = float(repeat_delay)
        self.auto_space_seconds = float(auto_space_seconds)
        self.window = deque(self.window, maxlen=self.vote_window)

    def reset(self) -> None:
        self.window.clear()
        self.last_committed = None
        self.released = True
        self.progress = 0.0
        self.candidate = None

    def update(self, pred: Prediction | None, now: float | None = None) -> str | None:
        """Processa um quadro. Retorna a letra confirmada (ou SPACE_TOKEN) ou None."""
        now = time.monotonic() if now is None else now

        # ---- sem mão na câmera
        if pred is None:
            self.window.clear()
            self.progress = 0.0
            self.candidate = None
            self.released = True
            if self.hand_lost_time is None:
                self.hand_lost_time = now
            if (self.auto_space_seconds > 0 and self.space_armed
                    and now - self.hand_lost_time >= self.auto_space_seconds):
                self.space_armed = False
                return SPACE_TOKEN
            return None

        self.hand_lost_time = None
        valid = (
            pred.label is not None
            and not pred.is_unknown
            and pred.confidence >= self.confidence_threshold
            and pred.margin >= self.min_margin
        )
        self.window.append(pred.label if valid else None)

        votes = Counter(v for v in self.window if v is not None)
        if not votes:
            self.progress = 0.0
            self.candidate = None
            return None
        label, count = votes.most_common(1)[0]
        self.candidate = label
        self.progress = min(1.0, count / self.stability_frames)
        if count < self.stability_frames:
            return None

        # ---- letra estável
        is_new = label != self.last_committed or self.released
        can_repeat = (self.repeat_delay > 0
                      and now - self.last_commit_time >= self.repeat_delay)
        if is_new or can_repeat:
            self.last_committed = label
            self.released = False
            self.last_commit_time = now
            self.space_armed = True
            self.window.clear()
            self.progress = 0.0
            return label
        return None
