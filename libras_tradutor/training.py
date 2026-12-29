"""
training.py - Cadastro de amostras e treinamento do modelo de sinais.

Fluxo:
  1. SampleCollector recebe os quadros da câmera e, para a letra escolhida,
     guarda N amostras (pontos normalizados + movimento) -> database.samples.
  2. train_model() lê TODAS as amostras do banco, gera as características,
     estima a precisão de cada letra com validação cruzada, treina o modelo
     final e salva em data/modelo_libras.joblib (junto com a referência usada
     para rejeitar gestos desconhecidos).

O modelo depende apenas do que o usuário cadastrou: qualquer gesto pode ser
associado a qualquer letra (ou até a uma palavra, pensando em evolução futura).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from config import MIN_SAMPLES_PER_LABEL, MODEL_PATH
from database import Database
from gesture_recognition import FEATURE_VERSION, build_feature_vector, make_classifier

log = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    """Erro de treinamento com mensagem amigável para o usuário."""


# ---------------------------------------------------------------------------
# Coleta de amostras
# ---------------------------------------------------------------------------
class SampleCollector:
    """
    Máquina de estados simples para capturar amostras de um sinal.

    Estados: 'idle' -> 'countdown' -> 'capturing' -> 'done'
    A interface chama tick_countdown() a cada segundo e feed() a cada quadro.
    """

    def __init__(self):
        self.state = "idle"
        self.label = ""
        self.target = 0
        self.interval = 1
        self.countdown = 0
        self.samples: list[tuple[np.ndarray, np.ndarray, str]] = []
        self._frame_counter = 0
        self.session_id = ""

    def start(self, label: str, target: int, interval: int, countdown: int) -> None:
        label = label.strip().upper()
        if not label:
            raise ValueError("Escolha a letra (ou sinal) que será cadastrada.")
        self.label = label
        self.target = max(1, int(target))
        self.interval = max(1, int(interval))
        self.countdown = max(0, int(countdown))
        self.samples = []
        self._frame_counter = 0
        self.session_id = uuid.uuid4().hex[:12]
        self.state = "countdown" if self.countdown > 0 else "capturing"

    def cancel(self) -> None:
        self.state = "idle"
        self.samples = []

    def tick_countdown(self) -> None:
        if self.state != "countdown":
            return
        self.countdown -= 1
        if self.countdown <= 0:
            self.state = "capturing"

    def feed(self, norm_landmarks, motion, handedness) -> bool:
        """Recebe os dados de um quadro. Retorna True quando a captura terminou."""
        if self.state != "capturing" or norm_landmarks is None:
            return False
        self._frame_counter += 1
        if self._frame_counter % self.interval == 0:
            self.samples.append((np.array(norm_landmarks), np.array(motion), handedness or ""))
        if len(self.samples) >= self.target:
            self.state = "done"
            return True
        return False

    @property
    def progress(self) -> float:
        return len(self.samples) / self.target if self.target else 0.0

    def save(self, db: Database) -> int:
        n = db.add_samples(self.label, self.samples, session_id=self.session_id)
        self.state = "idle"
        self.samples = []
        return n


# ---------------------------------------------------------------------------
# Treinamento
# ---------------------------------------------------------------------------
@dataclass
class TrainingReport:
    labels: list[str]
    n_samples: int
    overall_accuracy: float | None
    per_label: dict[str, dict]
    skipped: dict[str, int] = field(default_factory=dict)   # sinais com poucas amostras
    model_type: str = ""
    seconds: float = 0.0

    def summary(self) -> str:
        lines = [
            f"Modelo treinado com {len(self.labels)} sinais e {self.n_samples} amostras "
            f"em {self.seconds:.1f} s.",
        ]
        if self.overall_accuracy is not None:
            lines.append(f"Precisão geral estimada: {self.overall_accuracy * 100:.1f}%")
        weak = [l for l, m in self.per_label.items()
                if m.get("accuracy") is not None and m["accuracy"] < 0.8]
        if weak:
            lines.append("Sinais com precisão abaixo de 80% (cadastre mais exemplos): "
                         + ", ".join(sorted(weak)))
        if self.skipped:
            lines.append("Ignorados por terem menos de "
                         f"{MIN_SAMPLES_PER_LABEL} amostras: "
                         + ", ".join(f"{k} ({v})" for k, v in sorted(self.skipped.items())))
        return "\n".join(lines)


def build_dataset(db: Database) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Lê as amostras do banco e devolve X (características), y (rótulos) e os ignorados."""
    samples = db.get_samples()
    counts = Counter(s["label"] for s in samples)
    skipped = {l: c for l, c in counts.items() if c < MIN_SAMPLES_PER_LABEL}
    X, y = [], []
    for s in samples:
        if s["label"] in skipped:
            continue
        X.append(build_feature_vector(s["landmarks"], s["motion"]))
        y.append(s["label"])
    if not X:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=object), skipped
    return np.vstack(X), np.asarray(y, dtype=object), skipped


def _unknown_reference(Xs: np.ndarray, y: np.ndarray, max_points: int = 3000) -> float:
    """
    Distância típica (mediana) entre uma amostra e a amostra mais próxima de
    OUTRO sinal. Serve de régua para decidir se um gesto é "desconhecido".
    """
    rng = np.random.default_rng(0)
    idx = np.arange(len(Xs))
    if len(idx) > max_points:
        idx = rng.choice(idx, max_points, replace=False)
    Xa, ya = Xs[idx].astype(np.float64), y[idx]
    sq = (Xa ** 2).sum(axis=1)
    nearest_other = []
    for start in range(0, len(Xa), 500):
        block = Xa[start:start + 500]
        # distância euclidiana via ||a||² + ||b||² - 2ab (economiza memória)
        d2 = sq[start:start + 500, None] + sq[None, :] - 2.0 * block @ Xa.T
        d = np.sqrt(np.maximum(d2, 0.0))
        same = ya[start:start + 500][:, None] == ya[None, :]
        d[same] = np.inf
        nearest_other.extend(d.min(axis=1))
    vals = np.asarray(nearest_other)
    vals = vals[np.isfinite(vals)]
    return float(np.median(vals)) if len(vals) else 0.0


def train_model(
    db: Database,
    model_type: str = "random_forest",
    model_path: Path = MODEL_PATH,
    progress: Callable[[str], None] | None = None,
) -> TrainingReport:
    """Treina o modelo com todas as amostras cadastradas e salva no disco."""
    import joblib
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.neighbors import NearestNeighbors

    say = progress or (lambda msg: None)
    t0 = time.perf_counter()

    say("Lendo amostras do banco de dados...")
    X, y, skipped = build_dataset(db)
    labels = sorted(set(y.tolist())) if len(y) else []
    if len(labels) < 2:
        raise TrainingError(
            "Cadastre pelo menos 2 sinais diferentes, cada um com no mínimo "
            f"{MIN_SAMPLES_PER_LABEL} amostras, para treinar o modelo."
        )

    counts = Counter(y.tolist())
    per_label: dict[str, dict] = {l: {"n_samples": counts[l], "accuracy": None, "confused_with": ""}
                                  for l in labels}

    # --- Estimativa de precisão por letra (validação cruzada sem embaralhar:
    #     amostras consecutivas ficam no mesmo bloco, o que evita um número
    #     artificialmente otimista).
    overall = None
    n_splits = min(5, min(counts.values()))
    if n_splits >= 2:
        say(f"Avaliando a precisão de cada sinal (validação cruzada, {n_splits} partes)...")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=False)
        y_pred = cross_val_predict(make_classifier(model_type), X, y, cv=cv)
        overall = float(np.mean(y_pred == y))
        for l in labels:
            mask = y == l
            per_label[l]["accuracy"] = float(np.mean(y_pred[mask] == l))
            wrong = Counter(p for p in y_pred[mask] if p != l)
            if wrong:
                other, n = wrong.most_common(1)[0]
                per_label[l]["confused_with"] = f"{other} ({n / mask.sum() * 100:.0f}%)"

    # --- Modelo final com todas as amostras
    say("Treinando o modelo final...")
    pipe = make_classifier(model_type)
    pipe.fit(X, y)

    say("Calculando referência para gestos desconhecidos...")
    Xs = pipe.named_steps["scaler"].transform(X)
    nn = NearestNeighbors(n_neighbors=1).fit(Xs)
    reference = _unknown_reference(Xs, y)

    bundle = {
        "pipeline": pipe,
        "labels": labels,
        "nn": nn,
        "nn_reference": reference,
        "feature_version": FEATURE_VERSION,
        "model_type": model_type,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "overall_accuracy": overall,
    }
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(".tmp")
    joblib.dump(bundle, tmp)
    tmp.replace(model_path)          # troca atômica: o reconhecimento nunca lê um arquivo pela metade

    db.save_metrics(per_label)
    db.save_settings({"model_trained_at": bundle["trained_at"],
                      "model_overall_accuracy": overall})

    report = TrainingReport(labels, len(y), overall, per_label, skipped, model_type,
                            time.perf_counter() - t0)
    log.info(report.summary())
    say("Treinamento concluído.")
    return report
