"""
config.py - Constantes e configurações padrão do Tradutor de LIBRAS.

Todos os caminhos são relativos à pasta do projeto, de modo que o programa
funciona de qualquer lugar onde for copiado (inclusive offline).
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"            # banco SQLite, modelo treinado e log
MODELS_DIR = BASE_DIR / "models"        # modelo do MediaPipe (quando necessário)

DB_PATH = DATA_DIR / "libras.db"
MODEL_PATH = DATA_DIR / "modelo_libras.joblib"
LOG_PATH = DATA_DIR / "libras.log"

# Modelo do MediaPipe Tasks (só é usado se a versão instalada do MediaPipe
# não tiver mais a API antiga "mp.solutions.hands"). É baixado uma única vez.
HAND_LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# ---------------------------------------------------------------------------
# Alfabeto manual de LIBRAS
# ---------------------------------------------------------------------------
ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["Ç"]

# Letras que, no alfabeto manual de LIBRAS, envolvem movimento. Servem apenas
# para orientar o usuário durante o treinamento (fazer o movimento enquanto
# as amostras são capturadas).
MOTION_LETTERS = {"H", "J", "K", "X", "Z", "Ç"}

# Mínimo de amostras por sinal para que ele entre no treinamento do modelo.
MIN_SAMPLES_PER_LABEL = 10

# Tipos de classificador disponíveis (ver gesture_recognition.make_classifier)
MODEL_TYPES = {
    "random_forest": "Random Forest (recomendado)",
    "svm": "SVM (RBF)",
    "knn": "K-Vizinhos (KNN)",
    "mlp": "Rede neural (MLP)",
}

# ---------------------------------------------------------------------------
# Configurações padrão (podem ser alteradas na tela "Ajustes" e ficam salvas
# na tabela "settings" do SQLite)
# ---------------------------------------------------------------------------
DEFAULT_SETTINGS = {
    # Câmera
    "camera_index": 0,
    "frame_width": 640,
    "frame_height": 480,
    # Detecção de mãos
    "max_hands": 1,
    "min_detection_confidence": 0.6,
    "min_tracking_confidence": 0.5,
    # Reconhecimento / anti-falso-positivo
    "confidence_threshold": 0.70,   # confiança mínima para aceitar a letra
    "min_margin": 0.15,             # diferença mínima entre 1º e 2º colocados
    "stability_frames": 12,         # quadros "votando" na mesma letra
    "vote_window": 18,              # janela de votação (em quadros)
    "repeat_delay": 0.0,            # s segurando para repetir a letra (0 = tirar a mão)
    "auto_space_seconds": 0.0,      # s sem mão para inserir espaço (0 = desligado)
    "unknown_factor": 1.5,          # rejeição de gestos desconhecidos (0 = desligado)
    # Treinamento
    "model_type": "random_forest",
    "samples_per_capture": 60,
    "capture_interval": 2,          # captura 1 amostra a cada N quadros
    "countdown_seconds": 3,
    "auto_train": True,
    # Voz
    "tts_rate": 170,
    "tts_voice": "",                # id da voz; vazio = escolher pt-BR automaticamente
}
