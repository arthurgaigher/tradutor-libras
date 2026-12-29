"""
main.py - Ponto de entrada do Tradutor de LIBRAS.

Uso:
    python main.py

Os imports pesados ficam dentro de main(): no Windows, os processos de voz
(multiprocessing) re-importam este arquivo, e assim eles iniciam rápido.
"""

from __future__ import annotations

import importlib.util
import logging
import multiprocessing
import sys

REQUIRED = {
    "cv2": "opencv-python",
    "mediapipe": "mediapipe",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "PySide6": "PySide6",
    "pyttsx3": "pyttsx3",
}


def setup_logging() -> None:
    from config import DATA_DIR, LOG_PATH

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
    )


def missing_packages() -> list[str]:
    return [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]


def main() -> int:
    setup_logging()
    log = logging.getLogger("main")

    missing = missing_packages()
    if "PySide6" in missing:
        print("Pacotes faltando:", ", ".join(missing))
        print("Instale com:  pip install -r requirements.txt")
        return 1

    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication(sys.argv)
    app.setApplicationName("Tradutor de LIBRAS")

    if missing:
        QMessageBox.critical(
            None, "Dependências ausentes",
            "Os seguintes pacotes não estão instalados:\n\n  " + "\n  ".join(missing)
            + "\n\nNa pasta do projeto, rode:\n  pip install -r requirements.txt")
        return 1

    from widgets import apply_theme
    apply_theme(app)

    try:
        from database import Database
        from interface import MainWindow

        db = Database()
        window = MainWindow(db)
    except Exception as exc:
        log.exception("Falha ao iniciar")
        QMessageBox.critical(None, "Erro ao iniciar", f"Não foi possível iniciar o programa:\n\n{exc}")
        return 1

    # Erros inesperados em qualquer ponto da interface: registra e avisa, sem fechar o app.
    def excepthook(exc_type, exc, tb):
        log.error("Erro não tratado", exc_info=(exc_type, exc, tb))
        QMessageBox.warning(window, "Erro inesperado",
                            f"{exc_type.__name__}: {exc}\n\nDetalhes em data/libras.log")
    sys.excepthook = excepthook

    window.show()
    code = app.exec()
    db.close()
    return code


if __name__ == "__main__":
    multiprocessing.freeze_support()   # necessário se o app for empacotado (PyInstaller)
    sys.exit(main())
