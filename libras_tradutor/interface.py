"""
interface.py - Janela principal do Tradutor de LIBRAS (PySide6).

Tela principal:
  * vídeo da webcam com o esqueleto da mão;
  * indicador de mão detectada, letra atual, confiança e estabilidade;
  * campo de texto editável onde as letras são adicionadas;
  * botões: câmera, espaço, apagar, limpar, salvar, reproduzir/parar áudio,
    configurar e treinar sinais;
  * histórico de frases e palavras (salvo no SQLite).

Atalhos: F2 = espaço · F3 = apagar letra · F5 = reproduzir áudio · Esc = parar áudio
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QTabWidget, QVBoxLayout, QWidget)

from database import Database
from gesture_recognition import SPACE_TOKEN
from speech import SpeechEngine
from text_manager import TextManager
from video_worker import FrameResult, VideoWorker
from widgets import AMBER, GRAY, GREEN, RED, Card, VideoView, make_button, set_bar_color

log = logging.getLogger(__name__)

HAND_NAMES = {"Right": "direita", "Left": "esquerda"}


class FrameHub(QObject):
    """
    Ponto único de distribuição dos quadros. Cada vez que a câmera é ligada
    um novo VideoWorker é criado; quem quer receber imagens (tela principal,
    tela de treino) conecta-se apenas a este hub.
    """
    frame = Signal(QImage)
    result = Signal(object)
    camera_running = Signal(bool)


class MainWindow(QMainWindow):
    def __init__(self, db: Database):
        super().__init__()
        self.db = db
        self.settings = db.get_settings()
        self.text = TextManager()
        self.speech = SpeechEngine(self.settings["tts_rate"], self.settings["tts_voice"])
        self.hub = FrameHub()
        self.worker: VideoWorker | None = None
        self.training_dialog = None
        self._updating_editor = False
        self._words_saved = 0
        self._flash_timer = QTimer(self, singleShot=True, interval=350,
                                   timeout=self._end_flash)

        self.setWindowTitle("Tradutor de LIBRAS — Alfabeto Manual")
        self.resize(1280, 820)
        self.setMinimumSize(1000, 680)

        self._build_ui()
        self._build_shortcuts()
        self.hub.frame.connect(self.video.set_image)
        self.hub.result.connect(self._on_result)

        self._speech_timer = QTimer(self, interval=200, timeout=self._poll_speech)
        self._speech_timer.start()

        self._load_history()
        self.refresh_model_status()
        self.statusBar().showMessage("Pronto. Clique em “Iniciar câmera” para começar.")

    # ================================================================== UI
    def _build_ui(self) -> None:
        root = QWidget()
        grid = QGridLayout(root)
        grid.setContentsMargins(16, 12, 16, 8)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(12)
        self.setCentralWidget(root)

        # ---- cabeçalho
        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Tradutor de LIBRAS")
        title.setObjectName("Title")
        subtitle = QLabel("Reconhecimento do alfabeto manual pela webcam · texto e voz")
        subtitle.setObjectName("Subtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles)
        header.addStretch()
        self.btn_train = make_button("⚙  Configurar e Treinar Sinais", "accent",
                                     "Cadastrar gestos, treinar o modelo e ajustar o sistema")
        self.btn_train.clicked.connect(self.open_training)
        header.addWidget(self.btn_train)
        grid.addLayout(header, 0, 0, 1, 2)

        # ---- vídeo
        video_card = Card("Câmera")
        self.video = VideoView("Câmera desligada\n\nClique em “Iniciar câmera”")
        video_card.body.addWidget(self.video, 1)
        cam_row = QHBoxLayout()
        self.btn_camera = make_button("▶  Iniciar câmera", "success")
        self.btn_camera.clicked.connect(self.toggle_camera)
        self.lbl_fps = QLabel("")
        self.lbl_fps.setObjectName("Muted")
        cam_row.addWidget(self.btn_camera)
        cam_row.addStretch()
        cam_row.addWidget(self.lbl_fps)
        video_card.body.addLayout(cam_row)
        grid.addWidget(video_card, 1, 0)

        # ---- painel de reconhecimento
        side = QVBoxLayout()
        side.setSpacing(12)
        rec = Card("Reconhecimento")
        self.lbl_hand = QLabel()
        self._set_hand_indicator(False)
        rec.body.addWidget(self.lbl_hand)

        self.lbl_letter = QLabel("—")
        self.lbl_letter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        f = QFont(self.font())
        f.setPointSize(72)
        f.setBold(True)
        self.lbl_letter.setFont(f)
        self.lbl_letter.setMinimumHeight(130)
        self._letter_style(GRAY)
        rec.body.addWidget(self.lbl_letter)

        self.bar_conf = QProgressBar(maximum=100, format="Confiança: %p%")
        self.bar_conf.setValue(0)
        self.bar_stab = QProgressBar(maximum=100, format="Estabilidade: %p%")
        self.bar_stab.setValue(0)
        set_bar_color(self.bar_stab, "#3b82f6")
        rec.body.addWidget(self.bar_conf)
        rec.body.addWidget(self.bar_stab)
        self.lbl_top = QLabel("Candidatos: —")
        self.lbl_top.setObjectName("Muted")
        rec.body.addWidget(self.lbl_top)
        self.lbl_model = QLabel()
        self.lbl_model.setWordWrap(True)
        self.lbl_model.setObjectName("Muted")
        rec.body.addWidget(self.lbl_model)
        side.addWidget(rec)

        # ---- histórico
        hist = Card("Histórico")
        self.hist_tabs = QTabWidget()
        self.list_phrases = QListWidget()
        self.list_words = QListWidget()
        for lw in (self.list_phrases, self.list_words):
            lw.setToolTip("Duplo clique para copiar para o campo de texto")
            lw.itemDoubleClicked.connect(self._history_item_activated)
        self.hist_tabs.addTab(self.list_phrases, "Frases")
        self.hist_tabs.addTab(self.list_words, "Palavras")
        hist.body.addWidget(self.hist_tabs, 1)
        btn_clear_hist = make_button("Limpar histórico")
        btn_clear_hist.clicked.connect(self._clear_history)
        hist.body.addWidget(btn_clear_hist)
        side.addWidget(hist, 1)

        side_w = QWidget()
        side_w.setLayout(side)
        side_w.setFixedWidth(360)
        grid.addWidget(side_w, 1, 1, 2, 1)

        # ---- texto
        text_card = Card("Texto formado")
        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("As letras reconhecidas aparecem aqui. "
                                       "Você também pode digitar para corrigir o texto.")
        ef = QFont(self.font())
        ef.setPointSize(20)
        self.editor.setFont(ef)
        self.editor.setFixedHeight(110)
        self.editor.textChanged.connect(self._on_editor_changed)
        text_card.body.addWidget(self.editor)

        row = QHBoxLayout()
        self.btn_space = make_button("␣  Espaço", "", "Inserir espaço (F2)")
        self.btn_back = make_button("⌫  Apagar letra", "", "Apagar a última letra (F3)")
        self.btn_clear = make_button("🗑  Limpar texto", "danger",
                                     "Limpa o texto (o texto atual vai para o histórico)")
        self.btn_save = make_button("💾  Salvar no histórico")
        self.btn_speak = make_button("🔊  Reproduzir Áudio", "primary", "Ler o texto em voz alta (F5)")
        self.btn_stop_audio = make_button("■  Parar áudio", "", "Interromper a leitura (Esc)")
        self.btn_stop_audio.setEnabled(False)
        self.btn_space.clicked.connect(self.insert_space)
        self.btn_back.clicked.connect(self.backspace)
        self.btn_clear.clicked.connect(self.clear_text)
        self.btn_save.clicked.connect(self.save_phrase)
        self.btn_speak.clicked.connect(self.speak)
        self.btn_stop_audio.clicked.connect(self.stop_speech)
        for b in (self.btn_space, self.btn_back, self.btn_clear, self.btn_save):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(self.btn_speak)
        row.addWidget(self.btn_stop_audio)
        text_card.body.addLayout(row)
        grid.addWidget(text_card, 2, 0)

        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)

    def _build_shortcuts(self) -> None:
        for key, slot in (("F2", self.insert_space), ("F3", self.backspace),
                          ("F5", self.speak), ("Escape", self.stop_speech)):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

    # ============================================================== câmera
    @property
    def camera_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def toggle_camera(self) -> None:
        if self.camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        if self.camera_running:
            return
        self.btn_camera.setEnabled(False)
        self.btn_camera.setText("Abrindo câmera...")
        self.video.clear_image("Abrindo câmera e carregando o detector de mãos...")
        worker = VideoWorker(self.settings, self)
        worker.commit_enabled = not self._training_visible()
        worker.frame_ready.connect(self.hub.frame)
        worker.result_ready.connect(self.hub.result)
        worker.error.connect(self._on_worker_error)
        worker.started_ok.connect(self._on_camera_started)
        worker.finished.connect(self._on_worker_finished)
        self.worker = worker
        worker.start()

    def stop_camera(self) -> None:
        if self.worker is not None:
            self.btn_camera.setEnabled(False)
            self.worker.stop()

    def _on_camera_started(self, backend: str) -> None:
        self.btn_camera.setEnabled(True)
        self.btn_camera.setText("■  Parar câmera")
        self.btn_camera.setProperty("kind", "danger")
        self._repolish(self.btn_camera)
        self.hub.camera_running.emit(True)
        self.statusBar().showMessage(f"Câmera ligada (MediaPipe: {backend}). Faça os sinais em frente à câmera.")

    def _on_worker_finished(self) -> None:
        self.worker = None
        self.btn_camera.setEnabled(True)
        self.btn_camera.setText("▶  Iniciar câmera")
        self.btn_camera.setProperty("kind", "success")
        self._repolish(self.btn_camera)
        self.video.clear_image()
        self.lbl_fps.setText("")
        self._set_hand_indicator(False)
        self._show_prediction(FrameResult())
        self.hub.camera_running.emit(False)

    def _on_worker_error(self, message: str) -> None:
        log.error(message)
        self.statusBar().showMessage("Erro na câmera.")
        QMessageBox.critical(self, "Câmera", message)

    # ======================================================== reconhecimento
    def _on_result(self, res: FrameResult) -> None:
        self._set_hand_indicator(res.hand_detected, res.handedness)
        self._show_prediction(res)
        self.lbl_fps.setText(f"{res.fps:.0f} FPS")
        if res.committed:
            if res.committed == SPACE_TOKEN:
                self.insert_space()
            else:
                self.text.add_letter(res.committed)
                self._after_text_change()
                self._flash(res.committed)

    def _show_prediction(self, res: FrameResult) -> None:
        if not res.hand_detected or not res.model_ready or res.label is None:
            if not self._flash_timer.isActive():
                self.lbl_letter.setText("—")
                self._letter_style(GRAY)
            self.bar_conf.setValue(0)
            self.bar_stab.setValue(0)
            self.lbl_top.setText("Candidatos: —" if res.model_ready or not res.hand_detected
                                 else "Treine o modelo para reconhecer os sinais.")
            return

        conf = int(res.confidence * 100)
        threshold = float(self.settings["confidence_threshold"])
        if res.is_unknown:
            color, text = RED, "?"
        elif res.confidence >= threshold:
            color, text = GREEN, res.label
        else:
            color, text = AMBER, res.label
        if not self._flash_timer.isActive():
            self.lbl_letter.setText(text)
            self._letter_style(color)
        self.bar_conf.setValue(conf)
        set_bar_color(self.bar_conf, color)
        self.bar_stab.setValue(int(res.stable_progress * 100))
        tops = " · ".join(f"{l} {p * 100:.0f}%" for l, p in res.top)
        extra = "  (gesto desconhecido)" if res.is_unknown else ""
        self.lbl_top.setText(f"Candidatos: {tops}{extra}")

    def _set_hand_indicator(self, detected: bool, handedness: str | None = None) -> None:
        if detected:
            side = HAND_NAMES.get(handedness or "", "")
            self.lbl_hand.setText(f"<span style='color:{GREEN}; font-size:14pt'>●</span>"
                                  f"&nbsp; Mão detectada{(' — ' + side) if side else ''}")
        else:
            self.lbl_hand.setText(f"<span style='color:{RED}; font-size:14pt'>●</span>"
                                  "&nbsp; Nenhuma mão detectada")

    def _letter_style(self, color: str, background: str = "#0b1220") -> None:
        self.lbl_letter.setStyleSheet(
            f"color: {color}; background: {background}; border-radius: 12px;")

    def _flash(self, letter: str) -> None:
        """Destaque visual rápido quando uma letra é adicionada ao texto."""
        self.lbl_letter.setText(letter)
        self._letter_style("#ffffff", "#15803d")
        self._flash_timer.start()

    def _end_flash(self) -> None:
        self._letter_style(GRAY)

    def refresh_model_status(self) -> None:
        metrics = self.db.get_metrics()
        trained_at = self.settings_value("model_trained_at")
        acc = self.settings_value("model_overall_accuracy")
        if not metrics or not trained_at:
            self.lbl_model.setText(
                f"<span style='color:{AMBER}'>Nenhum modelo treinado.</span> "
                "Abra “Configurar e Treinar Sinais” e cadastre as letras.")
            return
        labels = ", ".join(sorted(metrics))
        acc_txt = f" · precisão estimada {acc * 100:.0f}%" if isinstance(acc, (int, float)) else ""
        self.lbl_model.setText(f"Modelo: {len(metrics)} sinais{acc_txt}<br>"
                               f"<span style='font-size:9pt'>{labels}</span>")

    def settings_value(self, key: str):
        return self.db.get_settings().get(key)

    # ================================================================ texto
    def insert_space(self) -> None:
        self.text.add_space()
        self._after_text_change()

    def backspace(self) -> None:
        self.text.backspace()
        self._after_text_change()

    def clear_text(self) -> None:
        old = self.text.clear()
        self._save_phrase_history(old)
        self._after_text_change()
        self._load_history()
        self.statusBar().showMessage("Texto limpo (o texto anterior está no histórico).", 4000)

    def save_phrase(self) -> None:
        if self.text.is_empty:
            self.statusBar().showMessage("Não há texto para salvar.", 3000)
            return
        if self._save_phrase_history(self.text.text):
            self._load_history()
            self.statusBar().showMessage("Frase salva no histórico.", 3000)
        else:
            self.statusBar().showMessage("Esta frase já está no histórico.", 3000)

    def _save_phrase_history(self, text: str) -> bool:
        """Grava a frase no histórico, sem repetir a última já gravada."""
        text = text.strip()
        if not text:
            return False
        last = self.db.get_history("frase", limit=1)
        if last and last[0]["text"] == text:
            return False
        self.db.add_history("frase", text)
        return True

    def _after_text_change(self) -> None:
        """Atualiza o campo de texto e grava as palavras concluídas."""
        self._updating_editor = True
        self.editor.setPlainText(self.text.text)
        cursor = self.editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.editor.setTextCursor(cursor)
        self._updating_editor = False

        new_words = self.text.completed_words[self._words_saved:]
        if new_words:
            for w in new_words:
                self.db.add_history("palavra", w)
                self.list_words.insertItem(0, QListWidgetItem(w))
            self._words_saved = len(self.text.completed_words)

    def _on_editor_changed(self) -> None:
        if not self._updating_editor:
            self.text.set_text(self.editor.toPlainText())

    # ============================================================== histórico
    def _load_history(self) -> None:
        self.list_phrases.clear()
        for h in self.db.get_history("frase"):
            item = QListWidgetItem(h["text"])
            item.setToolTip(h["created_at"])
            self.list_phrases.addItem(item)
        self.list_words.clear()
        for h in self.db.get_history("palavra"):
            item = QListWidgetItem(h["text"])
            item.setToolTip(h["created_at"])
            self.list_words.addItem(item)

    def _history_item_activated(self, item: QListWidgetItem) -> None:
        """Duplo clique: acrescenta o item do histórico ao texto atual."""
        current = self.text.text
        sep = "" if not current or current.endswith((" ", "\n")) else " "
        self.text.set_text(current + sep + item.text())
        self._after_text_change()

    def _clear_history(self) -> None:
        if QMessageBox.question(self, "Histórico", "Apagar todo o histórico de frases e palavras?") \
                == QMessageBox.StandardButton.Yes:
            self.db.clear_history()
            self._load_history()

    # ================================================================== voz
    def speak(self) -> None:
        text = self.text.text.strip()
        if not text:
            self.statusBar().showMessage("Não há texto para ler.", 3000)
            return
        if self.speech.speak(text):
            self.statusBar().showMessage("Reproduzindo áudio...")
            self.btn_stop_audio.setEnabled(True)
            self.btn_speak.setText("🔊  Reproduzir novamente")

    def stop_speech(self) -> None:
        if self.speech.is_speaking():
            self.speech.stop()
            self.statusBar().showMessage("Leitura interrompida.", 3000)

    def _poll_speech(self) -> None:
        for kind, msg in self.speech.poll_messages():
            if kind == "voice":
                self.statusBar().showMessage(f"Reproduzindo áudio (voz: {msg})...")
            elif kind in ("warn", "error"):
                self.statusBar().showMessage(msg, 8000)
                log.warning(msg)
        speaking = self.speech.is_speaking()
        self.btn_stop_audio.setEnabled(speaking)
        if not speaking and self.btn_speak.text() != "🔊  Reproduzir Áudio":
            self.btn_speak.setText("🔊  Reproduzir Áudio")

    # ======================================================= treino/ajustes
    def _training_visible(self) -> bool:
        return self.training_dialog is not None and self.training_dialog.isVisible()

    def open_training(self) -> None:
        from training_ui import TrainingDialog   # import tardio: abre a janela mais rápido

        if self.training_dialog is None:
            self.training_dialog = TrainingDialog(self)
            self.training_dialog.model_trained.connect(self._on_model_trained)
            self.training_dialog.settings_saved.connect(self.apply_settings)
            self.training_dialog.closed.connect(self._on_training_closed)
        if self.worker is not None:
            self.worker.commit_enabled = False      # não escrever letras enquanto treina
        self.training_dialog.show()
        self.training_dialog.raise_()
        self.training_dialog.activateWindow()
        self.start_camera()

    def _on_training_closed(self) -> None:
        if self.worker is not None:
            self.worker.commit_enabled = True

    def _on_model_trained(self) -> None:
        if self.worker is not None:
            self.worker.request_model_reload()
        self.refresh_model_status()

    def apply_settings(self, new_settings: dict) -> None:
        camera_changed = any(new_settings.get(k) != self.settings.get(k)
                             for k in ("camera_index", "frame_width", "frame_height", "max_hands",
                                       "min_detection_confidence", "min_tracking_confidence"))
        self.settings.update(new_settings)
        self.speech.configure(self.settings["tts_rate"], self.settings["tts_voice"])
        if self.worker is not None:
            self.worker.update_settings(self.settings)
            if camera_changed:
                self.worker.finished.connect(self.start_camera)   # reinicia com a nova câmera
                self.stop_camera()
        self.statusBar().showMessage("Configurações aplicadas.", 3000)

    # ================================================================ misc
    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt)
        if self.training_dialog is not None:
            self.training_dialog.close()
        if self.worker is not None:
            self.worker.stop()
        self.speech.stop()
        self._save_phrase_history(self.text.text)
        event.accept()
