"""
training_ui.py - Janela "Configurar e Treinar Sinais".

Abas:
  1. Capturar sinais  -> escolhe a letra, faz o gesto e o sistema grava várias amostras;
  2. Sinais cadastrados -> lista letras, nº de amostras, precisão, confusões;
                          ver/excluir amostras, excluir sinal, re-treinar;
  3. Ajustes          -> câmera, sensibilidade do reconhecimento, modelo e voz.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog,
                               QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QSpinBox,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from config import (ALPHABET, DEFAULT_SETTINGS, MIN_SAMPLES_PER_LABEL, MODEL_TYPES,
                    MOTION_LETTERS)
from speech import SpeechEngine
from training import SampleCollector, TrainingError, TrainingReport, train_model
from widgets import AMBER, GRAY, GREEN, RED, Card, HandSkeletonWidget, VideoView, make_button

log = logging.getLogger(__name__)
HAND_NAMES = {"Right": "direita", "Left": "esquerda", "": "?"}
BLUE_TXT = "#60a5fa"


# ---------------------------------------------------------------------------
# Threads auxiliares (não travar a interface)
# ---------------------------------------------------------------------------
class TrainingThread(QThread):
    progress = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, db, model_type: str, parent=None):
        super().__init__(parent)
        self.db = db
        self.model_type = model_type

    def run(self) -> None:
        try:
            report = train_model(self.db, self.model_type, progress=self.progress.emit)
            self.succeeded.emit(report)
        except TrainingError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # erro inesperado
            log.exception("Falha no treinamento")
            self.failed.emit(f"Erro inesperado no treinamento: {exc}")


class VoiceListThread(QThread):
    loaded = Signal(list)

    def run(self) -> None:
        self.loaded.emit(SpeechEngine.list_voices())


# ---------------------------------------------------------------------------
# Janela
# ---------------------------------------------------------------------------
class TrainingDialog(QDialog):
    model_trained = Signal()
    settings_saved = Signal(dict)
    closed = Signal()

    def __init__(self, main_window):
        super().__init__(main_window)
        self.main = main_window
        self.db = main_window.db
        self.collector = SampleCollector()
        self.train_thread: TrainingThread | None = None
        self.voice_thread: VoiceListThread | None = None
        self._voices_loaded = False

        self.setWindowTitle("Configurar e Treinar Sinais")
        self.resize(1150, 740)
        self.setModal(False)

        tabs = QTabWidget()
        tabs.addTab(self._build_capture_tab(), "📷  Capturar sinais")
        tabs.addTab(self._build_signals_tab(), "📋  Sinais cadastrados")
        tabs.addTab(self._build_settings_tab(), "🛠  Ajustes")
        tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs = tabs
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.addWidget(tabs)

        self._countdown_timer = QTimer(self, interval=1000, timeout=self._on_countdown)

        self.main.hub.frame.connect(self._on_frame)
        self.main.hub.result.connect(self._on_result)
        self.main.hub.camera_running.connect(self._on_camera_state)

        self.refresh_signals()
        self._load_settings_into_form()

    # ============================================================ aba 1
    def _build_capture_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setSpacing(12)

        left = Card("Câmera")
        self.video = VideoView("Câmera desligada")
        left.body.addWidget(self.video, 1)
        self.lbl_capture_hand = QLabel("")
        self.lbl_capture_hand.setObjectName("Muted")
        left.body.addWidget(self.lbl_capture_hand)
        lay.addWidget(left, 3)

        right = Card("Cadastrar gesto")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.cmb_label = QComboBox()
        self.cmb_label.setEditable(True)
        self.cmb_label.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.cmb_label.setToolTip("Escolha uma letra ou digite um novo sinal (ex.: uma palavra)")
        self.cmb_label.currentTextChanged.connect(self._on_label_changed)
        form.addRow("Letra / sinal:", self.cmb_label)

        self.lbl_existing = QLabel("")
        self.lbl_existing.setObjectName("Muted")
        form.addRow("", self.lbl_existing)

        self.spn_samples = QSpinBox(minimum=10, maximum=500, singleStep=10)
        form.addRow("Amostras por captura:", self.spn_samples)
        self.spn_countdown = QSpinBox(minimum=0, maximum=10, suffix=" s")
        form.addRow("Contagem regressiva:", self.spn_countdown)
        self.spn_interval = QSpinBox(minimum=1, maximum=10)
        self.spn_interval.setToolTip("Grava 1 amostra a cada N quadros (maior = amostras mais variadas)")
        form.addRow("Capturar 1 a cada:", self.spn_interval)
        self.chk_auto_train = QCheckBox("Treinar o modelo automaticamente após capturar/excluir")
        form.addRow("", self.chk_auto_train)
        right.body.addLayout(form)

        btns = QHBoxLayout()
        self.btn_capture = make_button("●  Iniciar captura", "success")
        self.btn_capture.clicked.connect(self.start_capture)
        self.btn_cancel_capture = make_button("Cancelar")
        self.btn_cancel_capture.setEnabled(False)
        self.btn_cancel_capture.clicked.connect(self.cancel_capture)
        btns.addWidget(self.btn_capture)
        btns.addWidget(self.btn_cancel_capture)
        right.body.addLayout(btns)

        self.bar_capture = QProgressBar(maximum=100, format="%v / %m amostras")
        right.body.addWidget(self.bar_capture)

        self.lbl_capture_status = QLabel("Selecione a letra e clique em “Iniciar captura”.")
        self.lbl_capture_status.setWordWrap(True)
        self.lbl_capture_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        f = QFont(self.font())
        f.setPointSize(13)
        f.setBold(True)
        self.lbl_capture_status.setFont(f)
        self.lbl_capture_status.setMinimumHeight(60)
        right.body.addWidget(self.lbl_capture_status)

        self.live_skeleton = HandSkeletonWidget()
        self.live_skeleton.setMinimumHeight(170)
        right.body.addWidget(self.live_skeleton, 1)

        tips = QLabel(
            "<b>Dicas para um bom reconhecimento</b><br>"
            "• Boa iluminação e a mão inteira visível.<br>"
            "• Durante a captura, mova levemente a mão: perto/longe, um pouco para os lados "
            "e girando poucos graus — isso ensina variações do mesmo sinal.<br>"
            "• Faça 2 ou 3 capturas por letra, em momentos diferentes. Se quiser usar as "
            "duas mãos, capture com a direita e com a esquerda.<br>"
            "• Letras com movimento (H, J, K, X, Z, Ç): repita o movimento durante toda a captura."
        )
        tips.setWordWrap(True)
        tips.setObjectName("Muted")
        right.body.addWidget(tips)
        lay.addWidget(right, 2)
        return w

    # ============================================================ aba 2
    def _build_signals_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setSpacing(12)

        left = Card("Sinais")
        self.lbl_overall = QLabel("")
        self.lbl_overall.setWordWrap(True)
        left.body.addWidget(self.lbl_overall)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Sinal", "Amostras", "Precisão", "Confunde com", "Última captura"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_signal_selected)
        left.body.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.btn_train_now = make_button("🧠  Treinar modelo agora", "primary")
        self.btn_train_now.clicked.connect(self.start_training)
        self.btn_more = make_button("➕  Capturar mais exemplos")
        self.btn_more.clicked.connect(self._capture_more)
        self.btn_del_label = make_button("🗑  Excluir sinal", "danger")
        self.btn_del_label.clicked.connect(self._delete_label)
        row.addWidget(self.btn_train_now)
        row.addWidget(self.btn_more)
        row.addStretch()
        row.addWidget(self.btn_del_label)
        left.body.addLayout(row)
        self.bar_training = QProgressBar(maximum=0)
        self.bar_training.setVisible(False)
        left.body.addWidget(self.bar_training)
        self.lbl_train_status = QLabel("")
        self.lbl_train_status.setWordWrap(True)
        self.lbl_train_status.setObjectName("Muted")
        left.body.addWidget(self.lbl_train_status)
        lay.addWidget(left, 3)

        right = Card("Amostras do sinal")
        self.lbl_samples_title = QLabel("Selecione um sinal na tabela")
        right.body.addWidget(self.lbl_samples_title)
        self.list_samples = QListWidget()
        self.list_samples.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_samples.currentItemChanged.connect(self._on_sample_selected)
        right.body.addWidget(self.list_samples, 1)
        self.sample_view = HandSkeletonWidget()
        self.sample_view.setMinimumHeight(220)
        right.body.addWidget(self.sample_view)
        self.btn_del_samples = make_button("Excluir amostras selecionadas", "danger")
        self.btn_del_samples.clicked.connect(self._delete_selected_samples)
        right.body.addWidget(self.btn_del_samples)
        lay.addWidget(right, 2)
        return w

    # ============================================================ aba 3
    def _build_settings_tab(self) -> QWidget:
        w = QWidget()
        outer = QHBoxLayout(w)
        outer.setSpacing(12)

        rec = Card("Reconhecimento")
        f1 = QFormLayout()
        self.spn_conf = QDoubleSpinBox(minimum=0.3, maximum=0.99, singleStep=0.05, decimals=2)
        self.spn_conf.setToolTip("Confiança mínima para aceitar uma letra")
        f1.addRow("Confiança mínima:", self.spn_conf)
        self.spn_margin = QDoubleSpinBox(minimum=0.0, maximum=0.9, singleStep=0.05, decimals=2)
        self.spn_margin.setToolTip("Diferença mínima entre a 1ª e a 2ª letra mais prováveis")
        f1.addRow("Margem entre candidatos:", self.spn_margin)
        self.spn_stab = QSpinBox(minimum=3, maximum=60)
        self.spn_stab.setToolTip("Quantos quadros precisam concordar para a letra ser adicionada")
        f1.addRow("Quadros de estabilidade:", self.spn_stab)
        self.spn_window = QSpinBox(minimum=3, maximum=90)
        f1.addRow("Janela de votação (quadros):", self.spn_window)
        self.spn_repeat = QDoubleSpinBox(minimum=0.0, maximum=10.0, singleStep=0.5, decimals=1,
                                         suffix=" s")
        self.spn_repeat.setToolTip("0 = para repetir a mesma letra (ex.: 'SS'), tire a mão da câmera.\n"
                                   "> 0 = segurar o gesto por este tempo repete a letra.")
        f1.addRow("Repetir letra segurando:", self.spn_repeat)
        self.spn_autospace = QDoubleSpinBox(minimum=0.0, maximum=10.0, singleStep=0.5, decimals=1,
                                            suffix=" s")
        self.spn_autospace.setToolTip("0 = desligado. Insere espaço após este tempo sem mão na câmera.")
        f1.addRow("Espaço automático sem mão:", self.spn_autospace)
        self.spn_unknown = QDoubleSpinBox(minimum=0.0, maximum=10.0, singleStep=0.25, decimals=2)
        self.spn_unknown.setToolTip("Rejeita gestos muito diferentes dos cadastrados.\n"
                                    "Menor = mais rígido · 0 = desligado")
        f1.addRow("Rejeição de desconhecidos:", self.spn_unknown)
        self.cmb_model = QComboBox()
        for key, name in MODEL_TYPES.items():
            self.cmb_model.addItem(name, key)
        f1.addRow("Classificador:", self.cmb_model)
        rec.body.addLayout(f1)
        rec.body.addStretch()
        outer.addWidget(rec)

        col = QVBoxLayout()
        cam = Card("Câmera")
        f2 = QFormLayout()
        self.spn_camera = QSpinBox(minimum=0, maximum=10)
        self.spn_camera.setToolTip("0 = câmera padrão. Use 1, 2... para câmeras externas.")
        f2.addRow("Índice da câmera:", self.spn_camera)
        self.cmb_res = QComboBox()
        for wv, hv in ((640, 480), (960, 540), (1280, 720)):
            self.cmb_res.addItem(f"{wv} x {hv}", (wv, hv))
        f2.addRow("Resolução:", self.cmb_res)
        self.spn_hands = QSpinBox(minimum=1, maximum=2)
        self.spn_hands.setToolTip("Mãos rastreadas ao mesmo tempo (a mais confiável é usada)")
        f2.addRow("Máximo de mãos:", self.spn_hands)
        self.spn_det = QDoubleSpinBox(minimum=0.1, maximum=0.95, singleStep=0.05, decimals=2)
        f2.addRow("Confiança de detecção:", self.spn_det)
        cam.body.addLayout(f2)
        col.addWidget(cam)

        voice = Card("Voz")
        f3 = QFormLayout()
        self.spn_rate = QSpinBox(minimum=80, maximum=300, singleStep=10, suffix=" pal/min")
        f3.addRow("Velocidade:", self.spn_rate)
        self.cmb_voice = QComboBox()
        self.cmb_voice.addItem("Automática (português do Brasil)", "")
        f3.addRow("Voz:", self.cmb_voice)
        voice.body.addLayout(f3)
        vrow = QHBoxLayout()
        self.btn_test_voice = make_button("🔊  Testar voz")
        self.btn_test_voice.clicked.connect(self._test_voice)
        vrow.addWidget(self.btn_test_voice)
        vrow.addStretch()
        voice.body.addLayout(vrow)
        col.addWidget(voice)
        col.addStretch()

        brow = QHBoxLayout()
        btn_defaults = make_button("Restaurar padrões")
        btn_defaults.clicked.connect(self._restore_defaults)
        btn_save = make_button("Salvar ajustes", "primary")
        btn_save.clicked.connect(self._save_settings)
        brow.addStretch()
        brow.addWidget(btn_defaults)
        brow.addWidget(btn_save)
        col.addLayout(brow)

        col_w = QWidget()
        col_w.setLayout(col)
        outer.addWidget(col_w)
        return w

    # ============================================================ câmera
    def _on_frame(self, image: QImage) -> None:
        if self.isVisible() and self.tabs.currentIndex() == 0:
            self.video.set_image(image)

    def _on_camera_state(self, running: bool) -> None:
        if not running:
            self.video.clear_image("Câmera desligada.\nLigue a câmera na janela principal.")
            if self.collector.state in ("countdown", "capturing"):
                self.cancel_capture()

    def _on_result(self, res) -> None:
        if not self.isVisible():
            return
        if res.hand_detected:
            side = HAND_NAMES.get(res.handedness or "", "")
            self.lbl_capture_hand.setText(f"<span style='color:{GREEN}'>●</span> Mão {side} detectada")
            self.live_skeleton.set_landmarks(res.norm_landmarks, "Formato que será gravado")
        else:
            self.lbl_capture_hand.setText(f"<span style='color:{RED}'>●</span> Nenhuma mão detectada")
            self.live_skeleton.set_landmarks(None)

        if self.collector.state == "capturing":
            if not res.hand_detected:
                self._capture_status("Mão não detectada — posicione a mão em frente à câmera", AMBER)
                return
            finished = self.collector.feed(res.norm_landmarks, res.motion, res.handedness)
            n = len(self.collector.samples)
            self.bar_capture.setValue(n)
            self._capture_status(f"Capturando “{self.collector.label}”...  {n}/{self.collector.target}",
                                 GREEN)
            if finished:
                self._finish_capture()

    # ============================================================ captura
    def start_capture(self) -> None:
        label = self.cmb_label.currentText().strip().upper()
        if not label:
            QMessageBox.warning(self, "Captura", "Escolha a letra (ou sinal) que será cadastrada.")
            return
        if not self.main.camera_running:
            self.main.start_camera()
        self.collector.start(label, self.spn_samples.value(), self.spn_interval.value(),
                             self.spn_countdown.value())
        self.bar_capture.setMaximum(self.collector.target)
        self.bar_capture.setValue(0)
        self.btn_capture.setEnabled(False)
        self.btn_cancel_capture.setEnabled(True)
        self.cmb_label.setEnabled(False)
        if self.collector.state == "countdown":
            self._capture_status(f"Prepare o sinal “{label}”...  {self.collector.countdown}", BLUE_TXT)
            self._countdown_timer.start()

    def _on_countdown(self) -> None:
        self.collector.tick_countdown()
        if self.collector.state == "countdown":
            self._capture_status(f"Prepare o sinal “{self.collector.label}”...  "
                                 f"{self.collector.countdown}", BLUE_TXT)
        else:
            self._countdown_timer.stop()
            self._capture_status("Capturando... mantenha o sinal e varie levemente a posição", GREEN)

    def cancel_capture(self) -> None:
        self._countdown_timer.stop()
        self.collector.cancel()
        self._reset_capture_controls()
        self._capture_status("Captura cancelada.", GRAY)

    def _finish_capture(self) -> None:
        label = self.collector.label
        try:
            n = self.collector.save(self.db)
        except Exception as exc:
            log.exception("Erro ao salvar amostras")
            QMessageBox.critical(self, "Captura", f"Erro ao salvar as amostras: {exc}")
            self._reset_capture_controls()
            return
        self._reset_capture_controls()
        self._capture_status(f"✔ {n} amostras de “{label}” salvas!", GREEN)
        self.refresh_signals()
        if self.chk_auto_train.isChecked():
            self.start_training(silent=True)
        else:
            self._mark_model_outdated()

    def _reset_capture_controls(self) -> None:
        self.btn_capture.setEnabled(True)
        self.btn_cancel_capture.setEnabled(False)
        self.cmb_label.setEnabled(True)
        self._update_existing_label()

    def _capture_status(self, text: str, color: str) -> None:
        self.lbl_capture_status.setText(text)
        self.lbl_capture_status.setStyleSheet(f"color: {color};")

    def _on_label_changed(self, _text: str) -> None:
        self._update_existing_label()

    def _update_existing_label(self) -> None:
        label = self.cmb_label.currentText().strip().upper()
        counts = self.db.count_by_label()
        n = counts.get(label, {}).get("count", 0)
        hint = "  ·  letra com movimento: faça o movimento durante a captura" \
            if label in MOTION_LETTERS else ""
        self.lbl_existing.setText(f"Já cadastradas: {n} amostras{hint}")

    # ============================================================ sinais
    def refresh_signals(self) -> None:
        counts = self.db.count_by_label()
        metrics = self.db.get_metrics()
        labels = list(ALPHABET) + sorted(l for l in counts if l not in ALPHABET)

        # combo de letras (mantém o texto atual)
        current = self.cmb_label.currentText()
        self.cmb_label.blockSignals(True)
        self.cmb_label.clear()
        self.cmb_label.addItems(labels)
        self.cmb_label.setCurrentText(current or labels[0])
        self.cmb_label.blockSignals(False)
        self._update_existing_label()

        selected = self._selected_label()
        self.table.setRowCount(len(labels))
        for row, label in enumerate(labels):
            c = counts.get(label, {})
            m = metrics.get(label, {})
            n = c.get("count", 0)
            acc = m.get("accuracy")
            items = [
                QTableWidgetItem(label),
                QTableWidgetItem(str(n)),
                QTableWidgetItem("—" if acc is None else f"{acc * 100:.0f}%"),
                QTableWidgetItem(m.get("confused_with") or ""),
                QTableWidgetItem(c.get("last") or "não cadastrado"),
            ]
            items[0].setFont(QFont(self.font().family(), 12, QFont.Weight.Bold))
            if n == 0:
                for it in items:
                    it.setForeground(QColor(GRAY))
            elif n < MIN_SAMPLES_PER_LABEL:
                items[1].setForeground(QColor(AMBER))
                items[1].setToolTip(f"Mínimo de {MIN_SAMPLES_PER_LABEL} amostras para treinar")
            if acc is not None:
                items[2].setForeground(QColor(GREEN if acc >= 0.9 else AMBER if acc >= 0.75 else RED))
            for col, it in enumerate(items):
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter if col < 3
                                    else Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                self.table.setItem(row, col, it)
            if label == selected:
                self.table.selectRow(row)

        total = sum(c["count"] for c in counts.values())
        settings = self.db.get_settings()
        trained = settings.get("model_trained_at")
        acc = settings.get("model_overall_accuracy")
        txt = f"<b>{len(counts)}</b> sinais cadastrados · <b>{total}</b> amostras"
        if trained and metrics:
            txt += f"<br>Modelo treinado em {trained.replace('T', ' ')}"
            if isinstance(acc, (int, float)):
                txt += f" · precisão geral estimada <b>{acc * 100:.1f}%</b>"
        else:
            txt += f"<br><span style='color:{AMBER}'>Modelo ainda não treinado.</span>"
        self.lbl_overall.setText(txt)

    def _selected_label(self) -> str | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        item = self.table.item(rows[0].row(), 0)
        return item.text() if item else None

    def _on_signal_selected(self) -> None:
        label = self._selected_label()
        self.list_samples.clear()
        self.sample_view.set_landmarks(None)
        if not label:
            self.lbl_samples_title.setText("Selecione um sinal na tabela")
            return
        metas = self.db.list_samples_meta(label)
        self.lbl_samples_title.setText(f"<b>{label}</b> — {len(metas)} amostras")
        for m in metas:
            hand = HAND_NAMES.get(m["handedness"] or "", "?")
            item = QListWidgetItem(f"#{m['id']}  ·  mão {hand}  ·  {m['created_at']}")
            item.setData(Qt.ItemDataRole.UserRole, m["id"])
            self.list_samples.addItem(item)
        if metas:
            self.list_samples.setCurrentRow(0)

    def _on_sample_selected(self, item: QListWidgetItem | None, _prev=None) -> None:
        if item is None:
            self.sample_view.set_landmarks(None)
            return
        sample = self.db.get_sample(item.data(Qt.ItemDataRole.UserRole))
        if sample:
            self.sample_view.set_landmarks(sample["landmarks"],
                                           f"{sample['label']} · amostra #{sample['id']}")

    def _delete_selected_samples(self) -> None:
        ids = [it.data(Qt.ItemDataRole.UserRole) for it in self.list_samples.selectedItems()]
        if not ids:
            QMessageBox.information(self, "Excluir", "Selecione uma ou mais amostras na lista "
                                    "(Ctrl/Shift + clique para selecionar várias).")
            return
        if QMessageBox.question(self, "Excluir", f"Excluir {len(ids)} amostra(s)?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.db.delete_samples(ids)
        self._after_data_change()

    def _delete_label(self) -> None:
        label = self._selected_label()
        if not label:
            QMessageBox.information(self, "Excluir", "Selecione um sinal na tabela.")
            return
        n = self.db.count_by_label().get(label, {}).get("count", 0)
        if n == 0:
            return
        if QMessageBox.question(self, "Excluir sinal",
                                f"Excluir o sinal “{label}” e todas as suas {n} amostras?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.db.delete_label(label)
        self._after_data_change()

    def _after_data_change(self) -> None:
        self.refresh_signals()
        self._on_signal_selected()
        if self.chk_auto_train.isChecked():
            self.start_training(silent=True)
        else:
            self._mark_model_outdated()

    def _capture_more(self) -> None:
        label = self._selected_label()
        if label:
            self.cmb_label.setCurrentText(label)
        self.tabs.setCurrentIndex(0)

    def _mark_model_outdated(self) -> None:
        self.lbl_train_status.setText(
            f"<span style='color:{AMBER}'>Os sinais mudaram. Clique em “Treinar modelo agora” "
            "para atualizar o reconhecimento.</span>")

    # ============================================================ treino
    def start_training(self, silent: bool = False) -> None:
        if self.train_thread is not None and self.train_thread.isRunning():
            return
        self._silent_training = silent
        self.btn_train_now.setEnabled(False)
        self.bar_training.setVisible(True)
        self.lbl_train_status.setText("Treinando...")
        model_type = self.db.get_settings().get("model_type", "random_forest")
        self.train_thread = TrainingThread(self.db, model_type, self)
        self.train_thread.progress.connect(self.lbl_train_status.setText)
        self.train_thread.succeeded.connect(self._on_training_done)
        self.train_thread.failed.connect(self._on_training_failed)
        self.train_thread.finished.connect(self._on_training_finished)
        self.train_thread.start()

    def _on_training_done(self, report: TrainingReport) -> None:
        self.lbl_train_status.setText(report.summary().replace("\n", "<br>"))
        self.refresh_signals()
        self.model_trained.emit()
        if not self._silent_training:
            QMessageBox.information(self, "Treinamento concluído", report.summary())
        else:
            self._capture_status(self.lbl_capture_status.text() + "  Modelo atualizado.", GREEN)

    def _on_training_failed(self, message: str) -> None:
        self.lbl_train_status.setText(f"<span style='color:{AMBER}'>{message}</span>")
        if not self._silent_training:
            QMessageBox.warning(self, "Treinamento", message)

    def _on_training_finished(self) -> None:
        self.btn_train_now.setEnabled(True)
        self.bar_training.setVisible(False)

    # ============================================================ ajustes
    def _load_settings_into_form(self, s: dict | None = None) -> None:
        s = s or self.db.get_settings()
        self.spn_samples.setValue(int(s["samples_per_capture"]))
        self.spn_countdown.setValue(int(s["countdown_seconds"]))
        self.spn_interval.setValue(int(s["capture_interval"]))
        self.chk_auto_train.setChecked(bool(s["auto_train"]))
        self.spn_conf.setValue(float(s["confidence_threshold"]))
        self.spn_margin.setValue(float(s["min_margin"]))
        self.spn_stab.setValue(int(s["stability_frames"]))
        self.spn_window.setValue(int(s["vote_window"]))
        self.spn_repeat.setValue(float(s["repeat_delay"]))
        self.spn_autospace.setValue(float(s["auto_space_seconds"]))
        self.spn_unknown.setValue(float(s["unknown_factor"]))
        idx = self.cmb_model.findData(s["model_type"])
        self.cmb_model.setCurrentIndex(max(idx, 0))
        self.spn_camera.setValue(int(s["camera_index"]))
        idx = self.cmb_res.findData((int(s["frame_width"]), int(s["frame_height"])))
        self.cmb_res.setCurrentIndex(max(idx, 0))
        self.spn_hands.setValue(int(s["max_hands"]))
        self.spn_det.setValue(float(s["min_detection_confidence"]))
        self.spn_rate.setValue(int(s["tts_rate"]))
        self._select_voice(s.get("tts_voice", ""))

    def _collect_settings(self) -> dict:
        wv, hv = self.cmb_res.currentData()
        return {
            "samples_per_capture": self.spn_samples.value(),
            "countdown_seconds": self.spn_countdown.value(),
            "capture_interval": self.spn_interval.value(),
            "auto_train": self.chk_auto_train.isChecked(),
            "confidence_threshold": round(self.spn_conf.value(), 2),
            "min_margin": round(self.spn_margin.value(), 2),
            "stability_frames": self.spn_stab.value(),
            "vote_window": max(self.spn_window.value(), self.spn_stab.value()),
            "repeat_delay": round(self.spn_repeat.value(), 1),
            "auto_space_seconds": round(self.spn_autospace.value(), 1),
            "unknown_factor": round(self.spn_unknown.value(), 2),
            "model_type": self.cmb_model.currentData(),
            "camera_index": self.spn_camera.value(),
            "frame_width": wv,
            "frame_height": hv,
            "max_hands": self.spn_hands.value(),
            "min_detection_confidence": round(self.spn_det.value(), 2),
            "tts_rate": self.spn_rate.value(),
            "tts_voice": self.cmb_voice.currentData() or "",
        }

    def _save_settings(self) -> None:
        old_model = self.db.get_settings().get("model_type")
        values = self._collect_settings()
        self.db.save_settings(values)
        self.settings_saved.emit(values)
        msg = "Ajustes salvos e aplicados."
        if values["model_type"] != old_model:
            msg += "\nO classificador mudou: o modelo será re-treinado."
            self.start_training(silent=True)
        QMessageBox.information(self, "Ajustes", msg)

    def _restore_defaults(self) -> None:
        keep_voice = {"tts_voice": self.cmb_voice.currentData() or ""}
        self._load_settings_into_form({**DEFAULT_SETTINGS, **keep_voice})

    # ------------------------------------------------------------ voz
    def _on_tab_changed(self, index: int) -> None:
        if index == 2 and not self._voices_loaded and self.voice_thread is None:
            self.cmb_voice.setEnabled(False)
            self.cmb_voice.setItemText(0, "Carregando vozes instaladas...")
            self.voice_thread = VoiceListThread(self)
            self.voice_thread.loaded.connect(self._on_voices_loaded)
            self.voice_thread.start()
        if index == 1:
            self.refresh_signals()

    def _on_voices_loaded(self, voices: list) -> None:
        current = self.db.get_settings().get("tts_voice", "")
        self.cmb_voice.setItemText(0, "Automática (português do Brasil)")
        for vid, name in voices:
            self.cmb_voice.addItem(name, vid)
        self._select_voice(current)
        self.cmb_voice.setEnabled(True)
        self._voices_loaded = True
        self.voice_thread = None

    def _select_voice(self, voice_id: str) -> None:
        idx = self.cmb_voice.findData(voice_id)
        self.cmb_voice.setCurrentIndex(max(idx, 0))

    def _test_voice(self) -> None:
        self.main.speech.configure(self.spn_rate.value(), self.cmb_voice.currentData() or "")
        self.main.speech.speak("Olá! Este é o tradutor de Libras.")

    # ============================================================ janela
    def showEvent(self, event) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        self.refresh_signals()

    def hideEvent(self, event) -> None:  # noqa: N802 (Qt)
        """Chamado ao fechar (X, Esc ou close()). Minimizar não conta (evento espontâneo)."""
        super().hideEvent(event)
        if event.spontaneous():
            return
        if self.collector.state in ("countdown", "capturing"):
            self.cancel_capture()
        # volta a voz para o que está salvo (o botão "Testar voz" pode ter mudado)
        s = self.db.get_settings()
        self.main.speech.configure(s["tts_rate"], s["tts_voice"])
        self.closed.emit()
