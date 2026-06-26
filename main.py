import sys
import time
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from canvas import Canvas
from img_segment import segment_chars
from preprocess import CropPreviewWindow
from selectmodel import ModelsResultPanel
from inference_snn import load_model as snn_load, predict as snn_predict
from inference_dnn import load_model as dnn_load, predict as dnn_predict


class InferenceWorker(QThread):
    snn_done = pyqtSignal(str, float, float, float)  # word, ms, energy, avg_conf
    dnn_done = pyqtSignal(str, float, float, float)
    all_done = pyqtSignal()

    def __init__(self, snn_net, dnn_net, tensors: list):
        super().__init__()
        self._snn_net = snn_net
        self._dnn_net = dnn_net
        self._tensors = tensors

    def run(self):
        # SNN
        t0 = time.perf_counter()
        word, total_energy = "", 0.0
        top1_confs = []
        for t in self._tensors:
            idx, lbl, conf, e = snn_predict(self._snn_net, t)
            word         += lbl
            total_energy += e
            top1_confs.append(conf[idx])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        avg_conf   = sum(top1_confs) / len(top1_confs) if top1_confs else 0.0
        self.snn_done.emit(word, elapsed_ms, total_energy, avg_conf)

        # DNN
        t0 = time.perf_counter()
        word, total_energy = "", 0.0
        top1_confs = []
        for t in self._tensors:
            idx, lbl, conf, e = dnn_predict(self._dnn_net, t)
            word         += lbl
            total_energy += e
            top1_confs.append(conf[idx])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        avg_conf   = sum(top1_confs) / len(top1_confs) if top1_confs else 0.0
        self.dnn_done.emit(word, elapsed_ms, total_energy, avg_conf)

        self.all_done.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SNN Drawing Board")
        self.setStyleSheet("background-color: #f0f0f0;")

        self._snn_net     = None
        self._dnn_net     = None
        self._worker      = None
        self._crop_window = CropPreviewWindow()

        self.canvas = Canvas(1000, 1000)
        self.canvas.changed.connect(self._on_canvas_changed)

        self.models_panel = ModelsResultPanel()

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setFixedHeight(40)
        self.btn_clear.setStyleSheet(self._btn_style("#e74c3c", "#BD0E00", "#c0392b"))
        self.btn_clear.clicked.connect(self._on_clear)

        self.btn_submit = QPushButton("Submit")
        self.btn_submit.setFixedHeight(40)
        self.btn_submit.setStyleSheet(self._btn_style("#2768F5", "#1a52cc", "#1440a0"))
        self.btn_submit.clicked.connect(self._on_submit)

        self.status_label = QLabel("วาดตัวอักษรที่ต้องการ")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14px; color: #333;")

        canvas_frame = QWidget()
        canvas_frame.setStyleSheet("background: white; border: 2px solid #ccc; border-radius: 4px;")
        QVBoxLayout(canvas_frame).addWidget(self.canvas)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addWidget(self.btn_clear)
        btn_row.addWidget(self.btn_submit)

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.status_label)
        left.addWidget(canvas_frame, alignment=Qt.AlignCenter)
        left.addStretch()

        right = QVBoxLayout()
        right.setSpacing(12)
        right.addLayout(btn_row)
        right.addWidget(self.models_panel)
        right.addStretch()

        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)
        main_layout.addLayout(left, stretch=2)
        main_layout.addLayout(right, stretch=1)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)
        self.adjustSize()

    def _on_clear(self):
        self.canvas.clear()
        self.models_panel.clear()
        self.status_label.setText("วาดตัวอักษรที่ต้องการ")
        if self._crop_window.isVisible():
            self._crop_window.hide()

    def _on_submit(self):
        if self._worker and self._worker.isRunning():
            return

        pil     = self.canvas.to_pil()
        bgr     = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        tensors = segment_chars(bgr)

        if not tensors:
            self.status_label.setText("ไม่พบตัวอักษร")
            return

        self._crop_window.show_crops(tensors)

        if self._snn_net is None:
            self.status_label.setText("กำลังโหลดโมเดล...")
            self._snn_net = snn_load("snn_vgg_20_07.pth")
        if self._dnn_net is None:
            self._dnn_net = dnn_load("EMNIST_DNN.pth")

        self.btn_submit.setEnabled(False)
        self.status_label.setText(f"กำลังประมวลผล {len(tensors)} ตัวอักษร...")

        self._worker = InferenceWorker(self._snn_net, self._dnn_net, tensors)
        self._worker.snn_done.connect(self.models_panel.update_snn)
        self._worker.dnn_done.connect(self.models_panel.update_dnn)
        self._worker.all_done.connect(self._on_inference_done)
        self._worker.start()

    def _on_inference_done(self):
        self.btn_submit.setEnabled(True)
        self.status_label.setText("ส่งผลเรียบร้อย")

    def _on_canvas_changed(self):
        tensor      = self.canvas.to_tensor()
        dark_pixels = int((tensor > 0.5).sum())
        if dark_pixels > 50:
            self.status_label.setText(f"วาดแล้ว ({dark_pixels} pixels)")

    @staticmethod
    def _btn_style(bg: str, hover: str, pressed: str) -> str:
        return f"""
            QPushButton {{
                background-color: {bg};
                color: white;
                font-size: 14px;
                font-weight: bold;
                border-radius: 6px;
                padding: 0 24px;
            }}
            QPushButton:hover {{ background-color: {hover}; }}
            QPushButton:pressed {{ background-color: {pressed}; }}
        """


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
