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


def _fmt_energy(j: float) -> str:
    abs_j = abs(j)
    if abs_j == 0:
        return "0 J"
    if abs_j < 1e-9:
        return f"{j * 1e12:.1f} pJ"
    if abs_j < 1e-6:
        return f"{j * 1e9:.2f} nJ"
    if abs_j < 1e-3:
        return f"{j * 1e6:.2f} µJ"
    return f"{j:.2e} J"


from preprocess import PreprocessPanel
from selectmodel import ModelsResultPanel
from inference_snn import load_model as snn_load, predict as snn_predict
import inference_dnn as dnn_inf


class InferenceWorker(QThread):
    snn_done = pyqtSignal(str, float, float)
    dnn_done = pyqtSignal(str, float, float)
    all_done = pyqtSignal()

    def __init__(self, snn_net, dnn_net, tensor):
        super().__init__()
        self._snn_net = snn_net
        self._dnn_net = dnn_net
        self._tensor  = tensor

    def run(self):
        t0 = time.perf_counter()
        _, label, _, energy = snn_predict(self._snn_net, self._tensor)
        self.snn_done.emit(label, (time.perf_counter() - t0) * 1000, energy)

        t0 = time.perf_counter()
        _, label, _, energy = dnn_inf.predict(self._dnn_net, self._tensor)
        self.dnn_done.emit(label, (time.perf_counter() - t0) * 1000, energy)

        self.all_done.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SNN Drawing Board")
        self.setStyleSheet("background-color: #f0f0f0;")

        self._snn_net = None
        self._dnn_net = None
        self._worker  = None

        self.canvas = Canvas(600, 600)
        self.canvas.changed.connect(self._on_canvas_changed)

        self.preprocess_panel = PreprocessPanel()
        self.models_panel     = ModelsResultPanel()

        self.btn_clear = QPushButton("Clear")
        self.btn_clear.setFixedHeight(40)
        self.btn_clear.setStyleSheet(self._btn_style("#e74c3c", "#BD0E00", "#c0392b"))
        self.btn_clear.clicked.connect(self._on_clear)

        self.btn_debug = QPushButton("Debug")
        self.btn_debug.setFixedHeight(40)
        self.btn_debug.setStyleSheet(self._btn_style("#7d3c98", "#5b2c6f", "#4a235a"))
        self.btn_debug.clicked.connect(self._on_debug)

        self.btn_submit = QPushButton("Submit")
        self.btn_submit.setFixedHeight(40)
        self.btn_submit.setStyleSheet(self._btn_style("#2768F5", "#1a52cc", "#1440a0"))
        self.btn_submit.clicked.connect(self._on_submit)

        self.status_label = QLabel("วาดเลขหรือรูปที่ต้องการ")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14px; color: #333;")

        _word_style = """
            font-size: 28px; font-weight: bold; color: white;
            border-radius: 8px; padding: 6px 16px;
        """
        self.word_snn = QLabel("SNN  —")
        self.word_snn.setAlignment(Qt.AlignCenter)
        self.word_snn.setStyleSheet(_word_style + "background: #154360;")

        self.word_dnn = QLabel("DNN  —")
        self.word_dnn.setAlignment(Qt.AlignCenter)
        self.word_dnn.setStyleSheet(_word_style + "background: #1a1a2e;")

        canvas_frame = QWidget()
        canvas_frame.setStyleSheet("background: white; border: 2px solid #ccc; border-radius: 4px;")
        QVBoxLayout(canvas_frame).addWidget(self.canvas)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(self.btn_clear)
        btn_row.addWidget(self.btn_debug)
        btn_row.addWidget(self.btn_submit)
        btn_row.addStretch()

        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(self.status_label)
        left.addWidget(canvas_frame, alignment=Qt.AlignCenter)
        left.addWidget(self.word_snn)
        left.addWidget(self.word_dnn)
        left.addLayout(btn_row)

        right = QVBoxLayout()
        right.setSpacing(12)
        right.addWidget(self.preprocess_panel)
        right.addWidget(self.models_panel)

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
        self.preprocess_panel.clear()
        self.models_panel.clear()
        self.word_snn.setText("SNN  —")
        self.word_dnn.setText("DNN  —")
        self.status_label.setText("วาดเลขหรือรูปที่ต้องการ")

    def _on_debug(self):
        pil = self.canvas.to_pil()
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

        tensors = segment_chars(bgr)

        if not tensors:
            self.word_snn.setText("SNN  —")
            self.word_dnn.setText("DNN  —")
            return

        if self._snn_net is None:
            self._snn_net = snn_load("thai-SNN.pth")
        if self._dnn_net is None:
            self._dnn_net = dnn_inf.load_model("DNN.pth")

        self.preprocess_panel.update_crops(tensors)

        t0 = time.perf_counter()
        snn_word, snn_energy = "", 0.0
        for t in tensors:
            _, lbl, _, e = snn_predict(self._snn_net, t)
            snn_word += lbl;  snn_energy += e
        snn_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        dnn_word, dnn_energy = "", 0.0
        for t in tensors:
            _, lbl, _, e = dnn_inf.predict(self._dnn_net, t)
            dnn_word += lbl;  dnn_energy += e
        dnn_ms = (time.perf_counter() - t0) * 1000

        self.word_snn.setText(f"SNN  {snn_word}    {snn_ms:.1f} ms   {_fmt_energy(snn_energy)}")
        self.word_dnn.setText(f"DNN  {dnn_word}    {dnn_ms:.1f} ms   {_fmt_energy(dnn_energy)}")
        self.status_label.setText(f"Debug: พบ {len(tensors)} ตัวอักษร")

    def _on_submit(self):
        if self._worker and self._worker.isRunning():
            return

        tensor = self.canvas.to_tensor()
        self.preprocess_panel.update_image(tensor)

        if self._snn_net is None:
            self._snn_net = snn_load("thai-SNN.pth")
        if self._dnn_net is None:
            self._dnn_net = dnn_inf.load_model("DNN.pth")

        self.btn_submit.setEnabled(False)
        self.status_label.setText("กำลังประมวลผล...")

        self._worker = InferenceWorker(self._snn_net, self._dnn_net, tensor)
        self._worker.snn_done.connect(self.models_panel.update_snn)
        self._worker.dnn_done.connect(self.models_panel.update_dnn)
        self._worker.all_done.connect(self._on_inference_done)
        self._worker.start()

    def _on_inference_done(self):
        self.btn_submit.setEnabled(True)
        self.status_label.setText("ส่งผลเรียบร้อย")

    def _on_canvas_changed(self):
        tensor = self.canvas.to_tensor()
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
