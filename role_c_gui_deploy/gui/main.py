import sys
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton,
                             QLabel, QVBoxLayout, QWidget, QFileDialog)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from detector import HelmetDetector

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("安全帽检测系统")
        self.resize(800, 600)

        self.detector = HelmetDetector()

        self.btn = QPushButton("选择图片并检测")
        self.btn.clicked.connect(self.open_image)

        self.image_label = QLabel("请选择一张图片")
        self.image_label.setAlignment(Qt.AlignCenter)

        self.result_label = QLabel("结果将显示在这里")

        layout = QVBoxLayout()
        layout.addWidget(self.btn)
        layout.addWidget(self.image_label)
        layout.addWidget(self.result_label)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片 (*.jpg *.png *.jpeg)")
        if not path:
            return

        annotated, helmet, no_helmet = self.detector.detect(path)

        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qt_img = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(qt_img).scaled(
            700, 450, Qt.KeepAspectRatio))

        self.result_label.setText(
            f"已佩戴安全帽: {helmet} 人    未佩戴: {no_helmet} 人")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())