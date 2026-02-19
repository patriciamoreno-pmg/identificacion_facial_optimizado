# App 1: Registro / Entrenamiento de Rostros Profesional
# Plataforma: Windows
# Tecnologías: PySide6 + YOLOv8 + QSS Moderno

import sys
import os
import cv2
import json
import numpy as np
import torch
from datetime import datetime

from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, 
    QHBoxLayout, QLineEdit, QMessageBox, QFrame, QGraphicsDropShadowEffect
)
from PySide6.QtCore import QTimer, Qt, QPropertyAnimation, QEasingCurve
from PySide6.QtGui import QImage, QPixmap, QFont, QColor

from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

# ================= CONFIGURACIÓN =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data/personas")
INDEX_FILE = os.path.join(BASE_DIR, "data/index.json")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n-face.pt")

CAM_WIDTH = 1280
CAM_HEIGHT = 720
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

os.makedirs(DATA_DIR, exist_ok=True)

# ================= ESTILOS (QSS) =================
STYLE_SHEET = """
QWidget {
    background-color: #0F1216;
    color: #E0E0E0;
    font-family: 'Segoe UI', sans-serif;
}

QFrame#MainContainer {
    background-color: #161B22;
    border-radius: 20px;
    border: 1px solid #30363D;
}

QLabel#Title {
    font-size: 28px;
    font-weight: bold;
    color: #58A6FF;
    margin: 15px;
}

QLineEdit {
    background-color: #0D1117;
    border: 2px solid #30363D;
    border-radius: 10px;
    padding: 12px;
    font-size: 16px;
    color: white;
}

QLineEdit:focus {
    border: 2px solid #58A6FF;
}

QPushButton {
    background-color: #238636;
    border: none;
    border-radius: 10px;
    padding: 15px;
    font-size: 16px;
    font-weight: bold;
    color: white;
}

QPushButton:hover {
    background-color: #2EA043;
}

QPushButton:pressed {
    background-color: #238636;
}

QLabel#VideoFeed {
    background-color: #000;
    border-radius: 15px;
    border: 2px solid #30363D;
}
"""

class AppRegistro(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Registro Biométrico - Alta de Usuarios")
        self.resize(850, 750)
        self.setStyleSheet(STYLE_SHEET)
        
        # Cargar Modelos una vez
        print("Cargando modelos de IA...")
        self.yolo = YOLO(MODEL_PATH)
        self.facenet = InceptionResnetV1(pretrained='vggface2').eval()
        
        self.init_ui()
        
        # Cámara
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        
        self.current_frame = None

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setAlignment(Qt.AlignCenter)
        
        container = QFrame()
        container.setObjectName("MainContainer")
        container.setFixedSize(750, 700)
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(30, 30, 30, 30)
        
        title = QLabel("NUEVO REGISTRO FACIAL")
        title.setObjectName("Title")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Visor de Video
        self.video_label = QLabel()
        self.video_label.setObjectName("VideoFeed")
        self.video_label.setFixedSize(DISPLAY_WIDTH, DISPLAY_HEIGHT)
        self.video_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.video_label, alignment=Qt.AlignCenter)
        
        layout.addSpacing(20)
        
        # Input Nombre
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Nombre completo del usuario...")
        layout.addWidget(self.name_input)
        
        layout.addSpacing(10)
        
        # Botón Captura
        self.capture_btn = QPushButton("CAPTURAR Y GUARDAR ROSTRO")
        self.capture_btn.setCursor(Qt.PointingHandCursor)
        self.capture_btn.clicked.connect(self.handle_capture)
        layout.addWidget(self.capture_btn)
        
        main_layout.addWidget(container, alignment=Qt.AlignCenter)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret: return
        
        self.current_frame = frame.copy()
        
        # Mostrar en GUI
        display = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        display = cv2.flip(display, 1) # Espejo para registro
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(img))

    def extract_embedding(self, face_img):
        face_img = cv2.resize(face_img, (160, 160))
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        tensor = torch.tensor(face_img).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0)
        with torch.no_grad():
            emb = self.facenet(tensor)
        return emb.squeeze().numpy()

    def handle_capture(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.critical(self, "Error", "Por favor, ingrese el nombre del usuario.")
            return

        if self.current_frame is None: return

        # Detección para asegurar que hay un rostro
        results = self.yolo(self.current_frame, verbose=False)
        boxes = results[0].boxes

        if boxes is None or len(boxes) == 0:
            QMessageBox.warning(self, "No detectado", "No se ve ningún rostro en la cámara. Intente de nuevo.")
            return

        # Procesar captura
        x1, y1, x2, y2 = map(int, boxes.xyxy[0])
        face = self.current_frame[y1:y2, x1:x2]
        
        if face.size == 0: return

        embedding = self.extract_embedding(face)
        
        # Guardar archivos
        person_dir = os.path.join(DATA_DIR, name)
        os.makedirs(person_dir, exist_ok=True)
        
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_path = os.path.join(person_dir, f"{ts}.jpg")
        emb_path = os.path.join(person_dir, f"{ts}.npy")
        
        cv2.imwrite(img_path, face)
        np.save(emb_path, embedding)
        
        # Actualizar Index
        index = {}
        if os.path.exists(INDEX_FILE):
            with open(INDEX_FILE, "r") as f:
                index = json.load(f)
        
        # Guardar rutas relativas para portabilidad
        rel_img = os.path.relpath(img_path, BASE_DIR)
        rel_emb = os.path.relpath(emb_path, BASE_DIR)
        
        index.setdefault(name, []).append({
            "image": rel_img,
            "embedding": rel_emb
        })
        
        with open(INDEX_FILE, "w") as f:
            json.dump(index, f, indent=4)

        QMessageBox.information(self, "Éxito", f"¡Registro completado para {name}!")
        self.name_input.clear()

    def closeEvent(self, event):
        self.cap.release()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = AppRegistro()
    window.show()
    sys.exit(app.exec())
