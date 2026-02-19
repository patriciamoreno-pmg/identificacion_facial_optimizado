# App 2: Reconocimiento Facial / Control de Acceso Profesional con Persistencia
# Plataforma: Windows / Raspberry Pi Ready
# Tecnologías: PySide6 + YOLOv8-face + FaceNet + SQLite
# Optimizado para integración con hardware (chapas/bases de datos)

import sys
import os
import cv2
import json
import sqlite3
import numpy as np
import torch
from datetime import datetime
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, 
    QFrame, QScrollArea, QListWidget, QListWidgetItem
)
from PySide6.QtCore import QTimer, Qt, QThread, Signal, Slot
from PySide6.QtGui import QImage, QPixmap, QFont, QColor

from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

# ================= CONFIGURACIÓN =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEX_FILE = os.path.join(DATA_DIR, "index.json")
MODEL_PATH = os.path.join(BASE_DIR, "yolov8n-face.pt")
DB_PATH = os.path.join(DATA_DIR, "accesos.db")

CAMERA_ID = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720
DISPLAY_WIDTH = 800
DISPLAY_HEIGHT = 600

SIMILARITY_THRESHOLD = 0.65  # Sensibilidad optimizada para accesorios
EMBEDDING_BUFFER_SIZE = 8    # Estabilidad mejorada

os.makedirs(DATA_DIR, exist_ok=True)

# ================= BASE DE DATOS (POSTGRESQL) =================
DB_CONFIG = {
    "dbname": "reconocimiento_facial",
    "user": "postgres",
    "password": "patricia_Moreno",
    "host": "localhost",
    "port": "5432"
}

def get_db_connection():
    try:
        # Intentar conectar a PostgreSQL
        return psycopg2.connect(**DB_CONFIG)
    except Exception as e:
        print(f"Error conectando a PostgreSQL: {e}")
        # Fallback a SQLite para no detener la app si el servidor está caído
        return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    # SQL compatible con ambos (Postgres usa SERIAL, SQLite usa AUTOINCREMENT, pero ambos aceptan PRIMARY KEY)
    try:
        if isinstance(conn, sqlite3.Connection):
            cursor.execute('''CREATE TABLE IF NOT EXISTS historial (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT NOT NULL, fecha TEXT NOT NULL, hora TEXT NOT NULL, score REAL NOT NULL)''')
        else:
            cursor.execute('''CREATE TABLE IF NOT EXISTS historial (
                id SERIAL PRIMARY KEY,
                nombre VARCHAR(255) NOT NULL, fecha DATE NOT NULL, hora TIME NOT NULL, score FLOAT NOT NULL)''')
        conn.commit()
    except Exception as e:
        print(f"Error inicializando tabla: {e}")
    finally:
        conn.close()

def log_access_to_db(name, score):
    conn = get_db_connection()
    cursor = conn.cursor()
    now = datetime.now()
    fecha = now.strftime("%Y-%m-%d")
    hora = now.strftime("%H:%M:%S")
    
    try:
        cursor.execute('INSERT INTO historial (nombre, fecha, hora, score) VALUES (?, ?, ?, ?)' 
                      if isinstance(conn, sqlite3.Connection) else 
                      'INSERT INTO historial (nombre, fecha, hora, score) VALUES (%s, %s, %s, %s)', 
                      (name, fecha, hora, float(score)))
        conn.commit()
    except Exception as e:
        print(f"Error al guardar log: {e}")
    finally:
        conn.close()
    return fecha, hora

def get_last_logs(limit=50):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT nombre, fecha, hora FROM historial ORDER BY id DESC LIMIT %s'
                       if not isinstance(conn, sqlite3.Connection) else 
                       'SELECT nombre, fecha, hora FROM historial ORDER BY id DESC LIMIT ?', (limit,))
        rows = cursor.fetchall()
        # Asegurar formato string para la UI
        formatted_rows = []
        for r in rows:
            formatted_rows.append((r[0], str(r[1]), str(r[2])))
        conn.close()
        return formatted_rows
    except Exception:
        return []

# ================= ESTILOS (QSS) =================
# ... (Mantenemos el estilo anterior que le gustó al usuario)
STYLE_SHEET = """
QWidget {
    background-color: #0F1216;
    color: #E0E0E0;
    font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}
QFrame#CameraFrame {
    border: 2px solid #1E2329;
    border-radius: 15px;
    background-color: #000000;
}
QFrame#HistoryFrame {
    background-color: #161B22;
    border-left: 1px solid #30363D;
}
QLabel#TitleLabel {
    font-size: 24px;
    font-weight: bold;
    color: #58A6FF;
    margin: 10px;
}
QLabel#StatusLabel {
    font-size: 14px;
    color: #8B949E;
    margin-bottom: 5px;
}
QListWidget {
    background-color: transparent;
    border: none;
    outline: none;
}
QListWidget::item {
    background-color: #21262D;
    border-radius: 8px;
    margin-bottom: 8px;
    padding: 10px;
    border: 1px solid #30363D;
}
"""

# ================= HILO DE PROCESAMIENTO =================
class AnalysisThread(QThread):
    result_signal = Signal(dict)

    def __init__(self, database):
        super().__init__()
        self.database = database
        self.frame = None
        self.running = True
        self.yolo = YOLO(MODEL_PATH)
        self.facenet = InceptionResnetV1(pretrained='vggface2').eval()
        self.embedding_buffer = []

    def set_frame(self, frame):
        self.frame = frame

    def stop(self):
        self.running = False

    def cosine_similarity(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def run(self):
        while self.running:
            if self.frame is not None:
                frame_to_process = self.frame.copy()
                self.frame = None
                
                results = self.yolo(frame_to_process, verbose=False)
                boxes = results[0].boxes
                
                data = {"label": "Escaneando...", "color": (139, 148, 158), "box": None, "name": None, "score": 0}
                
                if boxes is not None and len(boxes) > 0:
                    x1, y1, x2, y2 = map(int, boxes.xyxy[0])
                    data["box"] = (x1, y1, x2, y2)
                    face = frame_to_process[y1:y2, x1:x2]

                    if face.size > 0:
                        face_img = cv2.resize(face, (160, 160))
                        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                        tensor = torch.tensor(face_img).permute(2, 0, 1).float() / 255.0
                        tensor = tensor.unsqueeze(0)
                        with torch.no_grad():
                            emb = self.facenet(tensor).squeeze().numpy()
                        
                        self.embedding_buffer.append(emb)
                        if len(self.embedding_buffer) > EMBEDDING_BUFFER_SIZE:
                            self.embedding_buffer.pop(0)

                        if len(self.embedding_buffer) == EMBEDDING_BUFFER_SIZE:
                            avg_emb = np.mean(self.embedding_buffer, axis=0)
                            best_score, best_name = 0, None

                            for name, db_emb in self.database:
                                score = self.cosine_similarity(avg_emb, db_emb)
                                if score > best_score:
                                    best_score, best_name = score, name

                            data["score"] = best_score
                            if best_score > SIMILARITY_THRESHOLD:
                                data["label"] = f"ACCESO CONCEDIDO: {best_name}"
                                data["name"] = best_name
                                data["color"] = (46, 160, 67)
                            else:
                                data["label"] = "NO REGISTRADO"
                                data["color"] = (248, 81, 73)
                
                self.result_signal.emit(data)
            else:
                self.msleep(10)

# ================= GUI PRINCIPAL =================
class AppReconocimiento(QWidget):
    def __init__(self):
        super().__init__()
        init_db() # Inicializar SQLite
        self.database = self.load_embeddings()
        self.last_log_name = None
        self.last_log_time = 0
        
        self.init_ui()
        self.load_history_from_db() # Cargar historial pasado
        
        self.cap = cv2.VideoCapture(CAMERA_ID)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
        
        self.thread = AnalysisThread(self.database)
        self.thread.result_signal.connect(self.on_analysis_result)
        self.thread.start()
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(16)
        
        self.current_analysis = {"label": "Listo", "color": (139, 148, 158), "box": None}

    def load_embeddings(self):
        if not os.path.exists(INDEX_FILE): return []
        with open(INDEX_FILE, 'r') as f:
            index = json.load(f)
        db = []
        for name, records in index.items():
            for r in records:
                path = os.path.join(BASE_DIR, r['embedding'].replace("\\", "/"))
                if os.path.exists(path): db.append((name, np.load(path)))
        return db

    def init_ui(self):
        self.setWindowTitle("Control de Acceso Biométrico Intelligence")
        self.resize(1100, 750)
        self.setStyleSheet(STYLE_SHEET)
        
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        # --- IZQUIERDA: Cámara ---
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        title = QLabel("SISTEMA DE SEGURIDAD BIOMÉTRICA")
        title.setObjectName("TitleLabel")
        left_layout.addWidget(title)
        
        self.video_container = QFrame()
        self.video_container.setObjectName("CameraFrame")
        self.video_container.setFixedSize(DISPLAY_WIDTH, DISPLAY_HEIGHT)
        container_layout = QVBoxLayout(self.video_container)
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        container_layout.addWidget(self.video_label)
        
        left_layout.addWidget(self.video_container, alignment=Qt.AlignCenter)
        
        self.status_label = QLabel("Estado: Esperando...")
        self.status_label.setObjectName("StatusLabel")
        left_layout.addWidget(self.status_label, alignment=Qt.AlignCenter)
        
        main_layout.addWidget(left_widget, 7)
        
        # --- DERECHA: Historial ---
        right_widget = QFrame()
        right_widget.setObjectName("HistoryFrame")
        right_layout = QVBoxLayout(right_widget)
        
        history_title = QLabel("ENTRADAS RECIENTES")
        history_title.setFont(QFont("Segoe UI", 12, QFont.Bold))
        right_layout.addWidget(history_title)
        
        self.history_list = QListWidget()
        right_layout.addWidget(self.history_list)
        
        main_layout.addWidget(right_widget, 3)

    def load_history_from_db(self):
        logs = get_last_logs(20)
        for name, fecha, hora in reversed(logs):
            self.add_to_ui_history(name, fecha, hora, persist=False)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret: return
        
        draw_frame = frame.copy()
        res = self.current_analysis
        
        if res.get("box"):
            x1, y1, x2, y2 = res["box"]
            color = res["color"]
            cv2.rectangle(draw_frame, (x1, y1), (x2, y2), (color[2], color[1], color[0]), 3)
            cv2.rectangle(draw_frame, (x1, y1 - 35), (x2, y1), (color[2], color[1], color[0]), -1)
            cv2.putText(draw_frame, res["label"], (x1 + 5, y1 - 10), 
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        if self.thread.frame is None:
            self.thread.set_frame(frame)

        display = cv2.resize(draw_frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(img))

    @Slot(dict)
    def on_analysis_result(self, data):
        self.current_analysis = data
        self.status_label.setText(f"Estado: {data['label']} | Score: {data.get('score', 0):.2f}")
        
        if data.get("name"):
            self.handle_authorized_access(data["name"], data["score"])

    def handle_authorized_access(self, name, score):
        now = datetime.now()
        current_time_ts = now.timestamp()
        
        # Anti-spam de 5 segundos para la misma persona
        if name == self.last_log_name and (current_time_ts - self.last_log_time) < 5:
            return
            
        self.last_log_name = name
        self.last_log_time = current_time_ts
        
        # 1. Guardar en Base de Datos SQL
        fecha, hora = log_access_to_db(name, score)
        
        # 2. Actualizar UI
        self.add_to_ui_history(name, fecha, hora)
        
        # 3. Accionar Hardware (Simulado para Raspberry)
        self.trigger_door_lock(name)

    def add_to_ui_history(self, name, fecha, hora, persist=True):
        item_text = f"👤 {name}\n📅 {fecha} | ⏰ {hora}"
        item = QListWidgetItem(item_text)
        item.setFont(QFont("Segoe UI", 10))
        self.history_list.insertItem(0, item)
        if self.history_list.count() > 50:
            self.history_list.takeItem(self.history_list.count() - 1)

    def trigger_door_lock(self, name):
        # Aquí es donde se conectaría con RPi.GPIO
        # print(f"[HARDWARE] Enviando señal de apertura para {name}...")
        pass

    def closeEvent(self, event):
        self.thread.stop()
        self.thread.wait()
        self.cap.release()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = AppReconocimiento()
    window.show()
    sys.exit(app.exec())
