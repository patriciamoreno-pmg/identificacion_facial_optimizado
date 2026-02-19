# Sistema de Identificación Facial Profesional (RPi & PostgreSQL Ready)

Este proyecto es un sistema de control de acceso avanzado que utiliza visión artificial para identificar rostros y gestionar el acceso a espacios físicos.

## 🚀 Características Principales
- **Detección Facial**: Utiliza YOLOv8-face para una localización precisa de rostros.
- **Biometría (Embeddings)**: Genera características únicas mediante FaceNet (InceptionResnetV1).
- **Interfaz Premium**: Desarrollada en PySide6 con un diseño moderno en modo oscuro.
- **Multihilo**: Procesamiento de vídeo e IA en hilos separados para máxima fluidez.
- **Persistencia**: Integración dual con **PostgreSQL** para base de datos centralizada y **SQLite** como respaldo local (fallback).
- **RPi Ready**: Preparado para accionar chapas eléctricas mediante GPIO en Raspberry Pi.

## 📁 Estructura del Proyecto
- `captura_rostro_v1_gpt.py`: Interfaz para el registro de nuevos usuarios.
- `identificacion_rostro_v1_gpt.py`: Interfaz principal de control de acceso y monitoreo en tiempo real.
- `setup_db.py`: Script de configuración automática para la base de datos PostgreSQL.
- `data/`: Carpeta donde se almacenan las imágenes de rostros, embeddings locales e indexación.
- `yolov8n-face.pt`: Modelo pre-entrenado para detección de rostros.

## 🛠️ Instalación y Configuración

### 1. Clonar y Preparar Entorno
```bash
git clone <url-de-tu-repositorio>
cd identificacion_facial-main
python -m venv venv
source venv/bin/scripts/activate  # En Windows: venv\Scripts\activate
```

### 2. Instalar Dependencias
```bash
pip install -r requirements.txt
```

### 3. Configurar PostgreSQL (Opcional pero recomendado)
Si deseas utilizar PostgreSQL como base de datos central:
1. Asegúrate de tener instalado PostgreSQL y que el servicio esté corriendo.
2. Abre `setup_db.py` e `identificacion_rostro_v1_gpt.py` para verificar/ajustar tus credenciales (`user`, `password`, `host`).
3. Ejecuta el script de configuración:
   ```bash
   python setup_db.py
   ```
*Nota: Si no se detecta PostgreSQL, el sistema usará automáticamente SQLite local.*

## 📈 Uso del Sistema
1. **Registro**: Ejecuta `python captura_rostro_v1_gpt.py` para dar de alta a una persona. Se recomienda capturar el rostro con y sin accesorios (gafas, etc.) bajo el mismo nombre para mayor precisión.
2. **Identificación**: Ejecuta `python identificacion_rostro_v1_gpt.py`. El sistema abrirá la cámara, identificará al usuario y registrará el acceso en el historial lateral y en la base de datos SQL.

## 🛡️ Estándar de Seguridad
El sistema utiliza una similitud de coseno con un umbral de **0.65** y un buffer temporal de **8 frames** para evitar falsos positivos y garantizar que solo las personas autorizadas tengan acceso.

---
*Desarrollado para optimización de seguridad y control de ambientes.*
