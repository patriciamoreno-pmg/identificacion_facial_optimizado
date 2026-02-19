# Documentación del Proyecto de Identificación Facial

Este proyecto consta de dos scripts principales para el registro y reconocimiento facial utilizando modelos avanzados de visión por computadora.

## Scripts

### 1. `captura_rostro_v1_gpt.py`
**Función:** Registro y entrenamiento de rostros.
- Captura la imagen de una persona mediante la cámara web.
- Detecta el rostro utilizando el modelo YOLOv8-face.
- Extrae características únicas (embeddings) del rostro con FaceNet.
- Almacena la imagen y el embedding en la carpeta `data/personas`.
- Actualiza un archivo `data/index.json` con la información del usuario registrado.

### 2. `identificacion_rostro_v1_gpt.py`
**Función:** Reconocimiento facial y control de acceso.
- Carga la base de datos de rostros (`index.json` y embeddings).
- Captura video en tiempo real.
- Detecta rostros en el video.
- Compara los embeddings capturados con los almacenados para identificar a la persona.
- Muestra el nombre de la persona si hay coincidencia (similitud > 0.88), o "Desconocido" si no la hay.

## Librerías Requeridas

Para ejecutar estos scripts, es necesario instalar las siguientes librerías de Python. Estas están listadas en el archivo `requirements.txt`.

- **opencv-python**: Para captura de video y procesamiento de imágenes.
- **numpy**: Para operaciones numéricas y manejo de matrices (embeddings).
- **PySide6**: Framework para la interfaz gráfica de usuario (GUI).
- **ultralytics**: Librería para usar el modelo de detección de objetos YOLO.
- **facenet-pytorch**: Implementación de FaceNet en PyTorch para reconocimiento facial.
- **torch & torchvision**: Framework de aprendizaje profundo necesario para ejecutar los modelos.

## Instalación

Para instalar todas las dependencias necesarias, ejecute el siguiente comando en su terminal:

```bash
pip install -r requirements.txt
```

## Notas Adicionales

- La primera vez que ejecute los scripts, el sistema descargará automáticamente los modelos preentrenados (`vggface2` para FaceNet y `yolov8n-face.pt` para YOLO). Asegúrese de tener conexión a Internet.
- **Modelos**: El script asume que `yolov8n-face.pt` está disponible o será descargado por `ultralytics`. Si falla, es posible que necesite descargar este modelo manualmente y colocarlo en la misma carpeta.
