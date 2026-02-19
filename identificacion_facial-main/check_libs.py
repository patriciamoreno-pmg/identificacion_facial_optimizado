
try:
    import cv2
    import numpy as np
    import PySide6
    from ultralytics import YOLO
    from facenet_pytorch import InceptionResnetV1
    import torch
    import torchvision
    print("SUCCESS: All libraries imported correctly.")
except ImportError as e:
    print(f"FAILURE: {e}")
except Exception as e:
    print(f"ERROR: {e}")
