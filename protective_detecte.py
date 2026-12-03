import urllib.request
import os
from ultralytics import YOLO

# Téléchargement d'un modèle léger YOLOv8 pré-entraîné sur les EPI
WEIGHTS_URL = "https://huggingface.co/keremberke/yolov8n-protective-equipment-detection/resolve/main/best.pt"
LOCAL_PT = os.path.join("weights", "ppe_best.pt")
LOCAL_ONNX = os.path.join("weights", "ppe_best.onnx")

if not os.path.exists("weights"):
    os.makedirs("weights")

print("1. Téléchargement du modèle spécialisé EPI/Safety...")
if not os.path.exists(LOCAL_PT):
    urllib.request.urlretrieve(WEIGHTS_URL, LOCAL_PT)
    print("-> Fichier .pt téléchargé.")

print("2. Conversion en format ONNX pour OpenCV 5...")
model = YOLO(LOCAL_PT)
model.export(format="onnx", imgsz=640)

# Déplacement du fichier généré dans le dossier weights si nécessaire
if os.path.exists("ppe_best.onnx"):
    os.rename("ppe_best.onnx", LOCAL_ONNX)

print(f"-> Succès ! Le modèle ONNX est prêt dans : {LOCAL_ONNX}")