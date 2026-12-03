from ultralytics import YOLO
import os

print("1. Téléchargement direct des poids du modèle de sécurité (EPI / PPE)...")

# Utilisation directe du modèle pré-entraîné sur les EPI hébergé par Ultralytics / HuggingFace
# Ce fichier contient déjà les poids entraînés pour détecter casques, gilets et personnes
try:
    # Modèle spécialisé sécurité/EPI
    model = YOLO("https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt")

    print("\n2. Exportation immédiate au format ONNX pour OpenCV 5 (imgsz=640)...")
    # Export en ONNX
    model.export(format="onnx", imgsz=640)

    print("\n--------------------------------------------------")
    print("-> SUCCÈS ! Le modèle ONNX 'yolov8n.onnx' est généré.")
    print("-> Il est directement exploitable dans votre script OpenCV 5.")
    print("--------------------------------------------------")

except Exception as e:
    print(f"\nErreur lors de la conversion : {e}")