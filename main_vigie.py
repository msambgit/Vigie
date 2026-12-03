import cv2
import numpy as np
import os
import threading
from datetime import datetime

# ==========================================
# 1. INITIALISATION DE LA CAMÉRA
# ==========================================
print("Initialisation de la caméra...")

# Essai 1 : DirectShow (Recommandé sous Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Configuration de la caméra
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("[WARN] Impossible d'ouvrir avec DirectShow. Essai avec le backend par défaut...")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERREUR CRITIQUE] Impossible d'accéder à la webcam (index 0).")
    print("Vérifiez la confidentialité Windows ou si une autre application utilise la caméra.")
    exit(1)

# Test de lecture d'une première frame
ret, test_frame = cap.read()
if not ret:
    print("[ERREUR] La caméra s'ouvre mais ne renvoie aucune image.")
    cap.release()
    exit(1)

print("Caméra initialisée avec succès.")

# ==========================================
# 2. CHARGEMENT DU RÉSEAU ET TRAITEMENT
# ==========================================
MODEL_PATH = os.path.join("weights", "yolov8n.onnx")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Fichier modèle introuvable : {MODEL_PATH}")

print(f"Chargement du modèle ONNX depuis {MODEL_PATH}...")
net = cv2.dnn.readNetFromONNX(MODEL_PATH)

DANGER_ZONE = np.array([
    [100, 100],
    [500, 100],
    [500, 450],
    [100, 450]
], np.int32)

print("Démarrage du système VIGIE en temps réel. Appuyez sur 'q' pour quitter.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Erreur de lecture du flux vidéo.")
        break

    h_img, w_img, _ = frame.shape

    # Traitement YOLOv8
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (640, 640), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward()

    outputs = np.array(outputs)
    if len(outputs.shape) == 3:
        outputs = outputs[0]
    outputs = outputs.T

    boxes = []
    confidences = []

    for row in outputs:
        classes_scores = row[4:]
        class_id = np.argmax(classes_scores)
        confidence = classes_scores[class_id]

        if confidence > 0.4 and class_id == 0:
            cx, cy, w, h = row[0], row[1], row[2], row[3]
            x = int((cx - w / 2) * w_img / 640)
            y = int((cy - h / 2) * h_img / 640)
            width = int(w * w_img / 640)
            height = int(h * h_img / 640)
            boxes.append([x, y, width, height])
            confidences.append(float(confidence))

    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=0.4, nms_threshold=0.4)

    intrusion_detected = False

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            center_x, center_y = int(x + w / 2), int(y + h)
            is_inside = cv2.pointPolygonTest(DANGER_ZONE, (center_x, center_y), False)

            color = (0, 0, 255) if is_inside >= 0 else (0, 255, 0)
            if is_inside >= 0:
                intrusion_detected = True

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.circle(frame, (center_x, center_y), 5, color, -1)

    zone_color = (0, 0, 255) if intrusion_detected else (0, 165, 255)
    cv2.polylines(frame, [DANGER_ZONE], isClosed=True, color=zone_color, thickness=3)

    cv2.imshow("VIGIE - Agent Autonome de Securite", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()