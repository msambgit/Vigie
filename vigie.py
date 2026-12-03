import cv2
import numpy as np
import os
import threading
from datetime import datetime

# ==========================================
# 1. CONFIGURATION & CHEMINS
# ==========================================
MODEL_PERSON = os.path.join("weights", "yolov8n.onnx")
MODEL_PPE = os.path.join("weights", "ppe_best.onnx")

CLASSES_PPEn = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']

CLASSES_PPE = [
    'helmet',       # 0
    'mask',         # 1
    'person',       # 2
    'vest',         # 3
    'hardhat',      # 4  <-- C'est probablement l'ID 4 détecté ici !
    'no-helmet',    # 5
    'no-vest',      # 6
    'boots',        # 7
    'goggles'       # 8
]

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 240)

# Zone de danger polygonale
DANGER_ZONE = np.array([
    [150, 150],
    [490, 150],
    [490, 420],
    [150, 420]
], np.int32)


def save_alert_frame(frame, alert_type):
    """Enregistre la preuve d'incident."""

    def _save():
        if not os.path.exists("alerts"):
            os.makedirs("alerts")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join("alerts", f"{alert_type}_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        print(f"[ALERTE VIGIE] Preuve enregistree : {filename}")

    threading.Thread(target=_save, daemon=True).start()


# ==========================================
# 2. CHARGEMENT DES DEUX MODÈLES (HYBRIDE)
# ==========================================
if not os.path.exists(MODEL_PERSON):
    raise FileNotFoundError(f"Modele de personnes introuvable : {MODEL_PERSON}")

print(f"1. Chargement du detecteur de personnes : {MODEL_PERSON}...")
net_person = cv2.dnn.readNetFromONNX(MODEL_PERSON)

net_ppe = None
if os.path.exists(MODEL_PPE):
    print(f"2. Chargement du detecteur d'EPI : {MODEL_PPE}...")
    net_ppe = cv2.dnn.readNetFromONNX(MODEL_PPE)

alert_cooldown = 0

print("Demarrage de VIGIE. Appuyez sur 'q' pour quitter.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h_img, w_img, _ = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640), swapRB=True, crop=False)

    # ----------------------------------------------------
    # PASSAGE 1 : DÉTECTION DES PERSONNES ET DE LA ZONE
    # ----------------------------------------------------
    net_person.setInput(blob)
    out_person = net_person.forward()
    out_person = np.array(out_person)
    if len(out_person.shape) == 3:
        out_person = out_person[0]
    out_person = out_person.T

    boxes_p, confs_p = [], []
    for row in out_person:
        scores = row[4:]
        c_id = np.argmax(scores)
        conf = scores[c_id]
        if conf > 0.45 and c_id == 0:  # Classe 0 = person dans COCO
            cx, cy, w, h = row[0], row[1], row[2], row[3]
            x = int((cx - w / 2) * w_img / 640)
            y = int((cy - h / 2) * h_img / 640)
            boxes_p.append([x, y, int(w * w_img / 640), int(h * h_img / 640)])
            confs_p.append(float(conf))

    idx_p = cv2.dnn.NMSBoxes(boxes_p, confs_p, score_threshold=0.45, nms_threshold=0.4)

    person_in_zone = False
    if len(idx_p) > 0:
        for i in idx_p.flatten():
            x, y, w, h = boxes_p[i]
            # Calcul de la position des pieds
            feet_x, feet_y = int(x + w / 2), int(y + h * 0.9)

            # Verification d'intrusion
            if cv2.pointPolygonTest(DANGER_ZONE, (feet_x, feet_y), False) >= 0:
                person_in_zone = True

            # Dessin de la personne
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 165, 0), 2)
            cv2.circle(frame, (feet_x, feet_y), 5, (0, 0, 255) if person_in_zone else (0, 255, 0), -1)
            cv2.putText(frame, f"Personne {confs_p[i]:.2f}", (x, max(y - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)

    # ----------------------------------------------------
    # PASSAGE 2 : DÉTECTION DES EPI (CASQUE / GILET)
    # ----------------------------------------------------
    helmet_found = False
    if net_ppe is not None:
        net_ppe.setInput(blob)
        out_ppe = net_ppe.forward()
        out_ppe = np.array(out_ppe)
        if len(out_ppe.shape) == 3:
            out_ppe = out_ppe[0]
        out_ppe = out_ppe.T

        boxes_e, confs_e, classes_e = [], [], []
        for row in out_ppe:
            scores = row[4:]
            c_id = np.argmax(scores)
            conf = scores[c_id]
            if conf > 0.25:
                cx, cy, w, h = row[0], row[1], row[2], row[3]
                print(f"Object détecté: Classe ID {c_id} {CLASSES_PPE[c_id] if c_id < len(CLASSES_PPE) else 'Inconnu'}) avec un score de {conf:.2f}")
                x = int((cx - w / 2) * w_img / 640)
                y = int((cy - h / 2) * h_img / 640)
                boxes_e.append([x, y, int(w * w_img / 640), int(h * h_img / 640)])
                confs_e.append(float(conf))
                classes_e.append(c_id)

        idx_e = cv2.dnn.NMSBoxes(boxes_e, confs_e, score_threshold=0.25, nms_threshold=0.4)

        if len(idx_e) > 0:
            frame_h, frame_w = frame.shape[:2]
            model_w, model_h = 640, 640
            scale_x = frame_w / model_w
            scale_y = frame_h / model_h
            for i in idx_e.flatten():
                x, y, w, h = boxes_e[i]
                x = int(x * scale_x)
                y = int(y * scale_y)
                w = int(w * scale_x)
                h = int(h * scale_y)
                c_id = classes_e[i]
                label_name = CLASSES_PPE[c_id] if c_id < len(CLASSES_PPE) else f"ID_{c_id}"

                center_x = int(x + w/2)
                center_y = int(y + h/2)

                if label_name == 'hardhat':
                    color = (0, 255, 0)  # Vert
                    helmet_found = True
                elif label_name == 'vest':
                    color = (255, 255, 0)  # Cyan
                elif label_name == 'head':
                    color = (0, 0, 255)  # Rouge
                else:
                    continue  # On ignore la classe person du 2eme modele

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.circle(frame, (center_x, center_y), 4, color, -1)
                cv2.putText(frame, f"{label_name} {confs_e[i]:.2f}", (x, max(y - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # ----------------------------------------------------
    # 3. ÉVALUATION ET AFFICHAGE DES ALERTES
    # ----------------------------------------------------
    zone_color = (0, 0, 255) if person_in_zone else (0, 165, 255)
    cv2.polylines(frame, [DANGER_ZONE], isClosed=True, color=zone_color, thickness=3)

    if person_in_zone:
        if not helmet_found:
            msg = "ALERTE: PERSONNE SANS CASQUE EN ZONE !"
            alert_type = "INTRUSION_SANS_CASQUE"
            msg_color = (0, 0, 255)
        else:
            msg = "ACCES CONFORME: PERSONNE AVEC CASQUE"
            alert_type = "INTRUSION_AUTORISEE"
            msg_color = (0, 255, 0)

        cv2.putText(frame, msg, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, msg_color, 2)

        if alert_cooldown <= 0 and not helmet_found:
            save_alert_frame(frame, alert_type)
            alert_cooldown = 30

    if alert_cooldown > 0:
        alert_cooldown -= 1

    cv2.imshow("VIGIE - Architecture Hybride (Zone + EPI)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()