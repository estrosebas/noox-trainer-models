import os
import logging
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # 0=default, 1=info, 2=warning, 3=error
logging.getLogger("tensorflow").setLevel(logging.ERROR)
import random
import cv2
import numpy as np
import tensorflow as tf
import joblib
import mediapipe as mp

# Rutas
SI_RCP_DIR = r"C:\Users\estro\Desktop\rcp-model\SI-RCP"
NO_RCP_DIR = r"C:\Users\estro\Desktop\rcp-model\NO-RCP"
MODEL_PATH = r"C:\Users\estro\Desktop\rcp-model\trained\rcp_keypoints_model.h5"
SCALER_PATH = r"C:\Users\estro\Desktop\rcp-model\trained\scaler.save"

# Cargar modelo y scaler
model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Inicializar MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

# Función para procesar imagen
def procesar_imagen(image_path):
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    if not results.pose_landmarks:
        print("No se detectó persona en la imagen:", os.path.basename(image_path))
        return
    keypoints = []
    for lm in results.pose_landmarks.landmark:
        keypoints.extend([lm.x, lm.y, lm.z, lm.visibility])
    keypoints = np.array(keypoints).reshape(1, -1)
    keypoints_scaled = scaler.transform(keypoints)
    prob = model.predict(keypoints_scaled)[0][0]
    pred_class = "RCP" if prob >= 0.7 else "No-RCP"
    print(f"Imagen seleccionada: {os.path.basename(image_path)}")
    print(f"Probabilidad RCP: {prob:.3f}")
    print(f"Predicción final (umbral 0.7): {pred_class}\n")

# Menú interactivo
while True:
    print("Selecciona carpeta para tomar imagen al azar:")
    print("1 -> SI-RCP")
    print("0 -> NO-RCP")
    choice = input("Ingresa 1 o 0 (Ctrl+C para salir): ").strip()
    if choice == "1":
        folder = SI_RCP_DIR
    elif choice == "0":
        folder = NO_RCP_DIR
    else:
        print("Opción inválida, intenta de nuevo.\n")
        continue

    if not os.listdir(folder):
        print("La carpeta está vacía:", folder)
        continue

    image_file = random.choice(os.listdir(folder))
    image_path = os.path.join(folder, image_file)
    procesar_imagen(image_path)
