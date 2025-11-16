# dev/ — Development notes for Trainer App

Contenido:

- `trainer_app/modes.py` — Entrypoints para entrenar: simple CNN, MobileNetV2 transfer learning, training desde CSV de keypoints.
- `trainer_app/mediapipe_processor.py` — Extrae keypoints de MediaPipe Pose y guarda en CSV.
- `trainer_app/__init__.py` — Paquete inicializado.

Instalación recomendada (ver `dev/requirements.txt`): crear un entorno virtual e instalar dependencias.

Uso rápido:

1. Extraer keypoints a CSV:
   - Llamar `extract_pose_keypoints_to_csv(base_dir, {'SI-RCP':1,'NO-RCP':0})`
2. Entrenar desde CSV:
   - `train_from_keypoints_csv('path/to/keypoints.csv')`
3. Entrenar CNN o transfer learning:
   - `train_simple_cnn(burned_dir, healthy_dir)`
   - `train_transfer_mobilenet(burned_dir, healthy_dir, fine_tune=True)`

Próximos pasos:

- Añadir GUI (PySide6) con tres pestañas y botones para estas acciones.
- Añadir plots de entrenamiento con matplotlib embebido.
