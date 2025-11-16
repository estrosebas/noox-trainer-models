import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

def load_images(folder_path, label, img_size=(224,224)):
    images, labels = [], []
    if not os.path.isdir(folder_path):
        return np.array(images), np.array(labels)
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    for f in files:
        path = os.path.join(folder_path, f)
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, img_size)
        images.append(img / 255.0)
        labels.append(label)
    return np.array(images), np.array(labels)

class _EpochCallback(tf.keras.callbacks.Callback):
    def __init__(self, cb, stop_event=None):
        super().__init__()
        self._cb = cb
        self._stop_event = stop_event

    def on_epoch_end(self, epoch, logs=None):
        # Normalize logs so UI always receives standard keys (or None)
        try:
            raw = logs or {}
            safe_logs = {}
            for k in ('loss', 'accuracy', 'val_loss', 'val_accuracy'):
                v = raw.get(k)
                try:
                    safe_logs[k] = float(v) if v is not None else None
                except Exception:
                    safe_logs[k] = None
        except Exception:
            safe_logs = {}

        if self._cb:
            try:
                self._cb(epoch, safe_logs)
            except Exception:
                pass
        # check stop event and request stop if set
        try:
            if self._stop_event is not None and getattr(self._stop_event, 'is_set', lambda: False)():
                if hasattr(self, 'model') and self.model is not None:
                    self.model.stop_training = True
        except Exception:
            pass

    def on_epoch_begin(self, epoch, logs=None):
        # also check at epoch begin
        try:
            if self._stop_event is not None and getattr(self._stop_event, 'is_set', lambda: False)():
                if hasattr(self, 'model') and self.model is not None:
                    self.model.stop_training = True
        except Exception:
            pass


def train_simple_cnn(burned_dir, healthy_dir, epochs=10, batch_size=32, on_epoch_end=None, stop_event=None):
    """Train a simple CNN from scratch using two folders (label 1 and 0).

    Returns: (model, history)
    """
    X_b, y_b = load_images(burned_dir, 1)
    X_h, y_h = load_images(healthy_dir, 0)
    X = np.concatenate([X_b, X_h])
    y = np.concatenate([y_b, y_h])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224,224,3)),
        tf.keras.layers.Conv2D(32,3,activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64,3,activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    callbacks = []
    if on_epoch_end or stop_event:
        callbacks.append(_EpochCallback(on_epoch_end, stop_event=stop_event))
    history = model.fit(X_train, y_train, validation_split=0.2, epochs=epochs, batch_size=batch_size, callbacks=callbacks)
    loss, acc = model.evaluate(X_test, y_test)
    return model, history

def train_transfer_mobilenet(burned_dir, healthy_dir, epochs=10, batch_size=32, fine_tune=False, on_epoch_end=None, stop_event=None):
    """Train using MobileNetV2 as base (transfer learning). If fine_tune True, unfreeze base for final epochs."""
    X_b, y_b = load_images(burned_dir, 1)
    X_h, y_h = load_images(healthy_dir, 0)
    X = np.concatenate([X_b, X_h])
    y = np.concatenate([y_b, y_h])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet')
    base_model.trainable = False

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
    ])

    model = tf.keras.Sequential([
        data_augmentation,
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # class weights
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = dict(enumerate(class_weights))

    callbacks = []
    if on_epoch_end or stop_event:
        callbacks.append(_EpochCallback(on_epoch_end, stop_event=stop_event))
    history = model.fit(X_train, y_train, validation_split=0.2, epochs=epochs, batch_size=batch_size, class_weight=class_weights, callbacks=callbacks)

    if fine_tune:
        base_model.trainable = True
        # Compile with lower lr
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, validation_split=0.2, epochs=5, batch_size=batch_size, class_weight=class_weights, callbacks=callbacks)

    loss, acc = model.evaluate(X_test, y_test)
    return model, history

def train_from_keypoints_csv(csv_path, scaler=None, epochs=20, batch_size=32, on_epoch_end=None, stop_event=None):
    """Train a small dense model from a CSV of keypoints where last column is label.

    CSV shape: N x (4*num_keypoints + 1)
    """
    import pandas as pd
    df = pd.read_csv(csv_path, header=None)
    data = df.values
    X = data[:, :-1]
    y = data[:, -1]

    if scaler is not None:
        X = scaler.transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    callbacks = []
    if on_epoch_end or stop_event:
        callbacks.append(_EpochCallback(on_epoch_end, stop_event=stop_event))
    history = model.fit(X_train, y_train, validation_split=0.2, epochs=epochs, batch_size=batch_size, callbacks=callbacks)
    loss, acc = model.evaluate(X_test, y_test)
    return model, history
