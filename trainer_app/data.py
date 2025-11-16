import os
import cv2
import numpy as np

def load_images(folder_path, label, img_size=(224,224), verbose=False):
    images, labels = [], []
    if not os.path.exists(folder_path):
        if verbose:
            print(f"Folder not found: {folder_path}")
        return np.array([]), np.array([])
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if verbose:
        print(f"Loading {len(files)} images from {folder_path}")
    for i, f in enumerate(files, 1):
        path = os.path.join(folder_path, f)
        img = cv2.imread(path)
        if img is None:
            if verbose:
                print(f"Warning: could not read {path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, img_size)
        images.append(img / 255.0)
        labels.append(label)
        if verbose and (i % 100 == 0 or i == len(files)):
            print(f"  {i}/{len(files)} loaded")
    return np.array(images), np.array(labels)
