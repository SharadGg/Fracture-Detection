# preprocessing.py

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter

IMG_SIZE = 224

def load_data(data_dir):
    images = []
    labels = []
    label_map = {'fracture': 1, 'normal': 0}

    for label_name in os.listdir(data_dir):
        label_path = os.path.join(data_dir, label_name)
        if not os.path.isdir(label_path):
            continue
        label = label_map[label_name.lower()]
        for file in os.listdir(label_path):
            img_path = os.path.join(label_path, file)
            try:
                img = cv2.imread(img_path)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img / 255.0  # Normalize to [0, 1]
                images.append(img)
                labels.append(label)
            except Exception as e:
                print(f"Error reading {img_path}: {e}")

    X = np.array(images, dtype='float32')
    y = np.array(labels, dtype='float32')
    print(f"📊 Full dataset distribution: {Counter(y)}")

    # Train/Validation/Test split
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1, stratify=y_temp, random_state=42)

    print(f"✅ Split Distribution:")
    print(f"Train: {Counter(y_train)}")
    print(f"Validation: {Counter(y_val)}")
    print(f"Test: {Counter(y_test)}")

    return X_train, X_val, X_test, y_train, y_val, y_test
