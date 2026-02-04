# predict_image.py

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import argparse

# Set parameters
IMG_SIZE = (224, 224)
CLASS_NAMES = ['Normal', 'Fractured']
CONFIDENCE_THRESHOLD = 0.8

# Load the trained model
model = load_model('fracture_model.h5')

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_image(img_path):
    img_array = preprocess_image(img_path)
    predictions = model.predict(img_array)[0]

    predicted_class = np.argmax(predictions)
    confidence = predictions[predicted_class]

    if confidence >= CONFIDENCE_THRESHOLD:
        print(f"✅ Prediction: {CLASS_NAMES[predicted_class]}")
        print(f"🔎 Confidence: {confidence * 100:.2f}%")
    else:
        print(f"⚠️ Prediction confidence too low ({confidence * 100:.2f}%). Please try another image.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict fracture from X-ray image')
    parser.add_argument('image_path', type=str, help='Path to the image file')
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"❌ Image file not found: {args.image_path}")
    else:
        predict_image(args.image_path)
        print(f"✅ Image file found: {args.image_path}")