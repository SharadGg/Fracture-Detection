import tkinter as tk
from tkinter import filedialog, Label, Button, messagebox
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os
import sys

# Load the model safely
try:
    model = load_model('fracture_model.h5')
except Exception as e:
    print("Error loading model:", e)
    sys.exit(1)

CONFIDENCE_THRESHOLD = 0.7

def preprocess_image(img_path, target_size=(224, 224)):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Image not found or invalid format.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def predict_image(file_path):
    img_array = preprocess_image(file_path)
    prediction = model.predict(img_array)[0][0]
    label = "Normal" if prediction >= CONFIDENCE_THRESHOLD else "Fractured"
    confidence = prediction if prediction >= CONFIDENCE_THRESHOLD else 1 - prediction
    return label, confidence * 100

class FractureApp:
    def __init__(self, root):
        self.root = root
        root.title("Fracture Detection")
        root.geometry("600x500")
        root.configure(bg="#f0f0f0")

        self.label = Label(root, text="Upload an X-Ray Image", font=("Arial", 16), bg="#f0f0f0")
        self.label.pack(pady=20)

        self.image_label = Label(root, bg="#f0f0f0")
        self.image_label.pack()

        self.result_label = Label(root, text="", font=("Arial", 14), bg="#f0f0f0")
        self.result_label.pack(pady=10)

        self.upload_button = Button(root, text="Select Image", command=self.load_image, font=("Arial", 12), width=20)
        self.upload_button.pack(pady=10)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            try:
                img = Image.open(file_path)
                img.thumbnail((300, 300))
                img = ImageTk.PhotoImage(img)
                self.image_label.configure(image=img)
                self.image_label.image = img

                label, confidence = predict_image(file_path)
                self.result_label.config(text=f"Prediction: {label}\nConfidence: {confidence:.2f}%")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to process image: {e}")

if __name__ == "__main__":
    print("Launching GUI...")
    root = tk.Tk()
    app = FractureApp(root)
    root.mainloop()
