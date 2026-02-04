# train.py

import numpy as np
import tensorflow as tf
from model import build_model
from preprocessing import load_data

# Load dataset
data_dir = "dataset"  # Change if needed
X_train, X_val, X_test, y_train, y_val, y_test = load_data(data_dir)

# Build model
model = build_model(input_shape=(224, 224, 3))

# Train model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=10,
    batch_size=32
)

# Evaluate on test data
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"\n🎯 Test Accuracy: {test_acc * 100:.2f}%")

# Save the model
model.save("fracture_model.h5")
print("✅ Model saved as fracture_model.h5")
