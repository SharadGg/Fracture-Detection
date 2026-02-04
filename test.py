import os
import shutil

src_dir = "dataset/testing/fractured"
dest_dir = "dataset/testing/fractured_clean"

os.makedirs(dest_dir, exist_ok=True)

for file in os.listdir(src_dir):
    if "rotated" not in file:  # Only original images
        shutil.copy(os.path.join(src_dir, file), dest_dir)
