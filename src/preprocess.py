# This file converts real images into GAN-ready numpy files
# Input  : images/        (real product images)
# Output : data/raw/      (100 preprocessed images for GAN)

import os
import cv2
import numpy as np

# -------------------------------
# SOURCE: original real images
# -------------------------------
SRC_DIR = "/Users/p.koushik/Downloads/vanilla_gan_project/images"

# -------------------------------
# DESTINATION: GAN raw data
# -------------------------------
DEST_DIR = "/Users/p.koushik/Downloads/vanilla_gan_project/data/raw"

# -------------------------------
# Create destination folder if missing
# -------------------------------
os.makedirs(DEST_DIR, exist_ok=True)

# -------------------------------
# Maximum images to process
# -------------------------------
MAX_IMAGES = 100
count = 0

# -------------------------------
# Loop through source images
# -------------------------------
for filename in os.listdir(SRC_DIR):

    # Stop when 100 images are created
    if count >= MAX_IMAGES:
        break

    img_path = os.path.join(SRC_DIR, filename)

    # Read image in RGB (IMPORTANT for quality)
    img = cv2.imread(img_path)

    # Skip unreadable files
    if img is None:
        continue

    # Resize image to 64x64 (GAN standard)
    img = cv2.resize(img, (64, 64))

    # Normalize pixel values from [0,255] → [-1,1]
    img = (img.astype(np.float32) / 127.5) - 1.0

    # Save as NumPy file
    np.save(os.path.join(DEST_DIR, f"img_{count}.npy"), img)

    count += 1

print(f"✅ {count} images created in data/raw")
