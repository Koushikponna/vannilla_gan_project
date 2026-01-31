# data_loader.py
# This loads .npy files from data/raw
# Converts them into TensorFlow dataset

import os
import numpy as np
import tensorflow as tf

def load_data():
    path = "data/raw"
    images = []

    for file in os.listdir(path):
        img = np.load(os.path.join(path, file))
        images.append(img)

    images = np.array(images)
    images = images[..., None]   # add channel dimension

    # batch size = 16
    return tf.data.Dataset.from_tensor_slices(images).batch(16)
