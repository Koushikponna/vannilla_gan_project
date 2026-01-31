# This file generates images using the trained Generator

import tensorflow as tf

# Load trained generator
g = tf.keras.models.load_model("checkpoints/gan_epoch_01.keras")

def generate_images(n):
    # Create random noise (128 because generator expects 128)
    noise = tf.random.normal([n, 128])

    # Generate images
    images = g(noise)

    return images
