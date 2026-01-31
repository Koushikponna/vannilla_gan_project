# This file creates the Generator model
# Generator converts random noise → synthetic image

import tensorflow as tf
from tensorflow.keras import layers

def build_generator():
    model = tf.keras.Sequential()

    # Input: random noise vector (latent space)
    model.add(layers.Input(shape=(128,)))

    # Convert noise into a low-resolution feature map
    model.add(layers.Dense(8 * 8 * 256))
    model.add(layers.Reshape((8, 8, 256)))

    # Upsample: 8x8 → 16x16
    model.add(layers.Conv2DTranspose(128, 4, strides=2, padding="same"))
    model.add(layers.ReLU())

    # Upsample: 16x16 → 32x32
    model.add(layers.Conv2DTranspose(64, 4, strides=2, padding="same"))
    model.add(layers.ReLU())

    # Upsample: 32x32 → 64x64
    model.add(layers.Conv2DTranspose(3, 4, strides=2,
                                     padding="same",
                                     activation="tanh"))
    # Output shape: (64, 64, 3)

    return model
