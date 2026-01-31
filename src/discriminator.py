# This file creates the Discriminator model
# Discriminator decides: real image or fake image

import tensorflow as tf
from tensorflow.keras import layers

def build_discriminator():
    model = tf.keras.Sequential()

    # Input: image (64x64x3)
    model.add(layers.Input(shape=(64, 64, 3)))

    # Downsample image
    model.add(layers.Conv2D(64, 4, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.Conv2D(128, 4, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.Flatten())

    # Output: probability (real or fake)
    model.add(layers.Dense(1, activation="sigmoid"))

    return model
