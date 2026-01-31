# This file trains the Vanilla GAN

import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import csv

from generator import build_generator
from discriminator import build_discriminator
from data_loader import load_data

# -------------------------
# Create required folders
# -------------------------
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("samples", exist_ok=True)
os.makedirs("logs", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# -------------------------
# Load dataset
# -------------------------
dataset = load_data()  # loads data/raw/*.npy

# -------------------------
# Build models
# -------------------------
generator = build_generator()
discriminator = build_discriminator()

# -------------------------
# Loss & optimizers
# -------------------------
loss_fn = tf.keras.losses.BinaryCrossentropy()

g_optimizer = tf.keras.optimizers.Adam(0.0002, 0.5)
d_optimizer = tf.keras.optimizers.Adam(0.0002, 0.5)

# -------------------------
# Training
# -------------------------
epochs = 100
latent_dim = 128

d_losses = []
g_losses = []

for epoch in range(epochs):
    for real_images in dataset:
        batch_size = real_images.shape[0]

        # ---------------------
        # Train Discriminator
        # ---------------------
        noise = tf.random.normal((batch_size, latent_dim))
        fake_images = generator(noise)

        with tf.GradientTape() as tape:
            real_output = discriminator(real_images)
            fake_output = discriminator(fake_images)

            d_loss_real = loss_fn(tf.ones_like(real_output), real_output)
            d_loss_fake = loss_fn(tf.zeros_like(fake_output), fake_output)
            d_loss = d_loss_real + d_loss_fake

        grads = tape.gradient(d_loss, discriminator.trainable_variables)
        d_optimizer.apply_gradients(zip(grads, discriminator.trainable_variables))

        # ---------------------
        # Train Generator
        # ---------------------
        noise = tf.random.normal((batch_size, latent_dim))

        with tf.GradientTape() as tape:
            fake_images = generator(noise)
            fake_output = discriminator(fake_images)
            g_loss = loss_fn(tf.ones_like(fake_output), fake_output)

        grads = tape.gradient(g_loss, generator.trainable_variables)
        g_optimizer.apply_gradients(zip(grads, generator.trainable_variables))

        d_losses.append(float(d_loss))
        g_losses.append(float(g_loss))

    print(f"Epoch {epoch+1}/{epochs} | D Loss: {d_loss:.4f} | G Loss: {g_loss:.4f}")

    # Save sample image every 50 epochs
    if (epoch + 1) % 50 == 0:
        sample_noise = tf.random.normal((1, latent_dim))
        sample_img = generator(sample_noise)[0]
        sample_img = (sample_img + 1) / 2  # [-1,1] → [0,1]
        plt.imsave(f"samples/sample_{epoch+1}.png", sample_img)

# -------------------------
# Save model
# -------------------------
generator.save("checkpoints/gan_epoch_01.keras")

# -------------------------
# Save loss log
# -------------------------
with open("logs/loss.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["D_loss", "G_loss"])
    for d, g in zip(d_losses, g_losses):
        writer.writerow([d, g])

# Plot loss curve
plt.plot(d_losses, label="Discriminator")
plt.plot(g_losses, label="Generator")
plt.legend()
plt.savefig("figures/loss_curve.png")

print("✅ Training completed successfully")
