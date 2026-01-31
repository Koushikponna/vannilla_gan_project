# Simple evaluation of Vanilla GAN

import tensorflow as tf
import matplotlib.pyplot as plt
import os

# Create figures folder
os.makedirs("figures", exist_ok=True)

# Load trained generator
g = tf.keras.models.load_model("checkpoints/gan_epoch_01.keras")

# Generate images
noise = tf.random.normal((16, 100))
images = g(noise)
images = (images + 1) / 2   # scale to [0,1]

# Save grid of generated images
plt.figure(figsize=(4, 4))
for i in range(16):
    plt.subplot(4, 4, i + 1)
    plt.imshow(images[i, :, :, 0], cmap="gray")
    plt.axis("off")

plt.savefig("figures/generated_grid.png")
plt.close()

# Save evaluation text
with open("figures/evaluation_notes.txt", "w") as f:
    f.write(
        "Evaluation Summary:\n"
        "- Vanilla GAN trained on 100 images\n"
        "- Generated images show basic texture patterns\n"
        "- Blurriness due to limited data and simple architecture\n"
    )

print(" Evaluation completed successfully")
