# Logs inference time (simple monitoring)

import time
import tensorflow as tf

# Load trained generator
g = tf.keras.models.load_model("checkpoints/gan_epoch_01.keras")

# Start time
start_time = time.time()

# Generate one image
noise = tf.random.normal((1, 100))
_ = g(noise)

# End time
end_time = time.time()

# Calculate inference time
inference_time = end_time - start_time

# Save monitoring log
with open("logs/monitor.txt", "a") as f:
    f.write(f"Inference time: {inference_time:.4f} seconds\n")

print("✅ Monitoring log saved")
