# vanilla_gan.py
# This is a SIMPLE Vanilla GAN implementation
# No high-level Keras training
# Everything is written step by step

import tensorflow as tf

class VanillaGAN:
    def __init__(self, generator, discriminator):
        # Save generator and discriminator
        self.generator = generator
        self.discriminator = discriminator

        # Binary Cross Entropy loss
        self.loss_fn = tf.keras.losses.BinaryCrossentropy()

        # Two separate optimizers
        self.g_optimizer = tf.keras.optimizers.Adam(0.0002, 0.5)
        self.d_optimizer = tf.keras.optimizers.Adam(0.0002, 0.5)

    def train_step(self, real_images):
        """
        One training step of Vanilla GAN
        """

        batch_size = real_images.shape[0]

        # Step 1: Create random noise
        noise = tf.random.normal((batch_size, 100))

        # ----------------------------
        # TRAIN DISCRIMINATOR
        # ----------------------------
        with tf.GradientTape() as d_tape:

            # Generator creates fake images
            fake_images = self.generator(noise)

            # Discriminator predictions
            real_output = self.discriminator(real_images)
            fake_output = self.discriminator(fake_images)

            # Loss for real images (should be 1)
            d_loss_real = self.loss_fn(
                tf.ones_like(real_output),
                real_output
            )

            # Loss for fake images (should be 0)
            d_loss_fake = self.loss_fn(
                tf.zeros_like(fake_output),
                fake_output
            )

            # Total discriminator loss
            d_loss = d_loss_real + d_loss_fake

        # Compute gradients
        d_gradients = d_tape.gradient(
            d_loss,
            self.discriminator.trainable_variables
        )

        # Update discriminator weights
        self.d_optimizer.apply_gradients(
            zip(d_gradients, self.discriminator.trainable_variables)
        )

        # ----------------------------
        # TRAIN GENERATOR
        # ----------------------------
        noise = tf.random.normal((batch_size, 100))

        with tf.GradientTape() as g_tape:

            fake_images = self.generator(noise)

            # Discriminator checks fake images again
            fake_output = self.discriminator(fake_images)

            # Generator wants discriminator to say "real"
            g_loss = self.loss_fn(
                tf.ones_like(fake_output),
                fake_output
            )

        # Compute gradients
        g_gradients = g_tape.gradient(
            g_loss,
            self.generator.trainable_variables
        )

        # Update generator weights
        self.g_optimizer.apply_gradients(
            zip(g_gradients, self.generator.trainable_variables)
        )

        return d_loss, g_loss
