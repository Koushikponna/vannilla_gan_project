# src/app.py
# Streamlit app for Synthetic Image Generator

import streamlit as st
import numpy as np
from inference import generate_images

st.title("Synthetic Image Generator (Vanilla GAN)")

# Slider for number of images
n = st.slider("Number of images", 1, 16, 4)

if st.button("Generate"):
    images = generate_images(n)

    for i in range(n):
        # Convert tensor → numpy
        img = images[i].numpy()

        # Convert from [-1,1] → [0,1]
        img = (img + 1) / 2

        # If RGB image
        st.image(img, width=150)
