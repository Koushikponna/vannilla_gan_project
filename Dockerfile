# ==============================
# Base Image
# ==============================
FROM python:3.12-slim

# ==============================
# Set Working Directory
# ==============================
WORKDIR /app

# ==============================
# Install System Dependencies
# ==============================
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# ==============================
# Copy Project Files
# ==============================
COPY . /app

# ==============================
# Install Python Dependencies
# ==============================
RUN pip install --no-cache-dir \
    tensorflow==2.20.0 \
    streamlit \
    pillow \
    matplotlib \
    pyyaml \
    pandas \
    numpy \
    opencv-python

# ==============================
# Expose Streamlit Port
# ==============================
EXPOSE 8501

# ==============================
# Streamlit Configuration
# ==============================
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# ==============================
# Default Command
# ==============================
CMD ["streamlit", "run", "src/app.py"]
