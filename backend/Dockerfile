# Use PyTorch with CUDA support as the base image
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Set working directory
WORKDIR /app

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies (Rasterio/OpenCV requirements)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgdal-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code and backend modules
COPY src/ /app/src/
COPY backend/ /app/backend/
COPY configs/ /app/configs/

# Expose backend port
EXPOSE 8000

# Setup start script
RUN chmod +x /app/backend/start.sh

# Run via Gunicorn for production
CMD ["/app/backend/start.sh"]