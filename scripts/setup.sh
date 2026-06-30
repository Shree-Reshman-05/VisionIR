#!/bin/bash
set -e

echo "Setting up VisionIR local environment..."

# Create necessary directories
mkdir -p data/uploads
mkdir -p data/outputs
mkdir -p data/reports
mkdir -p checkpoints/enhancement
mkdir -p checkpoints/segmentation
mkdir -p checkpoints/colorization
mkdir -p checkpoints/detection
mkdir -p logs

# Copy environment variables if missing
if [ ! -f .env ]; then
    echo "Copying .env.example to .env..."
    cp .env.example .env
fi

# Make scripts executable
chmod +x scripts/*.sh

echo "Setup complete. Run 'make download' to fetch weights, then 'make up' to start."