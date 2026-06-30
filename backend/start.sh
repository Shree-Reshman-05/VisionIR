#!/bin/bash
set -e

echo "Starting VisionIR Backend Server..."
# Run Gunicorn with the configuration file
gunicorn -c backend/gunicorn.conf.py backend.app:app