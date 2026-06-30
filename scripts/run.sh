#!/bin/bash
set -e

echo "Starting VisionIR Docker Stack..."
docker-compose up -d --build

echo "Waiting for services to become healthy..."
sleep 5

echo "VisionIR is available at http://localhost"