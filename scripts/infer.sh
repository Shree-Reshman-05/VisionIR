#!/bin/bash

# Usage: ./scripts/infer.sh [path_to_image_or_folder]
INPUT_PATH=$1

if [ -z "$INPUT_PATH" ]; then
  echo "Error: Please provide an input path."
  echo "Usage: ./scripts/infer.sh ./data/uploads/sample.tif"
  exit 1
fi

echo "Running Inference on: $INPUT_PATH"

docker exec -it visionir-backend python -c "
from src.pipeline.pipeline import VisionIR
pipeline = VisionIR(config_path='configs/main_config.yaml')
pipeline.process('/app/$INPUT_PATH')
"