#!/bin/bash

# Usage: ./scripts/train.sh [module_name] (e.g., enhancement, segmentation, all)
TARGET=${1:-all}

echo "Initiating training for target: $TARGET inside backend container..."

docker exec -it visionir-backend python -c "
from src.pipeline.pipeline import VisionIR
pipeline = VisionIR(config_path='configs/main_config.yaml')
pipeline.train(target='$TARGET')
"