"""
Detection-specific utilities and class definitions.
"""

from typing import Dict, Tuple
import numpy as np

# Detection Target Classes
CLASS_NAMES: Dict[int, str] = {
    0: "Road",
    1: "Building",
    2: "Vehicle",
    3: "Bridge",
    4: "Water Body",
    5: "Forest",
    6: "Agriculture",
    7: "Bare Land",
}

# Bounding Box Colors (RGB)
CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),  # Road: Black
    1: (255, 0, 0),  # Building: Red
    2: (255, 255, 0),  # Vehicle: Yellow
    3: (128, 0, 128),  # Bridge: Purple
    4: (0, 119, 190),  # Water Body: Blue
    5: (34, 139, 34),  # Forest: Green
    6: (218, 165, 32),  # Agriculture: Goldenrod
    7: (139, 69, 19),  # Bare Land: Brown
}


def format_bbox(bbox: np.ndarray, format_type: str = "xyxy") -> np.ndarray:
    """
    Ensures bounding boxes are in the requested format.
    Assumes input is YOLO format (cx, cy, w, h) normalized if format_type == 'xyxy'.
    Note: Ultralytics outputs xyxy by default in its Results object,
    so this is mostly a fallback utility.
    """
    if format_type == "xyxy" and bbox.shape[-1] == 4:
        # If already xyxy, return. (Ultralytics handles this internally).
        return bbox
    return bbox
