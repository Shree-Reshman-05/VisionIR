"""
VisionIR
========
Semantic-Guided AI Framework for Infrared Satellite Image Enhancement,
Colorization, and Intelligent Object Interpretation.

Part 1 modules:
    - data           : Landsat dataset pipeline (loading, preprocessing, tiling)
    - enhancement     : Real-ESRGAN based IR image super-resolution / enhancement
    - segmentation    : SegFormer based semantic land-cover segmentation
    - colorization    : Pix2PixHD semantic-guided IR -> RGB colorization
    - utils           : shared logging, checkpointing, config utilities
"""

__version__ = "0.1.0-part1"
