"""
Lightweight wrapper for existing data pipeline to interface with SegFormer.
"""

import torch
from torch.utils.data import Dataset
from typing import Dict


class SegFormerDatasetWrapper(Dataset):
    """
    Wraps the existing LandsatDataset to format outputs specifically
    for the HuggingFace SegFormer architecture (pixel_values, labels).
    """

    def __init__(self, base_dataset: Dataset) -> None:
        """
        Args:
            base_dataset (Dataset): An instance of src.data.landsat_dataset.LandsatDataset.
        """
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Retrieves an item and formats it.
        Assumes base_dataset returns a dict with 'image' and 'mask'.
        """
        data = self.base_dataset[idx]

        # Ensure mask is long tensor and image is float
        image = data["ir"].float()

        # Squeeze channel dimension if mask is (1, H, W)
        mask = data["mask"].long()
        if mask.dim() == 3 and mask.size(0) == 1:
            mask = mask.squeeze(0)

        return {"pixel_values": image, "labels": mask}
