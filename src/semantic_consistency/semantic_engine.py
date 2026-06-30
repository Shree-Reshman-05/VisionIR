"""
Core Engine orchestrating the pipeline: IR -> Pix2PixHD -> SegFormer.
"""

import torch
import torch.nn as nn
from typing import Tuple

from src.segmentation.model import VisionIRSegFormer
from src.colorization.utils import convert_mask_to_onehot


class SemanticConsistencyEngine(nn.Module):
    """
    Connects the Colorization Generator and Segmentation Model.
    The SegFormer model is strictly frozen to act as a perceptual loss network.
    """

    def __init__(
        self, generator: nn.Module, segformer: VisionIRSegFormer, num_classes: int = 6
    ):
        super().__init__()
        self.generator = generator
        self.segformer = segformer
        self.num_classes = num_classes

        # Freeze SegFormer weights - we only train the generator here
        for param in self.segformer.parameters():
            param.requires_grad = False
        self.segformer.eval()

    def forward(
        self, enhanced_ir: torch.Tensor, original_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Executes the full consistency check loop.

        Args:
            enhanced_ir (torch.Tensor): IR input [B, 1, H, W].
            original_mask (torch.Tensor): Ground truth semantic mask [B, H, W].

        Returns:
            Tuple containing:
            - generated_rgb (torch.Tensor): RGB output from generator.
            - predicted_logits (torch.Tensor): Raw outputs from SegFormer.
            - predicted_mask (torch.Tensor): Argmax of predicted logits.
        """
        # 1. Prepare conditional inputs for generator
        one_hot_mask = convert_mask_to_onehot(
            original_mask, num_classes=self.num_classes
        )

        # 2. Generate RGB Image
        generated_rgb = self.generator(enhanced_ir, one_hot_mask)

        # 3. Rescale RGB from [-1, 1] to [0, 1] for SegFormer expected input format
        # If your SegFormer expects specific normalization, apply it here.
        normalized_rgb = torch.clamp((generated_rgb + 1.0) * 0.5, 0.0, 1.0)

        # 4. Predict Semantics of Generated Image (Gradient flows through here!)
        seg_outputs = self.segformer(normalized_rgb)
        predicted_logits = seg_outputs["logits"]

        # 5. Extract discrete prediction mask
        predicted_mask = torch.argmax(predicted_logits, dim=1)

        return generated_rgb, predicted_logits, predicted_mask
