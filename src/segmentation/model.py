"""
SegFormer model implementation and custom head wrappers.
"""

import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation, SegformerConfig
from typing import Optional, Dict


class VisionIRSegFormer(nn.Module):
    """
    VisionIR semantic segmentation model utilizing the SegFormer architecture.
    Adapts the input convolutional layer to support N-channel IR/Multispectral data.
    """

    def __init__(
        self,
        num_classes: int = 6,
        in_channels: int = 3,
        model_size: str = "b0",
        pretrained: bool = True,
    ) -> None:
        """
        Args:
            num_classes (int): Number of segmentation classes (6 for this project).
            in_channels (int): Number of input bands (e.g., 1 for IR, 7 for Landsat).
            model_size (str): SegFormer variant ('b0' to 'b5').
            pretrained (bool): Whether to load ImageNet pre-trained weights.
        """
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.model_name = f"nvidia/mit-{model_size}"

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                self.model_name,
                num_labels=self.num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            config = SegformerConfig.from_pretrained(
                self.model_name, num_labels=self.num_classes
            )
            self.model = SegformerForSemanticSegmentation(config)

        # Modify the first layer if input channels != 3 (e.g., Infrared/Landsat)
        if self.in_channels != 3:
            self._modify_input_layer()

    def _modify_input_layer(self) -> None:
        """
        Modifies the patch embedding layer to accept varying input channels.
        Initializes new channels dynamically while preserving pre-trained weights for first 3.
        """
        original_conv = self.model.segformer.encoder.patch_embeddings[0].proj
        out_channels = original_conv.out_channels
        kernel_size = original_conv.kernel_size
        stride = original_conv.stride
        padding = original_conv.padding

        new_conv = nn.Conv2d(
            self.in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=original_conv.bias is not None,
        )

        # Copy weights for overlapping channels to retain generic feature extraction capabilities
        with torch.no_grad():
            min_channels = min(3, self.in_channels)
            new_conv.weight[:, :min_channels, :, :] = original_conv.weight[
                :, :min_channels, :, :
            ]
            if new_conv.bias is not None:
                new_conv.bias.copy_(original_conv.bias)

            # Initialize extra channels (if any) with mean of existing weights
            if self.in_channels > 3:
                mean_weight = original_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:, :, :] = mean_weight.repeat(
                    1, self.in_channels - 3, 1, 1
                )

        self.model.segformer.encoder.patch_embeddings[0].proj = new_conv

    def forward(
        self, pixel_values: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            pixel_values (torch.Tensor): Input images [B, C, H, W].
            labels (torch.Tensor, optional): Ground truth masks [B, H, W].

        Returns:
            Dict containing 'logits' and optionally 'loss' if labels are provided.
        """
        outputs = self.model(pixel_values=pixel_values, labels=labels)

        # Upsample logits to match input image resolution (SegFormer outputs 1/4th size)
        logits = nn.functional.interpolate(
            outputs.logits,
            size=pixel_values.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        result = {"logits": logits}
        if labels is not None:
            # Note: Transformers handles basic CE internally if labels are passed,
            # but we will use custom loss functions in the trainer.
            result["loss"] = outputs.loss

        return result
