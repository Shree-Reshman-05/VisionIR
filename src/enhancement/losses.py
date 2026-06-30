"""
Loss functions for Real-ESRGAN training.
"""

import torch
from torch import nn
from torchvision.models import vgg19


class PerceptualLoss(nn.Module):
    """
    Perceptual Loss using pre-trained VGG19.
    Extracts features from specific layers to compute L1 loss between SR and HR.
    """

    def __init__(self, device: torch.device, use_input_norm: bool = True) -> None:
        super().__init__()
        # VGG expects 3-channel input, if we use 1-channel IR, we will repeat channels in forward
        vgg = vgg19(pretrained=True).features
        self.vgg_layers = vgg[:35].to(device).eval()
        for param in self.vgg_layers.parameters():
            param.requires_grad = False

        self.use_input_norm = use_input_norm
        if self.use_input_norm:
            # ImageNet mean/std
            self.register_buffer(
                "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
            )
            self.register_buffer(
                "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
            )

        self.criterion = nn.L1Loss()

    def forward(self, sr: torch.Tensor, hr: torch.Tensor) -> torch.Tensor:
        """Compute Perceptual loss."""
        # Convert 1-channel IR to 3-channel for VGG
        if sr.size(1) == 1:
            sr = sr.repeat(1, 3, 1, 1)
            hr = hr.repeat(1, 3, 1, 1)

        if self.use_input_norm:
            sr = (sr - self.mean) / self.std
            hr = (hr - self.mean) / self.std

        sr_features = self.vgg_layers(sr)
        hr_features = self.vgg_layers(hr)

        return self.criterion(sr_features, hr_features)


class GANLoss(nn.Module):
    """
    Define GAN loss (BCE/Vanilla).
    """

    def __init__(
        self, real_label_val: float = 1.0, fake_label_val: float = 0.0
    ) -> None:
        super().__init__()
        self.real_label_val = real_label_val
        self.fake_label_val = fake_label_val
        self.loss = nn.BCEWithLogitsLoss()

    def get_target_tensor(
        self, prediction: torch.Tensor, target_is_real: bool
    ) -> torch.Tensor:
        target_val = self.real_label_val if target_is_real else self.fake_label_val
        return torch.empty_like(prediction).fill_(target_val)

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        return self.loss(prediction, target_tensor)
