"""
Modular multi-objective criteria functions for Pix2PixHD colorization training.
"""

import torch
import torch.nn as nn
from torchvision.models import vgg19, VGG19_Weights
from typing import List, Tuple


class ColorConsistencyLoss(nn.Module):
    """Forces localized optimization parameters to respect predefined remote sensing color bands."""

    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(
        self, synthetic_rgb: torch.Tensor, target_rgb: torch.Tensor
    ) -> torch.Tensor:
        # Penalizes localized spatial angular differences in RGB chromatic channels
        syn_norm = nn.functional.normalize(synthetic_rgb, p=2, dim=1)
        tgt_norm = nn.functional.normalize(target_rgb, p=2, dim=1)
        cosine_distance = 1.0 - torch.mean(torch.sum(syn_norm * tgt_norm, dim=1))
        return self.l1(synthetic_rgb, target_rgb) + 0.5 * cosine_distance


class Pix2PixHDLossContainer(nn.Module):
    """Aggregates Least-Squares Adversarial, L1, Perceptual, and Feature Matching criteria."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.l1 = nn.L1Loss()
        self.color_loss = ColorConsistencyLoss()
        self.mse = nn.MSELoss()

        # Load pre-trained VGG network for perceptual analysis
        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features
        self.vgg_slices = (
            nn.ModuleList([vgg[:2], vgg[2:7], vgg[7:12], vgg[12:21], vgg[21:30]])
            .to(device)
            .eval()
        )

        for param in self.vgg_slices.parameters():
            param.requires_grad = False

    def _get_vgg_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = []
        # Expand grayscale or process directly if RGB
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        out = x
        for slice_layer in self.vgg_slices:
            out = slice_layer(out)
            features.append(out)
        return features

    def compute_perceptual_loss(
        self, syn: torch.Tensor, tgt: torch.Tensor
    ) -> torch.Tensor:
        syn_feats = self._get_vgg_features(syn)
        tgt_feats = self._get_vgg_features(tgt)
        loss = 0.0
        weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0]
        for s, t, w in zip(syn_feats, tgt_feats, weights):
            loss += w * self.l1(s, t)
        return loss

    def compute_discriminator_loss(
        self, disc_outputs: List[Tuple[torch.Tensor, List[torch.Tensor]]], is_real: bool
    ) -> torch.Tensor:
        loss = 0.0
        for out, _ in disc_outputs:
            target = torch.ones_like(out) if is_real else torch.zeros_like(out)
            loss += self.mse(out, target)
        return loss / len(disc_outputs)

    def compute_generator_adversarial_loss(
        self, disc_outputs: List[Tuple[torch.Tensor, List[torch.Tensor]]]
    ) -> torch.Tensor:
        loss = 0.0
        for out, _ in disc_outputs:
            target = torch.ones_like(out)
            loss += self.mse(out, target)
        return loss / len(disc_outputs)

    def compute_feature_matching_loss(
        self,
        real_disc_out: List[Tuple[torch.Tensor, List[torch.Tensor]]],
        fake_disc_out: List[Tuple[torch.Tensor, List[torch.Tensor]]],
    ) -> torch.Tensor:
        loss = 0.0
        num_scales = len(real_disc_out)
        for i in range(num_scales):
            real_feats = real_disc_out[i][1]
            fake_feats = fake_disc_out[i][1]
            num_layers = len(real_feats)
            for j in range(num_layers):
                loss += self.l1(fake_feats[j], real_feats[j].detach())
        return loss / (num_scales * num_layers)
