# SwinUNet baseline (SMP UNet with a SwinV2-Tiny encoder, trained from scratch).

import segmentation_models_pytorch as smp
import torch.nn as nn


# Build an SMP UNet with a SwinV2-Tiny encoder.
def build_swinunet(in_channels: int = 8) -> nn.Module:
    return smp.Unet(
        encoder_name="tu-swinv2_tiny_window16_256",
        encoder_weights=None,
        in_channels=in_channels,
        classes=1,
    )
