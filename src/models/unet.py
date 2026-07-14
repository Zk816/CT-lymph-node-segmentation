# Plain 2.5D UNet baseline (SMP ResNet50 encoder, trained from scratch).

import segmentation_models_pytorch as smp
import torch.nn as nn


# Build an SMP UNet with a ResNet50 encoder.
def build_unet(in_channels: int = 8) -> nn.Module:
    return smp.Unet(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=in_channels,
        classes=1,
    )
