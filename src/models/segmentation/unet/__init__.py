from typing import Dict, Any

import torch.nn as nn
import segmentation_models_pytorch as smp

from .architecture import create_unet
from utils.losses import SegmentationLoss as DiceBCELoss
from ...registry import register_model
from ...base import SegmentationModel


@register_model("unet")
class UNet(SegmentationModel, nn.Module):
    """
    Standard U-Net using segmentation_models_pytorch.

    Output format: single (logits only)
    """

    def __init__(self, encoder_name="resnet50", encoder_weights="imagenet",
                 in_channels=3, classes=1):
        nn.Module.__init__(self)
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )

    def forward(self, x):
        return self.model(x)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "UNet":
        return cls(
            encoder_name=config.get("encoder_name", "resnet50"),
            encoder_weights=config.get("encoder_weights", "imagenet"),
            in_channels=config.get("in_channels", 3),
            classes=config.get("classes", 1),
        )

    @property
    def output_format(self) -> str:
        return "single"


__all__ = ["UNet", "create_unet", "DiceBCELoss"]