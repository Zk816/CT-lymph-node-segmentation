from typing import Dict, Any

import torch.nn as nn
import segmentation_models_pytorch as smp

from .architecture import create_unetplusplus
from utils.losses import SegmentationLoss as DiceBCELoss
from ...registry import register_model
from ...base import SegmentationModel


@register_model("unetplusplus")
class UNetPlusPlus(SegmentationModel, nn.Module):
    """
    UNet++ (Nested U-Net) using segmentation_models_pytorch.

    Output format: single (logits only)
    """

    def __init__(self, encoder_name="resnet34", encoder_weights="imagenet",
                 in_channels=3, classes=1):
        nn.Module.__init__(self)
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )

    def forward(self, x):
        return self.model(x)

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "UNetPlusPlus":
        return cls(
            encoder_name=config.get("encoder_name", "resnet34"),
            encoder_weights=config.get("encoder_weights", "imagenet"),
            in_channels=config.get("in_channels", 3),
            classes=config.get("classes", 1),
        )

    @property
    def output_format(self) -> str:
        return "single"


__all__ = ["UNetPlusPlus", "create_unetplusplus", "DiceBCELoss"]
