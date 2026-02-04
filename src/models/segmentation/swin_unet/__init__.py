from typing import Dict, Any

from .architecture import SwinUNET as _SwinUNET, create_swin_unet
from utils.losses import SegmentationLoss as DiceBCELoss
from ...registry import register_model
from ...base import SegmentationModel


@register_model("swin_unet")
class SwinUNET(_SwinUNET, SegmentationModel):
    """
    Swin-UNet: U-Net with Swin Transformer encoder.

    Uses segmentation_models_pytorch with Swin Transformer backbone
    for medical image segmentation.

    Output format: single (logits only)
    """

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "SwinUNET":
        return cls(
            encoder_name=config.get("encoder_name", "tu-swin_tiny_patch4_window7_224"),
            encoder_weights=config.get("encoder_weights", "imagenet"),
            in_channels=config.get("in_channels", 3),
            classes=config.get("classes", 1),
        )

    @property
    def output_format(self) -> str:
        return "single"


__all__ = ["SwinUNET", "create_swin_unet", "DiceBCELoss"]
