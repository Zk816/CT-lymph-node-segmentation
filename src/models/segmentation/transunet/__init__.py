from typing import Dict, Any

from .architecture import create_transunet, TransUNet as _TransUNet
from utils.losses import DiceLoss, SegmentationLoss as DiceBCELoss
from ...registry import register_model
from ...base import SegmentationModel


@register_model("transunet")
class TransUNet(_TransUNet, SegmentationModel):
    """
    TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation.

    Hybrid CNN-Transformer architecture with ResNet50 encoder and ViT.

    Output format: single (logits only)
    """

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "TransUNet":
        return cls(
            img_size=config.get("img_size", 224),
            in_channels=config.get("in_channels", 3),
            num_classes=config.get("num_classes", 1),
            vit_name=config.get("vit_name", "vit_base_patch16_224"),
            pretrained_resnet=config.get("pretrained_resnet", True),
            pretrained_vit=config.get("pretrained_vit", True),
            decoder_channels=config.get("decoder_channels", (256, 128, 64, 16)),
        )

    @property
    def output_format(self) -> str:
        return "single"


__all__ = [
    'create_transunet',
    'TransUNet',
    'DiceLoss',
    'DiceBCELoss',
]
