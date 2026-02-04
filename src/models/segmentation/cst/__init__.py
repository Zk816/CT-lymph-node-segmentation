from typing import Dict, Any

from .architecture import CSTUNet as _CSTUNet, ContextualSliceTransformer
from utils.losses import SegmentationLoss as CombinedLoss, FocalLoss as ImprovedFocalLoss, DiceLoss as ImprovedDiceLoss
from ...registry import register_model
from ...base import SegmentationModel


def create_cst_unet(in_channels=3, base_channels=32, num_slices=3,
                    hidden_dim=96, transformer_layers=2, num_heads=4):
    """
    Create a CST-UNet model.

    Args:
        in_channels: Number of input channels (default: 3)
        base_channels: Base number of channels (default: 32)
        num_slices: Number of input slices (default: 3)
        hidden_dim: Hidden dimension for transformer (default: 96)
        transformer_layers: Number of transformer layers (default: 2)
        num_heads: Number of attention heads (default: 4)

    Returns:
        CSTUNet model instance
    """
    return CSTUNet(
        num_slices=num_slices,
        base_channels=base_channels,
        hidden_dim=hidden_dim,
        transformer_layers=transformer_layers,
        num_heads=num_heads,
    )


@register_model("cst_unet")
class CSTUNet(_CSTUNet, SegmentationModel):
    """
    CST-UNet: Contextual Slice Transformer U-Net for medical image segmentation.

    This model uses a transformer-based slice encoder to learn inter-slice
    relationships in volumetric medical images, combined with a U-Net decoder.

    Output format: tuple (logits, weights, diff_energy)
    """

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "CSTUNet":
        return cls(
            num_slices=config.get("num_slices", 3),
            base_channels=config.get("base_channels", 32),
            hidden_dim=config.get("hidden_dim", 96),
            transformer_layers=config.get("transformer_layers", 2),
            num_heads=config.get("num_heads", 4),
        )

    @property
    def output_format(self) -> str:
        return "tuple"


__all__ = [
    'CSTUNet',
    'create_cst_unet',
    'ContextualSliceTransformer',
    'CombinedLoss',
    'ConsistencyRegularization',
    'ImprovedFocalLoss',
    'ImprovedDiceLoss',
]