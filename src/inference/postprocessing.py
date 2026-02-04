import SimpleITK as sitk
import numpy as np
from pathlib import Path
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class VolumeStatistics:
    """Volume statistics for segmentation results."""
    voxel_count: int
    volume_mm3: float
    volume_cm3: float
    num_slices: int
    slices_with_segmentation: int


def save_segmentation_mask(pred_mask, spacing, output_path):
    """
    Save binary segmentation mask as NIFTI file

    Args:
        pred_mask: Binary mask array (D, H, W)
        spacing: Tuple of (z_spacing, y_spacing, x_spacing)
        output_path: Path to save NIFTI file

    Returns:
        Path to saved file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create SimpleITK image
    mask_image = sitk.GetImageFromArray(pred_mask)
    mask_image.SetSpacing(spacing[::-1])  # Reverse for ITK convention (x, y, z)

    # Save as NIFTI
    sitk.WriteImage(mask_image, str(output_path), useCompression=True)

    logger.info(f"Saved segmentation mask to {output_path}")
    return output_path


def save_probability_map(pred_probs, spacing, output_path):
    """
    Save probability map as NIFTI file

    Args:
        pred_probs: Probability array (D, H, W) with values in [0, 1]
        spacing: Tuple of (z_spacing, y_spacing, x_spacing)
        output_path: Path to save NIFTI file

    Returns:
        Path to saved file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create SimpleITK image
    prob_image = sitk.GetImageFromArray(pred_probs.astype(np.float32))
    prob_image.SetSpacing(spacing[::-1])  # Reverse for ITK convention

    # Save as NIFTI
    sitk.WriteImage(prob_image, str(output_path), useCompression=True)

    logger.info(f"Saved probability map to {output_path}")
    return output_path


def compute_volume_statistics(pred_mask, spacing):
    """
    Compute volume statistics from binary mask

    Args:
        pred_mask: Binary mask array (D, H, W)
        spacing: Tuple of (z_spacing, y_spacing, x_spacing) in mm

    Returns:
        VolumeStatistics object
    """
    # Count voxels
    voxel_count = int(np.sum(pred_mask))

    # Compute volume
    if spacing is None:
        volume_mm3 = float(voxel_count)
    else:
        z_sp, y_sp, x_sp = spacing
        voxel_volume_mm3 = x_sp * y_sp * z_sp
        volume_mm3 = voxel_count * voxel_volume_mm3

    volume_cm3 = volume_mm3 / 1000.0

    # Count slices
    num_slices = pred_mask.shape[0]
    slices_with_segmentation = int(np.sum(np.any(pred_mask, axis=(1, 2))))

    return VolumeStatistics(
        voxel_count=voxel_count,
        volume_mm3=volume_mm3,
        volume_cm3=volume_cm3,
        num_slices=num_slices,
        slices_with_segmentation=slices_with_segmentation
    )