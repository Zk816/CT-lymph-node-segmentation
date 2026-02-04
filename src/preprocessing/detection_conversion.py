import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class ConversionStats:
    """Statistics for dataset conversion."""
    total_images: int = 0
    with_bbox: int = 0
    no_bbox: int = 0
    missing_files: int = 0
    total_bboxes: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "total_images": self.total_images,
            "with_bbox": self.with_bbox,
            "no_bbox": self.no_bbox,
            "missing_files": self.missing_files,
            "total_bboxes": self.total_bboxes,
        }


def extract_bboxes_from_mask(
    mask: np.ndarray,
    padding: int = 2,
    min_area: int = 5,
) -> List[Tuple[int, int, int, int]]:
    """Extract bounding boxes from segmentation mask.

    Args:
        mask: Grayscale segmentation mask
        padding: Padding to add around each bounding box
        min_area: Minimum contour area to consider

    Returns:
        List of bounding boxes in (x_min, y_min, x_max, y_max) format
    """
    binary_mask = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes: List[Tuple[int, int, int, int]] = []
    height, width = mask.shape

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Apply padding
        x_min = max(0, x - padding)
        y_min = max(0, y - padding)
        x_max = min(width, x + w + padding)
        y_max = min(height, y + h + padding)

        # Validate box
        if x_max <= x_min or y_max <= y_min:
            continue

        bboxes.append((x_min, y_min, x_max, y_max))

    return bboxes


def bbox_to_yolo(
    bbox: Tuple[int, int, int, int],
    img_width: int,
    img_height: int
) -> Tuple[float, float, float, float]:
    """Convert bounding box to YOLO format.

    Args:
        bbox: Bounding box in (x_min, y_min, x_max, y_max) format
        img_width: Image width
        img_height: Image height

    Returns:
        YOLO format: (x_center, y_center, width, height) - all normalized [0, 1]
    """
    x_min, y_min, x_max, y_max = bbox

    x_center = (x_min + x_max) / 2.0 / img_width
    y_center = (y_min + y_max) / 2.0 / img_height
    width = (x_max - x_min) / img_width
    height = (y_max - y_min) / img_height

    return x_center, y_center, width, height


def bbox_to_coco(
    bbox: Tuple[int, int, int, int]
) -> List[float]:
    """Convert bounding box to COCO format.

    Args:
        bbox: Bounding box in (x_min, y_min, x_max, y_max) format

    Returns:
        COCO format: [x, y, width, height]
    """
    x_min, y_min, x_max, y_max = bbox
    return [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]


def write_yolo_labels(
    label_path: Path,
    boxes: List[Tuple[int, int, int, int]],
    img_width: int,
    img_height: int
) -> int:
    """Write bounding boxes to YOLO label file.

    Args:
        label_path: Path to save label file
        boxes: List of bounding boxes
        img_width: Image width
        img_height: Image height

    Returns:
        Number of boxes written
    """
    with open(label_path, "w") as f:
        for bbox in boxes:
            x_center, y_center, width, height = bbox_to_yolo(bbox, img_width, img_height)
            f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    return len(boxes)


def process_split_yolo(
    annotations: List[Dict],
    output_images_dir: Path,
    output_labels_dir: Path,
    padding: int,
    min_area: int,
) -> ConversionStats:
    """Process a single split for YOLO format.

    Args:
        annotations: List of annotation dictionaries
        output_images_dir: Output directory for images
        output_labels_dir: Output directory for labels
        padding: Bounding box padding
        min_area: Minimum contour area

    Returns:
        Conversion statistics
    """
    stats = ConversionStats()

    for ann in annotations:
        image_path = Path(ann["image_path"])
        mask_path = Path(ann["mask_path"])

        if not image_path.exists() or not mask_path.exists():
            stats.missing_files += 1
            stats.total_images += 1
            continue

        # Load image and mask
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            stats.missing_files += 1
            stats.total_images += 1
            continue

        # Extract bounding boxes
        img_height, img_width = mask.shape[:2]
        bboxes = extract_bboxes_from_mask(mask, padding=padding, min_area=min_area)

        # Generate filename
        filename_base = Path(image_path).stem

        # Save image
        output_image_path = output_images_dir / f"{filename_base}.png"
        cv2.imwrite(str(output_image_path), image)

        # Save YOLO labels
        output_label_path = output_labels_dir / f"{filename_base}.txt"
        bbox_count = write_yolo_labels(output_label_path, bboxes, img_width, img_height)

        # Update statistics
        stats.total_images += 1
        stats.total_bboxes += bbox_count

        if bbox_count > 0:
            stats.with_bbox += 1
        else:
            stats.no_bbox += 1

    return stats


def process_split_coco(
    annotations: List[Dict],
    output_images_dir: Path,
    split_name: str,
    padding: int,
    min_area: int,
) -> Tuple[ConversionStats, Dict]:
    """Process a single split for COCO format.

    Args:
        annotations: List of annotation dictionaries
        output_images_dir: Output directory for images
        split_name: Split name (train/val/test)
        padding: Bounding box padding
        min_area: Minimum contour area

    Returns:
        Tuple of (statistics, coco_dict)
    """
    stats = ConversionStats()

    coco_dict = {
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 0,
                "name": "lymph_node",
                "supercategory": "medical"
            }
        ]
    }

    image_id = 0
    annotation_id = 0

    for ann in annotations:
        image_path = Path(ann["image_path"])
        mask_path = Path(ann["mask_path"])

        if not image_path.exists() or not mask_path.exists():
            stats.missing_files += 1
            stats.total_images += 1
            continue

        # Load image and mask
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            stats.missing_files += 1
            stats.total_images += 1
            continue

        # Extract bounding boxes
        img_height, img_width = image.shape[:2] if len(image.shape) == 2 else image.shape[:2]
        bboxes = extract_bboxes_from_mask(mask, padding=padding, min_area=min_area)

        # Generate filename
        filename_base = Path(image_path).stem
        output_filename = f"{filename_base}.png"

        # Save image
        output_image_path = output_images_dir / output_filename
        cv2.imwrite(str(output_image_path), image)

        # Add to COCO dict
        coco_dict["images"].append({
            "id": image_id,
            "file_name": str(output_image_path),
            "width": img_width,
            "height": img_height
        })

        # Add annotations
        for bbox in bboxes:
            coco_bbox = bbox_to_coco(bbox)
            coco_dict["annotations"].append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 0,
                "bbox": coco_bbox,
                "area": coco_bbox[2] * coco_bbox[3],
                "iscrowd": 0
            })
            annotation_id += 1

        # Update statistics
        stats.total_images += 1
        stats.total_bboxes += len(bboxes)

        if len(bboxes) > 0:
            stats.with_bbox += 1
        else:
            stats.no_bbox += 1

        image_id += 1

    return stats, coco_dict


def write_yolo_data_yaml(output_dir: Path, dataset_name: str) -> None:
    """Write YOLO dataset configuration file.

    Args:
        output_dir: Output directory
        dataset_name: Dataset name
    """
    yaml_content = (
        f"# YOLO dataset configuration for {dataset_name}\n"
        f"path: {output_dir.absolute()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n\n"
        "# Class definitions\n"
        "nc: 1\n"
        "names: ['lymph_node']\n"
    )
    with open(output_dir / "data.yaml", "w") as f:
        f.write(yaml_content)


def convert_to_detection_format(
    source_dir: Path,
    output_dir: Path,
    dataset_name: str,
    padding: int = 2,
    min_area: int = 5,
) -> Dict[str, Dict]:
    """Convert segmentation dataset to detection format (YOLO + COCO).

    Creates both YOLO and COCO format outputs for compatibility with
    YOLO and DETR models.

    Args:
        source_dir: Source dataset directory with annotations
        output_dir: Output directory (will create detection_ver1 or detection_ver2)
        dataset_name: Dataset identifier (ver1, ver2)
        padding: Bounding box padding
        min_area: Minimum contour area

    Returns:
        Dictionary containing statistics for both formats
    """
    print(f"\n{'='*80}")
    print(f"Converting {dataset_name} to detection format")
    print(f"{'='*80}")
    print(f"Source: {source_dir}")
    print(f"Output: {output_dir}")
    print(f"Padding: {padding}px, Min area: {min_area}px")

    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)

    all_stats = {}

    for split in ("train", "val", "test"):
        ann_path = source_dir / f"{split}_annotations.json"
        if not ann_path.exists():
            print(f"\n  Skipping {split}: annotations not found")
            continue

        print(f"\n  Processing {split} split...")

        with open(ann_path, "r") as f:
            annotations = json.load(f)

        # Create YOLO format
        yolo_images_dir = output_dir / split / "images"
        yolo_labels_dir = output_dir / split / "labels"
        yolo_images_dir.mkdir(parents=True, exist_ok=True)
        yolo_labels_dir.mkdir(parents=True, exist_ok=True)

        yolo_stats = process_split_yolo(
            annotations, yolo_images_dir, yolo_labels_dir, padding, min_area
        )

        # Create COCO format
        coco_stats, coco_dict = process_split_coco(
            annotations, yolo_images_dir, split, padding, min_area
        )

        # Save COCO JSON
        coco_path = output_dir / f"{split}_coco.json"
        with open(coco_path, "w") as f:
            json.dump(coco_dict, f, indent=2)

        all_stats[split] = {
            "yolo": yolo_stats.as_dict(),
            "coco": coco_stats.as_dict()
        }

        print(
            f"    Total: {yolo_stats.total_images} images, "
            f"With bboxes: {yolo_stats.with_bbox}, "
            f"Total bboxes: {yolo_stats.total_bboxes}"
        )

    # Write YOLO data.yaml
    write_yolo_data_yaml(output_dir, dataset_name)
    print(f"\n  ✓ Saved YOLO configuration: {output_dir / 'data.yaml'}")
    print(f"  ✓ Saved COCO annotations: {output_dir / '*_coco.json'}")

    return all_stats