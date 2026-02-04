from pathlib import Path
from typing import Optional, Union


def create_yolo(
    model_name: str = "yolov8n",
    weights: Optional[Union[str, Path]] = None,
    num_classes: int = 1
):
    """Create a YOLO model for object detection.

    Args:
        model_name: Name of the YOLO model variant
                   Options: yolov8n, yolov8s, yolov8m, yolov8l,
                           yolo11n, yolo11s, yolo11m
        weights: Path to pretrained weights or model name for Ultralytics hub.
                If None, downloads from Ultralytics hub.
        num_classes: Number of object classes (default: 1 for lymph nodes)

    Returns:
        YOLO model instance from Ultralytics

    Example:
        >>> # Create YOLOv8 nano with pretrained weights
        >>> model = create_yolo("yolov8n", "yolov8n.pt")
        >>>
        >>> # Create YOLO11 small from scratch
        >>> model = create_yolo("yolo11s", num_classes=1)
    """
    from ultralytics import YOLO

    # If weights provided, use them; otherwise download from hub
    if weights is not None:
        weights_path = Path(weights) if isinstance(weights, str) else weights
        if weights_path.exists():
            model = YOLO(str(weights_path))
        else:
            # Assume it's a model name for Ultralytics hub
            model = YOLO(str(weights))
    else:
        # Download pretrained model from Ultralytics hub
        model = YOLO(f"{model_name}.pt")

    return model
