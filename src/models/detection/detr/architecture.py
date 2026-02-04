from typing import Dict, Optional
import torch


def create_detr(
    model_name: str = "facebook/detr-resnet-50",
    num_labels: int = 1,
    id2label: Optional[Dict[int, str]] = None,
    label2id: Optional[Dict[str, int]] = None,
    pretrained: bool = True
):
    """Create a DETR model for object detection.

    Args:
        model_name: HuggingFace model identifier
                   Default: "facebook/detr-resnet-50"
        num_labels: Number of object classes (excluding background)
        id2label: Dictionary mapping label IDs to label names
                 Default: {0: "lymph_node"}
        label2id: Dictionary mapping label names to IDs
                 Default: {"lymph_node": 0}
        pretrained: Whether to load pretrained weights

    Returns:
        Tuple of (model, processor) from HuggingFace transformers

    Example:
        >>> # Create DETR with default settings
        >>> model, processor = create_detr()
        >>>
        >>> # Create DETR with custom labels
        >>> id2label = {0: "mediastinal", 1: "axillary"}
        >>> label2id = {"mediastinal": 0, "axillary": 1}
        >>> model, processor = create_detr(
        ...     num_labels=2,
        ...     id2label=id2label,
        ...     label2id=label2id
        ... )
    """
    from transformers import DetrImageProcessor, DetrForObjectDetection

    # Default label mappings for single class detection
    if id2label is None:
        id2label = {0: "lymph_node"}
    if label2id is None:
        label2id = {"lymph_node": 0}

    # Create image processor
    processor = DetrImageProcessor.from_pretrained(
        model_name,
        do_resize=True,
        size={"shortest_edge": 800, "longest_edge": 1333}
    )

    # Create model
    if pretrained:
        model = DetrForObjectDetection.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True
        )
    else:
        from transformers import DetrConfig

        config = DetrConfig(
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id
        )
        model = DetrForObjectDetection(config)

    return model, processor
