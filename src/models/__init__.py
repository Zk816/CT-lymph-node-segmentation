"""
Models Module - Central entry point for all models

Usage:
    from . import create_model, list_models, get_model_class

    # List all registered models
    available = list_models()
    print(available)  # ['cst_unet', 'swin_unet', 'unet', ...]

    # Create model from config dict
    model = create_model("cst_unet", {
        "num_slices": 3,
        "base_channels": 32,
    })

    # Create model from YAML config file
    from . import create_model_from_config
    model = create_model_from_config("swin_unet")

    # Get model class without instantiating
    ModelClass = get_model_class("swin_unet")
"""

# Import registry functions
from .registry import (
    create_model,
    list_models,
    get_model_class,
    is_registered,
    register_model,
)

# Import config utilities
from .config import (
    load_model_config,
    create_model_from_config,
    list_available_configs,
    get_model_metadata,
)

# Import base class
from .base import SegmentationModel

# Import segmentation submodule to trigger all model registrations
from . import segmentation

__all__ = [
    # Factory functions (registry)
    'create_model',
    'list_models',
    'get_model_class',
    'is_registered',
    'register_model',
    # Config utilities
    'load_model_config',
    'create_model_from_config',
    'list_available_configs',
    'get_model_metadata',
    # Base class
    'SegmentationModel',
]