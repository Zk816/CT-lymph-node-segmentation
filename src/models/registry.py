"""
Model Registry - Central registration and factory for all models.

Usage:
    # Register a model (in model's __init__.py)
    from .registry import register_model

    @register_model("cst_unet")
    class CSTUNet(SegmentationModel):
        ...

    # Create a model (anywhere in the codebase)
    from .registry import create_model

    model = create_model("cst_unet", config_dict)
"""

from typing import Dict, Any, Type, List

# Global registry storage
_MODELS: Dict[str, Type] = {}


def register_model(name: str):
    """
    Decorator to register a model class in the global registry.

    Args:
        name: Unique identifier for the model (e.g., "cst_unet", "swin_unet")

    Returns:
        Decorator function

    Example:
        @register_model("my_model")
        class MyModel(SegmentationModel):
            ...
    """
    def decorator(cls: Type) -> Type:
        if name in _MODELS:
            raise ValueError(
                f"Model '{name}' is already registered. "
                f"Existing: {_MODELS[name].__module__}.{_MODELS[name].__name__}"
            )
        _MODELS[name] = cls
        return cls
    return decorator


def create_model(name: str, config: Dict[str, Any] = None):
    """
    Factory function to create a model instance by name.

    Args:
        name: Registered model name
        config: Configuration dictionary passed to from_config()

    Returns:
        Instantiated model

    Raises:
        ValueError: If model name is not registered

    Example:
        model = create_model("cst_unet", {"num_slices": 3, "base_channels": 32})
    """
    if name not in _MODELS:
        available = list(_MODELS.keys())
        raise ValueError(
            f"Unknown model: '{name}'. "
            f"Available models: {available}"
        )

    config = config or {}
    return _MODELS[name].from_config(config)


def list_models() -> List[str]:
    """
    List all registered model names.

    Returns:
        List of registered model names
    """
    return list(_MODELS.keys())


def get_model_class(name: str) -> Type:
    """
    Get the model class without instantiating.

    Args:
        name: Registered model name

    Returns:
        Model class

    Raises:
        ValueError: If model name is not registered
    """
    if name not in _MODELS:
        raise ValueError(f"Unknown model: '{name}'. Available: {list(_MODELS.keys())}")
    return _MODELS[name]


def is_registered(name: str) -> bool:
    """
    Check if a model name is registered.

    Args:
        name: Model name to check

    Returns:
        True if registered, False otherwise
    """
    return name in _MODELS
