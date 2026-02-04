"""
Configuration utilities for model creation.

This module provides functions to load model configurations from YAML files
and create models using the registry.

Usage:
    from .config import load_model_config, create_model_from_config

    # Load config and create model
    config = load_model_config("cst_unet")
    model = create_model_from_config(config)

    # Or in one step
    model = create_model_from_config("swin_unet")
"""

import os
from pathlib import Path
from typing import Dict, Any, Union, Optional

import yaml

from .registry import create_model


# Default config directory
CONFIG_DIR = Path(__file__).parent.parent.parent / "configs" / "model"


def load_model_config(
    model_name: str,
    config_dir: Optional[Union[str, Path]] = None
) -> Dict[str, Any]:
    """
    Load model configuration from YAML file.

    Args:
        model_name: Name of the model (e.g., "cst_unet", "swin_unet")
        config_dir: Optional custom config directory. Defaults to configs/model/

    Returns:
        Dictionary containing model configuration

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid YAML

    Example:
        config = load_model_config("cst_unet")
        # Returns: {"name": "cst_unet", "architecture": {...}, "metadata": {...}}
    """
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR

    # Try exact filename first, then with .yaml extension
    config_path = config_dir / f"{model_name}.yaml"

    if not config_path.exists():
        available = list(config_dir.glob("*.yaml"))
        available_names = [p.stem for p in available]
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            f"Available configs: {available_names}"
        )

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


def create_model_from_config(
    config_or_name: Union[str, Dict[str, Any]],
    config_dir: Optional[Union[str, Path]] = None,
    **overrides
):
    """
    Create a model from config file or config dict.

    Args:
        config_or_name: Either a model name (str) to load from file,
                       or a pre-loaded config dictionary
        config_dir: Optional custom config directory
        **overrides: Override specific architecture parameters

    Returns:
        Instantiated model

    Example:
        # From model name
        model = create_model_from_config("cst_unet")

        # With overrides
        model = create_model_from_config("cst_unet", num_slices=5)

        # From pre-loaded config
        config = load_model_config("swin_unet")
        model = create_model_from_config(config)
    """
    # Load config if string provided
    if isinstance(config_or_name, str):
        config = load_model_config(config_or_name, config_dir)
    else:
        config = config_or_name

    # Extract model name and architecture params
    model_name = config["name"]
    arch_params = config.get("architecture", {}).copy()

    # Apply overrides
    arch_params.update(overrides)

    # Create model using registry
    return create_model(model_name, arch_params)


def list_available_configs(config_dir: Optional[Union[str, Path]] = None) -> list:
    """
    List all available model config files.

    Args:
        config_dir: Optional custom config directory

    Returns:
        List of available model config names
    """
    config_dir = Path(config_dir) if config_dir else CONFIG_DIR

    if not config_dir.exists():
        return []

    return [p.stem for p in config_dir.glob("*.yaml")]


def get_model_metadata(model_name: str, config_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Get metadata for a model without instantiating it.

    Args:
        model_name: Name of the model
        config_dir: Optional custom config directory

    Returns:
        Dictionary containing model metadata
    """
    config = load_model_config(model_name, config_dir)
    return config.get("metadata", {})