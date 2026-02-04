"""
Base classes for all models in the framework.

This module defines abstract interfaces that all models must implement,
ensuring consistent behavior across different architectures.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Union, Tuple
import torch
import torch.nn as nn


class SegmentationModel(ABC, nn.Module):
    """
    Abstract base class for all segmentation models.

    All segmentation models must inherit from this class and implement
    the required abstract methods to ensure compatibility with the
    training pipeline, inference, and API.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Forward pass of the model.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Either a single tensor (logits) of shape (B, 1, H, W)
            or a tuple where the first element is logits
        """
        pass

    @classmethod
    @abstractmethod
    def from_config(cls, config: Dict[str, Any]) -> "SegmentationModel":
        """
        Factory method to construct model from configuration dictionary.

        Args:
            config: Dictionary containing model parameters

        Returns:
            Instantiated model
        """
        pass

    @property
    @abstractmethod
    def output_format(self) -> str:
        """
        Describes the output format of the model.

        Returns:
            'single' - model returns only logits tensor
            'tuple' - model returns (logits, *auxiliary_outputs)
        """
        pass

    def get_logits(self, output: Union[torch.Tensor, Tuple[torch.Tensor, ...]]) -> torch.Tensor:
        """
        Extract logits from model output regardless of format.

        Args:
            output: Raw output from forward()

        Returns:
            Logits tensor of shape (B, 1, H, W)
        """
        if self.output_format == "single":
            return output
        else:
            return output[0]