import torch
import logging
from pathlib import Path
from src.models.segmentation.cst import CSTUNet

logger = logging.getLogger(__name__)


class ModelManager:
    """Singleton model manager for CST-UNet segmentation model."""

    _instance = None
    _model = None
    _device = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load_model(self, checkpoint_path: str, device: str = "cuda:0"):
        """Load CST-UNet model from checkpoint."""
        if self._model is not None:
            logger.info("Model already loaded")
            return self._model

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # CST-UNet configuration - must match checkpoint
        model = CSTUNet(
            num_slices=3,
            base_channels=32,
            hidden_dim=96,
            transformer_layers=2,
            num_heads=4,
        )

        # Load weights - ensure device is properly set
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(f"CUDA device {device} not available, falling back to CPU")
            self._device = torch.device("cpu")
        else:
            self._device = torch.device(device)

        try:
            # Try loading with weights_only=False for PyTorch 2.6+ compatibility
            state_dict = torch.load(checkpoint_path, map_location=self._device, weights_only=False)
        except TypeError:
            # Fallback for older PyTorch versions
            state_dict = torch.load(checkpoint_path, map_location=self._device)

        # Handle different checkpoint formats
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            model.load_state_dict(state_dict["model_state_dict"])
        else:
            model.load_state_dict(state_dict)

        model = model.to(self._device)
        model.eval()

        self._model = model
        logger.info(f"CST-UNet model loaded successfully on {self._device}")
        return self._model

    @property
    def model(self):
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._model

    @property
    def device(self):
        if self._device is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        return self._device

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None


def get_model():
    """Dependency to get loaded model."""
    manager = ModelManager()
    return manager.model, manager.device
