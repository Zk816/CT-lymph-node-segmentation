import gc
import json
import os
import shutil
import torch
from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple


MODEL_ALIASES = {
    "yolov8n": "yolo8n",
    "yolov8s": "yolo8",
    "yolov8m": "yolo8m",
    "yolov8l": "yolo8l",
    "yolo11n": "yolo11n",
    "yolo11s": "yolo11s",
    "yolo11m": "yolo11m",
}


def device_index(device: str) -> Optional[int]:
    """Extract device index from device string."""
    device = (device or "").strip()
    if not device:
        return None
    if device.isdigit():
        return int(device)
    if device.lower().startswith("cuda:"):
        suffix = device.split(":", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    return None


def normalize_device(device: str | None) -> str:
    """Normalize device string to cuda:X format."""
    device = (device or "").strip()
    if not device:
        return "cuda:1"
    idx = device_index(device)
    if idx is not None:
        return f"cuda:{idx}"
    return device


def configure_device(device: str) -> Tuple[str, Optional[int]]:
    """Configure CUDA visible devices for training."""
    idx = device_index(device)
    if idx is None:
        return device, None
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
    return "cuda:0", idx


def sanitize_metrics(metrics: Mapping) -> Dict[str, float]:
    """Convert metrics dictionary to contain only float values."""
    cleaned: Dict[str, float] = {}
    for key, value in metrics.items():
        try:
            cleaned[key] = float(value)
        except (TypeError, ValueError):
            continue
    return cleaned


def prepare_experiment_dirs(
    base_dir: Path,
    model_key: str,
    dataset_label: str,
    experiment_name: str | None = None,
) -> Dict[str, Path]:
    """Prepare experiment directory structure."""
    if experiment_name:
        experiment_dir = base_dir / experiment_name
    else:
        model_alias = MODEL_ALIASES.get(model_key, model_key)
        experiment_dir = base_dir / f"{model_alias}_{dataset_label}"

    runs_dir = experiment_dir / "runs"
    weights_dir = experiment_dir / "weights"
    logs_dir = experiment_dir / "logs"

    for path in (experiment_dir, runs_dir, weights_dir, logs_dir):
        path.mkdir(parents=True, exist_ok=True)

    return {
        "experiment": experiment_dir,
        "runs": runs_dir,
        "weights": weights_dir,
        "logs": logs_dir,
    }


class YOLOTrainer:
    """YOLO training wrapper.

    Handles YOLO model training using the Ultralytics library while
    maintaining consistent experiment structure and logging.
    """

    def __init__(self, config: Dict):
        """Initialize YOLO trainer.

        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.model_key = config['model']['name']
        self.device = config['training']['device']
        self.experiment_name = config.get('experiment_name')

    def train(
        self,
        weight_path: Path,
        data_yaml: Path,
        base_dir: Path,
        dataset_label: str,
    ) -> Dict[str, float]:
        """Train YOLO model.

        Args:
            weight_path: Path to pretrained weights
            data_yaml: Path to YOLO dataset YAML file
            base_dir: Base directory for experiments
            dataset_label: Dataset version label (e.g., "ver1")

        Returns:
            Dictionary of training metrics

        Raises:
            FileNotFoundError: If data_yaml doesn't exist
        """
        if not data_yaml.exists():
            raise FileNotFoundError(f"Dataset yaml not found: {data_yaml}")

        # Prepare experiment directories
        dirs = prepare_experiment_dirs(
            base_dir, self.model_key, dataset_label, self.experiment_name
        )
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Configure device
        effective_device, physical_idx = configure_device(self.device)

        # Import here to avoid unnecessary dependencies
        from ultralytics import YOLO

        # Clean up GPU memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Set CUDA device
        if torch.cuda.is_available():
            target_idx = 0 if physical_idx is not None else torch.cuda.current_device()
            try:
                torch.cuda.set_device(target_idx)
            except RuntimeError as exc:
                print(f"Warning: unable to set CUDA device {target_idx}: {exc}")

        # Load model
        if weight_path.exists():
            model_source = str(weight_path)
        else:
            print(
                f"Weights missing at {weight_path}. "
                f"Will initialize from '{self.model_key}' via Ultralytics hub."
            )
            model_source = self.model_key

        model = YOLO(model_source)

        # Prepare training arguments
        train_kwargs = {
            "data": str(data_yaml),
            "epochs": self.config['training']['epochs'],
            "imgsz": self.config['training']['imgsz'],
            "batch": self.config['training']['batch'],
            "device": effective_device,
            "workers": self.config['training']['workers'],
            "optimizer": self.config['training']['optimizer'],
            "lr0": self.config['training']['lr0'],
            "momentum": self.config['training']['momentum'],
            "weight_decay": self.config['training']['weight_decay'],
            "warmup_epochs": self.config['training']['warmup_epochs'],
            "patience": self.config['training']['patience'],
            "project": str(dirs["runs"]),
            "name": run_stamp,
            "exist_ok": True,
            "save": True,
            "verbose": True,
            "plots": True,
            "val": True,
        }

        # Add augmentation parameters
        augment = self.config.get('augmentation', {})
        train_kwargs.update(augment)

        # Print training info
        print(f"\nTraining {self.model_key} on {dataset_label}")
        print(f"  data: {data_yaml}")
        print(f"  weights: {weight_path}")
        print(f"  output: {dirs['experiment']}")
        if physical_idx is not None:
            print(f"  device: {effective_device} (physical GPU {physical_idx})")
        else:
            print(f"  device: {effective_device}")

        # Train model
        results = model.train(**train_kwargs)

        # Extract metrics
        metrics = sanitize_metrics(getattr(results, "results_dict", {}))
        save_dir = Path(getattr(results, "save_dir", dirs["runs"] / run_stamp))

        # Copy best weights
        best_weights_src = save_dir / "weights" / "best.pt"
        best_weights_dst = dirs["weights"] / f"best_{run_stamp}.pt"
        if best_weights_src.exists():
            shutil.copy(best_weights_src, best_weights_dst)

        # Save training summary
        summary = {
            "model": self.model_key,
            "weights": str(weight_path),
            "dataset": dataset_label,
            "data_yaml": str(data_yaml),
            "run_name": run_stamp,
            "save_dir": str(save_dir),
            "best_weights": str(best_weights_dst) if best_weights_dst.exists() else "",
            "metrics": metrics,
            "train_kwargs": train_kwargs,
            "timestamp": run_stamp,
        }

        summary_path = dirs["logs"] / f"{run_stamp}.json"
        with open(summary_path, "w") as handle:
            json.dump(summary, handle, indent=2)

        latest_path = dirs["logs"] / "latest.json"
        with open(latest_path, "w") as handle:
            json.dump(summary, handle, indent=2)

        print(f"  mAP50: {metrics.get('metrics/mAP50(B)', 0.0):.4f}")
        print(f"  log: {summary_path}")

        return metrics