#!/usr/bin/env python3
"""Unified YOLO training script.

Trains YOLO models (v8/v11) for lymph node detection using configuration files.
Replaces yolo_ver1.py and yolo_ver2.py with a single unified script.

Usage:
    # Train YOLOv8n on dataset ver1
    python scripts/train_yolo.py --config yolov8n_ver1

    # Train YOLOv11n on dataset ver2
    python scripts/train_yolo.py --config yolo11n_ver2

    # Train multiple models
    python scripts/train_yolo.py --config yolov8n_ver1 yolo11n_ver1

    # Override parameters
    python scripts/train_yolo.py --config yolov8n_ver1 --epochs 100 --device cuda:0
"""

import argparse
import sys
import yaml
from pathlib import Path
from typing import List, Optional

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trainers.yolo_trainer import YOLOTrainer


def load_config(config_name: str) -> dict:
    """Load YOLO configuration from YAML file.

    Args:
        config_name: Name of configuration (e.g., 'yolov8n_ver1')

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        KeyError: If config_name not found in YAML
    """
    config_path = PROJECT_ROOT / "configs" / "models" / "detection" / "yolo.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        configs = yaml.safe_load(f)

    if config_name not in configs:
        available = [k for k in configs.keys() if not k.startswith('_')]
        raise KeyError(
            f"Configuration '{config_name}' not found. "
            f"Available configs: {', '.join(available)}"
        )

    return configs[config_name]


def override_config(config: dict, args: argparse.Namespace) -> dict:
    """Override config values with command-line arguments.

    Args:
        config: Base configuration dictionary
        args: Command-line arguments

    Returns:
        Updated configuration dictionary
    """
    # Override training parameters
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch is not None:
        config['training']['batch'] = args.batch
    if args.device is not None:
        config['training']['device'] = args.device
    if args.imgsz is not None:
        config['training']['imgsz'] = args.imgsz
    if args.patience is not None:
        config['training']['patience'] = args.patience
    if args.lr0 is not None:
        config['training']['lr0'] = args.lr0

    # Override augmentation parameters
    if args.mosaic is not None:
        config['augmentation']['mosaic'] = args.mosaic
    if args.fliplr is not None:
        config['augmentation']['fliplr'] = args.fliplr

    return config


def train_single_config(config_name: str, args: argparse.Namespace) -> None:
    """Train YOLO model with specified configuration.

    Args:
        config_name: Name of configuration to use
        args: Command-line arguments
    """
    # Load and override config
    config = load_config(config_name)
    config = override_config(config, args)

    # Resolve paths
    project_root = PROJECT_ROOT
    data_yaml = project_root / config['paths']['data_yaml']
    weights = project_root / config['paths']['weights']
    experiments_root = project_root / config['paths']['experiments_root']
    dataset_label = config['dataset_label']

    # Print configuration
    print("\n" + "=" * 80)
    print(f"Training Configuration: {config_name}")
    print("=" * 80)
    print(f"Model: {config['model']['name']}")
    print(f"Dataset: {dataset_label}")
    print(f"Data YAML: {data_yaml}")
    print(f"Weights: {weights}")
    print(f"Experiment: {config.get('experiment_name', 'auto')}")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Batch size: {config['training']['batch']}")
    print(f"Image size: {config['training']['imgsz']}")
    print(f"Device: {config['training']['device']}")
    print("=" * 80)

    # Check if dry run
    if args.dry_run:
        print("[DRY RUN] Would train with above configuration")
        return

    # Create trainer and train
    trainer = YOLOTrainer(config)
    metrics = trainer.train(
        weight_path=weights,
        data_yaml=data_yaml,
        base_dir=experiments_root,
        dataset_label=dataset_label
    )

    print("\nTraining completed!")
    print(f"Final mAP50: {metrics.get('metrics/mAP50(B)', 0.0):.4f}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Train YOLO models for lymph node detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train YOLOv8n on dataset ver1
  python scripts/train_yolo.py --config yolov8n_ver1

  # Train YOLOv11n on dataset ver2 with custom epochs
  python scripts/train_yolo.py --config yolo11n_ver2 --epochs 100

  # Train multiple models
  python scripts/train_yolo.py --config yolov8n_ver1 yolo11n_ver1

Available configurations:
  - yolov8n_ver1: YOLOv8 nano on dataset ver1
  - yolov8n_ver2: YOLOv8 nano on dataset ver2
  - yolo11n_ver1: YOLOv11 nano on dataset ver1
  - yolo11n_ver2: YOLOv11 nano on dataset ver2
        """
    )

    parser.add_argument(
        '--config',
        nargs='+',
        required=True,
        help='Configuration name(s) to use'
    )

    # Training parameters
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch', type=int, help='Batch size')
    parser.add_argument('--device', type=str, help='Device (e.g., cuda:0, cuda:1)')
    parser.add_argument('--imgsz', type=int, help='Image size')
    parser.add_argument('--patience', type=int, help='Early stopping patience')
    parser.add_argument('--lr0', type=float, help='Initial learning rate')

    # Augmentation parameters
    parser.add_argument('--mosaic', type=float, help='Mosaic augmentation probability')
    parser.add_argument('--fliplr', type=float, help='Horizontal flip probability')

    # Other options
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print configuration without training'
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    print("\n" + "=" * 80)
    print("YOLO LYMPH NODE DETECTION TRAINING")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Configurations to train: {', '.join(args.config)}")
    print("=" * 80)

    # Train each configuration
    for config_name in args.config:
        try:
            train_single_config(config_name, args)
        except Exception as e:
            print(f"\nError training {config_name}: {e}")
            if len(args.config) == 1:
                raise
            else:
                print("Continuing with next configuration...")
                continue

    print("\n" + "=" * 80)
    print("ALL TRAINING COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
