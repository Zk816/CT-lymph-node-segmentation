#!/usr/bin/env python3

import argparse
import os
import sys
import yaml
import warnings
from pathlib import Path

# Suppress warnings
warnings.filterwarnings('ignore')

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trainers.detr_trainer import DETRTrainer


def load_config(config_name: str) -> dict:
    """Load DETR configuration from YAML file.

    Args:
        config_name: Name of configuration (e.g., 'detr_mediastinal')

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        KeyError: If config_name not found in YAML
    """
    config_path = PROJECT_ROOT / "configs" / "models" / "detection" / "detr.yaml"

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
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.lr is not None:
        config['training']['lr'] = args.lr
    if args.patience is not None:
        config['training']['patience'] = args.patience
    if args.device is not None:
        # Set CUDA_VISIBLE_DEVICES
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)

    return config


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Train DETR model for lymph node detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train DETR on mediastinal dataset
  python scripts/train_detr.py --config detr_mediastinal

  # Train with custom epochs and batch size
  python scripts/train_detr.py --config detr_mediastinal --epochs 100 --batch-size 8

  # Use specific GPU
  python scripts/train_detr.py --config detr_mediastinal --device 1

Available configurations:
  - detr_mediastinal: DETR on mediastinal lymph node dataset
  - detr_ver1: DETR on dataset ver1
  - detr_ver2: DETR on dataset ver2
        """
    )

    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Configuration name to use'
    )

    # Training parameters
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    parser.add_argument('--patience', type=int, help='Early stopping patience')
    parser.add_argument(
        '--device',
        type=str,
        help='CUDA device (e.g., 0, 1, "0,1")'
    )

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

    # Load and override config
    config = load_config(args.config)
    config = override_config(config, args)

    # Resolve paths
    exp_dir = Path(config['paths']['experiments_root']) / config['experiment_name']

    # Print configuration
    print("\n" + "=" * 80)
    print("DETR LYMPH NODE DETECTION TRAINING")
    print("=" * 80)
    print(f"Configuration: {args.config}")
    print(f"Experiment: {config['experiment_name']}")
    print(f"Model: {config['model']['pretrained_model']}")
    print(f"Train annotations: {config['paths']['train_annotations']}")
    print(f"Val annotations: {config['paths']['val_annotations']}")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Learning rate: {config['training']['lr']:.0e}")
    print(f"Backbone LR: {config['training']['lr_backbone']:.0e}")
    print(f"Patience: {config['training']['patience']}")
    print(f"Output: {exp_dir}")
    print("=" * 80)

    # Check if dry run
    if args.dry_run:
        print("\n[DRY RUN] Would train with above configuration")
        return

    # Create trainer and train
    trainer = DETRTrainer(config)
    model, history = trainer.train(exp_dir)

    print("\n" + "=" * 80)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"Best mAP: {trainer.best_mAP:.4f}")
    print(f"Results saved to: {exp_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
