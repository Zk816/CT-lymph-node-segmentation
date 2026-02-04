#!/usr/bin/env python3
"""
Multi-Seed Training Script for Statistical Validation.

Runs multiple training iterations with different random seeds on the SAME
fixed train/val/test split. This measures the variance due to random
initialization only.

Usage:
    python scripts/validation/run_multi_seed_training.py \
        --model cst \
        --version ver1 \
        --n-seeds 5 \
        --seeds 42 123 456 789 1024

Available models: cst, unet, unetplusplus, transunet, swin_unet
"""

import os
import sys
import json
import yaml
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

from utils import SegmentationDataset
from evaluation import SegmentationEvaluator
from validation import ResultsAggregator


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_model_components(model_name: str, config: dict, device: torch.device):
    """Get model, criterion, transforms based on model name."""
    from utils.losses import SegmentationLoss
    from utils.transforms import get_train_transforms, get_val_transforms

    train_transforms = get_train_transforms(config)
    val_transforms = get_val_transforms(config)

    if model_name == 'cst':
        from models.segmentation.cst import CSTUNet
        from trainers.cst_trainer import CSTTrainer

        model = CSTUNet(
            num_slices=config["model"]["num_slices"],
            base_channels=config["model"]["base_channels"],
            hidden_dim=config["model"]["hidden_dim"],
            transformer_layers=config["model"]["transformer_layers"],
            num_heads=config["model"]["num_heads"],
        ).to(device)

        criterion = SegmentationLoss(
            focal_weight=config["training"]["focal_weight"],
            dice_weight=config["training"]["dice_weight"],
            focal_alpha=config["training"]["focal_alpha"],
            focal_gamma=config["training"]["focal_gamma"],
            dice_smooth=config["training"]["dice_smooth"],
        )

        def create_trainer(model, criterion, optimizer, scheduler, device, config):
            return CSTTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                config=config,
                consistency_weight=config["training"]["consistency_weight"],
            )

        return model, criterion, train_transforms, val_transforms, create_trainer

    elif model_name == 'unet':
        from models.segmentation.unet import create_unet
        from trainers.unet_trainer import UNetTrainer

        model = create_unet(
            encoder_name=config["model"]["encoder_name"],
            encoder_weights=config["model"]["encoder_weights"],
            in_channels=config["model"]["in_channels"],
            classes=config["model"]["classes"],
        ).to(device)

        criterion = SegmentationLoss()

        def create_trainer(model, criterion, optimizer, scheduler, device, config):
            return UNetTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                config=config,
            )

        return model, criterion, train_transforms, val_transforms, create_trainer

    elif model_name == 'unetplusplus':
        from models.segmentation.unetplusplus import create_unetplusplus
        from trainers.unetplusplus_trainer import UNetPlusPlusTrainer

        model = create_unetplusplus(
            encoder_name=config["model"]["encoder_name"],
            encoder_weights=config["model"]["encoder_weights"],
            in_channels=config["model"]["in_channels"],
            classes=config["model"]["classes"],
        ).to(device)

        criterion = SegmentationLoss()

        def create_trainer(model, criterion, optimizer, scheduler, device, config):
            return UNetPlusPlusTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                config=config,
            )

        return model, criterion, train_transforms, val_transforms, create_trainer

    elif model_name == 'transunet':
        from models.segmentation.transunet import create_transunet
        from trainers.unet_trainer import UNetTrainer

        model = create_transunet(
            img_size=config["model"]["img_size"],
            in_channels=config["model"]["in_chans"],
            num_classes=config["model"]["num_classes"],
            vit_name=config["model"]["vit_name"]
        ).to(device)

        criterion = SegmentationLoss()

        def create_trainer(model, criterion, optimizer, scheduler, device, config):
            return UNetTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                config=config,
            )

        return model, criterion, train_transforms, val_transforms, create_trainer

    elif model_name == 'swin_unet':
        from models.segmentation.swin_unet import create_swin_unet
        from trainers.swin_unet_trainer import SwinUNetTrainer

        model = create_swin_unet(
            img_size=config["model"]["img_size"],
            in_channels=config["model"]["in_channels"],
            num_classes=config["model"]["num_classes"],
        ).to(device)

        criterion = SegmentationLoss()

        def create_trainer(model, criterion, optimizer, scheduler, device, config):
            return SwinUNetTrainer(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                config=config,
            )

        return model, criterion, train_transforms, val_transforms, create_trainer

    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_single_run(
    model_name: str,
    config: dict,
    device: torch.device,
    exp_dir: str,
    seed: int
):
    """Train a single run with the given seed."""
    set_seed(seed)

    # Load annotations
    with open(config["paths"]["train_annotations"]) as f:
        train_annotations = json.load(f)
    with open(config["paths"]["val_annotations"]) as f:
        val_annotations = json.load(f)

    # Get model components
    model, criterion, train_transforms, val_transforms, create_trainer = \
        get_model_components(model_name, config, device)

    # Create datasets
    train_dataset = SegmentationDataset(train_annotations, transform=train_transforms)
    val_dataset = SegmentationDataset(val_annotations, transform=val_transforms)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
    )

    # Setup optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    # Create trainer
    trainer = create_trainer(model, criterion, optimizer, scheduler, device, config)

    # Train
    print(f"\nStarting training (seed={seed})...")
    history = trainer.train(train_loader, val_loader, exp_dir)

    return model, history


def evaluate_run(
    model_name: str,
    config: dict,
    device: torch.device,
    exp_dir: str
) -> dict:
    """Evaluate a trained model using the existing SegmentationEvaluator."""
    # Load test annotations
    with open(config["paths"]["test_annotations"]) as f:
        test_annotations = json.load(f)

    # Load trained model
    checkpoint_path = os.path.join(exp_dir, "weights", "best_model.pth")

    # Recreate model architecture
    model, _, _, _, _ = get_model_components(model_name, config, device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # Create evaluator
    evaluator = SegmentationEvaluator(
        model=model,
        device=device,
        config=config,
        pixel_spacing_mm=1.0
    )

    # Run evaluation
    results = evaluator.evaluate(
        test_annotations,
        threshold=config["evaluation"]["threshold"]
    )

    # Save results
    eval_dir = os.path.join(exp_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    with open(os.path.join(eval_dir, "evaluation_summary.json"), "w") as f:
        json.dump({
            'slice_level': results['slice_level'],
            'patient_level': results['patient_level'],
            'size_stratified': results['size_stratified'],
            'threshold': config["evaluation"]["threshold"],
            'pixel_spacing_mm': 1.0,
        }, f, indent=2)

    with open(os.path.join(eval_dir, "patient_metrics.json"), "w") as f:
        json.dump(results['patient_metrics'], f, indent=2)

    print(f"\nTest Results (Patient-Level):")
    print(f"  Dice: {results['patient_level']['dice']:.4f}")
    print(f"  IoU:  {results['patient_level']['iou']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Multi-seed training for statistical validation')
    parser.add_argument('--model', type=str, required=True,
                        choices=['cst', 'unet', 'unetplusplus', 'transunet', 'swin_unet'],
                        help='Model to train')
    parser.add_argument('--version', type=str, default='ver1', choices=['ver1', 'ver2'],
                        help='Dataset version')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file (auto-detected if not provided)')
    parser.add_argument('--n-seeds', type=int, default=5,
                        help='Number of seeds to run')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Specific seeds to use (overrides --n-seeds)')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip runs that already have results')
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Only evaluate existing models, skip training')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Custom output directory (default: outputs/cross_val/{model}/{version})')
    args = parser.parse_args()

    # Auto-detect config path if not provided
    if args.config is None:
        config_map = {
            'cst': 'configs/training/segmentation/cst.yaml',
            'unet': 'configs/training/segmentation/unet.yaml',
            'unetplusplus': 'configs/training/segmentation/unetplusplus.yaml',
            'transunet': 'configs/training/segmentation/transunet.yaml',
            'swin_unet': 'configs/training/segmentation/swin_unet.yaml',
        }
        args.config = config_map[args.model]

    # Load config
    with open(args.config) as f:
        all_configs = yaml.safe_load(f)
    base_config = all_configs[args.version]

    # Set up seeds
    if args.seeds:
        seeds = args.seeds
    else:
        seeds = [42, 123, 456, 789, 1024][:args.n_seeds]

    # Create base experiment directory for multi-seed runs
    if args.output_dir:
        base_exp_dir = Path(args.output_dir)
    else:
        base_exp_dir = Path("outputs/cross_val") / args.model / args.version

    print(f"{'#'*80}")
    print(f"# MULTI-SEED TRAINING: {args.model.upper()}")
    print(f"# Version: {args.version}")
    print(f"# Seeds: {seeds}")
    print(f"# Output: {base_exp_dir}")
    print(f"{'#'*80}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    base_exp_dir.mkdir(parents=True, exist_ok=True)

    # Initialize aggregator
    aggregator = ResultsAggregator()

    # Run training for each seed
    for i, seed in enumerate(seeds):
        print(f"\n{'='*80}")
        print(f"[{i+1}/{len(seeds)}] SEED {seed}")
        print(f"{'='*80}")

        # Create seed-specific experiment directory
        exp_dir = base_exp_dir / f"seed_{seed}"
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "weights").mkdir(exist_ok=True)
        (exp_dir / "checkpoints").mkdir(exist_ok=True)
        (exp_dir / "plots").mkdir(exist_ok=True)
        (exp_dir / "evaluation").mkdir(exist_ok=True)

        # Check if results exist
        eval_path = exp_dir / "evaluation" / "evaluation_summary.json"
        if args.skip_existing and eval_path.exists():
            print(f"Results exist for seed {seed}, loading...")
            with open(eval_path) as f:
                results = json.load(f)
            aggregator.add_run(results, run_id=f"seed_{seed}", seed=seed)
            continue

        # Create seed-specific config
        config = base_config.copy()
        config['training']['seed'] = seed

        # Save config
        with open(exp_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)

        # Save seed info
        seed_info = {
            'seed': seed,
            'model': args.model,
            'version': args.version,
            'timestamp': datetime.now().isoformat()
        }
        with open(exp_dir / "seed_info.json", 'w') as f:
            json.dump(seed_info, f, indent=2)

        # Train (unless evaluate-only mode)
        if not args.evaluate_only:
            model, history = train_single_run(
                model_name=args.model,
                config=config,
                device=device,
                exp_dir=str(exp_dir),
                seed=seed
            )

        # Evaluate
        results = evaluate_run(
            model_name=args.model,
            config=config,
            device=device,
            exp_dir=str(exp_dir)
        )

        # Add to aggregator
        aggregator.add_run(
            results={
                'slice_level': results['slice_level'],
                'patient_level': results['patient_level'],
                'size_stratified': results['size_stratified'],
            },
            run_id=f"seed_{seed}",
            seed=seed
        )

    # Print and save aggregated results
    print("\n" + "="*80)
    print("AGGREGATED RESULTS")
    print("="*80)
    aggregator.print_summary()

    # Save aggregated results
    aggregator.save(base_exp_dir / "aggregated_results.json")

    print(f"\nAll results saved to: {base_exp_dir}")


if __name__ == "__main__":
    main()
