#!/usr/bin/env python3
"""
Create Patient-Level K-Fold Cross-Validation Splits.

Combines train and validation sets, then creates k-fold splits at the
patient level to prevent data leakage. The test set remains fixed.

Usage:
    python scripts/validation/create_cv_splits.py \
        --version ver1 \
        --n-folds 5 \
        --output-dir data/processed/ver1/cv_splits
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

from validation.cross_validation import (
    create_cv_splits,
    PatientKFoldSplitter,
    verify_no_patient_leakage
)


def main():
    parser = argparse.ArgumentParser(description='Create patient-level K-fold CV splits')
    parser.add_argument('--version', type=str, default='ver1', choices=['ver1', 'ver2'],
                        help='Dataset version')
    parser.add_argument('--n-folds', type=int, default=5,
                        help='Number of folds for cross-validation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for CV splits')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to data config (auto-detected if not provided)')
    args = parser.parse_args()

    # Auto-detect config path
    if args.config is None:
        # Try to find an existing training config to get paths
        config_path = f'configs/training/segmentation/cst.yaml'
        if not os.path.exists(config_path):
            config_path = f'configs/training/segmentation/unet.yaml'

    # Load config to get annotation paths
    with open(config_path) as f:
        all_configs = yaml.safe_load(f)
    config = all_configs[args.version]

    train_path = config['paths']['train_annotations']
    val_path = config['paths']['val_annotations']
    test_path = config['paths']['test_annotations']

    # Set output directory
    if args.output_dir is None:
        # Default: same directory as annotations with cv_splits subdirectory
        base_dir = Path(train_path).parent
        args.output_dir = base_dir / "cv_splits"

    output_dir = Path(args.output_dir)

    print(f"{'='*80}")
    print(f"CREATING {args.n_folds}-FOLD CROSS-VALIDATION SPLITS")
    print(f"{'='*80}")
    print(f"Version: {args.version}")
    print(f"Random seed: {args.seed}")
    print(f"Output directory: {output_dir}")
    print(f"\nSource files:")
    print(f"  Train: {train_path}")
    print(f"  Val:   {val_path}")
    print(f"  Test:  {test_path}")

    # Create CV splits
    split_info = create_cv_splits(
        train_annotations_path=train_path,
        val_annotations_path=val_path,
        output_dir=str(output_dir),
        n_splits=args.n_folds,
        random_state=args.seed,
        test_annotations_path=test_path
    )

    # Verify no patient leakage for each fold
    print(f"\n{'='*80}")
    print("VERIFYING NO PATIENT LEAKAGE")
    print(f"{'='*80}")

    for fold_info in split_info['folds']:
        fold = fold_info['fold']
        fold_dir = output_dir / f"fold_{fold}"

        with open(fold_dir / "train_annotations.json") as f:
            train_anns = json.load(f)
        with open(fold_dir / "val_annotations.json") as f:
            val_anns = json.load(f)

        test_anns = None
        test_path = fold_dir / "test_annotations.json"
        if test_path.exists():
            with open(test_path) as f:
                test_anns = json.load(f)

        try:
            verify_no_patient_leakage(train_anns, val_anns, test_anns)
            print(f"  Fold {fold}: OK")
        except AssertionError as e:
            print(f"  Fold {fold}: LEAKAGE DETECTED - {e}")

    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total train+val slices: {split_info['total_train_val_slices']}")
    print(f"Fixed test slices: {split_info['test_slices']}")
    print(f"\nFold distribution:")
    for fold_info in split_info['folds']:
        print(f"  Fold {fold_info['fold']}: "
              f"Train={fold_info['train_patients']} patients ({fold_info['train_slices']} slices), "
              f"Val={fold_info['val_patients']} patients ({fold_info['val_slices']} slices)")

    print(f"\nCV splits saved to: {output_dir}")
    print(f"Summary file: {output_dir / 'cv_split_summary.json'}")


if __name__ == "__main__":
    main()
