#!/usr/bin/env python3
"""
Full Validation Pipeline for All Models.

Runs complete statistical validation for all specified models:
1. Multi-seed training (5 seeds, fixed train/val/test split)
2. Evaluate each run on the fixed test set
3. Aggregate results with mean ± std and confidence intervals
4. Compare all models with statistical significance tests

This script orchestrates the entire validation process and can be run
overnight to train all models with multiple seeds.

Usage:
    # Run validation for all models with 5 seeds
    python scripts/validation/run_full_validation.py \
        --models cst unet transunet swin_unet unetplusplus \
        --version ver1 \
        --n-seeds 5

    # Run only specific models
    python scripts/validation/run_full_validation.py \
        --models cst unet \
        --version ver1 \
        --n-seeds 3

    # Skip training and only compare existing results
    python scripts/validation/run_full_validation.py \
        --models cst unet transunet swin_unet unetplusplus \
        --version ver1 \
        --compare-only
"""

import os
import sys
import json
import yaml
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import List

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

from validation.aggregator import ResultsAggregator


def run_multi_seed_training(
    model: str,
    version: str,
    n_seeds: int,
    seeds: List[int],
    skip_existing: bool = True
) -> bool:
    """Run multi-seed training for a model."""
    print(f"\n{'#'*80}")
    print(f"# TRAINING: {model.upper()}")
    print(f"{'#'*80}")

    script_path = Path(__file__).parent / "run_multi_seed_training.py"

    cmd = [
        sys.executable, str(script_path),
        "--model", model,
        "--version", version,
        "--n-seeds", str(n_seeds),
    ]

    if seeds:
        cmd.extend(["--seeds"] + [str(s) for s in seeds])

    if skip_existing:
        cmd.append("--skip-existing")

    try:
        result = subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Training failed for {model}: {e}")
        return False


def run_model_comparison(
    models: List[str],
    version: str,
    results_dir: str,
    output_dir: str
) -> bool:
    """Run model comparison with statistical tests."""
    print(f"\n{'#'*80}")
    print(f"# MODEL COMPARISON")
    print(f"{'#'*80}")

    script_path = Path(__file__).parent / "compare_models.py"

    output_path = Path(output_dir) / f"model_comparison_{version}.json"

    cmd = [
        sys.executable, str(script_path),
        "--results-dir", results_dir,
        "--models", *models,
        "--version", version,
        "--mode", "multi_seed",
        "--output", str(output_path),
        "--latex"
    ]

    try:
        result = subprocess.run(cmd, check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Comparison failed: {e}")
        return False


def generate_final_report(
    models: List[str],
    version: str,
    results_dir: str,
    output_dir: str
):
    """Generate final validation report."""
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        'version': version,
        'models': models,
        'timestamp': datetime.now().isoformat(),
        'model_results': {}
    }

    # Load results for each model
    for model in models:
        model_dir = results_dir / model / "multi_seed" / version

        if not model_dir.exists():
            print(f"Warning: No results found for {model}")
            continue

        aggregator = ResultsAggregator()

        # Load all seed results
        for seed_dir in sorted(model_dir.glob("seed_*")):
            eval_file = seed_dir / "evaluation" / "evaluation_summary.json"
            if eval_file.exists():
                seed = int(seed_dir.name.split('_')[1])
                aggregator.add_run_from_file(str(eval_file), run_id=f"{model}_seed{seed}", seed=seed)

        if len(aggregator.runs) > 0:
            report['model_results'][model] = aggregator.aggregate()

    # Save final report
    report_path = output_dir / f"final_validation_report_{version}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nFinal report saved to: {report_path}")

    # Print summary
    print(f"\n{'='*80}")
    print("FINAL VALIDATION SUMMARY")
    print(f"{'='*80}")

    print(f"\n{'Model':<15} {'Patient Dice':<25} {'Patient IoU':<25}")
    print("-" * 65)

    for model in models:
        if model in report['model_results']:
            results = report['model_results'][model]
            patient_level = results.get('patient_level', {})

            dice = patient_level.get('dice', {})
            iou = patient_level.get('iou', {})

            dice_str = dice.get('formatted', 'N/A') if dice else 'N/A'
            iou_str = iou.get('formatted', 'N/A') if iou else 'N/A'

            print(f"{model.upper():<15} {dice_str:<25} {iou_str:<25}")
        else:
            print(f"{model.upper():<15} {'No results':<25} {'No results':<25}")


def main():
    parser = argparse.ArgumentParser(description='Full validation pipeline for all models')
    parser.add_argument('--models', type=str, nargs='+',
                        default=['cst', 'unet', 'unetplusplus', 'transunet', 'swin_unet'],
                        help='Models to validate')
    parser.add_argument('--version', type=str, default='ver1', choices=['ver1', 'ver2'],
                        help='Dataset version')
    parser.add_argument('--n-seeds', type=int, default=5,
                        help='Number of random seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Specific seeds to use')
    parser.add_argument('--results-dir', type=str, default='experiments',
                        help='Base results directory')
    parser.add_argument('--output-dir', type=str, default='experiments/validation_reports',
                        help='Output directory for reports')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                        help='Skip models with existing results')
    parser.add_argument('--compare-only', action='store_true',
                        help='Skip training, only run comparison')
    parser.add_argument('--train-only', action='store_true',
                        help='Only train, skip comparison')
    args = parser.parse_args()

    # Default seeds
    if args.seeds is None:
        seeds = [42, 123, 456, 789, 1024][:args.n_seeds]
    else:
        seeds = args.seeds

    print(f"{'#'*80}")
    print(f"# FULL VALIDATION PIPELINE")
    print(f"{'#'*80}")
    print(f"Models: {args.models}")
    print(f"Version: {args.version}")
    print(f"Seeds: {seeds}")
    print(f"Results directory: {args.results_dir}")
    print(f"Output directory: {args.output_dir}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run training for each model (unless compare-only)
    if not args.compare_only:
        successful_models = []
        for model in args.models:
            success = run_multi_seed_training(
                model=model,
                version=args.version,
                n_seeds=args.n_seeds,
                seeds=seeds,
                skip_existing=args.skip_existing
            )
            if success:
                successful_models.append(model)

        print(f"\nSuccessfully trained: {successful_models}")

    # Run model comparison (unless train-only)
    if not args.train_only:
        run_model_comparison(
            models=args.models,
            version=args.version,
            results_dir=args.results_dir,
            output_dir=str(output_dir)
        )

        # Generate final report
        generate_final_report(
            models=args.models,
            version=args.version,
            results_dir=args.results_dir,
            output_dir=str(output_dir)
        )

    print(f"\n{'='*80}")
    print("VALIDATION COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()