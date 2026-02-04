"""Evaluate YOLO detection models.

This script evaluates trained YOLO models on the test set and computes detection metrics.
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))


def main():
    parser = argparse.ArgumentParser(description='Evaluate YOLO detection model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--version', type=str, required=True, help='Model configuration key (e.g., yolov8n_ver1)')
    parser.add_argument('--weights', type=str, help='Path to weights file (overrides config)')
    parser.add_argument('--data', type=str, help='Path to data.yaml (overrides config)')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        all_configs = yaml.safe_load(f)

    if args.version not in all_configs:
        print(f"Error: Configuration '{args.version}' not found in {args.config}")
        print(f"Available configurations: {list(all_configs.keys())}")
        sys.exit(1)

    config = all_configs[args.version]

    print("=" * 80)
    print(f"Evaluating YOLO - {args.version}")
    print("=" * 80)

    # Import YOLO
    from ultralytics import YOLO

    # Determine paths
    model_name = config['model']['name']
    dataset_label = config.get('dataset_label', args.version.split('_')[-1])

    # Get experiment directory
    exp_name = config.get('experiment_name')
    if exp_name:
        exp_dir = Path(config['paths']['experiments_root']) / exp_name
    else:
        from trainers.yolo_trainer import MODEL_ALIASES
        model_alias = MODEL_ALIASES.get(model_name, model_name)
        exp_dir = Path(config['paths']['experiments_root']) / f"{model_alias}_{dataset_label}"

    # Find best weights
    if args.weights:
        weights_path = Path(args.weights)
    else:
        # Try to find the latest best weights
        weights_dir = exp_dir / "weights"
        if not weights_dir.exists():
            print(f"Error: Weights directory not found: {weights_dir}")
            sys.exit(1)

        best_weights = list(weights_dir.glob("best_*.pt"))
        if not best_weights:
            # Try runs directory
            runs_dir = exp_dir / "runs"
            if runs_dir.exists():
                # Get latest training run
                train_runs = sorted(runs_dir.glob("*/"))
                if train_runs:
                    weights_path = train_runs[-1] / "weights" / "best.pt"
                    if not weights_path.exists():
                        print(f"Error: No best.pt found in latest run: {train_runs[-1]}")
                        sys.exit(1)
                else:
                    print(f"Error: No training runs found in {runs_dir}")
                    sys.exit(1)
            else:
                print(f"Error: No weights found in {weights_dir}")
                sys.exit(1)
        else:
            # Use the latest best weights
            weights_path = sorted(best_weights)[-1]

    if not weights_path.exists():
        print(f"Error: Weights file not found: {weights_path}")
        sys.exit(1)

    # Get data.yaml path
    if args.data:
        data_yaml = Path(args.data)
    else:
        data_yaml = Path(config['paths']['data_yaml'])

    if not data_yaml.exists():
        print(f"Error: Data config not found: {data_yaml}")
        sys.exit(1)

    print(f"Model:       {model_name}")
    print(f"Weights:     {weights_path}")
    print(f"Data:        {data_yaml}")
    print(f"Output:      {exp_dir}")
    print("=" * 80)

    # Load model
    model = YOLO(str(weights_path))

    # Run validation
    print("\nRunning validation...")
    results = model.val(
        data=str(data_yaml),
        imgsz=config['training'].get('imgsz', 640),
        batch=config['training'].get('batch', 16),
        conf=0.001,  # Low threshold to get full precision-recall curve
        iou=0.5,
        device=config['training'].get('device', 'cuda:1'),
        plots=True,
        save_json=True,
        verbose=True
    )

    # Extract metrics
    metrics = {
        'mAP50': float(results.box.map50),
        'mAP50-95': float(results.box.map),
        'precision': float(results.box.mp),
        'recall': float(results.box.mr),
        'fitness': float(results.fitness),
    }

    # Per-class metrics if available
    if hasattr(results.box, 'maps'):
        metrics['per_class_mAP50'] = [float(m) for m in results.box.maps]

    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"mAP@0.5:     {metrics['mAP50']:.4f}")
    print(f"mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"Fitness:     {metrics['fitness']:.4f}")
    print("=" * 80)

    # Save results
    eval_dir = exp_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results_summary = {
        'model': model_name,
        'dataset': dataset_label,
        'weights': str(weights_path),
        'data_yaml': str(data_yaml),
        'timestamp': timestamp,
        'metrics': metrics,
        'config': config
    }

    # Save summary
    summary_path = eval_dir / f"evaluation_{timestamp}.json"
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2)

    # Save as latest
    latest_path = eval_dir / "latest_evaluation.json"
    with open(latest_path, 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(f"\nResults saved to:")
    print(f"  - {summary_path}")
    print(f"  - {latest_path}")
    print(f"\nValidation plots saved to: {exp_dir / 'runs'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
