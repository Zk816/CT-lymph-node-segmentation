"""Evaluate DETR detection models.

This script evaluates trained DETR models on the test set and computes detection metrics.
"""

import os
import sys
import json
import yaml
import argparse
import torch
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

from transformers import DetrImageProcessor, DetrForObjectDetection
from datasets.detection_dataset import DETRDataset, collate_fn
from utils.detection_metrics import evaluate_model


def main():
    parser = argparse.ArgumentParser(description='Evaluate DETR detection model')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--version', type=str, required=True, help='Model configuration key (e.g., detr_ver1)')
    parser.add_argument('--weights', type=str, help='Path to weights directory (overrides config)')
    parser.add_argument('--test-json', type=str, help='Path to test annotations (overrides config)')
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
    print(f"Evaluating DETR - {args.version}")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Determine paths
    dataset_label = config.get('dataset_label', args.version.split('_')[-1])

    # Get experiment directory
    exp_name = config.get('experiment_name', f"detr_{dataset_label}")
    exp_dir = Path(config['paths']['experiments_root']) / exp_name

    # Find best weights
    if args.weights:
        weights_dir = Path(args.weights)
    else:
        weights_dir = exp_dir / "weights" / "best_model"

    if not weights_dir.exists():
        print(f"Error: Weights directory not found: {weights_dir}")
        print(f"Expected structure: {exp_dir}/weights/best_model/")
        sys.exit(1)

    # Get test annotations path
    if args.test_json:
        test_json = Path(args.test_json)
    else:
        test_json = Path(config['paths']['test_annotations'])

    if not test_json.exists():
        print(f"Error: Test annotations not found: {test_json}")
        sys.exit(1)

    print(f"Weights:     {weights_dir}")
    print(f"Test data:   {test_json}")
    print(f"Output:      {exp_dir}")
    print("=" * 80)

    # Load model and processor
    print("\nLoading model...")
    processor = DetrImageProcessor.from_pretrained(str(weights_dir))
    model = DetrForObjectDetection.from_pretrained(str(weights_dir))
    model.to(device)
    model.eval()

    print(f"Model loaded from: {weights_dir}")

    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = DETRDataset(
        str(test_json),
        processor,
        augment=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training'].get('batch_size', 8),
        shuffle=False,
        num_workers=config['training'].get('num_workers', 4),
        collate_fn=collate_fn,
        pin_memory=True
    )

    print(f"Test samples: {len(test_dataset)}")

    # Run evaluation
    print("\n" + "=" * 80)
    print("RUNNING EVALUATION")
    print("=" * 80)

    iou_threshold = config['training'].get('iou_threshold', 0.5)
    eval_results = evaluate_model(
        model,
        test_loader,
        device,
        iou_threshold=iou_threshold,
        verbose=True
    )

    # Get metrics at best threshold
    best_thresh = eval_results['best_threshold']
    best_metrics = eval_results['threshold_results'][best_thresh]

    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"mAP@{iou_threshold}:    {eval_results['mAP']:.4f}")
    print(f"\nBEST THRESHOLD: {best_thresh:.2f}")
    print(f"Precision:   {best_metrics['precision']:.4f}")
    print(f"Recall:      {best_metrics['recall']:.4f}")
    print(f"F1-Score:    {best_metrics['f1']:.4f}")
    print(f"TP/FP/FN:    {best_metrics['tp']}/{best_metrics['fp']}/{best_metrics['fn']}")
    print("\n" + "=" * 80)

    # Print threshold sweep results
    print("\nThreshold Sweep Results:")
    print("-" * 80)
    print(f"{'Threshold':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'TP/FP/FN'}")
    print("-" * 80)
    for thresh in sorted(eval_results['threshold_results'].keys()):
        m = eval_results['threshold_results'][thresh]
        print(f"{thresh:<12.2f} {m['precision']:<12.4f} {m['recall']:<12.4f} "
              f"{m['f1']:<12.4f} {m['tp']}/{m['fp']}/{m['fn']}")
    print("=" * 80)

    # Save results
    eval_dir = exp_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results_summary = {
        'model': config['model']['name'],
        'dataset': dataset_label,
        'weights': str(weights_dir),
        'test_annotations': str(test_json),
        'timestamp': timestamp,
        'iou_threshold': iou_threshold,
        'mAP': eval_results['mAP'],
        'best_threshold': best_thresh,
        'best_metrics': best_metrics,
        'threshold_results': {
            str(k): v for k, v in eval_results['threshold_results'].items()
        },
        'score_stats': eval_results['score_stats'],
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

    # Save detailed threshold results
    threshold_path = eval_dir / f"threshold_sweep_{timestamp}.json"
    with open(threshold_path, 'w') as f:
        json.dump({
            'threshold_results': {
                str(k): v for k, v in eval_results['threshold_results'].items()
            },
            'score_stats': eval_results['score_stats']
        }, f, indent=2)

    print(f"\nResults saved to:")
    print(f"  - {summary_path}")
    print(f"  - {latest_path}")
    print(f"  - {threshold_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
