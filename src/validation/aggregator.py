"""
Results Aggregator for Multi-Run Experiments.

Collects evaluation results from multiple training runs (different seeds or folds)
and computes aggregated statistics including mean, std, and confidence intervals.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Union
from collections import defaultdict
from datetime import datetime

from .statistics import (
    compute_mean_std,
    compute_confidence_interval,
    bootstrap_confidence_interval,
    format_metric_with_ci
)


class ResultsAggregator:
    """
    Aggregates evaluation results from multiple training runs.

    Supports:
    - Multiple random seeds (same train/val/test split, different initialization)
    - K-fold cross-validation results
    - Combined seed x fold experiments

    Maintains the existing evaluation structure:
    - Slice-level metrics
    - Patient-level metrics
    - Size-stratified metrics
    """

    def __init__(self):
        """Initialize the aggregator."""
        self.runs = []
        self.run_metadata = []

    def add_run(
        self,
        results: Dict,
        run_id: str,
        seed: Optional[int] = None,
        fold: Optional[int] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Add results from a single training run.

        Args:
            results: Evaluation results dictionary with slice_level, patient_level,
                     size_stratified, patient_metrics, slice_metrics
            run_id: Unique identifier for this run
            seed: Random seed used for this run
            fold: Fold number (for cross-validation)
            metadata: Additional metadata (training time, checkpoint path, etc.)
        """
        run_info = {
            'run_id': run_id,
            'seed': seed,
            'fold': fold,
            'results': results,
            'metadata': metadata or {}
        }
        self.runs.append(run_info)
        self.run_metadata.append({
            'run_id': run_id,
            'seed': seed,
            'fold': fold,
            **run_info['metadata']
        })

    def add_run_from_file(
        self,
        results_path: str,
        run_id: Optional[str] = None,
        seed: Optional[int] = None,
        fold: Optional[int] = None
    ):
        """
        Add results from a saved JSON file.

        Args:
            results_path: Path to evaluation_summary.json or similar
            run_id: Unique identifier (defaults to filename)
            seed: Random seed used
            fold: Fold number
        """
        results_path = Path(results_path)

        if run_id is None:
            run_id = results_path.stem

        with open(results_path) as f:
            results = json.load(f)

        # Try to extract seed/fold from path if not provided
        if seed is None and 'seed' in results_path.parts[-3]:
            try:
                seed = int(results_path.parts[-3].split('_')[-1])
            except (ValueError, IndexError):
                pass

        if fold is None and 'fold' in results_path.parts[-3]:
            try:
                fold = int(results_path.parts[-3].split('_')[-1])
            except (ValueError, IndexError):
                pass

        self.add_run(
            results=results,
            run_id=run_id,
            seed=seed,
            fold=fold,
            metadata={'source_path': str(results_path)}
        )

    def _extract_metrics(
        self,
        level: str = 'patient_level'
    ) -> Dict[str, List[float]]:
        """
        Extract metric values across all runs for a given level.

        Args:
            level: 'slice_level', 'patient_level', or size bin like '<10mm'

        Returns:
            Dictionary mapping metric names to lists of values
        """
        metrics = defaultdict(list)

        for run in self.runs:
            results = run['results']

            if level in ['slice_level', 'patient_level']:
                level_results = results.get(level, {})
            else:
                # Size-stratified level
                level_results = results.get('size_stratified', {}).get(level, {})

            for metric_name, value in level_results.items():
                if isinstance(value, (int, float)) and metric_name not in ['num_slices', 'num_patients']:
                    metrics[metric_name].append(value)

        return dict(metrics)

    def aggregate(
        self,
        confidence_level: float = 0.95,
        use_bootstrap: bool = True
    ) -> Dict:
        """
        Compute aggregated statistics across all runs.

        Args:
            confidence_level: Confidence level for CI (default: 0.95)
            use_bootstrap: Use bootstrap CI in addition to parametric

        Returns:
            Dictionary with aggregated results at all levels
        """
        if len(self.runs) == 0:
            raise ValueError("No runs added to aggregator")

        aggregated = {
            'num_runs': len(self.runs),
            'seeds': [r['seed'] for r in self.runs if r['seed'] is not None],
            'folds': [r['fold'] for r in self.runs if r['fold'] is not None],
            'confidence_level': confidence_level,
            'aggregation_timestamp': datetime.now().isoformat(),
            'slice_level': {},
            'patient_level': {},
            'size_stratified': {},
            'run_metadata': self.run_metadata
        }

        # Aggregate slice-level metrics
        slice_metrics = self._extract_metrics('slice_level')
        aggregated['slice_level'] = self._aggregate_metrics(
            slice_metrics, confidence_level, use_bootstrap
        )

        # Aggregate patient-level metrics
        patient_metrics = self._extract_metrics('patient_level')
        aggregated['patient_level'] = self._aggregate_metrics(
            patient_metrics, confidence_level, use_bootstrap
        )

        # Aggregate size-stratified metrics
        for size_bin in ['<10mm', '10-15mm', '>15mm']:
            size_metrics = self._extract_metrics(size_bin)
            if size_metrics:
                aggregated['size_stratified'][size_bin] = self._aggregate_metrics(
                    size_metrics, confidence_level, use_bootstrap
                )

        # Add per-run details
        aggregated['per_run_results'] = self._get_per_run_summary()

        return aggregated

    def _aggregate_metrics(
        self,
        metrics: Dict[str, List[float]],
        confidence_level: float,
        use_bootstrap: bool
    ) -> Dict:
        """Aggregate a dictionary of metrics."""
        aggregated = {}

        for metric_name, values in metrics.items():
            if len(values) == 0:
                continue

            values = np.array(values)
            mean, std = compute_mean_std(values)
            _, ci_lower, ci_upper = compute_confidence_interval(values, confidence_level)

            metric_stats = {
                'mean': mean,
                'std': std,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'median': float(np.median(values)),
                'n_runs': len(values),
                'values': list(values),
                'formatted': format_metric_with_ci(mean, std, ci_lower, ci_upper)
            }

            if use_bootstrap:
                _, boot_lower, boot_upper = bootstrap_confidence_interval(
                    values, confidence_level
                )
                metric_stats['bootstrap_ci_lower'] = boot_lower
                metric_stats['bootstrap_ci_upper'] = boot_upper

            aggregated[metric_name] = metric_stats

        return aggregated

    def _get_per_run_summary(self) -> List[Dict]:
        """Get summary of each individual run."""
        summaries = []

        for run in self.runs:
            summary = {
                'run_id': run['run_id'],
                'seed': run['seed'],
                'fold': run['fold'],
                'patient_level_dice': run['results'].get('patient_level', {}).get('dice'),
                'patient_level_iou': run['results'].get('patient_level', {}).get('iou'),
                'slice_level_dice': run['results'].get('slice_level', {}).get('dice'),
                'slice_level_iou': run['results'].get('slice_level', {}).get('iou'),
            }
            summaries.append(summary)

        return summaries

    def get_metric_values(
        self,
        metric: str,
        level: str = 'patient_level'
    ) -> List[float]:
        """
        Get raw metric values across all runs.

        Args:
            metric: Metric name (e.g., 'dice', 'iou')
            level: Evaluation level

        Returns:
            List of metric values (one per run)
        """
        metrics = self._extract_metrics(level)
        return metrics.get(metric, [])

    def save(self, output_path: str):
        """Save aggregated results to JSON file."""
        aggregated = self.aggregate()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(aggregated, f, indent=2, default=str)

        print(f"Aggregated results saved to: {output_path}")

    def print_summary(self):
        """Print a formatted summary of aggregated results."""
        aggregated = self.aggregate()

        print("\n" + "=" * 80)
        print(f"AGGREGATED RESULTS ({aggregated['num_runs']} runs)")
        print("=" * 80)

        if aggregated['seeds']:
            print(f"Seeds: {aggregated['seeds']}")
        if aggregated['folds']:
            print(f"Folds: {aggregated['folds']}")

        print("\n" + "-" * 40)
        print("PATIENT-LEVEL METRICS (Mean ± Std)")
        print("-" * 40)
        for metric, stats in aggregated['patient_level'].items():
            print(f"  {metric.capitalize():12s}: {stats['formatted']}")

        print("\n" + "-" * 40)
        print("SLICE-LEVEL METRICS (Mean ± Std)")
        print("-" * 40)
        for metric, stats in aggregated['slice_level'].items():
            print(f"  {metric.capitalize():12s}: {stats['formatted']}")

        print("\n" + "-" * 40)
        print("SIZE-STRATIFIED METRICS (Dice)")
        print("-" * 40)
        for size_bin in ['<10mm', '10-15mm', '>15mm']:
            if size_bin in aggregated['size_stratified']:
                stats = aggregated['size_stratified'][size_bin].get('dice', {})
                if stats:
                    print(f"  {size_bin:10s}: {stats.get('formatted', 'N/A')}")

        print("\n" + "-" * 40)
        print("PER-RUN PATIENT-LEVEL DICE")
        print("-" * 40)
        for run in aggregated['per_run_results']:
            dice = run.get('patient_level_dice')
            if dice is not None:
                seed_info = f"seed={run['seed']}" if run['seed'] is not None else ""
                fold_info = f"fold={run['fold']}" if run['fold'] is not None else ""
                info = ", ".join(filter(None, [seed_info, fold_info]))
                print(f"  {run['run_id']}: {dice:.4f} ({info})")


def load_and_aggregate_results(
    results_dir: str,
    pattern: str = "**/evaluation_summary.json"
) -> ResultsAggregator:
    """
    Load all evaluation results from a directory and aggregate them.

    Args:
        results_dir: Root directory containing run results
        pattern: Glob pattern to find result files

    Returns:
        ResultsAggregator with all results loaded
    """
    results_dir = Path(results_dir)
    aggregator = ResultsAggregator()

    result_files = list(results_dir.glob(pattern))

    if not result_files:
        print(f"No result files found matching pattern: {pattern}")
        return aggregator

    print(f"Found {len(result_files)} result files")

    for result_file in sorted(result_files):
        # Try to extract run info from path
        run_id = result_file.parent.name
        aggregator.add_run_from_file(str(result_file), run_id=run_id)

    return aggregator


def aggregate_cv_results(
    cv_results_dir: str,
    model_name: str
) -> Dict:
    """
    Aggregate cross-validation results for a single model.

    Args:
        cv_results_dir: Directory containing fold_0, fold_1, ... subdirectories
        model_name: Name of the model

    Returns:
        Aggregated results dictionary
    """
    cv_dir = Path(cv_results_dir)
    aggregator = ResultsAggregator()

    # Find all fold directories
    fold_dirs = sorted(cv_dir.glob("fold_*"))

    for fold_dir in fold_dirs:
        fold_num = int(fold_dir.name.split('_')[1])

        # Look for evaluation results
        eval_file = fold_dir / "evaluation" / "evaluation_summary.json"
        if not eval_file.exists():
            eval_file = fold_dir / "evaluation_summary.json"

        if eval_file.exists():
            aggregator.add_run_from_file(
                str(eval_file),
                run_id=f"{model_name}_fold{fold_num}",
                fold=fold_num
            )

    if len(aggregator.runs) == 0:
        raise ValueError(f"No evaluation results found in {cv_results_dir}")

    return aggregator.aggregate()


def aggregate_multi_seed_results(
    experiment_dir: str,
    model_name: str,
    seeds: List[int]
) -> Dict:
    """
    Aggregate results from multiple random seeds.

    Expects directory structure:
    experiment_dir/
        seed_42/evaluation/evaluation_summary.json
        seed_123/evaluation/evaluation_summary.json
        ...

    Args:
        experiment_dir: Base experiment directory
        model_name: Name of the model
        seeds: List of seeds used

    Returns:
        Aggregated results dictionary
    """
    exp_dir = Path(experiment_dir)
    aggregator = ResultsAggregator()

    for seed in seeds:
        seed_dir = exp_dir / f"seed_{seed}"
        eval_file = seed_dir / "evaluation" / "evaluation_summary.json"

        if not eval_file.exists():
            eval_file = seed_dir / "evaluation_summary.json"

        if eval_file.exists():
            aggregator.add_run_from_file(
                str(eval_file),
                run_id=f"{model_name}_seed{seed}",
                seed=seed
            )
        else:
            print(f"Warning: No results found for seed {seed}")

    if len(aggregator.runs) == 0:
        raise ValueError(f"No evaluation results found in {experiment_dir}")

    return aggregator.aggregate()
