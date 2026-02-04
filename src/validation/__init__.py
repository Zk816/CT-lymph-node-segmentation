"""
Statistical Validation Module for Lymph Node Segmentation Experiments.

============================================================================
RECOMMENDED APPROACH FOR YOUR IEEE ACCESS PAPER:
============================================================================

Use MULTI-SEED TRAINING on your FIXED train/val/test splits:

    python scripts/validation/run_multi_seed_training.py \\
        --model cst \\
        --version ver1 \\
        --n-seeds 5 \\
        --seeds 42 123 456 789 2024

This will:
1. Train each model 5 times with different random seeds
2. Keep the SAME fixed train/val/test split (no data leakage)
3. Evaluate each run on the SAME fixed test set
4. Compute mean ± std and 95% confidence intervals
5. Allow fair comparison with other papers using same benchmark

Why NOT k-fold cross-validation:
- Different test set each fold → can't compare with other papers
- 5x more training time (expensive!)
- Your datasets already have published benchmark splits
- Reviewers expect fixed test sets for medical imaging benchmarks

============================================================================

This module provides:
- Statistical aggregation (mean ± std) across runs
- Confidence interval computation (parametric and bootstrap)
- Statistical significance testing (paired t-test, Wilcoxon)
- Effect size computation (Cohen's d)
- Patient-level split verification (no data leakage)
"""

from .statistics import (
    compute_confidence_interval,
    compute_mean_std,
    paired_ttest,
    wilcoxon_test,
    bootstrap_confidence_interval,
    cohens_d,
    compare_models,
    format_metric_with_ci,
)
from .cross_validation import (
    PatientSplitManager,
    VirtualKFoldSplitter,
    verify_no_patient_leakage,
    # Aliases
    PatientKFoldSplitter,
    create_cv_splits,
)
from .aggregator import ResultsAggregator
from .runner import MultiSeedRunner

__all__ = [
    # Statistics (MAIN USE)
    'compute_confidence_interval',
    'compute_mean_std',
    'paired_ttest',
    'wilcoxon_test',
    'bootstrap_confidence_interval',
    'cohens_d',
    'compare_models',
    'format_metric_with_ci',
    # Aggregation (MAIN USE)
    'ResultsAggregator',
    # Runner (MAIN USE)
    'MultiSeedRunner',
    # Patient-level utilities
    'PatientSplitManager',
    'verify_no_patient_leakage',
    # Virtual CV (only if needed - NOT recommended for your paper)
    'VirtualKFoldSplitter',
    'PatientKFoldSplitter',
    'create_cv_splits',
]
