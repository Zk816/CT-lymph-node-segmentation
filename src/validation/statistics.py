"""
Statistical Analysis Utilities for Model Validation.

Provides functions for:
- Mean and standard deviation computation
- Confidence interval calculation (parametric and bootstrap)
- Statistical significance testing (t-test, Wilcoxon)
- Effect size computation (Cohen's d)
"""

import numpy as np
from typing import List, Tuple, Dict, Optional, Union
from scipy import stats


def compute_mean_std(
    values: Union[List[float], np.ndarray]
) -> Tuple[float, float]:
    """
    Compute mean and standard deviation.

    Args:
        values: List or array of metric values across runs/folds

    Returns:
        Tuple of (mean, std)
    """
    values = np.array(values)
    return float(np.mean(values)), float(np.std(values, ddof=1))


def compute_confidence_interval(
    values: Union[List[float], np.ndarray],
    confidence: float = 0.95
) -> Tuple[float, float, float]:
    """
    Compute confidence interval using t-distribution.

    Assumes values are normally distributed. For small sample sizes (n < 30),
    uses t-distribution which accounts for uncertainty in variance estimation.

    Args:
        values: List or array of metric values across runs/folds
        confidence: Confidence level (default: 0.95 for 95% CI)

    Returns:
        Tuple of (mean, ci_lower, ci_upper)
    """
    values = np.array(values)
    n = len(values)
    mean = np.mean(values)
    std_err = stats.sem(values)  # Standard error of the mean

    # Use t-distribution for small samples
    alpha = 1 - confidence
    t_critical = stats.t.ppf(1 - alpha / 2, df=n - 1)

    margin = t_critical * std_err
    ci_lower = mean - margin
    ci_upper = mean + margin

    return float(mean), float(ci_lower), float(ci_upper)


def bootstrap_confidence_interval(
    values: Union[List[float], np.ndarray],
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    random_state: int = 42
) -> Tuple[float, float, float]:
    """
    Compute confidence interval using bootstrap resampling.

    Non-parametric method that doesn't assume normal distribution.
    Recommended for small sample sizes or non-normal data.

    Args:
        values: List or array of metric values
        confidence: Confidence level (default: 0.95)
        n_bootstrap: Number of bootstrap samples
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (mean, ci_lower, ci_upper)
    """
    values = np.array(values)
    rng = np.random.RandomState(random_state)

    # Generate bootstrap samples
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        bootstrap_means.append(np.mean(sample))

    bootstrap_means = np.array(bootstrap_means)

    # Compute percentile confidence interval
    alpha = 1 - confidence
    ci_lower = np.percentile(bootstrap_means, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_means, 100 * (1 - alpha / 2))
    mean = np.mean(values)

    return float(mean), float(ci_lower), float(ci_upper)


def paired_ttest(
    values1: Union[List[float], np.ndarray],
    values2: Union[List[float], np.ndarray],
    alternative: str = 'two-sided'
) -> Dict[str, float]:
    """
    Perform paired t-test for comparing two models.

    Use this when you have paired observations (e.g., same folds/seeds).
    Assumes the differences are normally distributed.

    Args:
        values1: Metric values from model 1 (one per fold/seed)
        values2: Metric values from model 2 (same folds/seeds)
        alternative: 'two-sided', 'less', or 'greater'

    Returns:
        Dictionary with t_statistic, p_value, and significance indicators
    """
    values1 = np.array(values1)
    values2 = np.array(values2)

    assert len(values1) == len(values2), \
        "Both arrays must have the same length for paired test"

    t_stat, p_value = stats.ttest_rel(values1, values2, alternative=alternative)

    # Compute mean difference and its CI
    differences = values1 - values2
    mean_diff, ci_lower, ci_upper = compute_confidence_interval(differences)

    return {
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'mean_difference': mean_diff,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'significant_005': p_value < 0.05,
        'significant_001': p_value < 0.01,
        'significant_0001': p_value < 0.001,
        'n_samples': len(values1)
    }


def wilcoxon_test(
    values1: Union[List[float], np.ndarray],
    values2: Union[List[float], np.ndarray],
    alternative: str = 'two-sided'
) -> Dict[str, float]:
    """
    Perform Wilcoxon signed-rank test for comparing two models.

    Non-parametric alternative to paired t-test.
    Use when differences may not be normally distributed.

    Args:
        values1: Metric values from model 1
        values2: Metric values from model 2 (paired with values1)
        alternative: 'two-sided', 'less', or 'greater'

    Returns:
        Dictionary with test statistic, p_value, and significance indicators
    """
    values1 = np.array(values1)
    values2 = np.array(values2)

    assert len(values1) == len(values2), \
        "Both arrays must have the same length for paired test"

    # Wilcoxon test
    try:
        statistic, p_value = stats.wilcoxon(
            values1, values2,
            alternative=alternative,
            zero_method='wilcox'
        )
    except ValueError as e:
        # Handle case where all differences are zero
        return {
            'statistic': 0.0,
            'p_value': 1.0,
            'mean_difference': 0.0,
            'significant_005': False,
            'significant_001': False,
            'significant_0001': False,
            'n_samples': len(values1),
            'error': str(e)
        }

    mean_diff = float(np.mean(values1 - values2))

    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'mean_difference': mean_diff,
        'significant_005': p_value < 0.05,
        'significant_001': p_value < 0.01,
        'significant_0001': p_value < 0.001,
        'n_samples': len(values1)
    }


def cohens_d(
    values1: Union[List[float], np.ndarray],
    values2: Union[List[float], np.ndarray]
) -> float:
    """
    Compute Cohen's d effect size for paired samples.

    Interpretation:
    - |d| < 0.2: negligible
    - 0.2 <= |d| < 0.5: small
    - 0.5 <= |d| < 0.8: medium
    - |d| >= 0.8: large

    Args:
        values1: Metric values from model 1
        values2: Metric values from model 2

    Returns:
        Cohen's d effect size
    """
    values1 = np.array(values1)
    values2 = np.array(values2)

    differences = values1 - values2
    mean_diff = np.mean(differences)
    std_diff = np.std(differences, ddof=1)

    if std_diff == 0:
        return 0.0 if mean_diff == 0 else np.inf

    return float(mean_diff / std_diff)


def interpret_effect_size(d: float) -> str:
    """Interpret Cohen's d effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


def compare_models(
    model1_results: Dict[str, List[float]],
    model2_results: Dict[str, List[float]],
    model1_name: str = "Model1",
    model2_name: str = "Model2",
    metrics: Optional[List[str]] = None
) -> Dict[str, Dict]:
    """
    Comprehensive statistical comparison between two models.

    Args:
        model1_results: Dictionary mapping metric names to lists of values across folds/seeds
        model2_results: Dictionary mapping metric names to lists of values
        model1_name: Name of first model
        model2_name: Name of second model
        metrics: List of metrics to compare (default: all common metrics)

    Returns:
        Dictionary with comparison results for each metric
    """
    if metrics is None:
        metrics = list(set(model1_results.keys()) & set(model2_results.keys()))

    comparison = {
        'model1': model1_name,
        'model2': model2_name,
        'metrics': {}
    }

    for metric in metrics:
        values1 = model1_results[metric]
        values2 = model2_results[metric]

        mean1, std1 = compute_mean_std(values1)
        mean2, std2 = compute_mean_std(values2)

        # Statistical tests
        ttest = paired_ttest(values1, values2)
        wilcox = wilcoxon_test(values1, values2)
        effect = cohens_d(values1, values2)

        # Confidence intervals
        _, ci1_lower, ci1_upper = compute_confidence_interval(values1)
        _, ci2_lower, ci2_upper = compute_confidence_interval(values2)

        # Bootstrap CI for robustness
        _, boot_ci1_lower, boot_ci1_upper = bootstrap_confidence_interval(values1)
        _, boot_ci2_lower, boot_ci2_upper = bootstrap_confidence_interval(values2)

        comparison['metrics'][metric] = {
            model1_name: {
                'mean': mean1,
                'std': std1,
                'ci_95': (ci1_lower, ci1_upper),
                'bootstrap_ci_95': (boot_ci1_lower, boot_ci1_upper),
                'values': list(values1)
            },
            model2_name: {
                'mean': mean2,
                'std': std2,
                'ci_95': (ci2_lower, ci2_upper),
                'bootstrap_ci_95': (boot_ci2_lower, boot_ci2_upper),
                'values': list(values2)
            },
            'paired_ttest': ttest,
            'wilcoxon_test': wilcox,
            'cohens_d': effect,
            'effect_size_interpretation': interpret_effect_size(effect),
            'winner': model1_name if mean1 > mean2 else model2_name if mean2 > mean1 else 'tie'
        }

    return comparison


def format_metric_with_ci(
    mean: float,
    std: float,
    ci_lower: Optional[float] = None,
    ci_upper: Optional[float] = None,
    precision: int = 4
) -> str:
    """
    Format metric as "mean ± std" or "mean (CI: lower-upper)".

    Args:
        mean: Mean value
        std: Standard deviation
        ci_lower: Lower CI bound (optional)
        ci_upper: Upper CI bound (optional)
        precision: Decimal places

    Returns:
        Formatted string
    """
    if ci_lower is not None and ci_upper is not None:
        return f"{mean:.{precision}f} ± {std:.{precision}f} (95% CI: {ci_lower:.{precision}f}-{ci_upper:.{precision}f})"
    else:
        return f"{mean:.{precision}f} ± {std:.{precision}f}"


def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Apply Bonferroni correction for multiple comparisons.

    Args:
        p_values: List of p-values from multiple tests
        alpha: Significance level (default: 0.05)

    Returns:
        List of booleans indicating significance after correction
    """
    corrected_alpha = alpha / len(p_values)
    return [p < corrected_alpha for p in p_values]


def benjamini_hochberg_correction(
    p_values: List[float],
    alpha: float = 0.05
) -> Tuple[List[bool], List[float]]:
    """
    Apply Benjamini-Hochberg FDR correction for multiple comparisons.

    Less conservative than Bonferroni, controls false discovery rate.

    Args:
        p_values: List of p-values from multiple tests
        alpha: Significance level (default: 0.05)

    Returns:
        Tuple of (significance_list, adjusted_p_values)
    """
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    # Compute adjusted p-values
    adjusted_p = np.zeros(n)
    for i, (idx, p) in enumerate(zip(sorted_indices, sorted_p)):
        rank = i + 1
        adjusted_p[idx] = min(p * n / rank, 1.0)

    # Ensure monotonicity
    adjusted_p_sorted = adjusted_p[sorted_indices]
    for i in range(n - 2, -1, -1):
        adjusted_p_sorted[i] = min(adjusted_p_sorted[i], adjusted_p_sorted[i + 1])
    adjusted_p[sorted_indices] = adjusted_p_sorted

    significant = [p < alpha for p in adjusted_p]

    return significant, list(adjusted_p)