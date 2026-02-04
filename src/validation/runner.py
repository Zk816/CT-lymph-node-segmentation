"""
Multi-Seed Training Runner for Statistical Validation.

Supports:
- Running multiple training runs with different random seeds
- K-fold cross-validation training
- Combined seed x fold experiments
- Automatic evaluation after each run using existing evaluator
"""

import os
import sys
import json
import yaml
import random
import subprocess
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Optional, Callable
from datetime import datetime
from copy import deepcopy


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class MultiSeedRunner:
    """
    Runner for multi-seed training experiments.

    Manages multiple training runs with different random seeds while keeping
    the train/val/test split fixed. This isolates the effect of random
    initialization on model performance.
    """

    def __init__(
        self,
        model_name: str,
        config_path: str,
        version: str = 'ver1',
        base_experiment_dir: Optional[str] = None,
        seeds: Optional[List[int]] = None,
        n_seeds: int = 5
    ):
        """
        Initialize the multi-seed runner.

        Args:
            model_name: Name of the model (e.g., 'cst', 'unet', 'transunet')
            config_path: Path to model training config YAML
            version: Dataset version ('ver1' or 'ver2')
            base_experiment_dir: Base directory for saving experiments
            seeds: List of specific seeds to use
            n_seeds: Number of seeds if seeds not provided
        """
        self.model_name = model_name
        self.config_path = config_path
        self.version = version

        # Load configuration
        with open(config_path) as f:
            all_configs = yaml.safe_load(f)
        self.base_config = all_configs[version]

        # Set up experiment directory
        if base_experiment_dir is None:
            base_experiment_dir = self.base_config['paths']['experiments_root']
        self.base_experiment_dir = Path(base_experiment_dir)

        # Set up seeds
        if seeds is None:
            # Use commonly used seeds for reproducibility
            self.seeds = [42, 123, 456, 789, 1024][:n_seeds]
        else:
            self.seeds = seeds

        self.results = {}

    def get_seed_experiment_dir(self, seed: int) -> Path:
        """Get experiment directory for a specific seed."""
        timestamp = datetime.now().strftime("%Y%m%d")
        exp_name = f"{self.model_name}_{self.version}_seed{seed}_{timestamp}"
        return self.base_experiment_dir / self.model_name / exp_name

    def create_seed_config(self, seed: int) -> Dict:
        """Create configuration for a specific seed run."""
        config = deepcopy(self.base_config)

        # Update seed in training config
        if 'training' not in config:
            config['training'] = {}
        config['training']['seed'] = seed

        # Update experiment name to include seed
        original_name = config.get('experiment_name', f'{self.model_name}_{self.version}')
        config['experiment_name'] = f"{original_name}_seed{seed}"

        return config

    def run_single_seed(
        self,
        seed: int,
        train_fn: Callable,
        evaluate_fn: Optional[Callable] = None,
        skip_if_exists: bool = True
    ) -> Dict:
        """
        Run training for a single seed.

        Args:
            seed: Random seed
            train_fn: Training function that takes (config, device, exp_dir)
            evaluate_fn: Optional evaluation function that takes (model, config, test_annotations, device, exp_dir)
            skip_if_exists: Skip if results already exist

        Returns:
            Dictionary with run results
        """
        exp_dir = self.get_seed_experiment_dir(seed)
        eval_path = exp_dir / "evaluation" / "evaluation_summary.json"

        # Check if already completed
        if skip_if_exists and eval_path.exists():
            print(f"Seed {seed}: Results already exist, skipping...")
            with open(eval_path) as f:
                return json.load(f)

        print(f"\n{'='*80}")
        print(f"TRAINING SEED {seed}")
        print(f"{'='*80}")

        # Set seed for reproducibility
        set_seed(seed)

        # Create config for this seed
        config = self.create_seed_config(seed)

        # Create experiment directory
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "weights").mkdir(exist_ok=True)
        (exp_dir / "checkpoints").mkdir(exist_ok=True)
        (exp_dir / "plots").mkdir(exist_ok=True)
        (exp_dir / "evaluation").mkdir(exist_ok=True)

        # Save config
        with open(exp_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)

        # Save seed info
        seed_info = {
            'seed': seed,
            'timestamp': datetime.now().isoformat(),
            'model_name': self.model_name,
            'version': self.version
        }
        with open(exp_dir / "seed_info.json", 'w') as f:
            json.dump(seed_info, f, indent=2)

        # Get device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Run training
        try:
            train_fn(config, device, str(exp_dir))
        except Exception as e:
            print(f"Training failed for seed {seed}: {e}")
            return {'error': str(e), 'seed': seed}

        # Run evaluation if provided
        if evaluate_fn is not None:
            try:
                results = evaluate_fn(config, device, str(exp_dir))
                self.results[seed] = results
                return results
            except Exception as e:
                print(f"Evaluation failed for seed {seed}: {e}")
                return {'error': str(e), 'seed': seed}

        return {'seed': seed, 'exp_dir': str(exp_dir)}

    def run_all_seeds(
        self,
        train_fn: Callable,
        evaluate_fn: Optional[Callable] = None,
        skip_if_exists: bool = True
    ) -> Dict[int, Dict]:
        """
        Run training for all seeds.

        Args:
            train_fn: Training function
            evaluate_fn: Evaluation function
            skip_if_exists: Skip completed runs

        Returns:
            Dictionary mapping seed to results
        """
        print(f"\n{'#'*80}")
        print(f"# MULTI-SEED TRAINING: {self.model_name}")
        print(f"# Seeds: {self.seeds}")
        print(f"# Version: {self.version}")
        print(f"{'#'*80}\n")

        all_results = {}

        for i, seed in enumerate(self.seeds):
            print(f"\n[{i+1}/{len(self.seeds)}] Processing seed {seed}")

            results = self.run_single_seed(
                seed=seed,
                train_fn=train_fn,
                evaluate_fn=evaluate_fn,
                skip_if_exists=skip_if_exists
            )
            all_results[seed] = results

        self.results = all_results
        return all_results

    def save_summary(self, output_path: Optional[str] = None):
        """Save summary of all seed runs."""
        if output_path is None:
            output_path = self.base_experiment_dir / self.model_name / f"multi_seed_summary_{self.version}.json"

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        summary = {
            'model_name': self.model_name,
            'version': self.version,
            'seeds': self.seeds,
            'n_seeds': len(self.seeds),
            'timestamp': datetime.now().isoformat(),
            'results': self.results
        }

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"Summary saved to: {output_path}")


class CrossValidationRunner:
    """
    Runner for K-fold cross-validation experiments.

    Manages training across multiple folds with optional multiple seeds per fold.
    """

    def __init__(
        self,
        model_name: str,
        config_path: str,
        cv_splits_dir: str,
        version: str = 'ver1',
        base_experiment_dir: Optional[str] = None,
        n_folds: int = 5
    ):
        """
        Initialize the cross-validation runner.

        Args:
            model_name: Name of the model
            config_path: Path to model training config
            cv_splits_dir: Directory containing CV splits (fold_0, fold_1, ...)
            version: Dataset version
            base_experiment_dir: Base directory for experiments
            n_folds: Number of folds
        """
        self.model_name = model_name
        self.config_path = config_path
        self.cv_splits_dir = Path(cv_splits_dir)
        self.version = version
        self.n_folds = n_folds

        # Load base configuration
        with open(config_path) as f:
            all_configs = yaml.safe_load(f)
        self.base_config = all_configs[version]

        if base_experiment_dir is None:
            base_experiment_dir = self.base_config['paths']['experiments_root']
        self.base_experiment_dir = Path(base_experiment_dir)

        self.results = {}

    def get_fold_config(self, fold: int, seed: int = 42) -> Dict:
        """Create configuration for a specific fold."""
        config = deepcopy(self.base_config)

        # Update paths to use fold-specific annotations
        fold_dir = self.cv_splits_dir / f"fold_{fold}"
        config['paths']['train_annotations'] = str(fold_dir / "train_annotations.json")
        config['paths']['val_annotations'] = str(fold_dir / "val_annotations.json")

        # Test annotations remain the same (fixed test set)
        if (fold_dir / "test_annotations.json").exists():
            config['paths']['test_annotations'] = str(fold_dir / "test_annotations.json")

        # Update experiment name
        config['experiment_name'] = f"{self.model_name}_{self.version}_fold{fold}_seed{seed}"
        config['training']['seed'] = seed

        return config

    def get_fold_experiment_dir(self, fold: int, seed: int = 42) -> Path:
        """Get experiment directory for a specific fold and seed."""
        timestamp = datetime.now().strftime("%Y%m%d")
        exp_name = f"{self.model_name}_{self.version}_fold{fold}_seed{seed}_{timestamp}"
        return self.base_experiment_dir / self.model_name / "cv" / exp_name

    def run_single_fold(
        self,
        fold: int,
        seed: int,
        train_fn: Callable,
        evaluate_fn: Optional[Callable] = None,
        skip_if_exists: bool = True
    ) -> Dict:
        """Run training for a single fold."""
        exp_dir = self.get_fold_experiment_dir(fold, seed)
        eval_path = exp_dir / "evaluation" / "evaluation_summary.json"

        if skip_if_exists and eval_path.exists():
            print(f"Fold {fold} (seed {seed}): Results exist, skipping...")
            with open(eval_path) as f:
                return json.load(f)

        print(f"\n{'='*80}")
        print(f"TRAINING FOLD {fold} (SEED {seed})")
        print(f"{'='*80}")

        set_seed(seed)
        config = self.get_fold_config(fold, seed)

        # Create directories
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "weights").mkdir(exist_ok=True)
        (exp_dir / "checkpoints").mkdir(exist_ok=True)
        (exp_dir / "plots").mkdir(exist_ok=True)
        (exp_dir / "evaluation").mkdir(exist_ok=True)

        # Save config
        with open(exp_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            train_fn(config, device, str(exp_dir))
        except Exception as e:
            print(f"Training failed for fold {fold}: {e}")
            return {'error': str(e), 'fold': fold, 'seed': seed}

        if evaluate_fn is not None:
            try:
                results = evaluate_fn(config, device, str(exp_dir))
                return results
            except Exception as e:
                print(f"Evaluation failed for fold {fold}: {e}")
                return {'error': str(e), 'fold': fold, 'seed': seed}

        return {'fold': fold, 'seed': seed, 'exp_dir': str(exp_dir)}

    def run_all_folds(
        self,
        train_fn: Callable,
        evaluate_fn: Optional[Callable] = None,
        seeds: Optional[List[int]] = None,
        skip_if_exists: bool = True
    ) -> Dict:
        """
        Run training for all folds.

        Args:
            train_fn: Training function
            evaluate_fn: Evaluation function
            seeds: List of seeds to run per fold (default: [42])
            skip_if_exists: Skip completed runs

        Returns:
            Dictionary with all results
        """
        if seeds is None:
            seeds = [42]

        print(f"\n{'#'*80}")
        print(f"# CROSS-VALIDATION: {self.model_name}")
        print(f"# Folds: {self.n_folds}")
        print(f"# Seeds per fold: {seeds}")
        print(f"{'#'*80}\n")

        all_results = {}

        for fold in range(self.n_folds):
            fold_results = {}
            for seed in seeds:
                print(f"\n[Fold {fold+1}/{self.n_folds}, Seed {seed}]")

                results = self.run_single_fold(
                    fold=fold,
                    seed=seed,
                    train_fn=train_fn,
                    evaluate_fn=evaluate_fn,
                    skip_if_exists=skip_if_exists
                )
                fold_results[seed] = results

            all_results[fold] = fold_results

        self.results = all_results
        return all_results

    def save_summary(self, output_path: Optional[str] = None):
        """Save CV summary."""
        if output_path is None:
            output_path = self.base_experiment_dir / self.model_name / "cv" / f"cv_summary_{self.version}.json"

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        summary = {
            'model_name': self.model_name,
            'version': self.version,
            'n_folds': self.n_folds,
            'timestamp': datetime.now().isoformat(),
            'results': self.results
        }

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)

        print(f"CV summary saved to: {output_path}")
