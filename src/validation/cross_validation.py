"""
Patient-Level Data Splitting Utilities for Medical Image Segmentation.

This module provides:
1. Patient-level split verification (no data leakage)
2. Virtual CV splits (NO physical data duplication) - only if needed
3. Utilities for working with existing fixed splits

RECOMMENDED APPROACH FOR IEEE ACCESS PAPER:
- Use FIXED train/val/test splits (already exists in your data)
- Run multiple training runs with DIFFERENT SEEDS (5 runs)
- This measures variance from random initialization
- Test set remains IDENTICAL across all runs for fair comparison

K-fold cross-validation is NOT recommended because:
- Different test set each fold → can't compare with other papers
- 5x more training time
- Your datasets already have published benchmark splits
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Set
from sklearn.model_selection import KFold, StratifiedKFold


class PatientSplitManager:
    """
    Manages patient-level splits WITHOUT creating physical data copies.

    This class works with your existing annotation files and provides:
    - Verification that no patient appears in multiple splits
    - Virtual fold generation (returns indices/patient sets, not copied data)
    - Runtime filtering of annotations by patient
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def extract_patient_id(self, file_path: str) -> str:
        """Extract patient ID from file path."""
        path = Path(file_path)
        # Path structure: {split}/{dataset}/{patient_id}/images/{filename}
        patient_dir = path.parent.parent.name
        return patient_dir

    def extract_dataset_name(self, file_path: str) -> str:
        """Extract dataset name from file path."""
        path = Path(file_path)
        dataset_dir = path.parent.parent.parent.name
        return dataset_dir

    def get_patient_key(self, file_path: str) -> str:
        """Get unique patient key combining dataset and patient ID."""
        dataset = self.extract_dataset_name(file_path)
        patient = self.extract_patient_id(file_path)
        return f"{dataset}_{patient}"

    def group_annotations_by_patient(
        self,
        annotations: List[Dict]
    ) -> Dict[str, List[Dict]]:
        """Group annotations by patient key."""
        patient_groups = defaultdict(list)
        for ann in annotations:
            key = self.get_patient_key(ann['image_path'])
            patient_groups[key].append(ann)
        return dict(patient_groups)

    def get_patient_set(self, annotations: List[Dict]) -> Set[str]:
        """Get set of unique patient keys from annotations."""
        return {self.get_patient_key(ann['image_path']) for ann in annotations}

    def verify_no_leakage(
        self,
        train_annotations: List[Dict],
        val_annotations: List[Dict],
        test_annotations: Optional[List[Dict]] = None
    ) -> bool:
        """
        Verify no patient overlap between train/val/test splits.

        Returns True if no leakage, raises AssertionError otherwise.
        """
        train_patients = self.get_patient_set(train_annotations)
        val_patients = self.get_patient_set(val_annotations)

        overlap = train_patients & val_patients
        assert len(overlap) == 0, f"Train-Val patient overlap: {overlap}"

        if test_annotations:
            test_patients = self.get_patient_set(test_annotations)

            overlap = train_patients & test_patients
            assert len(overlap) == 0, f"Train-Test patient overlap: {overlap}"

            overlap = val_patients & test_patients
            assert len(overlap) == 0, f"Val-Test patient overlap: {overlap}"

        print("✓ No patient leakage detected")
        return True

    def print_split_stats(
        self,
        train_annotations: List[Dict],
        val_annotations: List[Dict],
        test_annotations: List[Dict]
    ):
        """Print statistics about the data splits."""
        train_patients = self.get_patient_set(train_annotations)
        val_patients = self.get_patient_set(val_annotations)
        test_patients = self.get_patient_set(test_annotations)

        print(f"\nDataset Split Statistics:")
        print(f"  Train: {len(train_patients):4d} patients, {len(train_annotations):6d} slices")
        print(f"  Val:   {len(val_patients):4d} patients, {len(val_annotations):6d} slices")
        print(f"  Test:  {len(test_patients):4d} patients, {len(test_annotations):6d} slices")
        print(f"  Total: {len(train_patients) + len(val_patients) + len(test_patients):4d} patients")


class VirtualKFoldSplitter:
    """
    K-Fold splitter that works VIRTUALLY - no physical data duplication.

    Instead of copying annotation files, it returns patient ID sets for each fold.
    You filter the original annotations at runtime.

    NOTE: For your IEEE Access paper, multi-seed training on fixed splits
    is recommended over k-fold CV. Use this only if specifically needed.
    """

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = True,
        random_state: int = 42,
        stratify_by_dataset: bool = True
    ):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.stratify_by_dataset = stratify_by_dataset
        self.manager = PatientSplitManager(random_state)

    def create_fold_indices(
        self,
        annotations: List[Dict]
    ) -> List[Dict[str, Set[str]]]:
        """
        Create virtual fold splits - returns patient ID sets, NOT copied data.

        Args:
            annotations: Combined train+val annotations

        Returns:
            List of dicts with 'train_patients' and 'val_patients' sets
        """
        patient_groups = self.manager.group_annotations_by_patient(annotations)
        patient_ids = list(patient_groups.keys())

        print(f"Creating {self.n_splits}-fold virtual splits...")
        print(f"  Total patients: {len(patient_ids)}")
        print(f"  Total slices: {len(annotations)}")

        if self.stratify_by_dataset:
            # Stratify by dataset source
            patient_datasets = [pid.rsplit('_', 1)[0] for pid in patient_ids]
            kfold = StratifiedKFold(
                n_splits=self.n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state
            )
            splits = list(kfold.split(patient_ids, patient_datasets))
        else:
            kfold = KFold(
                n_splits=self.n_splits,
                shuffle=self.shuffle,
                random_state=self.random_state
            )
            splits = list(kfold.split(patient_ids))

        fold_indices = []
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            train_patients = {patient_ids[i] for i in train_idx}
            val_patients = {patient_ids[i] for i in val_idx}

            # Count slices
            train_slices = sum(len(patient_groups[p]) for p in train_patients)
            val_slices = sum(len(patient_groups[p]) for p in val_patients)

            print(f"  Fold {fold_idx}: Train={len(train_patients)} patients ({train_slices} slices), "
                  f"Val={len(val_patients)} patients ({val_slices} slices)")

            fold_indices.append({
                'fold': fold_idx,
                'train_patients': train_patients,
                'val_patients': val_patients,
                'train_slices': train_slices,
                'val_slices': val_slices
            })

        return fold_indices

    def filter_annotations_by_patients(
        self,
        annotations: List[Dict],
        patient_set: Set[str]
    ) -> List[Dict]:
        """Filter annotations to only include those from specified patients."""
        return [
            ann for ann in annotations
            if self.manager.get_patient_key(ann['image_path']) in patient_set
        ]

    def get_fold_annotations(
        self,
        all_annotations: List[Dict],
        fold_info: Dict[str, Set[str]]
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Get train/val annotations for a specific fold.

        This filters the original annotations at runtime - NO data copying.
        """
        train_anns = self.filter_annotations_by_patients(
            all_annotations, fold_info['train_patients']
        )
        val_anns = self.filter_annotations_by_patients(
            all_annotations, fold_info['val_patients']
        )
        return train_anns, val_anns


def save_virtual_cv_config(
    train_annotations_path: str,
    val_annotations_path: str,
    output_path: str,
    n_splits: int = 5,
    random_state: int = 42
) -> Dict:
    """
    Save virtual CV configuration - only patient IDs, NO data duplication.

    This creates a small JSON file (~few KB) containing only patient ID sets
    for each fold. The actual annotations are filtered at runtime.

    Args:
        train_annotations_path: Path to training annotations
        val_annotations_path: Path to validation annotations
        output_path: Path to save CV config (single small JSON file)
        n_splits: Number of folds
        random_state: Random seed

    Returns:
        CV configuration dictionary
    """
    # Load annotations
    with open(train_annotations_path) as f:
        train_anns = json.load(f)
    with open(val_annotations_path) as f:
        val_anns = json.load(f)

    all_anns = train_anns + val_anns

    # Create virtual splits
    splitter = VirtualKFoldSplitter(
        n_splits=n_splits,
        random_state=random_state
    )
    fold_indices = splitter.create_fold_indices(all_anns)

    # Convert sets to lists for JSON serialization
    cv_config = {
        'n_splits': n_splits,
        'random_state': random_state,
        'train_annotations_path': train_annotations_path,
        'val_annotations_path': val_annotations_path,
        'total_slices': len(all_anns),
        'folds': [
            {
                'fold': f['fold'],
                'train_patients': list(f['train_patients']),
                'val_patients': list(f['val_patients']),
                'train_slices': f['train_slices'],
                'val_slices': f['val_slices']
            }
            for f in fold_indices
        ]
    }

    # Save config (small file, just patient IDs)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(cv_config, f, indent=2)

    print(f"\n✓ Virtual CV config saved to: {output_path}")
    print(f"  File size: ~{output_path.stat().st_size / 1024:.1f} KB (NO data duplication)")

    return cv_config


def load_virtual_cv_fold(
    cv_config_path: str,
    fold: int
) -> Tuple[List[Dict], List[Dict]]:
    """
    Load annotations for a specific fold from virtual CV config.

    Filters original annotations at runtime - NO extra disk space needed.
    """
    with open(cv_config_path) as f:
        cv_config = json.load(f)

    # Load original annotations
    with open(cv_config['train_annotations_path']) as f:
        train_anns = json.load(f)
    with open(cv_config['val_annotations_path']) as f:
        val_anns = json.load(f)

    all_anns = train_anns + val_anns

    # Get fold info
    fold_info = cv_config['folds'][fold]
    train_patients = set(fold_info['train_patients'])
    val_patients = set(fold_info['val_patients'])

    # Filter annotations
    splitter = VirtualKFoldSplitter()
    train_fold = splitter.filter_annotations_by_patients(all_anns, train_patients)
    val_fold = splitter.filter_annotations_by_patients(all_anns, val_patients)

    return train_fold, val_fold


# Aliases for backwards compatibility
PatientKFoldSplitter = VirtualKFoldSplitter
create_cv_splits = save_virtual_cv_config


def verify_no_patient_leakage(
    train_annotations: List[Dict],
    val_annotations: List[Dict],
    test_annotations: Optional[List[Dict]] = None
) -> bool:
    """Verify no patient overlap between splits."""
    manager = PatientSplitManager()
    return manager.verify_no_leakage(train_annotations, val_annotations, test_annotations)
