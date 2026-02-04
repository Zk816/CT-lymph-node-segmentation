import os
import json
import shutil
import random
from pathlib import Path
from collections import defaultdict

def split_dataset(annotations_file, config):
    split_config = config['splitting']
    output_base_dir = split_config['output_dir']
    train_ratio = split_config['train_ratio']
    val_ratio = split_config['val_ratio']
    test_ratio = split_config['test_ratio']
    seed = split_config['seed']

    print("Dataset Splitting - Preserving Patient Folder Structure")
    print("=" * 60)

    random.seed(seed)

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    print(f"\nLoading annotations from: {annotations_file}")
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)
    print(f"Total annotations: {len(annotations)}")

    print("\nGrouping by patient...")
    patient_groups = defaultdict(list)

    for ann in annotations:
        patient_key = f"{ann['dataset']}_{ann['patient']}"
        patient_groups[patient_key].append(ann)

    print(f"Total patients: {len(patient_groups)}")

    patient_sizes = [len(anns) for anns in patient_groups.values()]
    print(f"Images per patient: min={min(patient_sizes)}, "
          f"max={max(patient_sizes)}, avg={sum(patient_sizes)/len(patient_sizes):.1f}")

    print("\nSplitting patients into train/val/test...")
    patients = list(patient_groups.keys())
    random.shuffle(patients)

    n_patients = len(patients)
    n_train = int(n_patients * train_ratio)
    n_val = int(n_patients * val_ratio)

    train_patients = patients[:n_train]
    val_patients = patients[n_train:n_train + n_val]
    test_patients = patients[n_train + n_val:]

    print(f"Train patients: {len(train_patients)}")
    print(f"Val patients: {len(val_patients)}")
    print(f"Test patients: {len(test_patients)}")

    assert len(set(train_patients) & set(val_patients)) == 0, "Train/Val overlap!"
    assert len(set(train_patients) & set(test_patients)) == 0, "Train/Test overlap!"
    assert len(set(val_patients) & set(test_patients)) == 0, "Val/Test overlap!"
    print("No patient overlap between splits")

    splits = {
        'train': {'patients': train_patients, 'annotations': []},
        'val': {'patients': val_patients, 'annotations': []},
        'test': {'patients': test_patients, 'annotations': []}
    }

    for split_name, split_data in splits.items():
        for patient_id in split_data['patients']:
            split_data['annotations'].extend(patient_groups[patient_id])

    print(f"\nSplit statistics:")
    for split_name, split_data in splits.items():
        n_images = len(split_data['annotations'])
        pct = 100 * n_images / len(annotations)
        print(f"{split_name.upper()}: {n_images} images ({pct:.1f}%)")

    print(f"\nCreating folder structure at: {output_base_dir}")
    base_path = Path(output_base_dir)
    base_path.mkdir(parents=True, exist_ok=True)

    print("\nCopying files with preserved structure...")

    for split_name, split_data in splits.items():
        print(f"\nProcessing {split_name.upper()}...")

        new_annotations = []
        copied_count = 0

        split_patient_groups = defaultdict(list)
        for ann in split_data['annotations']:
            patient_key = f"{ann['dataset']}_{ann['patient']}"
            split_patient_groups[patient_key].append(ann)

        for patient_key, patient_anns in split_patient_groups.items():
            first_ann = patient_anns[0]
            dataset_name = first_ann['dataset']
            patient_id = first_ann['patient']

            patient_images_dir = base_path / split_name / dataset_name / patient_id / 'images'
            patient_masks_dir = base_path / split_name / dataset_name / patient_id / 'masks'

            patient_images_dir.mkdir(parents=True, exist_ok=True)
            patient_masks_dir.mkdir(parents=True, exist_ok=True)

            for ann in patient_anns:
                old_image_path = ann['image_path']
                old_mask_path = ann['mask_path']

                image_filename = os.path.basename(old_image_path)
                mask_filename = os.path.basename(old_mask_path)

                new_image_path = patient_images_dir / image_filename
                new_mask_path = patient_masks_dir / mask_filename

                try:
                    if os.path.exists(old_image_path):
                        shutil.copy2(old_image_path, new_image_path)
                    else:
                        print(f"Image not found: {old_image_path}")
                        continue

                    if os.path.exists(old_mask_path):
                        shutil.copy2(old_mask_path, new_mask_path)
                    else:
                        print(f"Mask not found: {old_mask_path}")
                        continue

                    new_ann = ann.copy()
                    new_ann['image_path'] = str(new_image_path)
                    new_ann['mask_path'] = str(new_mask_path)
                    new_ann['split'] = split_name

                    new_annotations.append(new_ann)
                    copied_count += 1

                except Exception as e:
                    print(f"Error copying {old_image_path}: {e}")
                    continue

            if copied_count > 0 and copied_count % 100 == 0:
                print(f"Copied {copied_count} files...")

        print(f"Copied {copied_count} files for {len(split_patient_groups)} patients")

        split_ann_file = base_path / f"{split_name}_annotations.json"
        with open(split_ann_file, 'w') as f:
            json.dump(new_annotations, f, indent=2)
        print(f"Saved: {split_ann_file}")

        splits[split_name]['final_annotations'] = new_annotations

    print("\nCreating dataset summary...")
    summary = {
        'total_images': len(annotations),
        'total_patients': len(patient_groups),
        'structure': 'preserved (dataset/patient/images)',
        'splits': {
            'train': {
                'patients': len(train_patients),
                'images': len(splits['train']['final_annotations']),
                'percentage': 100 * len(splits['train']['final_annotations']) / len(annotations)
            },
            'val': {
                'patients': len(val_patients),
                'images': len(splits['val']['final_annotations']),
                'percentage': 100 * len(splits['val']['final_annotations']) / len(annotations)
            },
            'test': {
                'patients': len(test_patients),
                'images': len(splits['test']['final_annotations']),
                'percentage': 100 * len(splits['test']['final_annotations']) / len(annotations)
            }
        },
        'seed': seed
    }

    summary_file = base_path / 'split_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {summary_file}")

    print("\n" + "=" * 60)
    print("DATASET SPLIT COMPLETE")
    print("=" * 60)
    print(f"\nFinal Statistics:")
    print(f"Output directory: {output_base_dir}")
    print(f"Total images processed: {sum(len(s['final_annotations']) for s in splits.values())}")
    print(f"\nTRAIN: {len(splits['train']['final_annotations'])} images from {len(train_patients)} patients")
    print(f"VAL:   {len(splits['val']['final_annotations'])} images from {len(val_patients)} patients")
    print(f"TEST:  {len(splits['test']['final_annotations'])} images from {len(test_patients)} patients")
    print(f"\nNo patient overlap between splits")
    print(f"Patient folder structure preserved")
    print(f"Random seed used: {seed}")

    return summary


def verify_split(config):
    output_base_dir = config['splitting']['output_dir']

    print("\nVERIFYING SPLIT FOR DATA LEAKAGE...")
    print("=" * 60)

    base_path = Path(output_base_dir)

    splits_data = {}
    for split_name in ['train', 'val', 'test']:
        ann_file = base_path / f"{split_name}_annotations.json"
        if ann_file.exists():
            with open(ann_file, 'r') as f:
                splits_data[split_name] = json.load(f)

    split_patients = {}
    for split_name, annotations in splits_data.items():
        patients = set()
        for ann in annotations:
            patient_id = f"{ann['dataset']}_{ann['patient']}"
            patients.add(patient_id)
        split_patients[split_name] = patients
        print(f"{split_name.upper()}: {len(patients)} unique patients, {len(annotations)} images")

    print("\nChecking for patient overlap...")

    overlaps = []
    pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]

    for split1, split2 in pairs:
        if split1 in split_patients and split2 in split_patients:
            overlap = split_patients[split1] & split_patients[split2]
            if overlap:
                overlaps.append((split1, split2, overlap))
                print(f"OVERLAP between {split1} and {split2}: {len(overlap)} patients")
                print(f"Patients: {list(overlap)[:5]}...")
            else:
                print(f"No overlap between {split1} and {split2}")

    if not overlaps:
        print("\nVERIFICATION PASSED: No data leakage detected")
        print("Patient folder structure is preserved")
    else:
        print(f"\nVERIFICATION FAILED: {len(overlaps)} overlaps found")

    return len(overlaps) == 0