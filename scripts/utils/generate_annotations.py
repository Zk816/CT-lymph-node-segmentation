#!/usr/bin/env python3
"""
Generate JSON annotation files for preprocessed segmentation dataset.
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict


def collect_samples(base_dir, categories):
    """
    Collect image-mask pairs from the processed dataset.

    Args:
        base_dir: Path to train/val/test directory
        categories: List of category folders (e.g., ['ct_ln', 'mediastinal'])

    Returns:
        List of dictionaries with image_path and mask_path
    """
    samples = []

    for category in categories:
        category_dir = os.path.join(base_dir, category)
        if not os.path.exists(category_dir):
            print(f"Warning: {category_dir} does not exist, skipping...")
            continue

        # Iterate through patient directories
        for patient_id in sorted(os.listdir(category_dir)):
            patient_dir = os.path.join(category_dir, patient_id)
            if not os.path.isdir(patient_dir):
                continue

            images_dir = os.path.join(patient_dir, 'images')
            masks_dir = os.path.join(patient_dir, 'masks')

            if not os.path.exists(images_dir) or not os.path.exists(masks_dir):
                print(f"Warning: Missing images or masks for {patient_id}, skipping...")
                continue

            # Get all mask files (they define what slices have annotations)
            mask_files = sorted([f for f in os.listdir(masks_dir) if f.endswith('_mask.png')])

            for mask_file in mask_files:
                # Extract slice identifier from mask filename
                # Format: {patient_id}_{slice_id}_mask.png
                image_file = mask_file.replace('_mask.png', '.png')

                image_path = os.path.join(images_dir, image_file)
                mask_path = os.path.join(masks_dir, mask_file)

                # Verify both files exist
                if os.path.exists(image_path) and os.path.exists(mask_path):
                    samples.append({
                        'image_path': image_path,
                        'mask_path': mask_path,
                        'patient_id': patient_id,
                        'category': category
                    })
                else:
                    print(f"Warning: Missing file for {patient_id}/{mask_file}")

    return samples


def generate_annotations(data_root, version, output_dir=None):
    """
    Generate train/val/test annotation JSON files.

    Args:
        data_root: Root directory of processed data
        version: 'ver1' (all lesions) or 'ver2' (mediastinal only)
        output_dir: Where to save JSON files (defaults to data_root/version/)
    """
    version_dir = os.path.join(data_root, version)

    if output_dir is None:
        output_dir = version_dir

    os.makedirs(output_dir, exist_ok=True)

    # Define which categories to include
    if version == 'ver1':
        categories = ['ct_ln', 'mediastinal']
        print("Version 1: Including all lesions (ct_ln + mediastinal)")
    elif version == 'ver2':
        categories = ['mediastinal']
        print("Version 2: Including mediastinal lesions only")
    else:
        raise ValueError(f"Unknown version: {version}")

    # Process each split
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(version_dir, split)

        if not os.path.exists(split_dir):
            print(f"Warning: {split_dir} does not exist, skipping...")
            continue

        print(f"\nProcessing {split} split...")
        samples = collect_samples(split_dir, categories)

        # Save to JSON
        output_file = os.path.join(output_dir, f'{split}_annotations.json')
        with open(output_file, 'w') as f:
            json.dump(samples, f, indent=2)

        print(f"  {len(samples)} samples collected")
        print(f"  Saved to: {output_file}")

        # Print statistics by category
        category_counts = defaultdict(int)
        for sample in samples:
            category_counts[sample['category']] += 1

        for category, count in sorted(category_counts.items()):
            print(f"    {category}: {count} samples")

    print(f"\n✓ Annotation generation complete for {version}!")
    print(f"  Files saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Generate annotation JSON files for segmentation dataset')
    # Get default data root relative to project
    project_root = Path(__file__).parent.parent
    default_data_root = project_root / 'data' / 'processed'

    parser.add_argument('--data_root', type=str,
                        default=str(default_data_root),
                        help='Root directory of processed data')
    parser.add_argument('--version', type=str, required=True,
                        choices=['ver1', 'ver2', 'both'],
                        help='Dataset version to process')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for JSON files (default: same as version dir)')

    args = parser.parse_args()

    if args.version == 'both':
        for version in ['ver1', 'ver2']:
            print(f"\n{'='*60}")
            print(f"Generating annotations for {version}")
            print('='*60)
            generate_annotations(args.data_root, version, args.output_dir)
    else:
        generate_annotations(args.data_root, args.version, args.output_dir)


if __name__ == '__main__':
    main()