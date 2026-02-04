#!/usr/bin/env python3
"""Generate bounding boxes from segmentation data.

This script converts segmentation masks to detection format (YOLO and COCO).

Usage:
    # Convert ver1 dataset
    python scripts/preprocessing/generate_bboxes.py --dataset ver1

    # Convert ver2 dataset
    python scripts/preprocessing/generate_bboxes.py --dataset ver2

    # Convert both
    python scripts/preprocessing/generate_bboxes.py --dataset ver1 ver2

    # Custom parameters
    python scripts/preprocessing/generate_bboxes.py --dataset ver1 --padding 5 --min-area 10
"""

import argparse
import sys
from pathlib import Path

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.detection_conversion import convert_to_detection_format


def main():
    parser = argparse.ArgumentParser(
        description='Generate bounding boxes from segmentation data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert ver1 dataset
  python scripts/preprocessing/generate_bboxes.py --dataset ver1

  # Convert both ver1 and ver2
  python scripts/preprocessing/generate_bboxes.py --dataset ver1 ver2

  # Custom padding and minimum area
  python scripts/preprocessing/generate_bboxes.py --dataset ver1 --padding 5 --min-area 10

Output:
  - YOLO format: data/processed/detection_<version>/
      ├── data.yaml
      ├── train/
      ├── val/
      └── test/

  - COCO format: data/processed/detection_<version>/
      ├── train_coco.json
      ├── val_coco.json
      └── test_coco.json
        """
    )

    parser.add_argument(
        '--dataset',
        nargs='+',
        choices=['ver1', 'ver2'],
        required=True,
        help='Dataset version(s) to convert'
    )
    parser.add_argument(
        '--padding',
        type=int,
        default=2,
        help='Padding around bounding boxes in pixels (default: 2)'
    )
    parser.add_argument(
        '--min-area',
        type=int,
        default=5,
        help='Minimum bounding box area in pixels (default: 5)'
    )
    parser.add_argument(
        '--source-dir',
        type=str,
        help='Source directory (default: data/processed/<dataset>)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Output directory (default: data/processed/detection_<dataset>)'
    )

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("BOUNDING BOX GENERATION FROM SEGMENTATION DATA")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Datasets: {', '.join(args.dataset)}")
    print(f"Padding: {args.padding}px")
    print(f"Min area: {args.min_area}px²")
    print("=" * 80)

    # Convert each dataset
    summary = {}
    for dataset_name in args.dataset:
        print(f"\n{'=' * 80}")
        print(f"Processing {dataset_name}")
        print("=" * 80)

        # Determine paths
        if args.source_dir:
            source_dir = Path(args.source_dir)
        else:
            source_dir = PROJECT_ROOT / "data" / "processed" / dataset_name

        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            output_dir = PROJECT_ROOT / "data" / "processed" / f"detection_{dataset_name}"

        # Check if source exists
        if not source_dir.exists():
            print(f"⚠️  Warning: Source directory not found: {source_dir}")
            continue

        print(f"Source: {source_dir}")
        print(f"Output: {output_dir}")
        print()

        # Run conversion
        try:
            stats = convert_to_detection_format(
                source_dir=source_dir,
                output_dir=output_dir,
                dataset_name=dataset_name,
                padding=args.padding,
                min_area=args.min_area
            )
            summary[dataset_name] = stats
        except Exception as e:
            print(f"❌ Error converting {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Print summary
    if not summary:
        print("\n❌ No datasets were converted successfully")
        return

    print("\n" + "=" * 80)
    print("CONVERSION SUMMARY")
    print("=" * 80)

    for dataset_name, stats in summary.items():
        print(f"\n📊 {dataset_name.upper()}")
        print("-" * 40)

        total_images = 0
        total_bboxes = 0

        for split in ['train', 'val', 'test']:
            if split in stats:
                split_stats = stats[split]
                yolo_stats = split_stats['yolo']
                coco_stats = split_stats['coco']

                images = yolo_stats['total_images']
                bboxes = yolo_stats['total_bboxes']

                total_images += images
                total_bboxes += bboxes

                print(f"  {split:5s}: {images:4d} images, {bboxes:5d} bboxes")

        print("-" * 40)
        print(f"  TOTAL: {total_images:4d} images, {total_bboxes:5d} bboxes")

    print("\n" + "=" * 80)
    print("OUTPUT DIRECTORIES")
    print("=" * 80)

    for dataset_name in summary.keys():
        output_dir = PROJECT_ROOT / "data" / "processed" / f"detection_{dataset_name}"
        if output_dir.exists():
            print(f"\n📁 {dataset_name}")
            print(f"   {output_dir}")
            print(f"   ├── data.yaml (YOLO config)")
            print(f"   ├── train/ (YOLO format)")
            print(f"   ├── val/ (YOLO format)")
            print(f"   ├── test/ (YOLO format)")
            print(f"   ├── train_coco.json (COCO format)")
            print(f"   ├── val_coco.json (COCO format)")
            print(f"   └── test_coco.json (COCO format)")

    print("\n" + "=" * 80)
    print("✅ CONVERSION COMPLETED!")
    print("=" * 80)
    print("\nYou can now train YOLO or DETR models:")
    print("  - YOLO: bash scripts/train_yolo.sh yolov8n_ver1")
    print("  - DETR: bash scripts/train_detr.sh detr_ver1")
    print()


if __name__ == "__main__":
    main()
