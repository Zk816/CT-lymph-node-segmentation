#!/bin/bash
# Convert segmentation datasets to detection format (YOLO + COCO)
#
# This script converts ver1 and ver2 segmentation datasets to detection format
# supporting both YOLO and DETR models.
#
# Usage:
#   ./scripts/preprocessing/convert_to_detection_format.sh
#
# Or run the Python module directly:
#   python -m preprocessing.detection_conversion

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$PROJECT_ROOT"

echo "=========================================="
echo "Converting Datasets to Detection Format"
echo "=========================================="
echo "Project root: $PROJECT_ROOT"
echo ""

# Run Python conversion
python3 << 'EOF'
import sys
from pathlib import Path

# Add src to path
PROJECT_ROOT = Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.detection_conversion import convert_to_detection_format

# Configuration
SOURCE_BASE = PROJECT_ROOT / "data" / "processed"
OUTPUT_BASE = PROJECT_ROOT / "data" / "processed"

DATASETS = {
    "ver1": {
        "source": SOURCE_BASE / "ver1",
        "output": OUTPUT_BASE / "detection_ver1"
    },
    "ver2": {
        "source": SOURCE_BASE / "ver2",
        "output": OUTPUT_BASE / "detection_ver2"
    }
}

# Convert each dataset
summary = {}
for dataset_name, paths in DATASETS.items():
    if not paths["source"].exists():
        print(f"\n⚠️  Warning: Source directory not found: {paths['source']}")
        continue

    stats = convert_to_detection_format(
        source_dir=paths["source"],
        output_dir=paths["output"],
        dataset_name=dataset_name,
        padding=2,
        min_area=5
    )
    summary[dataset_name] = stats

# Print summary
print("\n" + "="*80)
print("CONVERSION COMPLETED")
print("="*80)

for dataset_name, stats in summary.items():
    print(f"\n{dataset_name}:")
    for split, split_stats in stats.items():
        yolo_stats = split_stats['yolo']
        print(f"  {split}: {yolo_stats['total_images']} images, {yolo_stats['total_bboxes']} bboxes")

print("\nOutput directories:")
for dataset_name, paths in DATASETS.items():
    if paths["output"].exists():
        print(f"  {dataset_name}: {paths['output']}")
        print(f"    - YOLO: {paths['output'] / 'data.yaml'}")
        print(f"    - COCO: {paths['output'] / '*_coco.json'}")

print("\n" + "="*80)
EOF

echo ""
echo "Done!"