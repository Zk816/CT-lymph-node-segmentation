import os
import sys
import yaml
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

from preprocessing import split_dataset, verify_split

def main():
    parser = argparse.ArgumentParser(description='Split dataset into train/val/test')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--annotations', type=str, required=True, help='Path to annotations.json')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    if not os.path.exists(args.annotations):
        print(f"Annotations file not found: {args.annotations}")
        print("Please run preprocessing first")
        sys.exit(1)

    summary = split_dataset(args.annotations, config)

    verify_split(config)

    output_dir = config['splitting']['output_dir']
    print("\nYou can now train using:")
    print(f"Train: {output_dir}/train_annotations.json")
    print(f"Val:   {output_dir}/val_annotations.json")
    print(f"Test:  {output_dir}/test_annotations.json")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)