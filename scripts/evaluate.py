"""Evaluate a trained checkpoint using canonical per-patient Dice protocol.

Usage:
  python scripts/evaluate.py \\
    --checkpoint results/cst/fold_0/stage1_best.pth \\
    --splits-dir data/processed/ver2_new/cv_splits_ver2/fold_0 \\
    --device cuda:0
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import evaluate_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--splits-dir", required=True)
    p.add_argument("--device",     default="cuda:0")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--threshold",  type=float, default=0.5)
    args = p.parse_args()

    val_json = f"{args.splits_dir}/val.json"
    results  = evaluate_checkpoint(
        ckpt_path=args.checkpoint,
        val_json=val_json,
        device=args.device,
        batch_size=args.batch_size,
        threshold=args.threshold,
    )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
