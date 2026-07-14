"""Run all CST ablation variants sequentially on fold_0.

Ablations (each compared against the cst_paper baseline):
  window1 / window3 / window5 / window7  - context window size
  without_interaction                    - drop the mean*std descriptor
  fixed_weights                          - uniform slice weights, no transformer
  mlp_fusion                             - MLP instead of transformer
  norm_dataset                           - dataset-wide HU normalisation
  norm_hu_window                         - fixed HU window normalisation

The variant ablations carry model.variant in their config; scripts/train.py reads it.

Usage:
  python scripts/run_ablations.py --gpus 0,1,2
"""

import argparse
import subprocess
import sys

ABLATIONS = [
    ("window1",             "configs/ablation/window1.yaml"),
    ("window3",             "configs/ablation/window3.yaml"),
    ("window5",             "configs/ablation/window5.yaml"),
    ("window7",             "configs/ablation/window7.yaml"),
    ("without_interaction", "configs/ablation/without_interaction.yaml"),
    ("fixed_weights",       "configs/ablation/fixed_weights.yaml"),
    ("mlp_fusion",          "configs/ablation/mlp_fusion.yaml"),
    ("norm_dataset",        "configs/ablation/norm_dataset.yaml"),
    ("norm_hu_window",      "configs/ablation/norm_hu_window.yaml"),
]

SPLITS = "data/processed/ver2_new/cv_splits_ver2/fold_0"
OUTROOT = "results/ablation_studies"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0,1,2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    for name, cfg in ABLATIONS:
        cmd = [
            sys.executable, "scripts/train.py",
            "--model", "cst",
            "--config", cfg,
            "--splits-dir", SPLITS,
            "--output-dir", f"{OUTROOT}/abl_{name}/fold_0",
            "--gpus", args.gpus,
            "--loss", "v5",
            "--num-workers", str(args.workers),
            "--seed", str(args.seed),
        ]
        print(f"\n=== Running ablation: {name} ===")
        print(f"  cmd: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"  Done: {name}")


if __name__ == "__main__":
    main()
