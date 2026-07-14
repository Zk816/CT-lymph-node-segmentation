# Preprocessing step 6: write the 5-fold CV splits from the committed fold manifest.



import argparse
import json
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]

# prior_corridor.npy is the broad prior produced by steps 03+04 (15 mm + lung lobes); both
# train and val reference it, so the split is consistent by construction across all folds.
DATASETS = {
    "ver2": {
        "data_dir":   _ROOT / "data/processed/ver2_new",
        "manifest":   _ROOT / "configs/splits/ver2_fold_assignments.json",
        "prior_file": "prior_corridor.npy",
        "splits_dir": "cv_splits_ver2",
    },
    "ver1": {
        "data_dir":   _ROOT / "data/processed/ver1_new",
        "manifest":   _ROOT / "configs/splits/ver1_fold_assignments.json",
        "prior_file": "prior_corridor.npy",
        "splits_dir": "cv_splits_ver1",
    },
}


# Build one patient's split record (paths + positive/negative slice lists).
def build_record(patient_dir: Path, prior_file: str) -> dict | None:
    ct      = patient_dir / "ct_voi_corridor.npy"
    seg     = patient_dir / "seg_voi_corridor.npy"
    seg_voi = patient_dir / "seg_voi.npy"
    prior   = patient_dir / prior_file
    valid   = patient_dir / "valid_mask_corridor.npy"
    meta_path = patient_dir / "metadata_v2.json"
    if not all(p.exists() for p in (ct, seg, seg_voi, prior, valid, meta_path)):
        return None

    with open(meta_path) as f:
        meta = json.load(f)

    seg_arr = np.load(seg_voi, mmap_mode="r")
    Z = int(seg_arr.shape[0])
    pos = [int(z) for z in range(Z) if int(np.asarray(seg_arr[z]).sum()) > 0]
    neg = [z for z in range(Z) if z not in set(pos)]

    # Fraction of voxels inside the anatomy prior (expected ~0.74).
    prior_arr = np.load(prior, mmap_mode="r")
    coverage = float((np.asarray(prior_arr) > 0).mean())

    return {
        "patient_id":          meta["patient_id"],
        "ct_path":             str(ct),
        "seg_path":            str(seg),
        "prior_path":          str(prior),
        "valid_mask_path":     str(valid),
        "tier":                int(meta["tier"]),
        "n_total_slices":      Z,
        "n_positive_slices":   len(pos),
        "positive_slices_voi": pos,
        "negative_slices_voi": neg,
        "prior_coverage":      coverage,
    }


# Emit fold_{0..4}/train.json + val.json.
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(DATASETS), default="ver2",
                        help="Which dataset to build splits for (default: ver2)")
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    cfg = DATASETS[args.dataset]
    data_dir = cfg["data_dir"]

    if not cfg["manifest"].exists():
        raise SystemExit(
            f"Fold manifest not found: {cfg['manifest']}\n"
            f"This file is version-controlled and defines the paper's fold assignment."
        )
    with open(cfg["manifest"]) as f:
        assign = json.load(f)                           
    print(f"[{args.dataset}] manifest: {len(assign)} T1 patients across {args.n_folds} folds")

                                                            
    records, missing = {}, []
    for pid in assign:
        rec = build_record(data_dir / pid, cfg["prior_file"])
        if rec is None:
            missing.append(pid)
        else:
            records[pid] = rec
    if missing:
        raise SystemExit(
            f"{len(missing)} manifest patients are missing corridor arrays "
            f"(run steps 1-5 first): {missing[:8]}{' ...' if len(missing) > 8 else ''}"
        )
    print(f"[{args.dataset}] built {len(records)} records")

                                                                           
                                    
    splits_base = data_dir / cfg["splits_dir"]
    for fold in range(args.n_folds):
        fold_dir = splits_base / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        val   = [records[p] for p in sorted(records) if assign[p] == fold]
        train = [records[p] for p in sorted(records) if assign[p] != fold]

        with open(fold_dir / "val.json",   "w") as f:
            json.dump(val,   f, indent=2)
        with open(fold_dir / "train.json", "w") as f:
            json.dump(train, f, indent=2)

        # Report mean prior coverage for train and val; they should be similar.
        tr_cov = float(np.mean([r["prior_coverage"] for r in train]))
        va_cov = float(np.mean([r["prior_coverage"] for r in val]))
        flag = ""
        if va_cov < 0.6 * tr_cov or va_cov < 0.4:
            flag = "  (note: val coverage below train; expected ~0.74)"
        print(f"  fold {fold}: train={len(train)} T1  val={len(val)} T1  "
              f"prior_cov train={tr_cov:.3f} val={va_cov:.3f}{flag}")

    print(f"\nSplits written to {splits_base}")


if __name__ == "__main__":
    main()
