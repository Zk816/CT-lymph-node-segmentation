# Preprocessing step 3: build the anatomical prior mask from per-organ masks.
# Prior = union(7 mediastinal structures + 5 lung lobes) dilated 15 mm, covering
# ~74% of the corridor. A tighter prior (fewer structures or a smaller dilation
# radius) reduces recall, so this configuration is fixed across all experiments.

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

_ROOT = Path(__file__).resolve().parents[2]

PRIOR_CLASSES = [
    "heart", "aorta", "pulmonary_artery",
    "superior_vena_cava", "inferior_vena_cava",
    "trachea", "esophagus",
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
]
TARGET_SPACING = (0.5, 0.5, 1.5)
DILATION_MM = 15.0


# Build one patient's prior_voi.npy.
def process_one(patient_dir: Path, force: bool = False) -> dict:
    meta_path = patient_dir / "metadata_v2.json"
    prior_dir = patient_dir / "prior_classes"
    if not meta_path.exists() or not prior_dir.exists():
        return {"patient_id": patient_dir.name, "status": "missing"}

    sentinel = patient_dir / "prior_voi.npy"
    if sentinel.exists() and not force:
        return {"patient_id": patient_dir.name, "status": "skipped"}

    try:
        with open(meta_path) as f:
            meta = json.load(f)
        shape = tuple(meta["voi_shape"])              

        union = np.zeros(shape, dtype=np.uint8)
        found = []
        for cls in PRIOR_CLASSES:
            p = prior_dir / f"{cls}.npy"
            if p.exists():
                arr = np.load(str(p), mmap_mode="r")
                if arr.shape == shape:
                    union = np.maximum(union, arr)
                    found.append(cls)

        if not found:
            return {"patient_id": patient_dir.name, "status": "no_classes"}

                                                                                   
                                                              
        dist = distance_transform_edt(~union.astype(bool),
                                      sampling=(TARGET_SPACING[2],           
                                                TARGET_SPACING[0],           
                                                TARGET_SPACING[1]))          
        dilated = (dist <= DILATION_MM).astype(np.float32)

        np.save(str(patient_dir / "prior_voi.npy"), dilated)
        return {"patient_id": patient_dir.name, "status": "ok", "found": found}

    except Exception as e:
        return {"patient_id": patient_dir.name, "status": "error", "msg": str(e)}


# Run step 3 over all patients.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ver2", "ver1"], default="ver2",
                        help="Selects the default data root (prior recipe is identical for both)")
    parser.add_argument("--output-dir", default=None,
                        help="Default: data/processed/<dataset>_new")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--patient", default=None)
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing prior_voi.npy")
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"data/processed/{args.dataset}_new"
    out_base = _ROOT / args.output_dir
    dirs = sorted(out_base.iterdir()) if out_base.exists() else []
    dirs = [d for d in dirs if d.is_dir() and (d / "ct_voi.npy").exists()]
    if args.patient:
        dirs = [d for d in dirs if d.name == args.patient]
    print(f"Processing {len(dirs)} patients (force={args.force})")

    ok, skip, err = 0, 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in as_completed({ex.submit(process_one, d, args.force): d for d in dirs}):
            r = res.result()
            s = r["status"]
            if s == "ok":
                ok += 1
            elif s == "skipped":
                skip += 1
            else:
                err += 1
                print(f"  {r['patient_id']}: {s} {r.get('msg', '')[:80]}")

    print(f"Done: {ok} ok, {skip} skipped, {err} errors")


if __name__ == "__main__":
    main()
