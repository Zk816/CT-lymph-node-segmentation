# Preprocessing step 5: compute the soft signed-distance-transform prior from the binary prior.



import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

_ROOT = Path(__file__).resolve().parents[2]
VER2_NEW_DIR = _ROOT / "data/processed/ver2_new"
SPACING_XY = 0.5                   


_FORCE = False                  


# Build one patient's prior_sdt_corridor.npy.
def process_one(patient_dir: Path) -> str:
    prior_path = patient_dir / "prior_corridor.npy"
    out_path   = patient_dir / "prior_sdt_corridor.npy"

    if not prior_path.exists():
        return f"SKIP {patient_dir.name}: no prior_corridor.npy"
    if out_path.exists() and not _FORCE:
        return f"SKIP {patient_dir.name}: already done"

    prior = np.load(str(prior_path), mmap_mode="r")                               
    Z, H, W = prior.shape
    sdt_vol = np.zeros((Z, H, W), dtype=np.float32)

    for z in range(Z):
        mask = prior[z] > 0.5           
        if mask.any():
            outside_px = distance_transform_edt(~mask)
            inside_px  = distance_transform_edt(mask)
            sdt_mm     = (outside_px - inside_px) * SPACING_XY
        else:
                                                                         
            sdt_mm = np.full((H, W), 50.0, dtype=np.float32)

        sdt_vol[z] = (np.tanh(sdt_mm / 20.0).astype(np.float32) + 1.0) / 2.0

    np.save(str(out_path), sdt_vol)
    return f"OK  {patient_dir.name}  shape={sdt_vol.shape}"


# Run step 5 over all patients.
def main():
    global _FORCE
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ver2", "ver1"], default="ver2",
                        help="Selects the default data root")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--data-dir", default=None,
                        help="Default: data/processed/<dataset>_new")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    _FORCE = args.force

    if args.data_dir is None:
        args.data_dir = str(_ROOT / f"data/processed/{args.dataset}_new")
    data_dir = Path(args.data_dir)
    patients = sorted(p for p in data_dir.iterdir()
                      if p.is_dir() and (p / "prior_corridor.npy").exists())
    print(f"Found {len(patients)} patients in {data_dir}")

    with mp.Pool(args.workers) as pool:
        for msg in pool.imap_unordered(process_one, patients, chunksize=4):
            print(msg, flush=True)

    print("Done.")


if __name__ == "__main__":
    main()
