# Preprocessing step 4: crop the corridor (ver2: 256px spine-anchored mediastinum;
# ver1: 384px aorta-anchored full-body).

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

SPACING = (1.5, 0.5, 0.5)
SAFETY_MM = 35.0          # hard safety zone (mm) around anchor structures
EXCLUDED_HU = -1024.0

LUNG_STRUCTURES = [
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
]

# Per-dataset corridor settings (paper Step 4).
DATASET_CFG = {
    "ver2": {"size": 256, "anchor": "spine", "anterior_mm": 30.0,
             "safety": ["aorta", "heart"]},
    "ver1": {"size": 384, "anchor": "aorta", "anterior_mm": 0.0,
             "safety": ["aorta", "inferior_vena_cava"]},
}


                

# Mark lung/bone voxels to exclude from centre detection (safety structures + GT protected).
def _build_exclusion_mask(
    ct: np.ndarray,
    seg: np.ndarray,
    pc_dir: Path,
    safety_structures: list,
    spacing: tuple = SPACING,
) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    Z, H, W = ct.shape

    lung_mask = np.zeros((Z, H, W), dtype=bool)
    for name in LUNG_STRUCTURES:
        f = pc_dir / f"{name}.npy"
        if f.exists():
            lung_mask |= np.load(str(f), mmap_mode="r").astype(bool)

    if not lung_mask.any():
        lung_mask = (ct >= -950) & (ct < -500)

    bone_mask  = ct > 400
    candidates = lung_mask | bone_mask

    anchor_mask = np.zeros((Z, H, W), dtype=bool)
    for name in safety_structures:
        f = pc_dir / f"{name}.npy"
        if f.exists():
            anchor_mask |= np.load(str(f), mmap_mode="r").astype(bool)

    if anchor_mask.any():
        dist_mm          = distance_transform_edt(~anchor_mask, sampling=spacing)
        dist_protection  = dist_mm <= SAFETY_MM
    else:
        dist_protection  = np.zeros((Z, H, W), dtype=bool)

    labeled_protection = seg > 0
    protection = labeled_protection | dist_protection
    return candidates & ~protection


                                   

# ver2 centre: vertebral body (HU>400, posterior 40%) offset anteriorly by anterior_mm.
def _spine_anchored_center(ct, seg, anterior_mm, spacing=SPACING):
    Z, H, W = ct.shape
    row_cutoff = int(H * 0.60)   # rows >= cutoff are the posterior 40%

    coms = []
    for z in range(Z):
        bone_post = ct[z, row_cutoff:, :] > 400
        if bone_post.any():
            rows, cols = np.where(bone_post)
            coms.append((z, float(np.mean(rows)) + row_cutoff, float(np.mean(cols))))

    if coms:
        mid_z  = Z // 2
        _, vy, vx = min(coms, key=lambda c: abs(c[0] - mid_z))
        offset_px = anterior_mm / spacing[1]
        cy = float(np.clip(vy - offset_px, 0, H - 1))
        cx = float(np.clip(vx,             0, W - 1))
        return cy, cx

    if seg.any():
        _, ys, xs = np.where(seg > 0)
        return float(np.mean(ys)), float(np.mean(xs))
    return float(H // 2), float(W // 2)


# ver1 centre: median aorta centroid across the Z-slices where the aorta appears.
def _aorta_anchored_center(seg, pc_dir, shape):
    Z, H, W = shape
    f = pc_dir / "aorta.npy"
    if f.exists():
        aorta = np.load(str(f), mmap_mode="r").astype(bool)
        cys, cxs = [], []
        for z in range(Z):
            ys, xs = np.where(aorta[z])
            if len(ys):
                cys.append(float(np.mean(ys))); cxs.append(float(np.mean(xs)))
        if cys:
            return float(np.median(cys)), float(np.median(cxs))
    if seg.any():
        _, ys, xs = np.where(seg > 0)
        return float(np.mean(ys)), float(np.mean(xs))
    return float(H // 2), float(W // 2)


# (y1, y2, x1, x2) crop bounds around the corridor centre.
def _compute_crop_bounds(ct, seg, pc_dir, cfg) -> tuple[int, int, int, int]:
    Z, H, W = ct.shape
    crop = cfg["size"]
    if cfg["anchor"] == "aorta":
        cy, cx = _aorta_anchored_center(seg, pc_dir, ct.shape)
    else:
        cy, cx = _spine_anchored_center(ct, seg, cfg["anterior_mm"])
    cy, cx = int(round(cy)), int(round(cx))
    half   = crop // 2

    y1 = int(np.clip(cy - half, 0, max(0, H - crop)))
    y2 = y1 + crop
    x1 = int(np.clip(cx - half, 0, max(0, W - crop)))
    x2 = x1 + crop

                                                             
    if y2 > H:
        y2 = H; y1 = max(0, H - crop)
    if x2 > W:
        x2 = W; x1 = max(0, W - crop)

    return y1, y2, x1, x2


                        

# Crop one patient's ct/seg/prior/valid to the corridor (canonical filenames).
def process_one(patient_dir: Path, cfg: dict, force: bool = False) -> dict:
    ct_out   = patient_dir / "ct_voi_corridor.npy"
    seg_out  = patient_dir / "seg_voi_corridor.npy"
    pri_out  = patient_dir / "prior_corridor.npy"
    val_out  = patient_dir / "valid_mask_corridor.npy"

    if all(f.exists() for f in [ct_out, seg_out, pri_out, val_out]) and not force:
        arr = np.load(str(ct_out), mmap_mode="r")
        return {"patient": patient_dir.name, "status": "skip", "shape": arr.shape}

    ct    = np.load(str(patient_dir / "ct_voi.npy"  )).astype(np.float32)
    seg   = np.load(str(patient_dir / "seg_voi.npy" )).astype(np.uint8)
    prior = np.load(str(patient_dir / "prior_voi.npy"))
    # valid_mask is all-ones for T1 (the released setting); create it if absent.
    vm_path = patient_dir / "valid_mask_voi.npy"
    valid = np.load(str(vm_path)) if vm_path.exists() else np.ones_like(seg, dtype=np.uint8)
    pc_dir = patient_dir / "prior_classes"

    excl_mask   = _build_exclusion_mask(ct, seg, pc_dir, cfg["safety"])
    ct_excl     = ct.copy()
    ct_excl[excl_mask] = EXCLUDED_HU

    y1, y2, x1, x2 = _compute_crop_bounds(ct_excl, seg, pc_dir, cfg)
    shape = (ct.shape[0], y2 - y1, x2 - x1)

                         
    ct_corr    = ct_excl[:, y1:y2, x1:x2]
    seg_corr   = seg    [:, y1:y2, x1:x2]
    prior_corr = prior  [:, y1:y2, x1:x2]
    valid_corr = valid  [:, y1:y2, x1:x2]

             
    np.save(str(ct_out),  ct_corr)
    np.save(str(seg_out), seg_corr)
    np.save(str(pri_out), prior_corr.astype(np.float32))
    np.save(str(val_out), valid_corr.astype(np.uint8))

                                                          
    meta_path = patient_dir / "metadata_v2.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        meta["corridor_crop"] = {
            "y1": y1, "y2": y2, "x1": x1, "x2": x2,
            "size": cfg["size"], "anchor": cfg["anchor"], "safety_mm": SAFETY_MM,
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    return {"patient": patient_dir.name, "status": "done",
            "shape": shape, "crop": (y1, y2, x1, x2)}


                     


# CLI arguments.
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASET_CFG), default="ver2",
                   help="ver2 = 256px spine-anchored; ver1 = 384px aorta-anchored")
    p.add_argument("--workers",     type=int,  default=8)
    p.add_argument("--force",       action="store_true", help="reprocess even if output exists")
    p.add_argument("--case",        default=None,        help="process a single case_id (debugging)")
    p.add_argument("--output-dir",  default=None,
                   help="Override patient data root (default: data/processed/<dataset>_new)")
    return p.parse_args()


# Run step 4 over all patients.
def main():
    args = parse_args()
    cfg = DATASET_CFG[args.dataset]
    data_root = Path(args.output_dir) if args.output_dir \
        else _ROOT / f"data/processed/{args.dataset}_new"

    patient_dirs = sorted([
        p for p in data_root.iterdir()
        if p.is_dir() and not p.name.startswith("cv_splits")
    ])
    print(f"[{args.dataset}] {len(patient_dirs)} patient dirs in {data_root}  "
          f"(corridor {cfg['size']}px, {cfg['anchor']}-anchored)")

    if args.case:
        patient_dirs = [p for p in patient_dirs if p.name == args.case]
        if not patient_dirs:
            print(f"ERROR: case '{args.case}' not found"); return

    print(f"\n--- Apply corridor crop  (workers={args.workers}) ---")
    done = skipped = errors = 0

    if args.workers == 1 or args.case:
        for pdir in tqdm(patient_dirs, desc="corridor crop"):
            try:
                r = process_one(pdir, cfg, force=args.force)
                if r["status"] == "skip":
                    skipped += 1
                else:
                    done += 1
                    tqdm.write(f"  {r['patient']}  shape={r['shape']}  crop={r['crop']}")
            except Exception as e:
                errors += 1
                tqdm.write(f"  ERROR {pdir.name}: {e}")
    else:
        from functools import partial
        _worker = partial(process_one, cfg=cfg, force=args.force)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(_worker, p): p for p in patient_dirs}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="corridor crop"):
                pdir = futures[fut]
                try:
                    r = fut.result()
                    if r["status"] == "skip":
                        skipped += 1
                    else:
                        done += 1
                except Exception as e:
                    errors += 1
                    tqdm.write(f"  ERROR {pdir.name}: {e}")

    print(f"\nCorridor crop done: {done} processed, {skipped} skipped, {errors} errors.")

    import random
    sample = random.choice(patient_dirs)
    arr = np.load(str(sample / "ct_voi_corridor.npy"), mmap_mode="r")
    print(f"Sanity check  {sample.name}:  corridor shape = {arr.shape}  "
          f"(expected (Z, {cfg['size']}, {cfg['size']}))")

    print("\nDone. Next: run src/preprocessing/05_compute_sdt.py then "
          "06_create_cv_splits.py to (re)generate the CV splits.")


if __name__ == "__main__":
    main()
