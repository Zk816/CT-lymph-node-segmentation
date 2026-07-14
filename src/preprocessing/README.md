# Preprocessing

Turns raw NIfTI CT scans into the corridor-cropped `.npy` arrays and CV splits the
models train on. Run the steps in order; each writes into `data/processed/{ver}_new/{patient_id}/`
and skips patients that already have outputs (use `--force` to redo).

## Pipeline

| Step | Script | Output | Notes |
|------|--------|--------|-------|
| 1 | `01_run_totalseg.py` | `totalseg/*.nii.gz` | TotalSegmentator organ masks. Pre-downloads weights once before forking workers. |
| 2 | `02_extract_voi_resample.py` | `ct_voi.npy`, `seg_voi.npy`, `prior_classes/`, `metadata_v2.json` | Crops to the lung-lobe VOI, resamples to 1.5×0.5×0.5 mm. Tier (T1/T2) read from `configs/splits/t1_case_patients.txt`. |
| 3 | `03_create_prior.py` | `prior_voi.npy` | Union of mediastinal structures, dilated → binary anatomical prior. |
| 4 | `04_corridor_crop.py` | `*_corridor.npy` | 256×256 crop centred on the spine, offset anteriorly to the mediastinal axis. `--size 384` for the wider crop. |
| 5 | `05_compute_sdt.py` | `prior_sdt_corridor.npy` | Soft signed-distance transform of the binary prior (∈ [0,1]). |
| 6 | `06_create_cv_splits.py` | `cv_splits_*/fold_{0..4}/{train,val}.json` | 5-fold splits. Folds come from the committed manifest `configs/splits/{ver}_fold_assignments.json`, so they are byte-for-byte reproducible. |

## Key conventions

- **Two datasets.** `--dataset ver2` (mediastinal only, 210 T1) is the default; `ver1` adds the
  abdominal scans (296 T1). Steps 1–5 share patient folders; step 6 picks the dataset.
- **Tiers.** T1 = fully annotated (used in train and val). T2 = partially annotated case_* scans,
  never placed in validation. The T1 case_* list is committed, not derived at runtime.
- **Spacing.** All arrays are at 1.5 mm axial, 0.5 mm in-plane. Corridor = 256 px = 128 mm.
- **Reproducibility.** Splits never depend on directory scan order — only on the committed manifest.

## Run

```bash
# full pipeline for ver2 (default)
for s in 01 02 03 04 05; do python src/preprocessing/${s}_*.py; done
python src/preprocessing/06_create_cv_splits.py --dataset ver2
```
