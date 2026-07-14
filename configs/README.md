# Configuration files

All paths are relative to the project root. Training configs are resolved by
`scripts/train.py`; ablation configs use `extends:` to inherit from `cst.yaml`.

```
configs/
├── training/
│   ├── cst.yaml          # CST (the paper model): 5 CT slices + 1 prior, patience 20, loss v5
│   └── baselines.yaml    # UNet / TransUNet / SwinUNet (same 5-slice input + split as CST)
├── ablation/             # extends cst.yaml, change one thing each (not needed for normal use)
│   ├── window1/3/5/7.yaml          # context-window size (CT slices)
│   ├── without_interaction.yaml    # CST descriptor variants
│   ├── mlp_fusion.yaml
│   ├── fixed_weights.yaml
│   ├── norm_dataset.yaml           # normalization variants
│   └── norm_hu_window.yaml
├── preprocessing/
│   ├── ver1.yaml         # full-body (thoracic + abdominal) preprocessing settings
│   └── ver2.yaml         # mediastinal-only (the main dataset)
└── splits/               # committed CV fold assignments (reproducible, do not edit)
    ├── ver2_fold_assignments.json
    ├── ver1_fold_assignments.json
    └── t1_case_patients.txt        # fully-annotated case_* IDs (T1 tier)
```

## Training config fields

| Section | Key fields |
|---------|-----------|
| `model` | `num_slices` (6 = 5 CT + 1 prior), `base_channels`, `hidden_dim`, `transformer_layers`, `num_heads` |
| `preprocessing` | `context_slices` (2 → offsets [-2..2]), `per_case_norm`, HU window, `infer_stride` |
| `training` | `stage1_epochs`, `batch_size`, `lr_stage1`, `patience`, `ema_decay`, `foreground_sample_weight` |
| `augmentation` | flip / rotation / scale / blur / gamma / intensity-shift / copy-paste probabilities |
| (top level) | `splits_dir` (→ `cv_splits_ver2`), `loss` (`v5`), `seed` |

CST and the baselines use the **same** input window and the **same** split
(`cv_splits_ver2`, the broad-prior 5-fold split written by `src/preprocessing/06_create_cv_splits.py`),
so the comparison is fair.

## Run

```bash
python scripts/train.py --model cst   --dataset ver2 --fold 0 --gpus 0
python scripts/train.py --model unet  --dataset ver2 --fold 0 --gpus 0
```
