# Evaluation

Turns trained checkpoints into the paper's numbers and figures. All inference uses EMA weights,
**mean per-patient Dice** (TTA off, no postprocessing) — the same metric as the training loop
and nnUNet.

## `common.py` — shared core (import, don't copy)

Everything reused across the scripts lives here, so there is one source of truth:

- **Config** — `DATASET_CFG` (splits, per-model prior overrides, nnUNet roots, checkpoint roots),
  `MODEL_ORDER/LABEL/COLOR`, `THRESHOLD`, `SPACING_ZYX`.
- **Inference** — `load_model`, `run_inference`, `load_nnunet_pred`, `load_val_dict`.
- **Metrics** — `dice`, `patient_metrics`, `short_axis_mm`, `stratum`, `node_metrics`.
- **3D meshes** — `mask_to_mesh`, `render_mesh`, `setup_ax`.
- **Case selection** — `load_dice_lookup`, `select_cases` (random success/failure sampling).

All models are evaluated on the same broad-prior split with EMA weights, so figures and tables
use identical inputs across models.

## Scripts

| File | Produces |
|------|----------|
| `metrics.py` | Library: `evaluate_checkpoint` (mean per-patient Dice), `size_stratified_dice`. Used by `scripts/evaluate.py`. |
| `eval_all_models.py` | Runs CST + baselines + nnUNet over all folds → `table1_overall` + `table2_size_strat` (caches per fold). |
| `dataset_statistics.py` | Patient/node counts, HU and size distributions, LaTeX summary table. |
| `gen_fold_table_chart.py` | Per-fold Dice table + bar chart. |
| `gen_sizestrat_table.py` | Size-stratified Dice table (reads `eval_all_models` caches). |
| `gen_perpatient_ttest.py` | Paired per-patient t-test, CST vs each baseline (reads caches). |
| `viz_2d_comparison.py` | 2D panels: CT + GT vs each model. Random success/failure cases (`--seed`, `--n`). |
| `viz_3d_paper.py` | 3D meshes. Random composites, or explicit `--patients`, optional `--colored`. |

## Typical run

```bash
python src/evaluation/eval_all_models.py                 # tables (run first; fills the cache)
python src/evaluation/gen_sizestrat_table.py             # uses the cache
python src/evaluation/viz_3d_paper.py  --gpu 0 --seed 0  # random success/failure figures
python src/evaluation/viz_3d_paper.py  --gpu 0 --patients MED_LYMPH_066 --colored
```

## Notes

- **Prior must match training** — handled by `DATASET_CFG` per-model split overrides; don't hardcode.
- **nnUNet** predictions are read from its results dir, never recomputed.
- Results and figures are written under `archive/results_paper/`.
