# Training

`trainer.py` is a library — the entry point is `scripts/train.py`, which loads a config,
picks the model/loss, and calls into here. Do not run `trainer.py` directly.

## What it provides

- **Model wrappers** (`UNetWrapper`, `TransUNetWrapper`, `SwinUNetWrapper`) — make the
  baselines emit the same 5-tuple as CST so the loop is model-agnostic.
- **`EMA`** — exponential moving average of weights. EMA weights are what get validated and
  shipped; always `apply_shadow` before evaluating a checkpoint.
- **`train_epoch`** — one epoch: AMP (bf16), gradient accumulation, grad clipping, EMA update.
- **`validate_fast`** — mean per-patient Dice/precision/recall, no postprocessing. This is the
  canonical metric and matches nnUNet's `foreground_mean`.
- **`infer_volume` / `_run_infer`** — Gaussian-weighted sliding-window inference, optional flip TTA.
- **`make_loader`, `save_ckpt`, `load_weights_only`, `save_plots`** — the supporting plumbing.

## Validation prior

`_resolve_val_prior` rebuilds the validation prior channel exactly as the dataset builds it at
train time. This matters: feeding a binary prior at val to an SDT-trained model collapses Dice
to ~0.05. Keep it in sync with `dataset.py` if you change the prior logic.

## Fairness checklist

Same corridor data, same patients/splits, same seed (`--seed 0`), TTA off, mean per-patient
Dice. All models train on the same T1-only set with `--stage1-only`.
