# Losses

All losses in `combined.py` take the model's 5-tuple output plus `(target, valid_mask,
tier_flags, sdt)` and return a scalar. `valid_mask` zeros the loss outside the annotated
region (needed for partially-labelled T2 patients); `tier_flags` gates the boundary term to
fully-labelled T1 patients only.

## The default

**`CombinedLossV5`** is the paper loss, selected with `--loss v5`:

```
0.4 × Tversky(α=0.3, β=0.7)   recall-biased overlap (FN penalised 2.3× FP)
0.3 × SoftDice                differentiable volume overlap
0.2 × BoundaryLoss            SDT-weighted boundary sharpening (T1 only)
0.1 × Focal(γ=1.0, α=0.75)    hard-example weighting
```

## Building blocks

- `SoftDiceLoss`, `FocalLoss`, `BoundaryLoss`, `TverskyLoss` — the primitives.
- `_masked_dice_focal` — valid-mask-weighted Dice+Focal used inside the combined losses.
- `compute_sdt_batch` — signed distance transform of the GT, fed to the boundary term.

Pick a loss with the `--loss` flag (`v5`, `v10`, …); the one-line comment above each class
states its formula.
