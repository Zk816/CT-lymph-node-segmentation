# Data

`dataset.py` is the runtime DataLoader (`LymphNodeDatasetV17`). It reads the corridor `.npy`
arrays listed in a fold's `train.json` / `val.json` and produces training crops on the fly.

## What one sample is

`__getitem__` returns `(img, mask, valid_mask, tier)`:

- `img` — `(num_slices, 256, 256)` float32: 5 CT context slices at Z offsets `[-2..2]` plus
  1 prior channel (binary, SDT, or carina-blended depending on config).
- `mask` — `(1, 256, 256)` binary GT.
- `valid_mask` — `(1, 256, 256)`: all-ones for T1; restricted to the labelled region for T2.
- `tier` — 1 or 2.

## How crops are chosen

- **Foreground sampling.** Positive slices are oversampled (`foreground_sample_weight`).
  `node_run_sampling` weights by node group rather than slice count so large nodes don't
  dominate. T2 negatives get zero weight (never sampled as the centre).
- **Spatial crop.** 256×256 centred on a node centroid (positive) or a random location inside
  the prior bbox (negative).
- **Copy-paste + augmentation.** Optional copy-paste of nodes from other patients, then
  scale/flip/rotation/blur. No elastic deformation (it destroys the ~20px node signal).

## Normalization

Per-case soft-tissue z-score by default: `clip((HU − μ)/σ, −3, 3)` mapped to `[0,1]`, with μ/σ
from the soft-tissue HU window. `prior_region_norm` restricts μ/σ to voxels inside the prior.

## Prior channel

Controlled by config flags resolved in `__init__`: `use_sdt_prior` swaps the binary prior for
its SDT; `carina_blend` mixes in a carina-relative Z coordinate. Many other flags
(`use_vesselness_channel`, `use_blob_channel`, `z_grad_channels`, …) are experimental input
variants — each has a one-line comment at its definition. The paper model uses the plain
binary prior.
