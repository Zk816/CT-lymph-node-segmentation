# Models

All models take a 6-channel input `(B, 6, 256, 256)` — 5 CT context slices plus 1 prior
channel — and output a single-channel segmentation logit map. Baselines are trained from
scratch (no ImageNet weights) so the comparison to CST is fair.

| File | Model | Builder | Params | Role |
|------|-------|---------|--------|------|
| `cst.py` | `CSTUNetV2` | class | ~8.2M | **Paper model.** 2.5D Cross-Slice Transformer UNet. |
| `unet.py` | SMP UNet (ResNet50) | `build_unet` | ~32.5M | Baseline. |
| `swinunet.py` | SMP UNet (SwinV2-Tiny) | `build_swinunet` | ~31.7M | Baseline. |
| `transunet.py` | `TransUNet` (ResNet50+ViT) | `create_transunet` | ~99M | Baseline. |

## CST architecture (`cst.py`)

```
input (B, 6, H, W)
  └─ ContextualSliceTransformer
        per-slice descriptors [mean, std, adj-diff, mean*std]
        → small transformer → softmax slice weights
        → weighted fuse + spatial diff map → context_conv
  └─ UNet encoder/decoder (DoubleConv / Down / Up, shared-weight encoder)
        → out_conv (B, 1, H, W)  + 2 deep-supervision heads (H/2, H/4)
```

`forward` returns a 5-tuple `(logits, ds1, ds2, slice_weights, diff_energy)`. The baseline
wrappers in `training/trainer.py` emit the same 5-tuple (with `None` placeholders) so the
training loop is model-agnostic.

The `variant` argument on `CSTUNetV2` selects the ablation (`full`, `no_interaction`,
`mlp_fusion`, `fixed_weights`); `full` is the paper model.
