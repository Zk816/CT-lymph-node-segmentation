"""Stage-1 training entry point for the 2.5D CST UNet and baseline comparison models.

Examples:
  python scripts/train.py --model cst --fold 0 --gpus 0,1,2 --seed 0
  python scripts/train.py --model unet --fold 0 --gpus 0,1,2 --seed 0
  python scripts/train.py --config configs/ablation/window1.yaml --fold 0 --gpus 0
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.tensorboard import SummaryWriter

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from src.models.cst import CST
from src.losses.combined import CombinedLossV5, CombinedLossV10
from src.training.trainer import (
    EMA, make_loader, train_epoch, validate_fast, resolve_val_prior,
    warmup_cosine_lr, save_ckpt,
)

MODEL_CONFIGS = {
    "cst":       "configs/training/cst.yaml",
    "unet":      "configs/training/baselines.yaml",
    "transunet": "configs/training/baselines.yaml",
    "swinunet":  "configs/training/baselines.yaml",
}
# Canonical 5-fold split roots per dataset (T1-only, paper protocol).
SPLITS_ROOTS = {
    "ver2": "data/processed/ver2_new/cv_splits_ver2",  # mediastinal (main)
    "ver1": "data/processed/ver1_new/cv_splits_ver1",  # full-body
}
SPLITS_ROOT = SPLITS_ROOTS["ver2"]  # default
LOSSES = {"v5": CombinedLossV5, "v10": CombinedLossV10}


class _SegWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        logits = self.net(x)
        z = torch.zeros(1, device=x.device)
        return (logits, z, z, None, None)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins). Returns a new dict."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(cfg_path: str) -> dict:
    """Load a YAML config, resolving an optional `extends:` parent (deep-merged).

    Ablation configs in configs/ablation/ only specify the fields they change and
    declare `extends: configs/training/cst.yaml`; this resolves the full config.
    """
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    parent = cfg.pop("extends", None)
    if parent:
        parent_path = parent if Path(parent).is_absolute() else str(_ROOT / parent)
        cfg = _deep_merge(load_config(parent_path), cfg)
    return cfg


def build_model(name, in_ch, variant="full"):
    import segmentation_models_pytorch as smp
    if name == "cst":
        return None
    if name == "unet":
        return _SegWrapper(smp.Unet(encoder_name="resnet50", encoder_weights=None,
                                    in_channels=in_ch, classes=1))
    if name == "swinunet":
        return _SegWrapper(smp.Unet(encoder_name="tu-swinv2_tiny_window8_256",
                                    encoder_weights=None, in_channels=in_ch, classes=1))
    if name == "transunet":
        from src.models.transunet import TransUNet
        return _SegWrapper(TransUNet(in_channels=in_ch, img_size=256))
    raise ValueError(f"Unknown model: {name}")


def main():
    p = argparse.ArgumentParser(description="Train a 2.5D segmentation model (Stage 1)")
    p.add_argument("--model", choices=list(MODEL_CONFIGS), default="cst")
    p.add_argument("--config", default=None, help="Override config path")
    p.add_argument("--dataset", choices=list(SPLITS_ROOTS), default="ver2",
                   help="Which dataset to train on (selects the 5-fold split root)")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--exp-version", default="v1",
                   help="Experiment version label; outputs go to results/<model>/<version>/fold_<n>/")
    p.add_argument("--splits-dir", default=None,
                   help="Override splits directory (takes precedence over --dataset/--fold)")
    p.add_argument("--output-dir", default=None,
                   help="Override output dir (default: results/<model>/<exp-version>/fold_<fold>)")
    p.add_argument("--gpus", default="0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--loss", choices=list(LOSSES), default="v5")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--ablation-variant", default="full",
                   choices=["full", "no_interaction", "mlp_fusion", "fixed_weights"])
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg_path = args.config or MODEL_CONFIGS[args.model]
    config = load_config(cfg_path)

    splits = args.splits_dir or f"{SPLITS_ROOTS[args.dataset]}/fold_{args.fold}"
    out_dir = Path(args.output_dir
                   or f"results/{args.model}/{args.exp_version}/fold_{args.fold}")
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    gpu_ids = [int(g) for g in args.gpus.split(",")]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    n_gpus = len(gpu_ids)

    with open(Path(splits) / "train.json") as f:
        train_all = json.load(f)
    with open(Path(splits) / "val.json") as f:
        val_records = json.load(f)
    tier1_train = [r for r in train_all if r["tier"] == 1]
    print(f"Train: {len(tier1_train)} T1 | Val: {len(val_records)} T1", flush=True)

    if config["preprocessing"].get("norm_strategy") == "dataset":
        all_vox = []
        for r in tier1_train:
            ct = np.load(r["ct_path"], mmap_mode="r").astype(np.float32).ravel()
            fg = ct[(ct > -50.0) & (ct < 300.0)]
            if len(fg) > 500:
                all_vox.append(fg)
        combined = np.concatenate(all_vox) if all_vox else np.array([50.0])
        config["preprocessing"]["_dataset_norm_mu"] = float(combined.mean())
        config["preprocessing"]["_dataset_norm_sigma"] = float(combined.std()) + 1e-6

    for rec in val_records:
        rec["_ct"] = np.load(rec["ct_path"])
        rec["_seg"] = np.load(rec["seg_path"]).astype(np.uint8)
        rec["_prior"] = resolve_val_prior(rec, config)

    tcfg = config["training"]
    per_gpu = args.batch_size or int(tcfg["batch_size"])
    total_batch = per_gpu * n_gpus
    accum_steps = int(tcfg.get("grad_accum_steps", 1))
    grad_clip = float(tcfg["grad_clip"])
    val_interval = int(tcfg["val_interval"])

    mcfg = config["model"]
    in_ch = int(mcfg.get("num_slices", 8))
    # Variant resolution: CLI --ablation-variant wins; otherwise the config's
    # model.ablation_variant (used by the component-ablation configs); else "full".
    variant = args.ablation_variant if args.ablation_variant != "full" \
        else mcfg.get("ablation_variant", mcfg.get("variant", "full"))
    if args.model == "cst":
        model = CST(num_slices=in_ch, base_channels=int(mcfg["base_channels"]),
                          hidden_dim=int(mcfg["hidden_dim"]),
                          transformer_layers=int(mcfg["transformer_layers"]),
                          num_heads=int(mcfg["num_heads"]),
                          variant=variant).to(device)
    else:
        model = build_model(args.model, in_ch).to(device)
    if n_gpus > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)
    raw_model = model.module if hasattr(model, "module") else model
    print(f"Model: {args.model}  loss={args.loss}", flush=True)

    if args.loss == "v5" and "tversky" in config:
        loss_fn = CombinedLossV5(
            tversky_alpha=float(config["tversky"].get("alpha", 0.4)),
            tversky_beta=float(config["tversky"].get("beta", 0.6)),
        )
    else:
        loss_fn = LOSSES[args.loss]()
    ema = EMA(model, decay=float(tcfg["ema_decay"]))
    scaler = torch.amp.GradScaler("cuda")

    # Save the resolved config alongside the run, write metrics to CSV + TensorBoard.
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    writer = SummaryWriter(log_dir=str(out_dir))
    log_path = out_dir / "metrics.csv"
    log_fields = ["epoch", "stage", "train_loss", "val_dice", "val_prec", "val_rec",
                  "lr", "swa", "elapsed_s"]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    stage1_ep = int(tcfg["stage1_epochs"])
    lr1 = float(tcfg["lr_stage1"])
    lr_min = float(tcfg["lr_min"])
    warmup_ep = int(tcfg["warmup_epochs"])
    patience = int(tcfg.get("patience", 40))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr1,
                                  weight_decay=float(tcfg["weight_decay"]))
    train_loader = make_loader(tier1_train, config, training=True,
                               num_workers=args.num_workers, batch_size=total_batch)

    best_val, no_improve = 0.0, 0
    t0 = time.time()
    print(f"=== Stage 1: {stage1_ep} epochs | {len(train_loader)} steps/epoch ===", flush=True)

    for epoch in range(stage1_ep):
        lr = warmup_cosine_lr(optimizer, epoch, warmup_ep, stage1_ep, lr1, lr_min)
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, ema, scaler,
                                 device, accum_steps, grad_clip, epoch)

        val_dice = val_prec = val_rec = None
        if (epoch + 1) % val_interval == 0 or epoch == stage1_ep - 1:
            ema.apply_shadow(model)
            val_dice, val_prec, val_rec = validate_fast(raw_model, val_records, config, device)
            ema.restore(model)

        elapsed = int(time.time() - t0)
        val_str = (f"dice={val_dice:.4f} prec={val_prec:.3f} rec={val_rec:.3f}"
                   if val_dice is not None else "-")
        print(f"[S1 {epoch+1:3d}/{stage1_ep}] loss={train_loss:.4f}  {val_str}  "
              f"lr={lr:.2e}  elapsed={elapsed//60}m", flush=True)

        if val_dice is not None and val_dice > best_val:
            best_val, no_improve = val_dice, 0
            save_ckpt(out_dir / "stage1_best.pth", epoch + 1, 1, model, ema,
                      optimizer, val_dice, config)
            print(f"  * New best val Dice: {best_val:.4f}", flush=True)
        elif val_dice is not None:
            no_improve += val_interval
            if no_improve >= patience:
                print(f"  Early stop: no improvement for {no_improve} epochs. "
                      f"Best={best_val:.4f}", flush=True)
                break

        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow({
                "epoch": epoch + 1, "stage": 1, "train_loss": round(train_loss, 5),
                "val_dice": round(val_dice, 5) if val_dice is not None else "",
                "val_prec": round(val_prec, 5) if val_prec is not None else "",
                "val_rec": round(val_rec, 5) if val_rec is not None else "",
                "lr": f"{lr:.2e}", "swa": 0, "elapsed_s": elapsed,
            })
        writer.add_scalar("train/loss", train_loss, epoch + 1)
        writer.add_scalar("lr", lr, epoch + 1)
        if val_dice is not None:
            writer.add_scalar("val/dice", val_dice, epoch + 1)
            writer.add_scalar("val/precision", val_prec, epoch + 1)
            writer.add_scalar("val/recall", val_rec, epoch + 1)

    writer.close()
    print(f"Stage 1 done. Best val Dice: {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
