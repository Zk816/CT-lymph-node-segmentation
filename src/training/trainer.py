# Training/validation library for all models. Entry point is scripts/train.py.


import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.amp import GradScaler
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

import segmentation_models_pytorch as smp

from src.models.cst import CST
from src.data.dataset import LymphNodeDatasetV17, _compute_carina_z
from src.data.dataset import get_prior_crop_box
from src.losses.combined import BoundaryLoss, TverskyLoss, compute_sdt_batch, CombinedLossV5, CombinedLossV6, CombinedLossV7, CombinedLossV8, CombinedLossV9, CombinedLossV10, CombinedLossV16


# Adapts the plain UNet to the CST 5-tuple output interface.
class UNetWrapper(nn.Module):
    def __init__(self, in_channels=8, encoder_name="resnet50"):
        super().__init__()
        self.net = smp.Unet(encoder_name=encoder_name, encoder_weights=None,
                            in_channels=in_channels, classes=1)

    def forward(self, x):
        logits = self.net(x)
        z = torch.zeros(1, device=x.device)
        return (logits, z, z, None, None)


# Adapts TransUNet to the CST 5-tuple output interface.
class TransUNetWrapper(nn.Module):
    def __init__(self, in_channels=8, img_size=256):
        super().__init__()
        from src.models.transunet import TransUNet
        self.net = TransUNet(
            img_size=img_size,
            in_channels=in_channels,
            num_classes=1,
            vit_name="vit_base_patch16_224",
            pretrained_resnet=False,
            pretrained_vit=False,
        )

    def forward(self, x):
        logits = self.net(x)
        z = torch.zeros(1, device=x.device)
        return (logits, z, z, None, None)


# Adapts SwinUNet to the CST 5-tuple output interface.
class SwinUNetWrapper(nn.Module):
    def __init__(self, in_channels=8):
        super().__init__()
        self.net = smp.Unet(
            encoder_name="tu-swinv2_tiny_window8_256",
            encoder_weights=None,
            in_channels=in_channels,
            classes=1,
        )

    def forward(self, x):
        logits = self.net(x)
        z = torch.zeros(1, device=x.device)
        return (logits, z, z, None, None)



# 2D Gaussian window for sliding-window blending.
def _gaussian_weight_map(size: int = 256, sigma: float = 64.0) -> np.ndarray:
    x = np.arange(size, dtype=np.float32) - size / 2.0
    g = np.exp(-0.5 * (x / sigma) ** 2)
    return np.outer(g, g)


_GW = _gaussian_weight_map(256, sigma=64.0)



# Exponential moving average of weights, applied at validation/inference.
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        raw = model.module if hasattr(model, "module") else model
        self.shadow = {
            n: p.data.clone().float()
            for n, p in raw.named_parameters() if p.requires_grad
        }
        self._backup = {}

    def update(self, model: nn.Module):
        raw = model.module if hasattr(model, "module") else model
        with torch.no_grad():
            for n, p in raw.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.shadow[n].mul_(self.decay).add_(p.data.float(), alpha=1 - self.decay)

    def apply_shadow(self, model: nn.Module):
        raw = model.module if hasattr(model, "module") else model
        self._backup = {}
        with torch.no_grad():
            for n, p in raw.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self._backup[n] = p.data.clone()
                    p.data.copy_(self.shadow[n].to(p.data.dtype))

    def restore(self, model: nn.Module):
        raw = model.module if hasattr(model, "module") else model
        with torch.no_grad():
            for n, p in raw.named_parameters():
                if n in self._backup:
                    p.data.copy_(self._backup[n])
        self._backup = {}

    def rebuild_shadow(self, model: nn.Module):
        raw = model.module if hasattr(model, "module") else model
        self.shadow = {
            n: p.data.clone().float()
            for n, p in raw.named_parameters() if p.requires_grad
        }

    def state_dict(self): return self.shadow
    def load_state_dict(self, d): self.shadow = d



# Linear warmup then cosine-decay LR schedule.
def warmup_cosine_lr(optimizer, epoch, warmup_ep, total_ep, lr_start, lr_min):
    if epoch < warmup_ep:
        lr = lr_start * (epoch + 1) / max(1, warmup_ep)
    else:
        progress = (epoch - warmup_ep) / max(1, total_ep - warmup_ep)
        lr = lr_min + 0.5 * (lr_start - lr_min) * (1 + math.cos(math.pi * progress))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr



# Quick Dice on a logits/target batch.
def batch_dice(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5) -> float:
    pred = (torch.sigmoid(logits.detach()) > thr).float()
    tp = (pred * target).sum().item()
    denom = pred.sum().item() + target.sum().item()
    return (2 * tp / denom) if denom > 0 else 1.0



# Sliding-window start positions along one axis.
def _sw_positions(size: int, crop: int, stride: int) -> list:
    if size <= crop:
        return [0]
    pos = list(range(0, size - crop, stride))
    if not pos or pos[-1] + crop < size:
        pos.append(size - crop)
    return pos


# Gaussian-weighted sliding-window inference over a volume.
def _run_infer(model, ct, prior, config, device, batch_size=64, organ_sdts=None):
    hu_min  = float(config["preprocessing"]["hu_min"])
    hu_max  = float(config["preprocessing"]["hu_max"])
    raw_offsets = config["preprocessing"].get("context_offsets", None)
    if raw_offsets is not None:
        ctx_offsets = [int(x) for x in raw_offsets]
    else:
        ctx = int(config["preprocessing"].get("context_slices", 3))
        ctx_offsets = list(range(-ctx, ctx + 1))
    per_case_norm = bool(config["preprocessing"].get("per_case_norm", False))
    norm_strategy = str(config["preprocessing"].get("norm_strategy", "per_case" if per_case_norm else "global"))
    crop    = 256
    stride  = int(config["preprocessing"].get("infer_stride", 128))
    pad_px  = int(config["preprocessing"].get("prior_crop_pad_px", 30))
    Z, H, W = ct.shape

                                                                                
    if norm_strategy == "dataset":
        norm_mu    = float(config["preprocessing"].get("_dataset_norm_mu", 50.0))
        norm_sigma = float(config["preprocessing"].get("_dataset_norm_sigma", 80.0))
        per_case_norm = True                                             
    elif per_case_norm:
        flat = ct.ravel().astype(np.float32)
        fg   = flat[(flat > -50.0) & (flat < 300.0)]
        norm_mu    = float(fg.mean()) if len(fg) > 500 else 50.0
        norm_sigma = float(fg.std())  if len(fg) > 500 else 80.0

                                                                                           
    if H > crop or W > crop:
        y0, y1, x0, x1 = 0, H, 0, W
    else:
        y0, y1, x0, x1 = get_prior_crop_box(prior, pad_px)
    RH, RW = y1 - y0, x1 - x0

    if RH < crop:
        mid = (y0 + y1) // 2
        y0  = max(0, mid - crop // 2); y1 = min(H, y0 + crop); y0 = max(0, y1 - crop)
        RH  = y1 - y0
    if RW < crop:
        mid = (x0 + x1) // 2
        x0  = max(0, mid - crop // 2); x1 = min(W, x0 + crop); x0 = max(0, x1 - crop)
        RW  = x1 - x0

    ys = _sw_positions(RH, crop, stride)
    xs = _sw_positions(RW, crop, stride)

                                                                                     
    if len(ys) == 1 and len(xs) == 1 and organ_sdts is None:
        gy0 = y0 + ys[0];  gy1 = gy0 + crop
        gx0 = x0 + xs[0];  gx1 = gx0 + crop

                                                                                   
        ct_crop = ct[:, gy0:gy1, gx0:gx1].astype(np.float32)                    
        pr_crop = prior[:, gy0:gy1, gx0:gx1].astype(np.float32)                  

        if per_case_norm:
            flat = ct_crop.ravel()
            fg   = flat[(flat > -50.0) & (flat < 300.0)]
            norm_mu    = float(fg.mean()) if len(fg) > 500 else 50.0
            norm_sigma = float(fg.std())  if len(fg) > 500 else 80.0
            ct_crop = np.clip((ct_crop - norm_mu) / (norm_sigma + 1e-6), -3.0, 3.0)
            ct_crop = (ct_crop + 3.0) / 6.0
        else:
            ct_crop = (np.clip(ct_crop, hu_min, hu_max) - hu_min) / (hu_max - hu_min)

                                                                          
                                                                                 
        pad_lo = max(0, -min(ctx_offsets))
        pad_hi = max(0,  max(ctx_offsets))
        padded = np.pad(ct_crop, ((pad_lo, pad_hi), (0, 0), (0, 0)), mode='edge')
        n_ch   = len(ctx_offsets) + 1
        inputs_all = np.empty((Z, n_ch, crop, crop), dtype=np.float32)
        for c, dz in enumerate(ctx_offsets):
            inputs_all[:, c, :, :] = padded[pad_lo + dz : pad_lo + dz + Z]
        inputs_all[:, -1, :, :] = pr_crop

        prob_out = np.zeros((Z, crop, crop), dtype=np.float32)
        model.eval()
        for b_start in range(0, Z, batch_size):
            b_end   = min(b_start + batch_size, Z)
            batch_t = torch.from_numpy(inputs_all[b_start:b_end]).to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(batch_t)[0].float()
            prob_out[b_start:b_end] = torch.sigmoid(logits).squeeze(1).cpu().numpy()

                                                                                  
        prob_full = np.zeros((Z, H, W), dtype=np.float32)
        prob_full[:, gy0:gy1, gx0:gx1] = prob_out
        return prob_full

                                                                                         
    prob_acc  = np.zeros((Z, RH, RW), dtype=np.float64)
    count_acc = np.zeros((Z, RH, RW), dtype=np.float64)

    positions = [(z, ly, lx) for z in range(Z) for ly in ys for lx in xs]

    model.eval()
    for b_start in range(0, len(positions), batch_size):
        batch_pos = positions[b_start:b_start + batch_size]
        inputs = []
        for z, ly, lx in batch_pos:
            gy0, gy1 = y0 + ly, y0 + ly + crop
            gx0, gx1 = x0 + lx, x0 + lx + crop
            slices = []
            for dz in ctx_offsets:
                zz = max(0, min(Z - 1, z + dz))
                sl = ct[zz, gy0:gy1, gx0:gx1].astype(np.float32)
                if per_case_norm:
                    sl = np.clip((sl - norm_mu) / (norm_sigma + 1e-6), -3.0, 3.0)
                    sl = (sl + 3.0) / 6.0
                else:
                    sl = (np.clip(sl, hu_min, hu_max) - hu_min) / (hu_max - hu_min)
                slices.append(sl)
            pr = prior[z, gy0:gy1, gx0:gx1].astype(np.float32)
            if organ_sdts is not None:
                organ_chs = [organ_sdts[ch, z, gy0:gy1, gx0:gx1].astype(np.float32)
                             for ch in range(organ_sdts.shape[0])]
                inputs.append(np.stack(slices + organ_chs + [pr], axis=0))
            else:
                inputs.append(np.stack(slices + [pr], axis=0))

        batch_t = torch.from_numpy(np.stack(inputs, axis=0)).to(device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(batch_t)[0].float()
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()

        for i, (z, ly, lx) in enumerate(batch_pos):
            prob_acc [z, ly:ly + crop, lx:lx + crop] += probs[i] * _GW
            count_acc[z, ly:ly + crop, lx:lx + crop] += _GW

    prob_full = np.zeros((Z, H, W), dtype=np.float32)
    valid = count_acc > 1e-6
    prob_full[:, y0:y1, x0:x1] = np.where(
        valid, prob_acc / np.where(valid, count_acc, 1.0), 0.0
    ).astype(np.float32)
    return prob_full


# _run_infer with optional horizontal-flip TTA.
@torch.no_grad()
def infer_volume(model, ct, prior, config, device, batch_size=64, use_tta=False,
                 organ_sdts=None):
    prob = _run_infer(model, ct, prior, config, device, batch_size, organ_sdts)
    if use_tta:
        ct_f    = ct   [:, :, ::-1].copy()
        prior_f = prior[:, :, ::-1].copy()
        organ_f = organ_sdts[:, :, :, ::-1].copy() if organ_sdts is not None else None
        prob_f  = _run_infer(model, ct_f, prior_f, config, device, batch_size, organ_f)
        prob    = (prob + prob_f[:, :, ::-1]) * 0.5
    return prob



# Prior-mask + small-component filtering (test-time).
@torch.no_grad()
def postprocess_pred(pred, prior, min_voxels=30):
    from scipy import ndimage as ndi

    if prior is not None:
        corridor = ndi.binary_dilation((prior > 0.05).astype(np.uint8), iterations=3).astype(np.uint8)
        pred = pred & corridor

    labeled, n = ndi.label(pred)
    if n > 0:
        sizes = ndi.sum(pred, labeled, range(1, n + 1))
        for i, sz in enumerate(sizes, 1):
            if sz < min_voxels:
                pred[labeled == i] = 0
    return pred


# SDT-based postprocessing that keeps perivascular/external nodes.
def postprocess_pred_v2(pred, sdt, min_voxels=30, inner_sdt_thresh=0.20):
                                                                                        
    from scipy import ndimage as ndi

    out = pred.copy().astype(np.uint8)
    if sdt is not None:
        out[sdt < inner_sdt_thresh] = 0

    labeled, n = ndi.label(out)
    if n > 0:
        sizes = ndi.sum(out, labeled, range(1, n + 1))
        for i, sz in enumerate(sizes, 1):
            if sz < min_voxels:
                out[labeled == i] = 0
    return out


# Rebuild the val prior channel to match the train-time prior distribution.
def _resolve_val_prior(rec, config):
                                                                                   
                                                                                         
    pre = config["preprocessing"]
    prior_path = rec["prior_path"]

    if bool(pre.get("use_sdt_prior", False)):
        _name = Path(prior_path).name.replace("prior_corridor", "prior_sdt_corridor")
        _sdt  = Path(prior_path).parent / _name
        if _sdt.exists():
            prior_path = str(_sdt)

    prior = np.load(prior_path).astype(np.float32)              
    Z = prior.shape[0]

    carina_blend = bool(pre.get("carina_blend", False))
    z_pos_blend  = float(pre.get("z_pos_blend", 0.0))

    if carina_blend:
        pc_dir   = Path(rec["prior_path"]).parent / "prior_classes"
        z_carina = _compute_carina_z(pc_dir)
        z_idx    = np.arange(Z, dtype=np.float32)
        if z_carina is not None:
            z_rel   = np.clip((z_idx - z_carina) / 30.0, -3.0, 3.0)
            z_rel_n = (z_rel + 3.0) / 6.0
        else:
            z_rel_n = z_idx / max(Z - 1, 1)
        prior = prior * 0.65 + z_rel_n[:, None, None] * 0.35
    elif z_pos_blend > 0:
        z_norm = (np.arange(Z, dtype=np.float32) / max(Z - 1, 1))
        prior  = prior * (1.0 - z_pos_blend) + z_norm[:, None, None] * z_pos_blend

    return prior


# Mean per-patient Dice/precision/recall, no postprocessing.
def validate_fast(model, val_records, config, device, use_tta=False):
                                                                                       
    thr      = float(config["validation"]["threshold"])
    infer_bs = int(config.get("validation", {}).get("batch_size", 256))

    pat_dices, pat_precs, pat_recs = [], [], []

    for rec in val_records:
                                                                                  
                                                                                
        ct    = rec.get("_ct")
        if ct is None:
            ct = np.load(rec["ct_path"])
        seg   = rec.get("_seg")
        if seg is None:
            seg = np.load(rec["seg_path"]).astype(np.uint8)
        prior = rec.get("_prior")
        if prior is None:
            prior = _resolve_val_prior(rec, config)

                                                                     
        organ_sdts = None
        if config["preprocessing"].get("use_organ_sdts", False):
            _op = str(Path(rec["ct_path"]).parent / "prior_organ_sdts_corridor.npy")
            if Path(_op).exists():
                organ_sdts = np.load(_op, mmap_mode="r")

                                                                                               
        val_z_buf = int(config.get("validation", {}).get("z_crop_buffer", 0))
        pos_slices = rec.get("positive_slices_voi", [])
        if val_z_buf > 0 and len(pos_slices) > 0:
            z0 = max(0, int(min(pos_slices)) - val_z_buf)
            z1 = min(ct.shape[0], int(max(pos_slices)) + val_z_buf + 1)
            ct_inf    = ct[z0:z1]
            prior_inf = prior[z0:z1]
            seg_inf   = seg[z0:z1]
            organ_sdts_inf = organ_sdts[z0:z1] if organ_sdts is not None else None
        else:
            ct_inf, prior_inf, seg_inf, organ_sdts_inf = ct, prior, seg, organ_sdts

        prob = infer_volume(model, ct_inf, prior_inf, config, device,
                            batch_size=infer_bs, use_tta=use_tta,
                            organ_sdts=organ_sdts_inf)
        pred = (prob > thr).astype(np.uint8)

        tp = int((pred & seg_inf).sum())
        fp = int((pred & (1 - seg_inf)).sum())
        fn = int(((1 - pred) & seg_inf).sum())

        denom = 2 * tp + fp + fn
        pat_dices.append((2 * tp / denom) if denom > 0 else 1.0)
        pat_precs.append((tp / (tp + fp)) if (tp + fp) > 0 else 0.0)
        pat_recs.append( (tp / (tp + fn)) if (tp + fn) > 0 else 0.0)

    dice = float(np.mean(pat_dices))
    prec = float(np.mean(pat_precs))
    rec  = float(np.mean(pat_recs))
    return dice, prec, rec



# Write the loss/metric training curves.
def save_plots(out_dir, train_losses, val_dices, val_epochs,
               val_precs=None, val_recs=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(range(1, len(train_losses) + 1), train_losses,
                 color="steelblue", linewidth=1.5, label="Train Loss")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    if val_dices:
        axes[1].plot(val_epochs, val_dices, "o-", color="tomato",
                     linewidth=1.5, label="Dice@0.5")
        if val_precs:
            axes[1].plot(val_epochs, val_precs, "s--", color="green",
                         linewidth=1.0, alpha=0.7, label="Precision")
        if val_recs:
            axes[1].plot(val_epochs, val_recs, "^--", color="orange",
                         linewidth=1.0, alpha=0.7, label="Recall")
        axes[1].set(xlabel="Epoch", ylabel="Metric", title="Validation",
                    ylim=[0, 1])
        axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(out_dir / "training_curves.png"), dpi=120)
    plt.close(fig)



# One training epoch with AMP, grad accumulation, and EMA updates.
def train_epoch(model, loader, optimizer, loss_fn, ema, scaler,
                device, accum_steps, grad_clip, epoch,
                sdt_interval=10, max_steps=None):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Ep {epoch+1}", dynamic_ncols=True, leave=False)
    for step, batch in enumerate(pbar):
        images, masks, valid_masks, tiers = batch[0], batch[1], batch[2], batch[3]
        if max_steps and step >= max_steps:
            break

        images      = images.to(device, non_blocking=True)
        masks       = masks.to(device, non_blocking=True)
        valid_masks = valid_masks.to(device, non_blocking=True)
        tier_flags  = (tiers == 1).to(device)

        sdt = None
        if step % sdt_interval == 0 and tier_flags.any():
            sdt_np = compute_sdt_batch(masks.cpu().numpy())
            sdt    = torch.from_numpy(sdt_np).float().to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(images)

        with torch.autocast(device_type="cuda", enabled=False):
            output_f = (output[0].float(), output[1].float(), output[2].float(),
                        output[3], output[4])
            loss = loss_fn(output_f, masks, valid_masks, tier_flags, sdt)

        scaler.scale(loss / accum_steps).backward()

        if (step + 1) % accum_steps == 0 or step + 1 == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            ema.update(model)

        total_loss += loss.item()
        dice = batch_dice(output[0], masks)
        pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{dice:.3f}")

    return total_loss / max(1, len(loader))



# Confidence-thresholded pseudolabels for Tier2 patients (stage 2).
def generate_pseudolabels(model, tier2_records, config, device,
                          threshold=0.95, entropy_max=0.05):
    model.eval()
    n        = len(tier2_records)
    infer_bs = int(config.get("validation", {}).get("batch_size", 256))
    print(f"Pseudolabeling {n} Tier2 patients "
          f"(thr={threshold}, entropy<{entropy_max}) …", flush=True)
    t0 = time.time()
    updated = 0
    for i, rec in enumerate(tier2_records):
        ct    = np.load(rec["ct_path"],    mmap_mode="r")
        prior = np.load(rec["prior_path"], mmap_mode="r")
        valid = np.load(rec["valid_mask_path"]).astype(np.uint8)

        prob    = infer_volume(model, ct, prior, config, device, batch_size=infer_bs)
        entropy = -(prob * np.log(prob + 1e-7) + (1 - prob) * np.log(1 - prob + 1e-7))

        high_conf = (prob > threshold) & (entropy < entropy_max) & (prior > 0.0)
        safe_neg  = (prior > 0.0) & ~high_conf & (valid == 0)

        valid_updated = valid.copy()
        valid_updated = np.maximum(valid_updated, high_conf.astype(np.uint8))
        valid_updated[safe_neg] = 1

        out_path = Path(rec["valid_mask_path"]).parent / "valid_mask_stage2.npy"
        np.save(str(out_path), valid_updated)
        if valid_updated.sum() > valid.sum():
            updated += 1

        if (i + 1) % 20 == 0 or i + 1 == n:
            elapsed = time.time() - t0
            eta     = elapsed / (i + 1) * (n - i - 1)
            print(f"  [{i+1:3d}/{n}] updated={updated}  "
                  f"elapsed={elapsed/60:.1f}m  ETA={eta/60:.1f}m", flush=True)

    print(f"  Done. Updated {updated}/{n} patients.", flush=True)



# Save a model+EMA+optimizer+config checkpoint.
def save_ckpt(path, epoch, stage, model, ema, optimizer, val_dice, config):
    raw = model.module if hasattr(model, "module") else model
    torch.save({"epoch": epoch, "stage": stage, "val_dice": val_dice,
                "model_state": raw.state_dict(), "ema_state": ema.state_dict(),
                "optimizer_state": optimizer.state_dict(), "config": config}, path)


# Load model+EMA weights from a checkpoint.
def load_weights_only(path, model, ema, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw  = model.module if hasattr(model, "module") else model
    raw.load_state_dict(ckpt["model_state"])
    ema.load_state_dict(ckpt["ema_state"])
    return ckpt.get("epoch", 0), ckpt.get("val_dice", 0.0)


# Keep only the newest N epoch checkpoints.
def prune_checkpoints(ckpt_dir: Path, keep: int = 3):
    ckpts = sorted(ckpt_dir.glob("epoch_*.pth"))
    for old in ckpts[:-keep]:
        old.unlink()


resolve_val_prior = _resolve_val_prior



# Build a weighted-sampling train loader or a plain val loader.
def make_loader(records, config, training, num_workers, batch_size, t1_scale=1.0):
    ds = LymphNodeDatasetV17(records, config, training=training)
    if training:
        weights = ds.weights.copy()
        if t1_scale != 1.0:
            tier_arr = np.array([s[2] for s in ds.samples], dtype=np.int32)
            weights[tier_arr == 1] *= t1_scale
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=len(ds), replacement=True,
        )
        return DataLoader(ds, batch_size=batch_size, sampler=sampler,
                          num_workers=num_workers, pin_memory=True,
                          drop_last=True, persistent_workers=(num_workers > 0),
                          prefetch_factor=2 if num_workers > 0 else None)
    return DataLoader(ds, batch_size=batch_size * 2, shuffle=False,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=(num_workers > 0),
                      prefetch_factor=2 if num_workers > 0 else None)



# CLI arguments.
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",        required=True)
    p.add_argument("--splits-dir",    required=True)
    p.add_argument("--output-dir",    required=True)
    p.add_argument("--gpus",          default="0")
    p.add_argument("--seed",          type=int, default=0)
    p.add_argument("--num-workers",   type=int, default=8)
    p.add_argument("--batch-size",    type=int, default=None)
    p.add_argument("--stage1-only",   action="store_true")
    p.add_argument("--resume-stage2", action="store_true")
    p.add_argument("--max-steps",     type=int, default=None)
    p.add_argument("--sdt-interval",  type=int, default=10)
    p.add_argument("--resume-from",   default=None)
    p.add_argument("--start-epoch",   type=int, default=None,
                   help="Override epoch counter (None=use checkpoint epoch; 0=LR restart)")
    p.add_argument("--loss",          default="v5", choices=["v5", "v6", "v7", "v8", "v9", "v10", "v16"],
                   help="v10=CombinedLossV10; v16=CombinedLossV16 (V10 base + EMA recall floor ≥0.68)")
    p.add_argument("--model",         default="cst", choices=["cst", "unet", "transunet", "swinunet"],
                   help="cst=CST (default); unet=SMP ResNet50 UNet; transunet=ResNet50+ViT; swinunet=SMP Swin-Tiny UNet")
    p.add_argument("--ablation-variant", default="full",
                   choices=["full", "no_interaction", "mlp_fusion", "fixed_weights"],
                   help="CST variant for ablation (full=default, others modify cross-slice transformer)")
    p.add_argument("--reset-ema",     action="store_true",
                   help="After loading checkpoint, rebuild EMA from model weights "
                        "(use when resuming with a different loss to avoid stale EMA bias)")
    return p.parse_args()


# Append one row to the training CSV log.
def _log_row(log_path, log_fields, row_dict):
    with open(log_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writerow(row_dict)



# Run two-stage training from a config + splits dir.
def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    with open(args.config) as f:
        config = yaml.safe_load(f)

    out_dir  = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    plot_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)
    plot_dir.mkdir(exist_ok=True)

    gpu_ids = [int(g) for g in args.gpus.split(",")]
    device  = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    n_gpus  = len(gpu_ids)
    print(f"GPUs: {gpu_ids}  ({n_gpus} × DataParallel)", flush=True)

    with open(Path(args.splits_dir) / "train.json") as f: train_all   = json.load(f)
    with open(Path(args.splits_dir) / "val.json")   as f: val_records = json.load(f)

    tier1_train = [r for r in train_all if r["tier"] == 1]
    tier2_train = [r for r in train_all if r["tier"] == 2]
    print(f"Train: {len(tier1_train)} T1 + {len(tier2_train)} T2  |  Val: {len(val_records)} T1", flush=True)

                                                                                  
                                                                                
    if config["preprocessing"].get("norm_strategy") == "dataset":
        print("  [train_v17] precomputing fold-wide norm stats for norm_strategy=dataset …", flush=True)
        _all_vox = []
        for _r in tier1_train:
            _ct = np.load(_r["ct_path"], mmap_mode="r").astype(np.float32).ravel()
            _fg = _ct[(_ct > -50.0) & (_ct < 300.0)]
            if len(_fg) > 500:
                _all_vox.append(_fg)
        _combined = np.concatenate(_all_vox) if _all_vox else np.array([50.0])
        config["preprocessing"]["_dataset_norm_mu"]    = float(_combined.mean())
        config["preprocessing"]["_dataset_norm_sigma"] = float(_combined.std()) + 1e-6
        print(f"  [train_v17] fold-wide: mu={config['preprocessing']['_dataset_norm_mu']:.1f} "
              f"sigma={config['preprocessing']['_dataset_norm_sigma']:.1f}", flush=True)

                                                                                  
    print(f"  [val preload] loading {len(val_records)} patients into RAM …", flush=True)
    for _rec in val_records:
        _rec["_ct"]    = np.load(_rec["ct_path"])
        _rec["_seg"]   = np.load(_rec["seg_path"]).astype(np.uint8)
        _rec["_prior"] = _resolve_val_prior(_rec, config)
    print(f"  [val preload] done.", flush=True)

    tcfg        = config["training"]
    per_gpu     = args.batch_size or int(tcfg["batch_size"])
    total_batch = per_gpu * n_gpus
    accum_steps = int(tcfg["grad_accum_steps"])
    grad_clip   = float(tcfg["grad_clip"])
    val_interval= int(tcfg["val_interval"])
    print(f"Batch: {per_gpu}/GPU × {n_gpus} = {total_batch}  (grad_accum={accum_steps})")

    mcfg  = config["model"]
    in_ch = int(mcfg.get("num_slices", 8))
    if args.model == "unet":
        model = UNetWrapper(in_channels=in_ch).to(device)
    elif args.model == "transunet":
        model = TransUNetWrapper(in_channels=in_ch).to(device)
    elif args.model == "swinunet":
        model = SwinUNetWrapper(in_channels=in_ch).to(device)
    else:
        model = CST(
            num_slices=in_ch,
            base_channels=int(mcfg["base_channels"]),
            hidden_dim=int(mcfg["hidden_dim"]),
            transformer_layers=int(mcfg["transformer_layers"]),
            num_heads=int(mcfg["num_heads"]),
            variant=args.ablation_variant,
        ).to(device)
    if n_gpus > 1:
        model = nn.DataParallel(model, device_ids=gpu_ids)

    raw_model = model.module if hasattr(model, "module") else model
    print(f"Model: {args.model}  (in_ch={in_ch})", flush=True)

    if args.loss == "v16":
        loss_fn = CombinedLossV16()
        loss_tag = "CombinedLossV16 (V10 base + EMA recall floor ≥0.68)"
    elif args.loss == "v10":
        loss_fn = CombinedLossV10()
        loss_tag = "CombinedLossV10 (0.60×Tversky(β=0.85) + 0.38×SoftDice + 0.02×BCE — strong recall bias)"
    elif args.loss == "v9":
        loss_fn = CombinedLossV9()
        loss_tag = "CombinedLossV9 (0.6×Tversky(β=0.7) + 0.4×SoftDice — pure ratio losses, no Focal/BCE)"
    elif args.loss == "v8":
        loss_fn = CombinedLossV8()
        loss_tag = "CombinedLossV8 (SoftDice + BalancedBCE)"
    elif args.loss == "v7":
        loss_fn = CombinedLossV7()
        loss_tag = "CombinedLossV7 (BalancedBCE — pixel-imbalance fix)"
    elif args.loss == "v6":
        loss_fn = CombinedLossV6()
        loss_tag = "CombinedLossV6 (recall-focused, no Focal)"
    else:
        loss_fn = CombinedLossV5()
        loss_tag = "CombinedLossV5"
    print(f"Loss: {loss_tag}", flush=True)
    ema     = EMA(model, decay=float(tcfg["ema_decay"]))
    scaler  = GradScaler("cuda")

                                                                   
    # Paper protocol (Sec. Training): cosine decay to lr_min, EMA-only inference, no SWA.
    # SWA is opt-in via `training.use_swa: true` and off by default to match the paper.
    use_swa   = bool(tcfg.get("use_swa", False))
    swa_start = int(tcfg.get("swa_start", 220))
    swa_lr    = float(tcfg.get("swa_lr", 5e-5))
    swa_model = AveragedModel(raw_model)
    swa_active = False
    if use_swa:
        print(f"SWA enabled — activates at epoch {swa_start} with lr={swa_lr:.1e}", flush=True)
    else:
        print("SWA disabled (paper protocol: cosine→lr_min, EMA-only inference)", flush=True)

    log_path   = out_dir / "training_log.csv"
    log_fields = ["epoch", "stage", "train_loss", "val_dice", "val_prec", "val_rec",
                  "lr", "swa", "elapsed_s"]
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writeheader()

    train_losses, val_dices, val_epochs, val_precs, val_recs = [], [], [], [], []
    best_val      = 0.0
    no_improve_ep = 0
    patience      = int(tcfg.get("patience", 40))
    if log_path.exists():
        import csv as _csv
        with open(log_path) as f:
            for row in _csv.DictReader(f):
                try:
                    train_losses.append(float(row["train_loss"]))
                    d = float(row["val_dice"]) if row.get("val_dice") else None
                    if d:
                        val_dices.append(d); val_epochs.append(int(row["epoch"]))
                        val_precs.append(float(row.get("val_prec") or 0))
                        val_recs.append(float(row.get("val_rec")  or 0))
                        best_val = max(best_val, d)
                except (ValueError, KeyError):
                    pass

    t0 = time.time()

                         
    if not args.resume_stage2:
        stage1_ep = int(tcfg["stage1_epochs"])
        lr1       = float(tcfg["lr_stage1"])
        lr_min    = float(tcfg["lr_min"])
        warmup_ep = int(tcfg["warmup_epochs"])

        optimizer    = torch.optim.AdamW(model.parameters(), lr=lr1,
                                         weight_decay=float(tcfg["weight_decay"]))
        train_loader = make_loader(tier1_train, config, training=True,
                                   num_workers=args.num_workers, batch_size=total_batch)

        start_epoch = args.start_epoch if args.start_epoch is not None else 0
        if args.resume_from:
            ep_loaded, _ = load_weights_only(args.resume_from, model, ema, device)
            if args.start_epoch is None:
                                                                             
                start_epoch = ep_loaded
                ckpt_raw = torch.load(args.resume_from, map_location=device, weights_only=False)
                if "optimizer_state" in ckpt_raw:
                    optimizer.load_state_dict(ckpt_raw["optimizer_state"])
                                                                            
                                                                           
            if args.reset_ema:
                                                                               
                                                                                       
                ema.rebuild_shadow(model)
                print("EMA shadow rebuilt from model weights (--reset-ema)")
            print(f"Resumed from {args.resume_from}  (checkpoint epoch {ep_loaded}, "
                  f"training from epoch {start_epoch})")

                                                
        swa_scheduler = SWALR(optimizer, swa_lr=swa_lr, anneal_epochs=5,
                               anneal_strategy="cos")

        print(f"\n=== Stage 1: {stage1_ep} epochs | {len(train_loader)} steps/epoch "
              f"| resuming from epoch {start_epoch} ===")

        for epoch in range(start_epoch, stage1_ep):
                                                                 
            if use_swa and epoch >= swa_start:

                lr = swa_lr
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
            elif use_swa:
                lr = warmup_cosine_lr(optimizer, epoch, warmup_ep, swa_start, lr1, swa_lr)
            else:
                # Paper: cosine decay to lr_min over the full training horizon.
                lr = warmup_cosine_lr(optimizer, epoch, warmup_ep, stage1_ep, lr1, lr_min)

            train_loss = train_epoch(model, train_loader, optimizer, loss_fn, ema, scaler,
                                     device, accum_steps, grad_clip, epoch,
                                     sdt_interval=args.sdt_interval,
                                     max_steps=args.max_steps)
            train_losses.append(train_loss)

                                              
            if use_swa and epoch >= swa_start:
                swa_model.update_parameters(raw_model)
                swa_active = True

            val_dice = val_prec = val_rec = None
            if (epoch + 1) % val_interval == 0 or epoch == stage1_ep - 1:
                ema.apply_shadow(model)
                val_dice, val_prec, val_rec = validate_fast(
                    raw_model, val_records, config, device, use_tta=False
                )
                ema.restore(model)
                val_dices.append(val_dice); val_epochs.append(epoch + 1)
                val_precs.append(val_prec); val_recs.append(val_rec)

            elapsed = int(time.time() - t0)
            val_str = (f"dice={val_dice:.4f} prec={val_prec:.3f} rec={val_rec:.3f}"
                       if val_dice is not None else "—")
            swa_tag = "★SWA" if swa_active else ""
            tqdm.write(f"[S1 {epoch+1:3d}/{stage1_ep}] loss={train_loss:.4f}  "
                       f"{val_str}  lr={lr:.2e}  {swa_tag}  elapsed={elapsed//60}m")

            if (epoch + 1) % 10 == 0:
                save_ckpt(ckpt_dir / f"epoch_{epoch+1:04d}.pth",
                          epoch + 1, 1, model, ema, optimizer, val_dice, config)
                prune_checkpoints(ckpt_dir, keep=3)

            if val_dice is not None and val_dice > best_val:
                best_val      = val_dice
                no_improve_ep = 0
                save_ckpt(out_dir / "stage1_best.pth",
                          epoch + 1, 1, model, ema, optimizer, val_dice, config)
                tqdm.write(f"  ★ New best val Dice: {best_val:.4f}")
            elif val_dice is not None:
                no_improve_ep += val_interval
                if no_improve_ep >= patience:
                    tqdm.write(f"  Early stop: no improvement for {no_improve_ep} epochs "
                               f"(patience={patience}). Best={best_val:.4f}")
                    break

            _log_row(log_path, log_fields, {
                "epoch": epoch + 1, "stage": 1,
                "train_loss": round(train_loss, 5),
                "val_dice": round(val_dice, 5) if val_dice is not None else "",
                "val_prec": round(val_prec, 5) if val_prec is not None else "",
                "val_rec":  round(val_rec, 5)  if val_rec  is not None else "",
                "lr": f"{lr:.2e}", "swa": int(swa_active),
                "elapsed_s": elapsed,
            })
            save_plots(plot_dir, train_losses, val_dices, val_epochs, val_precs, val_recs)

                                                          
        if swa_active:
            print("Updating SWA BN statistics …", flush=True)
            update_bn(train_loader, swa_model, device=device)
            swa_val_dice, swa_prec, swa_rec = validate_fast(
                swa_model.module if hasattr(swa_model, "module") else swa_model,
                val_records, config, device, use_tta=False
            )
            print(f"SWA model val Dice: {swa_val_dice:.4f}  "
                  f"prec={swa_prec:.3f}  rec={swa_rec:.3f}", flush=True)
            torch.save({"model_state": swa_model.module.state_dict()
                        if hasattr(swa_model, "module") else swa_model.state_dict(),
                        "val_dice": swa_val_dice},
                       out_dir / "swa_model.pth")
            if swa_val_dice > best_val:
                best_val = swa_val_dice
                print(f"  SWA model is new best: {best_val:.4f}", flush=True)

        print(f"Stage 1 done. Best val Dice: {best_val:.4f}")
        if args.stage1_only:
            return

                                                        
    s1_ckpt = out_dir / "stage1_best.pth"
    if s1_ckpt.exists():
        ema_tmp = EMA(model, decay=float(tcfg["ema_decay"]))
        load_weights_only(s1_ckpt, model, ema_tmp, device)
        ema_tmp.apply_shadow(model)
        generate_pseudolabels(
            model, tier2_train, config, device,
            threshold=float(tcfg.get("pseudolabel_threshold", 0.95)),
            entropy_max=float(tcfg.get("pseudolabel_entropy_max", 0.05)),
        )
        ema_tmp.restore(model)
        del ema_tmp
    else:
        print("WARNING: no stage1_best.pth — Stage 2 uses original valid_masks")

    for rec in tier2_train:
        pseudo = Path(rec["valid_mask_path"]).parent / "valid_mask_stage2.npy"
        if pseudo.exists():
            rec["valid_mask_path"] = str(pseudo)

                                       
    lr_min      = float(tcfg["lr_min"])
    wd          = float(tcfg["weight_decay"])
    lr2         = float(tcfg["lr_stage2"])
    lr_phase_a  = float(tcfg.get("lr_phase_a", 1e-5))
    phase_a_ep  = int(tcfg.get("stage2_phase_a_epochs", 30))
    phase_b_ep  = int(tcfg.get("stage2_phase_b_epochs", 40))
    phase_c_ep  = int(tcfg.get("stage2_phase_c_epochs", 80))
    t1_scale    = float(tcfg.get("tier1_stage2_scale", 2.0))
    sdt_iv      = args.sdt_interval

    raw      = model.module if hasattr(model, "module") else model
    ep_start = int(tcfg["stage1_epochs"])
    ema_s2   = EMA(model, decay=float(tcfg["ema_decay"]))
    if s1_ckpt.exists():
        ep_start, _ = load_weights_only(s1_ckpt, model, ema_s2, device)
        print(f"  Stage2: loaded model+EMA from epoch {ep_start}", flush=True)

    scaler_s2  = GradScaler("cuda")
    best_s2    = 0.0
    s2_best_ep = ep_start

                                         
    decoder_names = ["up1", "up2", "up3", "out_conv", "ds_head"]
    for name, p in raw.named_parameters():
        p.requires_grad = not any(d in name for d in decoder_names)
    ema_s2.rebuild_shadow(model)

    opt_A    = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr_phase_a, weight_decay=wd,
    )
    loader_A = make_loader(tier2_train, config, training=True,
                           num_workers=args.num_workers, batch_size=total_batch, t1_scale=1.0)

    print(f"\n=== Stage 2 Phase A: {phase_a_ep} epochs | decoder frozen ===")

    for epoch in range(phase_a_ep):
        lr = warmup_cosine_lr(opt_A, epoch, 5, phase_a_ep, lr_phase_a, lr_min)
        train_loss = train_epoch(model, loader_A, opt_A, loss_fn, ema_s2, scaler_s2,
                                 device, accum_steps, grad_clip, ep_start + epoch,
                                 sdt_interval=sdt_iv, max_steps=args.max_steps)
        train_losses.append(train_loss)

        val_dice = val_prec = val_rec = None
        if (epoch + 1) % val_interval == 0 or epoch == phase_a_ep - 1:
            ema_s2.apply_shadow(model)
            val_dice, val_prec, val_rec = validate_fast(
                raw, val_records, config, device, use_tta=False
            )
            ema_s2.restore(model)
            val_dices.append(val_dice); val_epochs.append(ep_start + epoch + 1)
            val_precs.append(val_prec); val_recs.append(val_rec)

        elapsed = int(time.time() - t0)
        val_str = (f"dice={val_dice:.4f} prec={val_prec:.3f} rec={val_rec:.3f}"
                   if val_dice is not None else "—")
        tqdm.write(f"[S2A {epoch+1:3d}/{phase_a_ep}] loss={train_loss:.4f}  "
                   f"{val_str}  lr={lr:.2e}  elapsed={elapsed//60}m")

        if (epoch + 1) % 10 == 0:
            save_ckpt(ckpt_dir / f"epoch_{ep_start+epoch+1:04d}.pth",
                      ep_start + epoch + 1, "2A", model, ema_s2, opt_A, val_dice, config)
            prune_checkpoints(ckpt_dir, keep=3)

        if val_dice is not None and val_dice > best_s2:
            best_s2    = val_dice
            s2_best_ep = ep_start + epoch + 1
            save_ckpt(out_dir / "stage2_best.pth",
                      ep_start + epoch + 1, "2A", model, ema_s2, opt_A, val_dice, config)
            tqdm.write(f"  ★ New best val Dice: {best_s2:.4f}")

        _log_row(log_path, log_fields, {
            "epoch": ep_start+epoch+1, "stage": "2A",
            "train_loss": round(train_loss, 5),
            "val_dice": round(val_dice, 5) if val_dice is not None else "",
            "val_prec": round(val_prec, 5) if val_prec is not None else "",
            "val_rec":  round(val_rec, 5)  if val_rec  is not None else "",
            "lr": f"{lr:.2e}", "swa": 0, "elapsed_s": elapsed,
        })
        save_plots(plot_dir, train_losses, val_dices, val_epochs, val_precs, val_recs)

                                        
    for p in model.parameters():
        p.requires_grad = True
    ema_s2.rebuild_shadow(model)

    opt_B    = torch.optim.AdamW(model.parameters(), lr=lr2, weight_decay=wd)
    loader_BC = make_loader(tier1_train + tier2_train, config, training=True,
                            num_workers=args.num_workers, batch_size=total_batch,
                            t1_scale=t1_scale)

    recent_dices_B = []
    ep_phase_b_start = ep_start + phase_a_ep

    print(f"\n=== Stage 2 Phase B: {phase_b_ep} epochs | Tier1+Tier2 | T1 ×{t1_scale} ===")

    for epoch in range(phase_b_ep):
        lr = warmup_cosine_lr(opt_B, epoch, 5, phase_b_ep, lr2, lr_min)
        train_loss = train_epoch(model, loader_BC, opt_B, loss_fn, ema_s2, scaler_s2,
                                 device, accum_steps, grad_clip,
                                 ep_phase_b_start + epoch,
                                 sdt_interval=sdt_iv, max_steps=args.max_steps)
        train_losses.append(train_loss)

        val_dice = val_prec = val_rec = None
        if (epoch + 1) % val_interval == 0 or epoch == phase_b_ep - 1:
            ema_s2.apply_shadow(model)
            val_dice, val_prec, val_rec = validate_fast(
                raw, val_records, config, device, use_tta=False
            )
            ema_s2.restore(model)
            val_dices.append(val_dice); val_epochs.append(ep_phase_b_start + epoch + 1)
            val_precs.append(val_prec); val_recs.append(val_rec)

            recent_dices_B.append(val_dice)
            if len(recent_dices_B) >= 2 and all(d < 0.55 for d in recent_dices_B[-2:]):
                tqdm.write("  [guard-B] Val Dice < 0.55 for 2 checks — reloading S1 best, halving LR")
                if s1_ckpt.exists():
                    load_weights_only(s1_ckpt, model, ema_s2, device)
                for pg in opt_B.param_groups:
                    pg["lr"] *= 0.5
                recent_dices_B = []

        elapsed = int(time.time() - t0)
        val_str = (f"dice={val_dice:.4f} prec={val_prec:.3f} rec={val_rec:.3f}"
                   if val_dice is not None else "—")
        tqdm.write(f"[S2B {epoch+1:3d}/{phase_b_ep}] loss={train_loss:.4f}  "
                   f"{val_str}  lr={lr:.2e}  elapsed={elapsed//60}m")

        if (epoch + 1) % 10 == 0:
            save_ckpt(ckpt_dir / f"epoch_{ep_phase_b_start+epoch+1:04d}.pth",
                      ep_phase_b_start + epoch + 1, "2B", model, ema_s2, opt_B,
                      val_dice, config)
            prune_checkpoints(ckpt_dir, keep=3)

        if val_dice is not None and val_dice > best_s2:
            best_s2    = val_dice
            s2_best_ep = ep_phase_b_start + epoch + 1
            save_ckpt(out_dir / "stage2_best.pth",
                      ep_phase_b_start + epoch + 1, "2B", model, ema_s2, opt_B,
                      val_dice, config)
            tqdm.write(f"  ★ New best val Dice: {best_s2:.4f}")

        _log_row(log_path, log_fields, {
            "epoch": ep_phase_b_start+epoch+1, "stage": "2B",
            "train_loss": round(train_loss, 5),
            "val_dice": round(val_dice, 5) if val_dice is not None else "",
            "val_prec": round(val_prec, 5) if val_prec is not None else "",
            "val_rec":  round(val_rec, 5)  if val_rec  is not None else "",
            "lr": f"{lr:.2e}", "swa": 0, "elapsed_s": elapsed,
        })
        save_plots(plot_dir, train_losses, val_dices, val_epochs, val_precs, val_recs)

                                
    opt_C = torch.optim.AdamW(model.parameters(), lr=lr2, weight_decay=wd)
    recent_dices_C = []
    ep_phase_c_start = ep_phase_b_start + phase_b_ep

    print(f"\n=== Stage 2 Phase C: {phase_c_ep} epochs | full cosine to {lr_min:.1e} ===")

    for epoch in range(phase_c_ep):
        lr = warmup_cosine_lr(opt_C, epoch, 0, phase_c_ep, lr2, lr_min)
        train_loss = train_epoch(model, loader_BC, opt_C, loss_fn, ema_s2, scaler_s2,
                                 device, accum_steps, grad_clip,
                                 ep_phase_c_start + epoch,
                                 sdt_interval=sdt_iv, max_steps=args.max_steps)
        train_losses.append(train_loss)

        val_dice = val_prec = val_rec = None
        if (epoch + 1) % val_interval == 0 or epoch == phase_c_ep - 1:
            ema_s2.apply_shadow(model)
            val_dice, val_prec, val_rec = validate_fast(
                raw, val_records, config, device, use_tta=False
            )
            ema_s2.restore(model)
            val_dices.append(val_dice); val_epochs.append(ep_phase_c_start + epoch + 1)
            val_precs.append(val_prec); val_recs.append(val_rec)

            recent_dices_C.append(val_dice)
            if len(recent_dices_C) >= 2 and all(d < 0.55 for d in recent_dices_C[-2:]):
                s2_ckpt = out_dir / "stage2_best.pth"
                tqdm.write("  [guard-C] Val Dice < 0.55 — reloading best, halving LR")
                if s2_ckpt.exists():
                    load_weights_only(s2_ckpt, model, ema_s2, device)
                elif s1_ckpt.exists():
                    load_weights_only(s1_ckpt, model, ema_s2, device)
                for pg in opt_C.param_groups:
                    pg["lr"] *= 0.5
                recent_dices_C = []

        elapsed = int(time.time() - t0)
        val_str = (f"dice={val_dice:.4f} prec={val_prec:.3f} rec={val_rec:.3f}"
                   if val_dice is not None else "—")
        tqdm.write(f"[S2C {epoch+1:3d}/{phase_c_ep}] loss={train_loss:.4f}  "
                   f"{val_str}  lr={lr:.2e}  elapsed={elapsed//60}m")

        if (epoch + 1) % 10 == 0:
            save_ckpt(ckpt_dir / f"epoch_{ep_phase_c_start+epoch+1:04d}.pth",
                      ep_phase_c_start + epoch + 1, "2C", model, ema_s2, opt_C,
                      val_dice, config)
            prune_checkpoints(ckpt_dir, keep=3)

        if val_dice is not None and val_dice > best_s2:
            best_s2    = val_dice
            s2_best_ep = ep_phase_c_start + epoch + 1
            save_ckpt(out_dir / "stage2_best.pth",
                      ep_phase_c_start + epoch + 1, "2C", model, ema_s2, opt_C,
                      val_dice, config)
            tqdm.write(f"  ★ New best val Dice: {best_s2:.4f}")

        _log_row(log_path, log_fields, {
            "epoch": ep_phase_c_start+epoch+1, "stage": "2C",
            "train_loss": round(train_loss, 5),
            "val_dice": round(val_dice, 5) if val_dice is not None else "",
            "val_prec": round(val_prec, 5) if val_prec is not None else "",
            "val_rec":  round(val_rec, 5)  if val_rec  is not None else "",
            "lr": f"{lr:.2e}", "swa": 0, "elapsed_s": elapsed,
        })
        save_plots(plot_dir, train_losses, val_dices, val_epochs, val_precs, val_recs)

    total_ep = ep_phase_c_start + phase_c_ep
    print(f"\nDone. Best Stage-2 Dice: {best_s2:.4f} (epoch {s2_best_ep}/{total_ep})")


if __name__ == "__main__":
    main()
