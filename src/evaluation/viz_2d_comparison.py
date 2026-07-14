# 2D qualitative figure: CT with GT vs each model's prediction, side by side.

import sys, os, json, argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

from src.evaluation import common as C

FOLD       = 0
PAD_PX     = 20
GT_COLOR   = "#00ff00"
PRED_COLOR = "#ff2222"
DATASET    = "ver2"
OUTDIR     = ROOT / "archive/results_paper/figures/viz_2d"
OUTDIR.mkdir(parents=True, exist_ok=True)

COL_ORDER  = C.MODEL_ORDER
COL_LABELS = {**C.MODEL_LABEL, "cst": "CST-2.5D\n(ours)"}


# Apply a HU window for display.
def ct_window(sl, wl=40, ww=400):
    lo, hi = wl - ww/2, wl + ww/2
    return np.clip((sl.astype(np.float32) - lo) / (hi - lo), 0, 1)

# Z slice with the most GT.
def best_slice(gt):
    return int(np.argmax(gt.sum(axis=(1, 2))))

# Padded 2D GT bbox.
def gt_bbox_2d(gt, pad=PAD_PX):
    ys, xs = np.where(gt.max(axis=0) > 0)
    H, W = gt.shape[1], gt.shape[2]
    if len(ys) == 0:
        return 0, H, 0, W
    return (max(0, int(ys.min())-pad), min(H, int(ys.max())+1+pad),
            max(0, int(xs.min())-pad), min(W, int(xs.max())+1+pad))

# Draw one CT + GT + pred panel.
def draw_cell(ax, ct_sl, gt_sl, pred_sl, title="", show_title=True):
    ax.imshow(ct_sl, cmap="gray", interpolation="bilinear", vmin=0, vmax=1)
    if gt_sl.any():
        rgba = np.zeros((*gt_sl.shape, 4)); rgba[gt_sl > 0] = [0, 1, 0, 0.25]
        ax.imshow(rgba, interpolation="nearest")
        ax.contour(gt_sl, levels=[0.5], colors=[GT_COLOR], linewidths=1.5, alpha=0.95)
    if pred_sl is not None and pred_sl.any():
        rgba = np.zeros((*pred_sl.shape, 4)); rgba[pred_sl > 0] = [1, 0.1, 0.1, 0.35]
        ax.imshow(rgba, interpolation="nearest")
        ax.contour(pred_sl, levels=[0.5], colors=[PRED_COLOR], linewidths=1.5, alpha=0.95)
    ax.axis("off")
    if show_title and title:
        ax.set_title(title, fontsize=8, fontweight="bold", pad=3, color="white",
                     bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=2))

# Build the 2D comparison figure.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--n", type=int, default=3, help="patients per group")
    ap.add_argument("--seed", type=int, default=0, help="random selection seed")
    ap.add_argument("--success-thresh", type=float, default=0.6)
    ap.add_argument("--fail-thresh", type=float, default=0.3)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    base_val = C.load_val_dict(DATASET, "cst", FOLD)
    success_pids, failed_pids = C.select_cases(set(base_val), args.n, args.seed,
                                               args.success_thresh, args.fail_thresh)
    GROUP = {**{p: "success" for p in success_pids}, **{p: "failure" for p in failed_pids}}
    all_pids = success_pids + failed_pids
    print(f"SUCCESS (seed={args.seed}): {success_pids}")
    print(f"FAILED  (seed={args.seed}): {failed_pids}")

    nnunet_root = C.DATASET_CFG[DATASET]["nnunet_val"]
    loaded = {}
    for mk in ["unet", "transunet", "swinunet", "cst"]:
        ckpt = C.DATASET_CFG[DATASET]["dl_roots"][mk] / f"fold_{FOLD}/stage1_best.pth"
        if not ckpt.exists():
            print(f"  {mk}: missing, skip"); continue
        print(f"Loading {mk}...", flush=True)
        loaded[mk] = C.load_model(str(ckpt), mk, device)

    all_data = {}
    for pid in all_pids:
        rec = base_val[pid]
        ct  = np.load(rec["ct_path"])
        gt  = np.load(rec["seg_path"]).astype(np.uint8)
        preds = {"nnunet": (C.load_nnunet_pred(nnunet_root, FOLD, pid, gt.shape)
                            if C.load_nnunet_pred(nnunet_root, FOLD, pid, gt.shape) is not None
                            else np.zeros_like(gt))}
        for mk, (model, cfg) in loaded.items():
            r = C.load_val_dict(DATASET, mk, FOLD).get(pid, rec)
            preds[mk] = C.run_inference(model, cfg, r, device)
        all_data[pid] = {"ct": ct, "gt": gt, "preds": preds}
        for mk in COL_ORDER:
            print(f"  {pid} {mk:12s} {C.dice(preds.get(mk, np.zeros_like(gt)), gt):.4f}", flush=True)

    # composite grid
    n_rows, n_cols = len(all_pids), 1 + len(COL_ORDER)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.8*n_cols, 3.0*n_rows))
    fig.patch.set_facecolor("black")
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for ci, t in enumerate(["Ground Truth"] + [COL_LABELS[mk] for mk in COL_ORDER]):
        axes[0, ci].set_title(t, fontsize=8, fontweight="bold",
                              color=GT_COLOR if ci == 0 else PRED_COLOR, pad=4)

    for ri, pid in enumerate(all_pids):
        d = all_data[pid]; ct, gt, preds = d["ct"], d["gt"], d["preds"]
        z = best_slice(gt); y0, y1, x0, x1 = gt_bbox_2d(gt)
        ct_sl = ct_window(ct[z, y0:y1, x0:x1]); gt_sl = gt[z, y0:y1, x0:x1]
        axes[ri, 0].set_ylabel(f"{pid}\n({GROUP.get(pid, '')})", fontsize=6.5,
                               color="white", rotation=0, labelpad=85, va="center")
        draw_cell(axes[ri, 0], ct_sl, gt_sl, None, show_title=False)
        for ci, mk in enumerate(COL_ORDER):
            pr_sl = preds.get(mk, np.zeros_like(gt))[z, y0:y1, x0:x1]
            ax = axes[ri, ci+1]
            draw_cell(ax, ct_sl, gt_sl, pr_sl, show_title=False)
            ax.text(0.5, 0.02, f"{C.dice(preds.get(mk, np.zeros_like(gt)), gt):.3f}",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=8,
                    color="white", fontweight="bold",
                    bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=1))

    plt.subplots_adjust(left=0.12, right=0.99, top=0.96, bottom=0.01, hspace=0.04, wspace=0.03)
    fig.savefig(OUTDIR / "composite_comparison.png", dpi=180, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"\nComposite saved → {OUTDIR}/composite_comparison.png")


if __name__ == "__main__":
    main()
