# 3D qualitative figure: GT vs model meshes, as random success/failure composites
# or explicit per-patient figures (--patients), optionally per-model coloured (--colored).

import sys, os, json, argparse, pickle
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
DATASET    = "ver2"
GT_COLOR   = "#00dd44"
PRED_COLOR = "#ff3333"
OUTDIR     = ROOT / "archive/results_paper/figures/viz_3d"
OUTDIR.mkdir(parents=True, exist_ok=True)

COL_ORDER  = C.MODEL_ORDER
COL_LABELS = {**C.MODEL_LABEL, "cst": "CST-2.5D\n(ours)"}


# Pick the patient where CST most beats the other models (from cached metrics).
def best_patient_for_cst():
    cst_cache = C.CACHEDIR / f"{DATASET}_cst_fold{FOLD}.pkl"
    if not cst_cache.exists():
        return None
    cst = {r["patient_id"]: r["dice"] for r in pickle.load(open(cst_cache, "rb"))}
    others = {pid: [] for pid in cst}
    for mk in ["nnunet", "unet", "transunet", "swinunet"]:
        cf = C.CACHEDIR / f"{DATASET}_{mk}_fold{FOLD}.pkl"
        if cf.exists():
            for r in pickle.load(open(cf, "rb")):
                if r["patient_id"] in others:
                    others[r["patient_id"]].append(r["dice"])
    gaps = {pid: cst[pid] - float(np.mean(o)) for pid, o in others.items() if o}
    return max(gaps, key=gaps.get) if gaps else None

# Draw one patient's row: GT mesh then each model's prediction over a faint GT.
def draw_row(axes_row, pid, gt, preds, gt_mesh, dice_lookup, headers, colored):
    ax = axes_row[0]; ax.set_facecolor("black"); C.setup_ax(ax, gt, pad_mm=15.0)
    C.render_mesh(ax, *gt_mesh, GT_COLOR, alpha=0.85)
    if headers:
        ax.set_title("Ground Truth", fontsize=7, color=GT_COLOR, fontweight="bold", pad=2)
    ax.set_ylabel(pid, fontsize=6.5, color="white", rotation=0, labelpad=70, va="center")

    for ci, mk in enumerate(COL_ORDER):
        ax = axes_row[ci + 1]; ax.set_facecolor("black"); C.setup_ax(ax, gt, pad_mm=15.0)
        pred = preds.get(mk, np.zeros_like(gt))
        color = C.MODEL_COLOR[mk] if colored else PRED_COLOR
        C.render_mesh(ax, *gt_mesh, GT_COLOR, alpha=0.15)
        C.render_mesh(ax, *C.mask_to_mesh(pred), color, alpha=0.80)
        d = dice_lookup.get((mk, pid), C.dice(pred, gt))
        if headers:
            ax.set_title(f"{COL_LABELS[mk]}\n{d:.3f}", fontsize=7, color=color, fontweight="bold", pad=2)
        else:
            ax.set_title(f"{d:.3f}", fontsize=7, color=color, pad=1)

# Assemble a multi-patient composite figure.
def make_composite(pids, all_data, dice_lookup, out_path, title, colored):
    n_rows, n_cols = len(pids), 1 + len(COL_ORDER)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3*n_cols, 2.5*n_rows),
                             subplot_kw={"projection": "3d"})
    fig.patch.set_facecolor("black")
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    for ri, pid in enumerate(pids):
        if pid not in all_data:
            for ci in range(n_cols): axes[ri, ci].axis("off")
            continue
        d = all_data[pid]
        draw_row(axes[ri], pid, d["gt"], d["preds"], d["gt_mesh"], dice_lookup, ri == 0, colored)
    fig.suptitle(title, color="white", fontsize=11, fontweight="bold", y=1.005)
    plt.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.01, hspace=0.0, wspace=0.0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"  → {out_path}")

# Build the 3D figure(s).
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--patients", default="", help="explicit pid list; default = random success/failure composites")
    ap.add_argument("--colored", action="store_true", help="per-model colours instead of red overlay")
    ap.add_argument("--n", type=int, default=5, help="patients per group (composite mode)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--success-thresh", type=float, default=0.6)
    ap.add_argument("--fail-thresh", type=float, default=0.3)
    args = ap.parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dice_lookup = C.load_dice_lookup(FOLD, DATASET)
    base_val    = C.load_val_dict(DATASET, "cst", FOLD)

    if args.patients:
        explicit = [p.strip() for p in args.patients.split(",") if p.strip()]
        success_pids, failed_pids = explicit, []
    else:
        success_pids, failed_pids = C.select_cases(set(base_val), args.n, args.seed,
                                                   args.success_thresh, args.fail_thresh)
    print(f"SUCCESS: {success_pids}\nFAILED : {failed_pids}")

    nnunet_root = C.DATASET_CFG[DATASET]["nnunet_val"]
    loaded = {}
    for mk in ["unet", "transunet", "swinunet", "cst"]:
        ckpt = C.DATASET_CFG[DATASET]["dl_roots"][mk] / f"fold_{FOLD}/stage1_best.pth"
        if not ckpt.exists():
            print(f"  {mk}: missing, skip"); continue
        print(f"Loading {mk} ...", flush=True)
        loaded[mk] = C.load_model(str(ckpt), mk, device)

    all_data = {}
    for pid in success_pids + failed_pids:
        if pid not in base_val:
            print(f"SKIP {pid} (not in val split)"); continue
        rec = base_val[pid]
        gt  = np.load(rec["seg_path"]).astype(np.uint8)
        nn  = C.load_nnunet_pred(nnunet_root, FOLD, pid, gt.shape)
        preds = {"nnunet": nn if nn is not None else np.zeros_like(gt)}
        for mk, (model, cfg) in loaded.items():
            r = C.load_val_dict(DATASET, mk, FOLD).get(pid, rec)
            preds[mk] = C.run_inference(model, cfg, r, device)
        all_data[pid] = {"gt": gt, "preds": preds, "gt_mesh": C.mask_to_mesh(gt)}
        for mk in COL_ORDER:
            print(f"  {pid} {mk:12s} {dice_lookup.get((mk, pid), C.dice(preds.get(mk, np.zeros_like(gt)), gt)):.4f}", flush=True)

    # per-patient single figures
    n_cols = 1 + len(COL_ORDER)
    for pid in success_pids + failed_pids:
        if pid not in all_data:
            continue
        fig, axes = plt.subplots(1, n_cols, figsize=(3.2*n_cols, 3.8), subplot_kw={"projection": "3d"})
        fig.patch.set_facecolor("black")
        d = all_data[pid]
        draw_row(axes, pid, d["gt"], d["preds"], d["gt_mesh"], dice_lookup, True, args.colored)
        plt.suptitle(pid, color="white", fontsize=9, fontweight="bold", y=1.01)
        plt.subplots_adjust(left=0, right=1, top=0.9, bottom=0, wspace=0.0)
        fig.savefig(OUTDIR / f"{pid}_3d.png", dpi=160, bbox_inches="tight", facecolor="black")
        plt.close(fig)
        print(f"  → {pid}_3d.png")

    # composites (random-selection mode only)
    if not args.patients:
        if success_pids:
            make_composite(success_pids, all_data, dice_lookup,
                           OUTDIR / "composite_success.png",
                           "Qualitative Results — Success Cases  (random, fold 0)", args.colored)
        if failed_pids:
            make_composite(failed_pids, all_data, dice_lookup,
                           OUTDIR / "composite_failed.png",
                           "Qualitative Results — Failure Cases  (random, fold 0)", args.colored)
    print("\nDone.")


if __name__ == "__main__":
    main()
