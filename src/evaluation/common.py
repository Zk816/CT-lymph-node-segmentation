# Shared evaluation/visualization helpers: config, model inference, metrics, meshes, case selection.

import json, pickle, random
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]

THRESHOLD          = 0.5
SPACING_ZYX        = (1.5, 0.5, 0.5)
SPACING_INPLANE_MM = 0.5

METRICS_CSV = ROOT / "archive/results_paper/results_tables/metrics_raw.csv"
CACHEDIR    = ROOT / "archive/results_paper/results_tables/_cache2"

MODEL_ORDER = ["nnunet", "unet", "transunet", "swinunet", "cst"]
MODEL_LABEL = {
    "nnunet":    "nnUNet-3D",
    "unet":      "UNet-2.5D",
    "transunet": "TransUNet-2.5D",
    "swinunet":  "SwinUNet-2.5D",
    "cst":       "CST-2.5D",
}
MODEL_COLOR = {
    "nnunet":    "#3498db",
    "unet":      "#e67e22",
    "transunet": "#9b59b6",
    "swinunet":  "#1abc9c",
    "cst":       "#ff4444",
}

# One source of truth for splits/checkpoints. All 2.5D models share the same broad-prior
# split (cv_splits_ver2 / cv_splits_ver1). Figures and tables use the same config.
DATASET_CFG = {
    "ver2": {
        "splits":     ROOT / "data/processed/ver2_new/cv_splits_ver2",
        "splits_override": {},
        "nnunet_val": ROOT / ("data/processed/nnunet/nnUNet_results_v4_fixed"
                              "/Dataset003_LymphCorridor"
                              "/nnUNetTrainer__nnUNetPlans__3d_fullres"),
        "dl_roots": {
            "cst":       ROOT / "archive/results_paper/ver2_dataset_results/cst_final_fair",
            "unet":      ROOT / "archive/results_paper/ver2_dataset_results/unet_fair",
            "transunet": ROOT / "archive/results_paper/ver2_dataset_results/transunet_fair",
            "swinunet":  ROOT / "archive/results_paper/ver2_dataset_results/swinunet_fair",
        },
    },
    "ver1": {
        "splits":     ROOT / "data/processed/ver1_new/cv_splits_ver1",
        "splits_override": {},
        "nnunet_val": ROOT / ("data/processed/nnunet/nnUNet_results_ver1"
                              "/Dataset004_LymphCorridor_Ver1"
                              "/nnUNetTrainer__nnUNetPlans__3d_fullres"),
        "dl_roots": {
            "cst":       ROOT / "archive/results_paper/ver1_dataset_results_fair/cst_fair",
            "unet":      ROOT / "archive/results_paper/ver1_dataset_results_fair/unet_fair",
            "transunet": ROOT / "archive/results_paper/ver1_dataset_results_fair/transunet_fair",
            "swinunet":  ROOT / "archive/results_paper/ver1_dataset_results_fair/swinunet_fair",
        },
    },
}

# Per-model split root (baselines may read a different prior than CST).
def split_root(dataset, model_key):
    dcfg = DATASET_CFG[dataset]
    return dcfg["splits_override"].get(model_key, dcfg["splits"])

# {patient_id: record} for one model+fold, using that model's split.
def load_val_dict(dataset, model_key, fold):
    f = split_root(dataset, model_key) / f"fold_{fold}" / "val.json"
    if not f.exists():
        return {}
    return {r["patient_id"]: r for r in json.load(open(f))}


# Dice between two binary masks (1.0 if both empty).
def dice(pred, gt):
    p = pred.astype(bool); g = gt.astype(bool)
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    denom = 2*tp + fp + fn
    return (2*tp / denom) if denom > 0 else 1.0

# Voxel-level dice/sensitivity/precision for one patient.
def patient_metrics(pred, gt):
    p = pred.astype(bool); g = gt.astype(bool)
    tp = int((p & g).sum()); fp = int((p & ~g).sum())
    fn = int((~p & g).sum()); tn = int((~p & ~g).sum())
    dn = 2*tp + fp + fn
    return dict(
        dice=(2*tp/dn) if dn > 0 else 1.0,
        sensitivity=(tp/(tp+fn)) if (tp+fn) > 0 else (1.0 if not g.any() else 0.0),
        precision=(tp/(tp+fp)) if (tp+fp) > 0 else 0.0,
        tp=tp, fp=fp, fn=fn, tn=tn,
    )

# RECIST short-axis (min in-plane bbox dim, mm) of a GT component.
def short_axis_mm(comp):
    ys, xs = np.where(comp.any(axis=0))
    if len(ys) == 0:
        return 0.0
    return float(min(ys.max()-ys.min()+1, xs.max()-xs.min()+1) * SPACING_INPLANE_MM)

# Map short-axis mm to a size bin.
def stratum(sa):
    if sa < 10.0:  return "small"
    if sa < 15.0:  return "medium"
    return "large"

# Per-node metrics within each GT component's 3D bbox (detected if local IoU >= 0.1).
def node_metrics(pred, gt):
    from scipy import ndimage as ndi
    p = pred.astype(bool); g = gt.astype(bool)
    lab, n = ndi.label(g.astype(np.uint8))
    nodes = []
    for gi in range(1, n + 1):
        comp = lab == gi
        zz, yy, xx = np.where(comp)
        sub_g = comp[zz.min():zz.max()+1, yy.min():yy.max()+1, xx.min():xx.max()+1]
        sub_p = p   [zz.min():zz.max()+1, yy.min():yy.max()+1, xx.min():xx.max()+1]
        tp = int((sub_g & sub_p).sum()); fp = int((~sub_g & sub_p).sum()); fn = int((sub_g & ~sub_p).sum())
        dn = 2*tp + fp + fn
        gt_vox = int(comp.sum())
        iou = tp/(tp+fp+fn) if (tp+fp+fn) > 0 else 0.0
        nodes.append(dict(stratum=stratum(short_axis_mm(comp)),
                          dice=(2*tp/dn) if dn > 0 else 0.0,
                          sensitivity=tp/gt_vox if gt_vox > 0 else 0.0,
                          detected=iou >= 0.1))
    return nodes


# Load a checkpoint with EMA weights applied; returns (model, cfg).
def load_model(ckpt_path, model_key, device):
    from src.training.trainer import EMA, UNetWrapper, TransUNetWrapper, SwinUNetWrapper
    from src.models.cst import CST
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck["config"]; mcfg = cfg["model"]
    n = int(mcfg.get("num_slices", 8))
    if   model_key == "unet":      m = UNetWrapper(in_channels=n)
    elif model_key == "transunet": m = TransUNetWrapper(in_channels=n)
    elif model_key == "swinunet":  m = SwinUNetWrapper(in_channels=n)
    else:
        m = CST(num_slices=n,
                      base_channels=int(mcfg["base_channels"]),
                      hidden_dim=int(mcfg["hidden_dim"]),
                      transformer_layers=int(mcfg["transformer_layers"]),
                      num_heads=int(mcfg["num_heads"]))
    m = m.to(device)
    m.load_state_dict(ck["model_state"])
    ema = EMA(m, decay=float(cfg["training"]["ema_decay"]))
    ema.load_state_dict({k: v.to(device) for k, v in ck["ema_state"].items()})
    ema.apply_shadow(m); m.eval()
    return m, cfg

# Binary prediction for one patient record.
def run_inference(model, cfg, rec, device, batch_size=256):
    from src.training.trainer import infer_volume, resolve_val_prior
    ct    = np.load(rec["ct_path"])
    prior = resolve_val_prior(rec, cfg)
    prob  = infer_volume(model, ct, prior, cfg, device, batch_size=batch_size, use_tta=False)
    thr   = float(cfg["validation"]["threshold"])
    return (prob > thr).astype(np.uint8)

# Load an nnUNet validation prediction, transposed to (Z, H, W); None if missing/mismatched.
def load_nnunet_pred(nnunet_val_root, fold, pid, gt_shape):
    import nibabel as nib
    f = Path(nnunet_val_root) / f"fold_{fold}" / "validation" / f"{pid}.nii.gz"
    if not f.exists():
        return None
    arr = np.transpose(np.asarray(nib.load(str(f)).dataobj).astype(np.uint8), (2, 1, 0))
    return arr if arr.shape == gt_shape else None


# Marching-cubes (verts, faces) from a binary mask; (None, None) if too small.
def mask_to_mesh(mask):
    from skimage.measure import marching_cubes
    if mask.sum() < 8:
        return None, None
    try:
        v, f, _, _ = marching_cubes(mask.astype(np.float32), level=0.5, spacing=SPACING_ZYX)
        return v, f
    except Exception:
        return None, None

# Render a mesh into a 3D axis.
def render_mesh(ax, verts, faces, color, alpha=0.8):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    if verts is None:
        return
    mesh = Poly3DCollection(verts[faces], alpha=alpha, linewidth=0)
    mesh.set_facecolor(color)
    ax.add_collection3d(mesh)

# Configure a 3D axis. pad_mm=None → full volume; else crop to padded GT bbox.
def setup_ax(ax, gt, pad_mm=None, elev=25, azim=-55):
    sz, sy, sx = SPACING_ZYX
    Z, H, W = gt.shape
    if pad_mm is None:
        lims = (0, Z*sz, 0, H*sy, 0, W*sx)
    else:
        def span(axis_any, n, sp):
            idx = np.where(axis_any)[0]
            if len(idx) == 0:
                return 0, n*sp
            return max(0, idx.min()*sp - pad_mm), min(n*sp, idx.max()*sp + pad_mm)
        z0, z1 = span(np.any(gt, axis=(1, 2)), Z, sz)
        y0, y1 = span(np.any(gt, axis=(0, 2)), H, sy)
        x0, x1 = span(np.any(gt, axis=(0, 1)), W, sx)
        lims = (z0, z1, y0, y1, x0, x1)
    ax.set_xlim(lims[0], lims[1]); ax.set_ylim(lims[2], lims[3]); ax.set_zlim(lims[4], lims[5])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = True; pane.set_facecolor("black"); pane.set_edgecolor("#111111")
    ax.grid(False)
    ax.view_init(elev=elev, azim=azim)


# {(model, patient_id): dice} from the metrics CSV for one fold+dataset.
def load_dice_lookup(fold=0, dataset="ver2"):
    import pandas as pd
    df = pd.read_csv(METRICS_CSV)
    sub = df[(df.fold == fold) & (df.dataset == dataset)]
    return {(r["model"], r["patient_id"]): r["dice"] for _, r in sub.iterrows()}

# Pick n success + n failure val patients without favouring any single model.
# Cases are ranked by mean Dice across ALL models (not CST alone):
#   success — the top-n patients whose across-model mean Dice >= hi
#   failure — n patients drawn at random from those with across-model mean Dice <= lo
def select_cases(val_pids, n, seed, hi=0.6, lo=0.3, fold=0, dataset="ver2"):
    import pandas as pd
    df = pd.read_csv(METRICS_CSV)
    sub = df[(df.fold == fold) & (df.dataset == dataset) & (df.gt_vox > 0)]
    sub = sub[sub.patient_id.isin(val_pids)].drop_duplicates(["model", "patient_id"])
    mean_dice = sub.groupby("patient_id")["dice"].mean()

    # Success: genuine top performers across all models (highest mean Dice first).
    success = list(mean_dice[mean_dice >= hi].sort_values(ascending=False).index)

    # Failure: sampled at random from the low-performing pool.
    failed = list(mean_dice[mean_dice <= lo].index)
    random.Random(seed).shuffle(failed)

    return sorted(success[:n]), sorted(failed[:n])
