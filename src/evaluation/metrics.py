# Core evaluation metrics library: per-patient and size-stratified Dice for a CST checkpoint.
# Public API used by scripts/evaluate.py.

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.evaluation.common import dice as patient_dice, load_model, run_inference


# Mean per-patient Dice/precision/recall for a checkpoint over a val.json.
def evaluate_checkpoint(
    ckpt_path: str | Path,
    val_json: str | Path,
    device: str = "cuda:0",
    batch_size: int = 256,
    threshold: float = 0.5,
) -> Dict[str, float]:
    model, cfg = load_model(str(ckpt_path), "cst", device)

    dices, precs, recs = [], [], []
    for rec in json.load(open(val_json)):
        seg  = np.load(rec["seg_path"], mmap_mode="r").astype(bool)
        pred = run_inference(model, cfg, rec, device, batch_size=batch_size).astype(bool)
        tp = int((pred & seg).sum()); fp = int((pred & ~seg).sum()); fn = int((~pred & seg).sum())
        denom = 2*tp + fp + fn
        dices.append((2*tp/denom) if denom > 0 else 1.0)
        precs.append(tp / (tp + fp + 1e-8))
        recs.append(tp / (tp + fn + 1e-8))

    return {
        "mean_dice":   float(np.mean(dices)),
        "mean_prec":   float(np.mean(precs)),
        "mean_recall": float(np.mean(recs)),
        "n_patients":  len(dices),
    }


# Dice split by GT component size bins.
def size_stratified_dice(
    pred: np.ndarray,
    seg: np.ndarray,
    spacing_mm: Tuple[float, float, float] = (1.5, 0.5, 0.5),
    thresholds_mm3: Tuple[float, ...] = (0.0, 100.0, 500.0),
) -> List[float]:
    from scipy.ndimage import label

    vox_vol = spacing_mm[0] * spacing_mm[1] * spacing_mm[2]
    labeled_pred, _ = label(pred)
    labeled_seg,  _ = label(seg)
    strata = list(thresholds_mm3) + [float("inf")]
    results = []

    for lo, hi in zip(strata[:-1], strata[1:]):
        tp = fp = fn = 0
        for lbl in range(1, labeled_seg.max() + 1):
            gt_cc = labeled_seg == lbl
            if not (lo <= gt_cc.sum() * vox_vol < hi):
                continue
            hit = (pred & gt_cc).any()
            tp += int(hit); fn += int(not hit)
        for lbl in range(1, labeled_pred.max() + 1):
            pred_cc = labeled_pred == lbl
            if not (lo <= pred_cc.sum() * vox_vol < hi):
                continue
            if not (seg & pred_cc).any():
                fp += 1
        denom = 2*tp + fp + fn
        results.append((2*tp/denom) if denom > 0 else float("nan"))

    return results
