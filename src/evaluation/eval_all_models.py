# Evaluate all models (CST + baselines + nnUNet) into the paper's metric tables.

import sys, os, csv, argparse, pickle
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

from src.evaluation import common as C

OUTDIR = ROOT / "archive/results_paper/results_tables"
OUTDIR.mkdir(parents=True, exist_ok=True)
C.CACHEDIR.mkdir(parents=True, exist_ok=True)


# Evaluate one model on one fold (cached per fold).
def eval_fold(dataset, model_key, fold, no_cache=False):
    cache_f = C.CACHEDIR / f"{dataset}_{model_key}_fold{fold}.pkl"
    if cache_f.exists() and not no_cache:
        return pickle.load(open(cache_f, "rb"))

    dcfg = C.DATASET_CFG[dataset]
    val = C.load_val_dict(dataset, model_key, fold)
    if not val:
        return None

    records = []
    if model_key == "nnunet":
        for pid, rec in val.items():
            gt   = np.load(rec["seg_path"]).astype(np.uint8)
            pred = C.load_nnunet_pred(dcfg["nnunet_val"], fold, pid, gt.shape)
            if pred is None:
                print(f"    [WARN] nnunet pred missing: {pid}"); continue
            records.append(dict(patient_id=pid, **C.patient_metrics(pred, gt),
                                nodes=C.node_metrics(pred, gt)))
    else:
        ckpt = dcfg["dl_roots"].get(model_key, Path("/nonexistent")) / f"fold_{fold}" / "stage1_best.pth"
        if not ckpt.exists():
            print(f"    [WARN] checkpoint missing: {ckpt}"); return None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net, cfg = C.load_model(str(ckpt), model_key, device)
        for pid, rec in val.items():
            gt   = np.load(rec["seg_path"]).astype(np.uint8)
            pred = C.run_inference(net, cfg, rec, device)
            if pred.shape != gt.shape:
                continue
            records.append(dict(patient_id=pid, **C.patient_metrics(pred, gt),
                                nodes=C.node_metrics(pred, gt)))
        del net; torch.cuda.empty_cache()

    if records:
        pickle.dump(records, open(cache_f, "wb"))
    return records or None

# Aggregate per-patient records into summary stats.
def aggregate(all_records):
    if not all_records:
        return None
    mu_sd = lambda v: (float(np.mean(v)), float(np.std(v)))
    node_dice = {"small": [], "medium": [], "large": []}
    node_sens = {"small": [], "medium": [], "large": []}
    node_det  = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}
    for r in all_records:
        for nd in r["nodes"]:
            s = nd["stratum"]
            node_dice[s].append(nd["dice"]); node_sens[s].append(nd["sensitivity"])
            node_det[s][1] += 1
            if nd["detected"]:
                node_det[s][0] += 1
    return dict(
        n=len(all_records),
        dice=mu_sd([r["dice"] for r in all_records]),
        sensitivity=mu_sd([r["sensitivity"] for r in all_records]),
        precision=mu_sd([r["precision"] for r in all_records]),
        node_dice=node_dice, node_sens=node_sens, node_det=node_det,
    )

# Format mean(sd).
def f4(mu, sd): return f"{mu:.4f} ± {sd:.4f}"
# Format a detection percentage.
def pct(det, tot): return f"{det}/{tot} ({100*det/tot:.1f}%)" if tot else "--"

# Write table 1 (overall) and table 2 (size-stratified) to disk.
def save_tables(results, datasets, model_keys):
    STRATA = [("small", "<10 mm"), ("medium", "10–15 mm"), ("large", "≥15 mm")]
    col_w = 22

    t1_header = f"{'Model':<20}" + "".join(
        f"  {'Dice('+ds.upper()+')':<{col_w}}  {'Sens('+ds.upper()+')':<{col_w}}  {'Prec('+ds.upper()+')':<{col_w}}"
        for ds in datasets)
    sep = "-" * len(t1_header)
    t1_rows, csv1_rows = [], []
    csv1_hdr = ["Model"] + [f"{m}_{ds}" for ds in datasets
                            for m in ["Dice_mean","Dice_std","Sens_mean","Sens_std","Prec_mean","Prec_std","N"]]
    for mk in model_keys:
        row = f"{C.MODEL_LABEL[mk]:<20}"; crow = [C.MODEL_LABEL[mk]]
        for ds in datasets:
            agg = results.get((ds, mk))
            if agg:
                row  += f"  {f4(*agg['dice']):<{col_w}}  {f4(*agg['sensitivity']):<{col_w}}  {f4(*agg['precision']):<{col_w}}"
                crow += [f"{agg['dice'][0]:.4f}", f"{agg['dice'][1]:.4f}",
                         f"{agg['sensitivity'][0]:.4f}", f"{agg['sensitivity'][1]:.4f}",
                         f"{agg['precision'][0]:.4f}", f"{agg['precision'][1]:.4f}", str(agg['n'])]
            else:
                row  += "  " + f"{'(pending)':<{col_w}}  {'(pending)':<{col_w}}  {'(pending)':<{col_w}}"
                crow += ["--"] * 7
        t1_rows.append(row); csv1_rows.append(crow)

    t1_txt = "\n".join(["=" * len(sep),
        "TABLE 1 — Overall Metrics (mean±std across patients, pooled 5 folds)",
        "  Dice / Sensitivity=voxel recall / Precision  |  TTA=off  |  no postproc",
        "=" * len(sep), t1_header, sep, *t1_rows])
    (OUTDIR / "table1_overall.txt").write_text(t1_txt)
    with open(OUTDIR / "table1_overall.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(csv1_hdr); w.writerows(csv1_rows)

    t2_lines, csv2_rows = [], []
    csv2_hdr = ["Model","Dataset","Stratum","NodeDice_mean","NodeDice_std",
                "NodeSens_mean","NodeSens_std","Det_n","Det_total","Det_pct","N_nodes"]
    for ds in datasets:
        t2_lines += ["", f"── {ds.upper()} " + "─"*70,
                     f"  {'Model':<20}  {'Stratum':<12}  {'Node Dice':<22}  {'Sensitivity':<22}  {'Detection':<20}  N",
                     "  " + "-"*105]
        for mk in model_keys:
            agg = results.get((ds, mk))
            if not agg:
                t2_lines.append(f"  {C.MODEL_LABEL[mk]:<20}  (pending)"); continue
            first = True
            for sk, slabel in STRATA:
                nd = agg["node_dice"][sk]; ns = agg["node_sens"][sk]; det, tot = agg["node_det"][sk]
                label = C.MODEL_LABEL[mk] if first else ""; first = False
                d_str = f4(float(np.mean(nd)), float(np.std(nd))) if nd else "--"
                s_str = f4(float(np.mean(ns)), float(np.std(ns))) if ns else "--"
                t2_lines.append(f"  {label:<20}  {slabel:<12}  {d_str:<22}  {s_str:<22}  {pct(det,tot):<20}  {tot}")
                csv2_rows.append([C.MODEL_LABEL[mk], ds, slabel,
                                  f"{np.mean(nd):.4f}" if nd else "--", f"{np.std(nd):.4f}" if nd else "--",
                                  f"{np.mean(ns):.4f}" if ns else "--", f"{np.std(ns):.4f}" if ns else "--",
                                  det, tot, f"{100*det/tot:.1f}" if tot else "--", tot])
            t2_lines.append("")

    t2_txt = "\n".join(["="*110,
        "TABLE 2 — Size-Stratified Node Metrics  (RECIST short-axis, in-plane 0.5mm/px)",
        "  Node Dice = Dice within node 3D bbox  |  Detection = local IoU >= 0.1",
        "="*110, *t2_lines])
    (OUTDIR / "table2_size_strat.txt").write_text(t2_txt)
    with open(OUTDIR / "table2_size_strat.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(csv2_hdr); w.writerows(csv2_rows)

# Run the full evaluation.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="ver2,ver1")
    ap.add_argument("--models",   default=",".join(C.MODEL_ORDER))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    datasets   = [d.strip() for d in args.datasets.split(",")]
    model_keys = [m.strip() for m in args.models.split(",")]
    all_datasets, all_models = list(C.DATASET_CFG), list(C.MODEL_LABEL)

    # seed results from any existing fold caches so partial runs still render full tables
    results = {}
    for ds in all_datasets:
        for mk in all_models:
            recs = []
            for fold in range(5):
                cf = C.CACHEDIR / f"{ds}_{mk}_fold{fold}.pkl"
                if cf.exists():
                    recs.extend(pickle.load(open(cf, "rb")))
            if recs:
                results[(ds, mk)] = aggregate(recs)

    for ds in datasets:
        for mk in model_keys:
            print(f"\n[{ds} / {mk}]", flush=True)
            recs = []
            for fold in range(5):
                fr = eval_fold(ds, mk, fold, no_cache=args.no_cache)
                if fr:
                    print(f"  fold_{fold}: n={len(fr)}  dice={np.mean([r['dice'] for r in fr]):.4f}", flush=True)
                    recs.extend(fr)
                else:
                    print(f"  fold_{fold}: SKIPPED", flush=True)
            results[(ds, mk)] = aggregate(recs)
            save_tables(results, all_datasets, all_models)

    save_tables(results, all_datasets, all_models)
    print("\n" + (OUTDIR / "table1_overall.txt").read_text())
    print("\n" + (OUTDIR / "table2_size_strat.txt").read_text())
    print(f"\nDone. Tables saved to {OUTDIR}")


if __name__ == "__main__":
    main()
