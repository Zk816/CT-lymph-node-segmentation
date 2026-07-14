# Generate the size-stratified Dice table for the paper.

                      
import pickle, numpy as np, pandas as pd
from pathlib import Path

ROOT   = Path(__file__).resolve().parents[2]
CACHE  = ROOT / "archive/results_paper/results_tables/_cache2"
OUTDIR = ROOT / "archive/results_paper/results_tables"

MODELS = [
    ("nnunet",    "nnUNet-3D"),
    ("cst",       "CST-2.5D (ours)"),
    ("swinunet",  "SwinUNet-2.5D"),
    ("unet",      "UNet-2.5D"),
    ("transunet", "TransUNet-2.5D"),
]
STRATA      = ["<10 mm", "10–15 mm", "≥15 mm"]
STRATUM_MAP = {"small": "<10 mm", "medium": "10–15 mm", "large": "≥15 mm"}
DATASETS    = [("ver1", "Ver1"), ("ver2", "Ver2")]

                                                                              
rows = []
for ds_key, ds_label in DATASETS:
    for mkey, mname in MODELS:
        fold_dice = {s: [] for s in STRATA}
        fold_sens = {s: [] for s in STRATA}
        for fold in range(5):
            pkl = CACHE / f"{ds_key}_{mkey}_fold{fold}.pkl"
            if not pkl.exists():
                for s in STRATA:
                    fold_dice[s].append(np.nan)
                    fold_sens[s].append(np.nan)
                continue
            data = pickle.load(open(pkl, "rb"))
            strat_d = {s: [] for s in STRATA}
            strat_s = {s: [] for s in STRATA}
            for pat in data:
                for node in pat["nodes"]:
                    s = STRATUM_MAP[node["stratum"]]
                    strat_d[s].append(node["dice"])
                    strat_s[s].append(node["sensitivity"])
            for s in STRATA:
                fold_dice[s].append(np.mean(strat_d[s]) if strat_d[s] else np.nan)
                fold_sens[s].append(np.mean(strat_s[s]) if strat_s[s] else np.nan)

        for s in STRATA:
            fd = fold_dice[s]; fs = fold_sens[s]
            rows.append({
                "dataset": ds_key, "Dataset": ds_label, "Model": mname,
                "Stratum": s,
                "Dice_mean": np.nanmean(fd), "Dice_std": np.nanstd(fd, ddof=1),
                "Sens_mean": np.nanmean(fs), "Sens_std": np.nanstd(fs, ddof=1),
                "fold_0_dice": fd[0], "fold_1_dice": fd[1],
                "fold_2_dice": fd[2], "fold_3_dice": fd[3], "fold_4_dice": fd[4],
            })

df = pd.DataFrame(rows)

                                                                               
csv_path = OUTDIR / "table_sizestrat_foldlevel.csv"
df.to_csv(csv_path, index=False, float_format="%.4f")
print(f"CSV → {csv_path}")

                                                                               
tex = []
tex += [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Size-stratified node-level Dice and Sensitivity (mean\,$\pm$\,std across 5 folds). "
    r"Std computed across fold-level means. "
    r"Small\,$<$\,10\,mm; Medium\,10--15\,mm; Large\,$\geq$\,15\,mm. "
    r"Best result per stratum\,/\,dataset in \textbf{bold}.}",
    r"\label{tab:sizestrat_foldlevel}",
    r"\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{llcccc}",
    r"\toprule",
    r"\textbf{Model} & \textbf{Stratum} & "
    r"\multicolumn{2}{c}{\textbf{Node Dice}} & "
    r"\multicolumn{2}{c}{\textbf{Node Sensitivity}} \\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
    r"& & Mean & Std & Mean & Std \\",
    r"\midrule",
]

for ds_key, ds_label in DATASETS:
    sub = df[df["dataset"] == ds_key]
                           
    best_dice = {}
    best_sens = {}
    for s in STRATA:
        s_sub = sub[sub["Stratum"] == s]
        best_dice[s] = s_sub["Dice_mean"].max()
        best_sens[s] = s_sub["Sens_mean"].max()

    tex.append(rf"\multicolumn{{6}}{{l}}{{\textbf{{{ds_label}}}}} \\")
    for mkey, mname in MODELS:
        tex.append(r"\midrule")
        first = True
        for s in STRATA:
            r2 = sub[(sub["Model"] == mname) & (sub["Stratum"] == s)]
            if r2.empty:
                continue
            r2 = r2.iloc[0]
            dm = r2["Dice_mean"]; ds2 = r2["Dice_std"]
            sm = r2["Sens_mean"]; ss  = r2["Sens_std"]
            dm_str = f"{dm:.4f}"; sm_str = f"{sm:.4f}"
            if abs(dm - best_dice[s]) < 1e-6:
                dm_str = r"\textbf{" + dm_str + r"}"
            if abs(sm - best_sens[s]) < 1e-6:
                sm_str = r"\textbf{" + sm_str + r"}"
            model_col = mname if first else ""
            first = False
            tex.append(
                f"  {model_col} & {s} & "
                f"{dm_str} & {ds2:.4f} & "
                f"{sm_str} & {ss:.4f} \\\\"
            )

tex += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table*}",
]

tex_path = OUTDIR / "table_sizestrat_foldlevel.tex"
tex_path.write_text("\n".join(tex))
print(f"LaTeX → {tex_path}")

                                                                                
print("\nVer2 summary:")
v2 = df[df["dataset"] == "ver2"][["Model","Stratum","Dice_mean","Dice_std","Sens_mean","Sens_std"]]
print(v2.to_string(index=False, float_format="%.4f"))
print("\nVer1 summary:")
v1 = df[df["dataset"] == "ver1"][["Model","Stratum","Dice_mean","Dice_std","Sens_mean","Sens_std"]]
print(v1.to_string(index=False, float_format="%.4f"))
