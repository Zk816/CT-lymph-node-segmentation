# Generate the per-fold Dice table and bar chart for the paper.

                      
import json, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT   = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "archive/results_paper/results_tables"

                                                                                
DATA = {
    "ver2": {
        "nnUNet-3D":        [0.6077, 0.6139, 0.6253, 0.5113, 0.5875],
        "CST-2.5D (ours)":  [0.6133, 0.5547, 0.5309, 0.5058, 0.5094],
        "SwinUNet-2.5D":    [0.5633, 0.5392, 0.5502, 0.5203, 0.4868],
        "UNet-2.5D":        [0.5363, 0.5301, 0.5460, 0.4934, 0.5004],
        "TransUNet-2.5D":   [0.5427, 0.4581, 0.4849, 0.4470, 0.4593],
    },
    "ver1": {
        "nnUNet-3D":        [0.5331, 0.5471, 0.5279, 0.4663, 0.4987],
        "CST-2.5D (ours)":  [0.5178, 0.5315, 0.4839, 0.4912, 0.4571],
        "SwinUNet-2.5D":    [0.4365, 0.4797, 0.4339, 0.4281, 0.4123],
        "UNet-2.5D":        [0.4093, 0.4099, 0.4306, 0.4141, 0.4030],
        "TransUNet-2.5D":   [0.3146, 0.3891, 0.3625, 0.3018, 0.2651],
    },
}

MODEL_ORDER = [
    "nnUNet-3D",
    "CST-2.5D (ours)",
    "SwinUNet-2.5D",
    "UNet-2.5D",
    "TransUNet-2.5D",
]

                                                                               
csv_rows = []
tex_lines = []

tex_lines += [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Per-fold mean Dice (mean over validation patients within each fold) "
    r"and five-fold mean\,$\pm$\,std across folds. "
    r"Std is computed across the five fold-level means, "
    r"reflecting sensitivity to patient-group variation. "
    r"Best result per column in \textbf{bold}.}",
    r"\label{tab:perfold_dice}",
    r"\setlength{\tabcolsep}{5pt}",
    r"\begin{tabular}{llccccc|cc}",
    r"\toprule",
    r"\textbf{Dataset} & \textbf{Model} & \textbf{Fold\,0} & \textbf{Fold\,1} "
    r"& \textbf{Fold\,2} & \textbf{Fold\,3} & \textbf{Fold\,4} "
    r"& \textbf{Mean} & \textbf{Std} \\",
    r"\midrule",
]

for ds_label, ds_key in [("Ver2 (Med.)", "ver2"), ("Ver1 (ABD+Med.)", "ver1")]:
    ds_data = DATA[ds_key]
                          
    fold_cols = np.array([ds_data[m] for m in MODEL_ORDER])
    best_fold = fold_cols.argmax(axis=0)               
    means = fold_cols.mean(axis=1)
    best_mean = means.argmax()
    stds  = fold_cols.std(axis=1, ddof=1)
    best_std  = stds.argmin()

    first = True
    for mi, model in enumerate(MODEL_ORDER):
        folds = ds_data[model]
        mean  = np.mean(folds)
        std   = np.std(folds, ddof=1)
        ds_col = ds_label if first else ""
        first = False

        fold_strs = []
        for fi, v in enumerate(folds):
            s = f"{v:.4f}"
            if mi == best_fold[fi]:
                s = r"\textbf{" + s + r"}"
            fold_strs.append(s)

        mean_str = f"{mean:.4f}"
        if mi == best_mean:
            mean_str = r"\textbf{" + mean_str + r"}"
        std_str = f"{std:.4f}"

        tex_lines.append(
            f"  {ds_col} & {model} & " +
            " & ".join(fold_strs) +
            f" & {mean_str} & {std_str} \\\\"
        )
        csv_rows.append({
            "dataset": ds_key, "model": model,
            "fold_0": folds[0], "fold_1": folds[1], "fold_2": folds[2],
            "fold_3": folds[3], "fold_4": folds[4],
            "mean": round(mean, 4), "std": round(std, 4),
        })

    tex_lines.append(r"\midrule")

tex_lines[-1] = r"\bottomrule"                                         
tex_lines += [
    r"\end{tabular}",
    r"\end{table*}",
]

tex_path = OUTDIR / "table_perfold_dice.tex"
tex_path.write_text("\n".join(tex_lines))
print(f"LaTeX → {tex_path}")

csv_path = OUTDIR / "table_perfold_dice.csv"
pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
print(f"CSV   → {csv_path}")


                                                                                
COLORS = {
    "nnUNet-3D":       "#2196F3",         
    "CST-2.5D (ours)": "#F44336",        
    "SwinUNet-2.5D":   "#9C27B0",           
    "UNet-2.5D":       "#4CAF50",          
    "TransUNet-2.5D":  "#FF9800",           
}
HATCHES = {
    "nnUNet-3D":       "",
    "CST-2.5D (ours)": "//",
    "SwinUNet-2.5D":   "xx",
    "UNet-2.5D":       "..",
    "TransUNet-2.5D":  "--",
}

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
fig.suptitle("5-Fold Cross-Validation Dice  (mean ± std across folds)",
             fontsize=13, fontweight="bold", y=1.02)

ds_titles = {"ver2": "Ver2 — Mediastinal Only (206 patients)",
             "ver1": "Ver1 — Multi-Region (296 patients)"}

for ax, (ds_key, ds_title) in zip(axes, ds_titles.items()):
    ds_data = DATA[ds_key]
    n = len(MODEL_ORDER)
    x = np.arange(n)
    w = 0.55

    means = [np.mean(ds_data[m]) for m in MODEL_ORDER]
    stds  = [np.std(ds_data[m], ddof=1) for m in MODEL_ORDER]

    for i, (model, mean, std) in enumerate(zip(MODEL_ORDER, means, stds)):
        bar = ax.bar(x[i], mean, width=w,
                     color=COLORS[model], hatch=HATCHES[model],
                     edgecolor="white", linewidth=0.8,
                     alpha=0.88, label=model)
        ax.errorbar(x[i], mean, yerr=std,
                    fmt="none", color="#222", capsize=5, capthick=1.5,
                    elinewidth=1.5, zorder=5)
        ax.text(x[i], mean + std + 0.008, f"{mean:.3f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                color="#111")

                          
    for i, model in enumerate(MODEL_ORDER):
        for fv in ds_data[model]:
            ax.scatter(x[i], fv, color="#333", s=18, zorder=6, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" (ours)", "\n(ours)") for m in MODEL_ORDER],
                       fontsize=8.5)
    ax.set_ylabel("Mean Dice (fold-level)", fontsize=10)
    ax.set_title(ds_title, fontsize=10, fontweight="bold", pad=8)
    ax.set_ylim(0.0, max(means) + max(stds) + 0.09)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

               
handles = [plt.Rectangle((0,0),1,1, color=COLORS[m], hatch=HATCHES[m],
                          alpha=0.88, edgecolor="white") for m in MODEL_ORDER]
fig.legend(handles, MODEL_ORDER,
           loc="lower center", ncol=5, fontsize=9,
           bbox_to_anchor=(0.5, -0.08),
           frameon=True, edgecolor="#ccc")

plt.tight_layout()
fig_path = OUTDIR / "fig_fold_barplot.png"
fig.savefig(str(fig_path), dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Plot  → {fig_path}")
