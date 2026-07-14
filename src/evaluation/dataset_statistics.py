# Compute dataset statistics (patient/node counts, HU, sizes) and the paper tables/figures.


import os
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage, stats
from scipy.ndimage import label as cc_label

warnings.filterwarnings("ignore")

                                                                                
VER1_DIR = Path("data/processed/ver1_new")
VER2_DIR = Path("data/processed/ver2_new")
OUT_DIR  = Path("archive/results_paper/data_statistics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

                                                                                
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
})

                                                  
C = {
    "ver1":      "#1f77b4",
    "Ver1":      "#1f77b4",
    "ver2":      "#ff7f0e",
    "Ver2":      "#ff7f0e",
    "ABD_LYMPH": "#2ca02c",
    "MED_LYMPH": "#9467bd",
    "case":      "#d62728",
}



# Map a patient_id to its source label.
def dataset_label(pid: str) -> str:
    if pid.startswith("ABD"):  return "ABD_LYMPH"
    if pid.startswith("MED"):  return "MED_LYMPH"
    return "case"


# Voxel volume from spacing.
def voxel_vol_mm3(spacing_xyz):
    return float(spacing_xyz[0]) * float(spacing_xyz[1]) * float(spacing_xyz[2])


# Per-node size stats from a seg mask.
def analyse_connected_components(seg: np.ndarray, vx_mm3: float):
    labeled, n = cc_label(seg)
    nodes = []
    for idx in range(1, n + 1):
        mask = labeled == idx
        coords = np.argwhere(mask)
        if coords.shape[0] == 0:
            continue
        vol = int(mask.sum()) * vx_mm3
        z_ext = (coords[:, 0].max() - coords[:, 0].min() + 1) * 1.5
        y_ext = (coords[:, 1].max() - coords[:, 1].min() + 1) * 0.5
        x_ext = (coords[:, 2].max() - coords[:, 2].min() + 1) * 0.5
        dims = sorted([z_ext, y_ext, x_ext])
        short_ax, long_ax = dims[0], dims[2]
        if short_ax < 5.0:   cat = "Small (<5mm)"
        elif short_ax <= 10: cat = "Medium (5-10mm)"
        else:                 cat = "Large (>10mm)"
        nodes.append(dict(volume_mm3=vol, short_axis_mm=short_ax,
                          long_axis_mm=long_ax, size_cat=cat))
    return nodes


# Gather patient records for a dataset version.
def collect_patients(data_dir: Path, ver_tag: str):
    records = []
    for pid in sorted(os.listdir(data_dir)):
        meta_p = data_dir / pid / "metadata_v2.json"
        ct_p   = data_dir / pid / "ct_voi_corridor.npy"
        seg_p  = data_dir / pid / "seg_voi_corridor.npy"
        if not (meta_p.exists() and ct_p.exists() and seg_p.exists()):
            continue
        meta = json.load(open(meta_p))
        if meta.get("tier", 0) != 1:
            continue
        records.append(dict(
            patient_id = pid,
            ver        = ver_tag,
            source     = dataset_label(pid),
            meta       = meta,
            ct_path    = ct_p,
            seg_path   = seg_p,
        ))
    return records


# Per-patient stats for one record.
def analyse_patient(rec: dict) -> dict:
    meta   = rec["meta"]
    sp     = meta["spacing"]
    vx_mm3 = voxel_vol_mm3(sp)

    ct  = np.load(rec["ct_path"],  mmap_mode="r")
    seg = np.load(rec["seg_path"], mmap_mode="r").astype(np.uint8)
    Z   = seg.shape[0]

    nodes      = analyse_connected_components(seg, vx_mm3)
    fg         = int(seg.sum())
    bg         = seg.size - fg
    pos_slices = int((seg.reshape(Z, -1).sum(axis=1) > 0).sum())

    fg_mask = seg.astype(bool)
    hu_fg   = ct[fg_mask].astype(np.float32)
    bg_all  = ct[~fg_mask].astype(np.float32)
    rng     = np.random.default_rng(0)
    n_samp  = min(len(bg_all), max(len(hu_fg) * 3, 50_000))
    hu_bg   = rng.choice(bg_all, size=n_samp, replace=False) if len(bg_all) > n_samp else bg_all

    return dict(
        patient_id      = rec["patient_id"],
        ver             = rec["ver"],
        source          = rec["source"],
        n_slices        = Z,
        pos_slices      = pos_slices,
        neg_slices      = Z - pos_slices,
        pos_ratio       = pos_slices / Z,
        n_nodes         = len(nodes),
        fg_voxels       = fg,
        bg_voxels       = bg,
        imbalance_ratio = bg / max(fg, 1),
        hu_fg_mean      = float(hu_fg.mean()) if len(hu_fg) else float("nan"),
        hu_fg_std       = float(hu_fg.std())  if len(hu_fg) else float("nan"),
        hu_fg_min       = float(hu_fg.min())  if len(hu_fg) else float("nan"),
        hu_fg_max       = float(hu_fg.max())  if len(hu_fg) else float("nan"),
        hu_bg_mean      = float(hu_bg.mean()),
        hu_bg_std       = float(hu_bg.std()),
        _nodes          = nodes,
        _hu_fg          = hu_fg,
        _hu_bg          = hu_bg,
    )



# Save the current figure.
def savefig(name: str):
    path = OUT_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved: {path.name}")


# Print summary stats of a series.
def print_stats(label, series):
    s = series.dropna()
    print(f"  {label:35s}  mean={s.mean():.2f}  median={s.median():.2f}  "
          f"std={s.std():.2f}  min={s.min():.2f}  max={s.max():.2f}")


                       

# Stats + figures for one dataset version.
def report_version(df: pd.DataFrame, ndf: pd.DataFrame,
                   hu_fg: np.ndarray, hu_bg: np.ndarray,
                   ver: str, prefix: str):
    print(f"\n{'='*65}")
    print(f"  {ver.upper()}  ({len(df)} patients, {len(ndf)} lymph nodes)")
    print(f"{'='*65}")

    sources = sorted(df["source"].unique())

                                                                               
    print("\n[1] Lymph node count per patient")
    print_stats(f"{ver} overall", df["n_nodes"])
    for src in sources:
        print_stats(src, df[df["source"] == src]["n_nodes"])

    ncols = len(sources) + 1
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4), sharey=False)
    for ax, (tag, sub, col) in zip(axes, [
        (f"{ver} (all)", df, C[ver]),
        *[(src, df[df["source"] == src], C[src]) for src in sources],
    ]):
        ax.hist(sub["n_nodes"], bins=20, color=col, alpha=0.8, edgecolor="white")
        ax.set_title(f"{tag}  (n={len(sub)})")
        ax.set_xlabel("Lymph nodes / patient")
        ax.set_ylabel("Count")
        mu = sub["n_nodes"].mean()
        ax.axvline(mu, color="red", linestyle="--", linewidth=1.5,
                   label=f"mean={mu:.1f}")
        ax.legend()
    plt.suptitle(f"{ver} — LN Count Distribution", fontsize=13, y=1.02)
    savefig(f"{prefix}_1_ln_count.png")

                                                                                
    print("\n[2] Lymph node size (short-axis, mm)")
    print_stats(f"{ver} overall", ndf["short_axis_mm"])
    for src in sources:
        print_stats(src, ndf[ndf["source"] == src]["short_axis_mm"])

    cats = ["Small (<5mm)", "Medium (5-10mm)", "Large (>10mm)"]
    print(f"\n  Size categories:")
    for tag, sub in [(f"{ver} all", ndf)] +\
                    [(src, ndf[ndf["source"] == src]) for src in sources]:
        total = len(sub)
        counts = [(sub["size_cat"] == c).sum() for c in cats]
        cat_str = "  |  ".join(f"{c}: {n} ({100*n/total:.0f}%)"
                               for c, n in zip(cats, counts))
        print(f"  {tag:20s}  {cat_str}")

                          
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 60, 50)
    ax.hist(ndf["short_axis_mm"], bins=bins, color=C[ver],
            alpha=0.8, edgecolor="white", label=f"{ver} (all)")
    if len(sources) > 1:
        for src in sources:
            sub = ndf[ndf["source"] == src]
            ax.hist(sub["short_axis_mm"], bins=bins, alpha=0.5,
                    color=C[src], edgecolor="white", label=src, histtype="step",
                    linewidth=1.8)
    ax.set_xlabel("Short-axis diameter (mm)")
    ax.set_ylabel("Count")
    ax.set_title(f"{ver} — Lymph Node Short-Axis Diameter")
    ax.legend()
    savefig(f"{prefix}_2a_size_histogram.png")

                
    ncols_pie = len(sources) + 1
    fig, axes = plt.subplots(1, ncols_pie, figsize=(5 * ncols_pie, 5))
    if ncols_pie == 1:
        axes = [axes]
    pie_colors = ["#4dac26", "#f1a340", "#d01c8b"]
    for ax, (tag, sub) in zip(axes, [(f"{ver} all", ndf)] +
                                     [(src, ndf[ndf["source"] == src]) for src in sources]):
        counts = [(sub["size_cat"] == c).sum() for c in cats]
        ax.pie(counts, labels=[c.replace(" ", "\n") for c in cats],
               autopct="%1.1f%%", colors=pie_colors,
               startangle=140, textprops={"fontsize": 10})
        ax.set_title(f"{tag}  (n={len(sub)})")
    plt.suptitle(f"{ver} — Size Categories (Short-Axis)", fontsize=13)
    savefig(f"{prefix}_2b_size_pie.png")

                                                                                
    print("\n[3] Class imbalance (BG:FG voxel ratio)")
    print_stats(f"{ver} overall", df["imbalance_ratio"])
    for src in sources:
        print_stats(src, df[df["source"] == src]["imbalance_ratio"])

    fig, ax = plt.subplots(figsize=(4 + 2 * len(sources), 4))
    keys = [f"{ver} all"] + sources
    vals = [df["imbalance_ratio"].values] +\
           [df[df["source"] == src]["imbalance_ratio"].values for src in sources]
    cols = [C[ver]] + [C[src] for src in sources]
    bp = ax.boxplot(vals, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2))
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col); patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(keys) + 1))
    ax.set_xticklabels(keys, rotation=15)
    ax.set_ylabel("BG:FG voxel ratio")
    ax.set_title(f"{ver} — Class Imbalance")
    savefig(f"{prefix}_3_imbalance.png")

                                                                                
    print("\n[4] Slice statistics")
    print_stats(f"{ver} n_slices", df["n_slices"])
    print_stats(f"{ver} pos_ratio", df["pos_ratio"])
    for src in sources:
        s = df[df["source"] == src]
        print_stats(f"{src} n_slices", s["n_slices"])
        print_stats(f"{src} pos_ratio", s["pos_ratio"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col_name, xlabel, title in [
        (axes[0], "n_slices",  "Slices per volume",   "Volume Depth"),
        (axes[1], "pos_ratio", "Positive slice ratio", "Positive Slice Ratio"),
    ]:
        ax.hist(df[col_name], bins=25, color=C[ver], alpha=0.7,
                label=f"{ver} all", density=True)
        for src in sources:
            ax.hist(df[df["source"] == src][col_name], bins=25,
                    color=C[src], alpha=0.55, label=src, density=True,
                    histtype="step", linewidth=1.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(f"{ver} — {title}")
        ax.legend()
    savefig(f"{prefix}_4_slice_stats.png")

                                                                                
    print("\n[5] HU intensity statistics")
    print(f"  FG: mean={hu_fg.mean():.1f}  std={hu_fg.std():.1f}  "
          f"min={hu_fg.min():.1f}  max={hu_fg.max():.1f}")
    print(f"  BG: mean={hu_bg.mean():.1f}  std={hu_bg.std():.1f}")

    rng = np.random.default_rng(42)
    n_plot = 200_000
    fg_plot = rng.choice(hu_fg, size=min(n_plot, len(hu_fg)), replace=False)
    bg_plot = rng.choice(hu_bg, size=min(n_plot, len(hu_bg)), replace=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(-300, 500, 130)
    ax.hist(bg_plot, bins=bins, alpha=0.55, color="#7570b3",
            density=True, label="Background")
    ax.hist(fg_plot, bins=bins, alpha=0.75, color="#d95f02",
            density=True, label="Lymph node (FG)")
    ax.set_xlabel("HU value")
    ax.set_ylabel("Density")
    ax.set_title(f"{ver} — HU: Foreground vs Background")
    ax.legend()
    ax.set_xlim(-300, 500)
    savefig(f"{prefix}_5_hu_distribution.png")


                          

# Cross-version comparison.
def compare_versions(df1, ndf1, df2, ndf2):
    print(f"\n{'='*65}")
    print("  VER1 vs VER2 — Side-by-side comparison")
    print(f"{'='*65}")

    metrics = [
        ("n_nodes",        "Lymph nodes / patient"),
        ("n_slices",       "Slices / volume"),
        ("pos_ratio",      "Positive slice ratio"),
        ("imbalance_ratio","BG:FG voxel ratio"),
        ("hu_fg_mean",     "FG mean HU"),
        ("hu_fg_std",      "FG std HU"),
        ("hu_bg_mean",     "BG mean HU"),
    ]

    print(f"\n  {'Metric':30s}  {'Ver1 (mean±std)':22s}  {'Ver2 (mean±std)':22s}  p-value")
    print(f"  {'-'*90}")
    for col, label in metrics:
        a, b = df1[col].dropna(), df2[col].dropna()
        stat, pval = stats.mannwhitneyu(a, b, alternative="two-sided")
        sig = "***" if pval < 0.001 else ("**" if pval < 0.01 else
              ("*" if pval < 0.05 else "n.s."))
        print(f"  {label:30s}  {a.mean():.2f} ± {a.std():.2f}         "
              f"{b.mean():.2f} ± {b.std():.2f}         {pval:.4f} {sig}")

                           
    sa1, sa2 = ndf1["short_axis_mm"], ndf2["short_axis_mm"]
    stat, pval = stats.mannwhitneyu(sa1, sa2, alternative="two-sided")
    sig = "***" if pval < 0.001 else "n.s."
    print(f"  {'Short-axis diameter (mm)':30s}  {sa1.mean():.2f} ± {sa1.std():.2f}         "
          f"{sa2.mean():.2f} ± {sa2.std():.2f}         {pval:.4f} {sig}")

                           
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    pairs = [
        ("n_nodes",        "Lymph nodes / patient",      df1, df2),
        ("pos_ratio",      "Positive slice ratio",        df1, df2),
        ("imbalance_ratio","BG:FG voxel ratio",           df1, df2),
        ("short_axis_mm",  "Short-axis diameter (mm)",    ndf1, ndf2),
    ]
    for ax, (col, ylabel, d1, d2) in zip(axes, pairs):
        bp = ax.boxplot([d1[col].dropna(), d2[col].dropna()],
                        patch_artist=True,
                        medianprops=dict(color="black", linewidth=2))
        for patch, col_c in zip(bp["boxes"], [C["ver1"], C["ver2"]]):
            patch.set_facecolor(col_c); patch.set_alpha(0.7)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Ver1\n(ABD+MED)", "Ver2\n(MED only)"])
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
    plt.suptitle("Ver1 vs Ver2 — Key Statistics Comparison", fontsize=13, y=1.02)
    savefig("comparison_ver1_vs_ver2.png")


             

# Emit the LaTeX summary table.
def make_latex_table(df1, ndf1, df2, ndf2):
    def fmt(v, d=1):
        return f"{v:.{d}f}"

    def cell(series, d=1):
        s = series.dropna()
        return f"${fmt(s.mean(), d)} \\pm {fmt(s.std(), d)}$"

    def size_row(ndf, tag):
        cats = ["Small (<5mm)", "Medium (5-10mm)", "Large (>10mm)"]
        total = len(ndf)
        parts = []
        for c in cats:
            n = int((ndf["size_cat"] == c).sum())
            parts.append(f"{n} ({100*n/total:.0f}\\%)")
        return f"{tag} & " + " & ".join(parts) + " \\\\"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Dataset Statistics: Ver1 (ABD+MED) vs Ver2 (MED only)}",
        r"\label{tab:dataset_stats}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Statistic} & \textbf{Ver1 All} & \textbf{Ver1 ABD\_LYMPH} & \textbf{Ver1 MED\_LYMPH} & \textbf{Ver2 (MED only)} \\",
        r"\midrule",
    ]

    v1_abd  = df1[df1["source"] == "ABD_LYMPH"]
    v1_med  = df1[df1["source"] == "MED_LYMPH"]

    lines.append(f"Patients & {len(df1)} & {len(v1_abd)} & {len(v1_med)} & {len(df2)} \\\\")
    lines.append(f"Slices / volume & {cell(df1['n_slices'],0)} & {cell(v1_abd['n_slices'],0)} & {cell(v1_med['n_slices'],0)} & {cell(df2['n_slices'],0)} \\\\")
                                                                                            
    off_per_abd = f"{OFFICIAL_ABD/len(v1_abd):.1f}"
    off_per_med = f"{OFFICIAL_MED/len(v1_med):.1f}"
    off_per_v1  = f"{(OFFICIAL_ABD+OFFICIAL_MED)/(len(v1_abd)+len(v1_med)):.1f}"
    lines.append(
        f"LN / patient (MED+ABD, official) & {off_per_v1} & {off_per_abd} & {off_per_med} & {off_per_med} (MED) \\\\"
    )
    lines.append(
        f"LN / patient (corridor-effective) & {cell(df1['n_nodes'])} & {cell(v1_abd['n_nodes'])} & {cell(v1_med['n_nodes'])} & {cell(df2['n_nodes'])} \\\\"
    )
    lines.append(f"Positive slice ratio & {cell(df1['pos_ratio'],3)} & {cell(v1_abd['pos_ratio'],3)} & {cell(v1_med['pos_ratio'],3)} & {cell(df2['pos_ratio'],3)} \\\\")
    lines.append(f"BG:FG voxel ratio & {cell(df1['imbalance_ratio'],0)} & {cell(v1_abd['imbalance_ratio'],0)} & {cell(v1_med['imbalance_ratio'],0)} & {cell(df2['imbalance_ratio'],0)} \\\\")
    lines.append(f"FG mean HU & {cell(df1['hu_fg_mean'])} & {cell(v1_abd['hu_fg_mean'])} & {cell(v1_med['hu_fg_mean'])} & {cell(df2['hu_fg_mean'])} \\\\")
    lines.append(f"BG mean HU & {cell(df1['hu_bg_mean'])} & {cell(v1_abd['hu_bg_mean'])} & {cell(v1_med['hu_bg_mean'])} & {cell(df2['hu_bg_mean'])} \\\\")
    lines.append(r"\midrule")

                                                                                          
    OFFICIAL_MED = 388
    OFFICIAL_ABD = 595
    official_v1  = OFFICIAL_MED + OFFICIAL_ABD        
                                                                            
    ndf1_abd = ndf1[ndf1["source"] == "ABD_LYMPH"]
    ndf1_med = ndf1[ndf1["source"] == "MED_LYMPH"]
    ndf2_med = ndf2[ndf2["source"] == "MED_LYMPH"]
    ndf2_cas = ndf2[ndf2["source"] == "case"]

                                                                                   
    official_v2_med  = OFFICIAL_MED
    effective_v1     = len(ndf1)                               
    effective_v1_abd = len(ndf1_abd)
    effective_v1_med = len(ndf1_med)
    effective_v2     = len(ndf2)

    lines.append(
        f"Total LN (official)$^{{\\dagger}}$ & {official_v1} (MED+ABD) & {OFFICIAL_ABD} & {OFFICIAL_MED} & {official_v2_med} (MED only) \\\\"
    )
    lines.append(
        f"Total LN (corridor-effective) & {effective_v1} & {effective_v1_abd} & {effective_v1_med} & {effective_v2} \\\\"
    )
    lines.append(f"Short-axis mean (mm) & {cell(ndf1['short_axis_mm'])} & {cell(ndf1_abd['short_axis_mm'])} & {cell(ndf1_med['short_axis_mm'])} & {cell(ndf2['short_axis_mm'])} \\\\")
    lines.append(size_row(ndf1,     "Small/Medium/Large — Ver1 all"))
    lines.append(size_row(ndf1_abd, "\\quad ABD\\_LYMPH"))
    lines.append(size_row(ndf1_med, "\\quad MED\\_LYMPH"))
    lines.append(size_row(ndf2,     "Size S/M/L — Ver2"))
    lines.append(
        r"\multicolumn{5}{l}{\footnotesize $^\dagger$ Official counts from Roth et al. (TCIA CT Lymph Nodes)."
        r" Corridor-effective counts are lower due to VOI Z-bound cropping and 1.5\,mm axial resampling.} \\"
    )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]

    latex = "\n".join(lines)
    path = OUT_DIR / "summary_table.tex"
    with open(path, "w") as f:
        f.write(latex)
    print(f"\nSaved LaTeX table: {path}")
    print("\n" + "=" * 65)
    print("LaTeX table:")
    print("=" * 65)
    print(latex)



# Collect + analyse one version.
def run_version(data_dir: Path, ver_tag: str):
    print(f"\nCollecting {ver_tag} patients from {data_dir} …")
    records = collect_patients(data_dir, ver_tag)
    sources = sorted(set(r["source"] for r in records))
    print(f"  Total T1: {len(records)}  |  sources: "
          + "  ".join(f"{s}={sum(1 for r in records if r['source']==s)}" for s in sources))

    print(f"Analysing {ver_tag} patients …")
    rows, all_hu_fg, all_hu_bg, all_nodes = [], [], [], []
    for i, rec in enumerate(records, 1):
        if i % 30 == 0:
            print(f"  {i}/{len(records)} …")
        row = analyse_patient(rec)
        all_hu_fg.append(row.pop("_hu_fg"))
        all_hu_bg.append(row.pop("_hu_bg"))
        nodes = row.pop("_nodes")
        for nd in nodes:
            nd["patient_id"] = rec["patient_id"]
            nd["source"]     = rec["source"]
            nd["ver"]        = ver_tag
        all_nodes.extend(nodes)
        rows.append(row)

    df  = pd.DataFrame(rows)
    ndf = pd.DataFrame(all_nodes)
    hu_fg = np.concatenate(all_hu_fg)
    hu_bg = np.concatenate(all_hu_bg)

    prefix = ver_tag.lower().replace(" ", "_")
    report_version(df, ndf, hu_fg, hu_bg, ver=ver_tag, prefix=prefix)

    return df, ndf, hu_fg, hu_bg


# Run statistics for ver1 and ver2.
def main():
                                     
    df1, ndf1, hu_fg1, hu_bg1 = run_version(VER1_DIR, "Ver1")
    df2, ndf2, hu_fg2, hu_bg2 = run_version(VER2_DIR, "Ver2")

                              
    compare_versions(df1, ndf1, df2, ndf2)

                 
    make_latex_table(df1, ndf1, df2, ndf2)

          
    df_all  = pd.concat([df1, df2], ignore_index=True)
    ndf_all = pd.concat([ndf1, ndf2], ignore_index=True)
    df_all.to_csv(OUT_DIR / "per_patient_statistics.csv", index=False)
    ndf_all.to_csv(OUT_DIR / "per_node_statistics.csv", index=False)
    print(f"\nSaved CSVs to {OUT_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
