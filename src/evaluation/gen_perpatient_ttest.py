# Paired per-patient t-test comparing CST to each baseline.

                      
import pickle, numpy as np, csv
from pathlib import Path
from scipy import stats

CACHE  = Path("archive/results_paper/results_tables/_cache2")
OUTDIR = Path("archive/results_paper/results_tables")

# Load per-patient Dice for one model.
def load_patient_scores(dataset, model):
    scores = {}
    for fold in range(5):
        f = CACHE / f"{dataset}_{model}_fold{fold}.pkl"
        if f.exists():
            for r in pickle.load(open(f, "rb")):
                scores[r["patient_id"]] = r["dice"]
    return scores

models = ["nnunet", "cst", "swinunet", "unet", "transunet"]
labels = {
    "nnunet":    "nnUNet-3D",
    "cst":       "CST-2.5D",
    "swinunet":  "SwinUNet-2.5D",
    "unet":      "UNet-2.5D",
    "transunet": "TransUNet-2.5D",
}

rows_csv = []

for dataset in ["ver2", "ver1"]:
    scores = {mk: load_patient_scores(dataset, mk) for mk in models}
    ref = "cst"
    for mk in ["nnunet", "swinunet", "unet", "transunet"]:
        common = sorted(set(scores[ref]) & set(scores[mk]))
        a = np.array([scores[ref][p] for p in common])
        b = np.array([scores[mk][p]  for p in common])
        diff  = (a - b).mean()
        t, p2 = stats.ttest_rel(a, b)
        se    = (a - b).std() / np.sqrt(len(common))
        ci_lo = diff - 1.96 * se
        ci_hi = diff + 1.96 * se
        stars = "***" if p2 < 0.001 else "**" if p2 < 0.01 else "*" if p2 < 0.05 else "ns"
        rows_csv.append([
            dataset.upper(), labels[ref], labels[mk], len(common),
            f"{diff:+.4f}", f"[{ci_lo:+.4f}, {ci_hi:+.4f}]",
            f"{t:.3f}", f"{p2:.4f}", stars,
        ])

     
hdr = ["Dataset", "Model A", "Model B", "N",
       "Delta", "95pct_CI", "t", "p", "sig"]
with open(OUTDIR / "table_perpatient_ttest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(hdr); w.writerows(rows_csv)

       
tex_rows = []
for r in rows_csv:
    sig_tex = (r"{$^{***}$}" if r[8] == "***" else
               r"{$^{**}$}"  if r[8] == "**"  else
               r"{$^{*}$}"   if r[8] == "*"   else "ns")
    tex_rows.append(
        f"  {r[0]} & {r[2]} & {r[3]} & "
        f"{r[4]} & {r[5]} & {r[7]} & {sig_tex} \\\\"
    )

tex = (
    "\\begin{tabular}{llrrrrl}\n"
    "\\hline\n"
    "Dataset & Comparison & N & $\\Delta$ Dice & 95\\% CI & $p$ & Sig. \\\\\n"
    "\\hline\n"
    + "\n".join(tex_rows)
    + "\n\\hline\n\\end{tabular}"
)
(OUTDIR / "table_perpatient_ttest.tex").write_text(tex)

       
print(f"{'Dataset':<8} {'vs':<16} {'N':>4}  {'Δ Dice':>8}  {'95% CI':>22}  {'p':>8}  sig")
print("-" * 80)
for r in rows_csv:
    print(f"{r[0]:<8} {r[2]:<16} {r[3]:>4}  {r[4]:>8}  {r[5]:>22}  {r[7]:>8}  {r[8]}")

print(f"\nSaved: table_perpatient_ttest.csv + .tex")
