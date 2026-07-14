# Preprocessing step 1: run TotalSegmentator on every raw CT to get per-organ masks.



import argparse
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

CLASSES_NEEDED = [
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
    "heart", "aorta", "pulmonary_artery",
    "superior_vena_cava", "inferior_vena_cava",
    "trachea", "esophagus",
]


# Gather all raw CT paths. ver1 additionally includes the abdominal ABD_LYMPH_*
# patients; ver2 is mediastinal only (MED_LYMPH_* + case_*).
def collect_patients(root: Path, include_abd: bool = False):
    patients = []

    med_dir = root / "data/raw/nifti/CT Lymph Nodes"
    for d in sorted(med_dir.iterdir()):
        is_med = d.name.startswith("MED_LYMPH_")
        is_abd = d.name.startswith("ABD_LYMPH_") and include_abd
        if is_med or is_abd:
            ct = d / "CT.nii.gz"
            if ct.exists():
                patients.append((d.name, str(ct)))
                  
    case_dir = root / "data/raw/nifti/Mediastinal-Lymph-Node-SEG"
    for d in sorted(case_dir.iterdir()):
        if d.name.startswith("case_"):
            ct = d / "CT.nii.gz"
            if ct.exists():
                patients.append((d.name, str(ct)))
    return patients


# Run TotalSegmentator on one patient.
def run_one(args):
    patient_id, ct_path, out_base, gpu_id = args
    out_dir = Path(out_base) / patient_id / "totalseg"
    sentinel = out_dir / "aorta.nii.gz"
    if sentinel.exists():
        return {"patient_id": patient_id, "status": "skipped"}

    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["TQDM_DISABLE"] = "1"                                                 
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable, "-c",
        (
            "import os; os.environ['TQDM_DISABLE']='1'; "
            "from totalsegmentator.python_api import totalsegmentator; "
            f"totalsegmentator('{ct_path}', '{out_dir}', "
            "task='total', fast=True, device='gpu:0', quiet=True)"
        ),
    ]
    try:
        result = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=900
        )
        if result.returncode != 0:
            return {"patient_id": patient_id, "status": "error", "msg": result.stderr[-500:]}
        return {"patient_id": patient_id, "status": "ok"}
    except subprocess.TimeoutExpired:
        return {"patient_id": patient_id, "status": "timeout"}
    except Exception as e:
        return {"patient_id": patient_id, "status": "error", "msg": str(e)}


# Pre-download model weights once before parallel workers start.
def _ensure_weights_downloaded(gpu_id: int):
    import tempfile, shutil
    import numpy as np
    import SimpleITK as sitk

    weights_marker = Path.home() / ".totalsegmentator/nnunet/results"
                                                                       
    if weights_marker.exists() and any(weights_marker.iterdir()):
        print("TotalSegmentator weights already present — skipping pre-download.")
        return

    print("Pre-downloading TotalSegmentator weights (one-time, single GPU) …")
    tmpdir = tempfile.mkdtemp()
    try:
                                                                          
        ct_arr = np.zeros((32, 32, 32), dtype=np.int16)
        img = sitk.GetImageFromArray(ct_arr)
        img.SetSpacing((1.5, 1.5, 1.5))
        dummy_ct = os.path.join(tmpdir, "dummy_ct.nii.gz")
        sitk.WriteImage(img, dummy_ct)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["TQDM_DISABLE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            sys.executable, "-c",
            (
                "import os; os.environ['TQDM_DISABLE']='1'; "
                "from totalsegmentator.python_api import totalsegmentator; "
                f"totalsegmentator('{dummy_ct}', '{tmpdir}/out', "
                "task='total', fast=True, device='gpu:0', quiet=True)"
            ),
        ]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            print("Weights downloaded successfully.")
        else:
                                                                                       
                                                   
            if weights_marker.exists() and any(weights_marker.iterdir()):
                print("Weights downloaded (non-zero exit on dummy CT is expected).")
            else:
                print(f"WARNING: weight pre-download may have failed:\n{result.stderr[-300:]}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# Run step 1 over all patients.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ver2", "ver1"], default="ver2",
                        help="ver2 = mediastinal (MED+case); ver1 = full body (adds ABD_LYMPH)")
    parser.add_argument("--output-dir", default=None,
                        help="Default: data/processed/<dataset>_new")
    parser.add_argument("--gpu-ids", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patient", default=None, help="Run single patient")
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"data/processed/{args.dataset}_new"

    try:
        import totalsegmentator              
    except ImportError:
        print("ERROR: TotalSegmentator not installed. Run: pip install TotalSegmentator")
        sys.exit(1)

    gpu_ids = [int(g) for g in args.gpu_ids.split(",")]
    patients = collect_patients(_ROOT, include_abd=(args.dataset == "ver1"))
    print(f"[{args.dataset}] Found {len(patients)} patients -> {args.output_dir}")

                                                                                      
    _ensure_weights_downloaded(gpu_ids[0])

    if args.patient:
        patients = [(pid, ct) for pid, ct in patients if pid == args.patient]
        if not patients:
            print(f"Patient {args.patient} not found"); sys.exit(1)

    out_base = str(_ROOT / args.output_dir)
    jobs = [
        (pid, ct, out_base, gpu_ids[i % len(gpu_ids)])
        for i, (pid, ct) in enumerate(patients)
    ]

    log_path = Path(out_base) / "totalseg_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    import time
    done, skipped, errors = 0, 0, 0
    t0 = time.time()
    with Pool(processes=args.workers) as pool, open(log_path, "a") as logf:
        for res in pool.imap_unordered(run_one, jobs):
            status = res["status"]
            total_done = done + skipped + errors
            elapsed = time.time() - t0
            eta = (elapsed / max(1, total_done)) * (len(jobs) - total_done)

            if status == "ok":
                done += 1
                print(f"[{total_done+1:4d}/{len(jobs)}] OK       {res['patient_id']}"
                      f"  elapsed={elapsed/60:.1f}m  ETA={eta/60:.1f}m", flush=True)
            elif status == "skipped":
                skipped += 1
                print(f"[{total_done+1:4d}/{len(jobs)}] SKIPPED  {res['patient_id']}", flush=True)
            else:
                errors += 1
                msg = res.get("msg", status)[:120].replace("\n", " ")
                print(f"[{total_done+1:4d}/{len(jobs)}] FAIL     {res['patient_id']}  {msg}",
                      flush=True)

            logf.write(json.dumps(res) + "\n")
            logf.flush()

    print(f"\nDone: {done} ok, {skipped} skipped, {errors} errors. Log: {log_path}")


if __name__ == "__main__":
    main()
