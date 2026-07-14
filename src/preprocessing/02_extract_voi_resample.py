# Preprocessing step 2: extract the mediastinal VOI and resample to 1.5x0.5x0.5 mm.


import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

_ROOT = Path(__file__).resolve().parents[2]


# Read the committed T1 case_* manifest.
def _load_t1_case_ids() -> set:
    manifest = _ROOT / "configs/splits/t1_case_patients.txt"
    if not manifest.exists():
        return set()
    return {
        line.strip() for line in manifest.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


_T1_CASE_IDS = _load_t1_case_ids()

RAW_CT_MAP = {}                    

TARGET_SPACING = (0.5, 0.5, 1.5)                                          

LUNG_CLASSES = [
    "lung_upper_lobe_left", "lung_lower_lobe_left",
    "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right",
]
PRIOR_CLASSES = [
    "heart", "aorta", "pulmonary_artery",
    "superior_vena_cava", "inferior_vena_cava",
    "trachea", "esophagus",
]
ALL_CLASSES = LUNG_CLASSES + PRIOR_CLASSES


# Per-dataset VOI z-extent: ver2 = mediastinum (lung-lobe span); ver1 = full body
# (lungs + aorta + IVC, so the thoraco-abdominal corridor is covered).
VOI_BBOX_CLASSES = {
    "ver2": LUNG_CLASSES,
    "ver1": LUNG_CLASSES + ["aorta", "inferior_vena_cava"],
}


# Map patient_id -> raw CT/seg paths. ver1 additionally includes the abdominal
# ABD_LYMPH_* patients; ver2 is mediastinal only (MED_LYMPH_* + case_*).
def collect_raw_cts(root: Path, include_abd: bool = False):
    m = {}
    med_dir = root / "data/raw/nifti/CT Lymph Nodes"
    for d in sorted(med_dir.iterdir()):
        is_med = d.name.startswith("MED_LYMPH_")
        is_abd = d.name.startswith("ABD_LYMPH_") and include_abd
        if is_med or is_abd:
            ct = d / "CT.nii.gz"
            seg = d / "Seg_from_SEG_aligned.nii.gz"
            if ct.exists() and seg.exists():
                m[d.name] = {"ct": str(ct), "seg": str(seg), "binarize": True}
    case_dir = root / "data/raw/nifti/Mediastinal-Lymph-Node-SEG"
    for d in sorted(case_dir.iterdir()):
        if d.name.startswith("case_"):
            ct = d / "CT.nii.gz"
            seg = d / "SEG.nii.gz"
            if ct.exists() and seg.exists():
                m[d.name] = {"ct": str(ct), "seg": str(seg), "binarize": False}
    return m


# Resample a SimpleITK image to a target spacing.
def resample_sitk(img: sitk.Image, new_spacing, interp) -> sitk.Image:
    old_sp = img.GetSpacing()
    old_sz = img.GetSize()
    new_sz = [int(round(old_sz[i] * old_sp[i] / new_spacing[i])) for i in range(3)]
    rf = sitk.ResampleImageFilter()
    rf.SetOutputSpacing(new_spacing)
    rf.SetSize(new_sz)
    rf.SetInterpolator(interp)
    rf.SetOutputDirection(img.GetDirection())
    rf.SetOutputOrigin(img.GetOrigin())
    return rf.Execute(img)


# Tight bounding box of a nonzero mask.
def bbox3d(mask: np.ndarray):
    nz = np.nonzero(mask)
    if len(nz[0]) == 0:
        return None
    return (nz[0].min(), nz[0].max()+1,
            nz[1].min(), nz[1].max()+1,
            nz[2].min(), nz[2].max()+1)


# Extract+resample one patient; write ct_voi/seg_voi/prior_classes/metadata.
def process_one(args):
    patient_id, raw_info, out_base, expand_inplane_mm, expand_axial_mm, voi_classes = args

    out_dir = Path(out_base) / patient_id
    sentinel = out_dir / "ct_voi.npy"
    if sentinel.exists():
        return {"patient_id": patient_id, "status": "skipped"}

    totalseg_dir = out_dir / "totalseg"
    if not (totalseg_dir / "aorta.nii.gz").exists():
        return {"patient_id": patient_id, "status": "missing_totalseg"}

    try:
                     
        ct_img = sitk.ReadImage(raw_info["ct"])
        ct_arr = sitk.GetArrayFromImage(ct_img).astype(np.float32)             
        sp = ct_img.GetSpacing()                 

                  
        seg_img = sitk.ReadImage(raw_info["seg"])
        seg_arr = sitk.GetArrayFromImage(seg_img)
        if raw_info["binarize"]:
            seg_arr = (seg_arr > 0).astype(np.uint8)
        else:
            seg_arr = (seg_arr > 0).astype(np.uint8)

                                                               
        lung_union = np.zeros(ct_arr.shape, dtype=np.uint8)
        for cls in voi_classes:
            f = totalseg_dir / f"{cls}.nii.gz"
            if f.exists():
                arr = sitk.GetArrayFromImage(sitk.ReadImage(str(f)))
                lung_union = np.maximum(lung_union, (arr > 0).astype(np.uint8))

        bb = bbox3d(lung_union)
        if bb is None:
                                        
            bb = (0, ct_arr.shape[0], 0, ct_arr.shape[1], 0, ct_arr.shape[2])

        z0, z1, y0, y1, x0, x1 = bb
        Z, Y, X = ct_arr.shape

                                  
        pad_z = max(1, int(round(expand_axial_mm   / sp[2])))                                  
        pad_y = max(1, int(round(expand_inplane_mm / sp[1])))                
        pad_x = max(1, int(round(expand_inplane_mm / sp[0])))                

        z0 = max(0, z0 - pad_z);  z1 = min(Z, z1 + pad_z)
        y0 = max(0, y0 - pad_y);  y1 = min(Y, y1 + pad_y)
        x0 = max(0, x0 - pad_x);  x1 = min(X, x1 + pad_x)

                                     
        ct_voi  = ct_arr[z0:z1, y0:y1, x0:x1]
        seg_voi = seg_arr[z0:z1, y0:y1, x0:x1]

                                                                                   
        def np_to_sitk(arr, ref_img, z0, y0, x0, dtype=sitk.sitkFloat32):
            img = sitk.GetImageFromArray(arr.astype(np.float32 if dtype == sitk.sitkFloat32 else np.uint8))
            img.SetSpacing(ref_img.GetSpacing())
            img.SetDirection(ref_img.GetDirection())
                                                                   
            old_origin = ref_img.GetOrigin()
            old_sp = ref_img.GetSpacing()
            new_origin = (
                old_origin[0] + x0 * old_sp[0],
                old_origin[1] + y0 * old_sp[1],
                old_origin[2] + z0 * old_sp[2],
            )
            img.SetOrigin(new_origin)
            return img

        ct_sitk  = np_to_sitk(ct_voi,  ct_img,  z0, y0, x0, sitk.sitkFloat32)
        seg_sitk = np_to_sitk(seg_voi, ct_img,  z0, y0, x0, sitk.sitkUInt8)

                                    
        ct_r  = resample_sitk(ct_sitk,  TARGET_SPACING, sitk.sitkBSpline)
        seg_r = resample_sitk(seg_sitk, TARGET_SPACING, sitk.sitkNearestNeighbor)

        ct_voi_r  = sitk.GetArrayFromImage(ct_r).astype(np.float32)                 
        seg_voi_r = sitk.GetArrayFromImage(seg_r).astype(np.uint8)

                       
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "ct_voi.npy",  ct_voi_r)
        np.save(out_dir / "seg_voi.npy", seg_voi_r)

                                               
        prior_dir = out_dir / "prior_classes"
        prior_dir.mkdir(exist_ok=True)

        for cls in ALL_CLASSES:
            f = totalseg_dir / f"{cls}.nii.gz"
            if f.exists():
                cls_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(f)))
                cls_voi = cls_arr[z0:z1, y0:y1, x0:x1].astype(np.uint8)
                cls_sitk = np_to_sitk(cls_voi, ct_img, z0, y0, x0, sitk.sitkUInt8)
                cls_r = resample_sitk(cls_sitk, TARGET_SPACING, sitk.sitkNearestNeighbor)
                cls_arr_r = sitk.GetArrayFromImage(cls_r).astype(np.uint8)
                np.save(prior_dir / f"{cls}.npy", cls_arr_r)

                                                           
        positive_slices = [
            int(z) for z in range(seg_voi_r.shape[0]) if seg_voi_r[z].sum() > 0
        ]

                                                                              
        if patient_id.startswith(("MED_LYMPH", "ABD_LYMPH")):
            tier = 1
        else:
            tier = 1 if patient_id in _T1_CASE_IDS else 2

        metadata = {
            "patient_id": patient_id,
            "tier": tier,
            "spacing": list(TARGET_SPACING),             
            "voi_shape": list(ct_voi_r.shape),                 
            "voi_native_bounds": [int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)],
            "n_total_slices": int(ct_voi_r.shape[0]),
            "n_positive_slices": len(positive_slices),
            "positive_slices_voi": positive_slices,
        }
        with open(out_dir / "metadata_v2.json", "w") as f:
            json.dump(metadata, f, indent=2)

        return {"patient_id": patient_id, "status": "ok",
                "shape": ct_voi_r.shape, "n_pos": len(positive_slices)}

    except Exception as e:
        return {"patient_id": patient_id, "status": "error", "msg": str(e)}


# Run step 2 over all patients.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ver2", "ver1"], default="ver2",
                        help="ver2 = mediastinal (MED+case); ver1 = full body (adds ABD_LYMPH)")
    parser.add_argument("--output-dir", default=None,
                        help="Default: data/processed/<dataset>_new")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--patient", default=None)
    parser.add_argument("--expand-inplane-mm", type=float, default=20.0)
    parser.add_argument("--expand-axial-mm",   type=float, default=10.0)
    parser.add_argument("--force", action="store_true",
                        help="Reprocess even if ct_voi.npy already exists")
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = f"data/processed/{args.dataset}_new"
    voi_classes = VOI_BBOX_CLASSES[args.dataset]

    raw_map = collect_raw_cts(_ROOT, include_abd=(args.dataset == "ver1"))
    print(f"[{args.dataset}] Found {len(raw_map)} raw CTs -> {args.output_dir}")

    if args.force:
        import shutil
        out_base_path = _ROOT / args.output_dir
        removed = 0
        for pid in raw_map:
            sentinel = out_base_path / pid / "ct_voi.npy"
            if sentinel.exists():
                sentinel.unlink()
                removed += 1
        print(f"--force: removed {removed} ct_voi.npy sentinels")

    out_base = str(_ROOT / args.output_dir)
    jobs = [
        (pid, info, out_base, args.expand_inplane_mm, args.expand_axial_mm, voi_classes)
        for pid, info in raw_map.items()
        if args.patient is None or pid == args.patient
    ]
    print(f"Processing {len(jobs)} patients with {args.workers} workers")

    ok, skip, err = 0, 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_one, j): j[0] for j in jobs}
        for fut in as_completed(futures):
            res = fut.result()
            s = res["status"]
            if s == "ok":
                ok += 1
                if ok % 50 == 0:
                    print(f"  {ok} done …")
            elif s == "skipped":
                skip += 1
            else:
                err += 1
                print(f"  FAIL {res['patient_id']}: {res.get('msg', s)[:120]}")

    print(f"\nDone: {ok} ok, {skip} skipped, {err} errors")


if __name__ == "__main__":
    main()
