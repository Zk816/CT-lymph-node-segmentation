import os
import numpy as np
import cv2
import SimpleITK as sitk

def find_body_center(ct_slice, threshold=-200):
    body_mask = ct_slice > threshold

    if not np.any(body_mask):
        return ct_slice.shape[1] // 2, ct_slice.shape[0] // 2

    coords = np.where(body_mask)
    center_y = int(np.mean(coords[0]))
    center_x = int(np.mean(coords[1]))

    return center_x, center_y

def smart_center_crop(ct_slice, seg_slice, crop_size, body_threshold=-200):
    h, w = ct_slice.shape

    center_x, center_y = find_body_center(ct_slice, threshold=body_threshold)

    half_crop = crop_size // 2

    x1 = max(0, center_x - half_crop)
    x2 = min(w, center_x + half_crop)
    y1 = max(0, center_y - half_crop)
    y2 = min(h, center_y + half_crop)

    if x2 - x1 < crop_size:
        if x1 == 0:
            x2 = min(w, crop_size)
        else:
            x1 = max(0, w - crop_size)

    if y2 - y1 < crop_size:
        if y1 == 0:
            y2 = min(h, crop_size)
        else:
            y1 = max(0, h - crop_size)

    ct_cropped = ct_slice[y1:y2, x1:x2]
    seg_cropped = seg_slice[y1:y2, x1:x2] if seg_slice is not None else None

    return ct_cropped, seg_cropped, (x1, y1, x2, y2)

def apply_window(arr, wl, ww):
    mn, mx = wl - ww/2, wl + ww/2
    arr = np.clip(arr, mn, mx)
    return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)

def apply_window_for_dataset(arr, dataset_name, window_settings):
    settings = window_settings.get(dataset_name, {'wl': 40, 'ww': 400})
    return apply_window(arr, wl=settings['wl'], ww=settings['ww'])

def resize_image(image, target_size):
    return cv2.resize(image, (target_size, target_size))

def resize_mask(mask, target_size):
    return cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

def load_case(case_dir):
    ct_candidates = ["CT.nii.gz", "ct.nii.gz"]
    seg_candidates = ["SEG.nii.gz", "seg.nii.gz", "Seg_from_SEG_aligned.nii.gz"]

    ct_path = next((os.path.join(case_dir, f) for f in ct_candidates
                   if os.path.exists(os.path.join(case_dir, f))), None)
    seg_path = next((os.path.join(case_dir, f) for f in seg_candidates
                    if os.path.exists(os.path.join(case_dir, f))), None)

    if ct_path is None or seg_path is None:
        raise FileNotFoundError(f"Missing CT/SEG in {case_dir}")

    ct = sitk.GetArrayFromImage(sitk.ReadImage(ct_path))
    seg = sitk.GetArrayFromImage(sitk.ReadImage(seg_path))
    return ct, seg