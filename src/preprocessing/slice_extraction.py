import numpy as np
from skimage.measure import label, regionprops
from .core import smart_center_crop, apply_window_for_dataset, resize_image, resize_mask

def find_all_positive_slices(seg_volume, num_slices, min_area):
    positive_slices = []
    slices_with_ln = np.where(seg_volume.any(axis=(1,2)))[0]
    half_range = num_slices // 2

    for z in slices_with_ln:
        if z >= half_range and z < seg_volume.shape[0] - half_range:
            slice_mask = seg_volume[z]
            regions = regionprops(label(slice_mask))
            total_area = sum(region.area for region in regions)

            if total_area >= min_area:
                positive_slices.append({
                    'slice': int(z),
                    'area': float(total_area),
                    'num_regions': len(regions)
                })

    return positive_slices

def get_consecutive_slices_with_cropping(ct_volume, seg_volume, center_slice, num_slices, crop_size, body_threshold=-200):
    half_range = num_slices // 2

    ct_slices = []
    seg_slices = []
    crop_boxes = []

    center_ct = ct_volume[center_slice]
    center_seg = seg_volume[center_slice]
    _, _, center_crop_box = smart_center_crop(center_ct, center_seg, crop_size, body_threshold=body_threshold)

    x1, y1, x2, y2 = center_crop_box

    for i in range(center_slice - half_range, center_slice + half_range + 1):
        slice_idx = max(0, min(i, ct_volume.shape[0] - 1))

        ct_slice = ct_volume[slice_idx][y1:y2, x1:x2]
        seg_slice = seg_volume[slice_idx][y1:y2, x1:x2]

        ct_slices.append(ct_slice)
        seg_slices.append(seg_slice)
        crop_boxes.append((x1, y1, x2, y2))

    return ct_slices, seg_slices, crop_boxes

def extract_2_5d_sample(ct_volume, seg_volume, center_slice, dataset_name, window_settings, num_slices, crop_size, target_size, body_threshold=-200):
    ct_slices, seg_slices, crop_boxes = get_consecutive_slices_with_cropping(
        ct_volume, seg_volume, center_slice, num_slices, crop_size, body_threshold=body_threshold
    )

    ct_slices_windowed = [apply_window_for_dataset(slice_img, dataset_name, window_settings) for slice_img in ct_slices]

    ct_slices_resized = []
    for slice_img in ct_slices_windowed:
        resized = resize_image(slice_img, target_size)
        ct_slices_resized.append(resized)

    center_seg = seg_slices[len(seg_slices) // 2]
    seg_resized = resize_mask(center_seg, target_size)

    ct_multichannel = np.stack(ct_slices_resized, axis=2)
    seg_mask = (seg_resized > 0).astype(np.uint8)

    return {
        'ct_image': ct_multichannel,
        'seg_mask': seg_mask,
        'center_slice': center_slice,
        'crop_boxes': crop_boxes
    }