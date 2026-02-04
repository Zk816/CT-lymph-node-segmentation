import os
import cv2
import json
import numpy as np
from .core import load_case
from .slice_extraction import find_all_positive_slices, extract_2_5d_sample

def process_dataset(config):
    datasets = config['datasets']
    output_dir = config['output_dir']
    preproc_config = config['preprocessing']
    window_settings = config['window_settings']

    target_size = preproc_config['target_size']
    num_slices = preproc_config['num_slices']
    crop_size = preproc_config['crop_size']
    min_area = preproc_config['min_area']
    body_threshold = preproc_config['body_threshold']
    negative_samples_per_patient = preproc_config['negative_samples_per_patient']
    negative_sample_stride = preproc_config['negative_sample_stride']

    print("Processing dataset with smart center cropping")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)
    all_annotations = []
    total_samples = 0

    for dataset_name, dataset_path in datasets.items():
        print(f"Processing dataset: {dataset_name}")

        if not os.path.isdir(dataset_path):
            print(f"Path not found: {dataset_path}")
            continue

        patients = [p for p in sorted(os.listdir(dataset_path))
                   if os.path.isdir(os.path.join(dataset_path, p))]

        print(f"Found {len(patients)} patients")

        for i, patient_name in enumerate(patients, 1):
            try:
                print(f"[{i}/{len(patients)}] Processing {patient_name}")

                ct, seg = load_case(os.path.join(dataset_path, patient_name))
                positive_slices = find_all_positive_slices(seg, num_slices, min_area)

                if not positive_slices:
                    print(f"  No valid slices found")
                    continue

                patient_samples = []
                for slice_info in positive_slices:
                    sample = extract_2_5d_sample(
                        ct, seg, slice_info['slice'], dataset_name,
                        window_settings, num_slices, crop_size, target_size,
                        body_threshold=body_threshold
                    )
                    sample['type'] = 'positive'
                    patient_samples.append(sample)

                negative_slices = []
                half_range = num_slices // 2
                for z in range(half_range, seg.shape[0] - half_range, negative_sample_stride):
                    if not np.any(seg[z]) and len(negative_slices) < negative_samples_per_patient:
                        neg_sample = extract_2_5d_sample(
                            ct, seg, z, dataset_name,
                            window_settings, num_slices, crop_size, target_size,
                            body_threshold=body_threshold
                        )
                        neg_sample['type'] = 'negative'
                        negative_slices.append(neg_sample)

                patient_samples.extend(negative_slices)

                patient_dir = os.path.join(output_dir, dataset_name, patient_name)
                os.makedirs(os.path.join(patient_dir, 'images'), exist_ok=True)
                os.makedirs(os.path.join(patient_dir, 'masks'), exist_ok=True)

                for j, sample in enumerate(patient_samples):
                    img_name = f"{patient_name}_{j:03d}.png"
                    mask_name = f"{patient_name}_{j:03d}_mask.png"

                    img_path = os.path.join(patient_dir, 'images', img_name)
                    mask_path = os.path.join(patient_dir, 'masks', mask_name)

                    cv2.imwrite(img_path, sample['ct_image'])
                    cv2.imwrite(mask_path, sample['seg_mask'] * 255)

                    all_annotations.append({
                        'image_path': img_path,
                        'mask_path': mask_path,
                        'image_filename': img_name,
                        'mask_filename': mask_name,
                        'dataset': dataset_name,
                        'patient': patient_name,
                        'sample_id': j,
                        'type': sample['type'],
                        'center_slice': int(sample['center_slice']),
                        'has_lymph_node': int(np.any(sample['seg_mask'] > 0))
                    })

                print(f"  Generated {len(patient_samples)} samples")
                total_samples += len(patient_samples)

            except Exception as e:
                print(f"  Error: {e}")

    annotations_file = os.path.join(output_dir, 'annotations.json')
    with open(annotations_file, 'w') as f:
        json.dump(all_annotations, f, indent=2)

    print(f"\nDataset processing complete")
    print(f"  Total samples: {total_samples}")
    print(f"  Annotations: {annotations_file}")

    return annotations_file