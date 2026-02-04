import os
import json
import cv2
import torch
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from pathlib import Path

class SegmentationEvaluator:
    def __init__(self, model, device, config, pixel_spacing_mm=1.0):
        self.model = model
        self.device = device
        self.config = config
        self.pixel_spacing_mm = pixel_spacing_mm
        self.model.eval()

    def calculate_metrics(self, pred_prob, mask, threshold=0.5):
        """Calculate segmentation metrics."""
        pred_binary = (pred_prob > threshold).astype(np.uint8)
        mask_binary = (mask > 0.5).astype(np.uint8)

        pred_flat = pred_binary.flatten()
        mask_flat = mask_binary.flatten()

        smooth = 1e-6
        intersection = (pred_flat * mask_flat).sum()
        pred_sum = pred_flat.sum()
        target_sum = mask_flat.sum()
        union = pred_sum + target_sum - intersection

        dice = (2 * intersection + smooth) / (pred_sum + target_sum + smooth)
        iou = (intersection + smooth) / (union + smooth)

        # Handle empty masks like notebook
        if target_sum == 0 and pred_sum == 0:
            precision, recall, f1 = 1.0, 1.0, 1.0
        else:
            from sklearn.metrics import precision_score, recall_score, f1_score
            precision = precision_score(mask_flat, pred_flat, zero_division=0)
            recall = recall_score(mask_flat, pred_flat, zero_division=0)
            f1 = f1_score(mask_flat, pred_flat, zero_division=0)

        return {
            'iou': float(iou),
            'dice': float(dice),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
        }

    def compute_short_axis(self, mask_img):
        """Compute short axis diameter from binary mask using minAreaRect."""
        if mask_img is None or mask_img.max() == 0:
            return 0.0, 0.0

        if mask_img.ndim > 2:
            mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)

        mask_binary = (mask_img > 0.5).astype(np.uint8)
        if mask_binary.max() == 0:
            return 0.0, 0.0

        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return 0.0, 0.0

        largest_contour = max(contours, key=cv2.contourArea)
        (_, _), (w, h), _ = cv2.minAreaRect(largest_contour)
        short_axis_px = float(min(w, h))
        short_axis_mm = short_axis_px * self.pixel_spacing_mm

        return short_axis_px, short_axis_mm

    def categorize_short_axis(self, short_axis_mm):
        """Categorize lesion by short axis size."""
        if short_axis_mm < 10.0:
            return "<10mm"
        elif short_axis_mm < 15.0:
            return "10-15mm"
        else:
            return">15mm"

    def extract_patient_id(self, file_path):
        """Extract patient ID from file path."""
        path = Path(file_path)
        # Get the patient directory name (e.g., ABD_LYMPH_002 or case_0001)
        patient_dir = path.parent.parent.name
        return patient_dir

    def evaluate(self, test_annotations, threshold=0.5):
        """
        Evaluate model on test set with comprehensive metrics.
        Returns slice-level, patient-level, and size-stratified metrics.
        """
        slice_metrics = []
        patient_data = defaultdict(list)
        size_stratified_data = defaultdict(list)

        print(f"Evaluating on {len(test_annotations)} samples...")
        print(f"Threshold: {threshold}, Pixel spacing: {self.pixel_spacing_mm}mm")

        with torch.no_grad():
            for ann in tqdm(test_annotations, desc="Evaluating"):
                image_path = ann["image_path"]
                mask_path = ann["mask_path"]

                if not os.path.exists(image_path) or not os.path.exists(mask_path):
                    continue

                # Load image and mask
                image = cv2.imread(image_path, cv2.IMREAD_COLOR)
                mask_gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

                if image is None or mask_gt is None:
                    continue

                # Get target image size from config
                image_size = self.config.get('augmentation', {}).get('image_size', 224)

                # Resize image and mask to match training size
                if image.shape[0] != image_size or image.shape[1] != image_size:
                    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
                    mask_gt = cv2.resize(mask_gt, (image_size, image_size), interpolation=cv2.INTER_NEAREST)

                # Prepare image for model
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image_tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1)).float() / 255.0
                image_tensor = (image_tensor - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / \
                               torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

                mask_float = mask_gt.astype(np.float32) / 255.0

                # Run inference - handle different model output types
                model_output = self.model(image_tensor.unsqueeze(0).to(self.device))

                # CST models return (logits, weights, diff_energy)
                # TransUNet and UNet return just logits
                if isinstance(model_output, tuple):
                    logits = model_output[0]
                else:
                    logits = model_output

                pred_prob = torch.sigmoid(logits).cpu().numpy()[0, 0]

                # Calculate metrics
                metrics = self.calculate_metrics(pred_prob, mask_float, threshold)

                # Compute short axis from ground truth mask
                short_axis_px, short_axis_mm = self.compute_short_axis(mask_gt)
                size_bin = self.categorize_short_axis(short_axis_mm)

                # Add size information to metrics
                metrics['short_axis_px'] = short_axis_px
                metrics['short_axis_mm'] = short_axis_mm
                metrics['size_bin'] = size_bin
                metrics['image_path'] = image_path
                metrics['category'] = ann.get('category', 'unknown')

                slice_metrics.append(metrics)

                # Extract patient ID from file path
                patient_id = self.extract_patient_id(image_path)
                metrics['patient_id'] = patient_id  # Add patient_id to metrics
                patient_data[patient_id].append(metrics)

                # Group by size bin
                size_stratified_data[size_bin].append(metrics)

        print(f"\nEvaluated {len(slice_metrics)} slices from {len(patient_data)} patients")
        print(f"Size distribution: {dict((k, len(v)) for k, v in size_stratified_data.items())}")

        # Calculate slice-level metrics (average across all slices)
        slice_level_metrics = {
            'dice': np.mean([m['dice'] for m in slice_metrics]),
            'iou': np.mean([m['iou'] for m in slice_metrics]),
            'precision': np.mean([m['precision'] for m in slice_metrics]),
            'recall': np.mean([m['recall'] for m in slice_metrics]),
            'f1': np.mean([m['f1'] for m in slice_metrics]),
            'num_slices': len(slice_metrics),
        }

        # Calculate patient-level metrics (average of per-patient averages)
        patient_metrics_list = []
        for patient_id, metrics_list in patient_data.items():
            patient_avg = {
                'patient_id': patient_id,
                'num_slices': len(metrics_list),
                'dice': np.mean([m['dice'] for m in metrics_list]),
                'iou': np.mean([m['iou'] for m in metrics_list]),
                'precision': np.mean([m['precision'] for m in metrics_list]),
                'recall': np.mean([m['recall'] for m in metrics_list]),
                'f1': np.mean([m['f1'] for m in metrics_list]),
                'avg_short_axis_mm': np.mean([m['short_axis_mm'] for m in metrics_list]),
            }
            patient_metrics_list.append(patient_avg)

        patient_level_metrics = {
            'dice': np.mean([p['dice'] for p in patient_metrics_list]),
            'iou': np.mean([p['iou'] for p in patient_metrics_list]),
            'precision': np.mean([p['precision'] for p in patient_metrics_list]),
            'recall': np.mean([p['recall'] for p in patient_metrics_list]),
            'f1': np.mean([p['f1'] for p in patient_metrics_list]),
            'num_patients': len(patient_metrics_list),
        }

        # Calculate size-stratified metrics
        size_stratified_metrics = {}
        for size_bin, metrics_list in size_stratified_data.items():
            if len(metrics_list) == 0:
                continue
            
            # Slice-level metrics for this size bin
            slice_metrics_size = {
                'dice': np.mean([m['dice'] for m in metrics_list]),
                'iou': np.mean([m['iou'] for m in metrics_list]),
                'precision': np.mean([m['precision'] for m in metrics_list]),
                'recall': np.mean([m['recall'] for m in metrics_list]),
                'f1': np.mean([m['f1'] for m in metrics_list]),
                'num_slices': len(metrics_list),
                'avg_short_axis_mm': np.mean([m['short_axis_mm'] for m in metrics_list]),
            }
            
            # Patient-level metrics for this size bin
            # Group slices by patient for this size category
            patient_size_data = defaultdict(list)
            for m in metrics_list:
                patient_id = m.get('patient_id')
                if patient_id:
                    patient_size_data[patient_id].append(m)
            
            patient_metrics_size = []
            for patient_id, patient_slices in patient_size_data.items():
                patient_metrics_size.append({
                    'dice': np.mean([s['dice'] for s in patient_slices]),
                    'iou': np.mean([s['iou'] for s in patient_slices]),
                    'precision': np.mean([s['precision'] for s in patient_slices]),
                    'recall': np.mean([s['recall'] for s in patient_slices]),
                    'f1': np.mean([s['f1'] for s in patient_slices]),
                })
            
            patient_metrics_level_size = {
                'dice': np.mean([p['dice'] for p in patient_metrics_size]),
                'iou': np.mean([p['iou'] for p in patient_metrics_size]),
                'precision': np.mean([p['precision'] for p in patient_metrics_size]),
                'recall': np.mean([p['recall'] for p in patient_metrics_size]),
                'f1': np.mean([p['f1'] for p in patient_metrics_size]),
                'num_patients': len(patient_metrics_size),
            }
            
            size_stratified_metrics[size_bin] = {
                'slice_level': slice_metrics_size,
                'patient_level': patient_metrics_level_size,
            }

        return {
            'slice_level': slice_level_metrics,
            'patient_level': patient_level_metrics,
            'size_stratified': size_stratified_metrics,
            'patient_metrics': patient_metrics_list,
            'slice_metrics': slice_metrics,
        }