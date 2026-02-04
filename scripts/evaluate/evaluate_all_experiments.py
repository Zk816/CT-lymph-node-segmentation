#!/usr/bin/env python3
"""
Evaluate all models in experiments folder (excluding archive) using notebook logic.
Automatically discovers experiment folders and evaluates all available models.
"""

import os
import sys
import json
import yaml
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
from sklearn.metrics import precision_score, recall_score, f1_score

# Add src to path
PROJECT_ROOT = str(Path(__file__).parent.parent.parent)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

# Constants from notebook
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PIXEL_SPACING_MM = 1.0


def resize_and_normalize(image_rgb: np.ndarray, mask: np.ndarray, image_size: int):
    """Resize and normalize image and mask (from notebook)."""
    resized_img = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    resized_mask = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    img_float = resized_img.astype(np.float32) / 255.0
    norm_img = (img_float - MEAN) / STD
    tensor_img = torch.from_numpy(norm_img.transpose(2, 0, 1)).float()
    mask_float = resized_mask.astype(np.float32)
    if mask_float.max() > 1.0:
        mask_float /= 255.0
    tensor_mask = torch.from_numpy(mask_float)
    return tensor_img, tensor_mask


def calculate_metrics(pred: np.ndarray, target: np.ndarray, threshold: float):
    """Calculate binary segmentation metrics (from notebook)."""
    pred_binary = (pred > threshold).astype(np.uint8)
    target_binary = (target > 0.5).astype(np.uint8)

    smooth = 1e-6
    intersection = (pred_binary * target_binary).sum()
    pred_sum = pred_binary.sum()
    target_sum = target_binary.sum()
    union = pred_sum + target_sum - intersection

    dice = (2 * intersection + smooth) / (pred_sum + target_sum + smooth)
    iou = (intersection + smooth) / (union + smooth)

    pred_flat = pred_binary.flatten()
    target_flat = target_binary.flatten()

    if target_flat.sum() == 0 and pred_flat.sum() == 0:
        precision, recall, f1 = 1.0, 1.0, 1.0
    else:
        precision = precision_score(target_flat, pred_flat, zero_division=0)
        recall = recall_score(target_flat, pred_flat, zero_division=0)
        f1 = f1_score(target_flat, pred_flat, zero_division=0)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def compute_short_axis(mask: np.ndarray, pixel_spacing_mm: float = PIXEL_SPACING_MM):
    """Compute short axis of the largest contour in the mask (from notebook)."""
    if mask.ndim > 2:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask_bin = (mask > 0.5).astype(np.uint8)
    if mask_bin.max() == 0:
        return 0.0, 0.0
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0
    contour = max(contours, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    short_axis_px = float(min(w, h))
    return short_axis_px, short_axis_px * float(pixel_spacing_mm)


def categorize_short_axis(short_axis_mm: float):
    """Categorize short axis measurement into size bins."""
    if short_axis_mm < 10.0:
        return "<10 mm"
    if short_axis_mm < 15.0:
        return "10-15 mm"
    return "≥15 mm"


def load_model(model_name, config, device):
    """Load a model by name."""
    if model_name == 'unet':
        from models.segmentation.unet import UNet
        model = UNet(
            encoder_name=config["model"].get("encoder_name", "resnet50"),
            encoder_weights=None,
            in_channels=config["model"].get("in_channels", 3),
            classes=config["model"].get("classes", 1),
        )
    elif model_name == 'unetplusplus':
        from models.segmentation.unetplusplus import UNetPlusPlus
        model = UNetPlusPlus(
            encoder_name=config["model"].get("encoder_name", "resnet34"),
            encoder_weights=None,
            in_channels=config["model"].get("in_channels", 3),
            classes=config["model"].get("classes", 1),
        )
    elif model_name == 'transunet':
        from models.segmentation.transunet import TransUNet
        model = TransUNet(
            img_size=config["model"].get("img_size", 224),
            in_channels=config["model"].get("in_chans", config["model"].get("in_channels", 3)),
            num_classes=config["model"].get("num_classes", 1),
            pretrained_resnet=False,
            pretrained_vit=False,
        )
    elif model_name == 'swin_unet':
        from models.segmentation.swin_unet import SwinUNET
        model = SwinUNET(
            encoder_name=config["model"].get("encoder_name", "tu-swin_tiny_patch4_window7_224"),
            encoder_weights=None,
            in_channels=config["model"].get("in_channels", 3),
            classes=config["model"].get("classes", 1),
        )
    elif model_name == 'cst':
        from models.segmentation.cst import CSTUNet
        model = CSTUNet(
            num_slices=config["model"].get("num_slices", 3),
            base_channels=config["model"].get("base_channels", 32),
            hidden_dim=config["model"].get("hidden_dim", 96),
            transformer_layers=config["model"].get("transformer_layers", 2),
            num_heads=config["model"].get("num_heads", 4),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model.to(device)


def discover_experiments(experiments_dir):
    """Discover all experiment folders (excluding archive)."""
    experiments = []
    experiments_path = Path(experiments_dir)
    
    if not experiments_path.exists():
        print(f"[ERROR] Experiments directory not found: {experiments_dir}")
        return experiments
    
    for item in sorted(experiments_path.iterdir()):
        if item.is_dir() and item.name != 'archive':
            experiments.append(item.name)
    
    return experiments


def parse_experiment_name(exp_name):
    """
    Parse experiment name to extract model name and version.
    Expected formats: model_version or model_ver_details
    """
    # Common model prefixes
    model_prefixes = ['unet', 'unetplusplus', 'transunet', 'swin_unet', 'cst', 'swin', 'cst_unet']
    
    for prefix in sorted(model_prefixes, key=len, reverse=True):
        if exp_name.startswith(prefix):
            # Extract everything after the prefix
            remainder = exp_name[len(prefix):]
            # Remove leading underscores and try to get version
            remainder = remainder.lstrip('_')
            
            # Handle cases like "unet_ver1" vs "unetplusplus_ver1"
            if remainder and remainder[0].isdigit():
                # Version directly follows (e.g., "2" from "unet_2")
                version = 'ver' + remainder.split('_')[0]
            elif remainder.startswith('ver'):
                # Already has ver prefix
                version = remainder.split('_')[0]
            else:
                version = 'unknown'
            
            # Map prefix to canonical model name
            if prefix == 'cst_unet':
                model_name = 'cst'
            elif prefix == 'swin':
                model_name = 'swin_unet'
            else:
                model_name = prefix
            
            return model_name, version
    
    return None, None


def find_config_for_model(model_name, base_path):
    """Find config file for the given model."""
    config_map = {
        'unet': 'configs/training/segmentation/unet.yaml',
        'unetplusplus': 'configs/training/segmentation/unetplusplus.yaml',
        'transunet': 'configs/training/segmentation/transunet.yaml',
        'swin_unet': 'configs/training/segmentation/swin_unet.yaml',
        'cst': 'configs/training/segmentation/cst.yaml',
    }
    
    config_path = os.path.join(base_path, config_map.get(model_name, ''))
    
    if os.path.exists(config_path):
        return config_path
    
    return None


def evaluate_experiment(exp_name, base_path, device):
    """Evaluate a single experiment."""
    model_name, version = parse_experiment_name(exp_name)
    
    if model_name is None:
        print(f"  [SKIP] Could not parse model name from: {exp_name}")
        return None
    
    checkpoint_path = os.path.join(base_path, f"experiments/{exp_name}/weights/best_model.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"  [SKIP] Checkpoint not found: {checkpoint_path}")
        return None
    
    # Find and load config
    config_path = find_config_for_model(model_name, base_path)
    
    if config_path is None:
        print(f"  [SKIP] Config not found for model: {model_name}")
        return None
    
    try:
        with open(config_path, 'r') as f:
            training_configs = yaml.safe_load(f)
        
        if version not in training_configs:
            print(f"  [SKIP] Version '{version}' not found in config for model {model_name}")
            return None
        
        config = training_configs[version]
    except Exception as e:
        print(f"  [SKIP] Error loading config: {e}")
        return None
    
    if 'augmentation' not in config:
        config['augmentation'] = {'image_size': 224}
    
    # Load model
    try:
        model = load_model(model_name, config, device)
    except Exception as e:
        print(f"  [SKIP] Error loading model architecture: {e}")
        return None
    
    # Load checkpoint
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
        
        # Handle key prefix mismatch
        model_state = model.state_dict()
        model_keys = list(model_state.keys())
        ckpt_keys = list(state_dict.keys())
        
        if len(model_keys) > 0 and len(ckpt_keys) > 0:
            if model_keys[0].startswith("model.") and not ckpt_keys[0].startswith("model."):
                state_dict = {"model." + k: v for k, v in state_dict.items()}
            elif not model_keys[0].startswith("model.") and ckpt_keys[0].startswith("model."):
                state_dict = {k.replace("model.", "", 1): v for k, v in state_dict.items()}
        
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        print(f"  [SKIP] Error loading checkpoint: {e}")
        return None
    
    print(f"  Model loaded from: {checkpoint_path}")
    
    # Load test annotations
    try:
        test_annotations_path = config["paths"]["test_annotations"]
        with open(test_annotations_path) as f:
            test_annotations = json.load(f)
    except Exception as e:
        print(f"  [SKIP] Error loading test annotations: {e}")
        return None
    
    print(f"  Test samples: {len(test_annotations)}")
    
    # Evaluate
    slice_metrics = []
    patient_data = defaultdict(list)
    threshold = config.get("evaluation", {}).get("threshold", 0.5)
    image_size = config.get("augmentation", {}).get("image_size", 224)
    
    with torch.no_grad():
        for ann in tqdm(test_annotations, desc=f"Evaluating {exp_name}"):
            image_path = ann["image_path"]
            mask_path = ann["mask_path"]
            
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue
            
            image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            if image_bgr is None or mask is None:
                continue
            
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_tensor, mask_tensor = resize_and_normalize(image_rgb, mask, image_size)
            mask_np = mask_tensor.numpy()
            
            model_output = model(image_tensor.unsqueeze(0).to(device))
            
            if isinstance(model_output, tuple):
                logits = model_output[0]
            else:
                logits = model_output
            
            pred_prob = torch.sigmoid(logits).cpu().numpy()[0, 0]
            
            metrics = calculate_metrics(pred_prob, mask_np, threshold)
            metrics["image_path"] = image_path
            
            # Compute short axis from ground truth mask
            try:
                mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask_img is not None:
                    short_axis_px, short_axis_mm = compute_short_axis(mask_img)
                    size_bin = categorize_short_axis(short_axis_mm)
                    metrics["short_axis_px"] = short_axis_px
                    metrics["short_axis_mm"] = short_axis_mm
                    metrics["size_bin"] = size_bin
                else:
                    metrics["short_axis_px"] = 0.0
                    metrics["short_axis_mm"] = 0.0
                    metrics["size_bin"] = "Unknown"
            except Exception:
                metrics["short_axis_px"] = 0.0
                metrics["short_axis_mm"] = 0.0
                metrics["size_bin"] = "Unknown"
            
            slice_metrics.append(metrics)
            
            # Use patient_id from annotation
            patient_id = ann.get('patient_id', '')
            if not patient_id:
                patient_id = Path(image_path).parent.parent.name
            category = ann.get('category', '')
            full_patient_id = f"{category}_{patient_id}" if category else patient_id
            patient_data[full_patient_id].append(metrics)
    
    print(f"  Evaluated {len(slice_metrics)} slices from {len(patient_data)} patients")
    
    # Calculate overall metrics
    overall_slice = {
        "dice": np.mean([m["dice"] for m in slice_metrics]) if slice_metrics else 0.0,
        "iou": np.mean([m["iou"] for m in slice_metrics]) if slice_metrics else 0.0,
        "precision": np.mean([m["precision"] for m in slice_metrics]) if slice_metrics else 0.0,
        "recall": np.mean([m["recall"] for m in slice_metrics]) if slice_metrics else 0.0,
        "f1": np.mean([m["f1"] for m in slice_metrics]) if slice_metrics else 0.0,
    }
    
    # Patient-level metrics
    patient_metrics_list = []
    for patient_id, metrics_list in patient_data.items():
        patient_avg = {
            "patient_id": patient_id,
            "num_slices": len(metrics_list),
            "dice": np.mean([m["dice"] for m in metrics_list]),
            "iou": np.mean([m["iou"] for m in metrics_list]),
            "precision": np.mean([m["precision"] for m in metrics_list]),
            "recall": np.mean([m["recall"] for m in metrics_list]),
            "f1": np.mean([m["f1"] for m in metrics_list]),
        }
        patient_metrics_list.append(patient_avg)
    
    overall_patient = {
        "dice": np.mean([p["dice"] for p in patient_metrics_list]) if patient_metrics_list else 0.0,
        "iou": np.mean([p["iou"] for p in patient_metrics_list]) if patient_metrics_list else 0.0,
        "precision": np.mean([p["precision"] for p in patient_metrics_list]) if patient_metrics_list else 0.0,
        "recall": np.mean([p["recall"] for p in patient_metrics_list]) if patient_metrics_list else 0.0,
        "f1": np.mean([p["f1"] for p in patient_metrics_list]) if patient_metrics_list else 0.0,
    }
    
    # Size-stratified metrics (PATIENT-LEVEL)
    # Calculate average short axis for each patient
    patient_sizes = {}  # patient_id -> (avg_short_axis_mm, size_bin)
    for patient_id, metrics_list in patient_data.items():
        short_axes = [m.get("short_axis_mm", 0.0) for m in metrics_list]
        avg_short_axis = np.mean(short_axes) if short_axes else 0.0
        size_bin = categorize_short_axis(avg_short_axis)
        patient_sizes[patient_id] = (avg_short_axis, size_bin)
    
    # Group patients by size bin
    size_data = defaultdict(list)
    for i, patient_avg in enumerate(patient_metrics_list):
        patient_id = patient_avg["patient_id"]
        _, size_bin = patient_sizes[patient_id]
        size_data[size_bin].append(patient_avg)
    
    size_stratified = {}
    for size_bin in ["<10 mm", "10-15 mm", "≥15 mm"]:  # Maintain consistent ordering
        metrics_list = size_data.get(size_bin, [])
        if len(metrics_list) == 0:
            continue
        size_stratified[size_bin] = {
            "num_patients": len(metrics_list),
            "dice": np.mean([m["dice"] for m in metrics_list]),
            "dice_std": np.std([m["dice"] for m in metrics_list]),
            "iou": np.mean([m["iou"] for m in metrics_list]),
            "iou_std": np.std([m["iou"] for m in metrics_list]),
            "precision": np.mean([m["precision"] for m in metrics_list]),
            "precision_std": np.std([m["precision"] for m in metrics_list]),
            "recall": np.mean([m["recall"] for m in metrics_list]),
            "recall_std": np.std([m["recall"] for m in metrics_list]),
            "f1": np.mean([m["f1"] for m in metrics_list]),
            "f1_std": np.std([m["f1"] for m in metrics_list]),
        }
    
    return {
        "exp_name": exp_name,
        "model_name": model_name,
        "dataset_version": version,
        "overall_slice_level": overall_slice,
        "overall_patient_level": overall_patient,
        "size_stratified": size_stratified,
        "num_slices": len(slice_metrics),
        "num_patients": len(patient_data),
        "threshold": threshold,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate all experiments (excluding archive) using notebook logic')
    parser.add_argument('--output-dir', type=str,
                        default=os.path.join(PROJECT_ROOT, 'outputs/ver1'),
                        help='Output directory for results')
    parser.add_argument('--base-path', type=str,
                        default=PROJECT_ROOT,
                        help='Base path of the project')
    parser.add_argument('--experiments-dir', type=str,
                        help='Experiments directory (default: base_path/experiments)')
    args = parser.parse_args()
    
    if args.experiments_dir is None:
        args.experiments_dir = os.path.join(args.base_path, 'experiments')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"\n{'='*80}")
    print("EVALUATION ALL EXPERIMENTS (EXCLUDING ARCHIVE)")
    print(f"{'='*80}\n")
    
    # Discover experiments
    experiments = discover_experiments(args.experiments_dir)
    print(f"Found {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp}")
    print()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    all_results = {}
    summary_table = []
    
    for exp_name in experiments:
        print(f"\n{'='*60}")
        print(f"Evaluating: {exp_name}")
        print(f"{'='*60}")
        
        try:
            results = evaluate_experiment(exp_name, args.base_path, device)
            
            if results is None:
                continue
            
            all_results[exp_name] = results
            
            sl = results['overall_slice_level']
            pl = results['overall_patient_level']
            
            summary_table.append({
                'experiment': exp_name,
                'model': results['model_name'],
                'version': results['dataset_version'],
                'dice_slice': sl['dice'],
                'iou_slice': sl['iou'],
                'precision_slice': sl['precision'],
                'recall_slice': sl['recall'],
                'dice_patient': pl['dice'],
                'iou_patient': pl['iou'],
                'num_slices': results['num_slices'],
                'num_patients': results['num_patients'],
            })
            
            print(f"\n  Slice-Level:  Dice={sl['dice']:.4f}, IoU={sl['iou']:.4f}, Prec={sl['precision']:.4f}, Rec={sl['recall']:.4f}")
            print(f"  Patient-Level: Dice={pl['dice']:.4f}, IoU={pl['iou']:.4f}, Prec={pl['precision']:.4f}, Rec={pl['recall']:.4f}")
            
            # Save individual results
            exp_output_dir = os.path.join(args.output_dir, exp_name)
            os.makedirs(exp_output_dir, exist_ok=True)
            
            with open(os.path.join(exp_output_dir, "evaluation_results.json"), "w") as f:
                json.dump(results, f, indent=2)
        
        except Exception as e:
            print(f"  [ERROR] {e}")
            import traceback
            traceback.print_exc()
    
    # Save combined results
    with open(os.path.join(args.output_dir, "all_experiments_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary table
    if summary_table:
        print(f"\n\n{'='*150}")
        print("SUMMARY TABLE - ALL EXPERIMENTS")
        print(f"{'='*150}")
        print(f"{'Experiment':<40} {'Model':<15} {'Ver':<8} {'Dice(S)':>10} {'IoU(S)':>10} {'Prec(S)':>10} {'Rec(S)':>10} {'Dice(P)':>10} {'Slices':>10} {'Patients':>10}")
        print("-" * 150)
        for row in sorted(summary_table, key=lambda x: x['experiment']):
            print(f"{row['experiment']:<40} {row['model']:<15} {row['version']:<8} {row['dice_slice']:>10.4f} {row['iou_slice']:>10.4f} {row['precision_slice']:>10.4f} {row['recall_slice']:>10.4f} {row['dice_patient']:>10.4f} {row['num_slices']:>10} {row['num_patients']:>10}")
        
        # Save summary CSV
        import csv
        with open(os.path.join(args.output_dir, "summary.csv"), "w", newline='') as f:
            fieldnames = ['experiment', 'model', 'version', 'dice_slice', 'iou_slice', 'precision_slice', 'recall_slice', 'dice_patient', 'iou_patient', 'num_slices', 'num_patients']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_table)
        
        print(f"\nResults saved to: {args.output_dir}")
    else:
        print("\n[WARNING] No experiments were successfully evaluated.")


if __name__ == "__main__":
    main()
