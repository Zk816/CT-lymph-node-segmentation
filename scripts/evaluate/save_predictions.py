#!/usr/bin/env python3
"""
Save 2D and 3D predictions for all models (ver1 + ver2).
Picks 3 best + 2 worst patients per model based on existing patient_metrics.csv.
Uses the same 3D rendering as the API server (src/inference/visualization.py).

Usage:
    python3 scripts/save_predictions.py
    python3 scripts/save_predictions.py --model cst --version ver2
    python3 scripts/save_predictions.py --model unet transunet --version ver1 ver2
"""

import os
import sys
import csv
import json
import yaml
import argparse
import cv2
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.segmentation.cst import CSTUNet
from models.segmentation.unet import UNet
from models.segmentation.unetplusplus import UNetPlusPlus
from models.segmentation.transunet import TransUNet
from models.segmentation.swin_unet import SwinUNET
from inference.visualization import generate_3d_visualization_png, generate_mesh_obj

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BASE_PATH = str(Path(__file__).parent.parent)

CONFIG_MAP = {
    "unet": "configs/training/segmentation/unet.yaml",
    "unetplusplus": "configs/training/segmentation/unetplusplus.yaml",
    "transunet": "configs/training/segmentation/transunet.yaml",
    "swin_unet": "configs/training/segmentation/swin_unet.yaml",
    "cst": "configs/training/segmentation/cst.yaml",
}

ALL_MODELS = list(CONFIG_MAP.keys())
ALL_VERSIONS = ["ver1", "ver2"]


def load_model(model_name, config, device):
    if model_name == "cst":
        model = CSTUNet(
            num_slices=config["model"].get("num_slices", 3),
            base_channels=config["model"].get("base_channels", 32),
            hidden_dim=config["model"].get("hidden_dim", 96),
            transformer_layers=config["model"].get("transformer_layers", 2),
            num_heads=config["model"].get("num_heads", 4),
        )
    elif model_name == "unet":
        model = UNet(encoder_name=config["model"].get("encoder_name", "resnet50"),
                     encoder_weights=None, in_channels=config["model"].get("in_channels", 3),
                     classes=config["model"].get("classes", 1))
    elif model_name == "unetplusplus":
        model = UNetPlusPlus(encoder_name=config["model"].get("encoder_name", "resnet34"),
                             encoder_weights=None, in_channels=config["model"].get("in_channels", 3),
                             classes=config["model"].get("classes", 1))
    elif model_name == "transunet":
        model = TransUNet(img_size=config["model"].get("img_size", 224),
                          in_channels=config["model"].get("in_chans", config["model"].get("in_channels", 3)),
                          num_classes=config["model"].get("num_classes", 1),
                          pretrained_resnet=False, pretrained_vit=False)
    elif model_name == "swin_unet":
        model = SwinUNET(encoder_name=config["model"].get("encoder_name", "tu-swin_tiny_patch4_window7_224"),
                         encoder_weights=None, in_channels=config["model"].get("in_channels", 3),
                         classes=config["model"].get("classes", 1))
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model.to(device)


def load_weights(model, weights_path, device):
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model_keys = list(model.state_dict().keys())
    ckpt_keys = list(state_dict.keys())
    if model_keys and ckpt_keys:
        if model_keys[0].startswith("model.") and not ckpt_keys[0].startswith("model."):
            state_dict = {"model." + k: v for k, v in state_dict.items()}
        elif not model_keys[0].startswith("model.") and ckpt_keys[0].startswith("model."):
            state_dict = {k.replace("model.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model


def select_patients(results_dir, exp_name, n_good=3, n_bad=2):
    """Pick patients from existing patient_metrics.csv: top N good + bottom N bad by dice."""
    csv_path = os.path.join(results_dir, exp_name, "patient_metrics.csv")
    if not os.path.exists(csv_path):
        return []
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["dice"]))
    bad = rows[:n_bad]
    good = rows[-n_good:]
    selected = []
    for r in bad:
        selected.append({"patient_id": r["patient_id"], "dice": float(r["dice"]), "label": "failed"})
    for r in good:
        selected.append({"patient_id": r["patient_id"], "dice": float(r["dice"]), "label": "success"})
    return selected


def process_model(model_name, version, results_dir, base_path, device):
    exp_name = f"{model_name}_{version}"
    print(f"\n{'='*60}")
    print(f"  {exp_name}")
    print(f"{'='*60}")

    # select patients (3 good + 2 bad)
    selected = select_patients(results_dir, exp_name)
    if not selected:
        print(f"  [SKIP] No patient_metrics.csv found for {exp_name}")
        return
    print(f"  Selected patients:")
    for s in selected:
        print(f"    {s['label']:>7s} | dice={s['dice']:.4f} | {s['patient_id']}")

    # load config
    config_path = os.path.join(base_path, CONFIG_MAP[model_name])
    with open(config_path) as f:
        config = yaml.safe_load(f)[version]
    if "augmentation" not in config:
        config["augmentation"] = {"image_size": 224}
    image_size = config.get("augmentation", {}).get("image_size", 224)
    threshold = config.get("evaluation", {}).get("threshold", 0.5)

    # load model
    weights_path = os.path.join(base_path, f"experiments/{exp_name}/weights/best_model.pth")
    if not os.path.exists(weights_path):
        print(f"  [SKIP] Weights not found: {weights_path}")
        return
    model = load_model(model_name, config, device)
    model = load_weights(model, weights_path, device)
    print(f"  Loaded: {weights_path}")

    # load test annotations grouped by patient
    with open(config["paths"]["test_annotations"]) as f:
        test_annotations = json.load(f)
    patient_anns = defaultdict(list)
    for ann in test_annotations:
        pid = ann.get("patient_id", "")
        if not pid:
            pid = Path(ann["image_path"]).parent.parent.name
        cat = ann.get("category", "")
        full_pid = f"{cat}_{pid}" if cat else pid
        patient_anns[full_pid].append(ann)

    # output dirs
    pred_2d_dir = os.path.join(results_dir, exp_name, "predictions", "2d")
    pred_3d_dir = os.path.join(results_dir, exp_name, "predictions", "3d")
    os.makedirs(pred_2d_dir, exist_ok=True)
    os.makedirs(pred_3d_dir, exist_ok=True)

    with torch.no_grad():
        for info in selected:
            pid = info["patient_id"]
            anns = patient_anns.get(pid, [])
            if not anns:
                print(f"    {pid}: no annotations found, skipping")
                continue

            safe_pid = pid.replace("/", "_")
            patient_2d_dir = os.path.join(pred_2d_dir, f"{info['label']}_{safe_pid}")
            os.makedirs(patient_2d_dir, exist_ok=True)

            sorted_anns = sorted(anns, key=lambda a: a["image_path"])
            pred_slices = []
            gt_slices = []

            print(f"    {info['label']:>7s} | {pid} | {len(sorted_anns)} slices | dice={info['dice']:.4f}")

            for ann in sorted_anns:
                img_path = ann["image_path"]
                mask_path = ann["mask_path"]
                if not os.path.exists(img_path) or not os.path.exists(mask_path):
                    continue

                img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
                mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if img_bgr is None or mask_gray is None:
                    continue

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                resized_img = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
                resized_mask = cv2.resize(mask_gray, (image_size, image_size), interpolation=cv2.INTER_NEAREST)

                img_float = resized_img.astype(np.float32) / 255.0
                norm_img = (img_float - MEAN) / STD
                tensor_img = torch.from_numpy(norm_img.transpose(2, 0, 1)).float()

                output = model(tensor_img.unsqueeze(0).to(device))
                logits = output[0] if isinstance(output, tuple) else output
                pred_prob = torch.sigmoid(logits).cpu().numpy()[0, 0]
                pred_bin = (pred_prob > threshold).astype(np.uint8)

                # store for 3D
                pred_slices.append(pred_prob)
                gt_bin = (resized_mask > 127).astype(np.uint8) if resized_mask.max() > 1 else resized_mask
                gt_slices.append(gt_bin.astype(np.float32))

                # --- 2D: side-by-side Original | GT (green) | Pred (red) ---
                display = resized_img.copy()

                gt_overlay = display.copy()
                gt_m = gt_bin > 0
                gt_overlay[gt_m] = (gt_overlay[gt_m] * 0.5 +
                                    np.array([0, 255, 0], dtype=np.float64) * 0.5).astype(np.uint8)

                pred_overlay = display.copy()
                pred_m = pred_bin > 0
                pred_overlay[pred_m] = (pred_overlay[pred_m] * 0.5 +
                                        np.array([255, 0, 0], dtype=np.float64) * 0.5).astype(np.uint8)

                combined = np.hstack([display, gt_overlay, pred_overlay])
                cv2.putText(combined, "Original", (5, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(combined, "GT (green)", (image_size + 5, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.putText(combined, "Pred (red)", (image_size * 2 + 5, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

                combined_bgr = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
                slice_name = Path(img_path).stem
                cv2.imwrite(os.path.join(patient_2d_dir, f"{slice_name}.png"), combined_bgr)

            # --- 3D: use API server's rendering (visualization.py) ---
            if pred_slices:
                pred_volume = np.stack(pred_slices, axis=0)  # (D, H, W)
                gt_volume = np.stack(gt_slices, axis=0)

                # prediction 3D PNG
                pred_png = os.path.join(pred_3d_dir, f"{info['label']}_{safe_pid}_pred.png")
                generate_3d_visualization_png(pred_volume, threshold=threshold, output_path=pred_png)

                # ground truth 3D PNG
                gt_png = os.path.join(pred_3d_dir, f"{info['label']}_{safe_pid}_gt.png")
                generate_3d_visualization_png(gt_volume, threshold=0.5, output_path=gt_png)

                # prediction 3D mesh (OBJ + STL)
                obj_path = os.path.join(pred_3d_dir, f"{info['label']}_{safe_pid}_pred.obj")
                generate_mesh_obj(pred_volume, threshold=threshold, output_path=obj_path)

                print(f"      3D saved: {info['label']}_{safe_pid} (png + obj + stl)")

    # free GPU
    del model
    torch.cuda.empty_cache()
    print(f"  Done: {exp_name}")


def main():
    parser = argparse.ArgumentParser(description="Save 2D + 3D predictions (good & bad cases)")
    parser.add_argument("--model", type=str, nargs="+", default=["all"],
                        help="Model name(s), or 'all' for every model")
    parser.add_argument("--version", type=str, nargs="+", default=["ver1", "ver2"],
                        help="Dataset version(s)")
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(BASE_PATH, "outputs/final_results"))
    parser.add_argument("--base-path", type=str, default=BASE_PATH)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    models = ALL_MODELS if "all" in args.model else args.model
    versions = args.version

    print(f"Models: {models}")
    print(f"Versions: {versions}")

    for model_name in models:
        for version in versions:
            try:
                process_model(model_name, version, args.output_dir, args.base_path, device)
            except Exception as e:
                print(f"  [ERROR] {model_name}_{version}: {e}")
                import traceback
                traceback.print_exc()
                torch.cuda.empty_cache()

    print(f"\nAll predictions saved to: {args.output_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
