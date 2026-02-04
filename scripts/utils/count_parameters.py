#!/usr/bin/env python3
"""
Count parameters for models from weight_check_results.json.
Supports both counting from model instantiation and from saved weights.
"""

import os
import sys
import json
import argparse
import torch
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

from models.segmentation.cst import CSTUNet
from models.segmentation.unet import UNet
from models.segmentation.transunet import TransUNet
from models.segmentation.swin_unet import SwinUNET
from models.segmentation.unetplusplus import UNetPlusPlus

EXPERIMENTS_ROOT = str(Path(__file__).parent.parent.parent / "experiments")

# Models from weight_check_results.json
MODELS = [
    # UNet++ (uses smp with resnet34 encoder)
    ("unetplusplus_ver1", "UNetPlusPlus", {"encoder_name": "resnet34", "in_channels": 3, "classes": 1}),
    ("unetplusplus_ver2", "UNetPlusPlus", {"encoder_name": "resnet34", "in_channels": 3, "classes": 1}),

    # TransUNet
    ("transunet_ver1", "TransUNet", {"img_size": 256, "in_channels": 3, "num_classes": 1}),
    ("transunet_ver2", "TransUNet", {"img_size": 256, "in_channels": 3, "num_classes": 1}),

    # Swin-UNet (uses smp with swin transformer encoder)
    ("swin_unet_ver1", "SwinUNET", {"encoder_name": "tu-swin_tiny_patch4_window7_224", "in_channels": 3, "classes": 1}),
    ("swin_unet_ver2", "SwinUNET", {"encoder_name": "tu-swin_tiny_patch4_window7_224", "in_channels": 3, "classes": 1}),

    # CST-UNet (mediastinal)
    ("exp_mediastinal_cst_unet", "CSTUNet", {"num_slices": 3, "base_channels": 32, "hidden_dim": 96, "transformer_layers": 2, "num_heads": 4}),
]

MODEL_CLASSES = {
    "UNet": UNet,
    "UNetPlusPlus": UNetPlusPlus,
    "TransUNet": TransUNet,
    "SwinUNET": SwinUNET,
    "CSTUNet": CSTUNet,
}


def count_parameters(model):
    """Count total and trainable parameters from model instance."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_parameters_from_weights(weight_path: str) -> dict:
    """Count parameters directly from saved weight file."""
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    total_params = 0
    layer_params = {}

    for name, param in state_dict.items():
        if isinstance(param, torch.Tensor):
            num_params = param.numel()
            total_params += num_params
            top_level = name.split('.')[0]
            layer_params[top_level] = layer_params.get(top_level, 0) + num_params

    return {
        "total_params": total_params,
        "layer_breakdown": layer_params
    }


def format_params(num):
    """Format parameter count with M/K suffix."""
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    return str(num)


def check_weight_file(exp_name):
    """Check if weight file exists and return path."""
    paths = [
        os.path.join(EXPERIMENTS_ROOT, exp_name, "weights", "best_model.pth"),
        os.path.join(EXPERIMENTS_ROOT, exp_name, "checkpoints", "best_model.pth"),
        os.path.join(EXPERIMENTS_ROOT, exp_name, "best_model.pth"),
    ]
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description="Count model parameters")
    parser.add_argument("--from-weights", action="store_true",
                        help="Count parameters directly from saved weight files")
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to JSON file")
    args = parser.parse_args()

    print("=" * 80)
    print("Model Parameter Count - From weight_check_results.json")
    print("=" * 80)
    print()

    results = []
    unique_models = {}

    for exp_name, model_type, model_kwargs in MODELS:
        weight_path = check_weight_file(exp_name)

        try:
            if args.from_weights and weight_path:
                # Count from saved weights
                param_info = count_parameters_from_weights(weight_path)
                total = param_info["total_params"]
                trainable = total  # Assume all saved params were trainable
                layer_breakdown = param_info["layer_breakdown"]
            else:
                # Count from model instance
                model_class = MODEL_CLASSES[model_type]
                model = model_class(**model_kwargs)
                total, trainable = count_parameters(model)
                layer_breakdown = None

            file_size = None
            status = "NO WEIGHTS"
            if weight_path:
                file_size = os.path.getsize(weight_path) / (1024 * 1024)
                status = "OK"

            result = {
                "name": exp_name,
                "model_type": model_type,
                "total_params": total,
                "total_params_formatted": format_params(total),
                "trainable_params": trainable,
                "file_size_mb": round(file_size, 2) if file_size else None,
                "weight_path": weight_path,
                "status": status,
            }
            if layer_breakdown:
                result["layer_breakdown"] = layer_breakdown

            results.append(result)

            # Track unique model architectures
            if model_type not in unique_models:
                unique_models[model_type] = {
                    "total": total,
                    "trainable": trainable,
                }

            print(f"[{status}] {exp_name}")
            print(f"      Model: {model_type}")
            print(f"      Parameters: {format_params(total)} ({total:,})")
            if file_size:
                print(f"      Weight file: {file_size:.2f} MB")
            if layer_breakdown:
                print(f"      Top layers:")
                sorted_layers = sorted(layer_breakdown.items(), key=lambda x: x[1], reverse=True)[:5]
                for layer, count in sorted_layers:
                    print(f"        - {layer}: {format_params(count)}")
            print()

        except Exception as e:
            print(f"[ERROR] {exp_name}: {e}")
            results.append({
                "name": exp_name,
                "model_type": model_type,
                "status": "ERROR",
                "error": str(e)
            })
            print()

    # Summary table by model type
    print("=" * 80)
    print("Summary by Model Architecture")
    print("=" * 80)
    print(f"{'Model Type':<20} {'Parameters':<20} {'Exact Count':<20}")
    print("-" * 60)

    for model_type, info in sorted(unique_models.items(), key=lambda x: x[1]["total"], reverse=True):
        print(f"{model_type:<20} {format_params(info['total']):<20} {info['total']:,}")

    print("-" * 60)

    # Experiment status table
    print()
    print("=" * 80)
    print("Experiment Weight Files")
    print("=" * 80)
    print(f"{'Experiment':<30} {'Model':<15} {'Params':<12} {'File Size':<10} {'Status'}")
    print("-" * 80)

    for r in results:
        if "total_params" in r:
            size_str = f"{r['file_size_mb']:.2f} MB" if r['file_size_mb'] else "N/A"
            print(f"{r['name']:<30} {r['model_type']:<15} {format_params(r['total_params']):<12} {size_str:<10} {r['status']}")
        else:
            print(f"{r['name']:<30} {r['model_type']:<15} {'N/A':<12} {'N/A':<10} {r['status']}")

    print("-" * 80)

    # Save to JSON if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
