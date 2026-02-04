import os
import sys
import json
import yaml
import random
import argparse
import time
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'src'))

from models.registry import create_model
from utils.losses import SegmentationLoss
from utils import SegmentationDataset
from utils.transforms import get_train_transforms, get_val_transforms
from utils.metrics import calculate_detailed_metrics

# Map config model names to registry names (only where they differ)
REGISTRY_NAMES = {
    "cst": "cst_unet",
}

DISPLAY_NAMES = {
    "unet": "U-Net",
    "unetplusplus": "UNet++",
    "transunet": "TransUNet",
    "swin_unet": "Swin-UNET",
    "cst": "CST-UNet",
}

VALID_MODELS = list(DISPLAY_NAMES.keys())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(model, train_loader, criterion, optimizer, device, is_cst=False, consistency_weight=0.1, threshold=0.5):
    model.train()
    total_loss = 0.0
    metrics_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    processed_batches = 0

    for images, masks in train_loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True).float()
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)

        optimizer.zero_grad()
        output = model(images)

        if is_cst:
            logits, weights, diff_energy = output
            seg_loss = criterion(logits, masks)
            reg_loss = F.mse_loss(weights, diff_energy)
            loss = seg_loss + consistency_weight * reg_loss
        else:
            logits = output
            loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        iou, dice, precision, recall, f1 = calculate_detailed_metrics(
            logits.detach(), masks, threshold=threshold
        )

        total_loss += loss.item()
        processed_batches += 1
        metrics_sums["dice"] += dice
        metrics_sums["iou"] += iou
        metrics_sums["precision"] += precision
        metrics_sums["recall"] += recall
        metrics_sums["f1"] += f1

    avg_loss = total_loss / processed_batches
    avg_metrics = {k: v / processed_batches for k, v in metrics_sums.items()}
    avg_metrics["loss"] = avg_loss
    return avg_metrics


def validate(model, val_loader, criterion, device, is_cst=False, consistency_weight=0.1, threshold=0.5):
    model.eval()
    total_loss = 0.0
    metrics_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    processed_batches = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).float()
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)

            output = model(images)

            if is_cst:
                logits, weights, diff_energy = output
                seg_loss = criterion(logits, masks)
                reg_loss = F.mse_loss(weights, diff_energy)
                loss = seg_loss + consistency_weight * reg_loss
            else:
                logits = output
                loss = criterion(logits, masks)

            iou, dice, precision, recall, f1 = calculate_detailed_metrics(
                logits, masks, threshold=threshold
            )

            total_loss += loss.item()
            processed_batches += 1
            metrics_sums["dice"] += dice
            metrics_sums["iou"] += iou
            metrics_sums["precision"] += precision
            metrics_sums["recall"] += recall
            metrics_sums["f1"] += f1

    avg_loss = total_loss / processed_batches
    avg_metrics = {k: v / processed_batches for k, v in metrics_sums.items()}
    avg_metrics["loss"] = avg_loss
    return avg_metrics


def save_plots(history, exp_dir):
    plt.figure(figsize=(18, 7))

    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss", linewidth=2)
    plt.plot(history["val_loss"], label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["val_dice"], label="Val Dice", linewidth=2)
    plt.plot(history["val_iou"], label="Val IoU", linewidth=2, linestyle="--")
    plt.plot(history["val_precision"], label="Val Precision", linewidth=1.5, linestyle=":")
    plt.plot(history["val_recall"], label="Val Recall", linewidth=1.5, linestyle="-.")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Validation Metrics")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, "plots", "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train a segmentation model')
    parser.add_argument('--model', type=str, required=True, choices=VALID_MODELS,
                        help='Model to train')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--version', type=str, required=True, choices=['ver1', 'ver2'],
                        help='Dataset version')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        all_configs = yaml.safe_load(f)

    config = all_configs[args.version]
    display_name = DISPLAY_NAMES[args.model]
    is_cst = args.model == "cst"

    set_seed(config["training"]["seed"])

    print("=" * 80)
    print(f"Training {display_name} - {args.version}")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Setup experiment directory
    exp_dir = os.path.join(config["paths"]["experiments_root"], config["experiment_name"])
    for subdir in ["weights", "checkpoints", "plots", "logs"]:
        os.makedirs(os.path.join(exp_dir, subdir), exist_ok=True)

    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    # Load annotations
    with open(config["paths"]["train_annotations"]) as f:
        train_annotations = json.load(f)
    with open(config["paths"]["val_annotations"]) as f:
        val_annotations = json.load(f)

    # Create datasets with unified transforms
    train_dataset = SegmentationDataset(
        train_annotations,
        transform=get_train_transforms(config)
    )
    val_dataset = SegmentationDataset(
        val_annotations,
        transform=get_val_transforms(config)
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=True,
    )

    # Create model via registry
    registry_name = REGISTRY_NAMES.get(args.model, args.model)
    model = create_model(registry_name, config["model"]).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {display_name}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")

    # Unified loss: 0.5 * Focal + 0.5 * Dice
    criterion = SegmentationLoss(
        focal_weight=config["training"].get("focal_weight", 0.5),
        dice_weight=config["training"].get("dice_weight", 0.5),
        focal_alpha=config["training"].get("focal_alpha", 0.75),
        focal_gamma=config["training"].get("focal_gamma", 2.0),
        dice_smooth=config["training"].get("dice_smooth", 1.0),
    )

    # CST consistency weight
    consistency_weight = config["training"].get("consistency_weight", 0.1)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    # Training loop
    log_file = os.path.join(exp_dir, "logs", "training_log.csv")
    with open(log_file, "w") as f:
        f.write("epoch,train_loss,val_loss,train_dice,val_dice,val_iou,val_precision,val_recall,val_f1,lr\n")

    epochs = config["training"]["epochs"]
    patience = config["training"]["patience"]
    threshold = config["training"]["threshold"]
    best_metric = 0.0
    patience_counter = 0
    history = {
        "train_loss": [], "val_loss": [],
        "val_iou": [], "val_dice": [],
        "val_precision": [], "val_recall": [], "val_f1": [],
    }

    print("\nStarting training...")
    for epoch in range(epochs):
        start_time = time.time()

        train_stats = train_epoch(model, train_loader, criterion, optimizer, device,
                                  is_cst=is_cst, consistency_weight=consistency_weight, threshold=threshold)
        val_stats = validate(model, val_loader, criterion, device,
                             is_cst=is_cst, consistency_weight=consistency_weight, threshold=threshold)

        scheduler.step(val_stats["dice"])
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_stats["loss"])
        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["val_dice"].append(val_stats["dice"])
        history["val_precision"].append(val_stats["precision"])
        history["val_recall"].append(val_stats["recall"])
        history["val_f1"].append(val_stats["f1"])

        with open(log_file, "a") as f:
            f.write(f"{epoch + 1},{train_stats['loss']:.4f},{val_stats['loss']:.4f},"
                    f"{train_stats['dice']:.4f},{val_stats['dice']:.4f},{val_stats['iou']:.4f},"
                    f"{val_stats['precision']:.4f},{val_stats['recall']:.4f},{val_stats['f1']:.4f},"
                    f"{current_lr:.6f}\n")

        elapsed = time.time() - start_time
        print("=" * 80)
        print(f"Epoch {epoch + 1:03d} | Time: {elapsed:.1f}s | LR: {current_lr:.2e}")
        print(f"   Train Loss: {train_stats['loss']:.4f} | Val Loss: {val_stats['loss']:.4f}")
        print(f"   Train Dice: {train_stats['dice']:.4f} | Val Dice: {val_stats['dice']:.4f}")
        print(f"   Val IoU: {val_stats['iou']:.4f} | Precision: {val_stats['precision']:.4f} | "
              f"Recall: {val_stats['recall']:.4f} | F1: {val_stats['f1']:.4f}")

        if val_stats["dice"] > best_metric:
            best_metric = val_stats["dice"]
            patience_counter = 0
            # Save best model weights and checkpoint
            torch.save(model.state_dict(), os.path.join(exp_dir, "weights", "best_model.pth"))
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_metric": best_metric,
                "metrics": val_stats,
            }, os.path.join(exp_dir, "checkpoints", "best_checkpoint.pth"))
            print(f"   BEST MODEL SAVED! Dice: {best_metric:.4f}")
        else:
            patience_counter += 1
            print(f"   Early stopping counter: {patience_counter}/{patience}")

        # Save latest checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_metric": best_metric,
            "metrics": val_stats,
        }, os.path.join(exp_dir, "checkpoints", "latest_checkpoint.pth"))

        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch + 1}.")
            break

    save_plots(history, exp_dir)

    print(f"\nTraining completed!")
    print(f"Best Dice Score: {best_metric:.4f}")
    print(f"Results saved to: {exp_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
