import os
import time
import json
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import textwrap
from trainers.base_trainer import BaseTrainer
from utils.metrics import calculate_detailed_metrics

class CSTTrainer(BaseTrainer):
    def __init__(self, model, criterion, optimizer, scheduler, device, config, consistency_weight=0.1):
        super().__init__(model, criterion, optimizer, scheduler, device, config)
        self.consistency_weight = consistency_weight

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        total_seg_loss = 0.0
        total_reg_loss = 0.0

        for images, masks in train_loader:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True).float()
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)

            self.optimizer.zero_grad()
            outputs, weights, diff_energy = self.model(images)
            seg_loss = self.criterion(outputs, masks)
            reg_loss = F.mse_loss(weights, diff_energy)
            loss = seg_loss + self.consistency_weight * reg_loss

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_seg_loss += seg_loss.item()
            total_reg_loss += reg_loss.item()

        return total_loss / len(train_loader), total_seg_loss / len(train_loader), total_reg_loss / len(train_loader)

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        total_seg_loss = 0.0
        total_reg_loss = 0.0
        metrics = {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True).float()
                if masks.ndim == 3:
                    masks = masks.unsqueeze(1)

                outputs, weights, diff_energy = self.model(images)
                seg_loss = self.criterion(outputs, masks)
                reg_loss = F.mse_loss(weights, diff_energy)
                loss = seg_loss + self.consistency_weight * reg_loss

                total_loss += loss.item()
                total_seg_loss += seg_loss.item()
                total_reg_loss += reg_loss.item()

                iou, dice, precision, recall, f1 = calculate_detailed_metrics(
                    outputs, masks, threshold=0.5
                )
                metrics["iou"] += iou
                metrics["dice"] += dice
                metrics["precision"] += precision
                metrics["recall"] += recall
                metrics["f1"] += f1

        avg_loss = total_loss / len(val_loader)
        avg_seg_loss = total_seg_loss / len(val_loader)
        avg_reg_loss = total_reg_loss / len(val_loader)

        for key in metrics:
            metrics[key] = metrics[key] / len(val_loader)

        return avg_loss, avg_seg_loss, avg_reg_loss, metrics

    def train(self, train_loader, val_loader, exp_dir):
        log_file = os.path.join(exp_dir, "training_log.csv")
        with open(log_file, "w") as f:
            f.write("epoch,train_loss,val_loss,val_iou,val_dice,val_precision,val_recall,val_f1,learning_rate\n")

        epochs = self.config["training"]["epochs"]
        patience = self.config["training"]["patience"]

        for epoch in range(epochs):
            start_time = time.time()

            train_loss, train_seg_loss, train_reg_loss = self.train_epoch(train_loader)
            val_loss, val_seg_loss, val_reg_loss, val_metrics = self.validate(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_iou"].append(val_metrics["iou"])
            self.history["val_dice"].append(val_metrics["dice"])
            self.history["val_precision"].append(val_metrics["precision"])
            self.history["val_recall"].append(val_metrics["recall"])
            self.history["val_f1"].append(val_metrics["f1"])

            self.scheduler.step(val_metrics["dice"])
            current_lr = self.optimizer.param_groups[0]["lr"]

            epoch_time = time.time() - start_time

            print("=" * 80)
            print(f"Epoch {epoch + 1:03d} Summary:")
            print(f"   Time: {epoch_time:.1f}s")
            print(f"   Train Loss: {train_loss:.4f} (seg: {train_seg_loss:.4f}, reg: {train_reg_loss:.4f})")
            print(f"   Val Loss: {val_loss:.4f} (seg: {val_seg_loss:.4f}, reg: {val_reg_loss:.4f})")
            print(f"   Dice: {val_metrics['dice']:.4f}")
            print(f"   IoU: {val_metrics['iou']:.4f}")
            print(f"   Precision: {val_metrics['precision']:.4f}")
            print(f"   Recall: {val_metrics['recall']:.4f}")
            print(f"   F1-Score: {val_metrics['f1']:.4f}")
            print(f"   Learning Rate: {current_lr:.2e}")

            with open(log_file, "a") as f:
                f.write(f"{epoch + 1},{train_loss:.4f},{val_loss:.4f},{val_metrics['iou']:.4f},"
                       f"{val_metrics['dice']:.4f},{val_metrics['precision']:.4f},"
                       f"{val_metrics['recall']:.4f},{val_metrics['f1']:.4f},{current_lr:.6f}\n")

            if val_metrics["dice"] > self.best_metric:
                self.best_metric = val_metrics["dice"]
                self.patience_counter = 0
                self.save_checkpoint(exp_dir, epoch, val_metrics, is_best=True)
                print(f"   BEST MODEL SAVED! Dice: {self.best_metric:.4f}")
            else:
                self.patience_counter += 1
                print(f"   Early stopping counter: {self.patience_counter}/{patience}")

            if self.patience_counter >= patience:
                print("Early stopping triggered after {} epochs!".format(epoch + 1))
                break

        self.save_plots(exp_dir)
        return self.history

    def save_plots(self, exp_dir):
        print("\nGenerating training plots...")
        plt.figure(figsize=(20, 12))

        plt.subplot(2, 3, 1)
        plt.plot(self.history["train_loss"], label="Train Loss", linewidth=2)
        plt.plot(self.history["val_loss"], label="Val Loss", linewidth=2)
        plt.title("Training and Validation Loss", fontsize=14, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 3, 2)
        plt.plot(self.history["val_dice"], label="Dice Score", linewidth=2, color="green")
        plt.plot(self.history["val_iou"], label="IoU Score", linewidth=2, color="blue")
        plt.title("Dice and IoU Scores", fontsize=14, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 3, 3)
        plt.plot(self.history["val_precision"], label="Precision", linewidth=2)
        plt.plot(self.history["val_recall"], label="Recall", linewidth=2)
        plt.plot(self.history["val_f1"], label="F1-Score", linewidth=2)
        plt.title("Precision, Recall, F1-Score", fontsize=14, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 3, 4)
        epochs_range = range(1, len(self.history["val_dice"]) + 1)
        plt.plot(epochs_range, self.history["val_dice"], marker="o", label="Dice", linewidth=2)
        plt.plot(epochs_range, self.history["val_iou"], marker="s", label="IoU", linewidth=2)
        plt.plot(epochs_range, self.history["val_f1"], marker="^", label="F1", linewidth=2)
        plt.title("Main Metrics Over Time", fontsize=14, fontweight="bold")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(2, 3, 5)
        metrics_names = ["Dice", "IoU", "Precision", "Recall", "F1"]
        final_metrics = [
            self.history["val_dice"][-1],
            self.history["val_iou"][-1],
            self.history["val_precision"][-1],
            self.history["val_recall"][-1],
            self.history["val_f1"][-1],
        ]
        colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6"]
        bars = plt.bar(metrics_names, final_metrics, color=colors, alpha=0.7)
        plt.title("Final Validation Metrics", fontsize=14, fontweight="bold")
        plt.ylabel("Score")

        for bar, value in zip(bars, final_metrics):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f"{value:.3f}", ha="center", va="bottom", fontweight="bold")

        plt.subplot(2, 3, 6)
        plt.axis("off")
        summary_text = textwrap.dedent(
            f"""
            TRAINING SUMMARY
            ================
            Total Epochs: {len(self.history['val_dice'])}
            Best Dice: {self.best_metric:.4f}
            Final Dice: {self.history['val_dice'][-1]:.4f}
            Final IoU: {self.history['val_iou'][-1]:.4f}
            Final F1: {self.history['val_f1'][-1]:.4f}

            Model: CST-UNet
            Num Slices: {self.config['model']['num_slices']}
            Base Channels: {self.config['model']['base_channels']}
            Consistency Weight: {self.consistency_weight}
            Image Size: {self.config['augmentation']['image_size']}
            Batch Size: {self.config['training']['batch_size']}
            """
        ).strip()
        plt.text(
            0.1,
            0.9,
            summary_text,
            fontsize=12,
            fontfamily="monospace",
            verticalalignment="top",
            horizontalalignment="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"),
        )

        plt.tight_layout()
        plt.savefig(os.path.join(exp_dir, "plots", "training_summary.png"), dpi=150, bbox_inches="tight")

        print("\nTRAINING COMPLETED!")
        print(f"Results saved to: {exp_dir}")
        print(f"Best Dice Score: {self.best_metric:.4f}")
        print(f"Final Dice Score: {self.history['val_dice'][-1]:.4f}")