import os
import time
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from trainers.base_trainer import BaseTrainer
from utils.metrics import calculate_detailed_metrics

class UNetPlusPlusTrainer(BaseTrainer):
    def __init__(self, model, criterion, optimizer, scheduler, device, config):
        super().__init__(model, criterion, optimizer, scheduler, device, config)
        self.threshold = config["training"]["threshold"]

    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0.0
        metrics_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        processed_batches = 0

        for images, masks in train_loader:
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True).float()
            if masks.ndim == 3:
                masks = masks.unsqueeze(1)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, masks)

            loss.backward()
            self.optimizer.step()

            iou, dice, precision, recall, f1 = calculate_detailed_metrics(
                logits.detach(), masks, self.threshold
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

    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0.0
        metrics_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        processed_batches = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True).float()
                if masks.ndim == 3:
                    masks = masks.unsqueeze(1)

                logits = self.model(images)
                loss = self.criterion(logits, masks)

                iou, dice, precision, recall, f1 = calculate_detailed_metrics(
                    logits, masks, self.threshold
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

    def train(self, train_loader, val_loader, exp_dir):
        log_file = os.path.join(exp_dir, "logs", "training_log.csv")
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        with open(log_file, "w") as f:
            f.write("epoch,train_loss,val_loss,train_dice,val_dice,val_iou,val_precision,val_recall,val_f1,lr\n")

        epochs = self.config["training"]["epochs"]
        patience = self.config["training"]["patience"]

        for epoch in range(epochs):
            start_time = time.time()

            train_stats = self.train_epoch(train_loader)
            val_stats = self.validate(val_loader)

            self.scheduler.step(val_stats["dice"])
            current_lr = self.optimizer.param_groups[0]["lr"]

            self.history["train_loss"].append(train_stats["loss"])
            self.history["val_loss"].append(val_stats["loss"])
            self.history["val_iou"].append(val_stats["iou"])
            self.history["val_dice"].append(val_stats["dice"])
            self.history["val_precision"].append(val_stats["precision"])
            self.history["val_recall"].append(val_stats["recall"])
            self.history["val_f1"].append(val_stats["f1"])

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

            if val_stats["dice"] > self.best_metric:
                self.best_metric = val_stats["dice"]
                self.patience_counter = 0
                self.save_checkpoint(exp_dir, epoch, val_stats, is_best=True)
                print(f"   BEST MODEL SAVED! Dice: {self.best_metric:.4f}")
            else:
                self.patience_counter += 1
                print(f"   Early stopping counter: {self.patience_counter}/{patience}")

            if self.patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

        self.save_plots(exp_dir)
        return self.history

    def save_plots(self, exp_dir):
        print("\nGenerating training plots...")
        plt.figure(figsize=(18, 7))

        plt.subplot(1, 2, 1)
        plt.plot(self.history["train_loss"], label="Train Loss", linewidth=2)
        plt.plot(self.history["val_loss"], label="Val Loss", linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Loss Curves")
        plt.grid(alpha=0.3)
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.history["val_dice"], label="Val Dice", linewidth=2)
        plt.plot(self.history["val_iou"], label="Val IoU", linewidth=2, linestyle="--")
        plt.plot(self.history["val_precision"], label="Val Precision", linewidth=1.5, linestyle=":")
        plt.plot(self.history["val_recall"], label="Val Recall", linewidth=1.5, linestyle="-.")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.title("Validation Metrics")
        plt.grid(alpha=0.3)
        plt.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(exp_dir, "plots", "training_curves.png"), dpi=150, bbox_inches="tight")

        print("\nTRAINING COMPLETED!")
        print(f"Results saved to: {exp_dir}")
        print(f"Best Dice Score: {self.best_metric:.4f}")
        print(f"Final Dice Score: {self.history['val_dice'][-1]:.4f}")
