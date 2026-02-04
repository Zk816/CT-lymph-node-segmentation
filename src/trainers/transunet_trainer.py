import os
import time
import copy
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
from trainers.base_trainer import BaseTrainer
from utils.metrics import calculate_detailed_metrics

class TransUNetTrainer(BaseTrainer):
    def __init__(self, model, ema_model, criterion, optimizer, scheduler, device, config):
        super().__init__(model, criterion, optimizer, scheduler, device, config)
        self.ema_model = ema_model
        self.scaler = GradScaler(enabled=device.type == "cuda")
        self.grad_clip = config["training"]["grad_clip"]
        self.threshold = config["training"]["threshold"]
        self.ema_decay = config["ema"]["decay"]
        self.ema_start_epoch = config["ema"]["start_epoch"]

    def update_ema(self):
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), self.model.parameters()):
                ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1.0 - self.ema_decay)
            for ema_buffer, model_buffer in zip(self.ema_model.buffers(), self.model.buffers()):
                ema_buffer.copy_(model_buffer)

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

            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.device.type == "cuda"):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            if torch.isnan(loss) or torch.isinf(loss):
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            if self.grad_clip and self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.ema_model is not None:
                self.update_ema()

            iou, dice, precision, recall, f1 = calculate_detailed_metrics(logits.detach(), masks, self.threshold)

            total_loss += loss.item()
            processed_batches += 1
            metrics_sums["dice"] += dice
            metrics_sums["iou"] += iou
            metrics_sums["precision"] += precision
            metrics_sums["recall"] += recall
            metrics_sums["f1"] += f1

        if processed_batches == 0:
            processed_batches = 1

        avg_loss = total_loss / processed_batches
        avg_metrics = {k: v / processed_batches for k, v in metrics_sums.items()}
        avg_metrics["loss"] = avg_loss

        return avg_metrics

    def validate(self, val_loader, epoch):
        eval_model = self.ema_model if epoch >= self.ema_start_epoch else self.model
        eval_model.eval()

        total_loss = 0.0
        metrics_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        processed_batches = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True).float()
                if masks.ndim == 3:
                    masks = masks.unsqueeze(1)

                logits = eval_model(images)
                loss = self.criterion(logits, masks)

                if torch.isnan(loss) or torch.isinf(loss):
                    continue

                iou, dice, precision, recall, f1 = calculate_detailed_metrics(logits, masks, self.threshold)

                total_loss += loss.item()
                processed_batches += 1
                metrics_sums["dice"] += dice
                metrics_sums["iou"] += iou
                metrics_sums["precision"] += precision
                metrics_sums["recall"] += recall
                metrics_sums["f1"] += f1

        if processed_batches == 0:
            processed_batches = 1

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
        patience_counter = 0

        for epoch in range(epochs):
            start_time = time.time()

            train_stats = self.train_epoch(train_loader)
            val_stats = self.validate(val_loader, epoch)

            self.scheduler.step()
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
                patience_counter = 0

                checkpoint = {
                    "epoch": epoch + 1,
                    "model_state_dict": self.model.state_dict(),
                    "ema_state_dict": self.ema_model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict(),
                    "scaler_state_dict": self.scaler.state_dict(),
                    "metrics": {
                        "val_dice": val_stats["dice"],
                        "val_iou": val_stats["iou"],
                        "val_precision": val_stats["precision"],
                        "val_recall": val_stats["recall"],
                        "val_f1": val_stats["f1"],
                    },
                }
                torch.save(checkpoint, os.path.join(exp_dir, "weights", "best_model.pth"))
                torch.save(checkpoint, os.path.join(exp_dir, "checkpoints", f"best_epoch_{epoch + 1:03d}.pth"))
                print(f"   New best Dice: {self.best_metric:.4f} (checkpoint saved).")
            else:
                patience_counter += 1
                print(f"   Early stopping patience: {patience_counter}/{patience}")

            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

        self.save_plots(exp_dir)
        return self.history

    def save_plots(self, exp_dir):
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


def make_warmup_cosine_scheduler(optimizer, config):
    warmup_epochs = config["training"]["warmup_epochs"]
    total_epochs = config["training"]["epochs"]
    min_factor = config["training"]["lr_min_factor"]

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return max(1e-3, float(epoch + 1) / max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_factor + (1.0 - min_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)