import os
import json
import time
import torch

class BaseTrainer:
    def __init__(self, model, criterion, optimizer, scheduler, device, config):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.best_metric = 0.0
        self.patience_counter = 0
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_iou": [],
            "val_dice": [],
            "val_precision": [],
            "val_recall": [],
            "val_f1": [],
        }

    def save_checkpoint(self, exp_dir, epoch, metrics, is_best=False):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_metric": self.best_metric,
            "metrics": metrics,
        }

        if is_best:
            torch.save(self.model.state_dict(), os.path.join(exp_dir, "weights", "best_model.pth"))
            torch.save(checkpoint, os.path.join(exp_dir, "checkpoints", "best_checkpoint.pth"))

        torch.save(checkpoint, os.path.join(exp_dir, "checkpoints", "latest_checkpoint.pth"))

    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.best_metric = checkpoint["best_metric"]
        return checkpoint["epoch"]

    def train(self, train_loader, val_loader, exp_dir):
        raise NotImplementedError("Subclasses must implement train() method")