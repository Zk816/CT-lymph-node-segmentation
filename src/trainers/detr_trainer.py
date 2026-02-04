import os
import json
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import DetrImageProcessor, DetrForObjectDetection, get_scheduler

from datasets.detection_dataset import DETRDataset, collate_fn
from utils.detection_metrics import evaluate_model


class DETRTrainer:
    """DETR training wrapper.

    Handles DETR model training using HuggingFace Transformers library
    with comprehensive logging and evaluation.
    """

    def __init__(self, config: Dict):
        """Initialize DETR trainer.

        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history = {
            'train_loss': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'val_mAP': [],
            'score_max': []
        }
        self.best_mAP = 0.0
        self.patience_counter = 0

    def setup_directories(self, exp_dir: Path) -> Dict[str, Path]:
        """Setup experiment directories.

        Args:
            exp_dir: Base experiment directory

        Returns:
            Dictionary of directory paths
        """
        dirs = {
            'experiment': exp_dir,
            'checkpoints': exp_dir / 'checkpoints',
            'logs': exp_dir / 'logs',
            'visualizations': exp_dir / 'visualizations',
            'weights': exp_dir / 'weights'
        }

        for path in dirs.values():
            path.mkdir(parents=True, exist_ok=True)

        return dirs

    def load_model_and_processor(self):
        """Load DETR model and processor.

        Returns:
            Tuple of (model, processor)
        """
        print("\n" + "=" * 80)
        print("LOADING PRETRAINED DETR")
        print("=" * 80)

        processor = DetrImageProcessor.from_pretrained(
            self.config["model"]["pretrained_model"],
            do_resize=True,
            size={"shortest_edge": 800, "longest_edge": 1333}
        )

        model = DetrForObjectDetection.from_pretrained(
            self.config["model"]["pretrained_model"],
            num_labels=self.config["model"]["num_labels"],
            id2label=self.config["model"]["id2label"],
            label2id=self.config["model"]["label2id"],
            ignore_mismatched_sizes=True
        )
        model.to(self.device)

        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

        return model, processor

    def prepare_dataloaders(self, processor):
        """Prepare training and validation dataloaders.

        Args:
            processor: DETR image processor

        Returns:
            Tuple of (train_loader, val_loader)
        """
        print("\n" + "=" * 80)
        print("LOADING DATASETS")
        print("=" * 80)

        train_dataset = DETRDataset(
            self.config["paths"]["train_annotations"],
            processor,
            augment=True,
            augmentation_config=self.config.get("augmentation", {}).get("train", {})
        )

        val_dataset = DETRDataset(
            self.config["paths"]["val_annotations"],
            processor,
            augment=False
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=True,
            num_workers=self.config["training"]["num_workers"],
            collate_fn=collate_fn,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=False,
            num_workers=self.config["training"]["num_workers"],
            collate_fn=collate_fn,
            pin_memory=True
        )

        return train_loader, val_loader

    def setup_optimizer_and_scheduler(self, model, num_training_steps: int):
        """Setup optimizer and learning rate scheduler.

        Args:
            model: DETR model
            num_training_steps: Total number of training steps

        Returns:
            Tuple of (optimizer, lr_scheduler)
        """
        # Differential learning rates for backbone and head
        param_dicts = [
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if "backbone" not in n and p.requires_grad
                ]
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if "backbone" in n and p.requires_grad
                ],
                "lr": self.config["training"]["lr_backbone"]
            }
        ]

        optimizer = torch.optim.AdamW(
            param_dicts,
            lr=self.config["training"]["lr"],
            weight_decay=self.config["training"]["weight_decay"]
        )

        lr_scheduler = get_scheduler(
            "cosine",
            optimizer=optimizer,
            num_warmup_steps=self.config["training"]["warmup_steps"],
            num_training_steps=num_training_steps
        )

        return optimizer, lr_scheduler

    def train_epoch(self, model, train_loader, optimizer, lr_scheduler) -> float:
        """Train for one epoch.

        Args:
            model: DETR model
            train_loader: Training dataloader
            optimizer: Optimizer
            lr_scheduler: Learning rate scheduler

        Returns:
            Average training loss
        """
        model.train()
        train_loss = 0.0
        accumulation_steps = self.config["training"]["accumulation_steps"]

        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Training")

        for batch_idx, (pixel_values, targets) in enumerate(pbar):
            pixel_values = pixel_values.to(self.device)
            targets = [
                {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                 for k, v in t.items()}
                for t in targets
            ]

            outputs = model(pixel_values=pixel_values, labels=targets)
            loss = outputs.loss / accumulation_steps
            loss.backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            train_loss += loss.item() * accumulation_steps
            pbar.set_postfix({'loss': f'{loss.item() * accumulation_steps:.4f}'})

        return train_loss / len(train_loader)

    def save_checkpoint(
        self,
        model,
        processor,
        optimizer,
        epoch: int,
        eval_results: Dict,
        dirs: Dict[str, Path]
    ):
        """Save model checkpoint.

        Args:
            model: DETR model
            processor: DETR processor
            optimizer: Optimizer
            epoch: Current epoch
            eval_results: Evaluation results dictionary
            dirs: Directory paths dictionary
        """
        model.save_pretrained(dirs['weights'] / 'best_model')
        processor.save_pretrained(dirs['weights'] / 'best_model')

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_mAP': self.best_mAP,
            'best_threshold': eval_results['best_threshold'],
            'eval_results': eval_results
        }, dirs['checkpoints'] / 'best_checkpoint.pth')

    def save_plots(self, dirs: Dict[str, Path]):
        """Generate and save training plots.

        Args:
            dirs: Directory paths dictionary
        """
        print("\nGenerating training plots...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        axes[0, 0].plot(self.history['train_loss'], linewidth=2)
        axes[0, 0].set_title('Training Loss', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)

        epochs = list(range(1, len(self.history['val_f1']) + 1))
        axes[0, 1].plot(epochs, self.history['val_precision'], marker='o',
                       label='Precision', linewidth=2)
        axes[0, 1].plot(epochs, self.history['val_recall'], marker='s',
                       label='Recall', linewidth=2)
        axes[0, 1].plot(epochs, self.history['val_f1'], marker='^',
                       label='F1', linewidth=2)
        axes[0, 1].set_title('Validation Metrics', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[0, 2].plot(epochs, self.history['val_mAP'], marker='o',
                       linewidth=2, color='purple')
        axes[0, 2].axhline(self.best_mAP, color='red', linestyle='--',
                          label=f'Best: {self.best_mAP:.4f}')
        axes[0, 2].set_title('mAP@0.5', fontsize=12, fontweight='bold')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('mAP')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)

        axes[1, 0].plot(epochs, self.history['val_f1'], marker='o',
                       linewidth=2, color='green')
        axes[1, 0].set_title('F1-Score', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1')
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(epochs, self.history['score_max'], marker='o',
                       linewidth=2, color='orange')
        axes[1, 1].set_title('Max Prediction Score', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].grid(True, alpha=0.3)

        axes[1, 2].axis('off')
        final_mAP = self.history['val_mAP'][-1] if self.history['val_mAP'] else 0
        final_f1 = self.history['val_f1'][-1] if self.history['val_f1'] else 0
        summary = f"""
        DETR TRAINING SUMMARY
        =====================

        Best mAP:     {self.best_mAP:.4f}
        Final mAP:    {final_mAP:.4f}
        Final F1:     {final_f1:.4f}

        Epochs:       {len(self.history['train_loss'])}
        Model:        DETR-ResNet50

        Max Score:    {self.history['score_max'][-1]:.4f}
        """
        axes[1, 2].text(0.1, 0.9, summary, fontsize=11, fontfamily='monospace',
                       verticalalignment='top', horizontalalignment='left',
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))

        plt.tight_layout()
        plt.savefig(dirs['visualizations'] / 'training_summary.png', dpi=150)
        plt.close()

    def train(self, exp_dir: Path):
        """Main training loop.

        Args:
            exp_dir: Experiment directory path

        Returns:
            Tuple of (model, history)
        """
        print(f"Using device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        dirs = self.setup_directories(exp_dir)
        model, processor = self.load_model_and_processor()
        train_loader, val_loader = self.prepare_dataloaders(processor)

        num_training_steps = len(train_loader) * self.config["training"]["epochs"]
        optimizer, lr_scheduler = self.setup_optimizer_and_scheduler(
            model, num_training_steps
        )

        log_file = dirs['logs'] / 'training_log.csv'
        with open(log_file, 'w') as f:
            f.write("epoch,train_loss,val_precision,val_recall,val_f1,mAP,"
                   "best_threshold,score_mean,score_max,num_preds,lr\n")

        # Training loop
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        print(f"Epochs: {self.config['training']['epochs']}")
        print(f"Batch size: {self.config['training']['batch_size']} x "
              f"{self.config['training']['accumulation_steps']} = "
              f"{self.config['training']['batch_size'] * self.config['training']['accumulation_steps']}")
        print(f"LR (head): {self.config['training']['lr']:.0e}")
        print(f"LR (backbone): {self.config['training']['lr_backbone']:.0e}")
        print("=" * 80)

        for epoch in range(self.config["training"]["epochs"]):
            # Train
            train_loss = self.train_epoch(model, train_loader, optimizer, lr_scheduler)
            self.history['train_loss'].append(train_loss)

            # Validate
            if (epoch + 1) % self.config["training"]["eval_frequency"] == 0:
                print("\n" + "-" * 80)

                eval_results = evaluate_model(
                    model, val_loader, self.device,
                    iou_threshold=self.config["training"]["iou_threshold"]
                )

                # Get metrics at best threshold
                best_thresh = eval_results['best_threshold']
                best_metrics = eval_results['threshold_results'][best_thresh]

                self.history['val_precision'].append(best_metrics['precision'])
                self.history['val_recall'].append(best_metrics['recall'])
                self.history['val_f1'].append(best_metrics['f1'])
                self.history['val_mAP'].append(eval_results['mAP'])
                self.history['score_max'].append(eval_results['score_stats']['max'])

                current_lr = optimizer.param_groups[0]['lr']

                # Print summary
                print("=" * 80)
                print(f"EPOCH {epoch + 1} SUMMARY")
                print("=" * 80)
                print(f"Train Loss:     {train_loss:.4f}")
                print(f"\nBEST THRESHOLD: {best_thresh:.2f}")
                print(f"Val Precision:  {best_metrics['precision']:.4f}")
                print(f"Val Recall:     {best_metrics['recall']:.4f}")
                print(f"Val F1-Score:   {best_metrics['f1']:.4f}")
                print(f"mAP@0.5:        {eval_results['mAP']:.4f}")
                print(f"Learning Rate:  {current_lr:.2e}")
                print("=" * 80)

                # Log to CSV
                stats = eval_results['score_stats']
                with open(log_file, 'a') as f:
                    f.write(
                        f"{epoch + 1},{train_loss:.4f},{best_metrics['precision']:.4f},"
                        f"{best_metrics['recall']:.4f},{best_metrics['f1']:.4f},"
                        f"{eval_results['mAP']:.4f},{best_thresh:.2f},"
                        f"{stats['mean']:.4f},{stats['max']:.4f},"
                        f"{best_metrics['num_preds']},{current_lr:.6f}\n"
                    )

                # Save best model
                if eval_results['mAP'] > self.best_mAP:
                    self.best_mAP = eval_results['mAP']
                    self.patience_counter = 0

                    self.save_checkpoint(model, processor, optimizer, epoch,
                                       eval_results, dirs)

                    print(f"BEST MODEL SAVED! mAP: {self.best_mAP:.4f}, "
                          f"Best Threshold: {best_thresh:.2f}\n")
                else:
                    self.patience_counter += 1
                    print(f"Early stopping: {self.patience_counter}/"
                          f"{self.config['training']['patience']}\n")

                if self.patience_counter >= self.config["training"]["patience"]:
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    break

        # Save plots
        self.save_plots(dirs)

        print(f"\n{'=' * 80}")
        print("TRAINING COMPLETED!")
        print(f"{'=' * 80}")
        print(f"Best mAP@0.5: {self.best_mAP:.4f}")
        print(f"Results: {exp_dir}")

        return model, self.history
