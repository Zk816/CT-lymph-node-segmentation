import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance (Eq. 9).

    Down-weights easy examples and focuses training on hard, misclassified cases.

    L_Focal = -(1/N) * sum[ alpha * (1-p_i)^gamma * y_i * log(p_i)
                           + (1-alpha) * p_i^gamma * (1-y_i) * log(1-p_i) ]

    Args:
        alpha: Balance factor for positive/negative classes (default: 0.75)
        gamma: Focusing parameter to down-weight easy examples (default: 2.0)
    """

    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        pred_sigmoid = torch.sigmoid(pred)
        pt = torch.where(target == 1, pred_sigmoid, 1 - pred_sigmoid)
        focal_weight = (1 - pt) ** self.gamma
        alpha_weight = torch.where(target == 1, self.alpha, 1 - self.alpha)
        focal_weight = alpha_weight * focal_weight
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
        return (focal_weight * bce_loss).mean()


class DiceLoss(nn.Module):
    """
    Dice Loss for region-level overlap optimization (Eq. 10).

    L_Dice = 1 - (2 * sum(p_i * y_i) + epsilon) / (sum(p_i) + sum(y_i) + epsilon)

    Args:
        smooth: Smoothing factor to prevent division by zero (default: 1.0)
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        intersection = (pred_flat * target_flat).sum(1)
        union = pred_flat.sum(1) + target_flat.sum(1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class ConsistencyRegularization(nn.Module):
    """
    Consistency Regularization Loss for CST (Equations 6-7).

    Encourages learned attention weights to align with inter-slice variation patterns.

    es = delta_s / (sum(delta_j) + epsilon)
    L_consistency = (1/3) * sum((ws - es)^2)

    Args:
        eps: Small constant for numerical stability (default: 1e-6)
    """

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, weights, diff_energy):
        """
        Args:
            weights: Learned slice importance weights [B, 3]
            diff_energy: Normalized inter-slice variation [B, 3]

        Returns:
            Consistency regularization loss (scalar)
        """
        return F.mse_loss(weights, diff_energy)


class SegmentationLoss(nn.Module):
    """
    Unified segmentation loss combining Focal Loss and Dice Loss (Eq. 8).

    L_seg = focal_weight * L_Focal + dice_weight * L_Dice

    For CST, additionally includes consistency regularization:
    L_CST = focal_weight * L_Focal + dice_weight * L_Dice + consistency_weight * L_consistency

    Args:
        focal_weight: Weight for Focal Loss (default: 0.5)
        dice_weight: Weight for Dice Loss (default: 0.5)
        consistency_weight: Weight for consistency regularization (default: 0.1)
        focal_alpha: Alpha parameter for Focal Loss (default: 0.75)
        focal_gamma: Gamma parameter for Focal Loss (default: 2.0)
        dice_smooth: Smoothing factor for Dice Loss (default: 1.0)
    """

    def __init__(self, focal_weight=0.5, dice_weight=0.5, consistency_weight=0.1,
                 focal_alpha=0.75, focal_gamma=2.0, dice_smooth=1.0):
        super().__init__()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice = DiceLoss(smooth=dice_smooth)
        self.consistency = ConsistencyRegularization()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.consistency_weight = consistency_weight

    def forward(self, pred, target, weights=None, diff_energy=None):
        """
        Args:
            pred: Model predictions [B, 1, H, W]
            target: Ground truth [B, 1, H, W]
            weights: (Optional) Slice attention weights [B, 3] (CST only)
            diff_energy: (Optional) Normalized inter-slice variation [B, 3] (CST only)

        Returns:
            Combined loss (scalar)
        """
        focal_loss = self.focal(pred, target)
        dice_loss = self.dice(pred, target)

        seg_loss = self.focal_weight * focal_loss + self.dice_weight * dice_loss

        if weights is not None and diff_energy is not None:
            consistency_loss = self.consistency(weights, diff_energy)
            return seg_loss + self.consistency_weight * consistency_loss

        return seg_loss
