# Segmentation losses. CombinedLossV5 is the paper default; see README for the rest.


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



# Differentiable Dice on sigmoid outputs.
class SoftDiceLoss(nn.Module):
    def __init__(self, eps: float = 1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=(2, 3))
        union = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2.0 * inter + self.eps) / (union + self.eps)
        return 1.0 - dice.mean()


# Alpha-balanced focal loss.
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        prob = torch.sigmoid(logits)
        p_t = prob * target + (1.0 - prob) * (1.0 - target)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        return (alpha_t * (1.0 - p_t).pow(self.gamma) * bce).mean()


# SDT-weighted boundary loss (sdt<0 inside GT, >0 outside).
class BoundaryLoss(nn.Module):
                                                                          

    def forward(self, logits: torch.Tensor, sdt: torch.Tensor) -> torch.Tensor:
        return (torch.sigmoid(logits) * sdt).mean()


# Per-pixel focal loss, no reduction.
def _focal_elementwise(
    logits: torch.Tensor, target: torch.Tensor, gamma: float, alpha: float
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * target + (1.0 - prob) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return alpha_t * (1.0 - p_t).pow(gamma) * bce                


# Valid-mask-weighted 0.5*Dice + 0.5*Focal.
def _masked_dice_focal(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.75,
    eps: float = 1.0,
) -> torch.Tensor:
    vm = valid_mask.float()
    prob = torch.sigmoid(logits)

                              
    prob_m = prob * vm
    gt_m = target.float() * vm
    inter = (prob_m * gt_m).sum(dim=(1, 2, 3))
    denom = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + eps
    dice_loss = (1.0 - 2.0 * inter / denom).mean()

                  
    focal_e = _focal_elementwise(logits, target.float(), gamma, alpha)
    vm_sum = vm.sum() + 1e-6
    focal_loss = (focal_e * vm).sum() / vm_sum

    return 0.5 * dice_loss + 0.5 * focal_loss


# Per-sample signed distance transform of the GT, normalized to [-1, 1].
def compute_sdt_batch(target_np: np.ndarray, clip: float = 50.0) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt

    B = target_np.shape[0]
    sdt = np.zeros_like(target_np)
    for i in range(B):
        mask = target_np[i, 0]
        n_pos = mask.sum()
        if 0 < n_pos < mask.size:
            dt_out = distance_transform_edt(1.0 - mask)
            dt_in = distance_transform_edt(mask)
            raw = dt_out - dt_in
            sdt[i, 0] = np.clip(raw, -clip, clip) / clip
                                                                      
    return sdt


# Masked Dice+Focal + deep supervision + boundary.
class CombinedLossV2(nn.Module):

    def __init__(self, gamma: float = 2.0, alpha: float = 0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.boundary = BoundaryLoss()

    def forward(
        self,
        model_output,
        target: torch.Tensor,                      
        valid_mask: torch.Tensor,                  
        tier_flags: torch.Tensor,                                
        sdt: torch.Tensor = None,                                          
    ) -> torch.Tensor:
        logits, ds1, ds2, _weights, _diff = model_output

                         
        L_primary = _masked_dice_focal(
            logits, target, valid_mask, self.gamma, self.alpha
        )

                                  
        t_half = F.avg_pool2d(target.float(), 2)
        t_qtr = F.avg_pool2d(target.float(), 4)
        vm_half = F.avg_pool2d(valid_mask.float(), 2).clamp(0, 1)
        vm_qtr = F.avg_pool2d(valid_mask.float(), 4).clamp(0, 1)

        L_ds1 = _masked_dice_focal(ds1, t_half, vm_half, self.gamma, self.alpha)
        L_ds2 = _masked_dice_focal(ds2, t_qtr, vm_qtr, self.gamma, self.alpha)
        L_deep = 0.30 * L_ds1 + 0.15 * L_ds2

                                       
        L_boundary = torch.tensor(0.0, device=logits.device)
        if sdt is not None and tier_flags.any():
            t1_w = tier_flags.view(-1, 1, 1, 1).float()
            L_boundary = 0.10 * self.boundary(logits * t1_w, sdt * t1_w)

        return L_primary + L_deep + L_boundary


# Tversky loss (alpha = FP penalty, beta = FN penalty).
class TverskyLoss(nn.Module):

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, eps: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.eps   = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                valid_mask: torch.Tensor = None) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        vm   = valid_mask.float() if valid_mask is not None else torch.ones_like(prob)
        prob_m = prob * vm
        gt_m   = target.float() * vm
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return (1.0 - tversky).mean()


# Tversky + masked Dice/BCE + boundary, no deep supervision.
class CombinedLossV3(nn.Module):

    def __init__(self, tversky_alpha: float = 0.3, tversky_beta: float = 0.7):
        super().__init__()
        self.tversky  = TverskyLoss(alpha=tversky_alpha, beta=tversky_beta)
        self.boundary = BoundaryLoss()

    def forward(
        self,
        model_output,
        target: torch.Tensor,                   
        valid_mask: torch.Tensor,               
        tier_flags: torch.Tensor,            
        sdt: torch.Tensor = None,                       
    ) -> torch.Tensor:
        logits = model_output[0]                                           

        L_tversky = self.tversky(logits, target, valid_mask)
                                                                        
        L_dice_bce = _masked_dice_focal(logits, target, valid_mask,
                                        gamma=0.0, alpha=0.75)

        L_primary = 0.5 * L_tversky + 0.5 * L_dice_bce

        L_boundary = torch.tensor(0.0, device=logits.device)
        if sdt is not None and tier_flags.any():
            t1_w       = tier_flags.view(-1, 1, 1, 1).float()
            L_boundary = 0.2 * self.boundary(logits * t1_w, sdt * t1_w)

        return L_primary + L_boundary


# 0.4 Tversky + 0.3 Dice + 0.2 Boundary + 0.1 Focal(gamma=2).
class CombinedLossV4(nn.Module):
                                                                               

    def __init__(self):
        super().__init__()
        self.boundary = BoundaryLoss()

    def forward(
        self,
        model_output,
        target: torch.Tensor,                   
        valid_mask: torch.Tensor,               
        tier_flags: torch.Tensor,                             
        sdt: torch.Tensor = None,                       
    ) -> torch.Tensor:
        logits = model_output[0]                                         
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

                                             
        prob_m = prob * vm
        gt_m   = tgt  * vm
        tp  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp  = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn  = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky_score = (tp + 1.0) / (tp + 0.3 * fp + 0.7 * fn + 1.0)
        L_tv = (1.0 - tversky_score).mean()

                         
        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

                                    
        bce     = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        p_t     = prob * tgt + (1.0 - prob) * (1.0 - tgt)
        alpha_t = 0.75 * tgt + 0.25 * (1.0 - tgt)
        focal_e = alpha_t * (1.0 - p_t).pow(2.0) * bce
        vm_sum  = vm.sum() + 1e-6
        L_focal = (focal_e * vm).sum() / vm_sum

                                    
        L_boundary = torch.tensor(0.0, device=logits.device)
        if sdt is not None and tier_flags.any():
            t1_w       = tier_flags.view(-1, 1, 1, 1).float()
            L_boundary = self.boundary(logits * t1_w, sdt * t1_w)

        return 0.4 * L_tv + 0.3 * L_dice + 0.2 * L_boundary + 0.1 * L_focal


# Paper default: 0.4 Tversky + 0.3 Dice + 0.2 Boundary + 0.1 Focal(gamma=1),
# with Tversky alpha=0.3, beta=0.7.
class CombinedLossV5(nn.Module):

    def __init__(self, tversky_alpha: float = 0.3, tversky_beta: float = 0.7):
        super().__init__()
        self.boundary = BoundaryLoss()
        self.tv_a = tversky_alpha
        self.tv_b = tversky_beta

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm
        tp  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp  = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn  = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + self.tv_a * fp + self.tv_b * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

        inter = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

        bce     = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        p_t     = prob * tgt + (1.0 - prob) * (1.0 - tgt)
        alpha_t = 0.75 * tgt + 0.25 * (1.0 - tgt)
        focal_e = alpha_t * (1.0 - p_t).pow(1.0) * bce
        vm_sum  = vm.sum() + 1e-6
        L_focal = (focal_e * vm).sum() / vm_sum

        L_boundary = torch.tensor(0.0, device=logits.device)
        if sdt is not None and tier_flags.any():
            t1_w       = tier_flags.view(-1, 1, 1, 1).float()
            L_boundary = self.boundary(logits * t1_w, sdt * t1_w)

        return 0.4 * L_tv + 0.3 * L_dice + 0.2 * L_boundary + 0.1 * L_focal


# 0.6 Tversky(beta=0.85) + 0.4 Dice, no Focal.
class CombinedLossV6(nn.Module):
                                                                                  

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                                                                   
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.15 * fp + 0.85 * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

                  
        inter = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

        return 0.6 * L_tv + 0.4 * L_dice


# 0.5 Tversky + 0.5 BalancedBCE.
class CombinedLossV7(nn.Module):
                                                                                     

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                                                                 
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.3 * fp + 0.7 * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

                                                                              
        bce_e    = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        pos_mask = tgt  * vm
        neg_mask = (1.0 - tgt) * vm
        n_pos    = pos_mask.sum() + 1e-6
        n_neg    = neg_mask.sum() + 1e-6
        L_bce    = 0.5 * (bce_e * pos_mask).sum() / n_pos\
                 + 0.5 * (bce_e * neg_mask).sum() / n_neg

        return 0.5 * L_tv + 0.5 * L_bce


# 0.5 Dice + 0.5 BalancedBCE (symmetric).
class CombinedLossV8(nn.Module):
                                                                     

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                                                           
        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

                                                                              
        bce_e    = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        pos_mask = tgt  * vm
        neg_mask = (1.0 - tgt) * vm
        n_pos    = pos_mask.sum() + 1e-6
        n_neg    = neg_mask.sum() + 1e-6
        L_bce    = 0.5 * (bce_e * pos_mask).sum() / n_pos\
                 + 0.5 * (bce_e * neg_mask).sum() / n_neg

        return 0.5 * L_dice + 0.5 * L_bce


# 0.5 Tversky + 0.4 Dice + 0.1 BCE.
class CombinedLossV9(nn.Module):
                                                                                      

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                                                              
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.3 * fp + 0.7 * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

                                          
        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

                                                                                   
        bce_e  = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        vm_sum = vm.sum() + 1e-6
        L_bce  = (bce_e * vm).sum() / vm_sum

        return 0.5 * L_tv + 0.4 * L_dice + 0.1 * L_bce


# 0.60 Tversky(beta=0.85) + 0.38 Dice + 0.02 BCE (strong recall bias).
class CombinedLossV10(nn.Module):
                                                                                                  

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                                                     
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.15 * fp + 0.85 * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

                                          
        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

                                                                                     
        bce_e  = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        vm_sum = vm.sum() + 1e-6
        L_bce  = (bce_e * vm).sum() / vm_sum

        return 0.60 * L_tv + 0.38 * L_dice + 0.02 * L_bce


# 0.60 Dice + 0.40 BCE(pos_weight).
class CombinedLossV15(nn.Module):
                                                                                    

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                  
        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

                                                                 
        vm_sum  = vm.sum() + 1e-6
        n_pos   = (gt_m * vm).sum() + 1.0
        n_neg   = (vm_sum - n_pos) + 1.0
        pw      = torch.tensor(n_neg / n_pos, device=logits.device)
        bce_e   = F.binary_cross_entropy_with_logits(logits, tgt,
                                                     pos_weight=pw, reduction="none")
        L_bce   = (bce_e * vm).sum() / vm_sum

        return 0.60 * L_dice + 0.40 * L_bce


# V10 + EMA recall-floor penalty.
class CombinedLossV16(nn.Module):
                                                                                             

    def __init__(self, recall_floor: float = 0.68,
                 floor_strength: float = 3.0,
                 ema_decay: float = 0.995):
        super().__init__()
        self.recall_floor   = recall_floor
        self.floor_strength = floor_strength
        self.ema_decay      = ema_decay
        self.register_buffer("_ema_tp", torch.tensor(1.0))
        self.register_buffer("_ema_fn", torch.tensor(1.0))

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                                                                    
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.15 * fp + 0.85 * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

        bce_e  = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        vm_sum = vm.sum() + 1e-6
        L_bce  = (bce_e * vm).sum() / vm_sum

        base_loss = 0.60 * L_tv + 0.38 * L_dice + 0.02 * L_bce

                                                                                  
        with torch.no_grad():
            soft_tp = (prob.detach() * tgt * vm).sum()
            soft_fn = ((1.0 - prob.detach()) * tgt * vm).sum()
            self._ema_tp = self.ema_decay * self._ema_tp + (1.0 - self.ema_decay) * soft_tp
            self._ema_fn = self.ema_decay * self._ema_fn + (1.0 - self.ema_decay) * soft_fn
            ema_recall   = self._ema_tp / (self._ema_tp + self._ema_fn + 1e-8)

        recall_deficit = F.relu(
            torch.tensor(self.recall_floor, dtype=torch.float32, device=logits.device) - ema_recall
        )
        if recall_deficit > 1e-6:
            fn_penalty = (self.floor_strength * recall_deficit
                          * ((1.0 - prob) * tgt * vm).mean())
            return base_loss + fn_penalty

        return base_loss


# 0.45 Tversky(beta=0.80) + 0.40 Dice + 0.15 Focal.
class CombinedLossV11(nn.Module):
                                                                              

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                                                                  
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.25 * fp + 0.80 * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

                                          
        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

                                                           
        pt      = torch.where(tgt > 0.5, prob, 1.0 - prob)
        alpha_t = torch.where(tgt > 0.5,
                              torch.full_like(tgt, 0.80),
                              torch.full_like(tgt, 0.20))
        bce_e   = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        focal_e = alpha_t * (1.0 - pt).pow(2.0) * bce_e
        vm_sum  = vm.sum() + 1e-6
        L_focal = (focal_e * vm).sum() / vm_sum

        return 0.45 * L_tv + 0.40 * L_dice + 0.15 * L_focal


# V10 applied at 3 scales via the deep-supervision heads.
class CombinedLossV12(nn.Module):
                                                                             

    @staticmethod
    def _v10(pred, tgt, vm):
        prob  = torch.sigmoid(pred)
        vm_f  = vm.float()
        tgt_f = tgt.float()
        prob_m = prob * vm_f
        gt_m   = tgt_f * vm_f

        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        L_tv = (1.0 - (tp + 1.0) / (tp + 0.15 * fp + 0.85 * fn + 1.0)).mean()

        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

        bce_e = F.binary_cross_entropy_with_logits(pred, tgt_f, reduction="none")
        L_bce = (bce_e * vm_f).sum() / (vm_f.sum() + 1e-6)

        return 0.60 * L_tv + 0.38 * L_dice + 0.02 * L_bce

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits, ds1, ds2, _w, _d = model_output

        L_main = self._v10(logits, target, valid_mask)

        t_half  = F.avg_pool2d(target.float(), 2)
        vm_half = F.avg_pool2d(valid_mask.float(), 2).clamp(0.0, 1.0)
        L_ds1   = self._v10(ds1, t_half, vm_half)

        t_qtr  = F.avg_pool2d(target.float(), 4)
        vm_qtr = F.avg_pool2d(valid_mask.float(), 4).clamp(0.0, 1.0)
        L_ds2  = self._v10(ds2, t_qtr, vm_qtr)

        return 0.70 * L_main + 0.20 * L_ds1 + 0.10 * L_ds2


# V5 + KL attention supervision on the transformer weights.
class CombinedLossV13(nn.Module):
                                                                                   

    TEMPERATURE = 5.0                                                                 
    ATTN_WEIGHT = 0.10                                            

    def __init__(self):
        super().__init__()
        self._v5 = None                                                         

        self.boundary = BoundaryLoss()

    def _v5_loss(self, model_output, target, valid_mask, tier_flags, sdt):
        logits, ds1, ds2, _w, _d = model_output
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm;  gt_m = tgt * vm
        tp = (prob_m * gt_m).sum(dim=(1,2,3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1,2,3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1,2,3))
        L_tv   = (1.0 - (tp+1.0)/(tp+0.4*fp+0.6*fn+1.0)).mean()

        inter  = (prob_m * gt_m).sum(dim=(1,2,3))
        denom  = prob_m.sum(dim=(1,2,3)) + gt_m.sum(dim=(1,2,3)) + 1.0
        L_dice = (1.0 - 2.0*inter/denom).mean()

        bce     = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        p_t     = prob*tgt + (1.0-prob)*(1.0-tgt)
        alpha_t = 0.75*tgt + 0.25*(1.0-tgt)
        L_focal = (alpha_t*(1.0-p_t).pow(1.0)*bce*vm).sum() / (vm.sum()+1e-6)

        L_boundary = torch.tensor(0.0, device=logits.device)
        if sdt is not None and tier_flags.any():
            t1_w       = tier_flags.view(-1,1,1,1).float()
            L_boundary = self.boundary(logits*t1_w, sdt*t1_w)

                                                                   
        t_half  = F.avg_pool2d(tgt, 2)
        vm_half = F.avg_pool2d(vm, 2).clamp(0.0, 1.0)
        p_ds1   = torch.sigmoid(ds1) * vm_half
        g_ds1   = t_half * vm_half
        L_ds1   = (1.0 - 2.0*(p_ds1*g_ds1).sum(dim=(1,2,3)) /
                   (p_ds1.sum(dim=(1,2,3))+g_ds1.sum(dim=(1,2,3))+1.0)).mean()

        t_qtr   = F.avg_pool2d(tgt, 4)
        vm_qtr  = F.avg_pool2d(vm, 4).clamp(0.0, 1.0)
        p_ds2   = torch.sigmoid(ds2) * vm_qtr
        g_ds2   = t_qtr * vm_qtr
        L_ds2   = (1.0 - 2.0*(p_ds2*g_ds2).sum(dim=(1,2,3)) /
                   (p_ds2.sum(dim=(1,2,3))+g_ds2.sum(dim=(1,2,3))+1.0)).mean()

        return (0.4*L_tv + 0.3*L_dice + 0.2*L_boundary + 0.1*L_focal
                + 0.30*L_ds1 + 0.15*L_ds2)

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None, has_node=None):
        L_base = self._v5_loss(model_output, target, valid_mask, tier_flags, sdt)

        weights = model_output[3]                                                               
        if has_node is None or weights is None:
            return L_base

                                                                                
        has_node_f = has_node.float().to(weights.device)

                                                                           
        has_any = (has_node_f.sum(dim=1) > 0)         
        if not has_any.any():
            return L_base

                                                                                       
        with torch.no_grad():
            target_attn = F.softmax(has_node_f * self.TEMPERATURE, dim=1)                   

                                                                                      
        L_attn = F.kl_div(
            (weights + 1e-8).log(),
            target_attn,
            reduction="none",
        ).sum(dim=1)        

                                                   
        L_attn = L_attn[has_any].mean()

        return L_base + self.ATTN_WEIGHT * L_attn


# 0.60 Dice + 0.40 Tversky + 0.05 Focal, no boundary.
class CombinedLossV14(nn.Module):
                                                                              

    def forward(self, model_output, target, valid_mask, tier_flags, sdt=None):
        logits = model_output[0]
        vm   = valid_mask.float()
        prob = torch.sigmoid(logits)
        tgt  = target.float()

        prob_m = prob * vm
        gt_m   = tgt  * vm

                              
        inter  = (prob_m * gt_m).sum(dim=(1, 2, 3))
        denom  = prob_m.sum(dim=(1, 2, 3)) + gt_m.sum(dim=(1, 2, 3)) + 1.0
        L_dice = (1.0 - 2.0 * inter / denom).mean()

                                              
        tp = (prob_m * gt_m).sum(dim=(1, 2, 3))
        fp = (prob_m * (1.0 - gt_m)).sum(dim=(1, 2, 3))
        fn = ((1.0 - prob_m) * gt_m).sum(dim=(1, 2, 3))
        tversky = (tp + 1.0) / (tp + 0.3 * fp + 0.7 * fn + 1.0)
        L_tv = (1.0 - tversky).mean()

                                                                          
        bce_e   = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
        p_t     = prob * tgt + (1.0 - prob) * (1.0 - tgt)
        alpha_t = 0.75 * tgt + 0.25 * (1.0 - tgt)
        focal_e = alpha_t * (1.0 - p_t).pow(2.0) * bce_e
        vm_sum  = vm.sum() + 1e-6
        L_focal = (focal_e * vm).sum() / vm_sum

        return 0.60 * L_dice + 0.40 * L_tv + 0.05 * L_focal
