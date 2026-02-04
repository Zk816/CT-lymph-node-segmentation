import torch
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

def calculate_detailed_metrics(pred, target, threshold=0.5):
    with torch.no_grad():
        pred_prob = torch.sigmoid(pred)
        pred_binary = (pred_prob > threshold).float()
        target_binary = target.float()

        pred_flat = pred_binary.view(-1).cpu().numpy()
        target_flat = target_binary.view(-1).cpu().numpy()

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        iou = (intersection + 1e-6) / (union - intersection + 1e-6)
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)

        precision = precision_score(target_flat, pred_flat, zero_division=0, average="binary")
        recall = recall_score(target_flat, pred_flat, zero_division=0, average="binary")
        f1 = f1_score(target_flat, pred_flat, zero_division=0, average="binary")

        return iou, dice, precision, recall, f1


def calculate_patient_metrics(patient_data):
    patient_metrics = []
    for patient_id, slices_data in patient_data.items():
        dice_scores = [s['dice'] for s in slices_data]
        iou_scores = [s['iou'] for s in slices_data]
        precision_scores = [s['precision'] for s in slices_data]
        recall_scores = [s['recall'] for s in slices_data]
        f1_scores = [s['f1'] for s in slices_data]

        patient_metrics.append({
            'patient_id': patient_id,
            'num_slices': len(slices_data),
            'dice': np.mean(dice_scores),
            'iou': np.mean(iou_scores),
            'precision': np.mean(precision_scores),
            'recall': np.mean(recall_scores),
            'f1': np.mean(f1_scores),
        })

    return patient_metrics