import numpy as np
import torch
from typing import Dict, List, Tuple
from tqdm import tqdm


def calculate_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculate IoU between two boxes in [x, y, w, h] format.

    Args:
        box1: First bounding box [x, y, w, h]
        box2: Second bounding box [x, y, w, h]

    Returns:
        IoU score between 0 and 1
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    box1_x2, box1_y2 = x1 + w1, y1 + h1
    box2_x2, box2_y2 = x2 + w2, y2 + h2

    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area

    iou = inter_area / union_area if union_area > 0 else 0
    return iou


def evaluate_model(
    model,
    dataloader,
    device,
    iou_threshold: float = 0.5,
    verbose: bool = True
) -> Dict:
    """Evaluate DETR model at multiple confidence thresholds.

    Computes precision, recall, F1, and mAP metrics.

    Args:
        model: DETR model
        dataloader: DataLoader with evaluation data
        device: Device to run evaluation on
        iou_threshold: IoU threshold for matching predictions to ground truth
        verbose: Whether to print progress

    Returns:
        Dictionary containing:
            - mAP: Mean Average Precision
            - best_threshold: Confidence threshold with best F1
            - best_f1: Best F1 score
            - threshold_results: Metrics at each threshold
            - score_stats: Score distribution statistics
            - pr_curve: Precision-recall curve data
    """
    model.eval()

    all_predictions = []
    all_targets = []

    if verbose:
        print("Collecting predictions...")

    with torch.no_grad():
        iterator = tqdm(dataloader, desc="Evaluating", leave=False) if verbose else dataloader
        for pixel_values, targets in iterator:
            pixel_values = pixel_values.to(device)

            outputs = model(pixel_values=pixel_values)

            for i, target in enumerate(targets):
                img_h = target['orig_size'][0].item()
                img_w = target['orig_size'][1].item()

                logits = outputs.logits[i]
                boxes = outputs.pred_boxes[i]

                probs = logits.softmax(-1)
                scores = probs[:, 0]

                # Convert to absolute coordinates [x, y, w, h]
                boxes_abs = boxes.clone()
                boxes_abs[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * img_w
                boxes_abs[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * img_h
                boxes_abs[:, 2] = boxes[:, 2] * img_w
                boxes_abs[:, 3] = boxes[:, 3] * img_h

                all_predictions.append({
                    'boxes': boxes_abs.cpu().numpy(),
                    'scores': scores.cpu().numpy()
                })

                # Ground truth
                gt_boxes = target['boxes'].cpu().numpy()
                gt_boxes_abs = gt_boxes.copy()
                gt_boxes_abs[:, 0] = (gt_boxes[:, 0] - gt_boxes[:, 2] / 2) * img_w
                gt_boxes_abs[:, 1] = (gt_boxes[:, 1] - gt_boxes[:, 3] / 2) * img_h
                gt_boxes_abs[:, 2] = gt_boxes[:, 2] * img_w
                gt_boxes_abs[:, 3] = gt_boxes[:, 3] * img_h

                all_targets.append({'boxes': gt_boxes_abs})

    # Test multiple thresholds
    thresholds = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    results = {}

    if verbose:
        print("\nTesting multiple thresholds...")

    for thresh in thresholds:
        tp, fp, fn = 0, 0, 0

        for pred, target in zip(all_predictions, all_targets):
            # Filter by threshold
            keep = pred['scores'] > thresh
            pred_boxes = pred['boxes'][keep]
            gt_boxes = target['boxes']

            if len(pred_boxes) == 0 and len(gt_boxes) == 0:
                continue
            elif len(pred_boxes) == 0:
                fn += len(gt_boxes)
                continue
            elif len(gt_boxes) == 0:
                fp += len(pred_boxes)
                continue

            matched_gt = set()
            for pred_box in pred_boxes:
                matched = False
                for gt_idx, gt_box in enumerate(gt_boxes):
                    if gt_idx in matched_gt:
                        continue
                    iou = calculate_iou(pred_box, gt_box)
                    if iou >= iou_threshold:
                        tp += 1
                        matched_gt.add(gt_idx)
                        matched = True
                        break
                if not matched:
                    fp += 1

            fn += len(gt_boxes) - len(matched_gt)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        results[thresh] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'num_preds': tp + fp
        }

    # Calculate mAP (Average Precision)
    if verbose:
        print("\nCalculating mAP...")

    # Collect all predictions with scores and match status
    all_detections = []
    total_gt = sum(len(target['boxes']) for target in all_targets)

    for img_idx, (pred, target) in enumerate(zip(all_predictions, all_targets)):
        gt_boxes = target['boxes']

        for pred_box, score in zip(pred['boxes'], pred['scores']):
            best_iou = 0
            matched = False

            for gt_box in gt_boxes:
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    if iou >= iou_threshold:
                        matched = True

            all_detections.append({
                'score': score,
                'matched': matched,
                'iou': best_iou
            })

    # Sort by score
    all_detections.sort(key=lambda x: x['score'], reverse=True)

    # Calculate precision-recall curve
    tp_cumsum = 0
    fp_cumsum = 0
    precisions = []
    recalls = []

    for det in all_detections:
        if det['matched']:
            tp_cumsum += 1
        else:
            fp_cumsum += 1

        precision = tp_cumsum / (tp_cumsum + fp_cumsum)
        recall = tp_cumsum / total_gt if total_gt > 0 else 0

        precisions.append(precision)
        recalls.append(recall)

    # Calculate AP using 11-point interpolation
    ap = 0
    for recall_threshold in np.linspace(0, 1, 11):
        precisions_above = [p for p, r in zip(precisions, recalls) if r >= recall_threshold]
        if precisions_above:
            ap += max(precisions_above)
    ap /= 11

    # Find best threshold
    best_f1 = 0
    best_thresh = 0.5
    for thresh, metrics in results.items():
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_thresh = thresh

    # Score statistics
    all_scores = np.concatenate([pred['scores'] for pred in all_predictions])
    score_stats = {
        'mean': float(np.mean(all_scores)),
        'max': float(np.max(all_scores)),
        'median': float(np.median(all_scores)),
        'p95': float(np.percentile(all_scores, 95))
    }

    return {
        'mAP': ap,
        'best_threshold': best_thresh,
        'best_f1': best_f1,
        'threshold_results': results,
        'score_stats': score_stats,
        'pr_curve': (recalls, precisions)
    }
