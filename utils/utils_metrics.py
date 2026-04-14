import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance


def f_score(prediction, target):
    prediction = prediction.contiguous().view(-1)
    target = target.contiguous().view(-1)

    true_positive = torch.sum(prediction * target).float()
    false_positive = torch.sum(prediction) - true_positive
    false_negative = torch.sum(target) - true_positive

    precision = true_positive / (true_positive + false_positive + 1e-8)
    recall = true_positive / (true_positive + false_negative + 1e-8)

    score = 2 * precision * recall / (precision + recall + 1e-8)

    return score


def dice(prediction, target):
    smooth = 1e-8
    if len(prediction.size()) == 4:
        n, c, h, w = prediction.size()
        preds_flat = prediction.contiguous().view(n * c, h * w)
        labels_flat = target.view(n * c, h * w)
    else:
        n, h, w = prediction.size()
        preds_flat = prediction.contiguous().view(n, h * w)
        labels_flat = target.view(n, h * w)
    tp = (preds_flat * labels_flat).sum(dim=1)
    fp = preds_flat.sum(dim=1) - tp
    fn = labels_flat.sum(dim=1) - tp
    score = (2 * tp + smooth) / (2 * tp + fn + fp + smooth)
    return score


def compute_dice_metric_per_class(pred, target):
    assert pred.shape == target.shape
    n, h, w = pred.size()
    preds_flat = pred.contiguous().view(n, -1)
    labels_flat = target.view(n, -1)

    p_sum = preds_flat.sum()
    t_sum = labels_flat.sum()
    if t_sum == 0 and p_sum == 0:
        dice_score = 1.0
    elif t_sum == 0 and p_sum > 0:
        dice_score = 0.0
    elif t_sum > 0 and p_sum == 0:
        dice_score = 0.0
    else:
        intersection = (preds_flat * labels_flat).sum(1)
        union = preds_flat.sum(1) + labels_flat.sum(1)
        dice_score = (2. * intersection) / union
        dice_score = float(dice_score)

    return dice_score


def compute_hd95_metric_per_class(pred, gt):
    pred = pred.unsqueeze(1)
    gt = gt.unsqueeze(1)

    if gt.sum() > 0:

        if pred.sum() > 0:
            return compute_hausdorff_distance(
                y_pred=pred,
                y=gt,
                include_background=False,
                percentile=95)
        else:

            return 100.0
    else:

        if pred.sum() == 0:

            return 0.0
        else:

            return 100.0


def calc_mask_iou(pred, target):
    if isinstance(pred, torch.Tensor):
        union_area = torch.bitwise_or(pred, target).sum()
        inter_area = torch.bitwise_and(pred, target).sum()
    else:
        union_area = np.bitwise_or(pred, target).sum()
        inter_area = np.bitwise_and(pred, target).sum()
    return inter_area / (union_area + 1e-8)


def calc_map(pred, target):
    target_bool = target > 0
    ious = []
    thr = torch.arange(0.5, 1, 0.05) if isinstance(pred, torch.Tensor) else np.arange(0.5, 1, 0.05)
    for t in thr:
        pred_bool = pred >= t
        ious.append(calc_mask_iou(pred_bool, target_bool))
    return ious[0], sum(ious) / len(ious)


def calc_iou(prediction, target, eps=1e-8):
    preds_flat = prediction.flatten(start_dim=1)
    labels_flat = target.flatten(start_dim=1)

    intersection = (preds_flat * labels_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + labels_flat.sum(dim=1) - intersection

    iou_score = (intersection + eps) / (union + eps)

    return iou_score
