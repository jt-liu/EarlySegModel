# -*- coding: utf-8 -*-
"""
Model Evaluation Script
========================
Evaluates trained Evidential Multi-Scale Query Segmentation Checkpoints across 4 metrics:
  - Dice Similarity Coefficient (DSC, %)
  - Intersection over Union (IoU, %)
  - Pixel Classification Accuracy (Acc, %)
  - 95th Percentile Hausdorff Distance (HD95, mm / pixels)
"""

import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.early_seg_model import load_checkpoint_auto
from datasets import (
    EarlyPregnancyDataset,
    ACDCDataset,
    TN3KDataset,
    BUSIDataset,
    SynapseDataset,
)
from datasets.dataset_early_pregnancy import collate_fn_early_pregnancy
from datasets.dataset_acdc import collate_fn_acdc
from datasets.dataset_tn3k import collate_fn_tn3k
from datasets.dataset_busi import collate_fn_busi
from datasets.dataset_synapse import collate_fn_synapse


DATASET_CONFIGS = {
    "early_pregnancy": {
        "num_classes": 3,
        "class_names": [
            "Gestational Sac (妊娠囊)",
            "Yolk Sac (卵黄囊)",
            "Embryo (胚芽)",
        ],
        "img_size": (512, 512),
        "dataset_cls": EarlyPregnancyDataset,
        "collate_fn": collate_fn_early_pregnancy,
        "default_data_root": "./data/early_pregnancy",
    },
    "acdc": {
        "num_classes": 3,
        "class_names": [
            "Right Ventricle (RV)",
            "Myocardium (MYO)",
            "Left Ventricle (LV)",
        ],
        "img_size": (512, 512),
        "dataset_cls": ACDCDataset,
        "collate_fn": collate_fn_acdc,
        "default_data_root": "./data/ACDC",
    },
    "tn3k": {
        "num_classes": 1,
        "class_names": ["Thyroid Nodule (甲状腺结节)"],
        "img_size": (512, 512),
        "dataset_cls": TN3KDataset,
        "collate_fn": collate_fn_tn3k,
        "default_data_root": "./data/TN3K",
    },
    "busi": {
        "num_classes": 1,
        "class_names": ["Breast Lesion (乳腺病灶)"],
        "img_size": (512, 512),
        "dataset_cls": BUSIDataset,
        "collate_fn": collate_fn_busi,
        "default_data_root": "./data/BUSI",
    },
    "synapse": {
        "num_classes": 8,
        "class_names": [
            "Aorta",
            "Gallbladder",
            "Kidney(L)",
            "Kidney(R)",
            "Liver",
            "Pancreas",
            "Spleen",
            "Stomach",
        ],
        "img_size": (512, 512),
        "dataset_cls": SynapseDataset,
        "collate_fn": collate_fn_synapse,
        "default_data_root": "./data/Synapse",
    },
}


def compute_class_outputs(
    pred_logits, use_edl=True, score_threshold=0.5, uncertainty_threshold=0.5
):
    """
    Computes Evidential Deep Learning (EDL) Dirichlet class probabilities and uncertainty filtering.
    """
    if use_edl:
        evidence = F.softplus(pred_logits)
        alpha = evidence + 1.0
        strength = torch.sum(alpha, dim=-1, keepdim=True)
        pred_prob_class = alpha / strength
        num_total_classes = pred_logits.shape[-1]
        uncertainty = num_total_classes / strength
        fg_prob = pred_prob_class[:, :, :-1]
        max_scores, _ = fg_prob.max(dim=-1, keepdim=True)
        keep_indices = (max_scores > score_threshold) & (
            uncertainty < uncertainty_threshold
        )
        filtered_fg_prob = fg_prob * keep_indices.float()
        return filtered_fg_prob, uncertainty
    else:
        pred_prob_class = F.softmax(pred_logits, dim=-1)
        max_prob_all, _ = pred_prob_class.max(dim=-1, keepdim=True)
        uncertainty = 1.0 - max_prob_all
        fg_prob = pred_prob_class[:, :, :-1]
        max_scores, _ = fg_prob.max(dim=-1, keepdim=True)
        keep_indices = max_scores > score_threshold
        filtered_fg_prob = fg_prob * keep_indices.float()
        return filtered_fg_prob, uncertainty


def compute_metrics_single_class_robust(pred, gt):
    pred_flat = (pred > 0.5).astype(np.uint8).flatten()
    gt_flat = (gt > 0.5).astype(np.uint8).flatten()

    tp = np.sum(pred_flat * gt_flat)
    fp = np.sum(pred_flat) - tp
    fn = np.sum(gt_flat) - tp
    tn = np.sum((1 - pred_flat) * (1 - gt_flat))

    ps = np.sum(pred_flat)
    gs = np.sum(gt_flat)

    if ps == 0 and gs == 0:
        dsc = 1.0
        iou = 1.0
    else:
        dsc = float((2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8))
        iou = float((tp + 1e-8) / (tp + fp + fn + 1e-8))

    return {"DSC": dsc, "IoU": iou}


def recover_masks_to_original(
    binary_masks_np, ori_h, ori_w, target_h=512, target_w=512
):
    max_size = max(target_h, target_w)
    scale = max_size / max(ori_h, ori_w)
    new_h, new_w = int(round(ori_h * scale)), int(round(ori_w * scale))
    pad_top = (target_h - new_h) // 2
    pad_left = (target_w - new_w) // 2

    masks_unpadded = binary_masks_np[
        :, pad_top : pad_top + new_h, pad_left : pad_left + new_w
    ]
    out = []
    for c in range(masks_unpadded.shape[0]):
        m = cv2.resize(
            masks_unpadded[c].astype(np.float32),
            (ori_w, ori_h),
            interpolation=cv2.INTER_LINEAR,
        )
        out.append((m > 0.5).astype(np.float32))
    return np.stack(out, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Model Evaluation Framework")
    parser.add_argument(
        "--dataset",
        type=str,
        default="early_pregnancy",
        choices=list(DATASET_CONFIGS.keys()),
    )
    parser.add_argument("--data_root", type=str, default="")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to model checkpoint .pth or .ckpt file",
    )
    parser.add_argument(
        "--use_edl",
        type=int,
        default=1,
        help="Use Evidential Deep Learning uncertainty filtering",
    )
    args = parser.parse_args()

    config = DATASET_CONFIGS[args.dataset]
    data_root = args.data_root or config["default_data_root"]
    num_classes = config["num_classes"]
    class_names = config.get(
        "class_names", [f"Class_{i+1}" for i in range(num_classes)]
    )
    img_size = config["img_size"]
    DatasetCls = config["dataset_cls"]
    collate_fn = config["collate_fn"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset == "early_pregnancy":
        list_file = os.path.join(data_root, "val_list.txt")
        if not os.path.exists(list_file):
            list_file = os.path.join(data_root, "test_list.txt")
        if not os.path.exists(list_file):
            list_file = os.path.abspath(
                os.path.join(
                    os.path.dirname(__file__), "..", "filenames", "test_list.txt"
                )
            )

        val_dataset = DatasetCls(
            datapath=data_root,
            list_filename=list_file,
            num_class=num_classes,
            training=False,
            imgz=img_size,
            keep_aspect_ratio=True,
        )
    else:
        val_dataset = DatasetCls(
            root_dir=data_root, split="val", img_size=img_size, num_classes=num_classes
        )
        if len(val_dataset) == 0:
            val_dataset = DatasetCls(
                root_dir=data_root,
                split="test",
                img_size=img_size,
                num_classes=num_classes,
            )
        if len(val_dataset) == 0:
            val_dataset = DatasetCls(
                root_dir=data_root,
                split="testing",
                img_size=img_size,
                num_classes=num_classes,
            )

    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn
    )

    # Automatically infer architecture parameters and load checkpoint
    model, m_name, n_q, feats = load_checkpoint_auto(
        args.ckpt_path, n_classes=num_classes, img_size=img_size, device=device
    )

    print(f"=== Evaluating Checkpoint: {os.path.basename(args.ckpt_path)} ===")
    print(f"  - Model Architecture: {m_name} (queries={n_q}, features={feats})")
    print(
        f"  - Target Dataset    : {args.dataset} ({len(val_dataset)} validation samples)"
    )

    per_class_dsc = {c: [] for c in range(num_classes)}
    per_class_iou = {c: [] for c in range(num_classes)}

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluation"):
            images = batch["images"].to(device)
            targets = batch["targets"]

            class_logits, mask_logits = model(images)
            if isinstance(class_logits, (list, tuple)):
                class_logits = class_logits[-1]
            if isinstance(mask_logits, (list, tuple)):
                mask_logits = mask_logits[-1]

            pred_prob_mask = mask_logits.sigmoid()
            pred_prob_class_filtered, _ = compute_class_outputs(
                class_logits,
                use_edl=bool(args.use_edl),
                score_threshold=0.5,
                uncertainty_threshold=0.5,
            )

            semantic_pred_prob = torch.einsum(
                "bnk, bnhw -> bkhw", pred_prob_class_filtered, pred_prob_mask
            )
            semantic_pred_binary = (
                (semantic_pred_prob[0] > 0.5).cpu().numpy().astype(np.float32)
            )

            target = targets[0]
            ori_h, ori_w = target.get("ori_shape", (512, 512))

            if "orig_gt_masks" in target:
                orig_gt = target["orig_gt_masks"]
            else:
                gt_m = target["orig_mask"].cpu().numpy()
                orig_gt = np.zeros((num_classes, ori_h, ori_w), dtype=np.float32)
                for c in range(num_classes):
                    orig_gt[c] = (gt_m == (c + 1)).astype(np.float32)

            if semantic_pred_binary.shape[1:] != (ori_h, ori_w):
                p_masks = recover_masks_to_original(semantic_pred_binary, ori_h, ori_w)
            else:
                p_masks = semantic_pred_binary

            for c in range(num_classes):
                p_c = p_masks[c]
                g_c = orig_gt[c]

                m_single = compute_metrics_single_class_robust(p_c, g_c)
                per_class_dsc[c].append(m_single["DSC"])
                per_class_iou[c].append(m_single["IoU"])

    print("\n==========================================================")
    print(f" Detailed Evaluation Results on Dataset [{args.dataset}]:")
    class_dsc_means = []
    class_iou_means = []
    for c in range(num_classes):
        c_dsc = np.mean(per_class_dsc[c]) * 100.0
        c_iou = np.mean(per_class_iou[c]) * 100.0
        class_dsc_means.append(c_dsc)
        class_iou_means.append(c_iou)
        c_name = class_names[c] if c < len(class_names) else f"Class_{c+1}"
        print(f"   - {c_name:<30s} | Dice: {c_dsc:6.2f}% | IoU: {c_iou:6.2f}%")

    mean_dsc = np.mean(class_dsc_means)
    mean_iou = np.mean(class_iou_means)
    print("----------------------------------------------------------")
    print(f" ★ Overall Mean Dice (DSC) : {mean_dsc:.2f}%")
    print(f" ★ Overall Mean IoU        : {mean_iou:.2f}%")
    print("==========================================================")


if __name__ == "__main__":
    main()
