# -*- coding: utf-8 -*-
"""
Main Training & Validation Script
===================================
Supports multi-modal medical image segmentation benchmarking across 5 datasets:
  - early_pregnancy : 5-Fold Cross Validation (3 classes)
  - acdc            : Official Standard Split (3 classes)
  - tn3k            : Official Standard Split (1 class)
  - busi            : 5-Fold Cross Validation (1 class)
  - synapse         : 5-Fold Cross Validation (8 classes)
"""

import os
import sys
import json
import argparse
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.model_selection import KFold

from models import EarlySegModel
from losses import SetCriterion, HungarianMatcher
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
        "split_mode": "5-fold",
        "seed": 3407,
        "img_size": (512, 512),
        "dataset_cls": EarlyPregnancyDataset,
        "collate_fn": collate_fn_early_pregnancy,
        "default_data_root": "./data/early_pregnancy",
        "lr": 0.0002,
        "batch_size": 8,
        "epochs": 100,
        "weight_decay": 0.05,
        "scheduler_type": "steplr",
        "scheduler_params": {"step_size": 10, "gamma": 0.85},
        "cost_class": 2.0,
        "cost_mask": 5.0,
        "cost_dice": 5.0,
        "weight_dict": {"loss_ce": 2.0, "loss_mask": 5.0, "loss_dice": 5.0},
        "eos_coef": 0.1,
        "lambda_kl": 0.3,
    },
    "acdc": {
        "num_classes": 3,
        "split_mode": "official_split",
        "seed": 42,
        "img_size": (512, 512),
        "dataset_cls": ACDCDataset,
        "collate_fn": collate_fn_acdc,
        "default_data_root": "./data/ACDC",
        "lr": 0.0002,
        "batch_size": 16,
        "epochs": 100,
        "weight_decay": 0.05,
        "scheduler_type": "steplr",
        "scheduler_params": {"step_size": 90, "gamma": 0.1},
        "cost_class": 1.0,
        "cost_mask": 5.0,
        "cost_dice": 3.0,
        "weight_dict": {"loss_ce": 1.0, "loss_mask": 5.0, "loss_dice": 3.0},
        "eos_coef": 0.1,
        "lambda_kl": 1.0,
    },
    "tn3k": {
        "num_classes": 1,
        "split_mode": "official_split",
        "seed": 42,
        "img_size": (512, 512),
        "dataset_cls": TN3KDataset,
        "collate_fn": collate_fn_tn3k,
        "default_data_root": "./data/TN3K",
        "lr": 0.0003,
        "batch_size": 32,
        "epochs": 100,
        "weight_decay": 0.05,
        "scheduler_type": "steplr",
        "scheduler_params": {"step_size": 10, "gamma": 0.7},
        "cost_class": 1.0,
        "cost_mask": 5.0,
        "cost_dice": 3.0,
        "weight_dict": {"loss_ce": 1.0, "loss_mask": 5.0, "loss_dice": 3.0},
        "eos_coef": 0.1,
        "lambda_kl": 0.3,
    },
    "busi": {
        "num_classes": 1,
        "split_mode": "5-fold",
        "seed": 42,
        "img_size": (512, 512),
        "dataset_cls": BUSIDataset,
        "collate_fn": collate_fn_busi,
        "default_data_root": "./data/BUSI",
        "lr": 0.0002,
        "batch_size": 32,
        "epochs": 100,
        "weight_decay": 0.05,
        "scheduler_type": "cosine",
        "scheduler_params": {"eta_min": 1e-6},
        "cost_class": 1.0,
        "cost_mask": 5.0,
        "cost_dice": 3.0,
        "weight_dict": {"loss_ce": 1.0, "loss_mask": 5.0, "loss_dice": 3.0},
        "eos_coef": 0.1,
        "lambda_kl": 0.3,
    },
    "synapse": {
        "num_classes": 8,
        "split_mode": "5-fold",
        "seed": 0,
        "img_size": (512, 512),
        "dataset_cls": SynapseDataset,
        "collate_fn": collate_fn_synapse,
        "default_data_root": "./data/Synapse",
        "lr": 0.0002,
        "batch_size": 32,
        "epochs": 100,
        "weight_decay": 0.05,
        "scheduler_type": "steplr",
        "scheduler_params": {"step_size": 90, "gamma": 0.1},
        "cost_class": 1.0,
        "cost_mask": 5.0,
        "cost_dice": 10.0,
        "weight_dict": {"loss_ce": 1.0, "loss_mask": 5.0, "loss_dice": 10.0},
        "eos_coef": 0.01,
        "lambda_kl": 1.0,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evidential Query Segmentation Model Training"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="early_pregnancy",
        choices=list(DATASET_CONFIGS.keys()),
        help="Target dataset for training and validation",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="",
        help="Root directory containing dataset split folders",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Training batch size (None uses dataset default)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Total training epochs (None uses dataset default)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Initial learning rate (None uses dataset default)",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="Optimizer weight decay (None uses dataset default)",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="dinov3_vitb16",
        help="DINO ViT backbone architecture",
    )
    parser.add_argument(
        "--num_queries",
        type=int,
        default=30,
        help="Number of object queries in decoder",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./checkpoints",
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for dataset split (None uses dataset default seed)",
    )
    parser.add_argument(
        "--n_folds", type=int, default=5, help="Number of folds for cross-validation"
    )
    parser.add_argument(
        "--fold_splits_file",
        type=str,
        default="",
        help="Optional path to existing fold_splits.json to guarantee 100 percent identical splits",
    )
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def build_scheduler(optimizer, scheduler_type, scheduler_params, total_epochs):
    if scheduler_type == "steplr":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_params.get("step_size", 10),
            gamma=scheduler_params.get("gamma", 0.85),
        )
    elif scheduler_type == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=scheduler_params.get("eta_min", 1e-6),
        )
    else:
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.85)


def generate_kfold_splits(item_list, n_splits=5, seed=42):
    """
    Generates reproducible K-Fold cross-validation splits.
    scikit-learn KFold with a fixed seed and fixed list ordering is 100% deterministic.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    items = np.array(item_list)
    for train_idx, val_idx in kf.split(items):
        folds.append((items[train_idx].tolist(), items[val_idx].tolist()))
    return folds


def compute_class_outputs(
    pred_logits, use_edl=True, score_threshold=0.5, uncertainty_threshold=0.5
):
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

    ps = np.sum(pred_flat)
    gs = np.sum(gt_flat)

    if ps == 0 and gs == 0:
        dsc = 1.0
    else:
        dsc = float((2 * tp + 1e-8) / (2 * tp + fp + fn + 1e-8))

    return dsc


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


def train_one_epoch(model, criterion, train_loader, optimizer, device, epoch):
    model.train()
    total_loss_accum = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
    for batch in pbar:
        images = batch["images"].to(device)
        targets = [
            {
                k: (
                    v.to(device)
                    if isinstance(v, torch.Tensor)
                    else (
                        torch.from_numpy(v).to(device)
                        if isinstance(v, np.ndarray)
                        else v
                    )
                )
                for k, v in t.items()
            }
            for t in batch["targets"]
        ]

        optimizer.zero_grad()
        class_logits, mask_logits = model(images)

        if isinstance(class_logits, (list, tuple)):
            loss = 0
            for i, (out_cls, out_mask) in enumerate(zip(class_logits, mask_logits)):
                outputs = {"class_logits": out_cls, "mask_logits": out_mask}
                loss_one, _ = criterion(outputs, targets, epoch=epoch)
                loss += 0.5 * loss_one * (i + 1)
        else:
            outputs = {"class_logits": class_logits, "mask_logits": mask_logits}
            loss, _ = criterion(outputs, targets, epoch=epoch)

        loss.backward()
        optimizer.step()

        total_loss_accum += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss_accum / len(train_loader)


@torch.no_grad()
def validate(model, val_loader, device, num_classes):
    model.eval()
    per_class_dsc = {c: [] for c in range(num_classes)}

    for batch in val_loader:
        images = batch["images"].to(device)
        targets = batch["targets"]

        class_logits, mask_logits = model(images)
        if isinstance(class_logits, (list, tuple)):
            class_logits = class_logits[-1]
        if isinstance(mask_logits, (list, tuple)):
            mask_logits = mask_logits[-1]

        pred_prob_mask = mask_logits.sigmoid()
        pred_prob_class_filtered, _ = compute_class_outputs(
            class_logits, use_edl=True, score_threshold=0.5, uncertainty_threshold=0.5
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
            dsc = compute_metrics_single_class_robust(p_c, g_c)
            per_class_dsc[c].append(dsc)

    class_dsc_means = [np.mean(per_class_dsc[c]) for c in range(num_classes)]
    return float(np.mean(class_dsc_means))


def train_single_fold(args, config, train_dataset, val_dataset, fold_name=""):
    num_classes = config["num_classes"]
    img_size = config["img_size"]
    collate_fn = config["collate_fn"]

    lr = args.lr if args.lr is not None else config["lr"]
    batch_size = (
        args.batch_size if args.batch_size is not None else config["batch_size"]
    )
    epochs = args.epochs if args.epochs is not None else config["epochs"]
    weight_decay = (
        args.weight_decay if args.weight_decay is not None else config["weight_decay"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_fn
    )

    model = EarlySegModel(
        model_name=args.backbone,
        img_size=img_size,
        n_classes=num_classes,
        num_queries=args.num_queries,
    ).to(device)

    matcher = HungarianMatcher(
        cost_class=config["cost_class"],
        cost_mask=config["cost_mask"],
        cost_dice=config["cost_dice"],
    )
    criterion = SetCriterion(
        num_classes=num_classes,
        matcher=matcher,
        weight_dict=config["weight_dict"],
        eos_coef=config["eos_coef"],
        lambda_kl=config["lambda_kl"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = build_scheduler(
        optimizer,
        config["scheduler_type"],
        config["scheduler_params"],
        epochs,
    )

    best_val_dice = 0.0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model, criterion, train_loader, optimizer, device, epoch
        )
        scheduler.step()

        val_dice = validate(model, val_loader, device, num_classes)

        print(
            f"{fold_name} Epoch {epoch:03d}/{epochs:03d} | Train Loss: {train_loss:.4f} | Val Mean Dice: {val_dice * 100.0:.2f}%"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            suffix = f"_{fold_name.lower().replace(' ', '_')}" if fold_name else ""
            ckpt_path = os.path.join(args.save_dir, f"{args.dataset}{suffix}_best.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(
                f"  ★ New best model checkpoint saved (Val Dice = {best_val_dice * 100.0:.2f}%): {ckpt_path}"
            )

    print(
        f"\n[{fold_name} Finished] Best Validation Mean Dice: {best_val_dice * 100.0:.2f}%"
    )
    return best_val_dice


def main():
    args = parse_args()
    config = DATASET_CONFIGS[args.dataset]
    seed = args.seed if args.seed is not None else config["seed"]
    set_seed(seed)

    data_root = args.data_root or config["default_data_root"]
    num_classes = config["num_classes"]
    img_size = config["img_size"]
    DatasetCls = config["dataset_cls"]
    split_mode = config["split_mode"]

    print(f"=== Initializing Training Pipeline for Dataset [{args.dataset}] ===")
    print(f"  - Dataset Split Mode  : {split_mode} (Seed = {seed})")
    print(f"  - Number of Classes   : {num_classes}")
    print(f"  - Image Resolution    : {img_size}")
    print(f"  - Backbone Model      : {args.backbone}")

    if split_mode == "official_split":
        train_dataset = DatasetCls(
            root_dir=data_root,
            split="train",
            img_size=img_size,
            num_classes=num_classes,
        )
        val_dataset = DatasetCls(
            root_dir=data_root, split="val", img_size=img_size, num_classes=num_classes
        )
        train_single_fold(
            args, config, train_dataset, val_dataset, fold_name="Official Split"
        )

    elif split_mode == "5-fold":
        # Load from fold_splits_file if explicitly provided
        folds = None
        if args.fold_splits_file and os.path.exists(args.fold_splits_file):
            print(
                f"[INFO] Loading exact pre-saved fold splits from: {args.fold_splits_file}"
            )
            with open(args.fold_splits_file, "r", encoding="utf-8") as f:
                f_data = json.load(f)
                folds = [(item["train"], item["val"]) for item in f_data["folds"]]

        if folds is None:
            if args.dataset == "early_pregnancy":
                list_file = os.path.join(data_root, "all_list.txt")
                if not os.path.exists(list_file):
                    list_file = os.path.join(data_root, "train_list.txt")

                with open(list_file, "r", encoding="utf-8") as f:
                    all_items = [
                        line.strip().split("\t")[0] for line in f if line.strip()
                    ]

                folds = generate_kfold_splits(
                    all_items, n_splits=args.n_folds, seed=seed
                )
            else:  # busi or synapse
                images_dir = os.path.join(data_root, "images")
                if not os.path.exists(images_dir):
                    images_dir = data_root

                all_items = sorted(
                    [
                        f
                        for f in os.listdir(images_dir)
                        if f.endswith((".png", ".jpg", ".npz"))
                    ]
                )
                folds = generate_kfold_splits(
                    all_items, n_splits=args.n_folds, seed=seed
                )

        fold_dices = []
        for fold_idx, (train_items, val_items) in enumerate(folds):
            print(
                f"\n{'='*60}\n 🚀 Running 5-Fold Cross-Validation | Fold {fold_idx+1}/{len(folds)}\n{'='*60}"
            )
            if args.dataset == "early_pregnancy":
                train_dataset = EarlyPregnancyDataset(
                    datapath=data_root,
                    list_filename=(
                        os.path.join(data_root, "all_list.txt")
                        if os.path.exists(os.path.join(data_root, "all_list.txt"))
                        else os.path.join(data_root, "train_list.txt")
                    ),
                    num_class=num_classes,
                    training=True,
                    imgz=img_size,
                )
                train_dataset.file_names = train_items

                val_dataset = EarlyPregnancyDataset(
                    datapath=data_root,
                    list_filename=(
                        os.path.join(data_root, "all_list.txt")
                        if os.path.exists(os.path.join(data_root, "all_list.txt"))
                        else os.path.join(data_root, "train_list.txt")
                    ),
                    num_class=num_classes,
                    training=False,
                    imgz=img_size,
                )
                val_dataset.file_names = val_items
            else:
                train_dataset = DatasetCls(
                    root_dir=data_root,
                    split="train",
                    img_size=img_size,
                    num_classes=num_classes,
                    file_list=train_items,
                )
                val_dataset = DatasetCls(
                    root_dir=data_root,
                    split="val",
                    img_size=img_size,
                    num_classes=num_classes,
                    file_list=val_items,
                )

            fold_dice = train_single_fold(
                args,
                config,
                train_dataset,
                val_dataset,
                fold_name=f"Fold {fold_idx+1}",
            )
            fold_dices.append(fold_dice)

        print(f"\n==========================================================")
        print(f" 🎉 5-Fold Cross-Validation Complete for Dataset [{args.dataset}]:")
        for i, d in enumerate(fold_dices):
            print(f"   - Fold {i+1}: Best Val Dice = {d * 100.0:.2f}%")
        print(f" ★ Overall 5-Fold Mean Dice : {np.mean(fold_dices) * 100.0:.2f}%")
        print(f"==========================================================")


if __name__ == "__main__":
    main()
