# -*- coding: utf-8 -*-
import os
import cv2
import json
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A


class EarlyPregnancyDataset(Dataset):
    """
    Early Pregnancy Ultrasound Dataset DataLoader.
    Reads images via np.fromfile + cv2.imdecode and annotations via annotations.json.
    Preserves original aspect ratio via LongestMaxSize + PadIfNeeded.
    """
    def __init__(
        self,
        datapath="./data/early_pregnancy",
        list_filename="./data/early_pregnancy/val_list.txt",
        num_class=3,
        training=True,
        imgz=(512, 512),
        keep_aspect_ratio=True,
    ):
        super().__init__()
        self.datapath = datapath
        self.num_class = num_class
        self.training = training
        self.imgz = imgz
        self.keep_aspect_ratio = keep_aspect_ratio

        with open(list_filename, "r", encoding="utf-8") as f:
            self.file_names = [line.strip().split("\t")[0] for line in f if line.strip()]

        json_path = os.path.join(datapath, "annotations.json")
        if not os.path.exists(json_path):
            json_path = os.path.join(os.path.dirname(datapath), "annotations.json")

        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                self.ori_json = json.load(f)
        else:
            self.ori_json = None

        self.name2class = {"妊娠囊": 0, "卵黄囊": 1, "胚芽": 2}

        target_h, target_w = imgz
        max_size = max(target_h, target_w)

        if keep_aspect_ratio:
            base_resize = [
                A.LongestMaxSize(max_size=max_size),
                A.PadIfNeeded(
                    min_height=target_h,
                    min_width=target_w,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                    mask_value=0,
                ),
            ]
        else:
            base_resize = [A.Resize(height=target_h, width=target_w)]

        self.strong_aug = getattr(self, "strong_aug", False)

        if self.training:
            if self.strong_aug:
                self.transform = A.Compose(
                    base_resize + [
                        A.HorizontalFlip(p=0.5),
                        A.VerticalFlip(p=0.5),
                        A.ShiftScaleRotate(
                            scale_limit=0.3,
                            shift_limit=0.2,
                            rotate_limit=15,
                            border_mode=cv2.BORDER_CONSTANT,
                            value=0,
                            mask_value=0,
                            p=0.5,
                        ),
                        A.RandomBrightnessContrast(p=0.5),
                        A.HueSaturationValue(p=0.5),
                        A.GaussNoise(var_limit=(5.0, 20.0), p=0.2),
                        A.ISONoise(p=0.2),
                        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                        ToTensorV2(),
                    ]
                )
            else:
                self.transform = A.Compose(
                    base_resize + [
                        A.HorizontalFlip(p=0.5),
                        A.VerticalFlip(p=0.5),
                        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                        ToTensorV2(),
                    ]
                )
        else:
            self.transform = A.Compose(
                base_resize + [
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2(),
                ]
            )

    def __len__(self):
        return len(self.file_names)

    def _read_image(self, img_path):
        if not os.path.exists(img_path):
            return None
        try:
            np_data = np.fromfile(img_path, dtype=np.uint8)
            img = cv2.imdecode(np_data, cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
        except Exception:
            return None

    def __getitem__(self, idx):
        fname = self.file_names[idx]

        candidates = [
            os.path.join(self.datapath, fname),
            os.path.join(self.datapath, "images", fname),
            os.path.join(self.datapath, "Data", fname),
        ]

        image = None
        for cand in candidates:
            if os.path.exists(cand):
                image = self._read_image(cand)
                if image is not None:
                    break

        if image is None:
            image = np.zeros((self.imgz[0], self.imgz[1], 3), dtype=np.uint8)

        h, w = image.shape[0], image.shape[1]

        # Build Multi-Label GT Mask per class
        gt_masks = np.zeros((h, w, self.num_class), dtype=np.uint8)

        if self.ori_json is not None and "annotations" in self.ori_json and fname in self.ori_json["annotations"]:
            annotations = self.ori_json["annotations"][fname]["annotations"]
            for annotation in annotations:
                if annotation.get("type") == 4 and annotation.get("name") in self.name2class:
                    cls_id = self.name2class[annotation["name"]]
                    if cls_id < self.num_class and len(annotation.get("vertex", [])) > 2:
                        contours = []
                        for pt in annotation["vertex"]:
                            ptx = np.clip(round(pt[0]), 0, w - 1)
                            pty = np.clip(round(pt[1]), 0, h - 1)
                            contours.append([ptx, pty])
                        tmp_mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(tmp_mask, [np.array(contours)], 1)
                        gt_masks[:, :, cls_id] = np.maximum(gt_masks[:, :, cls_id], tmp_mask)

        augmented = self.transform(image=image, mask=gt_masks)
        image = augmented["image"]
        mask = augmented["mask"]

        image = torch.from_numpy(image).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).permute(2, 0, 1).float()

        labels = []
        masks = []
        for cls_id in range(self.num_class):
            cls_mask = mask[cls_id]
            if cls_mask.sum() > 0:
                labels.append(cls_id)
                masks.append(cls_mask)

        if len(labels) == 0:
            labels = torch.tensor([], dtype=torch.int64)
            masks = torch.zeros((0, self.imgz[0], self.imgz[1]), dtype=torch.float32)
        else:
            labels = torch.tensor(labels, dtype=torch.int64)
            masks = torch.stack(masks, dim=0)

        collapsed_mask = np.zeros((h, w), dtype=np.uint8)
        for c in range(self.num_class):
            collapsed_mask[gt_masks[:, :, c] == 1] = c + 1

        target = {
            "labels": labels,
            "masks": masks,
            "orig_gt_masks": gt_masks.transpose(2, 0, 1).astype(np.float32),
            "orig_mask": collapsed_mask,
            "ori_shape": (h, w),
        }
        return {"image": image, "target": target, "filename": fname}


def collate_fn_early_pregnancy(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets = [b["target"] for b in batch]
    filenames = [b["filename"] for b in batch]
    return {"images": images, "targets": targets, "filenames": filenames}


SegModelDataset = EarlyPregnancyDataset
