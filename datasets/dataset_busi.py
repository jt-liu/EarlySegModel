# -*- coding: utf-8 -*-
import os
import glob
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class BUSIDataset(Dataset):
    """
    Dataset_BUSI_with_GT DataLoader matching FetalDinoSeg/datasets_segmodel/dataset_busi.py.
    Supports benign/malignant subfolders, multi-mask merging, images/masks subfolders, and KFold split lists.
    """
    CLASS_MAP = {'benign': 0, 'malignant': 1}

    def __init__(
        self,
        root_dir="./data/BUSI",
        split="val",
        img_size=(512, 512),
        num_classes=1,
        file_list=None,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.num_classes = num_classes
        self.is_train = (split == "train" or split == "training")

        self.images_dir = os.path.join(root_dir, "images")
        self.masks_dir = os.path.join(root_dir, "masks")

        if os.path.exists(self.images_dir) and os.path.exists(self.masks_dir):
            self.mode_folder = False
            if file_list is not None:
                self.file_names = file_list
            else:
                s_dir = os.path.join(root_dir, split, "images") if os.path.exists(os.path.join(root_dir, split, "images")) else self.images_dir
                self.file_names = sorted([f for f in os.listdir(s_dir) if f.endswith((".png", ".jpg"))])
        else:
            self.mode_folder = True
            if file_list is not None:
                self.samples = file_list
            else:
                self.samples = self._scan_all_samples()

        self.transform = self._build_transforms(self.is_train, img_size)

    def _scan_all_samples(self):
        samples = []
        for cls_name in ['benign', 'malignant']:
            cls_dir = os.path.join(self.root_dir, cls_name)
            if not os.path.exists(cls_dir):
                continue
            all_pngs = glob.glob(os.path.join(cls_dir, "*.png"))
            img_paths = [p for p in all_pngs if "_mask" not in os.path.basename(p)]
            for img_p in sorted(img_paths):
                fname = os.path.basename(img_p)
                samples.append((cls_name, fname))
        return samples

    def _build_transforms(self, is_train, size):
        if isinstance(size, int):
            target_h, target_w = size, size
        else:
            target_h, target_w = size
        max_size = max(target_h, target_w)

        if is_train:
            return A.Compose([
                A.LongestMaxSize(max_size=max_size),
                A.PadIfNeeded(
                    min_height=target_h,
                    min_width=target_w,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                    mask_value=0,
                ),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.ShiftScaleRotate(
                    scale_limit=0.3,
                    shift_limit=0.2,
                    rotate_limit=10,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                    mask_value=0,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.3, contrast_limit=0.3, p=0.7
                ),
                A.HueSaturationValue(p=0.2),
                A.GaussNoise(var_limit=(5.0, 15.0), p=0.2),
                A.ISONoise(p=0.2),
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.LongestMaxSize(max_size=max_size),
                A.PadIfNeeded(
                    min_height=target_h,
                    min_width=target_w,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                    mask_value=0,
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.samples) if getattr(self, 'mode_folder', False) else len(self.file_names)

    def __getitem__(self, idx):
        if getattr(self, 'mode_folder', False):
            item = self.samples[idx]
            if isinstance(item, (list, tuple)):
                cls_name, fname = item
                img_path = os.path.join(self.root_dir, cls_name, fname)
                base_name = os.path.splitext(fname)[0]
                mask_pattern = os.path.join(self.root_dir, cls_name, f"{base_name}_mask*.png")
                mask_paths = glob.glob(mask_pattern)
            else:
                img_path = os.path.join(self.images_dir, item)
                mask_paths = [os.path.join(self.masks_dir, item)]
                fname = item

            image = cv2.imread(img_path)
            if image is None:
                image = np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ori_h, ori_w = image.shape[:2]

            combined_mask = np.zeros((ori_h, ori_w), dtype=np.uint8)
            for mp in mask_paths:
                m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    combined_mask = np.maximum(combined_mask, (m > 127).astype(np.uint8))
            mask = combined_mask

        else:
            fname = self.file_names[idx]
            img_path = os.path.join(self.images_dir, fname)
            mask_path = os.path.join(self.masks_dir, fname)

            image = cv2.imread(img_path)
            if image is None:
                image = np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ori_h, ori_w = image.shape[:2]

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros((ori_h, ori_w), dtype=np.uint8)
            else:
                mask = (mask > 127).astype(np.uint8)

        augmented = self.transform(image=image, mask=mask)
        image = augmented["image"]
        mask = augmented["mask"]

        mask_np = mask.numpy()
        obj_ids = np.unique(mask_np)
        obj_ids = obj_ids[obj_ids > 0]

        masks = []
        labels = []

        if len(obj_ids) == 0:
            target = {
                "masks": torch.zeros((0, image.shape[1], image.shape[2]), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "ori_shape": (ori_h, ori_w),
            }
        else:
            masks.append(torch.from_numpy((mask_np == 1).astype(np.float32)))
            labels.append(0)
            target = {
                "masks": torch.stack(masks, dim=0).float(),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "ori_shape": (ori_h, ori_w),
            }

        orig_gt_masks = np.zeros((1, ori_h, ori_w), dtype=np.float32)
        orig_gt_masks[0] = mask.astype(np.float32) if isinstance(mask, np.ndarray) else mask.numpy().astype(np.float32)
        target["orig_gt_masks"] = orig_gt_masks

        return {
            "image": image,
            "target": target,
            "filename": fname,
        }


def collate_fn_busi(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets = [b["target"] for b in batch]
    filenames = [b["filename"] for b in batch]
    return {"images": images, "targets": targets, "filenames": filenames}
