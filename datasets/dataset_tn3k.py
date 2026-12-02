# -*- coding: utf-8 -*-
import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class TN3KDataset(Dataset):
    """
    TN3K Thyroid Ultrasound Segmentation Dataset DataLoader matching FetalDinoSeg/datasets_segmodel/dataset_tn3k.py.
    """
    def __init__(
        self,
        root_dir="./data/TN3K",
        split="test-image",
        img_size=(512, 512),
        num_classes=1,
        file_list=None,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.img_size = img_size
        self.num_classes = num_classes

        if split in ["train", "training", "trainval", "trainval-image"]:
            actual_split = "trainval-image"
            is_train = True
        else:
            actual_split = "test-image"
            is_train = False
        self.split = actual_split

        self.img_dir = os.path.join(root_dir, actual_split)
        if not os.path.exists(self.img_dir):
            self.img_dir = os.path.join(root_dir, split)

        self.mask_dir = self.img_dir.replace("-image", "-mask")
        if not os.path.exists(self.mask_dir):
            self.mask_dir = os.path.join(root_dir, split, "masks")

        if os.path.exists(self.img_dir):
            if file_list is not None:
                self.images = file_list
            else:
                self.images = sorted(
                    [f for f in os.listdir(self.img_dir) if f.endswith((".jpg", ".png", ".jpeg"))]
                )
        else:
            self.images = []

        self.transform = self.build_transforms(is_train, img_size)

    def build_transforms(self, is_train, size):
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
                    scale_limit=0.5,
                    shift_limit=0.2,
                    rotate_limit=5,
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
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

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
        orig_gt_masks[0] = (cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32) if os.path.exists(mask_path) else np.zeros((ori_h, ori_w), dtype=np.float32)
        target["orig_gt_masks"] = orig_gt_masks

        return {
            "image": image,
            "target": target,
            "filename": img_name,
        }


def collate_fn_tn3k(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets = [b["target"] for b in batch]
    filenames = [b["filename"] for b in batch]
    return {"images": images, "targets": targets, "filenames": filenames}
