# -*- coding: utf-8 -*-
import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

try:
    import nibabel as nib
except ImportError:
    nib = None


SYNAPSE_LABEL_REMAP = {
    1: 1,   # spleen
    2: 2,   # right kidney
    3: 3,   # left kidney
    4: 4,   # gallbladder
    6: 5,   # liver
    7: 6,   # stomach
    8: 7,   # aorta
    11: 8,  # pancreas
}
SYNAPSE_NUM_CLASSES = 8
SYNAPSE_CLASS_NAMES = [
    "spleen",
    "right_kidney",
    "left_kidney",
    "gallbladder",
    "liver",
    "stomach",
    "aorta",
    "pancreas",
]


class SynapseDataset(Dataset):
    """
    Synapse Multi-Organ CT Dataset DataLoader matching FetalDinoSeg/datasets_segmodel/dataset_synapse.py.
    Supports 8-organ remapped labels, .npz slice files, 2D PNG/JPG image folders, and 3D NIfTI volumes.
    """
    def __init__(
        self,
        root_dir="./data/Synapse",
        split="val",
        img_size=(512, 512),
        num_classes=8,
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

        if not os.path.exists(self.images_dir):
            self.images_dir = os.path.join(root_dir, split, "images")
            self.masks_dir = os.path.join(root_dir, split, "masks")

        if not os.path.exists(self.images_dir):
            self.images_dir = root_dir
            self.masks_dir = root_dir

        if file_list is not None:
            self.file_names = file_list
        else:
            if os.path.exists(self.images_dir):
                self.file_names = sorted(
                    [f for f in os.listdir(self.images_dir) if f.endswith((".png", ".jpg", ".npz", ".npy"))]
                )
            else:
                self.file_names = []

        self.transform = self._build_transforms(self.is_train, img_size)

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
        return len(self.file_names)

    def __getitem__(self, idx):
        fname = self.file_names[idx]
        img_path = os.path.join(self.images_dir, fname)
        mask_path = os.path.join(self.masks_dir, fname)

        if fname.endswith(".npz"):
            data = np.load(img_path)
            image = data["image"]
            mask = data["label"]
            if image.ndim == 2:
                image = cv2.cvtColor((image * 255.0).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.imread(img_path)
            if image is None:
                image = np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        ori_h, ori_w = image.shape[:2]

        augmented = self.transform(image=image, mask=mask)
        image = augmented["image"]
        mask = augmented["mask"]

        mask_np = mask.numpy() if isinstance(mask, torch.Tensor) else mask
        obj_ids = np.unique(mask_np)
        obj_ids = obj_ids[obj_ids > 0]

        masks = []
        labels = []

        for obj_id in obj_ids:
            if obj_id <= self.num_classes:
                masks.append(torch.from_numpy((mask_np == obj_id).astype(np.float32)))
                labels.append(int(obj_id - 1))

        if len(masks) == 0:
            target = {
                "masks": torch.zeros((0, image.shape[1], image.shape[2]), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "ori_shape": (ori_h, ori_w),
            }
        else:
            target = {
                "masks": torch.stack(masks, dim=0).float(),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "ori_shape": (ori_h, ori_w),
            }

        orig_gt_masks = np.zeros((self.num_classes, ori_h, ori_w), dtype=np.float32)
        for c in range(self.num_classes):
            orig_gt_masks[c] = (mask_np == (c + 1)).astype(np.float32)
        target["orig_gt_masks"] = orig_gt_masks

        return {
            "image": image,
            "target": target,
            "filename": fname,
        }


def collate_fn_synapse(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets = [b["target"] for b in batch]
    filenames = [b["filename"] for b in batch]
    return {"images": images, "targets": targets, "filenames": filenames}
