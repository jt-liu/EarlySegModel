# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

try:
    import nibabel as nib
except ImportError:
    nib = None

import torch.nn.functional as F


class ACDCDataset(Dataset):
    """
    ACDC Cardiac MRI Dataset DataLoader matching FetalDinoSeg/datasets_segmodel/dataset_acdc.py.
    """
    def __init__(self, root_dir, split="train", img_size=512, num_classes=3, file_list=None):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.num_classes = num_classes
        self.is_train = (split == "train" or split == "training")

        if self.is_train:
            self.data_dir = os.path.join(root_dir, "training")
            if not os.path.exists(self.data_dir):
                self.data_dir = os.path.join(root_dir, "train")
        else:
            self.data_dir = os.path.join(root_dir, "testing")
            if not os.path.exists(self.data_dir):
                self.data_dir = os.path.join(root_dir, "test")
            if not os.path.exists(self.data_dir):
                self.data_dir = os.path.join(root_dir, "val")

        if not os.path.exists(self.data_dir):
            self.data_dir = root_dir

        if not os.path.exists(self.data_dir):
            print(f"Warning: Data directory not found: {self.data_dir}")
            self.slices = []
        else:
            self.slices = self._extract_slices()

        self.transform = self._get_transform()

    def _extract_slices(self):
        if nib is None:
            return []

        slices = []
        patient_items = os.listdir(self.data_dir)
        patient_dirs = [os.path.join(self.data_dir, p) for p in patient_items if os.path.isdir(os.path.join(self.data_dir, p))]
        if len(patient_dirs) == 0:
            patient_dirs = [self.data_dir]

        for patient_dir in patient_dirs:
            patient_id = os.path.basename(patient_dir)
            for file_name in os.listdir(patient_dir):
                if file_name.endswith("_gt.nii.gz"):
                    gt_path = os.path.join(patient_dir, file_name)
                    img_path = gt_path.replace("_gt.nii.gz", ".nii.gz")
                elif file_name.endswith("_gt.nii"):
                    gt_path = os.path.join(patient_dir, file_name)
                    img_path = gt_path.replace("_gt.nii", ".nii")
                else:
                    continue

                if os.path.exists(img_path):
                    try:
                        img_nii = nib.load(img_path)
                        num_slices = img_nii.shape[2]
                        for z in range(num_slices):
                            slices.append({
                                "img_path": img_path,
                                "gt_path": gt_path,
                                "slice_idx": z,
                                "patient": patient_id,
                                "frame": file_name,
                            })
                    except Exception as e:
                        print(f"Error reading {img_path}: {e}")
        return slices

    def _get_transform(self):
        if isinstance(self.img_size, (tuple, list)):
            target_h, target_w = self.img_size
            max_size = max(self.img_size)
        else:
            target_h = target_w = max_size = int(self.img_size)

        if self.is_train:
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
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(
                    scale_limit=0.3,
                    shift_limit=0.2,
                    rotate_limit=10,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0,
                    mask_value=0,
                    p=0.5,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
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
        return len(self.slices)

    def __getitem__(self, idx):
        slice_info = self.slices[idx]

        img_vol = nib.load(slice_info["img_path"]).get_fdata()
        gt_vol = nib.load(slice_info["gt_path"]).get_fdata()

        z = slice_info["slice_idx"]
        image = img_vol[:, :, z]
        mask = gt_vol[:, :, z]

        p1, p99 = np.percentile(img_vol, (1, 99))
        image = np.clip(image, p1, p99)
        if p99 > p1:
            image = (image - p1) / (p99 - p1) * 255.0
        else:
            image = image * 0
        image = image.astype(np.uint8)

        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        ori_h, ori_w = image.shape[:2]

        if isinstance(self.img_size, int):
            max_size = self.img_size
        else:
            max_size = max(self.img_size)
        scale = max_size / max(ori_h, ori_w)
        scaled_h = int(round(ori_h * scale))
        scaled_w = int(round(ori_w * scale))

        mask = mask.astype(np.uint8)

        augmented = self.transform(image=image, mask=mask)
        image = augmented["image"]
        mask = augmented["mask"]

        one_hot_mask = F.one_hot(mask.long(), num_classes=4).permute(2, 0, 1).float()

        mask_np = mask.numpy()
        obj_ids = np.unique(mask_np)
        obj_ids = obj_ids[obj_ids > 0]

        masks = []
        labels = []

        if len(obj_ids) == 0:
            target = {
                "masks": torch.zeros((0, image.shape[1], image.shape[2]), dtype=torch.float32),
                "one_hot_masks": one_hot_mask,
                "labels": torch.zeros((0,), dtype=torch.int64),
                "orig_size": torch.as_tensor([ori_h, ori_w]),
                "scaled_size": torch.as_tensor([scaled_h, scaled_w]),
                "size": torch.as_tensor([image.shape[1], image.shape[2]]),
                "ori_shape": (ori_h, ori_w),
            }
        else:
            for obj_id in obj_ids:
                masks.append(torch.from_numpy((mask_np == obj_id).astype(np.uint8)))
                labels.append(obj_id - 1)

            target = {
                "masks": torch.stack(masks, dim=0).float(),
                "one_hot_masks": one_hot_mask,
                "labels": torch.tensor(labels, dtype=torch.int64),
                "orig_size": torch.as_tensor([ori_h, ori_w]),
                "scaled_size": torch.as_tensor([scaled_h, scaled_w]),
                "size": torch.as_tensor([image.shape[1], image.shape[2]]),
                "ori_shape": (ori_h, ori_w),
            }

        orig_gt_masks = np.zeros((self.num_classes, ori_h, ori_w), dtype=np.float32)
        for c in range(self.num_classes):
            orig_gt_masks[c] = (mask_vol_c if 'mask_vol_c' in locals() else (gt_vol[:, :, z] == (c + 1))).astype(np.float32)
        target["orig_gt_masks"] = orig_gt_masks

        frame = slice_info["frame"]
        if frame.endswith("_gt.nii.gz"):
            base_frame = frame.replace("_gt.nii.gz", "")
        else:
            base_frame = frame.replace("_gt.nii", "")

        filename = f"{slice_info['patient']}_{base_frame}_slice{z:02d}.png"
        return {
            "image": image,
            "target": target,
            "filename": filename,
            "slice_info": slice_info,
        }


def collate_fn_acdc(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    targets = [b["target"] for b in batch]
    filenames = [b["filename"] for b in batch]
    return {"images": images, "targets": targets, "filenames": filenames}
