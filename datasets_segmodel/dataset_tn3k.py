import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2


class TN3KDataset(Dataset):
    def __init__(self, root_dir, split='trainval-image', img_size=512):
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size

        self.img_dir = os.path.join(root_dir, split)
        self.mask_dir = self.img_dir.replace('-image', '-mask')

        self.images = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])

        self.transform = self.build_transforms(split == 'trainval-image', img_size)

    def build_transforms(self, is_train, size):
        if isinstance(size, int):
            target_h, target_w = size, size
        else:
            target_h, target_w = size
        max_size = max(target_h, target_w)

        if is_train:
            return A.Compose([
                A.LongestMaxSize(max_size=max_size),
                A.PadIfNeeded(min_height=target_h, min_width=target_w,
                              border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(scale_limit=0.3,
                                   shift_limit=0.2,
                                   rotate_limit=15,
                                   border_mode=cv2.BORDER_CONSTANT,
                                   value=0, mask_value=0, p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.HueSaturationValue(p=0.5),
                A.GaussNoise(var_limit=(5.0, 20.0), p=0.2),
                A.ISONoise(p=0.2),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.LongestMaxSize(max_size=max_size),
                A.PadIfNeeded(min_height=target_h, min_width=target_w,
                              border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)

        mask_name = img_name
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        _, mask = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)

        augmented = self.transform(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']

        one_hot_mask = F.one_hot(mask.long(), 2).permute(2, 0, 1).float()

        mask_np = mask.numpy()
        obj_ids = np.unique(mask_np)
        obj_ids = obj_ids[obj_ids > 0]

        masks = []
        labels = []

        if len(obj_ids) == 0:
            target = {
                'masks': torch.zeros((0, image.shape[1], image.shape[2]), dtype=torch.float32),

                'one_hot_masks': one_hot_mask,
                'labels': torch.zeros((0,), dtype=torch.int64),
                'orig_size': torch.as_tensor([image.shape[1], image.shape[2]])
            }
        else:
            masks.append(mask)
            labels.append(0)

            target = {
                'masks': torch.stack(masks, dim=0).float(),
                'one_hot_masks': one_hot_mask,
                'labels': torch.tensor(labels, dtype=torch.int64),
                'orig_size': torch.as_tensor([image.shape[1], image.shape[2]])
            }
        return {
            "image": image,
            "targets": target
        }
