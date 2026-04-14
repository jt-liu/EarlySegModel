import os
import cv2
import json
import torch
import random
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

from .data_io import read_all_lines


class SegModelDataset(Dataset):
    def __init__(self, datapath, list_filename, num_class, training, imgz, fg_crop_prob=0.5):
        self.datapath = datapath
        self.image_filenames = self.load_path(list_filename)
        self.num_class = num_class
        self.training = training
        self.image_size = imgz
        self.fg_crop_prob = fg_crop_prob
        self.ori_json = json.load(open(os.path.join(datapath, 'annotations.json'), 'r', encoding='utf-8'))
        self.name2class = {'妊娠囊': 0, '卵黄囊': 1, '胚芽': 2}

        target_h, target_w = imgz
        max_size = max(target_h, target_w)

        if self.training:
            self.transform = A.Compose([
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
            self.transform = A.Compose([
                A.LongestMaxSize(max_size=max_size),
                A.PadIfNeeded(min_height=target_h, min_width=target_w,
                              border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])

    def load_path(self, list_filename):
        lines = read_all_lines(list_filename)
        splits = [line.split('\t') for line in lines]
        images = [x[0] for x in splits]
        return images

    def load_data(self, filename):
        img_path = os.path.join(self.datapath, filename)
        np_img = np.fromfile(img_path, dtype=np.uint8)
        if len(np_img) == 0:
            print(f"Empty image: {img_path}")

            return np.zeros((100, 100, 3), np.uint8), np.zeros((100, 100, 0), np.uint8), []

        ori_img = cv2.imdecode(np_img, cv2.IMREAD_UNCHANGED)

        if len(ori_img.shape) == 2:
            ori_img = cv2.cvtColor(ori_img, cv2.COLOR_GRAY2BGR)
        elif ori_img.shape[-1] == 4:
            ori_img = cv2.cvtColor(ori_img, cv2.COLOR_BGRA2BGR)

        ori_img = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)

        h, w = ori_img.shape[0], ori_img.shape[1]

        instance_masks = []
        instance_labels = []

        if filename in self.ori_json['annotations']:
            annotations = self.ori_json['annotations'][filename]['annotations']
            for annotation in annotations:
                if annotation['type'] == 4 and annotation['name'] in self.name2class:
                    cls_id = self.name2class[annotation['name']]

                    if len(annotation['vertex']) > 2:

                        contours = []
                        for pt in annotation['vertex']:
                            ptx, pty = round(pt[0]), round(pt[1])
                            ptx = np.clip(ptx, 0, w - 1)
                            pty = np.clip(pty, 0, h - 1)
                            contours.append([ptx, pty])

                        tmp_mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(tmp_mask, [np.array(contours)], 1)

                        instance_masks.append(tmp_mask)
                        instance_labels.append(cls_id)

        if len(instance_masks) > 0:
            stacked_masks = np.stack(instance_masks, axis=-1)
        else:
            stacked_masks = np.zeros((h, w, 0), dtype=np.uint8)

        return ori_img, stacked_masks, instance_labels

    def mixed_crop(self, img, stacked_masks):
        h, w = img.shape[:2]
        if h < 8 or w < 8:
            return img, stacked_masks

        crop_h = int(h * random.uniform(0.8, 1.0))
        crop_w = int(w * random.uniform(0.8, 1.0))

        has_fg = stacked_masks.shape[2] > 0 and stacked_masks.any()
        if has_fg and random.random() < self.fg_crop_prob:
            ys, xs = np.where(stacked_masks.any(axis=-1))
            min_y, max_y, min_x, max_x = ys.min(), ys.max(), xs.min(), xs.max()

            crop_h = min(max(crop_h, int((max_y - min_y) * 1.2)), h)
            crop_w = min(max(crop_w, int((max_x - min_x) * 1.2)), w)

            cy, cx = (min_y + max_y) // 2, (min_x + max_x) // 2
            top = cy - crop_h // 2 + int(crop_h * random.uniform(-0.1, 0.1))
            left = cx - crop_w // 2 + int(crop_w * random.uniform(-0.1, 0.1))
        else:
            crop_h = min(crop_h, h)
            crop_w = min(crop_w, w)
            top = random.randint(0, max(0, h - crop_h))
            left = random.randint(0, max(0, w - crop_w))

        top = max(0, min(top, h - crop_h))
        left = max(0, min(left, w - crop_w))

        return img[top:top + crop_h, left:left + crop_w], stacked_masks[top:top + crop_h, left:left + crop_w]

    def __getitem__(self, index):
        img, stacked_masks, labels = self.load_data(self.image_filenames[index])

        labels = torch.tensor(labels, dtype=torch.int64)
        ori_h, ori_w = img.shape[:2]

        if self.training and random.random() > 0.5:
            img, stacked_masks = self.mixed_crop(img, stacked_masks)

        target_h, target_w = self.image_size

        num_instances = stacked_masks.shape[-1] if len(stacked_masks.shape) == 3 else 0
        masks = [stacked_masks[:, :, i] for i in range(num_instances)]

        transformed = self.transform(image=img, masks=masks)
        img_tensor = transformed['image']
        transformed_masks = transformed['masks']

        if len(transformed_masks) > 0:
            masks_tensor = torch.stack(transformed_masks, dim=0).float()
        else:
            masks_tensor = torch.zeros((0, target_h, target_w), dtype=torch.float32)

        target = {
            "labels": labels,
            "masks": masks_tensor,
            "orig_size": torch.as_tensor([ori_h, ori_w]),
            "size": torch.as_tensor([target_h, target_w])
        }

        if len(labels) == 0:
            target["labels"] = torch.zeros(0, dtype=torch.int64)

        return {
            "image": img_tensor,
            "targets": target
        }

    def __len__(self):
        return len(self.image_filenames)


def collate_fn(batch):
    images = []
    targets = []
    for b in batch:
        images.append(b['image'])
        targets.append(b['targets'])

    images = torch.stack(images, dim=0)

    return {
        "images": images,
        "targets": targets
    }


if __name__ == '__main__':
    from torch.utils.data import DataLoader

    dataset = SegModelDataset(
        datapath=r'./Data',
        list_filename=r'./list.txt',
        num_class=3,
        training=True,
        imgz=(320, 448),
        fg_crop_prob=0.7
    )

    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

    for batch in loader:
        imgs = batch['images']
        tgts = batch['targets']
        print(f"Image Batch Shape: {imgs.shape}")
        print(f"Target 0 Labels: {tgts[0]['labels']}")
        print(f"Target 0 Masks Shape: {tgts[0]['masks'].shape}")
        break
