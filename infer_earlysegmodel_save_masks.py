import os
import sys
import gc
import cv2
import argparse
import numpy as np
from tqdm import tqdm

import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.append("..")

from models.EarlySegModel import EarlySegModel

CLASS_NAMES = ["妊娠囊", "卵黄囊", "胚芽"]
NAME2SAVE = {
    "妊娠囊": "gs",
    "卵黄囊": "ys",
    "胚芽": "crl"
}


def list_images_recursive(root_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    image_paths = []
    for cur_root, _, files in os.walk(root_dir):
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext in exts:
                image_paths.append(os.path.join(cur_root, fn))
    image_paths.sort()
    return image_paths


def imread_unicode(img_path):
    np_img = np.fromfile(img_path, dtype=np.uint8)
    if len(np_img) == 0:
        raise ValueError(f"Empty image file: {img_path}")

    img = cv2.imdecode(np_img, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to decode image: {img_path}")

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif len(img.shape) == 3 and img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def imwrite_unicode(save_path, img):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ext = os.path.splitext(save_path)[1]
    if ext == "":
        ext = ".png"
        save_path = save_path + ext

    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {save_path}")
    buf.tofile(save_path)


def strip_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


def clean_state_dict_for_loading(state_dict):
    cleaned = {}
    for k, v in state_dict.items():

        if k.startswith("module."):
            k = k[7:]

        if k.endswith("total_ops") or k.endswith("total_params"):
            continue

        cleaned[k] = v
    return cleaned


def load_ckpt_flexible(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict):
        if "model" in ckpt:
            state_dict = ckpt["model"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    state_dict = strip_module_prefix(state_dict)
    state_dict = clean_state_dict_for_loading(state_dict)

    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    print(f"[Load] {ckpt_path}")
    print(f"  Missing keys   : {len(missing)}")
    print(f"  Unexpected keys: {len(unexpected)}")


def preprocess_image(img_rgb, input_size=(512, 512)):
    ori_h, ori_w = img_rgb.shape[:2]
    target_h, target_w = input_size
    max_size = max(target_h, target_w)

    transform = A.Compose([
        A.LongestMaxSize(max_size=max_size),
        A.PadIfNeeded(min_height=target_h, min_width=target_w,
                      border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

    transformed = transform(image=img_rgb)
    img_tensor = transformed['image'].unsqueeze(0)

    scale = max_size / max(ori_h, ori_w)
    if scale == 1.0:
        new_h, new_w = ori_h, ori_w
    else:
        new_h, new_w = int(round(ori_h * scale)), int(round(ori_w * scale))

    pad_top = max(0, target_h - new_h) // 2
    pad_left = max(0, target_w - new_w) // 2

    meta = {
        "ori_h": ori_h,
        "ori_w": ori_w,
        "input_h": target_h,
        "input_w": target_w,
        "new_h": new_h,
        "new_w": new_w,
        "pad_top": pad_top,
        "pad_left": pad_left,
    }
    return img_tensor, meta


def recover_binary_masks_to_original(binary_masks, meta):
    if isinstance(binary_masks, torch.Tensor):
        binary_masks = binary_masks.detach().cpu().numpy()

    new_h = meta["new_h"]
    new_w = meta["new_w"]
    ori_h = meta["ori_h"]
    ori_w = meta["ori_w"]
    pad_top = meta["pad_top"]
    pad_left = meta["pad_left"]

    binary_masks = binary_masks[:, pad_top: pad_top + new_h, pad_left: pad_left + new_w]

    out = []
    for c in range(binary_masks.shape[0]):
        m = cv2.resize(binary_masks[c].astype(np.uint8), (ori_w, ori_h), interpolation=cv2.INTER_LINEAR)
        out.append(m)

    out = np.stack(out, axis=0)
    return out


def normalize_model_outputs(model_output):
    if not isinstance(model_output, (list, tuple)) or len(model_output) != 2:
        raise ValueError(
            "Expected model output to be (pred_logits, pred_masks) or (all_outputs_class, all_outputs_mask)")

    pred_logits, pred_masks = model_output

    if isinstance(pred_logits, (list, tuple)):
        pred_logits = pred_logits[-1]
    if isinstance(pred_masks, (list, tuple)):
        pred_masks = pred_masks[-1]

    if pred_logits.ndim != 3:
        raise ValueError(f"pred_logits shape error: {pred_logits.shape}")
    if pred_masks.ndim != 4:
        raise ValueError(f"pred_masks shape error: {pred_masks.shape}")

    return pred_logits, pred_masks


@torch.no_grad()
def get_semantic_prob(model, images, num_class, uncertainty_threshold, score_threshold):
    pred_logits, pred_masks = normalize_model_outputs(model(images))

    H, W = images.shape[-2:]

    pred_prob_mask = F.interpolate(
        pred_masks, size=(H, W), mode="bilinear", align_corners=False
    )
    pred_prob_mask = pred_prob_mask.sigmoid()

    evidence = F.softplus(pred_logits)
    alpha = evidence + 1
    S = torch.sum(alpha, dim=-1, keepdim=True)
    pred_prob_class = alpha / S
    K_total = pred_logits.shape[-1]
    uncertainty = K_total / S

    pred_prob_class_nopad = pred_prob_class[:, :, :-1]

    max_scores, _ = pred_prob_class_nopad.max(dim=-1, keepdim=True)
    keep_indices = (max_scores > score_threshold) & (uncertainty < uncertainty_threshold)

    pred_prob_class_filtered = pred_prob_class_nopad * keep_indices.float()

    semantic_prob = torch.einsum("bnk,bnhw->bkhw", pred_prob_class_filtered, pred_prob_mask)
    return semantic_prob


@torch.no_grad()
def infer_single_image(
        model,
        img_rgb,
        input_size=(512, 512),
        num_class=3,
        uncertainty_threshold=0.5,
        score_threshold=0.5
):
    img_tensor, meta = preprocess_image(img_rgb, input_size=input_size)
    device = next(model.parameters()).device
    img_tensor = img_tensor.to(device)

    prob_orig = get_semantic_prob(
        model, img_tensor, num_class=num_class,
        uncertainty_threshold=uncertainty_threshold,
        score_threshold=score_threshold
    )

    semantic_prob = prob_orig

    semantic_binary = (semantic_prob > 0.5).float()
    semantic_binary = semantic_binary[0]

    semantic_binary = recover_binary_masks_to_original(semantic_binary, meta)
    semantic_binary = (semantic_binary > 0).astype(np.uint8) * 255

    return semantic_binary


def save_masks_and_image(
        src_img_path,
        img_rgb,
        pred_binary_masks,
        image_root,
        save_root,
        model_name
):
    rel_path = os.path.relpath(src_img_path, image_root)
    rel_no_ext = os.path.splitext(rel_path)[0]

    model_save_dir = os.path.join(save_root, model_name)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        save_tag = NAME2SAVE[cls_name]
        save_path = os.path.join(str(model_save_dir), f"{rel_no_ext}_{save_tag}.png")
        imwrite_unicode(save_path, pred_binary_masks[cls_idx])


def inject_lora_to_dino(model, r=16, lora_alpha=16):
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        raise ImportError("Please install peft to use LoRA: pip install peft")

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=["qkv", "proj", "fc1", "fc2", "mlp.fc1", "mlp.fc2"],
        lora_dropout=0.1,
        bias="none",
    )
    print("Injecting LoRA into dino_backbone...")
    model.dino_backbone = get_peft_model(model.dino_backbone, config)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Inference for EarlySegModel and save binary masks")

    parser.add_argument("--image_dir", default="../test_scripts/mask_png/ori_im",
                        help="Directory of images to infer (read recursively)")
    parser.add_argument("--save_root", default="../test_scripts/mask_png", help="Root directory for saved outputs")
    parser.add_argument("--ckpt", default="", help="Path to the model checkpoint")
    parser.add_argument("--model_name", type=str, default="", help="Model directory name used when saving")

    parser.add_argument("--num_class", type=int, default=3, help="Number of classes")
    parser.add_argument("--img_h", type=int, default=512, help="Input height")
    parser.add_argument("--img_w", type=int, default=512, help="Input width")
    parser.add_argument("--backbone_name", type=str, default="dinov3_vitb16", help="Backbone name for EarlySegModel")

    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--uncertainty_threshold", type=float, default=0.5, help="Query uncertainty threshold")
    parser.add_argument("--score_threshold", type=float, default=0.5, help="Query score threshold")

    return parser.parse_args()


def main():
    args = parse_args()

    model = EarlySegModel(model_name='dinov3_vitb16', img_size=(512, 512), n_classes=3, use_safc=True)
    model = inject_lora_to_dino(model)

    load_ckpt_flexible(model, args.ckpt, "cpu")

    x = torch.randn(1, 3, 512, 512)
    model.eval()
    with torch.no_grad():
        out = model(x)

    print(type(out))
    if isinstance(out, (list, tuple)) and len(out) == 2:
        a, b = out
        if isinstance(a, (list, tuple)):
            a = a[-1]
        if isinstance(b, (list, tuple)):
            b = b[-1]
        print("pred_logits has nan:", torch.isnan(a).any().item())
        print("pred_masks  has nan:", torch.isnan(b).any().item())

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    input_size = (args.img_h, args.img_w)

    image_paths = list_images_recursive(args.image_dir)
    if len(image_paths) == 0:
        raise ValueError(f"No images found in: {args.image_dir}")

    print(f"Found {len(image_paths)} images.")
    print(f"Using device: {device}")

    model = EarlySegModel(
        model_name=args.backbone_name,
        img_size=input_size,
        n_classes=args.num_class,
        use_safc=True
    ).to(device)
    model = inject_lora_to_dino(model)

    load_ckpt_flexible(model, args.ckpt, device)
    model.eval()

    loop = tqdm(image_paths, desc="Inference")
    for img_path in loop:
        try:
            img_rgb = imread_unicode(img_path)

            pred_binary_masks = infer_single_image(
                model=model,
                img_rgb=img_rgb,
                input_size=input_size,
                num_class=args.num_class,
                uncertainty_threshold=args.uncertainty_threshold,
                score_threshold=args.score_threshold
            )

            save_masks_and_image(
                src_img_path=img_path,
                img_rgb=img_rgb,
                pred_binary_masks=pred_binary_masks,
                image_root=args.image_dir,
                save_root=args.save_root,
                model_name=args.model_name
            )

        except Exception as e:
            print(f"[Error] {img_path}: {e}")

    print("\nDone!")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
