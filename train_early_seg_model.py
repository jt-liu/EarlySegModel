import gc
import os
import sys
import time
import argparse
import datetime
import random

import torch
import torch.nn.functional as F
from tqdm import tqdm
from thop import profile

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.append("..")
from utils import *

from queries_loss import HungarianMatcher, SetCriterion
from models.EarlySegModel import EarlySegModel
from datasets_segmodel import SegModelDataset, collate_fn


def _to_tensor_dict(d, device):
    keys = sorted(d.keys())
    vals = torch.tensor([float(d[k]) for k in keys], device=device, dtype=torch.float32)
    return keys, vals


def _reduce_mean_dict(local_scalar_outputs, device):
    keys, vals = _to_tensor_dict(local_scalar_outputs, device)
    dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    vals = vals / float(dist.get_world_size())
    return {k: float(v.item()) for k, v in zip(keys, vals)}


def _allreduce_sum_count(sum_dict, count, device):
    keys, vals = _to_tensor_dict(sum_dict, device)
    cnt = torch.tensor([float(count)], device=device, dtype=torch.float32)
    dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
    sum_out = {k: float(v.item()) for k, v in zip(keys, vals)}
    return sum_out, int(cnt.item())


def is_rank0():
    return dist.get_rank() == 0


def state_dict_for_save(m):
    return m.module.state_dict() if hasattr(m, 'module') else m.state_dict()


def move_sample_to_cuda(sample, rank):
    images = sample['images'].cuda(rank, non_blocking=True)
    targets = [{k: v.cuda(rank, non_blocking=True) for k, v in t.items()} for t in sample['targets']]
    return images, targets


def set_dino_eval(m):
    module = m.module if hasattr(m, 'module') else m
    if hasattr(module, 'dino_backbone'):
        module.dino_backbone.eval()


def get_denorm_tensors(rank):
    mean = torch.tensor([0.485, 0.456, 0.406], device=f'cuda:{rank}').view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=f'cuda:{rank}').view(1, 3, 1, 1)
    return mean, std


def compute_edl_outputs(pred_logits, score_threshold=0.5, uncertainty_threshold=0.5):
    evidence = F.softplus(pred_logits)
    alpha = evidence + 1
    strength = torch.sum(alpha, dim=-1, keepdim=True)
    pred_prob_class = alpha / strength

    num_total_classes = pred_logits.shape[-1]
    uncertainty = num_total_classes / strength

    fg_prob = pred_prob_class[:, :, :-1]
    max_scores, _ = fg_prob.max(dim=-1, keepdim=True)
    keep_indices = (max_scores > score_threshold) & (uncertainty < uncertainty_threshold)
    filtered_fg_prob = fg_prob * keep_indices.float()
    return filtered_fg_prob, uncertainty


def compute_ce_outputs(pred_logits, score_threshold=0.5):
    pred_prob_class = F.softmax(pred_logits, dim=-1)

    max_prob_all, _ = pred_prob_class.max(dim=-1, keepdim=True)
    uncertainty = 1.0 - max_prob_all

    fg_prob = pred_prob_class[:, :, :-1]

    max_scores, _ = fg_prob.max(dim=-1, keepdim=True)
    keep_indices = max_scores > score_threshold

    filtered_fg_prob = fg_prob * keep_indices.float()

    return filtered_fg_prob, uncertainty


def compute_class_outputs(pred_logits, use_edl, score_threshold=0.5, uncertainty_threshold=0.5):
    if use_edl:
        return compute_edl_outputs(
            pred_logits,
            score_threshold=score_threshold,
            uncertainty_threshold=uncertainty_threshold,
        )
    return compute_ce_outputs(pred_logits, score_threshold=score_threshold)


def build_gt_semantic_masks(targets, shape_like_tensor, num_classes):
    gt_semantic_masks = torch.zeros_like(shape_like_tensor)
    for b in range(len(targets)):
        t_labels = targets[b]['labels']
        t_masks = (targets[b]['masks'] > 0.5).float()
        for m_idx in range(len(t_labels)):
            label = t_labels[m_idx]
            if label < num_classes:
                gt_semantic_masks[b, label] = torch.max(gt_semantic_masks[b, label], t_masks[m_idx])
    return gt_semantic_masks


def classwise_dice(pred_semantic_binary, gt_semantic_masks, num_classes):
    dices = []
    for cls in range(num_classes):
        pred_c = pred_semantic_binary[:, cls, :, :]
        gt_c = gt_semantic_masks[:, cls, :, :]
        dices.append(compute_dice_metric_per_class(pred_c, gt_c))
    return dices


def run_ddp_validation_epoch(epoch_idx, logger):
    local_sum = None
    local_count = 0

    test_iter = enumerate(TestImgLoader)
    if is_rank0():
        test_iter = tqdm(test_iter, total=len(TestImgLoader), desc=f'val epoch[{epoch_idx}/{args.epochs}]')

    for batch_idx, sample in test_iter:
        scalar_outputs, image_outputs = test_sample(sample)

        if is_rank0():
            global_step = len(TestImgLoader) * epoch_idx + batch_idx
            do_summary = global_step % args.summary_freq == 0
            if do_summary:
                save_scalars(logger, 'test', scalar_outputs, global_step)
                save_images(logger, 'test', image_outputs, global_step)

        if local_sum is None:
            local_sum = {k: 0.0 for k in scalar_outputs.keys()}
        for k, v in scalar_outputs.items():
            local_sum[k] += float(v)
        local_count += 1

        del scalar_outputs, image_outputs

    if local_sum is None:
        local_sum = {"dice_score": 0.0}
        local_count = 0

    global_sum, global_count = _allreduce_sum_count(local_sum, local_count, torch.device(f"cuda:{local_rank}"))
    if global_count == 0:
        return {k: 0.0 for k in global_sum.keys()}
    return {k: (global_sum[k] / float(global_count)) for k in global_sum.keys()}


def train():
    prefix = 'Mask2Former'
    logger = None
    if is_rank0():
        logger = SummaryWriter(comment='{}-lr{}-e{}-bs{}'.format(prefix, args.lr, args.epochs, args.batch_size),
                               flush_secs=60)

    best_checkpoint_EMA_dice = 0
    last_EMA_dice = 0
    best_avg_test_scalars = {}

    cls_loss_type = "edl" if args.use_edl else "ce"
    matcher = HungarianMatcher(
        cost_class=1.0,
        cost_mask=5.0,
        cost_dice=3.0,
        class_prob_mode=cls_loss_type,
    )
    criterion = SetCriterion(
        num_classes=args.num_class,
        matcher=matcher,
        weight_dict={
            "loss_ce": 1.0,
            "loss_mask": 5.0,
            "loss_dice": 3.0,
        },
        eos_coef=0.1,
        use_focal_mask=False,
        lambda_kl=1.0,
        kl_warmup_epochs=20,
        cls_loss_type=cls_loss_type,
    )

    criterion = criterion.cuda(local_rank)

    for epoch_idx in range(start_epoch, args.epochs):

        train_sampler.set_epoch(epoch_idx)
        if test_sampler is not None:
            test_sampler.set_epoch(epoch_idx)

        train_loop = tqdm(enumerate(TrainImgLoader), total=len(TrainImgLoader),
                          desc=f"train epoch[{epoch_idx}/{args.epochs}]")
        losses = AverageMeter()

        for batch_idx, sample in train_loop:
            global_step = len(TrainImgLoader) * epoch_idx + batch_idx
            do_summary = global_step % args.summary_freq == 0

            loss, scalar_outputs, image_outputs = train_sample(sample, criterion, epoch_idx, do_summary)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            loss_val = tensor2float(loss)
            losses.update(loss_val)
            train_loop.set_postfix({'loss': round(loss_val, 2)})

            if do_summary and is_rank0():
                save_scalars(logger, 'train', scalar_outputs, global_step)
                save_images(logger, 'train', image_outputs, global_step)

            del scalar_outputs, image_outputs

        scheduler.step()

        if (epoch_idx + 1) % args.save_freq == 0 and is_rank0():
            checkpoint_data = {
                'epoch': epoch_idx,
                'model': state_dict_for_save(model),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict()}
            torch.save(checkpoint_data, "{}/checkpoint_{:0>6}.ckpt".format(args.ckptdir, epoch_idx))

        dist.barrier()
        gc.collect()

        dist.barrier()
        avg_test_scalars = run_ddp_validation_epoch(epoch_idx, logger)

        if is_rank0():
            save_scalars(logger, 'fulltest', avg_test_scalars, len(TrainImgLoader) * (epoch_idx + 1))
            print("avg_test_scalars", avg_test_scalars)

            if epoch_idx == 0:
                EMA_dice = avg_test_scalars.get('dice_score', 0.0)
            else:
                EMA_dice = 0.0 * last_EMA_dice + 1.0 * avg_test_scalars.get('dice_score', 0.0)
            last_EMA_dice = EMA_dice
            print("EMA_dice", EMA_dice)
            if EMA_dice > best_checkpoint_EMA_dice:
                best_checkpoint_EMA_dice = round(EMA_dice, 4)
                best_checkpoint_dice = round(avg_test_scalars.get('dice_score', 0.0), 4)
                best_avg_test_scalars = avg_test_scalars
                print("\nOverwriting the best checkpoint...\n\n")
                torch.save(state_dict_for_save(model), "{}/best.ckpt".format(args.ckptdir))
                with open("{}/best_result.txt".format(args.ckptdir), "a") as file:
                    file.write("epoch{}".format(epoch_idx) + '\t' + str(best_checkpoint_dice) + '\t'
                               + 'EMA_Dice{}'.format(str(best_checkpoint_EMA_dice)) + '\n')
            print("best_avg_test_scalars", best_avg_test_scalars)
            print("best_avg_test_scalars", best_checkpoint_EMA_dice)

            if epoch_idx == args.epochs - 1:
                print("\nSaving the last checkpoint...\n\n")
                torch.save(state_dict_for_save(model), "{}/last.ckpt".format(args.ckptdir))
            gc.collect()

        dist.barrier()


def train_sample(sample, criterion, epoch_idx, do_summary):
    model.train()
    set_dino_eval(model)

    images, targets = move_sample_to_cuda(sample, local_rank)

    all_outputs_class, all_outputs_mask = model(images)
    loss = 0
    for i, (outputs_class, outputs_mask) in enumerate(zip(all_outputs_class, all_outputs_mask)):
        outputs = {
            'class_logits': outputs_class,
            'mask_logits': outputs_mask
        }
        loss_one, loss_dict_details = criterion(outputs, targets, epoch_idx)
        loss += 0.5 * loss_one * (i + 1)

    scalar_outputs = {k: v.item() for k, v in loss_dict_details.items()}
    scalar_outputs['loss'] = loss.item()
    scalar_outputs['LR'] = optimizer.param_groups[0]['lr']
    image_outputs = {}

    if do_summary and is_rank0():
        with torch.no_grad():
            img_h, img_w = images.shape[-2:]

            pred_logits_0 = outputs_class[0]
            pred_masks_0 = outputs_mask[0]

            pred_masks_0 = F.interpolate(pred_masks_0.unsqueeze(0), size=(img_h, img_w),
                                         mode='bilinear', align_corners=False).squeeze(0)
            pred_masks_prob = pred_masks_0.sigmoid()

            pred_probs = F.softmax(pred_logits_0, dim=-1)
            scores, labels = pred_probs.max(dim=-1)

            pred_rgb = torch.zeros((3, img_h, img_w), device=images.device)

            keep = (labels != args.num_class) & (scores > 0.5)

            valid_indices = torch.nonzero(keep).squeeze(1)
            for idx in valid_indices:
                cls_id = labels[idx]
                if cls_id < 3:
                    mask_binary = (pred_masks_prob[idx] > 0.5).float()

                    pred_rgb[cls_id] = torch.max(pred_rgb[cls_id], mask_binary)

            gt_rgb = torch.zeros((3, img_h, img_w), device=images.device)
            t_labels = targets[0]['labels']
            t_masks = targets[0]['masks']

            for i, cls_id in enumerate(t_labels):
                if cls_id < 3:
                    gt_rgb[cls_id] = torch.max(gt_rgb[cls_id], t_masks[i].float())

            mean, std = get_denorm_tensors(local_rank)
            images = images * std + mean
            image_outputs = {
                "image": images[0].unsqueeze(0),
                "pred_rgb": pred_rgb.unsqueeze(0) * 255,
                "gt_rgb": gt_rgb.unsqueeze(0) * 255
            }

    return loss, scalar_outputs, image_outputs


@make_nograd_func
def test_sample(sample):
    model.eval()

    images, targets = move_sample_to_cuda(sample, local_rank)

    pred_logits, pred_masks = model(images)

    H, W = images.shape[-2:]
    pred_masks = F.interpolate(pred_masks, size=(H, W), mode='bilinear', align_corners=False)
    pred_prob_mask = pred_masks.sigmoid()

    score_threshold = 0.5
    uncertainty_threshold = 0.5
    pred_prob_class_filtered, uncertainty = compute_class_outputs(
        pred_logits,
        use_edl=args.use_edl,
        score_threshold=score_threshold,
        uncertainty_threshold=uncertainty_threshold,
    )

    semantic_pred_prob = torch.einsum("bnk, bnhw -> bkhw", pred_prob_class_filtered, pred_prob_mask)

    semantic_pred_binary = (semantic_pred_prob > 0.5).float()

    gt_semantic_masks = build_gt_semantic_masks(targets, semantic_pred_binary, args.num_class)

    num_classes = args.num_class
    DICEs = classwise_dice(semantic_pred_binary, gt_semantic_masks, num_classes)

    avg_unc = uncertainty.mean().item()

    scalar_outputs = {
        "dice_score": sum(DICEs) / num_classes,
        "dice1": DICEs[0],
        "dice2": DICEs[1],
        "dice3": DICEs[2],
        "avg_uncertainty": avg_unc
    }

    with torch.no_grad():
        pred_rgb = torch.zeros((3, H, W), device=images.device)
        gt_rgb = torch.zeros((3, H, W), device=images.device)

        for k in range(min(num_classes, 3)):
            pred_rgb[k] = semantic_pred_binary[0, k]
            gt_rgb[k] = gt_semantic_masks[0, k]

        mean, std = get_denorm_tensors(local_rank)
        images = images * std + mean

        image_outputs = {
            "image": images[0].unsqueeze(0),
            "mask_est": pred_rgb.unsqueeze(0) * 255,
            "mask_gt": gt_rgb.unsqueeze(0) * 255
        }

    return tensor2float(scalar_outputs), image_outputs


@make_nograd_func
def validating():
    model = EarlySegModel(
        model_name='dinov3_vitb16',
        img_size=args.image_size,
        n_classes=3,
        use_safc=args.use_safc,
        dino_pretrained=args.dino_pretrained,
    ).cuda()

    if args.use_lora:
        model = inject_lora_to_dino(model, r=args.lora_r, lora_alpha=args.lora_r).cuda()

    val_dataset = SegModelDataset(args.datapath, args.testlist, num_class=args.num_class, training=False,
                                  imgz=args.image_size)
    ValImgLoader = DataLoader(val_dataset, 1, shuffle=False, num_workers=16, pin_memory=False,
                              drop_last=False, collate_fn=collate_fn)

    load_val_ckpt = os.path.join(args.ckptdir, 'best.ckpt')

    val_state_dict = torch.load(load_val_ckpt)

    model_dict = model.state_dict()
    pre_dict = {}
    for k, v in val_state_dict.items():
        if k.startswith('module.'):
            pre_dict[k[7:]] = v
        else:
            pre_dict[k] = v
    model_dict.update(pre_dict)
    model.load_state_dict(model_dict, strict=False)
    model.eval()

    times = []
    avg_val_scalars = AverageMeterDict()

    score_threshold = 0.5
    uncertainty_threshold = 0.5

    def get_semantic_prob(img_tensor):
        pred_logits, pred_masks = model(img_tensor)

        H, W = img_tensor.shape[-2:]
        pred_prob_mask = F.interpolate(pred_masks, size=(H, W), mode='bilinear', align_corners=False)
        pred_prob_mask = pred_prob_mask.sigmoid()

        pred_prob_class_filtered, _ = compute_class_outputs(
            pred_logits,
            use_edl=args.use_edl,
            score_threshold=score_threshold,
            uncertainty_threshold=uncertainty_threshold,
        )
        semantic_prob = torch.einsum("bnk, bnhw -> bkhw", pred_prob_class_filtered, pred_prob_mask)
        return semantic_prob

    for batch_idx, sample in enumerate(ValImgLoader):
        images, targets = move_sample_to_cuda(sample, local_rank)

        start = time.time()

        semantic_pred_prob = get_semantic_prob(images)

        times.append(time.time() - start)

        semantic_pred_binary = (semantic_pred_prob > 0.5).float()

        gt_semantic_masks = build_gt_semantic_masks(targets, semantic_pred_binary, args.num_class)

        DICEs = []
        HD95s = []
        num_classes = args.num_class
        for cls in range(num_classes):
            pred_c = semantic_pred_binary[:, cls, :, :]
            gt_c = gt_semantic_masks[:, cls, :, :]

            DICEs.append(compute_dice_metric_per_class(pred_c, gt_c))
            HD95s.append(compute_hd95_metric_per_class(pred_c, gt_c))

        scalar_outputs = {"dice_score": sum(DICEs) / num_classes,
                          "dice1": DICEs[0],
                          "dice2": DICEs[1],
                          "dice3": DICEs[2],
                          "hd95_score": sum(HD95s) / num_classes,
                          "hd95_1": HD95s[0],
                          "hd95_2": HD95s[1],
                          "hd95_3": HD95s[2]}
        avg_val_scalars.update(tensor2float(scalar_outputs))

    print("time: ", sum(times) / len(times), "\n",
          "dice score: ", avg_val_scalars.mean()
          )

    model_cpu = model.cpu()
    input1 = torch.randn(1, 3, args.image_size[0], args.image_size[1])
    flops, params = profile(model_cpu, inputs=(input1,))
    print('FLOPs = ' + str(flops / 1000 ** 3) + 'G')
    print('Params = ' + str(params / 1000 ** 2) + 'M')
    total = sum([param.nelement() for param in model_cpu.parameters()])
    print("Number of parameter: %.2fM" % (total / 1e6))


def print_trainable_parameters(model):
    print("\n" + "=" * 50)
    print("Trainable Parameters (Requires Grad = True):")
    print("=" * 50)

    total_params = 0
    trainable_params = 0

    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            print(f"{name}: {param.shape}")
            trainable_params += param.numel()

    print("=" * 50)
    print(f"Total Parameters: {total_params / 1e6:.2f} M")
    print(f"Trainable Parameters: {trainable_params / 1e6:.2f} M")
    print(f"Freeze Ratio: {100 * (1 - trainable_params / total_params):.2f}%")
    print("=" * 50 + "\n")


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
    parser = argparse.ArgumentParser(description='Segment_NT')
    parser.add_argument('--lr', type=float, default=0.0002, help='base learning rate')
    parser.add_argument('--batch_size', type=int, default=8, help='training batch size')
    parser.add_argument('--test_batch_size', type=int, default=1, help='testing batch size')
    parser.add_argument('--resume', default='', action='store_true', help='continue training the model')
    parser.add_argument('--seed', type=int, default=3407, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--num_class', type=int, default=3, help='the number of segment class')

    parser.add_argument('--datapath', default='../Data/EarlySeg/', help='data path')
    parser.add_argument('--image_size', default=(512, 512), help='image size (h, w)')
    parser.add_argument('--trainlist', default='./filenames/train_list.txt', help='training list')
    parser.add_argument('--testlist', default='./filenames/test_list.txt', help='testing list')
    parser.add_argument('--alllist', default='./filenames/all_list.txt', help='testing list')
    parser.add_argument('--ckptdir', default='./ckpts/', help='the directory to save checkpoints')
    parser.add_argument('--loadckpt', default='', help='load the weights from a specific checkpoint')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train')
    parser.add_argument('--summary_freq', type=int, default=200, help='the frequency of saving summary')
    parser.add_argument('--save_freq', type=int, default=50, help='the frequency of saving checkpoint')
    parser.add_argument('--use_edl', type=int, default=1, choices=[0, 1],
                        help='1: use EDL classification loss, 0: use CE classification loss')
    parser.add_argument('--use_safc', type=int, default=1, choices=[0, 1],
                        help='1: enable SAFC blocks in decoder, 0: disable SAFC blocks')
    parser.add_argument('--dino_pretrained', type=int, default=1, choices=[0, 1],
                        help='1: load DINOv3 pretrained weights, 0: random initialize ViT backbone')
    parser.add_argument('--freeze_dino_backbone', type=int, default=1, choices=[0, 1],
                        help='1: freeze ViT backbone, 0: train ViT backbone')
    parser.add_argument('--use_lora', type=int, default=0, choices=[0, 1],
                        help='1: apply LoRA to dino_backbone, 0: do not apply LoRA')
    parser.add_argument('--lora_r', type=int, default=16, help='LoRA rank')
    return parser.parse_args()


def setup_reproducibility(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass


def build_dataloaders():
    train_dataset = SegModelDataset(args.datapath, args.trainlist, num_class=args.num_class, training=True,
                                    imgz=args.image_size)
    test_dataset = SegModelDataset(args.datapath, args.testlist, num_class=args.num_class, training=False,
                                   imgz=args.image_size)

    train_dist_sampler = DistributedSampler(train_dataset)
    train_loader = DataLoader(train_dataset, args.batch_size, num_workers=8, pin_memory=True, prefetch_factor=8,
                              drop_last=True, sampler=train_dist_sampler, collate_fn=collate_fn)

    test_dist_sampler = DistributedSampler(test_dataset, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, args.test_batch_size, num_workers=8, pin_memory=True, prefetch_factor=16,
                             drop_last=False, sampler=test_dist_sampler, collate_fn=collate_fn)
    return train_dist_sampler, test_dist_sampler, train_loader, test_loader


def load_ckpt_flexible(m, ckpt_path, map_location='cpu'):
    state_dict = torch.load(ckpt_path, map_location=map_location)
    model_dict = m.state_dict()
    pre_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            pre_dict[k[7:]] = v
        else:
            pre_dict[k] = v
    model_dict.update(pre_dict)
    m.load_state_dict(model_dict, strict=False)


def maybe_resume_or_load():
    start = 0
    if args.resume:
        all_saved_ckpts = [fn for fn in os.listdir(args.ckptdir) if fn.endswith(".ckpt")]
        all_saved_ckpts = sorted(all_saved_ckpts, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        loadckpt = os.path.join(args.ckptdir, all_saved_ckpts[-1])
        print("Loading the latest model in logdir: {}".format(loadckpt))
        state_dict = torch.load(loadckpt)
        model.load_state_dict(state_dict['model'])
        optimizer.load_state_dict(state_dict['optimizer'])
        scheduler.load_state_dict(state_dict['scheduler'])
        start = state_dict['epoch'] + 1
    elif args.loadckpt:
        print("Loading model {}".format(args.loadckpt))
        load_ckpt_flexible(model, args.loadckpt, map_location='cpu')
    return start


if __name__ == '__main__':
    args = parse_args()
    args.use_edl = bool(args.use_edl)
    args.use_safc = bool(args.use_safc)
    args.dino_pretrained = bool(args.dino_pretrained)
    args.freeze_dino_backbone = bool(args.freeze_dino_backbone)
    args.use_lora = bool(args.use_lora)
    setup_reproducibility(args.seed)

    cudnn.benchmark = True

    model = EarlySegModel(
        model_name='dinov3_vitb16',
        img_size=args.image_size,
        n_classes=3,
        use_safc=args.use_safc,
        dino_pretrained=args.dino_pretrained,
    )

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    if args.freeze_dino_backbone:
        for name, param in model.named_parameters():
            if 'dino_backbone' in name:
                param.requires_grad = False

    if args.use_lora:
        model = inject_lora_to_dino(model, r=args.lora_r, lora_alpha=args.lora_r)

    if dist.get_rank() == 0:
        print_trainable_parameters(model)
        exp_name = f"edl{int(args.use_edl)}_safc{int(args.use_safc)}"
        args.ckptdir = os.path.join(args.ckptdir, exp_name, str(datetime.datetime.now()).replace(':', '-'))
        os.makedirs(args.ckptdir, exist_ok=True)

    ckptdir_list = [args.ckptdir]
    dist.broadcast_object_list(ckptdir_list, src=0)
    args.ckptdir = ckptdir_list[0]
    os.makedirs(args.ckptdir, exist_ok=True)
    dist.barrier()

    train_sampler, test_sampler, TrainImgLoader, TestImgLoader = build_dataloaders()

    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.cuda(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    optimizer = optim.AdamW(params=filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.85, last_epoch=-1)

    start_epoch = maybe_resume_or_load()
    print("Start at epoch {}".format(start_epoch))

    train()
    if is_rank0():
        validating()
    dist.destroy_process_group()
