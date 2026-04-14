import gc
import os
import shutil
import sys
import time
import argparse
import datetime

from tqdm import tqdm
from thop import profile

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

sys.path.append("..")
from utils import *
from queries_loss import HungarianMatcher, SetCriterion
from models.EarlySegModel import EarlySegModel
from datasets_segmodel import TN3KDataset, collate_fn


def visualize_tn3k(images, pred_logits, pred_masks, targets):
    img_h, img_w = images.shape[-2:]

    pred_logits = pred_logits[0]
    pred_masks = pred_masks[0]

    pred_masks = F.interpolate(pred_masks.unsqueeze(0), size=(img_h, img_w),
                               mode='bilinear', align_corners=False).squeeze(0)
    pred_masks_prob = pred_masks.sigmoid()

    pred_probs = F.softmax(pred_logits, dim=-1)
    scores, labels = pred_probs.max(dim=-1)

    pred_vis = torch.zeros((img_h, img_w), device=images.device)

    keep = (labels != args.num_class) & (scores > 0.3)
    valid_indices = torch.nonzero(keep).squeeze(1)

    for idx in valid_indices:
        mask_binary = (pred_masks_prob[idx] > 0.5).float()
        pred_vis = torch.max(pred_vis, mask_binary)

    gt_vis = torch.zeros((img_h, img_w), device=images.device)
    if len(targets[0]['masks']) > 0:
        for t_mask in targets[0]['masks']:
            gt_vis = torch.max(gt_vis, t_mask.float())

    pred_rgb = torch.stack([pred_vis, torch.zeros_like(pred_vis), torch.zeros_like(pred_vis)], dim=0)
    gt_rgb = torch.stack([torch.zeros_like(gt_vis), gt_vis, torch.zeros_like(gt_vis)], dim=0)

    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).cuda(local_rank)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).cuda(local_rank)
    img_show = images[0] * STD + MEAN

    return {
        "image": img_show.unsqueeze(0),
        "pred_nodule": pred_rgb.unsqueeze(0),
        "gt_nodule": gt_rgb.unsqueeze(0)
    }


def train():
    prefix = 'TN3K_'
    if dist.get_rank() == 0:
        logger = SummaryWriter(comment='{}-lr{}-e{}-bs{}'.format(prefix, args.lr, args.epochs, args.batch_size),
                               flush_secs=60)

    best_checkpoint_EMA_dice = 0
    last_EMA_dice = 0
    best_avg_test_scalars = {}

    weight_dict = {'loss_ce': 0.5, 'loss_mask': 5.0, 'loss_dice': 3.0}

    matcher = HungarianMatcher(cost_class=0.5, cost_mask=5.0, cost_dice=3.0)
    criterion = SetCriterion(num_classes=args.num_class, matcher=matcher, weight_dict=weight_dict, eos_coef=0.1)
    criterion = criterion.cuda(local_rank)

    for epoch_idx in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch_idx)
        if dist.get_rank() == 0:
            train_loop = tqdm(enumerate(TrainImgLoader), total=len(TrainImgLoader),
                              desc=f"train epoch[{epoch_idx}/{args.epochs}]")
        else:
            train_loop = enumerate(TrainImgLoader)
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
            if dist.get_rank() == 0:
                train_loop.set_postfix({'loss': round(loss_val, 2)})

            if do_summary and dist.get_rank() == 0:
                save_scalars(logger, 'train', scalar_outputs, global_step)
                save_images(logger, 'train', image_outputs, global_step)

            del scalar_outputs, image_outputs

        scheduler.step()

        if (epoch_idx + 1) % args.save_freq == 0 and dist.get_rank() == 0:
            checkpoint_data = {'epoch': epoch_idx, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                               'scheduler': scheduler.state_dict()}
            torch.save(checkpoint_data, "{}/checkpoint_{:0>6}.ckpt".format(args.ckptdir, epoch_idx))

        dist.barrier()
        gc.collect()

        if dist.get_rank() == 0:
            test_loop = tqdm(enumerate(TestImgLoader), total=len(TestImgLoader),
                             desc=f'val epoch[{epoch_idx}/{args.epochs}]')
            avg_test_scalars = AverageMeterDict()
            for batch_idx, sample in test_loop:
                global_step = len(TestImgLoader) * epoch_idx + batch_idx
                do_summary = global_step % args.summary_freq == 0
                scalar_outputs, image_outputs = test_sample(sample)
                if do_summary:
                    save_scalars(logger, 'test', scalar_outputs, global_step)
                    save_images(logger, 'test', image_outputs, global_step)
                avg_test_scalars.update(scalar_outputs)
                del scalar_outputs, image_outputs
            avg_test_scalars = avg_test_scalars.mean()

            save_scalars(logger, 'fulltest', avg_test_scalars, len(TrainImgLoader) * (epoch_idx + 1))
            print("avg_test_scalars", avg_test_scalars)

            if epoch_idx == 0:
                EMA_dice = avg_test_scalars['dice_score']
            else:
                EMA_dice = 0.0 * last_EMA_dice + 1.0 * avg_test_scalars['dice_score']
            last_EMA_dice = EMA_dice
            print("EMA_dice", EMA_dice)
            if EMA_dice > best_checkpoint_EMA_dice:
                best_checkpoint_EMA_dice = round(EMA_dice, 4)
                best_checkpoint_dice = round(avg_test_scalars['dice_score'], 4)
                best_avg_test_scalars = avg_test_scalars
                print("\nOverwriting the best checkpoint...\n\n")
                torch.save(model.state_dict(), "{}/best.ckpt".format(args.ckptdir))
                with open("{}/best_result.txt".format(args.ckptdir), "a") as file:
                    file.write("epoch{}".format(epoch_idx) + '\t' + str(best_checkpoint_dice) + '\t'
                               + 'EMA_Dice{}'.format(str(best_checkpoint_EMA_dice)) + '\n')
            print("best_avg_test_scalars", best_avg_test_scalars)
            print("best_avg_test_scalars", best_checkpoint_EMA_dice)

            if epoch_idx == args.epochs - 1:
                print("\nSaving the last checkpoint...\n\n")
                torch.save(model.state_dict(), "{}/last.ckpt".format(args.ckptdir))
            gc.collect()


def train_sample(sample, criterion, epoch_idx, do_summary):
    model.train()
    if hasattr(model, 'module'):
        if hasattr(model.module, 'dino_backbone'):
            model.module.dino_backbone.eval()
    else:
        if hasattr(model, 'dino_backbone'):
            model.dino_backbone.eval()

    images = sample['images'].cuda(local_rank)
    targets = sample['targets']
    targets = [{k: v.cuda(local_rank) for k, v in t.items()} for t in targets]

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

    if do_summary and dist.get_rank() == 0:
        with torch.no_grad():
            image_outputs = visualize_tn3k(images, all_outputs_class[-1], all_outputs_mask[-1], targets)

    return loss, scalar_outputs, image_outputs


@make_nograd_func
def test_sample(sample):
    model.eval()

    images = sample['images'].cuda(local_rank)
    targets = sample['targets']
    targets = [{k: v.cuda(local_rank) for k, v in t.items()} for t in targets]

    pred_logits, pred_masks = model(images)

    H, W = images.shape[-2:]
    pred_masks = F.interpolate(pred_masks, size=(H, W), mode='bilinear', align_corners=False)
    pred_prob_mask = pred_masks.sigmoid()

    evidence = F.softplus(pred_logits)
    alpha = evidence + 1

    S = torch.sum(alpha, dim=-1, keepdim=True)

    pred_prob_class = alpha / S

    K_total = pred_logits.shape[-1]
    uncertainty = K_total / S

    uncertainty_threshold = 0.5
    score_threshold = 0.5

    pred_prob_class_nopad = pred_prob_class[:, :, :-1]

    max_scores, _ = pred_prob_class_nopad.max(dim=-1, keepdim=True)

    keep_indices = (max_scores > score_threshold) & (uncertainty < uncertainty_threshold)

    pred_prob_class_filtered = pred_prob_class_nopad * keep_indices.float()

    semantic_pred_prob = torch.einsum("bnk, bnhw -> bkhw", pred_prob_class_filtered, pred_prob_mask)

    semantic_pred_binary = (semantic_pred_prob > 0.5).float()

    gt_semantic_masks = torch.zeros_like(semantic_pred_binary)
    for b in range(len(targets)):
        t_labels = targets[b]['labels']
        t_masks = targets[b]['masks']
        t_masks = (t_masks > 0.5).float()

        for m_idx in range(len(t_labels)):
            label = t_labels[m_idx]
            if label < args.num_class:
                gt_semantic_masks[b, label] = torch.max(gt_semantic_masks[b, label], t_masks[m_idx])

    DICEs = []
    num_classes = args.num_class
    for cls in range(num_classes):
        pred_c = semantic_pred_binary[:, cls, :, :]
        gt_c = gt_semantic_masks[:, cls, :, :]
        DICEs.append(compute_dice_metric_per_class(pred_c, gt_c))

    avg_unc = uncertainty.mean().item()
    scalar_outputs = {
        "dice_score": sum(DICEs) / num_classes,
        "avg_uncertainty": avg_unc
    }

    with torch.no_grad():
        image_outputs = visualize_tn3k(images, pred_logits, pred_masks, targets)

    return tensor2float(scalar_outputs), image_outputs


@make_nograd_func
def validating():
    model = EarlySegModel(model_name='dinov3_vitb16', img_size=(args.image_size, args.image_size),
                          n_classes=args.num_class).cuda()
    val_dataset = TN3KDataset(args.datapath, split='test-image', img_size=512)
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

    uncertainty_threshold = 0.5
    score_threshold = 0.5

    def get_semantic_prob(img_tensor):
        pred_logits, pred_masks = model(img_tensor)

        H, W = img_tensor.shape[-2:]
        pred_prob_mask = F.interpolate(pred_masks, size=(H, W), mode='bilinear', align_corners=False)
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

        semantic_prob = torch.einsum("bnk, bnhw -> bkhw", pred_prob_class_filtered, pred_prob_mask)
        return semantic_prob

    for batch_idx, sample in enumerate(ValImgLoader):
        images = sample['images'].cuda(local_rank)
        targets = sample['targets']
        targets = [{k: v.cuda(local_rank) for k, v in t.items()} for t in targets]

        start = time.time()

        semantic_pred_prob = get_semantic_prob(images)

        times.append(time.time() - start)

        dynamic_thr = torch.maximum(0.5 * semantic_pred_prob.max(), torch.tensor(0.1, device=images.device))
        semantic_pred_binary = (semantic_pred_prob > dynamic_thr).float()

        gt_semantic_masks = torch.zeros_like(semantic_pred_binary)
        for b in range(len(targets)):
            t_labels = targets[b]['labels']
            t_masks = targets[b]['masks']
            t_masks = (t_masks > 0.5).float()

            for m_idx in range(len(t_labels)):
                label = t_labels[m_idx]
                if label < args.num_class:
                    gt_semantic_masks[b, label] = torch.max(gt_semantic_masks[b, label], t_masks[m_idx])

        DICEs = []
        HD95s = []
        num_classes = args.num_class
        for cls in range(num_classes):
            pred_c = semantic_pred_binary[:, cls, :, :]
            gt_c = gt_semantic_masks[:, cls, :, :]

            DICEs.append(compute_dice_metric_per_class(pred_c, gt_c))
            HD95s.append(compute_hd95_metric_per_class(pred_c, gt_c))

        scalar_outputs = {"dice_score": sum(DICEs) / num_classes,
                          "hd95_score": sum(HD95s) / num_classes
                          }
        avg_val_scalars.update(tensor2float(scalar_outputs))

    print("time: ", sum(times) / len(times), "\n",
          "dice score: ", avg_val_scalars.mean()
          )

    from thop import profile

    model_cpu = model.cpu()
    input1 = torch.randn(1, 3, args.image_size, args.image_size)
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Segment_NT')
    parser.add_argument('--lr', type=float, default=0.0002, help='base learning rate')
    parser.add_argument('--batch_size', type=int, default=8, help='training batch size')
    parser.add_argument('--test_batch_size', type=int, default=1, help='testing batch size')
    parser.add_argument('--resume', default='', action='store_true', help='continue training the model')
    parser.add_argument('--seed', type=int, default=3407, metavar='S', help='random seed (default: 1)')
    parser.add_argument('--num_class', type=int, default=1, help='the number of segment class')

    parser.add_argument('--datapath', default='../Data/tn3k/', help='data path')
    parser.add_argument('--image_size', default=512, help='image size (h, w)')
    parser.add_argument('--ckptdir', default='./ckpts/TN3K', help='the directory to save checkpoints')
    parser.add_argument('--loadckpt', default='', help='load the weights from a specific checkpoint')
    parser.add_argument('--epochs', type=int, default=400, help='number of epochs to train')
    parser.add_argument('--summary_freq', type=int, default=200, help='the frequency of saving summary')
    parser.add_argument('--save_freq', type=int, default=50, help='the frequency of saving checkpoint')

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    cudnn.benchmark = True

    model = EarlySegModel(model_name='dinov3_vitb16', img_size=(args.image_size, args.image_size),
                          n_classes=args.num_class)

    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    for name, param in model.named_parameters():
        if 'dino_backbone' in name:
            param.requires_grad = False

    if dist.get_rank() == 0:
        print_trainable_parameters(model)

        args.ckptdir = os.path.join(args.ckptdir, str(datetime.datetime.now()))
        os.makedirs(args.ckptdir, exist_ok=True)

    input1 = torch.randn(1, 3, args.image_size, args.image_size)
    flops, params = profile(model, inputs=(input1,))
    print('FLOPs = ' + str(flops / 1000 ** 3) + 'G')
    print('Params = ' + str(params / 1000 ** 2) + 'M')
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2fM" % (total / 1e6))

    train_dataset = TN3KDataset(args.datapath, split='trainval-image', img_size=args.image_size)
    test_dataset = TN3KDataset(args.datapath, split='test-image', img_size=args.image_size)

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    TrainImgLoader = DataLoader(train_dataset, args.batch_size, num_workers=8, pin_memory=True, prefetch_factor=8,
                                drop_last=True, sampler=train_sampler, collate_fn=collate_fn)
    TestImgLoader = DataLoader(test_dataset, args.test_batch_size, num_workers=8, pin_memory=True, prefetch_factor=16,
                               drop_last=False, collate_fn=collate_fn)

    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.cuda(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    optimizer = optim.AdamW(params=filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=0.05)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.9, last_epoch=-1)

    start_epoch = 0
    if args.resume:

        all_saved_ckpts = [fn for fn in os.listdir(args.ckptdir) if fn.endswith(".ckpt")]
        all_saved_ckpts = sorted(all_saved_ckpts, key=lambda x: int(x.split('_')[-1].split('.')[0]))

        loadckpt = os.path.join(args.ckptdir, all_saved_ckpts[-1])
        print("Loading the latest model in logdir: {}".format(loadckpt))
        state_dict = torch.load(loadckpt)
        model.load_state_dict(state_dict['model'])
        optimizer.load_state_dict(state_dict['optimizer'])
        scheduler.load_state_dict(state_dict['scheduler'])
        start_epoch = state_dict['epoch'] + 1
    elif args.loadckpt:

        print("Loading model {}".format(args.loadckpt))
        state_dict = torch.load(args.loadckpt)
        model_dict = model.state_dict()
        pre_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                pre_dict[k[7:]] = v
            else:
                pre_dict[k] = v
        model_dict.update(pre_dict)
        model.load_state_dict(model_dict, strict=False)
    print("Start at epoch {}".format(start_epoch))

    shutil.copy('./train_early_seg_model.py', args.ckptdir)
    train()
    if dist.get_rank() == 0:
        validating()
    dist.destroy_process_group()
