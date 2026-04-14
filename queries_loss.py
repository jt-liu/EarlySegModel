import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from scipy.optimize import linear_sum_assignment


@torch.jit.script
def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_boxes: float):
    eps = 1e-4
    numerator = 2.0 * (inputs * targets).sum(dim=(1, 2))
    denominator = inputs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    loss = 1.0 - (numerator + eps) / (denominator + eps)
    return loss.sum() / num_boxes


@torch.jit.script
def sigmoid_focal_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_boxes: float,
        alpha: float = 0.25,
        gamma: float = 2.0
):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    loss = ce_loss * ((1.0 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
        loss = alpha_t * loss

    return loss.mean(dim=(1, 2)).sum() / num_boxes


@torch.jit.script
def bce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_boxes: float):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(dim=(1, 2)).sum() / num_boxes


class EvidentialLoss(nn.Module):

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def kl_divergence(self, alpha: torch.Tensor) -> torch.Tensor:
        beta = torch.ones((1, self.num_classes), dtype=torch.float32, device=alpha.device)

        S_alpha = torch.sum(alpha, dim=1, keepdim=True)
        S_beta = torch.sum(beta, dim=1, keepdim=True)

        lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)

        lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)

        dg0 = torch.digamma(S_alpha)
        dg1 = torch.digamma(alpha)

        kl = lnB + lnB_uni + torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True)
        return kl

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        evidence = F.softplus(logits)
        alpha = evidence + 1.0

        y = F.one_hot(target, self.num_classes).float()

        S = torch.sum(alpha, dim=1, keepdim=True)
        p = alpha / S

        err = torch.sum((y - p) ** 2, dim=1, keepdim=True)
        var = torch.sum(p * (1.0 - p) / (S + 1.0), dim=1, keepdim=True)

        loss_ace = err + var

        alpha_tilde = (alpha - 1.0) * (1.0 - y) + 1.0
        loss_kl = self.kl_divergence(alpha_tilde)

        return loss_ace, loss_kl, S


class HungarianMatcher(nn.Module):

    def __init__(self, cost_class: float, cost_mask: float, cost_dice: float, class_prob_mode: str = "edl"):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        self.class_prob_mode = class_prob_mode.lower()

    @torch.no_grad()
    def forward(self, outputs, targets):
        pred_logits = outputs["class_logits"]
        pred_masks = outputs["mask_logits"]

        bs, num_queries = pred_logits.shape[:2]
        _, _, H_pred, W_pred = pred_masks.shape

        indices = []

        for b in range(bs):
            if self.class_prob_mode == "edl":
                evidence = F.softplus(pred_logits[b])
                alpha = evidence + 1.0
                out_prob = alpha / alpha.sum(dim=-1, keepdim=True)
            else:
                out_prob = F.softmax(pred_logits[b], dim=-1)
            out_mask = pred_masks[b]

            tgt_ids = targets[b]["labels"]
            tgt_mask = targets[b]["masks"].float()

            device = out_mask.device

            if len(tgt_ids) == 0:
                indices.append((
                    torch.empty(0, dtype=torch.int64, device=device),
                    torch.empty(0, dtype=torch.int64, device=device)
                ))
                continue

            if tgt_mask.shape[-2:] != (H_pred, W_pred):
                tgt_mask = F.interpolate(
                    tgt_mask.unsqueeze(0),
                    size=(H_pred, W_pred),
                    mode="nearest"
                ).squeeze(0)

            tgt_mask = tgt_mask.to(out_mask.dtype)

            cost_class = -out_prob[:, tgt_ids]

            out_mask_flat = out_mask.flatten(1)
            tgt_mask_flat = tgt_mask.flatten(1)

            num_gt = len(tgt_ids)

            out_expanded = out_mask_flat.unsqueeze(1).expand(-1, num_gt, -1)
            tgt_expanded = tgt_mask_flat.unsqueeze(0).expand(num_queries, -1, -1)

            cost_mask = F.binary_cross_entropy_with_logits(
                out_expanded, tgt_expanded, reduction="none"
            ).mean(-1)

            eps = 1e-4
            out_mask_prob = out_mask_flat.sigmoid()

            numerator = 2.0 * (out_mask_prob @ tgt_mask_flat.t())
            denominator = (
                    out_mask_prob.sum(-1).unsqueeze(1) +
                    tgt_mask_flat.sum(-1).unsqueeze(0)
            )

            cost_dice = 1.0 - (numerator + eps) / (denominator + eps)

            C = (
                    self.cost_class * cost_class +
                    self.cost_mask * cost_mask +
                    self.cost_dice * cost_dice
            )

            C = C.detach().cpu()
            src_i, tgt_j = linear_sum_assignment(C)

            indices.append((
                torch.as_tensor(src_i, dtype=torch.int64, device=device),
                torch.as_tensor(tgt_j, dtype=torch.int64, device=device)
            ))

        return indices


class SetCriterion(nn.Module):
    def __init__(
            self,
            num_classes: int,
            matcher: HungarianMatcher,
            weight_dict: dict,
            eos_coef: float = 0.1,
            use_focal_mask: bool = False,
            focal_alpha: float = 0.25,
            focal_gamma: float = 2.0,
            lambda_kl: float = 0.3,
            kl_warmup_epochs: int = 20,
            cls_loss_type: str = "ce",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef

        self.use_focal_mask = use_focal_mask
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        self.lambda_kl = lambda_kl
        self.kl_warmup_epochs = kl_warmup_epochs
        self.cls_loss_type = cls_loss_type.lower()

        self.edl_loss = EvidentialLoss(num_classes=num_classes + 1)

        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = eos_coef
        self.register_buffer("empty_weight", empty_weight)

    def get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([
            torch.full_like(src, i) for i, (src, _) in enumerate(indices)
        ])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def loss_labels_ce(self, outputs, targets, indices, num_boxes):
        src_logits = outputs["class_logits"]

        idx = self.get_src_permutation_idx(indices)
        target_classes_o = torch.cat([
            t["labels"][J] for t, (_, J) in zip(targets, indices)
        ])

        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device
        )
        target_classes[idx] = target_classes_o

        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2),
            target_classes,
            weight=self.empty_weight,
            reduction="sum"
        )

        return {"loss_ce": loss_ce / num_boxes}

    def loss_labels_edl(self, outputs, targets, indices, num_boxes, epoch):
        src_logits = outputs["class_logits"]

        idx = self.get_src_permutation_idx(indices)

        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device
        )

        target_classes_o = torch.cat([
            t["labels"][J] for t, (_, J) in zip(targets, indices)
        ])
        target_classes[idx] = target_classes_o

        flat_logits = src_logits.flatten(0, 1)
        flat_targets = target_classes.flatten(0, 1)

        loss_ace, loss_kl, S = self.edl_loss(flat_logits, flat_targets)

        if self.kl_warmup_epochs > 0:
            lambda_kl = min(
                self.lambda_kl,
                self.lambda_kl * float(epoch) / float(self.kl_warmup_epochs)
            )
        else:
            lambda_kl = self.lambda_kl

        total_loss = (loss_ace + lambda_kl * loss_kl).squeeze(1)

        sample_weight = torch.ones_like(total_loss)
        sample_weight[flat_targets == self.num_classes] = self.eos_coef

        loss_ce = (total_loss * sample_weight).sum() / num_boxes

        return {
            "loss_ce": loss_ce,
            "loss_ace": loss_ace.mean().detach(),
            "loss_kl": loss_kl.mean().detach(),
            "lambda_kl": torch.tensor(lambda_kl, device=src_logits.device)
        }

    def loss_masks(self, outputs, targets, indices, num_boxes):
        src_idx = self.get_src_permutation_idx(indices)

        src_masks = outputs["mask_logits"]
        src_masks = src_masks[src_idx]

        if len(src_masks) == 0:
            zero = outputs["mask_logits"].sum() * 0.0
            return {
                "loss_mask": zero,
                "loss_dice": zero,
            }

        target_masks = torch.cat([
            t["masks"][tgt_idx_in_batch]
            for t, (_, tgt_idx_in_batch) in zip(targets, indices)
        ], dim=0).float()

        if target_masks.shape[-2:] != src_masks.shape[-2:]:
            target_masks = F.interpolate(
                target_masks.unsqueeze(1),
                size=src_masks.shape[-2:],
                mode="nearest"
            ).squeeze(1)

        target_masks = target_masks.to(src_masks.dtype)

        if self.use_focal_mask:
            loss_mask = sigmoid_focal_loss(
                src_masks,
                target_masks,
                num_boxes,
                alpha=self.focal_alpha,
                gamma=self.focal_gamma
            )
        else:
            loss_mask = bce_loss(src_masks, target_masks, num_boxes)

        loss_dice = dice_loss(src_masks.sigmoid(), target_masks, num_boxes)

        return {
            "loss_mask": loss_mask,
            "loss_dice": loss_dice,
        }

    def forward(self, outputs, targets, epoch: int):
        indices = self.matcher(outputs, targets)

        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor(
            [num_boxes],
            dtype=torch.float,
            device=next(iter(outputs.values())).device
        )

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(num_boxes)
            num_boxes = torch.clamp(num_boxes / dist.get_world_size(), min=1).item()
        else:
            num_boxes = torch.clamp(num_boxes, min=1).item()

        losses = {}

        if self.cls_loss_type == "edl":
            losses.update(self.loss_labels_edl(outputs, targets, indices, num_boxes, epoch))
        else:
            losses.update(self.loss_labels_ce(outputs, targets, indices, num_boxes))

        losses.update(self.loss_masks(outputs, targets, indices, num_boxes))

        total_loss = (
                losses["loss_ce"] * self.weight_dict["loss_ce"] +
                losses["loss_mask"] * self.weight_dict["loss_mask"] +
                losses["loss_dice"] * self.weight_dict["loss_dice"]
        )

        return total_loss, losses
