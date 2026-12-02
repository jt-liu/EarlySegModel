# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvidentialLoss(nn.Module):
    """
    Dirichlet Evidential Deep Learning (EDL) Loss for classification:
    - Expected Cross-Entropy (ACE) risk term
    - KL Divergence Regularization term to uniform Dirichlet prior for non-target classes
    """
    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def kl_divergence(self, alpha: torch.Tensor) -> torch.Tensor:
        """
        alpha: [N, C] -> Returns: [N, 1]
        """
        beta = torch.ones(
            (1, self.num_classes), dtype=torch.float32, device=alpha.device
        )

        S_alpha = torch.sum(alpha, dim=1, keepdim=True)
        S_beta = torch.sum(beta, dim=1, keepdim=True)

        lnB = torch.lgamma(S_alpha) - torch.sum(
            torch.lgamma(alpha), dim=1, keepdim=True
        )
        lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(
            S_beta
        )

        dg0 = torch.digamma(S_alpha)
        dg1 = torch.digamma(alpha)

        kl = (
            lnB + lnB_uni + torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True)
        )
        return kl

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        """
        logits: [N, C]
        target: [N], int64
        Returns:
            loss_ace: [N, 1]
            loss_kl : [N, 1]
            S       : [N, 1]
        """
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
