# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

def init_weights(m, init_type="trunc_normal"):
    """
    Initialize neural network module weights.
    """
    if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        if init_type == "trunc_normal":
            nn.init.trunc_normal_(m.weight, std=0.02)
        elif init_type == "kaiming":
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif init_type == "normal":
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
        if m.weight is not None:
            nn.init.constant_(m.weight, 1.0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
