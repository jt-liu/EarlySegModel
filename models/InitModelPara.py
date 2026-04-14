import torch
import torch.nn as nn


def init_weights(module, init_type='kaiming', gain=1.0):
    classname = module.__class__.__name__

    if hasattr(module, 'weight') and (
            classname.find('Conv') != -1 or
            classname.find('Linear') != -1 or
            classname.find('Parameter') != -1
    ):
        if init_type == 'kaiming':

            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        elif init_type == 'kaiming_uniform':
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='leaky_relu')
        elif init_type == 'xavier':

            nn.init.xavier_normal_(module.weight, gain=gain)
        elif init_type == 'xavier_uniform':
            nn.init.xavier_uniform_(module.weight, gain=gain)
        elif init_type == 'normal':

            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif init_type == 'orthogonal':

            nn.init.orthogonal_(module.weight, gain=gain)
        elif init_type == 'trunc_normal':

            nn.init.trunc_normal_(module.weight, std=0.02, a=-2.0, b=2.0)
        else:
            raise NotImplementedError(f'Initialization method {init_type} is not implemented')

        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


    elif classname.find('BatchNorm') != -1:
        if hasattr(module, 'weight') and module.weight is not None:
            nn.init.constant_(module.weight, 1.0)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


    elif classname.find('LayerNorm') != -1:
        if hasattr(module, 'weight') and module.weight is not None:
            nn.init.constant_(module.weight, 1.0)
        if hasattr(module, 'bias') and module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


    elif classname.find('Embedding') != -1:
        if hasattr(module, 'weight'):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


def init_complex_weights(shape, std=0.02):
    real_part = torch.randn(shape[:-1] + (1,)) * std
    imag_part = torch.randn(shape[:-1] + (1,)) * std

    complex_weight = torch.cat([real_part, imag_part], dim=-1)

    return nn.Parameter(complex_weight, requires_grad=True)


class LayerInitializer:

    def __init__(self, model, config=None):
        self.model = model
        self.config = config or self._default_config()

    def _default_config(self):
        return {
            'conv': {'type': 'kaiming', 'gain': 1.0},
            'linear': {'type': 'xavier', 'gain': 1.0},
            'embedding': {'type': 'normal', 'std': 0.02},
            'norm': {'type': 'constant', 'weight': 1.0, 'bias': 0.0},
            'complex': {'type': 'normal', 'std': 0.02},
            'residual_scale': 0.1
        }

    def initialize(self):
        for name, module in self.model.named_modules():
            self._init_module(name, module)

        self._scale_residual_branches()

    def _init_module(self, name, module):
        classname = module.__class__.__name__

        if 'Conv' in classname:
            config = self.config['conv']
            init_weights(module, init_type=config['type'], gain=config.get('gain', 1.0))


        elif 'Linear' in classname:
            config = self.config['linear']
            init_weights(module, init_type=config['type'], gain=config.get('gain', 1.0))


        elif 'Norm' in classname:
            config = self.config['norm']
            if hasattr(module, 'weight') and module.weight is not None:
                nn.init.constant_(module.weight, config.get('weight', 1.0))
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.constant_(module.bias, config.get('bias', 0.0))


        elif 'Embedding' in classname:
            config = self.config['embedding']
            if hasattr(module, 'weight'):
                nn.init.normal_(module.weight, mean=0.0, std=config.get('std', 0.02))

        if hasattr(module, 'complex_weights'):
            config = self.config['complex']

            h, w, num_filters, _ = module.complex_weights.shape
            module.complex_weights.data = torch.randn_like(module.complex_weights) * config.get('std', 0.02)

    def _scale_residual_branches(self):
        scale = self.config.get('residual_scale', 0.1)

        for name, module in self.model.named_modules():

            if 'residual' in name.lower() or 'shortcut' in name.lower():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    with torch.no_grad():
                        module.weight.data *= scale
                        if module.bias is not None:
                            module.bias.data *= scale


def init_vit_boundary_fusion(model):
    for name, module in model.named_modules():
        classname = module.__class__.__name__

        if 'boundary_adapter' in name:
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)


        elif 'dynamic' in name and isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, gain=1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)


        elif 'fc_ab' in name and isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        if hasattr(module, 'complex_weights'):
            std = 0.02
            module.complex_weights.data = torch.randn_like(module.complex_weights) * std

        if isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            if hasattr(module, 'weight') and module.weight is not None:
                nn.init.constant_(module.weight, 1.0)
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

        if isinstance(module, nn.PReLU):
            nn.init.constant_(module.weight, 0.25)


def init_transformer_layers(model, std=0.02):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):

            nn.init.trunc_normal_(module.weight, std=std, a=-2 * std, b=2 * std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        elif isinstance(module, nn.Embedding):

            nn.init.trunc_normal_(module.weight, std=std, a=-2 * std, b=2 * std)

        elif isinstance(module, (nn.LayerNorm, nn.GroupNorm)):
            if hasattr(module, 'weight') and module.weight is not None:
                nn.init.constant_(module.weight, 1.0)
            if hasattr(module, 'bias') and module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
