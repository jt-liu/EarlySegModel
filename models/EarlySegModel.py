import timm
import math
import torch.nn.functional as F
import torch
import torch.nn as nn
from .InitModelPara import init_weights


class ViTBackbone(nn.Module):
    def __init__(self, model_name='dinov3_vits16', dino_pretrained=True):
        super().__init__()
        if model_name == 'dinov3_vits16':
            self.model = torch.hub.load("./dinov3", model_name, source='local',
                                        pretrained=dino_pretrained,
                                        weights="./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
        elif model_name == 'dinov3_vitb16':
            self.model = torch.hub.load("./dinov3", model_name, source='local',
                                        pretrained=dino_pretrained,
                                        weights="./ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
        self.intermediate_layer_idx = [2, 5, 8, 11]

    def forward(self, x):
        features = self.model.get_intermediate_layers(
            x,
            n=self.intermediate_layer_idx,
            return_class_token=False,
            reshape=True
        )
        return features


class HRNetw18(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.model = timm.create_model(
            'hrnet_w18.ms_aug_in1k',
            pretrained=pretrained,
            features_only=True,
        )

    def forward(self, x):
        features = self.model(x)
        return [features[0], features[1]]


class SAFC(nn.Module):

    def __init__(self, dim, hidden_ratio=0.25, eps=1e-4):
        super().__init__()
        hidden_dim = max(8, int(dim * hidden_ratio))
        self.dim = dim
        self.eps = eps

        self.param_gen = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 2 * dim, 1)
        )

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 2 * dim, 1)
        )

        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def _build_radial_grid(self, h, w, device, dtype):
        yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(h, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, w)
        rr = torch.sqrt(xx ** 2 + yy ** 2)
        return rr

    def forward(self, x):
        b, c, h, w = x.shape
        assert c == self.dim

        x_float = x.float()

        params = self.param_gen(x_float)
        alpha, beta_raw = params.chunk(2, dim=1)

        beta = F.softplus(beta_raw) + self.eps

        rr = self._build_radial_grid(h, w, x.device, x_float.dtype)
        rr = rr.view(1, 1, h, w)

        low_mask = torch.sigmoid(alpha - beta * rr)
        high_mask = 1.0 - low_mask

        fft_x = torch.fft.fft2(x_float, norm="ortho")
        fft_x = torch.fft.fftshift(fft_x, dim=(-2, -1))

        low_fft = fft_x * low_mask
        high_fft = fft_x * high_mask

        low_feat = torch.fft.ifft2(
            torch.fft.ifftshift(low_fft, dim=(-2, -1)),
            norm="ortho"
        ).real

        high_feat = torch.fft.ifft2(
            torch.fft.ifftshift(high_fft, dim=(-2, -1)),
            norm="ortho"
        ).real

        gates = self.gate(x_float)
        g_low, g_high = gates.chunk(2, dim=1)
        g_low = torch.sigmoid(g_low)
        g_high = torch.sigmoid(g_high)

        out = g_low * low_feat + g_high * high_feat

        return self.proj(out) + x


class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=True):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2 * math.pi

    def forward(self, x):
        not_mask = torch.ones((x.shape[0], x.shape[2], x.shape[3]), device=x.device)
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()

        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=False)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.ReLU(inplace=True)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout4 = nn.Dropout(dropout)

    def forward(self, tgt, memory, memory_mask=None, pos=None, query_pos=None):
        q = tgt + query_pos if query_pos is not None else tgt
        k = memory + pos if pos is not None else memory
        v = memory

        tgt2, _ = self.cross_attn(query=q, key=k, value=v, attn_mask=memory_mask)

        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        q = tgt + query_pos if query_pos is not None else tgt
        k = tgt + query_pos if query_pos is not None else tgt
        v = tgt

        tgt2, _ = self.self_attn(query=q, key=k, value=v)

        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout4(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class Decoder(nn.Module):
    def __init__(self, img_size, embedding_dim, n_classes, cnn_out_channels, num_queries, features, use_safc=True):
        super().__init__()
        self.img_size = img_size
        self.n_classes = n_classes
        self.num_queries = num_queries
        self.features = features
        self.use_safc = use_safc

        def _proj_block(in_channels, out_channels, apply_safc):
            layers = []
            if apply_safc:
                layers.append(SAFC(in_channels))
            layers.extend([
                nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(inplace=True)
            ])
            return nn.Sequential(*layers)

        self.dino_projects = nn.ModuleList([
            _proj_block(embedding_dim, features, self.use_safc)
            for _ in range(4)
        ])
        self.dino_fusion = _proj_block(features * 4, features, self.use_safc)

        self.pe_layer = PositionEmbeddingSine(num_pos_feats=features // 2, normalize=True)

        self.pixel_embed_proj = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(cnn_out_channels[1], cnn_out_channels[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(cnn_out_channels[0]),
            nn.LeakyReLU(inplace=True)
        )
        self.pixel_embed_up = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(cnn_out_channels[0] * 2, features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(features),
            nn.LeakyReLU(inplace=True)
        )

        self.query_embed = nn.Embedding(num_queries, features)
        self.query_pos = nn.Embedding(num_queries, features)

        self.num_layers = 3
        self.nhead = 4
        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model=features, nhead=self.nhead,
                                    dim_feedforward=2048, dropout=0.1)
            for _ in range(self.num_layers)
        ])

        self.class_head = nn.Sequential(
            nn.Linear(features, features),
            nn.LeakyReLU(),
            nn.Linear(features, n_classes + 1)
        )
        self.mask_embed_head = nn.Sequential(
            nn.Linear(features, features),
            nn.LeakyReLU(),
            nn.Linear(features, features)
        )

    def get_attention_mask(self, mask_logits, memory_shapes, device):
        combined_masks = []

        for (h, w) in memory_shapes:
            mask = F.interpolate(mask_logits, size=(h, w), mode="bilinear", align_corners=False)

            attn_mask = torch.zeros_like(mask, device=device)
            attn_mask[mask < 0] = float('-inf')

            combined_masks.append(attn_mask.flatten(2))

        final_mask = torch.cat(combined_masks, dim=2)

        final_mask = final_mask.unsqueeze(1).repeat(1, self.nhead, 1, 1).flatten(0, 1)

        is_all_inf = final_mask.isinf().all(dim=-1, keepdim=True)
        final_mask = final_mask.masked_fill(is_all_inf, 0.0)

        return final_mask

    def forward(self, dino_feats, cnn_feats):
        pixel_embeddings = self.pixel_embed_proj(cnn_feats[1])
        pixel_embeddings = self.pixel_embed_up(torch.cat([pixel_embeddings, cnn_feats[0]], dim=1))

        patch_h, patch_w = self.img_size[0] // 16, self.img_size[1] // 16
        spatial_shapes = [(patch_h, patch_w)]

        dino_proj = []
        for i, fused_feat in enumerate(dino_feats):
            dino_proj.append(self.dino_projects[i](fused_feat))
        dino_proj = torch.cat(dino_proj, dim=1)
        dino_proj = self.dino_fusion(dino_proj)

        dino_poses = self.pe_layer(dino_feats[0])

        memory = dino_proj.flatten(2).permute(2, 0, 1)
        pos_memory = dino_poses.flatten(2).permute(2, 0, 1)

        bs = pixel_embeddings.shape[0]
        output = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        query_pos = self.query_pos.weight.unsqueeze(1).repeat(1, bs, 1)

        attn_mask = None

        all_class_logits = []
        all_mask_logits = []
        for i, layer in enumerate(self.decoder_layers):
            output = layer(tgt=output, memory=memory, memory_mask=attn_mask, pos=pos_memory, query_pos=query_pos)

            current_hs = output.transpose(0, 1)

            mask_embed = self.mask_embed_head(current_hs)
            class_logits = self.class_head(current_hs)

            mask_logits = torch.einsum("bnc, bchw -> bnhw", mask_embed, pixel_embeddings)

            all_class_logits.append(class_logits)
            all_mask_logits.append(mask_logits)

            if i < len(self.decoder_layers) - 1:
                attn_mask = self.get_attention_mask(mask_logits.detach(), spatial_shapes, output.device)

        if self.training:
            return all_class_logits, all_mask_logits
        return all_class_logits[-1], all_mask_logits[-1]


class EarlySegModel(nn.Module):
    def __init__(self, model_name, img_size, n_classes=3, features=128, use_safc=True, dino_pretrained=True):
        super().__init__()
        self.dino_backbone = ViTBackbone(model_name, dino_pretrained=dino_pretrained)
        self.cnn_backbone = HRNetw18()
        if model_name == 'dinov3_vits16':
            embedding_dim = 384
        elif model_name == 'dinov3_vitb16':
            embedding_dim = 768
        self.decoder = Decoder(img_size=img_size, embedding_dim=embedding_dim, n_classes=n_classes,
                               cnn_out_channels=[64, 128],
                               num_queries=30, features=features, use_safc=use_safc)
        self.decoder.apply(lambda m: init_weights(m, init_type='trunc_normal'))

    def forward(self, x):
        self.dino_backbone.eval()
        with torch.no_grad():
            dino_feats = self.dino_backbone(x)
        cnn_feats = self.cnn_backbone(x)
        out = self.decoder(dino_feats, cnn_feats)
        return out


if __name__ == '__main__':
    from thop import profile

    model = HRNetw18()
    input1 = torch.randn(1, 3, 512, 512)
    flops, params = profile(model.cpu(), inputs=(input1,))
    print('FLOPs = ' + str(flops / 1000 ** 3) + 'G')
    print('Params = ' + str(params / 1000 ** 2) + 'M')
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2fM" % (total / 1e6))

    model = EarlySegModel(model_name='dinov3_vitb16', img_size=(512, 512), n_classes=3).cuda()
    input1 = torch.randn(1, 3, 512, 512)
    flops, params = profile(model.cpu(), inputs=(input1,))
    print('FLOPs = ' + str(flops / 1000 ** 3) + 'G')
    print('Params = ' + str(params / 1000 ** 2) + 'M')
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2fM" % (total / 1e6))

    from PIL import Image
    import torchvision.transforms as T

    img_path = r"./1.2.826.0.1.3680043.2.461.12519924.1430510969.jpg"
    transform = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    try:
        img = Image.open(img_path).convert('RGB')
        x = transform(img).unsqueeze(0).cuda()
        print(f"Successfully loaded image from: {img_path}")
    except Exception as e:
        print(f"Error loading image: {e}, falling back to random tensor.")
        x = torch.randn(1, 3, 512, 512).cuda()

    import matplotlib.pyplot as plt
    import torchvision.utils as vutils

    vit = ViTBackbone(model_name='dinov3_vitb16').cuda()
    vit.eval()
    with torch.no_grad():
        dino_feats = vit(x)

    for i, feat in enumerate(dino_feats):
        C = feat.shape[1]

        feat_min = feat.amin(dim=(2, 3), keepdim=True)
        feat_max = feat.amax(dim=(2, 3), keepdim=True)
        feat_norm = (feat - feat_min) / (feat_max - feat_min + 1e-8)

        feat_reshaped = feat_norm[0].unsqueeze(1)

        nrow = int(math.sqrt(C))
        grid_img = vutils.make_grid(feat_reshaped, nrow=nrow, padding=1, normalize=False)

        plt.figure(figsize=(15, 15))

        plt.imshow(grid_img[0].cpu().numpy(), cmap='viridis')
        plt.title(f"Feature Map {i + 1} (Layer {vit.intermediate_layer_idx[i]}) - All {C} Channels")
        plt.axis('off')
        plt.tight_layout()
        save_path = f'vit_features_vis_layer_{vit.intermediate_layer_idx[i]}.png'
        plt.savefig(save_path)
        print(f"Saved {save_path}")
        plt.show()
