import torch
from einops import rearrange
from torch import nn

from config.ExperimentConfig import ExperimentConfig
from modules.DFPA import DFPA
from modules.DyLP import DyLP
from modules.DyT import DyT
from modules.SGFA import SGFA
from modules.TSFA import TSFA


class PFTF(nn.Module):
    def __init__(self, config: ExperimentConfig, in_channels=1, num_classes=16,
                 dim=32, patch_size=15, weight_init_value=6):
        super().__init__()
        self.mid_dim = config.mid_dim
        threed_kernel = (3, 3, 3)
        sub_dim = in_channels - 2
        if in_channels < 3:
            threed_kernel = (in_channels, 3, 3)
            sub_dim = in_channels - 1

        self.is_apply_DyT = config.is_apply_DyT
        if self.is_apply_DyT:
            self.DyT = DyT(weight_init_value=weight_init_value)

        self.conv3d_features = nn.Sequential(
            nn.Conv3d(1, self.mid_dim, kernel_size=threed_kernel),
            nn.BatchNorm3d(self.mid_dim),
            nn.ReLU(),
        )
        self.conv2d_features = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=(3, 3)),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
        )
        self.FA = DFPA(dim, patch_size - 4, num_heads=4, init_cutoff=0.0)
        self.sga1 = SGFA(embed_dim=dim, num_heads=8)
        self.gcn = TSFA(
            in_ch=dim,
            hidden_chs=[32, 32, dim],
            coord_influence=False,
            H=config.patch_size - 4,
            W=config.patch_size - 4,
            topk=7,
            device=config.device,
        )
        self.DyLP1 = DyLP(self.mid_dim * sub_dim, dim)
        self.DyLP2 = DyLP(dim * 3, dim)
        self.coor_proj = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
        )
        self.AvgPooling = nn.AdaptiveMaxPool2d((3, 3))
        self.flat = nn.Flatten()
        self.classifier = nn.Sequential(
            nn.Linear(dim * 3 * 3 + 8, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

        for module in (self.classifier, self.coor_proj):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.normal_(module.bias, std=1e-6)

    def forward(self, x, coor):
        coor_mat = x[:, :, -2:, :, :].squeeze(1)[:, :, 2:-2, 2:-2]
        if self.is_apply_DyT:
            x = self.DyT(x)

        x = self.conv3d_features(x)
        x = rearrange(x, "b c h w y -> b (c h) w y")
        x = self.DyLP1(x)
        x = self.conv2d_features(x)

        frequency_features = self.DyLP2(self.FA(x)) + x
        topology_features = self.gcn(x, coor_mat)
        frequency_features = self.sga1(b=x, a=frequency_features)
        topology_features = self.sga1(b=x, a=topology_features)
        x = frequency_features + topology_features + x

        coor = self.coor_proj(coor)
        x = self.AvgPooling(x)
        fused_feature_map = self.flat(x)
        logits = self.classifier(torch.cat([fused_feature_map, coor], dim=1))
        return logits, fused_feature_map
