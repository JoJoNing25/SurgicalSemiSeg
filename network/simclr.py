import torch
import math
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import random
import numpy as np
from torch import nn
from PIL import Image
from network.util import get_aspp, get_trunk, make_seg_head, Upsample, initialize_weights, create_circular_mask
from typing import List, Optional, Tuple
# create a PyTorch module for the SimCLR model


class SimCLR(nn.Module):
    def __init__(self, backbone='resnet-101'):
        super().__init__()
        self.trunk = backbone
        self.backbone, _, _, high_level_ch = get_trunk(self.trunk)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        if self.trunk =='unet':
            self.projection_head = SimCLRProjectionHead(
            input_dim=high_level_ch,
            hidden_dim=256,
            output_dim=128
            )
        elif self.trunk == 'vit':
            self.projection_head = SimCLRProjectionHead(
            input_dim=high_level_ch,
            hidden_dim=256,
            output_dim=128
            )
        else:
            self.projection_head = SimCLRProjectionHead(
            input_dim=high_level_ch,
            hidden_dim=512,
            output_dim=128
            )

    def forward(self, x):
        if self.trunk in ['unet', 'vit']:
            x = self.backbone(x)
        else:
            _, _, x = self.backbone(x)
        if self.trunk != 'vit':
            x = self.avgpool(x)
            z = self.projection_head(x.flatten(start_dim=1))
        else:
            z = self.projection_head(x)
        return z


class BatchNorm1dNoBias(nn.BatchNorm1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bias.requires_grad = False


class SimCLRLarge(nn.Module):
    def __init__(self, backbone='resnet-101', projection_dim=2048, get_features=True):
        super().__init__()
        self.trunk = backbone
        self.get_features = get_features
        self.backbone, _, _, high_level_ch = get_trunk(self.trunk)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection_head = nn.Sequential(
            nn.Linear(high_level_ch, 8192, bias=False),
            nn.BatchNorm1d(8192),
            nn.ReLU(inplace=True),
            nn.Linear(8192, 8192, bias=False),
            nn.BatchNorm1d(8192),
            nn.ReLU(inplace=True),
            nn.Linear(8192, projection_dim, bias=False),
            BatchNorm1dNoBias(projection_dim)
        )

    def forward(self, x):
        if self.trunk =='unet':
            f = self.backbone(x)
        else:
            _, _, f = self.backbone(x)
        f = self.avgpool(f)
        z = self.projection_head(f.flatten(start_dim=1))
        if self.get_features:
            return f, z
        return z


class ProjectionHead(nn.Module):
    """Base class for all projection and prediction heads.
    Args:
        blocks:
            List of tuples, each denoting one block of the projection head MLP.
            Each tuple reads (in_features, out_features, batch_norm_layer,
            non_linearity_layer).
    Examples:
        >>> # the following projection head has two blocks
        >>> # the first block uses batch norm an a ReLU non-linearity
        >>> # the second block is a simple linear layer
        >>> projection_head = ProjectionHead([
        >>>     (256, 256, nn.BatchNorm1d(256), nn.ReLU()),
        >>>     (256, 128, None, None)
        >>> ])
    """

    def __init__(self, blocks: List[Tuple[int, int, Optional[nn.Module], Optional[nn.Module]]]):
        super(ProjectionHead, self).__init__()

        layers = []
        for input_dim, output_dim, batch_norm, non_linearity in blocks:
            use_bias = not bool(batch_norm)
            layers.append(nn.Linear(input_dim, output_dim, bias=use_bias))
            if batch_norm:
                layers.append(batch_norm)
            if non_linearity:
                layers.append(non_linearity)
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor):
        """Computes one forward pass through the projection head.
        Args:
            x:
                Input of shape bsz x num_ftrs.
        """
        return self.layers(x)


class SimCLRProjectionHead(ProjectionHead):
    """Projection head used for SimCLR.
    "We use a MLP with one hidden layer to obtain zi = g(h) = W_2 * σ(W_1 * h)
    where σ is a ReLU non-linearity." [0]
    [0] SimCLR, 2020, https://arxiv.org/abs/2002.05709
    """

    def __init__(self,
                 input_dim: int = 2048,
                 hidden_dim: int = 2048,
                 output_dim: int = 128):
        super(SimCLRProjectionHead, self).__init__([
            (input_dim, hidden_dim, None, nn.ReLU(True)),
            (hidden_dim, output_dim, None, None),
        ])
