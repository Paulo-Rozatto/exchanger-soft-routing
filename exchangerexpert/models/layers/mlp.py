from functools import partial

import torch
from torch import nn, Tensor

from timm.layers.create_act import get_act_layer
from timm.layers.weight_init import trunc_normal_
from timm.layers.drop import DropPath

import collections
from itertools import repeat

from .norms import NormLayer

# From PyTorch internals
def _ntuple(n):

    def parse(x):
        if isinstance(x, collections.abc.Iterable): # type: ignore
            return x
        return tuple(repeat(x, n))

    return parse

to_2tuple = _ntuple(2)


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class FFN(nn.Module):

    def __init__(self,
                 embed_dims,
                 dim_ffd,
                 num_fcs=2,
                 act_type='gelu',
                 norm_type='layernorm',
                 ffn_drop=0.,
                 drop_path=0.,
                 init_values=None,
                 **kwargs):
        super(FFN, self).__init__()
        # Implementation of Feedforward model
        assert num_fcs >= 2 , f'num_fcs should be no less than 2. got {num_fcs}.'

        layers = []
        in_channels = embed_dims
        for _ in range(num_fcs - 1):
            layers.append(
                nn.Sequential(
                    nn.Linear(in_channels, dim_ffd),
                    get_act_layer(act_type)(), # type: ignore
                    nn.Dropout(ffn_drop)
                ))
            in_channels = dim_ffd
        layers.append(nn.Linear(dim_ffd, embed_dims))
        layers.append(nn.Dropout(ffn_drop))
        self.layers = nn.Sequential(*layers)

        self.norm = NormLayer(norm_type, embed_dims)

        self.drop_path = DropPath(drop_prob=drop_path) if drop_path > 0. else nn.Identity()
        self.ls = LayerScale(embed_dims, init_values=init_values) if init_values else nn.Identity()

        self.apply(self._reset_parameters)

    def _reset_parameters(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02, a=-0.02, b=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, tgt: Tensor):
        tgt2 = self.norm(tgt)
        tgt2 = self.layers(tgt2)
        tgt = tgt + self.drop_path(self.ls(tgt2))
        return tgt


class MLP(nn.Module):
    """ Very simple multi-layer perceptron """

    def __init__(
            self,
            input_dim,
            hidden_dim,
            output_dim,
            num_layers,
            activation='gelu',
    ):
        super(MLP, self).__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        self.activation = get_act_layer(activation)() # type: ignore

        self.apply(self._reset_parameters)

    def _reset_parameters(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02, a=-0.02, b=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.activation(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x
