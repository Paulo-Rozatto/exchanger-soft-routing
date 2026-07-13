# =============================================================================
# LinearLayer copied from:
# https://github.com/TotalVariation/Exchanger4SITS
#
# Exchanger4SITS is licensed under the MIT License.
#
# =============================================================================

from torch import nn, Tensor
from typing import Optional
from timm.layers.create_act import get_act_layer
from timm.layers.weight_init import trunc_normal_
from .norms import NormLayer


class LinearLayer(nn.Module):
    def __init__(self, in_dim, out_dim, norm_type='layernorm', act_type='gelu', bias=False):
        super(LinearLayer, self).__init__()

        self.fc = nn.Linear(in_dim, out_dim, bias=bias)
        self.norm_layer = NormLayer(norm_type, out_dim)
        self.act = get_act_layer(act_type)() # type: ignore

        self._init_weights()

    def _init_weights(self,):
        trunc_normal_(self.fc.weight, std=0.02, a=-0.02, b=0.02)
        if self.fc.bias is not None:
            nn.init.constant_(self.fc.bias, 0.)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None):
        x = self.fc(x)
        x = self.norm_layer(x, mask)
        x = self.act(x)
        return x
