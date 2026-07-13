from torch import Tensor
import torch.nn as nn
from .layers.projector import Projector, ClfLayer


class Classifier(nn.Module):
    def __init__(
        self,
        positional_encoding: nn.Module,
        temporal_encoder: nn.Module,
        num_classes: int,
        temp_out_dim: int,
        proj_hid_nlayers: int,
        proj_hid_dim: int,
        proj_norm_type: str,
        proj_act_type: str,
        proj_bot_dim: int,
        tau: int,
        **kwargs
    ):
        super().__init__()

        self.positional_encoding = positional_encoding
        self.temporal_encoder = temporal_encoder

        projector = Projector(
            feat_dim=temp_out_dim,
            input_l2_norm=True,
            hidden_layers=proj_hid_nlayers,
            hidden_dim=proj_hid_dim,
            bottleneck_dim=proj_bot_dim,
            norm_type=proj_norm_type,
            act_type=proj_act_type,
        )
        cls_layer = ClfLayer(proj_bot_dim, num_classes, tau=tau)
        self.cls_head = nn.Sequential(*[projector, cls_layer])


    def temporal_mean(self, x, mask, eps=1e-6):
        """
        x shape: [B, T, C]
        mask shape: [B, T]
        """
        rmask = ~(mask.bool())  # for non-padded elements
        n_elements = rmask.sum(dim=-1, keepdim=True).float()
        masked_mean = (x * rmask.unsqueeze(dim=-1)).sum(dim=-2)
        masked_mean /= (n_elements + eps)
        return masked_mean

    def forward(
        self,
        x: Tensor,
        dates: Tensor,
        temporal_mask: Tensor,
        padding_mask: Tensor,
    ) -> Tensor:
        """
        x: [B, T, C, N]
        dates: [B, T]
        temporal_mask: [B, T]
        padding_mask: [B, T, N]
        """
        B, T, C, N = x.shape

        # b t c n -> (bn) t c
        x = x.permute(0, 3, 1, 2) \
            .contiguous() \
            .flatten(0, 1)

        # b t n -> (bn) t
        padding_mask = padding_mask \
            .permute(0, 2, 1) \
            .flatten(0, 1)

        pe = self.positional_encoding(
            dates,
            key_padding_mask=temporal_mask
        )
        pe = pe.repeat_interleave(N, dim=0).transpose(0, 1)

        x = self.temporal_encoder(x, pe, padding_mask)

        x = self.temporal_mean(x, padding_mask) \
            .reshape(B, N, -1) \
            .mean(dim=1)

        x = self.cls_head(x)

        return x
