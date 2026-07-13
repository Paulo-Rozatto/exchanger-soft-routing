from torch import Tensor
import torch.nn as nn
import math


class Segmentor(nn.Module):
    def __init__(
        self,
        positional_encoding: nn.Module,
        temporal_encoder: nn.Module,
        spatial_encoder: nn.Module,
        cls_in_dim: int,
        num_classes: int,
        **kwargs
    ):
        super().__init__()

        self.positional_encoding = positional_encoding
        self.temporal_encoder = temporal_encoder
        self.spatial_encoder = spatial_encoder
        self.cls_head = nn.Conv2d(cls_in_dim, num_classes, kernel_size=1)
        
        r = 0.01
        nn.init.constant_(self.cls_head.bias, -1.0 * math.log((1 - r) / r)) # type: ignore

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
        x: [B, T, C, H, W]
        dates: [B, T]
        temporal_mask: [B, T]
        padding_mask: [B, T, H, W]
        """
        B, T, C, H, W = x.shape
        num_patches = H * W

        # b t c h w -> b t c (h w) -> (b (h w)) t c
        x = x.reshape(B, T, C, num_patches) \
            .permute(0, 3, 1, 2) \
            .contiguous() \
            .flatten(0, 1)

        # b t h w -> b t (h w) -> (b (h w)) t
        padding_mask = padding_mask \
            .view(B, T, num_patches) \
            .permute(0, 2, 1) \
            .flatten(0, 1)

        pe = self.positional_encoding(
            dates,
            key_padding_mask=temporal_mask
        )
        pe = pe.repeat_interleave(num_patches, dim=0).transpose(0, 1)

        x = self.temporal_encoder(x, pe, padding_mask)

        # (b (h w)) t c -> b (h w) c -> b c (h w) -> b c h w
        x = self.temporal_mean(x, padding_mask) \
            .reshape(B, num_patches, -1) \
            .transpose(1, 2) \
            .contiguous() \
            .view(B, -1, H, W)

        x = self.spatial_encoder(x)
        x = self.cls_head(x)

        return x
