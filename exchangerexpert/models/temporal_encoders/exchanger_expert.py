from typing import List, Tuple, Optional

from typing import Optional

import numpy as np

import torch
from torch.nn import functional as F
from torch import nn, Tensor
from torch.nn.init import trunc_normal_

from torchvision.ops import StochasticDepth
from timm.layers.drop import DropPath
from ..layers.linear import LinearLayer


class ExBlock(nn.Module):
    """
    Feature Update by Exchanging Information (Cross-Attention)
    with an External Memory Module.
    """

    def __init__(self,
                 embed_dims: int,
                 num_group_tokens: int,
                 num_experts: int,
                 pe_dim: int = 128,
                 add_pos_token: bool = True,
                 num_heads: int = 8,
                 act_type: str = 'gelu',
                 norm_type: str = 'layernorm',
                 ffn_ratio: float = 4.0,
                 qkv_bias: bool = True,
                 drop: float = 0.0,
                 attn_drop: float = 0.0,
                 drop_path: float = 0.0,
                 mixer_depth: int = 1,
                 mixer_token_expansion: float = 0.5,
                 mixer_channel_expansion: float = 4.0,
                 untied_pos_encode: bool = True,
                 ):
        super(ExBlock, self).__init__()

        assert num_group_tokens % num_experts == 0
        "Error: Number of group tokens has to be divisble by the number of experts."

        assert norm_type == 'layernorm'
        "Unimplemented error: Only LayerNorm is currently supported."

        assert act_type == 'gelu'
        "Unimplemented error: Only GELU activation is currently supported."

        assert add_pos_token
        "Unimplemented error: Only add_pos_token=True is currently supported."

        self.attn_drop = attn_drop
        self.num_heads = num_heads
        self.num_group_tokens = num_group_tokens
        self.num_experts = num_experts

        # self.drop_path = StochasticDepth(
        #     p=drop_path, mode='row') if drop_path > 0. else nn.Identity()
        self.drop_path = DropPath(
            drop_prob=drop_path) if drop_path > 0. else nn.Identity()

        assert embed_dims % num_heads == 0, "Error: embed_dims has to be divisible by num_heads"
        self.head_dim = embed_dims // num_heads

        # Positional encoding
        assert untied_pos_encode, "Unimplemented error: Only untied_pos_encode=True is currently supported."

        self.group_token_pe_nwd = nn.Parameter(
            torch.zeros(1, num_group_tokens, embed_dims))
        trunc_normal_(self.group_token_pe_nwd, std=.02, a=-.02, b=.02)

        pe_dim = embed_dims

        self.scale = float(self.head_dim * 2) ** -0.5
        self.pos_q_norm = nn.LayerNorm(embed_dims)
        self.pos_k_norm = nn.LayerNorm(pe_dim)
        self.pos_k_proj = nn.Linear(pe_dim, embed_dims)

        # Group
        self.group_token_nwd = nn.Parameter(
            torch.zeros(1, num_group_tokens, embed_dims))
        trunc_normal_(self.group_token_nwd, std=.02, a=-.02, b=.02)

        self.norm_q_group = nn.LayerNorm(embed_dims)
        self.norm_k_group = nn.LayerNorm(embed_dims)
        self.proj_k_group = nn.Linear(embed_dims, embed_dims, bias=qkv_bias)

        # Propagate
        assert mixer_depth == 1, "Unimplemented error: Only mixer_depth=1 is currently supported."
        self.update_patch_norm = nn.LayerNorm(embed_dims)
        self.update_channel_norm = nn.LayerNorm(embed_dims)
        self.update_mixer_patch = nn.Sequential(
            nn.Linear(num_group_tokens, int(
                embed_dims * mixer_token_expansion)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(embed_dims * mixer_token_expansion),
                      num_group_tokens),
            nn.Dropout(drop)
        )

        self.update_mixer_channel_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims, int(
                    embed_dims * mixer_channel_expansion)),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(int(embed_dims * mixer_channel_expansion), embed_dims),
                nn.Dropout(drop)
            )
            for _ in range(self.num_experts)
        ])

        # Ungroup
        self.norm_q_ungroup = nn.LayerNorm(embed_dims)
        self.norm_k_ungroup = nn.LayerNorm(embed_dims)

        self.proj_q_ungroup = nn.Linear(embed_dims, embed_dims, bias=qkv_bias)
        self.proj_k_ungroup = nn.Linear(embed_dims, embed_dims, bias=qkv_bias)
        self.proj_v_ungroup = nn.Linear(embed_dims, embed_dims, bias=qkv_bias)

        self.proj_attn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.Dropout(drop)
        )
        self.ffn_norm = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, int(embed_dims * ffn_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(embed_dims * ffn_ratio), embed_dims),
            nn.Dropout(drop)
        )
        self.proj = nn.Linear(embed_dims * 2, embed_dims, bias=True)

        self.apply(self._reset_parameters)

    def _reset_parameters(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02, a=-0.02, b=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward_original(self, x: torch.Tensor, pos: torch.Tensor, pad_mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: image tokens, shape [B, T, C] (batch, temporal, channels)
            pos: positional encoding, shape [B, T, C]
            pad_mask: padding mask, shape [B, T], dtype=bool (True = padding, False = not padding)
        Returns:
            feat: shape [B, T, C]
        """
        B, T, _ = x.shape

        # Positional encoding to attention bias
        q_pe = self.pos_q_norm(self.group_token_pe_nwd) \
            .expand(B, -1, -1) \
            .view(B, -1, self.num_heads, self.head_dim) \
            .transpose(1, 2)
        # k_pe = self.pos_k_proj(self.pos_k_norm(pos)) \
        #     .view(B, -1, self.num_heads, self.head_dim) \
        #     .transpose(1, 2)
        k_pe = self.pos_k_norm(pos) \
            .view(B, -1, self.num_heads, self.head_dim) \
            .transpose(1, 2)
        attn_bias = (q_pe * self.scale) @ k_pe.transpose(-2, -1)

        if pad_mask is not None:
            mask = pad_mask.expand(B, -1).view(B, 1, 1, T)
            attn_bias = attn_bias.masked_fill(mask, float('-inf'))

        # Group
        group_tokens = self.group_token_nwd.expand(B, -1, -1)
        q = self.norm_q_group(group_tokens)
        k = self.norm_k_group(x)
        v = k

        # k = self.proj_k_group(k)

        q = q.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        out = F.scaled_dot_product_attention(
            q, k, v,
            scale=self.scale,
            attn_mask=attn_bias,
            dropout_p=self.attn_drop if self.training else 0.0
        )

        out = out.permute(0, 2, 1, 3).contiguous().view(
            B, self.num_group_tokens, -1)
        out = group_tokens + self.drop_path(out)

        # Propagate
        out_c = self.update_channel_norm(out)
        mix = torch.empty(out_c.shape, device=out_c.device, dtype=out_c.dtype)
        for g, layer in enumerate(self.update_mixer_channel_layers):
            mix[:, g] = layer(out_c[:, g])
        out = out + self.drop_path(mix)

        mix = self.update_mixer_patch(
            self.update_patch_norm(out).transpose(1, 2)
        ).transpose(1, 2)
        out = out + self.drop_path(mix)

        # Ungroup
        q = self.norm_q_ungroup(x)
        k = self.norm_k_ungroup(out)
        v = k

        q = self.proj_q_ungroup(q)
        k = self.proj_k_ungroup(k)
        v = self.proj_v_ungroup(v)

        q = q.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        out = F.scaled_dot_product_attention(
            q, k, v,
            scale=self.scale,
            attn_mask=attn_bias.transpose(-2, -1),
            dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.permute(0, 2, 1, 3).contiguous().view(B, T, -1)
        out = self.proj_attn(out)
        out = self.drop_path(out)

        out = torch.cat([x, out], dim=-1)
        out = self.proj(out)
        nomrm_sdpa_out = self.ffn_norm(out)
        out = out + self.ffn(nomrm_sdpa_out)

        return out

    def forward(self, x: torch.Tensor, pos: torch.Tensor, pad_mask: Optional[torch.Tensor] = None):
        B, T, _ = x.shape

        # Positional encoding to attention bias
        q_pe = self.pos_q_norm(self.group_token_pe_nwd) \
            .expand(B, -1, -1) \
            .view(B, -1, self.num_heads, self.head_dim) \
            .transpose(1, 2)
        k_pe = self.pos_k_proj(self.pos_k_norm(pos)) \
            .view(B, -1, self.num_heads, self.head_dim) \
            .transpose(1, 2)
        attn_bias = (q_pe * self.scale) @ k_pe.transpose(-2, -1)

        # Group Attention
        group_tokens = self.group_token_nwd.expand(B, -1, -1)
        q = self.norm_q_group(group_tokens)
        k = self.norm_k_group(x)
        v = k

        # k = self.proj_k_group(k)

        q = q.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Manual attention for group attention
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale + attn_bias

        if pad_mask is not None:
            mask = pad_mask.view(B, 1, 1, T)  # broadcast over heads & queries
            attn_scores = attn_scores.masked_fill(mask, -1e9)

        attn_weights = attn_scores.softmax(dim=-1)

        if pad_mask is not None:
            mask = pad_mask.expand(B, -1).view(B, 1, 1, T)
            attn_weights = attn_weights.masked_fill(mask, 0.0)
        attn_out = (attn_weights @ v)

        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(
            B, self.num_group_tokens, -1)

        out = group_tokens + self.drop_path(attn_out)

        mix = self.update_mixer_patch(self.update_patch_norm(
            out).transpose(1, 2)).transpose(1, 2)
        out = out + self.drop_path(mix)

        out_c = self.update_channel_norm(out)
        mix = torch.empty_like(out_c)
        for g, layer in enumerate(self.update_mixer_channel_layers):
            mix[:, g] = layer(out_c[:, g % self.num_experts])
        out = out + self.drop_path(mix)

        # Ungroup Attention
        q = self.norm_q_ungroup(x)
        k = self.norm_k_ungroup(out)
        v = k

        # q = self.proj_q_ungroup(q)
        # k = self.proj_k_ungroup(k)
        v = self.proj_v_ungroup(v)

        # q = q.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # k = k.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Manual attention for ungroup attention
        # attn_scores = (q @ k.transpose(-2, -1)) * \
        #     self.scale + attn_bias.transpose(-2, -1)
        attn_weights = attn_scores.softmax(dim=-2)
        attn_out = (attn_weights.transpose(-2, -1) @ v)

        # attn_weights = attn_scores.softmax(dim=-1)
        # attn_out = (attn_weights @ v)

        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, T, -1)

        out = self.proj_attn(attn_out)
        out = self.drop_path(out)

        out = torch.cat([x, out], dim=-1)
        out = self.proj(out)
        norm_sdpa_out = self.ffn_norm(out)
        out = out + self.ffn(norm_sdpa_out)

        return out


class ExchangerExpert(nn.Module):
    def __init__(
        self,
        embed_dims: List[int],
        num_token_list: List[int],
        num_expert_list: List[int],
        num_heads_list: List[int],
        in_channels: int,
        pe_dim: int,
        drop_path_rate: float = 0.0,
        mlp_norm: str = "layernorm",
        mlp_act: str = "gelu",
        **kwargs,
    ):
        super().__init__()

        num_stages = len(num_token_list)
        assert len(embed_dims) == len(num_heads_list) == num_stages
        dpr = np.linspace(0, drop_path_rate, num_stages)

        self.mlp_layers = nn.ModuleList()
        self.temp_encoder_blocks = nn.ModuleList()

        for i in range(num_stages):
            self.mlp_layers.append(
                LinearLayer(
                    in_dim=in_channels if i == 0 else embed_dims[i - 1],
                    out_dim=embed_dims[i],
                    norm_type=mlp_norm,
                    act_type=mlp_act,
                    bias=False,
                )
            )

            self.temp_encoder_blocks.append(
                ExBlock(
                    embed_dims=embed_dims[i],
                    num_group_tokens=num_token_list[i],
                    num_experts=num_expert_list[i],
                    num_heads=num_heads_list[i],
                    drop_path=dpr[i],
                    pe_dim=pe_dim,
                    **kwargs,
                )
            )

        self.num_stages = num_stages
        self.out_dim = embed_dims[-1]

    def forward(
            self,
            x: Tensor,
            temp_pos: Tensor,
            temp_mask: Optional[Tensor] = None,
            **kwargs
    ) -> Tensor:
        """
        Args Shape:
            x: [B, T, C]
            temp_pos: [T, B, C]
            temp_mask: [B, T]
        """

        for i in range(self.num_stages):
            x = self.mlp_layers[i](x)
            x = self.temp_encoder_blocks[i](
                x, temp_pos.transpose(0, 1), temp_mask)

        return x
