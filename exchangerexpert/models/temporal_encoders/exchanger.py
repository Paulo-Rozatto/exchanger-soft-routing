# =============================================================================
# Exchanger and its components copied and adapted from:
# https://github.com/TotalVariation/Exchanger4SITS
#
# Exchanger4SITS is licensed under the MIT License.
#
# Modifications:
# - Passings arguments to __init__ function directly instead of config file (classes GPBlock and Exchanger)
# =============================================================================

from typing import List, Tuple, Optional, Union

import torch
from torch import nn, Tensor

import numpy as np

from timm.layers.weight_init import trunc_normal_
from timm.layers.drop import DropPath

from ..layers.mlp import FFN
from ..layers.norms import NormLayer
from ..layers.mha import MultiHeadAttention
from ..layers.linear import LinearLayer


class MLPMixerLayer(nn.Module):
    def __init__(self,
                 num_tokens,
                 embed_dims,
                 token_expansion,
                 channel_expansion,
                 norm_type='layernorm',
                 drop_path=0.,
                 drop_out=0.,
                 **kwargs):

        super(MLPMixerLayer, self).__init__()

        token_mix_dims = int(token_expansion * embed_dims)
        channel_mix_dims = int(channel_expansion * embed_dims)

        self.token_mixer = nn.Sequential(
            nn.Linear(num_tokens, token_mix_dims),
            nn.GELU(),
            nn.Dropout(drop_out),
            nn.Linear(token_mix_dims, num_tokens),
            nn.Dropout(drop_out)
        )

        self.channel_mixer = nn.Sequential(
            nn.Linear(embed_dims, channel_mix_dims),
            nn.GELU(),
            nn.Dropout(drop_out),
            nn.Linear(channel_mix_dims, embed_dims),
            nn.Dropout(drop_out)
        )

        self.drop_path1 = DropPath(drop_prob=drop_path)
        self.drop_path2 = DropPath(drop_prob=drop_path)

        self.norm1 = NormLayer(norm_type, embed_dims)
        self.norm2 = NormLayer(norm_type, embed_dims)

    def forward(self, x):
        x = x + self.drop_path1(
            self.token_mixer(self.norm1(x).transpose(1, 2)).transpose(1, 2))
        x = x + self.drop_path2(self.channel_mixer(self.norm2(x)))
        return x


class MLPMixer(nn.Module):
    def __init__(self,
                 num_tokens,
                 embed_dims,
                 token_expansion=0.5,
                 channel_expansion=4.0,
                 depth=1,
                 norm_type='layernorm',
                 drop_path=0.,
                 drop_out=0.,
                 **kwargs):
        super(MLPMixer, self).__init__()
        layers = [
            MLPMixerLayer(num_tokens, embed_dims, token_expansion, channel_expansion,
                          norm_type, drop_path, drop_out)
            for _ in range(depth)
        ]
        self.layers = nn.Sequential(*layers)

        self.apply(self._reset_parameters)

    def _reset_parameters(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02, a=-0.02, b=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        return self.layers(x)


class LightGroupAttnBlock(nn.Module):
    """
    Lightweight Cross Attention for Updating an External Memory Module.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 norm_type='layernorm',
                 qkv_bias=False,
                 qk_scale=None,
                 proj_drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 **kwargs):
        super(LightGroupAttnBlock, self).__init__()

        self.multihead_attn = MultiHeadAttention(
            embed_dims,
            num_heads,
            q_proj=False,
            k_proj=True,
            v_proj=False,
            proj_after_attn=False,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=proj_drop
        )

        self.norm_query = NormLayer(norm_type, embed_dims)
        self.norm_key = NormLayer(norm_type, embed_dims)

        self.drop_path = DropPath(
            drop_prob=drop_path) if drop_path > 0. else nn.Identity()

        self.apply(self._reset_parameters)

    def _reset_parameters(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02, a=-0.02, b=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def with_pos_embed(self, tensor, pos: Optional[Tensor] = None):
        return tensor if pos is None else tensor + pos

    def forward(self,
                query,
                memory,
                memory_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                memory_pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None,
                attn_bias: Optional[Tensor] = None,
                return_raw_similarities: bool = False,
                **kwargs):

        q = self.norm_query(query)
        k = self.norm_key(memory)
        attn_out = self.multihead_attn(
            q=self.with_pos_embed(q, query_pos),
            k=self.with_pos_embed(k, memory_pos),
            v=k,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            attn_bias=attn_bias,
            return_raw_similarities=return_raw_similarities,
            **kwargs
        )

        query = query + self.drop_path(attn_out[0])

        if return_raw_similarities:
            return query, *attn_out[1:]
        else:
            return query, attn_out[1]


class FullAttnCatBlock(nn.Module):

    def __init__(self,
                 embed_dims,
                 num_heads,
                 ffn_ratio=4.,
                 qkv_bias=False,
                 qk_scale=None,
                 act_type='gelu',
                 norm_type='layernorm',
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 **kwargs):
        super(FullAttnCatBlock, self).__init__()

        self.multihead_attn = MultiHeadAttention(
            embed_dims,
            num_heads,
            q_proj=True,
            k_proj=True,
            v_proj=True,
            proj_after_attn=True,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop
        )

        self.norm_query = NormLayer(norm_type, embed_dims)
        self.norm_key = NormLayer(norm_type, embed_dims)

        self.ffn = FFN(
            embed_dims,
            dim_ffd=int(embed_dims * ffn_ratio),
            num_fcs=2,
            act_type=act_type,
            norm_type=norm_type,
            ffn_drop=drop,
            drop_path=drop_path,
        )

        self.proj = nn.Linear(embed_dims * 2, embed_dims, bias=True)

        self.drop_path = DropPath(
            drop_prob=drop_path) if drop_path > 0. else nn.Identity()

        self.apply(self._reset_parameters)

    def _reset_parameters(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02, a=-0.02, b=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)

    def with_pos_embed(self, tensor, pos: Optional[Tensor] = None):
        return tensor if pos is None else tensor + pos

    def forward(self,
                query,
                memory,
                memory_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                memory_pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None,
                attn_bias: Optional[Tensor] = None,
                kth_cluster: Optional[int] = None,
                **kwargs):

        q = self.norm_query(query)
        k = self.norm_key(memory)
        q2, attn = self.multihead_attn(
            q=self.with_pos_embed(q, query_pos),
            k=self.with_pos_embed(k, memory_pos),
            v=k,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask,
            attn_bias=attn_bias,
            kth_cluster=kth_cluster,
            **kwargs
        )
        query = torch.cat([query, self.drop_path(q2)], dim=-1)
        query = self.ffn(self.proj(query))

        return query, attn


class GPBlock(nn.Module):
    """
    Feature Update by Exchanging Information (Cross-Attention)
    with an External Memory Module.

    Mostly copy-paste from GPViT
    https://github.com/ChenhongyiYang/GPViT
    Modified by X.Cai
    """

    def __init__(
        self,
        embed_dims: int,
        num_group_tokens: int,
        num_heads: int,
        add_pos_token: bool = True,
        norm_type: str = "layernorm",
        act_type: str = "gelu",
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        mixer_depth: int = 1,
        mixer_token_expansion: float = 0.5,
        mixer_channel_expansion: float = 4.0,
        untied_pos_encode: bool = False,
        pe_dim: int = 64,
        **kwargs,
    ):
        super().__init__()

        # Initialize group tokens
        self.group_token_feat_nwd = nn.Parameter(
            torch.empty(num_group_tokens, embed_dims))
        trunc_normal_(self.group_token_feat_nwd, std=0.02, a=-0.02, b=0.02)

        # Positional embeddings
        if add_pos_token:
            self.group_token_pos_nwd = nn.Parameter(
                torch.empty(num_group_tokens, embed_dims))
            trunc_normal_(self.group_token_pos_nwd, std=0.02, a=-0.02, b=0.02)

            if untied_pos_encode:
                self.pos_scale = float(embed_dims / num_heads * 2) ** -0.5
                self.pos_q_norm = NormLayer(norm_type, embed_dims)
                self.pos_k_norm = NormLayer(norm_type, pe_dim)
                self.pos_k_proj = nn.Linear(pe_dim, embed_dims)
            else:
                self.pos_proj = nn.Sequential(
                    NormLayer(norm_type, pe_dim),
                    nn.Linear(pe_dim, embed_dims),
                )
        else:
            self.group_token_pos_nwd = None

        # Group Attention Layer
        self.group_layer = LightGroupAttnBlock(
            embed_dims=embed_dims,
            num_heads=num_heads,
            norm_type=norm_type,
            qkv_bias=qkv_bias,
            qk_scale=self.pos_scale if untied_pos_encode else None,
            proj_drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
        )

        # MLP Mixer
        self.mixer = MLPMixer(
            num_tokens=num_group_tokens,
            embed_dims=embed_dims,
            token_expansion=mixer_token_expansion,
            channel_expansion=mixer_channel_expansion,
            depth=mixer_depth,
            norm_type=norm_type,
            drop_path=drop_path,
            drop_out=drop,
        )

        # Ungroup Attention Layer
        self.ungroup_layer = FullAttnCatBlock(
            embed_dims=embed_dims,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            qkv_bias=qkv_bias,
            qk_scale=self.pos_scale if untied_pos_encode else None,
            act_type=act_type,
            norm_type=norm_type,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
        )

        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_group_tokens = num_group_tokens
        self.untied_pos_encode = untied_pos_encode

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02, a=-0.02, b=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def get_attn_pos_bias(self, pos_q, pos_k):

        tgt_len, bsz, _ = pos_q.shape
        src_len = pos_k.shape[0]
        pos_q = self.pos_q_norm(pos_q).view(
            tgt_len, bsz, self.num_heads, -1).permute(1, 2, 0, 3) * self.pos_scale
        pos_k = self.pos_k_proj(self.pos_k_norm(pos_k)).view(
            src_len, bsz, self.num_heads, -1).permute(1, 2, 0, 3)
        attn_pos_bias = torch.einsum('bhic, bhjc -> bhij', pos_q, pos_k)

        return attn_pos_bias

    def forward(
            self,
            x: Tensor,
            pos: Optional[Tensor] = None,
            key_padding_mask: Optional[Tensor] = None,
            kth_cluster: Optional[int] = None,
            **kwargs
    ) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: [T, B, C]
            pos: [T, B, C]
            key_padding_mask: [B, T]
        """

        B = x.shape[1]

        # [T, B, C]
        ungroup_tokens = x

        group_token_feat = self.group_token_feat_nwd.unsqueeze(
            1).expand(-1, B, -1)
        group_token_pos = self.group_token_pos_nwd.unsqueeze(1).expand(-1, B, -1) \
            if self.group_token_pos_nwd is not None else None

        if group_token_pos is not None and pos is not None:
            if self.untied_pos_encode:
                attn_pos_bias = self.get_attn_pos_bias(group_token_pos, pos)
            else:
                pos = self.pos_proj(pos)
        else:
            self.untied_pos_encode = False
            pos = None

        # collect
        group_token_feat = self.group_layer(
            group_token_feat, ungroup_tokens,
            memory_key_padding_mask=key_padding_mask,
            memory_pos=pos if not self.untied_pos_encode else None,
            query_pos=group_token_pos if not self.untied_pos_encode else None,
            attn_bias=attn_pos_bias if self.untied_pos_encode else None,
        )[0]

        # update
        group_token_feat = self.mixer(
            group_token_feat.transpose(0, 1)).transpose(0, 1)

        # distribute
        ungroup_tokens, attn = self.ungroup_layer(
            ungroup_tokens, group_token_feat,
            memory_mask=key_padding_mask.unsqueeze(-1).expand(
                -1, -1, self.num_group_tokens) if key_padding_mask is not None else None,
            memory_pos=group_token_pos if not self.untied_pos_encode else None,
            query_pos=pos if not self.untied_pos_encode else None,
            attn_bias=attn_pos_bias.transpose(-2, -
                                              1) if self.untied_pos_encode else None,
            kth_cluster=kth_cluster,
        )

        return ungroup_tokens, attn.mean(dim=1)


class Exchanger(nn.Module):
    def __init__(
        self,
        embed_dims: List[int],
        num_token_list: List[int],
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
                GPBlock(
                    embed_dims=embed_dims[i],
                    num_group_tokens=num_token_list[i],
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
            return_attn: bool = False,
            kth_cluster: Optional[int] = None,
            **kwargs
    ) -> Union[Tensor, Tuple[Tensor, Optional[Tensor], Optional[Tensor]]]:
        """
        Args Shape:
            x: [B, T, C]
            temp_pos: [T, B, C]
            temp_mask: [B, T]
        """
        attn_list = []
        feat_list = []

        for i in range(self.num_stages):
            x = self.mlp_layers[i](x)
            x = x.transpose(0, 1)
            x, attn = self.temp_encoder_blocks[i](
                x, temp_pos, temp_mask, kth_cluster=kth_cluster)
            if return_attn:
                attn_list.append(attn)
            x = x.transpose(0, 1)
            if return_attn:
                feat_list.append(x)

        if return_attn:
            return x, torch.stack(attn_list, dim=1), torch.stack(feat_list, dim=1)
        else:
            return x
