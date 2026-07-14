"""Geometry-guided adapter for Point Transformer V3 mode1.

The implementation keeps the official PT-v3m1 module layout and only replaces
SerializedAttention modules with a zero-initialized geometry-bias variant. When
loading an official checkpoint, the original qkv/proj/RPE keys stay compatible
and the new GGA branch starts as a no-op.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from pointcept.models.builder import MODELS
from pointcept.models.utils.misc import offset2bincount

from .point_transformer_v3m1_base import PointTransformerV3, SerializedAttention


def _dropout_p(module_or_value):
    if isinstance(module_or_value, nn.Dropout):
        return module_or_value.p
    return float(module_or_value)


def compute_patch_geometry(coord_patch, k=16, use_abs_normal=True):
    """Compute pairwise geometric features inside serialized PTv3 patches.

    Args:
        coord_patch: Tensor with shape (num_patch, patch_size, 3).
        k: Number of nearest neighbors used for PCA normal estimation.
        use_abs_normal: Treat normal direction as unsigned to avoid PCA sign
            ambiguity.

    Returns:
        Tensor with shape (num_patch, patch_size, patch_size, 4), containing
        normal similarity, normal projection, normal difference, and curvature
        sum.
    """
    _, patch_size, _ = coord_patch.shape
    k = min(k, patch_size)

    dist = torch.cdist(coord_patch.float(), coord_patch.float())
    _, knn_idx = dist.topk(k, dim=-1, largest=False)

    source = coord_patch.float().unsqueeze(1).expand(-1, patch_size, -1, -1)
    index = knn_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
    neighbors = torch.gather(source, dim=2, index=index)

    centered = neighbors - neighbors.mean(dim=2, keepdim=True)
    cov = centered.transpose(-1, -2) @ centered / max(k, 1)
    _, singular_values, vh = torch.linalg.svd(cov)
    normals = torch.nn.functional.normalize(vh[:, :, -1, :], dim=-1, eps=1e-6)
    curvature = singular_values[:, :, -1] / (singular_values.sum(dim=-1) + 1e-8)

    normal_dot = torch.bmm(normals, normals.transpose(1, 2)).clamp(-1.0, 1.0)
    if use_abs_normal:
        normal_sim = normal_dot.abs()
    else:
        normal_sim = normal_dot
    normal_diff = torch.sqrt((1.0 - normal_sim.square()).clamp_min(0.0))

    rel_pos = coord_patch.float().unsqueeze(2) - coord_patch.float().unsqueeze(1)
    normal_proj = (rel_pos * normals.unsqueeze(2)).sum(dim=-1)
    curv_sum = curvature.unsqueeze(2) + curvature.unsqueeze(1)

    return torch.stack((normal_sim, normal_proj, normal_diff, curv_sum), dim=-1)


class GGABias(nn.Module):
    """Small zero-initialized geometry bias for serialized attention."""

    def __init__(
        self,
        channels,
        num_heads,
        hidden_channels=32,
        normal_k=16,
        use_curvature=True,
        use_adaptive_alpha=True,
        use_abs_normal=True,
        init_zero=True,
    ):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.normal_k = normal_k
        self.use_curvature = use_curvature
        self.use_adaptive_alpha = use_adaptive_alpha
        self.use_abs_normal = use_abs_normal

        geo_in_channels = 4 if use_curvature else 3
        self.geo_mlp = nn.Sequential(
            nn.Linear(geo_in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, num_heads),
        )
        if init_zero:
            nn.init.zeros_(self.geo_mlp[-1].weight)
            nn.init.zeros_(self.geo_mlp[-1].bias)

        if use_adaptive_alpha:
            self.alpha_mlp = nn.Sequential(
                nn.Linear(channels + 1, hidden_channels),
                nn.GELU(),
                nn.Linear(hidden_channels, 1),
                nn.Sigmoid(),
            )

    def forward(self, coord_patch, feat_patch):
        with torch.no_grad():
            full_geometry = compute_patch_geometry(
                coord_patch,
                k=self.normal_k,
                use_abs_normal=self.use_abs_normal,
            )
        geometry = full_geometry
        if not self.use_curvature:
            geometry = geometry[..., :3]

        geo_bias = self.geo_mlp(geometry).permute(0, 3, 1, 2).contiguous()

        alpha = None
        if self.use_adaptive_alpha:
            curvature = full_geometry[..., 3].diagonal(dim1=1, dim2=2).unsqueeze(-1)
            alpha_input = torch.cat((feat_patch, curvature.to(feat_patch.dtype)), dim=-1)
            alpha = self.alpha_mlp(alpha_input).permute(0, 2, 1).unsqueeze(-1)

        return geo_bias, alpha


class GGASerializedAttention(SerializedAttention):
    """Official SerializedAttention plus a learnable geometric bias."""

    def __init__(
        self,
        *args,
        gga_hidden_channels=32,
        gga_normal_k=16,
        gga_use_curvature=True,
        gga_use_adaptive_alpha=True,
        gga_use_abs_normal=True,
        gga_init_zero=True,
        **kwargs,
    ):
        kwargs["enable_flash"] = False
        super().__init__(*args, **kwargs)
        self.gga = GGABias(
            channels=self.channels,
            num_heads=self.num_heads,
            hidden_channels=gga_hidden_channels,
            normal_k=gga_normal_k,
            use_curvature=gga_use_curvature,
            use_adaptive_alpha=gga_use_adaptive_alpha,
            use_abs_normal=gga_use_abs_normal,
            init_zero=gga_init_zero,
        )

    @classmethod
    def from_attention(cls, attn, **gga_kwargs):
        patch_size = getattr(attn, "patch_size_max", attn.patch_size)
        replacement = cls(
            channels=attn.channels,
            num_heads=attn.num_heads,
            patch_size=patch_size,
            qkv_bias=attn.qkv.bias is not None,
            qk_scale=attn.scale,
            attn_drop=_dropout_p(attn.attn_drop),
            proj_drop=_dropout_p(attn.proj_drop),
            order_index=attn.order_index,
            enable_rpe=attn.enable_rpe,
            enable_flash=False,
            upcast_attention=attn.upcast_attention,
            upcast_softmax=attn.upcast_softmax,
            **gga_kwargs,
        )
        replacement.load_state_dict(attn.state_dict(), strict=False)
        return replacement

    def forward(self, point):
        self.patch_size = min(
            offset2bincount(point.offset).min().tolist(), self.patch_size_max
        )

        heads = self.num_heads
        patch_size = self.patch_size
        channels = self.channels

        pad, unpad, _ = self.get_padding_and_inverse(point)
        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]

        qkv = self.qkv(point.feat)[order]
        q, k, v = (
            qkv.reshape(-1, patch_size, 3, heads, channels // heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(dim=0)
        )
        if self.upcast_attention:
            q = q.float()
            k = k.float()
        attn = (q * self.scale) @ k.transpose(-2, -1)

        if self.enable_rpe:
            attn = attn + self.rpe(self.get_rel_pos(point, order))

        coord_patch = point.coord[order].reshape(-1, patch_size, 3)
        feat_patch = point.feat[order].reshape(-1, patch_size, channels)
        geo_bias, alpha = self.gga(coord_patch, feat_patch)
        geo_bias = geo_bias.to(attn.dtype)
        if alpha is None:
            attn = attn + geo_bias
        else:
            attn = attn + alpha.to(attn.dtype) * geo_bias

        if self.upcast_softmax:
            attn = attn.float()
        attn = self.softmax(attn)
        attn = self.attn_drop(attn).to(qkv.dtype)
        feat = (attn @ v).transpose(1, 2).reshape(-1, channels)
        feat = feat[inverse]

        feat = self.proj(feat)
        feat = self.proj_drop(feat)
        point.feat = feat
        return point


def replace_serialized_attention(module, **gga_kwargs):
    for name, child in module.named_children():
        if isinstance(child, SerializedAttention) and not isinstance(
            child, GGASerializedAttention
        ):
            setattr(module, name, GGASerializedAttention.from_attention(child, **gga_kwargs))
        else:
            replace_serialized_attention(child, **gga_kwargs)


@MODELS.register_module("PT-v3m1-GGA")
class PointTransformerV3GGA(PointTransformerV3):
    """PT-v3m1 with a zero-init geometry-guided attention adapter."""

    def __init__(
        self,
        *args,
        gga_hidden_channels=32,
        gga_normal_k=16,
        gga_use_curvature=True,
        gga_use_adaptive_alpha=True,
        gga_use_abs_normal=True,
        gga_init_zero=True,
        **kwargs,
    ):
        kwargs["enable_flash"] = False
        kwargs.setdefault("upcast_attention", True)
        kwargs.setdefault("upcast_softmax", True)
        super().__init__(*args, **kwargs)
        replace_serialized_attention(
            self,
            gga_hidden_channels=gga_hidden_channels,
            gga_normal_k=gga_normal_k,
            gga_use_curvature=gga_use_curvature,
            gga_use_adaptive_alpha=gga_use_adaptive_alpha,
            gga_use_abs_normal=gga_use_abs_normal,
            gga_init_zero=gga_init_zero,
        )
