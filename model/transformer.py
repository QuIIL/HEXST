import math
from typing import Union, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hex import compute_median_neighbor_distance_xy, xy_to_axial
from .pos_embed import HexAxialRoPE


def build_token_qr_from_xy(
        coords_xy: Union[np.ndarray, torch.Tensor],
        k_nn: int = 6,
        eps: float = 1e-8,
        center: str = "mean",  # "mean" or "first"
        return_device: Optional[torch.device] = None,
) -> torch.Tensor:
    if isinstance(coords_xy, torch.Tensor):
        device = coords_xy.device
        coords_np = coords_xy.detach().cpu().numpy().astype(np.float32)
    else:
        device = None
        coords_np = np.asarray(coords_xy, dtype=np.float32)

    N = coords_np.shape[0]
    if N == 0:
        out = torch.zeros((0, 2), dtype=torch.float32)
        if return_device is not None:
            out = out.to(return_device)
        elif device is not None:
            out = out.to(device)
        return out

    # (A) translation invariant anchor: mean or first
    if center == "mean":
        anchor = coords_np.mean(axis=0, keepdims=True)  # [1,2]
    elif center == "first":
        anchor = coords_np[0:1].copy()  # [1,2]
    else:
        raise ValueError(f"center must be 'mean' or 'first', got {center}")

    coords_rel = coords_np - anchor  # [N,2]

    # (B) scale normalize by median neighbor distance
    d_med = float(compute_median_neighbor_distance_xy(coords_np, k=k_nn))
    side_len_spot = max(d_med / math.sqrt(3.0), eps)

    # (C) float axial(q,r) (do NOT round)
    qr = xy_to_axial(coords_rel, side_len_spot).astype(np.float32)  # [N,2]

    # (D) optional: center in qr space for stability
    qr = qr - qr.mean(axis=0, keepdims=True)

    out = torch.from_numpy(qr).to(dtype=torch.float32)

    if return_device is not None:
        out = out.to(return_device)
    elif device is not None:
        out = out.to(device)
    return out


class GlobalSelfAttentionRoPE(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
            use_residual: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        assert self.dim % self.num_heads == 0
        self.head_dim = self.dim // self.num_heads
        assert self.head_dim % 2 == 0, "head_dim should be even for RoPE."

        self.use_residual = bool(use_residual)

        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.rope = HexAxialRoPE(dim=self.dim)

        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()
        self.norm = nn.LayerNorm(self.dim)

    def forward(self, x: torch.Tensor, coords_xy: torch.Tensor) -> torch.Tensor:
        token_qr = build_token_qr_from_xy(coords_xy, return_device=x.device)  # [N,2]

        squeeze_back = False
        if x.dim() == 2:
            x = x.unsqueeze(0)  # [1,T,D]
            squeeze_back = True

        B, T, D = x.shape
        assert D == self.dim

        # token_qr: [T,2] on same device
        if token_qr.dim() == 3:
            token_qr_ = token_qr[0]
        else:
            token_qr_ = token_qr
        token_qr_ = token_qr_.to(device=x.device)

        x0 = self.norm(x)
        q, k, v = self.qkv(x0).chunk(3, dim=-1)  # [B,T,D] each

        # RoPE on q,k
        q = self.rope(q, token_qr_)
        k = self.rope(k, token_qr_)

        # heads
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,T,dh]
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.proj_drop(self.proj(out))

        if self.use_residual:
            out = x + out

        return out[0] if squeeze_back else out
