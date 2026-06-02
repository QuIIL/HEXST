from typing import Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hex import flat_to_hex, hex_to_flat
from .pos_embed import HexCubeRoPE
from .transformer import GlobalSelfAttentionRoPE


class HexWindowSelfAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            R: int,
            attn_drop: float = 0.0,
            proj_drop: float = 0.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        assert self.dim % self.num_heads == 0
        self.head_dim = self.dim // self.num_heads
        assert self.head_dim % 2 == 0, "head_dim should be even for stable RoPE."

        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

        # self.rope = HexAxialRoPE(dim=self.dim)
        self.rope = HexCubeRoPE(dim=self.dim)

        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()

        self.norm = nn.LayerNorm(self.dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, slot_dqdr: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        device = x.device

        mask = mask.to(device=device, dtype=torch.bool)
        slot_dqdr = slot_dqdr.to(device=device, dtype=torch.long)

        # pre-norm
        x0 = self.norm(x)

        # qkv
        qkv = self.qkv(x0)  # [B,T,3D]
        q, k, v = qkv.chunk(3, dim=-1)

        # RoPE on q,k
        q = self.rope(q, slot_dqdr)
        k = self.rope(k, slot_dqdr)

        # reshape to heads
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,T,dh]
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,T,dh]
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,T,dh]

        # logits
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale  # [B,H,T,T]

        # key padding: invalid keys -> -inf
        key_invalid = (~mask).unsqueeze(1).unsqueeze(2)  # [B,1,1,T]
        attn = attn.masked_fill(key_invalid, float("-inf"))

        query_invalid = (~mask).unsqueeze(1).unsqueeze(-1)  # [B,1,T,1]
        attn = attn.masked_fill(query_invalid, 0.0)  # invalid query -> no need logits, 0

        # softmax
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        attn = attn.masked_fill(query_invalid, 0.0)

        out = torch.matmul(attn, v)  # [B,H,T,dh]
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class HexFFN(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.norm(x)
        x0 = self.fc1(x0)
        x0 = self.act(x0)
        x0 = self.drop(x0)
        x0 = self.fc2(x0)
        x0 = self.drop(x0)
        return x + x0


class HexSwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, R: int, dropout: float = 0.0):
        super().__init__()
        self.attn = HexWindowSelfAttention(dim, num_heads, R=R)
        self.ffn = HexFFN(dim, mlp_ratio=4.0, dropout=dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, slot_dqdr: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x, mask, slot_dqdr)
        x = self.ffn(x)
        return x


class HexSwinStage(nn.Module):
    def __init__(self, dim: int, out_dim: int, step_k: int, num_heads: int, R: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.step_k = int(step_k)
        self.R = int(R) if R is not None else int(self.step_k * 0.6) + 2  # self.step_k
        # self.R = int(R) if R is not None else self.step_k

        self.blocks = nn.ModuleList([
            HexSwinBlock(dim, num_heads, R=self.R, dropout=dropout),
            HexSwinBlock(dim, num_heads, R=self.R, dropout=dropout),
            HexSwinBlock(dim, num_heads, R=self.R, dropout=dropout),
        ])

        self.proj = nn.Linear(dim, out_dim)

    def forward(self, feats: torch.Tensor, coords_xy):
        for shift_id in (0, 1, 2):
            hex_feat, hex_mask, hex_index, hex_xy, centers_xy, spot_qr, slot_dqdr, info = flat_to_hex(
                feats, coords_xy, k=self.step_k, shift_id=shift_id, R=self.R
            )
            # blocks
            x = self.blocks[shift_id](hex_feat, hex_mask, slot_dqdr)
            feats = hex_to_flat(x, hex_index, N=feats.shape[0])

        feats = self.proj(feats)
        return feats


class GlobalStage(nn.Module):
    def __init__(self, dim, num_heads, n_layers, dropout):
        super().__init__()
        self.blocks = nn.Sequential(*[
            GlobalSelfAttentionRoPE(dim, num_heads, dropout, dropout, use_residual=True)
            for _ in range(n_layers)
        ])

    def forward(self, x, coords_xy):
        for blk in self.blocks:
            x = blk(x, coords_xy)
        return x


class HEXST(nn.Module):
    def __init__(self, input_dim=1024, feat_dim=3072, hidden_dim=512, num_genes=256, step_ks=(9, 18, 36), num_heads=8, dropout=0.2):
        super().__init__()

        self.head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Dropout(dropout),
        )
        self.stage1 = HexSwinStage(dim=hidden_dim, out_dim=hidden_dim, step_k=step_ks[0], num_heads=num_heads, dropout=dropout)
        self.stage2 = HexSwinStage(dim=hidden_dim, out_dim=hidden_dim, step_k=step_ks[1], num_heads=num_heads, dropout=dropout)
        self.stage3 = HexSwinStage(dim=hidden_dim, out_dim=hidden_dim, step_k=step_ks[2], num_heads=num_heads, dropout=dropout)
        self.stage4 = GlobalStage(dim=hidden_dim, num_heads=num_heads, n_layers=3, dropout=dropout)

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, feat_dim),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Dropout(dropout),
        )

        self.pred_head = nn.Linear(feat_dim, num_genes)
        self.diff_head = nn.Linear(feat_dim, num_genes)

    def forward(self, x_img, coords_xy):
        feats = self.head(x_img)
        feats = self.stage1(feats, coords_xy)
        feats = self.stage2(feats, coords_xy)
        feats = self.stage3(feats, coords_xy)
        feats = self.stage4(feats, coords_xy)
        feats = self.proj(feats)

        preds_img = self.pred_head(feats)
        diffs_img = self.diff_head(feats - feats.mean(dim=0, keepdim=True))

        return {
            "feats": feats,
            "diffs": diffs_img,
            "preds": preds_img,
        }
