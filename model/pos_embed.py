# model/pos_embed.py

import torch
import torch.nn as nn


class HexAxialRoPE(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        assert dim % 4 == 0, "HexAxialRoPE requires dim % 4 == 0 (2D RoPE)."
        self.dim = dim
        self.base = float(base)

    def forward(self, x: torch.Tensor, slot_dqdr: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D]
        B, T, D = x.shape
        device = x.device
        slot_dqdr = slot_dqdr.to(device=device)

        # split dim into two halves for q / r, each half uses standard 1D RoPE
        half = D // 2
        assert half % 2 == 0

        # frequencies for 1D RoPE
        # half has to be even because we rotate pairs
        freq = torch.arange(0, half, 2, device=device, dtype=torch.float32)  # [half/2]
        inv_freq = 1.0 / (self.base ** (freq / half))  # [half/2]

        q = slot_dqdr[:, 0].to(torch.float32)  # [T]
        r = slot_dqdr[:, 1].to(torch.float32)  # [T]

        # angles: [T, half/2]
        ang_q = q[:, None] * inv_freq[None, :]
        ang_r = r[:, None] * inv_freq[None, :]

        sin_q, cos_q = ang_q.sin(), ang_q.cos()
        sin_r, cos_r = ang_r.sin(), ang_r.cos()

        def rope_1d(x_part: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
            # x_part: [B,T,half]
            x_even = x_part[..., 0::2]
            x_odd = x_part[..., 1::2]
            # sin/cos: [T, half/2] -> [1,T,half/2]
            sin = sin[None, :, :]
            cos = cos[None, :, :]
            out_even = x_even * cos - x_odd * sin
            out_odd = x_even * sin + x_odd * cos
            out = torch.stack([out_even, out_odd], dim=-1).flatten(-2)
            return out

        x_q = x[..., :half]
        x_r = x[..., half:]

        x_q = rope_1d(x_q, sin_q, cos_q)
        x_r = rope_1d(x_r, sin_r, cos_r)

        return torch.cat([x_q, x_r], dim=-1)


class HexCubeRoPE(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim = int(dim)
        self.base = float(base)

    def forward(self, x: torch.Tensor, slot_dqdr: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        assert D == self.dim, f"Expected last dim={self.dim}, got {D}"
        device = x.device

        slot_dqdr = slot_dqdr.to(device=device)
        dq = slot_dqdr[:, 0].to(torch.float32)  # [T]
        dr = slot_dqdr[:, 1].to(torch.float32)  # [T]
        du = dq
        dv = dr
        dw = -(dq + dr)

        chunk = D // 3
        if chunk % 2 == 1:
            chunk -= 1  # make it even
        if chunk < 2:
            return x

        rope_dim = 3 * chunk
        rem = D - rope_dim

        x_rope = x[..., :rope_dim]  # [B,T,rope_dim]
        x_rem = x[..., rope_dim:] if rem > 0 else None

        # frequencies for 1D RoPE on each axis chunk
        freq = torch.arange(0, chunk, 2, device=device, dtype=torch.float32)  # [chunk/2]
        inv_freq = 1.0 / (self.base ** (freq / chunk))  # [chunk/2]

        # angles: [T, chunk/2]
        ang_u = du[:, None] * inv_freq[None, :]
        ang_v = dv[:, None] * inv_freq[None, :]
        ang_w = dw[:, None] * inv_freq[None, :]

        sin_u, cos_u = ang_u.sin(), ang_u.cos()
        sin_v, cos_v = ang_v.sin(), ang_v.cos()
        sin_w, cos_w = ang_w.sin(), ang_w.cos()

        def rope_1d(x_part: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
            # x_part: [B,T,chunk]
            x_even = x_part[..., 0::2]
            x_odd = x_part[..., 1::2]
            sin = sin[None, :, :]  # [1,T,chunk/2]
            cos = cos[None, :, :]
            out_even = x_even * cos - x_odd * sin
            out_odd = x_even * sin + x_odd * cos
            return torch.stack([out_even, out_odd], dim=-1).flatten(-2)

        # split into 3 axis chunks
        x_u = x_rope[..., 0 * chunk:1 * chunk]
        x_v = x_rope[..., 1 * chunk:2 * chunk]
        x_w = x_rope[..., 2 * chunk:3 * chunk]

        x_u = rope_1d(x_u, sin_u, cos_u)
        x_v = rope_1d(x_v, sin_v, cos_v)
        x_w = rope_1d(x_w, sin_w, cos_w)

        x_out = torch.cat([x_u, x_v, x_w], dim=-1)  # [B,T,rope_dim]

        if x_rem is not None:
            x_out = torch.cat([x_out, x_rem], dim=-1)  # pass-through remainder

        return x_out
