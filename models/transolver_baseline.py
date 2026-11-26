"""
Transolver Baseline (Wu et al., ICML 2024: "Transolver: A Fast Transformer Solver for PDEs on General Geometries").

Implements Physics-Attention:
  1. Projects each grid point token x_i into G soft physics-state slice weights w_{i,g} = softmax(W_s x_i).
  2. Aggregates grid tokens into G learned physical state tokens s_g = sum_i w_{i,g} f_i / (sum_i w_{i,g} + eps).
  3. Runs O(G^2) Multi-Head Self-Attention across the G physical slices.
  4. Deslices back to grid space: y_i = sum_g w_{i,g} s'_g.

Strictly O(N * G) memory & compute and resolution-invariant across 32x32 <-> 128x128 <-> 256x256!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsAttention2D(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, slice_num: int = 32):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.dim_head = dim // heads
        self.slice_num = slice_num
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)

        self.in_project_x = nn.Linear(dim, dim)
        self.in_project_fx = nn.Linear(dim, dim)
        self.in_project_slice = nn.Linear(self.dim_head, slice_num)
        nn.init.orthogonal_(self.in_project_slice.weight)

        self.to_q = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_k = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_v = nn.Linear(self.dim_head, self.dim_head, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C)
        B, N, C = x.shape
        H, Dh, G = self.heads, self.dim_head, self.slice_num

        fx_mid = self.in_project_fx(x).view(B, N, H, Dh).permute(0, 2, 1, 3)  # (B, H, N, Dh)
        x_mid = self.in_project_x(x).view(B, N, H, Dh).permute(0, 2, 1, 3)

        temp = self.temperature.clamp(min=0.1, max=5.0)
        slice_weights = F.softmax(self.in_project_slice(x_mid) / temp, dim=-1)  # (B, H, N, G)
        slice_norm = slice_weights.sum(dim=2, keepdim=True) + 1e-5  # (B, H, 1, G)
        slice_tokens = torch.einsum("bhnd,bhng->bhgd", fx_mid, slice_weights) / slice_norm.transpose(-1, -2)

        q = self.to_q(slice_tokens)
        k = self.to_k(slice_tokens)
        v = self.to_v(slice_tokens)
        attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * (Dh ** -0.5), dim=-1)
        out_slice = torch.matmul(attn, v)  # (B, H, G, Dh)

        out_x = torch.einsum("bhgd,bhng->bhnd", out_slice, slice_weights)
        out_x = out_x.permute(0, 2, 1, 3).reshape(B, N, C)
        return self.to_out(out_x)


class TransolverBlock(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, slice_num: int = 32, mlp_ratio: float = 2.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = PhysicsAttention2D(dim=dim, heads=heads, slice_num=slice_num)
        self.ln2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Transolver2DBaseline(nn.Module):
    """4-layer Physics-Attention Transolver2D (~140K params, resolution-invariant, O(N*G))."""

    def __init__(self, in_ch: int = 1, dim: int = 64, depth: int = 4, heads: int = 4, slice_num: int = 32):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(in_ch + 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([TransolverBlock(dim, heads, slice_num) for _ in range(depth)])
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        gy = torch.linspace(0.0, 1.0, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        gx = torch.linspace(0.0, 1.0, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        inp = torch.cat([x, gy, gx], dim=1).permute(0, 2, 3, 1).reshape(B, H * W, C + 2)
        h = self.embed(inp)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1).reshape(B, H, W)
