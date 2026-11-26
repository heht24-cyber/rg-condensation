"""
Fair, well-engineered baselines representing the 3 dominant paradigms:
1. UNetBaseline        ("Geometric Blur"): Fixed 2x2 spatial pooling & transposed convs.
2. TransformerBaseline ("Fragmented Attention"): Flat 2D token-to-token Self-Attention
                       with continuous 2D sinusoidal positional encodings (supports any HxW).
3. LocalResNetBaseline ("Microscopic-Only"): Deep 12-block local Conv3x3 ResNet
                       (zero pooling blur, full translation invariance, but fixed micro horizon).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. U-Net Baseline ("Geometric Blur / Fixed Spatial Pooling")
# ---------------------------------------------------------------------------
class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetBaseline(nn.Module):
    """3-level U-Net with fixed 2x2 spatial pooling (~180K params)."""

    def __init__(self, in_ch: int = 3, base: int = 24):
        super().__init__()
        self.enc1 = _ConvBlock(in_ch, base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.bot = _ConvBlock(base * 4, base * 4)

        self.dec3 = _ConvBlock(base * 8, base * 2)
        self.dec2 = _ConvBlock(base * 4, base)
        self.dec1 = _ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bot(F.avg_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return self.head(d1).squeeze(1)


# ---------------------------------------------------------------------------
# 2. Flat 2D Transformer Baseline ("Fragmented O(N^2) Attention")
# ---------------------------------------------------------------------------
def _build_2d_sincos_pe(H: int, W: int, dim: int, device: torch.device) -> torch.Tensor:
    """
    Continuous normalized 2D sinusoidal positional encoding (y, x in [0, 1]),
    which naturally adapts to arbitrary HxW without crashing on size extrapolation.
    """
    assert dim % 4 == 0
    quarter = dim // 4
    # Frequencies from low to high spatial modes
    omega = torch.exp(torch.linspace(0.0, math.log(32.0), quarter, device=device)) * math.pi
    ys = torch.linspace(0.0, 1.0, H, device=device)
    xs = torch.linspace(0.0, 1.0, W, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
    gy = gy.reshape(-1, 1) * omega.unsqueeze(0)     # (N, quarter)
    gx = gx.reshape(-1, 1) * omega.unsqueeze(0)
    pe = torch.cat([torch.sin(gy), torch.cos(gy), torch.sin(gx), torch.cos(gx)], dim=-1)
    return pe  # (H*W, dim)


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerBaseline(nn.Module):
    """Flat 4-layer 2D Transformer (~140K params), using Flash/SDPA attention."""

    def __init__(self, in_ch: int = 3, dim: int = 64, depth: int = 4, num_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_ch, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([_TransformerBlock(dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        h = self.in_proj(tokens)
        pe = _build_2d_sincos_pe(H, W, self.dim, x.device)
        h = h + pe.unsqueeze(0)
        for blk in self.blocks:
            h = blk(h)
        logits = self.head(self.norm(h)).reshape(B, H, W)
        return logits


# ---------------------------------------------------------------------------
# 3. Deep Local ResNet Baseline ("Microscopic-Only, No Macro Condensation")
# ---------------------------------------------------------------------------
class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, ch), ch),
            nn.GELU(),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, ch), ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.net(x))


class LocalResNetBaseline(nn.Module):
    """
    Deep 12-block purely local 3x3 ResNet (~223K params).
    Receptive field = 49x49, zero pooling blur, perfect translation invariance.
    """

    def __init__(self, in_ch: int = 3, ch: int = 32, num_blocks: int = 12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, kernel_size=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_ResBlock(ch) for _ in range(num_blocks)])
        self.head = nn.Conv2d(ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(1)


class DeepThinking2DBaseline(nn.Module):
    """
    Strong Recurrent 2D Maze Baseline (Schwarzschild / Bansal et al., NeurIPS 2022 style):
    Weight-shared recurrent 3x3 ResNet with input-recall injection at every iteration!
    Runs 24 iterations at train (16x16), and adaptively scales iterations at test
    (24 on 16x16, 48 on 32x32, 96 on 64x64) — the toughest fair microscopic baseline!
    """

    def __init__(self, in_ch: int = 3, ch: int = 48, base_iters: int = 24):
        super().__init__()
        self.base_iters = base_iters
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, ch, kernel_size=1),
            nn.GELU(),
        )
        self.recall_proj = nn.Conv2d(ch + in_ch, ch, kernel_size=1)
        self.recur_block = _ResBlock(ch)
        self.head = nn.Conv2d(ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = x.shape[-2]
        # Scale iterations linearly with grid side length (24 -> 48 -> 96) to be maximally fair!
        n_iters = max(self.base_iters, int(self.base_iters * (H / 16.0)))
        h = self.stem(x)
        for _ in range(n_iters):
            h = self.recur_block(self.recall_proj(torch.cat([h, x], dim=1)))
        return self.head(h).squeeze(1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
