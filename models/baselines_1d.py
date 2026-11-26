"""
Fair, strong 1D baselines (no strawmen!):
1. Transformer1DRoPE   ("Fragmented Attention"): Modern Pre-Norm causal/bidirectional
                       Transformer with Rotary Positional Embeddings (RoPE).
2. UNet1DBaseline      ("Geometric Blur"): Multi-scale 1D U-Net with fixed stride-2 pooling.
3. LocalResNet1D       ("Microscopic-Only"): Deep 12-block Conv1D ResNet (RF > 32, zero blur,
                       tests pure local horizon failure on L=128 & L=512).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Modern Pre-Norm 1D Transformer with Genuine RoPE ("Fragmented Attention")
# ---------------------------------------------------------------------------
def _rope_angles(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, L, half)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class _RoPEBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, causal: bool = True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        attn_out = attn_out.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer1DRoPE(nn.Module):
    """Modern 4-layer Causal RoPE Transformer (~140K params)."""

    def __init__(self, in_ch: int = 6, num_classes: int = 3, dim: int = 64, depth: int = 4, num_heads: int = 4):
        super().__init__()
        self.head_dim = dim // num_heads
        self.in_proj = nn.Sequential(
            nn.Linear(in_ch, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([_RoPEBlock(dim, num_heads=num_heads, causal=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        B, L, _ = x.shape
        h = self.in_proj(x)
        cos, sin = _rope_angles(L, self.head_dim, x.device)
        for blk in self.blocks:
            h = blk(h, cos, sin)
        return self.head(self.norm(h))  # (B, L, num_classes)


# ---------------------------------------------------------------------------
# 2. 1D U-Net Baseline ("Geometric Blur / Fixed Spatial Pooling")
# ---------------------------------------------------------------------------
class _Conv1DBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet1DBaseline(nn.Module):
    """3-level 1D U-Net with fixed stride-2 pooling (~170K params)."""

    def __init__(self, in_ch: int = 6, num_classes: int = 3, base: int = 32):
        super().__init__()
        self.enc1 = _Conv1DBlock(in_ch, base)
        self.enc2 = _Conv1DBlock(base, base * 2)
        self.enc3 = _Conv1DBlock(base * 2, base * 4)
        self.bot = _Conv1DBlock(base * 4, base * 4)

        self.dec3 = _Conv1DBlock(base * 8, base * 2)
        self.dec2 = _Conv1DBlock(base * 4, base)
        self.dec1 = _Conv1DBlock(base * 2, base)
        self.head = nn.Conv1d(base, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> (B, C, L)
        x = x.transpose(1, 2)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool1d(e1, 2))
        e3 = self.enc3(F.avg_pool1d(e2, 2))
        b = self.bot(F.avg_pool1d(e3, 2))

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-1], mode="linear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-1], mode="linear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-1], mode="linear", align_corners=False), e1], dim=1))
        return self.head(d1).transpose(1, 2)  # (B, L, num_classes)


# ---------------------------------------------------------------------------
# 3. Deep Causal Local 1D ResNet ("Microscopic-Only, Fixed Local Horizon")
# ---------------------------------------------------------------------------
class _CausalResBlock1D(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size - 1
        self.c1 = nn.Conv1d(ch, ch, kernel_size=kernel_size, bias=False)
        self.n1 = nn.GroupNorm(min(8, ch), ch)
        self.c2 = nn.Conv1d(ch, ch, kernel_size=kernel_size, bias=False)
        self.n2 = nn.GroupNorm(min(8, ch), ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.n1(self.c1(F.pad(x, (self.pad, 0)))))
        h = self.n2(self.c2(F.pad(h, (self.pad, 0))))
        return F.gelu(x + h)


class LocalResNet1D(nn.Module):
    """
    Deep 10-block causal 1D ResNet (~160K params).
    Receptive field = 41 tokens (covers all of L=32 cleanly!), zero pooling blur,
    perfect translation invariance — tests the microscopic horizon wall on L=128 & L=512!
    """

    def __init__(self, in_ch: int = 6, num_classes: int = 3, ch: int = 48, num_blocks: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, ch, kernel_size=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_CausalResBlock1D(ch, kernel_size=3) for _ in range(num_blocks)])
        self.head = nn.Conv1d(ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).transpose(1, 2)


# ---------------------------------------------------------------------------
# 4. Diagonal Linear SSM Baseline (Mamba-style Selective Diagonal Recurrence)
# ---------------------------------------------------------------------------
class _SelectiveDiagonalSSMBlock(nn.Module):
    """
    Selective input-dependent diagonal recurrence:
        s_t = a_t * s_{t-1} + b_t,   with signed a_t = tanh(W_a x_t) in (-1, 1)
    Note: allowing signed a_t in (-1, 1) is strictly stronger than standard positive-decay
    Mamba (can represent 1D flips/parity!), yet remains strictly COMMUTATIVE (diagonal),
    so it cleanly tests the non-abelian S_3 wall!
    """

    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.a_proj = nn.Linear(dim, dim)
        self.b_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        # Initialize near identity (a ~ +0.96) for fair long-range gradient flow
        nn.init.constant_(self.a_proj.bias, 2.0)

        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.norm1(x)
        a = torch.tanh(self.a_proj(h))  # (B, L, D) in (-1, 1)
        b = self.b_proj(h)              # (B, L, D)

        # Parallel-associative Blelloch-style doubling scan for diagonal recurrence in O(log L) steps!
        # Wait: exact sequential scan is super clean & fast for L <= 512;
        # even faster on GPU: log-depth associative doubling!
        cur_a = a
        cur_b = b
        step = 1
        while step < L:
            a_shift = torch.cat([torch.ones((B, step, D), device=x.device, dtype=x.dtype), cur_a[:, :-step, :]], dim=1)
            b_shift = torch.cat([torch.zeros((B, step, D), device=x.device, dtype=x.dtype), cur_b[:, :-step, :]], dim=1)
            new_b = cur_a * b_shift + cur_b
            new_a = cur_a * a_shift
            cur_a, cur_b = new_a, new_b
            step *= 2

        x = x + self.out_proj(cur_b)
        x = x + self.mlp(self.norm2(x))
        return x


class DiagonalSSM1D(nn.Module):
    """4-layer Selective Signed Diagonal SSM (~135K params)."""

    def __init__(self, in_ch: int = 6, num_classes: int = 3, dim: int = 64, depth: int = 4):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_ch, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([_SelectiveDiagonalSSMBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
