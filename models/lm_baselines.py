"""
Matched-Parameter Autoregressive Causal LM Baselines for Apples-to-Apples Length-Extrapolation Comparison:
  1. RoPEGPT         : Standard Llama/GPT-style Pre-LN Transformer with Rotary Positional Embeddings (RoPE) + SwiGLU
  2. SlidingWindowGPT: Mistral-style Local Sliding-Window Attention (w=48) + Relative Bias + SwiGLU (length-invariant, no global retrieval)
  3. CausalGRULM     : Multi-Layer Pre-LN Residual GRU + SwiGLU (fast O(L) recurrent fixed-state baseline)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rg_lm import SwiGLU


def _apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    # x: (B, H, L, Dh)
    B, H, L, Dh = x.shape
    half = Dh // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(L, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos().to(x.dtype).view(1, 1, L, half)
    sin = freqs.sin().to(x.dtype).view(1, 1, L, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPEAttention(nn.Module):
    def __init__(self, dim: int = 192, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = _apply_rope(q.view(B, L, self.n_heads, self.d_h).transpose(1, 2))
        k = _apply_rope(k.view(B, L, self.n_heads, self.d_h).transpose(1, 2))
        v = v.view(B, L, self.n_heads, self.d_h).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).reshape(B, L, D))


class RoPEGPTBlock(nn.Module):
    def __init__(self, dim: int = 192, n_heads: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = RoPEAttention(dim, n_heads)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class RoPEGPT(nn.Module):
    def __init__(self, vocab_size: int = 256, dim: int = 192, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([RoPEGPTBlock(dim, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.ln_f(h))


class SlidingWindowAttention(nn.Module):
    def __init__(self, dim: int = 192, n_heads: int = 4, window: int = 48):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = dim // n_heads
        self.window = window
        self.short_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, window))
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh, w = self.n_heads, self.d_h, self.window
        xc = F.pad(x.transpose(1, 2), (3, 0))
        h = x + F.silu(self.short_conv(xc).transpose(1, 2))

        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, H, Dh).transpose(1, 2)
        k = k.view(B, L, H, Dh).transpose(1, 2)
        v = v.view(B, L, H, Dh).transpose(1, 2)

        k_win = F.pad(k, (0, 0, w - 1, 0)).unfold(2, w, 1).permute(0, 1, 2, 4, 3)
        v_win = F.pad(v, (0, 0, w - 1, 0)).unfold(2, w, 1).permute(0, 1, 2, 4, 3)
        sc = torch.einsum("bhld,bhlwd->bhlw", q, k_win) * (Dh ** -0.5) + self.rel_bias.view(1, H, 1, w)
        t_idx = torch.arange(L, device=x.device)
        offs = torch.arange(w - 1, -1, -1, device=x.device)
        valid = (t_idx.unsqueeze(1) - offs.unsqueeze(0)) >= 0
        sc = sc.masked_fill(~valid.view(1, 1, L, w), -1e9)
        attn = F.softmax(sc, dim=-1)
        out = torch.einsum("bhlw,bhlwd->bhld", attn, v_win)
        return self.out_proj(out.transpose(1, 2).reshape(B, L, D))


class SlidingWindowGPT(nn.Module):
    def __init__(self, vocab_size: int = 256, dim: int = 192, n_layers: int = 4, n_heads: int = 4, window: int = 48):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({"ln1": nn.LayerNorm(dim), "attn": SlidingWindowAttention(dim, n_heads, window),
                           "ln2": nn.LayerNorm(dim), "ffn": SwiGLU(dim)})
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = h + blk["attn"](blk["ln1"](h))
            h = h + blk["ffn"](blk["ln2"](h))
        return self.lm_head(self.ln_f(h))


class CausalGRULM(nn.Module):
    """Multi-layer Pre-LN Residual cuDNN GRU + SwiGLU FFN (strong O(L) fixed-state recurrent LM)."""

    def __init__(self, vocab_size: int = 256, dim: int = 192, n_layers: int = 4):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(dim),
                "gru": nn.GRU(dim, dim, num_layers=1, batch_first=True),
                "ln2": nn.LayerNorm(dim),
                "ffn": SwiGLU(dim),
            })
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.blocks:
            out, _ = blk["gru"](blk["ln1"](h))
            h = h + out
            h = h + blk["ffn"](blk["ln2"](h))
        return self.lm_head(self.ln_f(h))
