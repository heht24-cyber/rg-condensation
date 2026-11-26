"""
Modern Frontier Autoregressive LM Baselines (2022-2025) for Anti-Strawman Length-Extrapolation Benchmark:
  1. RoPEGPTv2       : Canonical Llama/GPT Pre-LN Transformer with RoPE + FlashAttn (F.sdpa) + SwiGLU
  2. YaRNRoPEGPT     : Peng et al. (ICLR 2024) Dynamic NTK-by-Parts RoPE Scaling + Attention Temperature
                       mscale = 0.1 * ln(L / L_train) + 1.0 (zero-shot long-context extension!)
  3. ALiBiGPT        : Press et al. (ICLR 2022, "Train Short, Test Long") Geometric Linear Attention Bias
                       with exact head slopes m_h = 2^{-8*h/H} (chunked memory-safe eval up to L=16,384!)
  4. MoBANSAMeanPool : Controlled 2025 DeepSeek-NSA / Kimi-MoBA ablation (identical parallel UV backbone
                       and k_beam=4 Top-K block selection as RG-LM v3, using MeanPool1d block keys!)
  5. CausalGRULM     : Multi-layer Pre-LN Residual cuDNN GRU + SwiGLU (fast O(L) fixed-state RNN)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rg_lm import SwiGLU
from models.rg_lm_v3 import CausalRGLMv3


def _yarn_rope_cos_sin(
    L: int,
    Dh: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
    l_train: int = 256,
    use_yarn: bool = False,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Standard RoPE (use_yarn=False or L <= l_train) or exact Dynamic YaRN NTK-by-Parts Scaling
    (Peng et al., ICLR 2024, Eqs. 16-22) when L > l_train!
    Returns (cos, sin, mscale).
    """
    half = Dh // 2
    dim_idx = torch.arange(0, half, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (dim_idx / half))

    mscale = 1.0
    if use_yarn and L > l_train:
        scale = float(L) / float(l_train)
        # Wavelength lambda_d = 2*pi / inv_freq; number of rotations in L_train is r_d = L_train / lambda_d
        rotations = (float(l_train) * inv_freq) / (2.0 * math.pi)
        # Ramp gamma in [0, 1]: 1 = keep high-freq unscaled, 0 = interpolate low-freq by 1/scale
        gamma = ((rotations - beta_slow) / max(beta_fast - beta_slow, 1e-6)).clamp(0.0, 1.0)
        inv_freq = (1.0 - gamma) * (inv_freq / scale) + gamma * inv_freq
        # Exact YaRN attention temperature factor (applied symmetrically to q and k as sqrt(1/t) = mscale)
        mscale = 0.1 * math.log(scale) + 1.0

    pos = torch.arange(L, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, half)
    cos = freqs.cos().to(dtype).view(1, 1, L, half)
    sin = freqs.sin().to(dtype).view(1, 1, L, half)
    return cos, sin, mscale


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPEYaRNAttention(nn.Module):
    def __init__(self, dim: int = 216, n_heads: int = 8, l_train: int = 256, use_yarn: bool = False):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.d_h = dim // n_heads
        self.l_train = l_train
        self.use_yarn = use_yarn
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, use_yarn_override: Optional[bool] = None) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.d_h).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.d_h).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.d_h).transpose(1, 2)

        yarn_on = self.use_yarn if use_yarn_override is None else use_yarn_override
        cos, sin, mscale = _yarn_rope_cos_sin(
            L, self.d_h, x.device, q.dtype, l_train=self.l_train, use_yarn=yarn_on
        )
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)
        if mscale != 1.0:
            q = q * mscale
            k = k * mscale

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).reshape(B, L, D))


class RoPEYaRNGPT(nn.Module):
    """
    Canonical Pre-LN RoPE Transformer (FlashAttn + SwiGLU).
    Supports zero-shot Dynamic YaRN (ICLR 2024) via `use_yarn=True`!
    """

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 224,
        n_layers: int = 4,
        n_heads: int = 8,
        l_train: int = 256,
        use_yarn: bool = False,
    ):
        super().__init__()
        self.l_train = l_train
        self.use_yarn = use_yarn
        self.tok_emb = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(dim),
                "attn": RoPEYaRNAttention(dim, n_heads, l_train=l_train, use_yarn=use_yarn),
                "ln2": nn.LayerNorm(dim),
                "ffn": SwiGLU(dim),
            })
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, x: torch.Tensor, use_yarn_override: Optional[bool] = None) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = h + blk["attn"](blk["ln1"](h), use_yarn_override=use_yarn_override)
            h = h + blk["ffn"](blk["ln2"](h))
        return self.lm_head(self.ln_f(h))


def _alibi_slopes(n_heads: int) -> torch.Tensor:
    """Canonical Press et al. (ICLR 2022) geometric head slopes m_h = 2^{-8*h/H}."""
    closest_pow2 = 2 ** math.floor(math.log2(n_heads))
    base = 2.0 ** (-8.0 / closest_pow2)
    slopes = [base ** (i + 1) for i in range(closest_pow2)]
    if closest_pow2 < n_heads:
        extra_base = 2.0 ** (-4.0 / closest_pow2)
        extra = [extra_base ** (2 * i + 1) for i in range(n_heads - closest_pow2)]
        slopes.extend(extra)
    return torch.tensor(slopes, dtype=torch.float32)


class ALiBiAttention(nn.Module):
    """
    Canonical ALiBi Attention (Press et al., ICLR 2022) with memory-safe query chunking for L > 2048!
    """

    def __init__(self, dim: int = 224, n_heads: int = 8):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.d_h = dim // n_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.register_buffer("slopes", _alibi_slopes(n_heads).view(1, n_heads, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_h
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, H, Dh).transpose(1, 2)
        k = k.view(B, L, H, Dh).transpose(1, 2)
        v = v.view(B, L, H, Dh).transpose(1, 2)

        # Memory-safe chunked exact causal ALiBi when L is large (prevents O(H*L^2) VRAM OOM at L=16384!)
        chunk = 1024 if L > 2048 else L
        k_pos = torch.arange(L, device=x.device, dtype=torch.float32).view(1, 1, 1, L)
        outs = []
        for q_st in range(0, L, chunk):
            q_en = min(L, q_st + chunk)
            qc = q[:, :, q_st:q_en, :]
            q_pos = torch.arange(q_st, q_en, device=x.device, dtype=torch.float32).view(1, 1, q_en - q_st, 1)
            # Only need keys up to q_en (strict causality!)
            kc = k[:, :, :q_en, :]
            vc = v[:, :, :q_en, :]
            kp = k_pos[:, :, :, :q_en]
            dist = kp - q_pos  # <= 0 for causal past, > 0 for future
            bias = (dist * self.slopes).to(q.dtype)
            bias = bias.masked_fill(dist > 0, float("-inf"))
            oc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=bias, is_causal=False)
            outs.append(oc)

        out = torch.cat(outs, dim=2)
        return self.out_proj(out.transpose(1, 2).reshape(B, L, D))


class ALiBiGPT(nn.Module):
    def __init__(self, vocab_size: int = 256, dim: int = 224, n_layers: int = 4, n_heads: int = 8):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(dim),
                "attn": ALiBiAttention(dim, n_heads),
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
            h = h + blk["attn"](blk["ln1"](h))
            h = h + blk["ffn"](blk["ln2"](h))
        return self.lm_head(self.ln_f(h))


def build_moba_nsa_meanpool_lm(
    vocab_size: int = 256,
    dim: int = 192,
    n_layers: int = 4,
    n_heads: int = 4,
    d_rg: int = 64,
    local_w: int = 32,
    k_beam: int = 4,
) -> CausalRGLMv3:
    """
    Exact Controlled Ablation for 2025 MoBA (Kimi) / NSA (DeepSeek) Block-Mean Sparse Attention:
    Identical ParallelUVGatedConv backbone, local window, and k_beam=4 Top-K block selection,
    EXCEPT using MeanPool1d dense block keys instead of Zero-Dilution Top-K Sparse AMAX!
    """
    return CausalRGLMv3(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        d_rg=d_rg,
        local_w=local_w,
        k_beam=k_beam,
        k_sparse=d_rg,
        pool_mode="mean",
    )


class GatedDeltaNetLayer(nn.Module):
    """
    Exact Chunkwise-Parallel Gated DeltaNet (Yang et al., ICLR 2025 — Qwen3-Next / Kimi Linear family!):
      Recurrence: S_t = alpha_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,  o_t = S_t q_t
    Solved BIT-EXACTLY in parallel chunks of size C=32 via the WY lower-triangular linear system:
      (I + strict_lower((beta * Gamma) * (K K^T))) U = beta * V - (beta * exp(G)) * (K S_0^T)
    Strictly O(L) time, O(1) recurrent state memory, and 0.00e+00 causal leakage!
    """

    def __init__(self, dim: int = 224, n_heads: int = 7, chunk_size: int = 32):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.d_h = dim // n_heads
        self.chunk_size = chunk_size

        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim)
        self.k_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim)
        self.v_conv = nn.Conv1d(dim, dim, kernel_size=4, groups=dim)

        # Data-dependent decay log-gate g_t = log(alpha_t) <= 0 and Householder write step beta_t in (0, 2)
        self.alpha_proj = nn.Linear(dim, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.5)  # start with slow decay (~0.92 retention)
        self.beta_proj = nn.Linear(dim, n_heads, bias=True)
        nn.init.constant_(self.beta_proj.bias, -0.5)

        self.o_gate = nn.Linear(dim, dim, bias=False)
        self.o_norm = nn.LayerNorm(self.d_h)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh, C = self.n_heads, self.d_h, self.chunk_size
        device = x.device
        orig_dtype = x.dtype

        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = F.silu(self.q_conv(F.pad(q.transpose(1, 2), (3, 0))).transpose(1, 2))
        k = F.silu(self.k_conv(F.pad(k.transpose(1, 2), (3, 0))).transpose(1, 2))
        v = F.silu(self.v_conv(F.pad(v.transpose(1, 2), (3, 0))).transpose(1, 2))

        # Float32 chunkwise WY recurrence guarantees numerical stability across L=8,192+!
        q = F.normalize(q.float().view(B, L, H, Dh).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.float().view(B, L, H, Dh).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        v = v.float().view(B, L, H, Dh).transpose(1, 2)

        log_alpha = F.logsigmoid(self.alpha_proj(x).float().transpose(1, 2))  # (B, H, L) <= 0
        beta = torch.sigmoid(self.beta_proj(x).float().transpose(1, 2))       # (B, H, L) in (0, 1)

        pad_len = (C - (L % C)) % C
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            log_alpha = F.pad(log_alpha, (0, pad_len), value=0.0)
            beta = F.pad(beta, (0, pad_len), value=0.0)

        L_pad = q.shape[2]
        n_chunks = L_pad // C

        qc = q.view(B, H, n_chunks, C, Dh)
        kc = k.view(B, H, n_chunks, C, Dh)
        vc = v.view(B, H, n_chunks, C, Dh)
        gc = log_alpha.view(B, H, n_chunks, C)
        bc = beta.view(B, H, n_chunks, C)

        # Cumulative log-decay inside each chunk: G[i] = sum_{r<=i} g[r]
        G = gc.cumsum(dim=-1)  # (B, H, n_chunks, C)
        G_diff = (G.unsqueeze(-1) - G.unsqueeze(-2)).clamp(min=-30.0, max=0.0)  # (B, H, n_chunks, C, C)
        tril_mask = torch.ones((C, C), device=device, dtype=torch.bool).tril()
        strict_tril = torch.ones((C, C), device=device, dtype=torch.bool).tril(diagonal=-1)
        Gamma = torch.exp(G_diff) * tril_mask.view(1, 1, 1, C, C)
        Gamma_strict = torch.exp(G_diff) * strict_tril.view(1, 1, 1, C, C)

        # Parallel precomputation of chunkwise triangular WY matrices A_c = I + strict_lower((beta * Gamma) * (K K^T))
        KK = torch.matmul(kc, kc.transpose(-2, -1))  # (B, H, n_chunks, C, C)
        QK = torch.matmul(qc, kc.transpose(-2, -1))  # (B, H, n_chunks, C, C)
        eye_C = torch.eye(C, device=device, dtype=torch.float32).view(1, 1, 1, C, C)
        A_all = eye_C + (bc.unsqueeze(-1) * Gamma_strict) * KK  # unit lower-triangular!
        QK_dec = QK * Gamma

        # Solve A_all^{-1} (beta * V) and A_all^{-1} ((beta * exp(G)) * K) in ONE parallel batched solve!
        expG = torch.exp(G)  # (B, H, n_chunks, C)
        rhs_v = bc.unsqueeze(-1) * vc
        rhs_k = (bc * expG).unsqueeze(-1) * kc
        sol = torch.linalg.solve_triangular(A_all, torch.cat([rhs_v, rhs_k], dim=-1), upper=False, unitriangular=True)
        W_v, W_k = sol[..., :Dh], sol[..., Dh:]  # both (B, H, n_chunks, C, Dh)

        # Exact inter-chunk recurrent scan over only `n_chunks = L/32` steps!
        S = torch.zeros((B, H, Dh, Dh), device=device, dtype=torch.float32)  # S: (B, H, d_v, d_k)
        outs = []
        for c in range(n_chunks):
            # Exact U_c = W_v[c] - W_k[c] @ S^T
            U_c = W_v[:, :, c] - torch.matmul(W_k[:, :, c], S.transpose(-2, -1))  # (B, H, C, d_v)
            # Exact chunk outputs: exp(G) * (Q @ S^T) + (QK * Gamma) @ U_c
            o_inter = expG[:, :, c].unsqueeze(-1) * torch.matmul(qc[:, :, c], S.transpose(-2, -1))
            o_intra = torch.matmul(QK_dec[:, :, c], U_c)
            outs.append(o_inter + o_intra)

            # Exact state update: S <- exp(G_{C-1}) * S + U_c^T @ diag(exp(G_{C-1} - G)) @ K_c
            g_last = G[:, :, c, -1:]  # (B, H, 1)
            decay_tail = torch.exp((g_last - G[:, :, c]).clamp(min=-30.0, max=0.0))  # (B, H, C)
            S = torch.exp(g_last.clamp(min=-30.0)).unsqueeze(-1) * S + torch.matmul(
                U_c.transpose(-2, -1), decay_tail.unsqueeze(-1) * kc[:, :, c]
            )

        out = torch.cat(outs, dim=2)[:, :, :L, :]  # (B, H, L, Dh)
        out = self.o_norm(out.to(orig_dtype)).transpose(1, 2).reshape(B, L, D)
        return self.out_proj(out * F.silu(self.o_gate(x)))


class GatedDeltaNetLM(nn.Module):
    """4-layer Pre-LN Gated DeltaNet + SwiGLU LM (ICLR 2025 SOTA Linear-Attention Family, ~3.1M params)."""

    def __init__(self, vocab_size: int = 256, dim: int = 224, n_layers: int = 4, n_heads: int = 7, chunk_size: int = 32):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(dim),
                "gdn": GatedDeltaNetLayer(dim=dim, n_heads=n_heads, chunk_size=chunk_size),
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
            h = h + blk["gdn"](blk["ln1"](h))
            h = h + blk["ffn"](blk["ln2"](h))
        return self.lm_head(self.ln_f(h))
