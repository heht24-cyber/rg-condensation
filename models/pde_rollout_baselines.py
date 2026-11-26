"""
Strong Multi-Species Autoregressive Residual PDE Baselines for Track 1 (PDEBench Diff-React & The Well Gray-Scott):
  1. ExplicitFDReactionNet : Exact Controlled Ablation of IMEX-RG-AMG (IDENTICAL 4,948-param MLP &
                             learned D_c, replacing implicit SDIRK2 RG-AMG with explicit RK2 finite-difference
                             Laplacian -> exposes the exact CFL instability cliff under 32x32 -> 128x128!).
  2. FNO2DRollout          : 4-layer 2D Fourier Neural Operator (Li et al., ICLR 2021, ~1.2M params, residual delta-w).
  3. UNet2DRollout         : 3-level PDEBench Standard U-Net (Takamoto et al., NeurIPS 2022, ~840K params, residual delta-w).
  4. Transolver2DRollout   : 4-layer Physics-Attention Transolver (Wu et al., ICML 2024, ~140K params, residual delta-w).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.baselines import _ConvBlock
from models.fno_baseline import SpectralConv2d
from models.transolver_baseline import TransolverBlock


class ExplicitFDReactionNet(nn.Module):
    """
    EXACT Controlled Ablation of IMEXRGAMG2D (identical 4,948 params, identical learned reaction MLP
    and learned diffusivities D_c), EXCEPT using explicit RK2 5-point finite-difference diffusion!
    Stable at 32x32 (nu = 0.064 < 0.25), explodes violently at 128x128 (nu = 1.024 >> 0.25)!
    """

    def __init__(self, n_species: int = 2, hidden: int = 48, bc: str = "neumann", domain_len: float = 2.0):
        super().__init__()
        self.n_species = n_species
        self.bc = bc
        self.domain_len = domain_len
        self.reaction_net = nn.Sequential(
            nn.Linear(n_species, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_species),
        )
        nn.init.normal_(self.reaction_net[-1].weight, std=0.02)
        nn.init.zeros_(self.reaction_net[-1].bias)
        self.log_diff = nn.Parameter(torch.full((n_species,), math.log(0.005)))

    def _laplacian(self, w: torch.Tensor, inv_dx2: float) -> torch.Tensor:
        if self.bc == "periodic":
            wp = F.pad(w, (1, 1, 1, 1), mode="circular")
        else:
            wp = F.pad(w, (1, 1, 1, 1), mode="replicate")
        lap = wp[:, :, :-2, 1:-1] + wp[:, :, 2:, 1:-1] + wp[:, :, 1:-1, :-2] + wp[:, :, 1:-1, 2:] - 4.0 * w
        return lap * inv_dx2

    def _rhs(self, w: torch.Tensor, inv_dx2: float) -> torch.Tensor:
        D = self.log_diff.clamp(-12.0, 4.0).exp().view(1, self.n_species, 1, 1)
        diff = D * self._laplacian(w, inv_dx2)
        reac = self.reaction_net(w.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return diff + reac

    def step(self, w: torch.Tensor, dt: float, domain_len: Optional[float] = None) -> torch.Tensor:
        L_dom = self.domain_len if domain_len is None else domain_len
        dx = L_dom / float(w.shape[-2])
        inv_dx2 = 1.0 / (dx * dx)
        k1 = self._rhs(w, inv_dx2)
        k2 = self._rhs((w + 0.5 * dt * k1).clamp(-1e4, 1e4), inv_dx2)
        return (w + dt * k2).clamp(-1e4, 1e4)

    def rollout(
        self,
        w0: torch.Tensor,
        n_steps: int,
        dt: float,
        domain_len: Optional[float] = None,
        n_substeps: int = 1,
    ) -> torch.Tensor:
        preds = []
        w = w0
        dt_sub = dt / float(n_substeps)
        for _ in range(n_steps):
            for _ in range(n_substeps):
                w = self.step(w, dt=dt_sub, domain_len=domain_len)
            preds.append(w)
        return torch.stack(preds, dim=1)


class FNO2DRollout(nn.Module):
    """4-layer Residual 2D FNO Time-Stepper (Li et al., ICLR 2021, resolution-invariant, ~1.19M params)."""

    def __init__(self, n_species: int = 2, width: int = 48, modes: int = 12, n_layers: int = 4, bc: str = "neumann"):
        super().__init__()
        self.bc = bc
        self.lift = nn.Conv2d(n_species + 2, width, kernel_size=1)
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, n_species, kernel_size=1),
        )
        nn.init.normal_(self.proj[-1].weight, std=0.01)
        nn.init.zeros_(self.proj[-1].bias)

    def step(self, w: torch.Tensor, dt: float = 0.05, domain_len: Optional[float] = None) -> torch.Tensor:
        B, C, H, W = w.shape
        gy = torch.linspace(-1.0, 1.0, H, device=w.device, dtype=w.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        gx = torch.linspace(-1.0, 1.0, W, device=w.device, dtype=w.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        h = self.lift(torch.cat([w, gy, gx], dim=1))
        # Non-periodic Neumann padding reduces spectral Gibbs edge leakage cleanly for FNO!
        pad = 4 if (self.bc == "neumann" and H >= 32) else 0
        if pad > 0:
            h = F.pad(h, (pad, pad, pad, pad), mode="reflect")
        for conv, lin in zip(self.convs, self.ws):
            h = F.gelu(conv(h) + lin(h))
        if pad > 0:
            h = h[:, :, pad:-pad, pad:-pad]
        return w + self.proj(h)

    def rollout(self, w0: torch.Tensor, n_steps: int, dt: float = 0.05, domain_len: Optional[float] = None) -> torch.Tensor:
        preds = []
        w = w0
        for _ in range(n_steps):
            w = self.step(w, dt=dt, domain_len=domain_len)
            preds.append(w)
        return torch.stack(preds, dim=1)


class UNet2DRollout(nn.Module):
    """3-level Residual U-Net Time-Stepper (PDEBench NeurIPS 2022 standard, ~840K params)."""

    def __init__(self, n_species: int = 2, base: int = 32, bc: str = "neumann"):
        super().__init__()
        self.bc = bc
        self.enc1 = _ConvBlock(n_species, base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.bot = _ConvBlock(base * 4, base * 4)

        self.dec3 = _ConvBlock(base * 8, base * 2)
        self.dec2 = _ConvBlock(base * 4, base)
        self.dec1 = _ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, n_species, kernel_size=1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def step(self, w: torch.Tensor, dt: float = 0.05, domain_len: Optional[float] = None) -> torch.Tensor:
        e1 = self.enc1(w)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        b = self.bot(F.avg_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return w + self.head(d1)

    def rollout(self, w0: torch.Tensor, n_steps: int, dt: float = 0.05, domain_len: Optional[float] = None) -> torch.Tensor:
        preds = []
        w = w0
        for _ in range(n_steps):
            w = self.step(w, dt=dt, domain_len=domain_len)
            preds.append(w)
        return torch.stack(preds, dim=1)


class Transolver2DRollout(nn.Module):
    """4-layer Residual Physics-Attention Transolver2D (Wu et al., ICML 2024, ~140K params, O(N*G))."""

    def __init__(self, n_species: int = 2, dim: int = 64, depth: int = 4, heads: int = 4, slice_num: int = 32):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(n_species + 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([TransolverBlock(dim, heads, slice_num) for _ in range(depth)])
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, n_species),
        )
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias)

    def step(self, w: torch.Tensor, dt: float = 0.05, domain_len: Optional[float] = None) -> torch.Tensor:
        B, C, H, W = w.shape
        gy = torch.linspace(-1.0, 1.0, H, device=w.device, dtype=w.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        gx = torch.linspace(-1.0, 1.0, W, device=w.device, dtype=w.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        inp = torch.cat([w, gy, gx], dim=1).permute(0, 2, 3, 1).reshape(B, H * W, C + 2)
        h = self.embed(inp)
        for blk in self.blocks:
            h = blk(h)
        dw = self.head(h).reshape(B, H, W, C).permute(0, 3, 1, 2)
        return w + dw

    def rollout(self, w0: torch.Tensor, n_steps: int, dt: float = 0.05, domain_len: Optional[float] = None) -> torch.Tensor:
        preds = []
        w = w0
        for _ in range(n_steps):
            w = self.step(w, dt=dt, domain_len=domain_len)
            preds.append(w)
        return torch.stack(preds, dim=1)
