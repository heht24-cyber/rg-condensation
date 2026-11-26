"""
Strang-SDIRK2 Semi-Implicit IMEX-RG-AMG Neural PDE Operator (Proposition 7):
  Unconditionally A-Stable & L-Stable O(N) Solver for Nonlinear Time-Dependent PDEs
  (PDEBench 2D FitzHugh-Nagumo Diffusion-Reaction & NeurIPS 2024/2025 The Well Gray-Scott!).

Architecture (~4.5K-9K params, 100% discretization-invariant Delta x -> 0, ZERO hardcoded PDE formulas!):
  1. Pointwise Learned Nonlinear Reaction N_theta(u, v) (3-layer MLP with zero spatial stencil):
       - Half-step 2nd-order explicit RK2 reaction before & after implicit diffusion (Strang Splitting!).
  2. Learned Field-Dependent Diffusivity D_{theta,c}(u, v) > 0 + O(N) Sparse AMG Implicit SDIRK2:
       - Alexander's 2-stage L-stable SDIRK2 (gamma = 1 - 1/sqrt(2)) on SPD operator
         A_c = I + gamma * (dt / dx^2) * L_c(D_{theta,c}):
             Stage 1: A_c y_1 = w_half
             Stage 2: A_c y_2 = ((1 - gamma)/gamma) y_1 - ((1 - 2*gamma)/gamma) w_half
       - Exact 2nd-order temporal accuracy O(dt^2), exact A-stability (|R(z)| <= 1 for all z >= 0),
         AND exact L-stability (R(z) -> 0 as z = D*dt/dx^2 -> infinity)!
       - Builds the O(N) Sparse AMG hierarchy ONCE per step and reuses it across Stage 1 forward,
         Stage 2 forward, Stage 2 implicit adjoint backward, and Stage 1 implicit adjoint backward!
       - Supports BOTH zero-flux Neumann BCs (PDEBench) and Periodic 2D Torus BCs (The Well)!
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rg_amg_implicit import (
    assemble_graph_laplacian_csr,
    build_grid_edges_2d,
    build_sparse_amg_hierarchy,
    solve_amg_pcg,
)

SDIRK2_GAMMA = 1.0 - 1.0 / math.sqrt(2.0)  # ~0.29289321881345254


def build_grid_edges_2d_bc(
    B: int, H: int, W: int, device: torch.device, bc: str = "neumann"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build undirected 4-neighbor edge lists (u_e, v_e) for a disjoint-union batch of B grids:
      - bc="neumann" : interior edges only (natural zero-flux Neumann BC in finite volume!)
      - bc="periodic": interior edges + horizontal & vertical torus wrap-around edges!
    """
    if bc == "neumann":
        return build_grid_edges_2d(B, H, W, device)
    if bc != "periodic":
        raise ValueError(f"Unsupported bc='{bc}'; expected 'neumann' or 'periodic'.")

    N = H * W
    u_int, v_int = build_grid_edges_2d(1, H, W, device)
    ys = torch.arange(H, device=device)
    xs = torch.arange(W, device=device)
    # Horizontal wrap: (y, W-1) <-> (y, 0)
    u_hw = ys * W + (W - 1)
    v_hw = ys * W
    # Vertical wrap: (H-1, x) <-> (0, x)
    u_vw = (H - 1) * W + xs
    v_vw = xs

    u1 = torch.cat([u_int, u_hw, u_vw], dim=0)
    v1 = torch.cat([v_int, v_hw, v_vw], dim=0)
    if B == 1:
        return u1, v1
    offsets = (torch.arange(B, device=device) * N).unsqueeze(1)
    return (u1.unsqueeze(0) + offsets).reshape(-1), (v1.unsqueeze(0) + offsets).reshape(-1)


class SparseAMGSDIRK2Solve(torch.autograd.Function):
    """
    Exact O(N) Implicit-Adjoint 2-Stage L-Stable SDIRK2 Sparse AMG Solver (Proposition 7).
      Solves:
        A y_1 = w
        A y_2 = c1 * y_1 - c2 * w
      where A = L(w_e) + diag(d_extra) is SPD (with d_extra = 1.0),
      c1 = (1 - gamma) / gamma, c2 = (1 - 2 * gamma) / gamma.
    """

    @staticmethod
    def forward(
        ctx,
        w_e: torch.Tensor,
        d_extra: torch.Tensor,
        w_in: torch.Tensor,
        u_e: torch.Tensor,
        v_e: torch.Tensor,
        batch_size: int,
        max_iters: int,
        tol: float,
        sa_omega: float,
        max_scales: int,
        solve_f64: bool,
        cached_hierarchy=None,
    ) -> torch.Tensor:
        orig_dtype = w_in.dtype
        s_dtype = torch.float64 if solve_f64 else orig_dtype
        N = w_in.shape[0]
        c1 = (1.0 - SDIRK2_GAMMA) / SDIRK2_GAMMA
        c2 = (1.0 - 2.0 * SDIRK2_GAMMA) / SDIRK2_GAMMA

        if cached_hierarchy is not None:
            hierarchy = cached_hierarchy
        else:
            A0 = assemble_graph_laplacian_csr(
                N, u_e, v_e, w_e.detach().to(s_dtype), d_extra.detach().to(s_dtype), prune_tol=0.0
            )
            hierarchy, _ = build_sparse_amg_hierarchy(
                A0, max_scales=max_scales, sa_omega=sa_omega,
                max_top_nodes=max(32, 16 * batch_size),
            )

        w_s = w_in.detach().to(s_dtype)
        y1_col, _ = solve_amg_pcg(
            hierarchy, w_s.unsqueeze(-1), batch_size=batch_size, max_iters=max_iters, tol=tol
        )
        y1 = y1_col.squeeze(-1)

        rhs2 = c1 * y1 - c2 * w_s
        y2_col, _ = solve_amg_pcg(
            hierarchy, rhs2.unsqueeze(-1), batch_size=batch_size, max_iters=max_iters, tol=tol
        )
        y2 = y2_col.squeeze(-1)

        ctx.hierarchy = hierarchy
        ctx.batch_size = batch_size
        ctx.max_iters = max_iters
        ctx.tol = tol
        ctx.orig_dtype = orig_dtype
        ctx.s_dtype = s_dtype
        ctx.c1 = c1
        ctx.c2 = c2
        ctx.save_for_backward(y1, y2, u_e, v_e)
        return y2.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_y2: torch.Tensor):
        y1, y2, u_e, v_e = ctx.saved_tensors
        g2_col = grad_y2.detach().to(ctx.s_dtype).unsqueeze(-1)
        lam2_col, _ = solve_amg_pcg(
            ctx.hierarchy, g2_col, batch_size=ctx.batch_size, max_iters=ctx.max_iters, tol=ctx.tol
        )
        lam2 = lam2_col.squeeze(-1)

        # Adjoint for Stage 1: A lam_1 = c1 * lam_2
        g1_col = (ctx.c1 * lam2).unsqueeze(-1)
        lam1_col, _ = solve_amg_pcg(
            ctx.hierarchy, g1_col, batch_size=ctx.batch_size, max_iters=ctx.max_iters, tol=ctx.tol
        )
        lam1 = lam1_col.squeeze(-1)

        grad_w_in = (lam1 - ctx.c2 * lam2).to(ctx.orig_dtype)
        grad_w_e = -(
            (lam2[u_e] - lam2[v_e]) * (y2[u_e] - y2[v_e])
            + (lam1[u_e] - lam1[v_e]) * (y1[u_e] - y1[v_e])
        ).to(ctx.orig_dtype)
        grad_d_extra = -(lam2 * y2 + lam1 * y1).to(ctx.orig_dtype)

        return grad_w_e, grad_d_extra, grad_w_in, None, None, None, None, None, None, None, None, None


class IMEXRGAMG2D(nn.Module):
    """
    2nd-Order Strang-SDIRK2 Semi-Implicit RG-AMG Neural PDE Operator (~5K-9K params!):
      - Learns nonlinear multi-species reaction N_theta(u, v) purely from data via a pointwise MLP
        (with optional quadratic/cubic polynomial basis lifting OR pure MLP — we use pure GELU MLP
        so ZERO analytical PDE knowledge is assumed!).
      - Learns species diffusivities D_{theta,c}(u, v) > 0 purely from data!
      - Applies exact discretization-invariant scaling nu = gamma * D * dt / dx^2 automatically
        for ANY grid resolution H x W (e.g. train at 32x32, deploy ZERO-SHOT at 128x128 or 256x256!).
    """

    def __init__(
        self,
        n_species: int = 2,
        hidden: int = 48,
        bc: str = "neumann",
        domain_len: float = 2.0,
        nonlinear_diff: bool = False,
        sa_omega: float = 0.0,
        max_scales: int = 12,
        max_iters: int = 14,
        tol: float = 1e-6,
        solve_f64: bool = False,
    ):
        super().__init__()
        self.n_species = n_species
        self.bc = bc
        self.domain_len = domain_len
        self.nonlinear_diff = nonlinear_diff
        self.sa_omega = sa_omega
        self.max_scales = max_scales
        self.max_iters = max_iters
        self.tol = tol
        self.solve_f64 = solve_f64

        # Purely pointwise learned nonlinear reaction MLP N_theta(w) -> dw/dt (100% Delta x -> 0 invariant!)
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

        # Learned base log-diffusivity per species (initialized cleanly around D ~ 0.005)
        self.log_diff = nn.Parameter(torch.full((n_species,), math.log(0.005)))
        if nonlinear_diff:
            self.diff_mod = nn.Sequential(
                nn.Linear(n_species, 24),
                nn.SiLU(),
                nn.Linear(24, n_species),
            )
            nn.init.zeros_(self.diff_mod[-1].weight)
            nn.init.zeros_(self.diff_mod[-1].bias)

    def _reaction_half_step(self, w: torch.Tensor, dt_half: float) -> torch.Tensor:
        # w: (B, C, H, W) -> 2nd-order explicit midpoint RK2 reaction step (strictly pointwise!)
        w_t = w.permute(0, 2, 3, 1)  # (B, H, W, C)
        k1 = self.reaction_net(w_t)
        w_mid = w_t + (0.5 * dt_half) * k1
        k2 = self.reaction_net(w_mid)
        return (w_t + dt_half * k2).permute(0, 3, 1, 2).contiguous()

    def step(
        self,
        w: torch.Tensor,
        dt: float,
        domain_len: Optional[float] = None,
        edge_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        hier_cache: Optional[list] = None,
    ) -> torch.Tensor:
        """
        Advance 2D multi-species state w: (B, C, H, W) by time step `dt` using Strang-SDIRK2 IMEX-RG-AMG!
        """
        B, C, H, W = w.shape
        N = H * W
        device = w.device
        L_dom = self.domain_len if domain_len is None else domain_len
        dx = L_dom / float(H)
        inv_dx2 = 1.0 / (dx * dx)

        if edge_cache is None:
            u_e, v_e = build_grid_edges_2d_bc(B, H, W, device, bc=self.bc)
        else:
            u_e, v_e = edge_cache

        # 1. First half-step explicit RK2 reaction (strictly pointwise)
        w_half = self._reaction_half_step(w, 0.5 * dt)

        # 2. Full-step L-stable SDIRK2 implicit diffusion via O(N) Sparse AMG (per species)
        base_D = self.log_diff.clamp(-20.0, 4.0).exp()
        d_extra = torch.ones(B * N, device=device, dtype=w.dtype)

        if self.nonlinear_diff:
            tok = w_half.permute(0, 2, 3, 1).reshape(B * N, C)
            d_field = base_D.view(1, C) * torch.exp(self.diff_mod(tok).clamp(-3.0, 3.0))  # (B*N, C)
        else:
            d_field = None

        diff_out = []
        for c in range(C):
            if d_field is not None:
                dc = d_field[:, c]
                du, dv = dc[u_e], dc[v_e]
                w_e = (SDIRK2_GAMMA * dt * inv_dx2) * (2.0 * du * dv / (du + dv + 1e-12))
                h_c = None
            else:
                coeff = SDIRK2_GAMMA * dt * inv_dx2 * base_D[c]
                w_e = coeff.expand(u_e.shape[0])
                h_c = hier_cache[c] if hier_cache is not None else None

            wc_flat = w_half[:, c].reshape(B * N)
            yc_flat = SparseAMGSDIRK2Solve.apply(
                w_e, d_extra, wc_flat, u_e, v_e, B,
                self.max_iters, self.tol, self.sa_omega, self.max_scales, self.solve_f64, h_c,
            )
            diff_out.append(yc_flat.reshape(B, H, W))

        w_diff = torch.stack(diff_out, dim=1)

        # 3. Second half-step explicit RK2 reaction (strictly pointwise)
        return self._reaction_half_step(w_diff, 0.5 * dt)

    def rollout(
        self,
        w0: torch.Tensor,
        n_steps: int,
        dt: float,
        domain_len: Optional[float] = None,
        n_substeps: int = 1,
    ) -> torch.Tensor:
        """Autoregressively roll out `n_steps` frames from w0: (B, C, H, W) -> (B, n_steps, C, H, W)."""
        B, C, H, W = w0.shape
        N = H * W
        device = w0.device
        L_dom = self.domain_len if domain_len is None else domain_len
        dx = L_dom / float(H)
        inv_dx2 = 1.0 / (dx * dx)
        dt_sub = dt / float(n_substeps)
        edges = build_grid_edges_2d_bc(B, H, W, device, bc=self.bc)

        # Pre-build O(N) Sparse AMG hierarchy ONCE per species across the entire rollout when D is state-independent!
        hier_cache = None
        if not self.nonlinear_diff:
            s_dtype = torch.float64 if self.solve_f64 else w0.dtype
            base_D = self.log_diff.detach().clamp(-20.0, 4.0).exp().to(s_dtype)
            d_ex = torch.ones(B * N, device=device, dtype=s_dtype)
            u_e, v_e = edges
            hier_cache = []
            for c in range(C):
                coeff = (SDIRK2_GAMMA * dt_sub * inv_dx2) * base_D[c]
                A0 = assemble_graph_laplacian_csr(B * N, u_e, v_e, coeff.expand(u_e.shape[0]), d_ex, prune_tol=0.0)
                hc, _ = build_sparse_amg_hierarchy(
                    A0, max_scales=self.max_scales, sa_omega=self.sa_omega,
                    max_top_nodes=max(32, 16 * B),
                )
                hier_cache.append(hc)

        preds = []
        w = w0
        for _ in range(n_steps):
            for _ in range(n_substeps):
                w = self.step(w, dt=dt_sub, domain_len=domain_len, edge_cache=edges, hier_cache=hier_cache)
            preds.append(w)
        return torch.stack(preds, dim=1)
