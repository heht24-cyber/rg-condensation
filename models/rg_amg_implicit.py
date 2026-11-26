"""
Universal Dimension-Agnostic O(N) Implicit-Adjoint Sparse RG-EBM-SA-AMG Engine (2D, 3D, Arbitrary Graphs)!

Implements Proposition 6 (Implicit Adjoint Sparse Multigrid Differentiation):
  - Forward:  Given arbitrary undirected graph/grid edges (u_e, v_e) with learned conductances w_e >= 0,
              diagonal pinning/stabilizer d_extra > 0, and forcing f, builds an O(N) scale-invariant
              Smoothed-Aggregation AMG hierarchy (Exact Decoupled-Wall Schur Elimination + Dimensionless
              Ruge-Stuben strength-of-connection) and solves A u* = f via batched per-sample AMG-PCG
              to machine/high precision in O(N) time and O(N) VRAM!
  - Backward: Reuses the EXACT SAME cached SPD sparse AMG hierarchy to solve the adjoint system
              A lam* = dL/du* in O(N), yielding exact, unbiased analytical gradients with ZERO backprop
              through V-cycles and O(1) memory in solver iterations:
                  dL/dw_e      = -(lam[u_e] - lam[v_e]) * (u*[u_e] - u*[v_e])
                  dL/dd_extra  = -lam * u*
                  dL/df        =  lam

Works seamlessly for:
  - Official PDEBench 2D Darcy Flow (128x128, training at 32x32 or directly at 128x128!)
  - 3D Heterogeneous Porous-Media / Harmonic PDEs (16^3 -> 32^3 -> 64^3 = 262,144 voxels on 8 GB GPU!)
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")
warnings.filterwarnings("ignore", message=".*Sparse invariant checks are implicitly disabled.*")


def _coo_to_csr(
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    shape: Tuple[int, int],
) -> torch.Tensor:
    idx = torch.stack([rows, cols], dim=0)
    coo = torch.sparse_coo_tensor(idx, vals, size=shape, device=vals.device, dtype=vals.dtype).coalesce()
    return coo.to_sparse_csr()


def _csr_to_coo_parts(A_csr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coo = A_csr.to_sparse_coo().coalesce()
    idx = coo.indices()
    return idx[0], idx[1], coo.values()


@torch.no_grad()
def _extract_diag_and_gershgorin(
    A_csr: torch.Tensor, N: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = A_csr.device
    dtype = A_csr.dtype
    rows, cols, vals = _csr_to_coo_parts(A_csr)

    is_diag = rows == cols
    diag = torch.zeros(N, dtype=dtype, device=device)
    diag.index_add_(0, rows[is_diag], vals[is_diag])
    diag_safe = diag.clamp(min=1e-13 if dtype == torch.float64 else 1e-7)

    abs_row_sum = torch.zeros(N, dtype=dtype, device=device)
    abs_row_sum.index_add_(0, rows, vals.abs())
    gersh = (abs_row_sum / diag_safe).max().clamp(min=2.0)
    w_safe = 1.33 / gersh
    inv_diag_w = (w_safe / diag_safe).unsqueeze(-1)

    off_mask = ~is_diag
    u_off = rows[off_mask]
    v_off = cols[off_mask]
    w_neg = -vals[off_mask]
    pos_mask = w_neg > 0.0
    return diag_safe, inv_diag_w, u_off[pos_mask], v_off[pos_mask], w_neg[pos_mask]


@torch.no_grad()
def _build_sparse_prolongation_generic(
    N: int,
    diag_safe: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    sa_omega: float = 0.35,
    strong_theta: float = 0.25,
    use_smoothed_agg: bool = True,
    max_top_nodes: int = 32,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """
    Dimension-agnostic (2D / 3D / arbitrary graph) scale-invariant Sparse Smoothed Aggregation:
      - Exact Decoupled-Wall Schur Elimination (deg_w == 0 drops cleanly in O(1)).
      - Dimensionless Ruge-Stuben strong connection (W_ij > theta*row_max AND W_ij > 1e-4*sqrt(A_ii A_jj)).
      - Parallel Luby MIS + Primary-Parent P_tent + Pure-Laplacian P_smooth in O(E).
    """
    device = w.device
    dtype = w.dtype
    if u.numel() == 0:
        return None, None, 0

    deg_w = torch.zeros(N, dtype=dtype, device=device)
    deg_w.index_add_(0, u, w)
    deg_eps = 1e-13 if dtype == torch.float64 else 1e-9
    in_manifold = deg_w > deg_eps
    n_active = int(in_manifold.sum().item())
    if n_active <= max_top_nodes:
        return None, None, n_active

    row_max = torch.zeros(N, dtype=dtype, device=device)
    row_max.scatter_reduce_(0, u, w, reduce="amax", include_self=False)

    sqrt_diag = torch.sqrt(diag_safe)
    dimless_floor = 1e-4 * sqrt_diag[u] * sqrt_diag[v]
    strong_u = (w > strong_theta * row_max[u]) & (w > dimless_floor)
    strong_v = (w > strong_theta * row_max[v]) & (w > dimless_floor)
    strong_mask = strong_u | strong_v
    if not strong_mask.any():
        return None, None, n_active

    su = u[strong_mask]
    sv = v[strong_mask]

    deg_s = torch.zeros(N, dtype=dtype, device=device)
    deg_s.index_add_(0, su, torch.ones_like(su, dtype=dtype))

    idx = torch.arange(N, device=device, dtype=dtype)
    tie = torch.frac(torch.sin(idx * 12.9898 + 78.233) * 43758.5453)
    prio = 0.25 * deg_s + tie

    active = in_manifold.clone()
    is_seed = torch.zeros(N, dtype=torch.bool, device=device)
    neg_inf = -1e9

    for _ in range(18):
        if not active.any():
            break
        e_act = active[sv]
        if not e_act.any():
            is_seed = is_seed | active
            break
        su_a = su[e_act]
        sv_a = sv[e_act]

        max_nbr_p = torch.full((N,), neg_inf, dtype=dtype, device=device)
        max_nbr_p.scatter_reduce_(0, su_a, prio[sv_a], reduce="amax", include_self=True)

        new_seeds = active & (prio > max_nbr_p)
        if not new_seeds.any():
            is_seed = is_seed | active
            break
        is_seed = is_seed | new_seeds

        covered = torch.zeros(N, dtype=torch.bool, device=device)
        e_cov = new_seeds[sv]
        if e_cov.any():
            covered[su[e_cov]] = True
        active = active & (~new_seeds) & (~covered)

    is_seed = (is_seed | active) & in_manifold
    seed_idx = torch.nonzero(is_seed, as_tuple=False).squeeze(-1)
    M = int(seed_idx.numel())
    if M == 0 or M >= int(0.92 * n_active):
        return None, None, M

    seed_rank = torch.full((N,), -1, dtype=torch.long, device=device)
    seed_rank[seed_idx] = torch.arange(M, dtype=torch.long, device=device)

    # Primary-parent attachment along strong/active edges to neighboring seeds
    to_seed = is_seed[v] & in_manifold[u]
    u_ts = u[to_seed]
    v_ts = v[to_seed]
    w_ts = w[to_seed]

    w_best = torch.zeros(N, dtype=dtype, device=device)
    if u_ts.numel() > 0:
        w_best.scatter_reduce_(0, u_ts, w_ts, reduce="amax", include_self=False)

    parent_idx = torch.full((N,), -1, dtype=torch.long, device=device)
    if u_ts.numel() > 0:
        is_best = (w_ts >= w_best[u_ts] - 1e-12 * w_best[u_ts].clamp(min=1.0)) & (w_best[u_ts] > 0.0)
        p_cand = torch.full((N,), M + 1, dtype=torch.long, device=device)
        p_cand.scatter_reduce_(0, u_ts[is_best], seed_rank[v_ts[is_best]], reduce="amin", include_self=True)
        valid_p = p_cand < M
        parent_idx = torch.where(valid_p, p_cand, parent_idx)

    parent_idx = torch.where(is_seed, seed_rank, parent_idx)
    has_parent = parent_idx >= 0

    if not use_smoothed_agg or sa_omega <= 0.0:
        p_rows = torch.nonzero(has_parent, as_tuple=False).squeeze(-1)
        p_cols = parent_idx[p_rows]
        p_vals = torch.ones_like(p_rows, dtype=dtype)
        return _coo_to_csr(p_rows, p_cols, p_vals, (N, M)), _coo_to_csr(p_cols, p_rows, p_vals, (M, N)), M

    # Pure-Laplacian Smoothed Aggregation in O(E) (zero SpGEMM!)
    e_valid = has_parent[u] & has_parent[v] & (deg_w[u] > deg_eps)
    eu = u[e_valid]
    ev = v[e_valid]
    ew = w[e_valid]

    deg_m = torch.zeros(N, dtype=dtype, device=device)
    if eu.numel() > 0:
        deg_m.index_add_(0, eu, ew)
    has_deg_m = has_parent & (deg_m > deg_eps)

    self_rows = torch.nonzero(has_parent, as_tuple=False).squeeze(-1)
    self_cols = parent_idx[self_rows]
    self_vals = torch.where(
        has_deg_m[self_rows],
        torch.full_like(self_rows, 1.0 - sa_omega, dtype=dtype),
        torch.ones_like(self_rows, dtype=dtype),
    )

    if eu.numel() > 0:
        nbr_rows = eu
        nbr_cols = parent_idx[ev]
        nbr_vals = sa_omega * (ew / deg_m[eu].clamp(min=1e-20))
        p_rows = torch.cat([self_rows, nbr_rows], dim=0)
        p_cols = torch.cat([self_cols, nbr_cols], dim=0)
        p_vals = torch.cat([self_vals, nbr_vals], dim=0)
    else:
        p_rows, p_cols, p_vals = self_rows, self_cols, self_vals

    return _coo_to_csr(p_rows, p_cols, p_vals, (N, M)), _coo_to_csr(p_cols, p_rows, p_vals, (M, N)), M


@torch.no_grad()
def build_sparse_amg_hierarchy(
    A0: torch.Tensor,
    max_scales: int = 16,
    sa_omega: float = 0.35,
    strong_theta: float = 0.25,
    use_smoothed_agg: bool = True,
    max_top_nodes: int = 32,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    hierarchy: List[Dict[str, Any]] = []
    level_nodes: List[int] = []
    level_nnz: List[int] = []

    A_cur = A0
    for _ in range(max_scales):
        N_cur = A_cur.shape[0]
        level_nodes.append(N_cur)
        level_nnz.append(int(A_cur._nnz()))

        diag_safe, inv_diag_w, u_pos, v_pos, w_pos = _extract_diag_and_gershgorin(A_cur, N_cur)
        if N_cur <= max_top_nodes or u_pos.numel() == 0:
            hierarchy.append({"A": A_cur, "P": None, "Pt": None, "inv_diag_w": inv_diag_w, "N": N_cur})
            break

        P_csr, Pt_csr, M = _build_sparse_prolongation_generic(
            N_cur, diag_safe, u_pos, v_pos, w_pos,
            sa_omega=sa_omega, strong_theta=strong_theta,
            use_smoothed_agg=use_smoothed_agg, max_top_nodes=max_top_nodes,
        )
        if P_csr is None:
            hierarchy.append({"A": A_cur, "P": None, "Pt": None, "inv_diag_w": inv_diag_w, "N": N_cur})
            break

        hierarchy.append({"A": A_cur, "P": P_csr, "Pt": Pt_csr, "inv_diag_w": inv_diag_w, "N": N_cur})

        AP = torch.sparse.mm(A_cur, P_csr)
        A_next = torch.sparse.mm(Pt_csr, AP)

        r_n, c_n, v_n = _csr_to_coo_parts(A_next)
        nz = v_n.abs() > (1e-16 if A_cur.dtype == torch.float64 else 1e-12)
        r_n, c_n, v_n = r_n[nz], c_n[nz], v_n[nz]
        r_sym = torch.cat([r_n, c_n], dim=0)
        c_sym = torch.cat([c_n, r_n], dim=0)
        v_sym = torch.cat([0.5 * v_n, 0.5 * v_n], dim=0)
        A_cur = _coo_to_csr(r_sym, c_sym, v_sym, (M, M))
    else:
        N_cur = A_cur.shape[0]
        level_nodes.append(N_cur)
        level_nnz.append(int(A_cur._nnz()))
        _, inv_diag_w, _, _, _ = _extract_diag_and_gershgorin(A_cur, N_cur)
        hierarchy.append({"A": A_cur, "P": None, "Pt": None, "inv_diag_w": inv_diag_w, "N": N_cur})

    top = hierarchy[-1]
    if top["N"] <= 512:
        A_top = top["A"].to_dense()
        eye = torch.eye(top["N"], device=A_top.device, dtype=A_top.dtype)
        top["A_dense"] = A_top + (1e-12 if A_top.dtype == torch.float64 else 1e-7) * eye
    else:
        top["A_dense"] = None

    stats = {
        "n_scales": len(hierarchy),
        "level_nodes": level_nodes,
        "level_nnz": level_nnz,
        "total_nnz": sum(level_nnz),
        "top_nodes": hierarchy[-1]["N"],
    }
    return hierarchy, stats


@torch.no_grad()
def _jacobi_lvl(lvl: Dict[str, Any], f: torch.Tensor, u: torch.Tensor, steps: int = 2) -> torch.Tensor:
    A_csr = lvl["A"]
    inv_dw = lvl["inv_diag_w"]
    for _ in range(steps):
        u = u + inv_dw * (f - torch.sparse.mm(A_csr, u))
    return u


@torch.no_grad()
def _vcycle_lvl(level: int, hierarchy: List[Dict[str, Any]], f: torch.Tensor, u: torch.Tensor, smooth_steps: int = 2) -> torch.Tensor:
    lvl = hierarchy[level]
    if level == len(hierarchy) - 1:
        if lvl["A_dense"] is not None:
            return torch.linalg.solve(lvl["A_dense"], f)
        # Compact CG fallback if top grid > 512
        A_csr = lvl["A"]
        inv_d = lvl["inv_diag_w"]
        x = torch.zeros_like(f)
        r = f.clone()
        z = inv_d * r
        p = z.clone()
        rz = float((r * z).sum().item())
        for _ in range(30):
            if rz < 1e-18:
                break
            Ap = torch.sparse.mm(A_csr, p)
            pAp = float((p * Ap).sum().item())
            if pAp <= 1e-22:
                break
            alpha = rz / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            z = inv_d * r
            rz_n = float((r * z).sum().item())
            p = z + (rz_n / max(rz, 1e-30)) * p
            rz = rz_n
        return x

    u = _jacobi_lvl(lvl, f, u, steps=smooth_steps)
    r = f - torch.sparse.mm(lvl["A"], u)
    r_c = torch.sparse.mm(lvl["Pt"], r)
    e_c = _vcycle_lvl(level + 1, hierarchy, r_c, torch.zeros_like(r_c), smooth_steps=smooth_steps)
    u = u + torch.sparse.mm(lvl["P"], e_c)
    u = _jacobi_lvl(lvl, f, u, steps=smooth_steps)
    return u


@torch.no_grad()
def solve_amg_pcg(
    hierarchy: List[Dict[str, Any]],
    f_col: torch.Tensor,
    batch_size: int = 1,
    max_iters: int = 16,
    tol: float = 1e-6,
    smooth_steps: int = 2,
    return_energies: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """
    Batched per-sample AMG-Preconditioned Conjugate Gradient (SPD exact energy descent!):
      - Applies 1 symmetric V-cycle M^{-1} as the preconditioner inside PCG.
      - Uses per-sample step sizes alpha_b, beta_b so disjoint-union batched grids converge independently!
    """
    A0 = hierarchy[0]["A"]
    N_tot = f_col.shape[0]
    N_per = N_tot // batch_size

    u = torch.zeros_like(f_col)
    r = f_col.clone()
    f_norm = torch.sqrt((f_col.view(batch_size, N_per) ** 2).sum(dim=1).clamp(min=1e-24))

    z = _vcycle_lvl(0, hierarchy, r, torch.zeros_like(r), smooth_steps=smooth_steps)
    p = z.clone()
    rz = (r.view(batch_size, N_per) * z.view(batch_size, N_per)).sum(dim=1, keepdim=True)  # (B, 1)

    energies = []
    iters_done = 0
    for it in range(1, max_iters + 1):
        iters_done = it
        Ap = torch.sparse.mm(A0, p)
        pAp = (p.view(batch_size, N_per) * Ap.view(batch_size, N_per)).sum(dim=1, keepdim=True)
        alpha = torch.where(pAp > 1e-24, rz / pAp.clamp(min=1e-24), torch.zeros_like(rz))
        alpha_flat = alpha.expand(batch_size, N_per).reshape(N_tot, 1)

        u = u + alpha_flat * p
        r = r - alpha_flat * Ap

        if return_energies:
            Au = torch.sparse.mm(A0, u)
            energies.append(float((0.5 * (u * Au).sum() - (f_col * u).sum()).item()))

        r_norm = torch.sqrt((r.view(batch_size, N_per) ** 2).sum(dim=1))
        rel_res = float((r_norm / f_norm).max().item())
        if rel_res <= tol:
            break

        z = _vcycle_lvl(0, hierarchy, r, torch.zeros_like(r), smooth_steps=smooth_steps)
        rz_new = (r.view(batch_size, N_per) * z.view(batch_size, N_per)).sum(dim=1, keepdim=True)
        beta = torch.where(rz.abs() > 1e-24, rz_new / rz.clamp(min=1e-24), torch.zeros_like(rz))
        beta_flat = beta.expand(batch_size, N_per).reshape(N_tot, 1)
        p = z + beta_flat * p
        rz = rz_new

    r_norm = torch.sqrt((r.view(batch_size, N_per) ** 2).sum(dim=1))
    rel_res = float((r_norm / f_norm).max().item())
    return u, {"iters": iters_done, "rel_res": rel_res, "energies": energies}


@torch.no_grad()
def assemble_graph_laplacian_csr(
    N: int,
    u_e: torch.Tensor,
    v_e: torch.Tensor,
    w_e: torch.Tensor,
    d_extra: torch.Tensor,
    prune_tol: float = 0.0,
) -> torch.Tensor:
    """Assemble symmetric SPD CSR matrix A = L(w_e) + diag(d_extra) from undirected edges (u_e, v_e, w_e)."""
    device = w_e.device
    dtype = w_e.dtype
    if prune_tol > 0.0:
        keep = w_e > prune_tol
        u_e, v_e, w_e = u_e[keep], v_e[keep], w_e[keep]

    u_dir = torch.cat([u_e, v_e], dim=0)
    v_dir = torch.cat([v_e, u_e], dim=0)
    w_dir = torch.cat([w_e, w_e], dim=0)

    deg = torch.zeros(N, dtype=dtype, device=device)
    if u_dir.numel() > 0:
        deg.index_add_(0, u_dir, w_dir)

    diag_idx = torch.arange(N, device=device)
    rows = torch.cat([diag_idx, u_dir], dim=0)
    cols = torch.cat([diag_idx, v_dir], dim=0)
    vals = torch.cat([deg + d_extra, -w_dir], dim=0)
    return _coo_to_csr(rows, cols, vals, (N, N))


class SparseAMGImplicitSolve(torch.autograd.Function):
    """
    Exact O(N) Implicit-Adjoint Differentiable Sparse SPD Multigrid Solve (Proposition 6).
      Inputs:
        w_e     : (E,) undirected edge conductances >= 0 (requires_grad)
        d_extra : (N,) positive diagonal pinning + stabilizer > 0 (requires_grad)
        f       : (N,) forcing vector (requires_grad)
        u_e, v_e: (E,) undirected edge endpoint indices (int64, non-diff)
    """

    @staticmethod
    def forward(
        ctx,
        w_e: torch.Tensor,
        d_extra: torch.Tensor,
        f: torch.Tensor,
        u_e: torch.Tensor,
        v_e: torch.Tensor,
        batch_size: int,
        max_iters: int,
        tol: float,
        sa_omega: float,
        max_scales: int,
        solve_f64: bool,
        prune_tol: float,
    ) -> torch.Tensor:
        orig_dtype = f.dtype
        s_dtype = torch.float64 if solve_f64 else orig_dtype
        N = f.shape[0]

        A0 = assemble_graph_laplacian_csr(
            N, u_e, v_e, w_e.detach().to(s_dtype), d_extra.detach().to(s_dtype), prune_tol=prune_tol
        )
        hierarchy, _ = build_sparse_amg_hierarchy(
            A0, max_scales=max_scales, sa_omega=sa_omega,
            max_top_nodes=max(32, 16 * batch_size),
        )
        u_col, _ = solve_amg_pcg(
            hierarchy, f.detach().to(s_dtype).unsqueeze(-1),
            batch_size=batch_size, max_iters=max_iters, tol=tol,
        )
        u_star = u_col.squeeze(-1)

        ctx.hierarchy = hierarchy
        ctx.batch_size = batch_size
        ctx.max_iters = max_iters
        ctx.tol = tol
        ctx.orig_dtype = orig_dtype
        ctx.s_dtype = s_dtype
        ctx.save_for_backward(u_star, u_e, v_e)
        return u_star.to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_u: torch.Tensor):
        u_star, u_e, v_e = ctx.saved_tensors
        g_col = grad_u.detach().to(ctx.s_dtype).unsqueeze(-1)
        lam_col, _ = solve_amg_pcg(
            ctx.hierarchy, g_col,
            batch_size=ctx.batch_size, max_iters=ctx.max_iters, tol=ctx.tol,
        )
        lam = lam_col.squeeze(-1)

        # Exact O(N) / O(E) analytical adjoint gradients of SPD quadratic energy!
        grad_w_e = -((lam[u_e] - lam[v_e]) * (u_star[u_e] - u_star[v_e])).to(ctx.orig_dtype)
        grad_d_extra = -(lam * u_star).to(ctx.orig_dtype)
        grad_f = lam.to(ctx.orig_dtype)
        return grad_w_e, grad_d_extra, grad_f, None, None, None, None, None, None, None, None, None


def build_grid_edges_2d(B: int, H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build undirected 4-neighbor edge lists (u_e, v_e) for a disjoint-union batch of B grids of size HxW."""
    N = H * W
    ys_h = torch.arange(H, device=device).unsqueeze(1).expand(H, W - 1).reshape(-1)
    xs_h = torch.arange(W - 1, device=device).unsqueeze(0).expand(H, W - 1).reshape(-1)
    u_h = ys_h * W + xs_h
    v_h = u_h + 1

    ys_v = torch.arange(H - 1, device=device).unsqueeze(1).expand(H - 1, W).reshape(-1)
    xs_v = torch.arange(W, device=device).unsqueeze(0).expand(H - 1, W).reshape(-1)
    u_v = ys_v * W + xs_v
    v_v = u_v + W

    u1 = torch.cat([u_h, u_v], dim=0)
    v1 = torch.cat([v_h, v_v], dim=0)
    if B == 1:
        return u1, v1
    offsets = (torch.arange(B, device=device) * N).unsqueeze(1)
    return (u1.unsqueeze(0) + offsets).reshape(-1), (v1.unsqueeze(0) + offsets).reshape(-1)


def build_grid_edges_3d(B: int, D: int, H: int, W: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build undirected 6-neighbor edge lists (u_e, v_e) for a disjoint-union batch of B 3D grids (D, H, W)."""
    N = D * H * W
    idx = torch.arange(N, device=device).reshape(D, H, W)
    u_x, v_x = idx[:, :, :-1].reshape(-1), idx[:, :, 1:].reshape(-1)
    u_y, v_y = idx[:, :-1, :].reshape(-1), idx[:, 1:, :].reshape(-1)
    u_z, v_z = idx[:-1, :, :].reshape(-1), idx[1:, :, :].reshape(-1)
    u1 = torch.cat([u_x, u_y, u_z], dim=0)
    v1 = torch.cat([v_x, v_y, v_z], dim=0)
    if B == 1:
        return u1, v1
    offsets = (torch.arange(B, device=device) * N).unsqueeze(1)
    return (u1.unsqueeze(0) + offsets).reshape(-1), (v1.unsqueeze(0) + offsets).reshape(-1)


class UniversalRGAMGOperator(nn.Module):
    """
    Universal Dimension-Agnostic (2D & 3D) Finite-Volume RG-EBM-SA-AMG Neural Operator (~3K Params!).

    Learns purely from raw input field x (e.g. permeability a(x) in PDEBench Darcy Flow, or noisy
    3-channel 3D heterogeneous media):
      - Local scalar permeability field c_theta(x) > 0 (finite-volume harmonic transmissivity
        T_ij = 2 * c_i * c_j / (c_i + c_j) + optional Potts phase gate)
      - Volumetric forcing density f_theta(x) (automatically scaled by cell volume h^2 in 2D,
        or h^3 in 3D, or boundary-aware pinning kappa_theta(x) for Dirichlet BCs!)
      - Solves the exact SPD discrete conservation law via O(N) Implicit-Adjoint Sparse AMG-PCG!

    Discretization-Invariant by Construction (Delta x -> 0):
      In 2D finite-volume conservation, dividing by h^(d-2) = 1 makes edge conductance T_ij O(1)
      and volumetric RHS scale as h^2 = (1/H)*(1/W); in 3D, edge conductance scales as h and
      volumetric RHS scales as h^3 (equivalently T_ij O(1) and RHS scales as h^2 in BOTH 2D & 3D!).
    """

    def __init__(
        self,
        in_ch: int = 1,
        dim: int = 32,
        mode: str = "darcy_dirichlet_box",  # "darcy_dirichlet_box" (PDEBench) or "electrode_3d"
        use_phase_gate: bool = False,
        sa_omega: float = 0.35,
        max_scales: int = 16,
        max_iters: int = 18,
        tol: float = 1e-6,
        solve_f64: bool = False,
    ):
        super().__init__()
        self.mode = mode
        self.use_phase_gate = use_phase_gate
        self.sa_omega = sa_omega
        self.max_scales = max_scales
        self.max_iters = max_iters
        self.tol = tol
        self.solve_f64 = solve_f64

        # Local permeability / conductance map c_theta(x) > 0 (strictly pointwise -> Δx -> 0 invariant!)
        self.perm_net = nn.Sequential(
            nn.Linear(in_ch, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        nn.init.constant_(self.perm_net[-1].bias, 0.0)

        # Optional harmonic vs arithmetic interface blending weight (learned!)
        # Harmonic mean = 2*a*b/(a+b) is exact for 1D series flux; arithmetic = 0.5*(a+b) for parallel.
        self.harm_logit = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

        if use_phase_gate:
            self.phase_net = nn.Sequential(
                nn.Linear(in_ch, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, 4),
            )
            nn.init.normal_(self.phase_net[-1].weight, std=0.05)
            nn.init.zeros_(self.phase_net[-1].bias)
            self.log_beta = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        if mode == "darcy_dirichlet_box":
            # Learned volumetric source density f_theta(x) + learned boundary Robin/Dirichlet stiffness!
            self.source_net = nn.Sequential(
                nn.Linear(in_ch, dim),
                nn.GELU(),
                nn.Linear(dim, 1),
            )
            # Boundary flux coupling multiplier (learns exact ghost-cell vs cell-center Dirichlet BC!)
            self.log_bc_stiff = nn.Parameter(torch.tensor(0.7, dtype=torch.float32))
        else:
            # Z_2-symmetric electrode pinning energy for interior-electrode 2D/3D PDEs (ZERO wall/BC labels!)
            self.pin_stiff_net = nn.Sequential(
                nn.Linear(in_ch * 2, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, 1),
            )
            nn.init.constant_(self.pin_stiff_net[-1].bias, -3.5)
            self.pin_val_net = nn.Sequential(
                nn.Linear(in_ch, dim),
                nn.GELU(),
                nn.Linear(dim, 1),
            )

    def _edge_transmissivity(
        self, c_flat: torch.Tensor, tokens: torch.Tensor, u_e: torch.Tensor, v_e: torch.Tensor
    ) -> torch.Tensor:
        cu, cv = c_flat[u_e], c_flat[v_e]
        t_harm = (2.0 * cu * cv) / (cu + cv + 1e-8)
        t_arith = 0.5 * (cu + cv)
        alpha = torch.sigmoid(self.harm_logit)
        w_e = alpha * t_harm + (1.0 - alpha) * t_arith
        if self.use_phase_gate:
            z = torch.tanh(self.phase_net(tokens))
            beta = F.softplus(self.log_beta) * 4.0 + 0.1
            diff = ((z[u_e] - z[v_e]) ** 2).sum(dim=-1)
            w_e = w_e * torch.exp(-beta * diff)
        return w_e

    def forward_2d(
        self,
        x: torch.Tensor,
        eps_int: float = 1e-6,
        solve_f64: Optional[bool] = None,
        max_iters: Optional[int] = None,
    ) -> torch.Tensor:
        """
        x: (B, C, H, W). Returns predicted continuous field u: (B, H, W).
        """
        B, C, H, W = x.shape
        N = H * W
        device = x.device
        tokens = x.permute(0, 2, 3, 1).reshape(B * N, C)
        u_e, v_e = build_grid_edges_2d(B, H, W, device)

        c_flat = F.softplus(self.perm_net(tokens).squeeze(-1)) + 1e-5
        w_e = self._edge_transmissivity(c_flat, tokens, u_e, v_e)

        if self.mode == "darcy_dirichlet_box":
            # Discretization-invariant cell-centered finite-volume Darcy Law on [0, 1]^2:
            #   sum_nbr T_ij (u_i - u_j) + kappa_bc_i * u_i = h^2 * f_theta(x_i)
            # Outer boundary cells have 1 (edge) or 2 (corner) faces on dOmega where u = 0!
            h2 = 1.0 / float(H * W)
            f_rhs = self.source_net(tokens).squeeze(-1) * h2

            bc_mult = torch.zeros((H, W), dtype=x.dtype, device=device)
            bc_mult[0, :] += 1.0
            bc_mult[-1, :] += 1.0
            bc_mult[:, 0] += 1.0
            bc_mult[:, -1] += 1.0
            bc_flat = bc_mult.reshape(1, N).expand(B, N).reshape(B * N)
            # Ghost-cell / half-cell Dirichlet conductance is ~2*c_i per boundary face (learned scalar!)
            bc_factor = F.softplus(self.log_bc_stiff) * 2.0
            d_extra = bc_factor * bc_flat * c_flat + eps_int
            prune_tol = 0.0
        else:
            pin_in = torch.cat([tokens, tokens ** 2], dim=-1)
            kappa = 50.0 * (F.softplus(self.pin_stiff_net(pin_in).squeeze(-1)) ** 2)
            v_pin = torch.tanh(self.pin_val_net(tokens).squeeze(-1))
            c_norm = torch.sigmoid(self.perm_net(tokens).squeeze(-1))
            d_extra = kappa + eps_int + 1e-2 * ((1.0 - c_norm) ** 2)
            f_rhs = kappa * v_pin
            prune_tol = 1e-7

        u_flat = SparseAMGImplicitSolve.apply(
            w_e, d_extra, f_rhs, u_e, v_e, B,
            self.max_iters if max_iters is None else max_iters,
            self.tol, self.sa_omega, self.max_scales,
            self.solve_f64 if solve_f64 is None else solve_f64,
            prune_tol,
        )
        return u_flat.reshape(B, H, W)

    def forward_3d(
        self,
        x: torch.Tensor,
        eps_int: float = 1e-6,
        solve_f64: Optional[bool] = None,
        max_iters: Optional[int] = None,
    ) -> torch.Tensor:
        """
        x: (B, C, D, H, W). Returns predicted 3D continuous field u: (B, D, H, W).
        """
        B, C, D, H, W = x.shape
        N = D * H * W
        device = x.device
        tokens = x.permute(0, 2, 3, 4, 1).reshape(B * N, C)
        u_e, v_e = build_grid_edges_3d(B, D, H, W, device)

        if self.mode == "darcy_dirichlet_box":
            c_flat = F.softplus(self.perm_net(tokens).squeeze(-1)) + 1e-5
            w_e = self._edge_transmissivity(c_flat, tokens, u_e, v_e)
            h2 = 1.0 / float(round(N ** (2.0 / 3.0)))
            f_rhs = self.source_net(tokens).squeeze(-1) * h2

            bc_mult = torch.zeros((D, H, W), dtype=x.dtype, device=device)
            bc_mult[0, :, :] += 1.0
            bc_mult[-1, :, :] += 1.0
            bc_mult[:, 0, :] += 1.0
            bc_mult[:, -1, :] += 1.0
            bc_mult[:, :, 0] += 1.0
            bc_mult[:, :, -1] += 1.0
            bc_flat = bc_mult.reshape(1, N).expand(B, N).reshape(B * N)
            bc_factor = F.softplus(self.log_bc_stiff) * 2.0
            d_extra = bc_factor * bc_flat * c_flat + eps_int
            prune_tol = 0.0
        else:
            # Electrode 3D heterogeneous media (smooth sigmoid conductance + Potts phase gate!)
            c_flat = torch.sigmoid(self.perm_net(tokens).squeeze(-1))
            w_e = self._edge_transmissivity(c_flat, tokens, u_e, v_e)
            pin_in = torch.cat([tokens, tokens ** 2], dim=-1)
            kappa = 50.0 * (F.softplus(self.pin_stiff_net(pin_in).squeeze(-1)) ** 2)
            v_pin = torch.tanh(self.pin_val_net(tokens).squeeze(-1))
            d_extra = kappa + eps_int + 1e-2 * ((1.0 - c_flat) ** 2)
            f_rhs = kappa * v_pin
            prune_tol = 1e-7

        u_flat = SparseAMGImplicitSolve.apply(
            w_e, d_extra, f_rhs, u_e, v_e, B,
            self.max_iters if max_iters is None else max_iters,
            self.tol, self.sa_omega, self.max_scales,
            self.solve_f64 if solve_f64 is None else solve_f64,
            prune_tol,
        )
        return u_flat.reshape(B, D, H, W)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if x.ndim == 4:
            return self.forward_2d(x, **kwargs)
        elif x.ndim == 5:
            return self.forward_3d(x, **kwargs)
        raise ValueError(f"Expected 4D (2D grid) or 5D (3D grid) tensor, got {x.shape}")
