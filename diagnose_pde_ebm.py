"""
Physics Autopsy of trained RG-EBM-AMG (`results/checkpoints/pde_rg_ebm_amg.pt`):
Separates Hypothesis A (AMG solver convergence: 24 V-cycles vs Exact A^-1 f vs Smoothed Aggregation)
from Hypothesis B (Spurious Mass Gap / Helmholtz Screening Length xi = 1/sqrt(kappa_bg + eps))!
"""
import numpy as np
import torch
import torch.nn.functional as F

from exp_2d_harmonic_pde import build_pde_dataset
from exp_2d_rg_ebm_amg import RGEBMAMG


@torch.no_grad()
def autopsy():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = RGEBMAMG(in_ch=3, dim=32, max_scales=12, n_vcycles=24).to(device).eval()
    m.load_state_dict(torch.load("results/checkpoints/pde_rg_ebm_amg.pt", map_location=device, weights_only=True))

    eps = float((F.softplus(m.eps_raw) * 1e-2 + 1e-4).item())
    print(f"Learned vacuum eps = {eps:.6e} (screening length xi_eps = {1.0 / np.sqrt(eps):.1f} px)")

    for sz, n_s in [(16, 40), (32, 20), (64, 12)]:
        ds = build_pde_dataset(n_s, sz, seed=100 + sz)
        x = torch.from_numpy(ds["x"]).to(device)
        u_gt = ds["u"]
        om = ds["open_mask"] > 0

        # Inspect learned physics fields on batch
        r2_vc24_list, r2_sa6_list, r2_exact_list = [], [], []
        k_int_vals, k_bc_vals, w_oo_vals, w_ow_vals, w_ww_vals = [], [], [], [], []
        pr_vc24, pr_exact = [], []

        for i in range(n_s):
            xi = x[i : i + 1]
            B, C, H, W = xi.shape
            N = H * W
            tokens = xi.permute(0, 2, 3, 1).reshape(B, N, C)

            W0 = m._build_W0(tokens, H, W)
            kappa = F.softplus(m.pin_stiff_net(tokens)).squeeze(-1) * 5.0
            v_pin = torch.tanh(m.pin_val_net(tokens)).squeeze(-1)
            eps_t = F.softplus(m.eps_raw) * 1e-2 + 1e-4

            deg0 = W0.sum(dim=-1)
            A = torch.diag_embed(deg0 + kappa + eps_t) - W0
            f = kappa * v_pin

            # Exact solution of the LEARNED energy functional u* = A_theta^-1 f_theta!
            u_star = torch.linalg.solve(A[0], f[0]).reshape(H, W).cpu().numpy()
            pr_exact.append(u_star)

            # 24 V-cycle solution
            u_vc = m(xi)[0].cpu().numpy()
            pr_vc24.append(u_vc)

            # Collect physical diagnostics on open interior vs BC pixels
            bc_mask = np.abs(ds["x"][i, 1]) > 0.5
            open_int = (ds["open_mask"][i] > 0) & (~bc_mask)
            kap_np = kappa[0].reshape(H, W).cpu().numpy()
            if open_int.any():
                k_int_vals.append(float(np.median(kap_np[open_int])))
            if bc_mask.any():
                k_bc_vals.append(float(np.median(kap_np[bc_mask])))

            # Sample horizontal neighbor edge conductances
            W0_np = W0[0].cpu().numpy()
            om_flat = (ds["open_mask"][i] > 0).reshape(-1)
            for y_c in range(H):
                for x_c in range(W - 1):
                    idx1, idx2 = y_c * W + x_c, y_c * W + x_c + 1
                    wv = W0_np[idx1, idx2]
                    if om_flat[idx1] and om_flat[idx2]:
                        w_oo_vals.append(wv)
                    elif om_flat[idx1] != om_flat[idx2]:
                        w_ow_vals.append(wv)
                    else:
                        w_ww_vals.append(wv)

        pr_vc24 = np.stack(pr_vc24, axis=0)
        pr_exact = np.stack(pr_exact, axis=0)
        mse_vc = float(np.mean((pr_vc24[om] - u_gt[om]) ** 2))
        mse_ex = float(np.mean((pr_exact[om] - u_gt[om]) ** 2))
        var_u = float(np.var(u_gt[om]))
        r2_vc = (1.0 - mse_vc / var_u) * 100.0
        r2_ex = (1.0 - mse_ex / var_u) * 100.0
        solver_gap = float(np.mean((pr_vc24[om] - pr_exact[om]) ** 2))

        k_med = float(np.mean(k_int_vals))
        print(
            f"\nGrid {sz:2d}x{sz:2d}:\n"
            f"  24 V-Cycle R2 = {r2_vc:6.2f}% (MSE={mse_vc:.5f})\n"
            f"  EXACT A^-1 f  = {r2_ex:6.2f}% (MSE={mse_ex:.5f}) | Solver Gap MSE(vc24 - exact) = {solver_gap:.6f}\n"
            f"  Interior mass kappa_int (median) = {k_med:.5e}  -> xi_kappa = {1.0/np.sqrt(max(k_med,1e-12)):.1f} px!\n"
            f"  Dirichlet BC  kappa_bc  (median) = {float(np.mean(k_bc_vals)):.3f}\n"
            f"  Edge W0: open-open={float(np.mean(w_oo_vals)):.4f} | open-wall={float(np.mean(w_ow_vals)):.5f} | wall-wall={float(np.mean(w_ww_vals)):.5f}"
        )


if __name__ == "__main__":
    autopsy()
