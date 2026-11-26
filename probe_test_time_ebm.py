"""Test-Time System-2 Energy Minimization Scaling Probe on 2,857-param RG-EBM-AMG (ZERO retraining!)."""
import numpy as np
import torch
from exp_2d_harmonic_pde import build_pde_dataset
from exp_2d_rg_ebm_amg import RGEBMAMG

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = RGEBMAMG(in_ch=3, dim=32, max_scales=12, n_vcycles=3).to(device)
m.load_state_dict(torch.load("results/checkpoints/pde_rg_ebm_amg.pt", map_location=device, weights_only=True))
m.eval()

eval_sets = {
    16: build_pde_dataset(160, 16, seed=142),
    32: build_pde_dataset(80, 32, seed=242),
    64: build_pde_dataset(32, 64, seed=342),
}

print("=== TEST-TIME COMPUTE SCALING (Zero Retraining! Same 2,857-param checkpoint!) ===")
with torch.no_grad():
    for vc in (1, 3, 6, 12, 24):
        m.n_vcycles = vc
        line = f"  V-Cycles = {vc:2d} | "
        parts = []
        for sz, ds in eval_sets.items():
            bs = 32 if sz <= 16 else (8 if sz <= 32 else 1)
            preds = []
            for st in range(0, len(ds["x"]), bs):
                preds.append(m(torch.from_numpy(ds["x"][st:st+bs]).to(device)).cpu().numpy())
            pr = np.concatenate(preds, axis=0)
            om = ds["open_mask"] > 0
            mse = float(np.mean((pr[om] - ds["u"][om]) ** 2))
            r2 = 1.0 - mse / max(float(np.var(ds["u"][om])), 1e-8)
            parts.append(f"{sz}x{sz}: R2={r2*100:5.1f}% (MSE={mse:.4f})")
        print(line + " | ".join(parts))
