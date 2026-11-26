"""
Physics check: separates Bayes-irreducible 4.2-sigma Gaussian pixel flips along 11,651-step
1-pixel corridors from true architectural topological generalization on 128x128 & 256x256!
(Continuous multi-frequency distractor waves remain 100% ON; only sensor noise sigma -> 0.0!)
"""
import torch
import numpy as np
from exp_2d_sparse_scaling import build_ultra_dataset, eval_predictions
from models.rg_condense_sparse import RGCondenseSparse2D

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = RGCondenseSparse2D(in_ch=3, dim=48, num_heads=4, max_scales=24, top_steps=2).to(device).eval()
m.load_state_dict(torch.load("results/checkpoints/2d_rg_2d.pt", map_location=device, weights_only=True))

print("=== Clean-Sensor (sigma=0.0, Full Distractor Field ON!) Zero-Shot 128x128 & 256x256 ===")
with torch.no_grad():
    for sz, n_s, sd in [(64, 40, 1003), (128, 24, 1004), (256, 10, 1005)]:
        ds = build_ultra_dataset(n_samples=n_s, size=sz, seed=sd, obs_noise_std=0.0)
        lgs = [m.forward_single(torch.from_numpy(ds["x"][i]).to(device)).cpu().numpy() for i in range(n_s)]
        res = eval_predictions(np.stack(lgs, axis=0), ds)
        print(
            f"  {sz:3d}x{sz:3d} (geo_max={res['max_geodesic']:5d} steps) | "
            f"Probe={res['probe_acc']*100:5.1f}% | F1={res['f1']*100:6.2f}% | "
            f"EXACT WHOLE-GRID={res['exact_grid']*100:5.1f}% | Leak={res['leak_rate']*100:.3f}%"
        )
