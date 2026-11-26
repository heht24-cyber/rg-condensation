"""
True Continuum-Limit / Discretization-Invariance Test (dx -> 0)!

Constructs continuous 2D physical domains on [0, 1]^2 (chambers, curved walls, narrow channels,
and disconnected cavities), then discretizes the EXACT SAME continuous geometry at three
progressive resolutions:
  - Coarse: 16x16 (dx = 1/16, the ONLY scale seen during training!)
  - Medium: 32x32 (dx = 1/32, 2x finer)
  - Fine:   64x64 (dx = 1/64, 4x finer)

Tests whether each architecture (ZERO retraining!) converges smoothly to the true continuum
solution as dx -> 0, directly answering: "Can a discrete computer architecture exhibit true
continuum-limit behavior?"
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data.bottleneck_world import _bfs_distances, _make_distractor_field
from train_eval_2d import make_2d_model


def sample_continuous_world(world_id: int, size: int, obs_noise_std: float = 0.08):
    """
    Deterministic continuous geometry on [0, 1]^2 sampled at resolution `size x size`.
    Each world has multiple chambers separated by thin walls + narrow doorways + an isolated cavity!
    """
    rng = np.random.default_rng(1000 + world_id)
    # Build continuous signed-distance-like geometry on [0, 1]^2
    ys = (np.arange(size) + 0.5) / size
    xs = (np.arange(size) + 0.5) / size
    Y, X = np.meshgrid(ys, xs, indexing="ij")

    # Start open everywhere inside outer boundary
    open_mask = np.ones((size, size), dtype=np.uint8)

    # Random continuous vertical and horizontal dividing walls with narrow doorways
    w_thick = max(1.0 / size, 0.045)  # thin wall, ~1-2 pixels at 16x16, crisp at 32 & 64!
    vx = rng.uniform(0.32, 0.68)
    hy = rng.uniform(0.32, 0.68)

    # Vertical wall along X ~ vx, with a doorway near door_y (ONLY open on 50% of worlds -> disconnected test!)
    v_wall = np.abs(X - vx) < (w_thick * 0.6)
    h_wall = np.abs(Y - hy) < (w_thick * 0.6)

    # Doorway in horizontal wall (left side) so top-left connects to bottom-left
    door_h_x = rng.uniform(0.10, vx - 0.10)
    h_wall = h_wall & (np.abs(X - door_h_x) > 0.07)

    # Doorway in vertical wall (bottom side): present on even worlds (connected), sealed on odd worlds (disconnected!)
    connected_right = (world_id % 2 == 0)
    if connected_right:
        door_v_y = rng.uniform(hy + 0.08, 0.90)
        v_wall = v_wall & (np.abs(Y - door_v_y) > 0.07)

    # Add an isolated circular/elliptical island wall in one quadrant for curved continuum geometry!
    cx, cy = rng.uniform(vx + 0.14, 0.85), rng.uniform(0.14, hy - 0.10)
    rad = rng.uniform(0.08, 0.13)
    ring = (np.abs(np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) - rad) < w_thick * 0.65)

    open_mask[v_wall | h_wall | ring] = 0

    # Fixed physical source S in top-left quadrant & probe T in top-right quadrant
    sy, sx = int(0.15 * size), int(0.15 * size)
    ty, tx = int(0.82 * size), int(0.85 * size)
    open_mask[sy, sx] = 1
    open_mask[ty, tx] = 1

    dist = _bfs_distances(open_mask, (sy, sx))
    reachable = (dist >= 0).astype(np.float32)

    rng_noise = np.random.default_rng(5000 + world_id * 100 + size)
    noisy_perm = open_mask.astype(np.float32) + rng_noise.normal(0.0, obs_noise_std, size=(size, size)).astype(np.float32)
    src = np.zeros((size, size), dtype=np.float32)
    src[sy, sx] = 1.0
    distractor = _make_distractor_field(size, rng_noise)
    x = np.stack([noisy_perm, src, distractor], axis=0)
    return x, reachable, open_mask, (sy, sx), (ty, tx)


@torch.no_grad()
def run_continuum_test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path("results/checkpoints")
    models = {}
    for name in ("unet", "resnet", "transformer", "rg_2d"):
        m = make_2d_model(name).to(device)
        m.load_state_dict(torch.load(ckpt_dir / f"2d_{name}.pt", map_location=device, weights_only=True))
        m.eval()
        models[name] = m

    sizes = [16, 32, 64]
    n_worlds = 24
    summary = {name: {} for name in models}

    print("=== CONTINUUM-LIMIT / DISCRETIZATION-INVARIANCE TEST (dx = 1/16 -> 1/32 -> 1/64) ===")
    for sz in sizes:
        for name, m in models.items():
            tp = fp = fn = probe_ok = 0
            for wid in range(n_worlds):
                x_np, y_np, om, (sy, sx), (ty, tx) = sample_continuous_world(wid, sz)
                xb = torch.from_numpy(x_np[None]).to(device)
                pr = (m(xb)[0] > 0.0).cpu().numpy().astype(np.float32)
                m_open = om > 0
                tp += int(((pr == 1) & (y_np == 1) & m_open).sum())
                fp += int(((pr == 1) & (y_np == 0) & m_open).sum())
                fn += int(((pr == 0) & (y_np == 1) & m_open).sum())
                if pr[ty, tx] == y_np[ty, tx]:
                    probe_ok += 1
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            p_acc = probe_ok / n_worlds
            summary[name][str(sz)] = {"open_f1": f1, "probe_acc": p_acc}
        print(
            f"  Resolution {sz:2d}x{sz:2d} (dx=1/{sz:2d}): "
            + " | ".join(
                f"{n}: F1={summary[n][str(sz)]['open_f1']*100:5.1f}% Probe={summary[n][str(sz)]['probe_acc']*100:5.1f}%"
                for n in models
            )
        )

    with open("results/results_2d_continuum.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Visual proof: ONE continuous disconnected world (wid=1) rendered at 16x16, 32x32, 64x64
    wid = 1
    fig, axes = plt.subplots(3, 5, figsize=(15.5, 9.5))
    col_names = ["Ground Truth\n(Same [0,1]^2 World)", "U-Net\n(Blur)", "Local ResNet\n(Micro)", "2D Transformer\n(Flat Attn)", "RG-Condense2D\n(Ours, 42K)"]
    for row_i, sz in enumerate(sizes):
        x_np, y_np, om, (sy, sx), (ty, tx) = sample_continuous_world(wid, sz)
        xb = torch.from_numpy(x_np[None]).to(device)

        # Col 0: Ground truth
        ax = axes[row_i, 0]
        rgb = np.zeros((sz, sz, 3), dtype=np.float32)
        rgb[om == 1] = [0.22, 0.25, 0.30]
        rgb[y_np > 0.5] = [0.15, 0.85, 0.95]
        ax.imshow(rgb)
        ax.scatter([sx], [sy], c="#00ff00", s=55, marker="*", edgecolors="black", linewidths=0.7)
        ax.scatter([tx], [ty], c="#ff2222", s=40, marker="X", edgecolors="black", linewidths=0.7)
        ax.set_ylabel(f"dx = 1/{sz}\n({sz}x{sz})", fontsize=10.5, fontweight="bold")
        if row_i == 0:
            ax.set_title(col_names[0], fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

        for col_i, name in enumerate(("unet", "resnet", "transformer", "rg_2d")):
            ax = axes[row_i, col_i + 1]
            pr = torch.sigmoid(models[name](xb)[0]).cpu().numpy()
            bin_pr = (pr > 0.5).astype(np.float32)
            m_open = om > 0
            tp = ((bin_pr == 1) & (y_np == 1) & m_open).sum()
            fp = ((bin_pr == 1) & (y_np == 0) & m_open).sum()
            fn = ((bin_pr == 0) & (y_np == 1) & m_open).sum()
            f1 = 2 * tp / max(1, 2 * tp + fp + fn) * 100.0
            ax.imshow(pr, cmap="viridis", vmin=0.0, vmax=1.0)
            ax.scatter([sx], [sy], c="#00ff00", s=45, marker="*", edgecolors="black", linewidths=0.6)
            ax.scatter([tx], [ty], c="#ff2222", s=35, marker="X", edgecolors="black", linewidths=0.6)
            if row_i == 0:
                ax.set_title(
                    col_names[col_i + 1],
                    fontsize=10,
                    fontweight="bold",
                    color=("#1a7f1a" if name == "rg_2d" else "black"),
                )
            ax.set_xlabel(f"F1 = {f1:.1f}%", fontsize=9, fontweight=("bold" if name == "rg_2d" else "normal"))
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Continuum-Limit Discretization Invariance (dx -> 0) on an Unseen Curved-Cavity [0,1]^2 World\n"
        "(Zero Retraining: All Models Trained ONLY on 16x16 Random Mazes!)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out_p = Path("results/fig6_continuum_limit.png")
    plt.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved continuum-limit figure to {out_p}")


if __name__ == "__main__":
    run_continuum_test()
