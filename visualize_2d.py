"""
Publication-quality 2D visualizations for RG-CondenseNet vs Baselines:
1. fig3_2d_scale_extrapolation.png : Zero-shot 16x16 -> 32x32 -> 64x64 Probe Acc & Open F1 curves.
2. fig4_2d_anatomy_and_rg_flow.png : Side-by-side predictions on unseen 32x32/64x64 bottleneck grid
   + Emergent phase-boundary coupling field W^(0) + Recursive Macro Condensation Domains &
   Galerkin Renormalized Macro Skeleton Graph across RG scales!
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data.bottleneck_world import build_dataset
from train_eval_2d import make_2d_model


MODEL_META_2D = {
    "unet": ("U-Net (Geometric Blur)", "#d62728", "s", "--"),
    "resnet": ("Local ResNet (Micro Horizon)", "#ff7f0e", "^", "-."),
    "transformer": ("2D Transformer (Flat Attn)", "#9467bd", "D", ":"),
    "deep_think": ("DeepThinking2D (96-Iter Recur)", "#1f77b4", "v", "--"),
    "rg_2d": ("RG-Condense2D (Ours)", "#2ca02c", "o", "-"),
}


def plot_2d_extrapolation(results_dir: Path, out_path: Path) -> None:
    p = results_dir / "results_2d_bottleneck.json"
    if not p.exists():
        print("No 2D results JSON yet.")
        return
    with open(p, "r", encoding="utf-8") as f:
        res_list = json.load(f)

    sizes = [16, 32, 64]
    x_pos = np.arange(len(sizes))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    metrics = [
        ("far_probe_acc", "Far-Point S->T Connectivity Acc (%, 50/50 Balanced)", True),
        ("open_f1", "Reachable Territory F1 over Open Cells (%)", False),
    ]

    for col, (mkey, ylabel, show_chance) in enumerate(metrics):
        ax = axes[col]
        for r in res_list:
            m = r["model"]
            label, color, marker, ls = MODEL_META_2D.get(m, (m, "gray", "o", "-"))
            ys = [r["eval"][str(sz)][mkey] * 100.0 for sz in sizes]
            lw = 3.0 if m == "rg_2d" else 2.0
            ms = 9 if m == "rg_2d" else 6.5
            z = 10 if m == "rg_2d" else 5
            ax.plot(
                x_pos,
                ys,
                label=f"{label} ({r['params']//1000}K)",
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=lw,
                markersize=ms,
                zorder=z,
            )
            if m == "rg_2d":
                for xi, yi in zip(x_pos, ys):
                    ax.annotate(
                        f"{yi:.1f}%",
                        (xi, yi),
                        textcoords="offset points",
                        xytext=(0, 8),
                        ha="center",
                        fontsize=9.5,
                        fontweight="bold",
                        color=color,
                    )
        if show_chance:
            ax.axhline(50.0, color="#666666", linestyle=":", linewidth=1.2)
            ax.text(2.02, 51.5, "Chance (50%)", fontsize=8.5, color="#555555", ha="right")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(["16x16\n(Train, N=256)", "32x32\n(4x Zero-Shot, N=1024)", "64x64\n(16x Zero-Shot, N=4096)"])
        ax.set_ylim(0, 108)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.set_title(
            "2D Bottleneck Crucible: Zero-Shot Scale Extrapolation"
            if col == 0
            else "2D Reachable Component Fidelity (Blur vs Sharpness)",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved 2D extrapolation chart to {out_path}")


@torch.no_grad()
def plot_2d_anatomy(results_dir: Path, out_path: Path, size: int = 32, seed: int = 777) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_dataset(n_samples=16, size=size, seed=seed)
    # Pick a dramatic DISCONNECTED 1-pixel-cut sample where ~30%-70% of open cells are reachable
    # (exposes the U-Net/Transformer "predict all open = reachable" blur failure visually!)
    idx = 0
    best_score = -1.0
    for i in range(len(ds["probe_connected"])):
        if ds["probe_connected"][i] < 0.5:
            open_cnt = max(1, ds["open_mask"][i].sum())
            reach_ratio = ds["reachable"][i].sum() / open_cnt
            # Ideal balance: ~45% reachable, ~55% severed by the 1-pixel cut
            score = 1.0 - abs(reach_ratio - 0.45)
            if score > best_score:
                best_score = score
                idx = i

    x = torch.from_numpy(ds["x"][idx : idx + 1]).to(device)
    y_true = ds["reachable"][idx]
    open_mask = ds["open_mask"][idx]
    sy, sx = int(ds["source_yx"][idx, 0]), int(ds["source_yx"][idx, 1])
    ty, tx = int(ds["probe_yx"][idx, 0]), int(ds["probe_yx"][idx, 1])

    ckpt_dir = results_dir / "checkpoints"
    preds = {}
    rg_trace = None
    for name in ("unet", "resnet", "transformer", "rg_2d"):
        p = ckpt_dir / f"2d_{name}.pt"
        if not p.exists():
            continue
        m = make_2d_model(name).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        if name == "rg_2d":
            logits, rg_trace = m(x, return_trace=True)
        else:
            logits = m(x)
        preds[name] = torch.sigmoid(logits)[0].cpu().numpy()

    fig, axes = plt.subplots(2, 5, figsize=(16.8, 8.6))

    # --- ROW 0: Input / Ground Truth / Baselines / RG-Condense2D ---
    ax = axes[0, 0]
    ax.imshow(ds["x"][idx, 0], cmap="gray", vmin=-0.3, vmax=1.3)
    ax.scatter([sx], [sy], c="#00ff00", s=70, marker="*", edgecolors="black", linewidths=0.8, label="Source S")
    ax.scatter([tx], [ty], c="#ff2222", s=55, marker="X", edgecolors="black", linewidths=0.8, label="Probe T")
    ax.set_title(f"Noisy Input ({size}x{size})\n(Trained ONLY on 16x16)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.85)
    ax.axis("off")

    ax = axes[0, 1]
    # Overlay true walls in dark charcoal and reachable component in bright cyan
    rgb = np.zeros((size, size, 3), dtype=np.float32)
    rgb[open_mask == 1] = [0.22, 0.25, 0.30]  # unreachable open rooms
    rgb[y_true > 0.5] = [0.15, 0.85, 0.95]    # reachable component
    ax.imshow(rgb)
    ax.scatter([sx], [sy], c="#00ff00", s=70, marker="*", edgecolors="black", linewidths=0.8)
    ax.scatter([tx], [ty], c="#ff2222", s=55, marker="X", edgecolors="black", linewidths=0.8)
    ax.set_title("Ground Truth\n(Cyan = Reachable)", fontsize=9.5, fontweight="bold")
    ax.axis("off")

    for col_i, name in enumerate(("unet", "transformer", "rg_2d")):
        ax = axes[0, 2 + col_i]
        if name in preds:
            pr = preds[name]
            bin_pr = (pr > 0.5).astype(np.float32)
            # F1 on this grid
            om = open_mask > 0
            tp = ((bin_pr == 1) & (y_true == 1) & om).sum()
            fp = ((bin_pr == 1) & (y_true == 0) & om).sum()
            fn = ((bin_pr == 0) & (y_true == 1) & om).sum()
            f1 = 2 * tp / max(1, 2 * tp + fp + fn) * 100.0
            ax.imshow(pr, cmap="viridis", vmin=0.0, vmax=1.0)
            ax.scatter([sx], [sy], c="#00ff00", s=60, marker="*", edgecolors="black", linewidths=0.7)
            ax.scatter([tx], [ty], c="#ff2222", s=45, marker="X", edgecolors="black", linewidths=0.7)
            short = MODEL_META_2D[name][0].split(" (")[0]
            ax.set_title(
                f"{short}\n(F1={f1:.1f}%, T={'OK' if bin_pr[ty, tx]==y_true[ty, tx] else 'FAIL'})",
                fontsize=9.5,
                fontweight=("bold" if name == "rg_2d" else "normal"),
                color=("#1a7f1a" if name == "rg_2d" else "black"),
            )
        ax.axis("off")

    # --- ROW 1: Emergent Physics Inside RG-Condense2D ---
    if rg_trace is not None:
        # Col 0: ResNet prediction for completeness
        ax = axes[1, 0]
        if "resnet" in preds:
            pr = preds["resnet"]
            bin_pr = (pr > 0.5).astype(np.float32)
            om = open_mask > 0
            tp = ((bin_pr == 1) & (y_true == 1) & om).sum()
            fp = ((bin_pr == 1) & (y_true == 0) & om).sum()
            fn = ((bin_pr == 0) & (y_true == 1) & om).sum()
            f1 = 2 * tp / max(1, 2 * tp + fp + fn) * 100.0
            ax.imshow(pr, cmap="viridis", vmin=0.0, vmax=1.0)
            ax.scatter([sx], [sy], c="#00ff00", s=60, marker="*", edgecolors="black", linewidths=0.7)
            ax.scatter([tx], [ty], c="#ff2222", s=45, marker="X", edgecolors="black", linewidths=0.7)
            ax.set_title(
                f"Local ResNet (Micro)\n(F1={f1:.1f}%, T={'OK' if bin_pr[ty, tx]==y_true[ty, tx] else 'FAIL'})",
                fontsize=9.5,
            )
        ax.axis("off")

        # Col 1: Emergent local coupling degree field sum_j W^(0)_ij (shows discovered 1-pixel phase walls!)
        W0 = rg_trace["W0"][0].cpu().numpy()  # (N, N)
        deg0 = W0.sum(axis=-1).reshape(size, size)
        ax = axes[1, 1]
        ax.imshow(deg0, cmap="magma")
        ax.set_title("Emergent Coupling Field W^(0)\n(Zero Wall Supervision!)", fontsize=9.5, fontweight="bold")
        ax.axis("off")

        # Cols 2, 3, 4: Dynamic Condensation Domains at early, mid, and top RG scales!
        P_list = [P[0].cpu().numpy() for P in rg_trace["P_list"]]
        W_list = [W[0].cpu().numpy() for W in rg_trace["W_list"]]
        n_scales = len(P_list)
        if n_scales >= 1:
            pick_scales = sorted(set([0, n_scales // 2, n_scales - 1]))
            while len(pick_scales) < 3:
                pick_scales.append(n_scales - 1)
            pick_scales = pick_scales[:3]

            # Precompute cumulative pixel->macro assignment matrix C_s = P_0 @ P_1 @ ... @ P_s
            cum_P = []
            cur = np.eye(size * size, dtype=np.float32)
            for P_s in P_list:
                cur = cur @ P_s
                cum_P.append(cur)

            rng_col = np.random.default_rng(7)
            palette = rng_col.uniform(0.15, 0.95, size=(size * size + 10, 3))

            for plot_i, s_idx in enumerate(pick_scales):
                ax = axes[1, 2 + plot_i]
                C_mat = cum_P[s_idx]  # (N0, M_s)
                M_s = C_mat.shape[1]
                assign = C_mat.argmax(axis=1).reshape(size, size)
                dom_img = palette[assign]
                # Darken ground-truth walls slightly so we can verify zero wall-tunneling visually!
                dom_img[open_mask == 0] *= 0.25
                ax.imshow(dom_img)

                # Overlay Galerkin renormalized macro edges W^(s+1) > 0.5 between open-domain centroids
                W_s = W_list[s_idx + 1]
                ys_grid, xs_grid = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
                centroids = {}
                for m_id in range(M_s):
                    mask_m = (assign == m_id) & (open_mask == 1)
                    if mask_m.sum() >= 1:
                        centroids[m_id] = (ys_grid[mask_m].mean(), xs_grid[mask_m].mean())
                if M_s <= 180:
                    for u in centroids:
                        for v in centroids:
                            if u < v and W_s[u, v] > 0.5:
                                y1, x1 = centroids[u]
                                y2, x2 = centroids[v]
                                ax.plot([x1, x2], [y1, y2], color="white", linewidth=0.9, alpha=0.75)
                if M_s <= 80:
                    for u, (yc, xc) in centroids.items():
                        ax.scatter([xc], [yc], c="white", s=14, edgecolors="black", linewidths=0.4, zorder=5)

                ax.set_title(
                    f"RG Scale s={s_idx + 1}/{n_scales}\n({size*size} -> {M_s} Macro Entities)",
                    fontsize=9.5,
                    fontweight="bold",
                )
                ax.axis("off")

    fig.suptitle(
        f"2D Zero-Shot {size}x{size} Extrapolation on 1-Pixel-Cut Topology & Emergent RG Skeleton (Trained ONLY on 16x16)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    plt.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.89, hspace=0.26, wspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved 2D anatomy & RG skeleton figure to {out_path}")


if __name__ == "__main__":
    res_dir = Path("results")
    plot_2d_extrapolation(res_dir, res_dir / "fig3_2d_scale_extrapolation.png")
    if (res_dir / "checkpoints" / "2d_rg_2d.pt").exists():
        plot_2d_anatomy(res_dir, res_dir / "fig4_2d_rg_skeleton_32x32.png", size=32)
        plot_2d_anatomy(res_dir, res_dir / "fig5_2d_rg_skeleton_64x64.png", size=64)
