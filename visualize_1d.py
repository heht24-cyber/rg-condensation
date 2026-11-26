"""
Publication-quality visualization for 1D Dynamic Condensation vs Baselines across
Polarity, Non-Abelian S_3, and Non-Solvable S_5 (120 classes!).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from data.seq_crucible_1d import build_1d_dataset
from train_eval_1d import make_model


MODEL_META = {
    "unet": ("U-Net (Geometric Blur)", "#d62728", "s", "--"),
    "resnet": ("Local ResNet (Micro Horizon)", "#ff7f0e", "^", "-."),
    "transformer": ("RoPE Transformer (Flat Attn)", "#9467bd", "D", ":"),
    "ssm": ("Diagonal SSM (Commutative)", "#1f77b4", "v", "--"),
    "rg_condense": ("RG-Condense v2 (Cayley)", "#7f7f7f", "P", ":"),
    "rg_lie": ("RG-Condense Lie (Ours)", "#2ca02c", "o", "-"),
}


def plot_extrapolation_curves(results_dir: Path, out_path: Path) -> None:
    tasks = []
    for t in ("polarity", "s3", "s5"):
        p = results_dir / f"results_1d_{t}.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                tasks.append((t, json.load(f)))

    if not tasks:
        print("No results JSON found yet.")
        return

    fig, axes = plt.subplots(1, len(tasks), figsize=(6.0 * len(tasks), 5.0), squeeze=False)
    lengths = [32, 128, 512]
    x_pos = np.arange(len(lengths))

    titles = {
        "polarity": "Task 1: Noisy Segmented Polarity\n(3 classes | Train L=32 -> Zero-Shot)",
        "s3": "Task 2: Non-Abelian S3 Group\n(6 classes | Train L=32 -> Zero-Shot)",
        "s5": "Task 3: Non-Solvable S5 Group\n(120 classes | Breaks TC0, SSM & SO(3)!)",
    }
    chances = {"polarity": 50.0, "s3": 16.7, "s5": 0.83}

    for col, (task_name, res_list) in enumerate(tasks):
        ax = axes[0, col]
        chance = chances[task_name]
        # Prefer showing the 4 baselines + rg_lie (and rg_condense if rg_lie absent)
        has_lie = any(r["model"] == "rg_lie" for r in res_list)
        show_models = ["unet", "resnet", "transformer", "ssm", "rg_lie" if has_lie else "rg_condense"]

        for r in res_list:
            m = r["model"]
            if m not in show_models:
                continue
            label, color, marker, ls = MODEL_META.get(m, (m, "gray", "o", "-"))
            ys = [r["eval"][str(L)]["hard_acc"] * 100.0 for L in lengths]
            is_ours = m in ("rg_lie", "rg_condense")
            ax.plot(
                x_pos,
                ys,
                label=f"{label} ({r['params']//1000}K)",
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=(3.0 if is_ours else 2.0),
                markersize=(9 if is_ours else 6.5),
                zorder=(10 if is_ours else 5),
            )
            if is_ours:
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

        ax.axhline(chance, color="#666666", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.text(2.02, chance + 1.8, f"Chance ({chance:.1f}%)", fontsize=8.5, color="#555555", ha="right")

        ax.set_xticks(x_pos)
        ax.set_xticklabels(["L = 32\n(Train)", "L = 128\n(4x Zero-Shot)", "L = 512\n(16x Zero-Shot)"])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Long-Range Probe Accuracy (%)" if col == 0 else "", fontsize=11)
        ax.set_title(titles[task_name], fontsize=11.0, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved 1D extrapolation chart to {out_path}")


@torch.no_grad()
def plot_skeleton_and_predictions(
    task: str,
    results_dir: Path,
    out_path: Path,
    length: int = 128,
    seed: int = 999,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = build_1d_dataset(n_samples=8, length=length, task=task, seed=seed)
    num_classes = int(ds["num_classes"])
    idx = 0
    x = torch.from_numpy(ds["x"][idx : idx + 1]).to(device)
    y_true = ds["y"][idx]
    toks = ds["tokens"][idx]
    barriers = ds["barriers"][idx]

    ckpt_dir = results_dir / "checkpoints"
    ours_name = "rg_lie" if (ckpt_dir / f"{task}_rg_lie.pt").exists() else "rg_condense"
    model_names = ["unet", "resnet", "transformer", "ssm", ours_name]

    preds = {}
    rg_trace = None
    for name in model_names:
        p = ckpt_dir / f"{task}_{name}.pt"
        if not p.exists():
            continue
        m = make_model(name, num_classes).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        if name == ours_name:
            logits, rg_trace = m(x, return_trace=True)
        else:
            logits = m(x)
        preds[name] = logits.argmax(dim=-1)[0].cpu().numpy()

    if not preds:
        print("No checkpoints found to visualize.")
        return

    n_rows = 3 + len(preds)
    fig, axes = plt.subplots(
        n_rows,
        1,
        figsize=(13, 1.35 * n_rows),
        sharex=True,
        gridspec_kw={"height_ratios": [1.3, 1.15, 1.0] + [0.85] * len(preds)},
    )

    cmap = "gist_ncar" if num_classes > 10 else ("tab10" if num_classes == 6 else "RdYlBu")
    vmax = num_classes - 1

    # Row 0: Raw noisy input + markers for critical operators & barriers
    ax = axes[0]
    x_np = ds["x"][idx]
    ax.plot(x_np[:, 4], color="#aaaaaa", linewidth=0.8, alpha=0.65, label="Distractor Noise")
    if task == "polarity":
        op_styles = [(1, "SET+", "#2ca02c", "^"), (2, "SET-", "#1f77b4", "v"), (3, "FLIP", "#ff7f0e", "o"), (4, "BARRIER", "#d62728", "x")]
    elif task == "s3":
        op_styles = [(1, "SWAP01", "#ff7f0e", "^"), (2, "SWAP12", "#1f77b4", "v"), (3, "BARRIER", "#d62728", "x")]
    else:
        op_styles = [(1, "SWAP01", "#ff7f0e", "^"), (2, "CYCLE5", "#1f77b4", "v"), (3, "BARRIER", "#d62728", "x")]
    bar_code = 4 if task == "polarity" else 3
    for code, lbl, col, mk in op_styles:
        pos = np.where(toks == code)[0]
        if len(pos) > 0:
            ax.scatter(
                pos,
                np.full_like(pos, 1.8 if code != bar_code else -1.8, dtype=float),
                color=col,
                marker=mk,
                s=42,
                label=lbl,
                zorder=5,
            )
    for bp in np.where(barriers)[0]:
        ax.axvline(bp, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.set_ylabel("Raw\nInput", fontsize=9)
    ax.set_title(
        f"Zero-Shot L={length} Extrapolation Anatomy — Task: {task.upper()} (Trained ONLY on L=32)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(loc="upper right", ncol=5, fontsize=8, framealpha=0.9)

    # Row 1: Learned RG Bond Permeability w^(0) & Least-Action Field gamma_t
    ax = axes[1]
    if rg_trace is not None and rg_trace["w0"] is not None:
        w0 = rg_trace["w0"][0].cpu().numpy()
        ax.plot(np.arange(length - 1) + 0.5, w0, color="#2ca02c", linewidth=1.4, label="Bond w^(0)")
        if rg_trace.get("gamma") is not None:
            gam = rg_trace["gamma"][0].cpu().numpy()
            ax.fill_between(np.arange(length), 0, gam, color="#1f77b4", alpha=0.28, label="Least-Action Gate gamma_t")
            ax.plot(np.arange(length), gam, color="#1f77b4", linewidth=1.0, alpha=0.8)
        ax.axhline(0.35, color="#555555", linestyle=":", linewidth=1.0, label="tau=0.35")
        for bp in np.where(barriers)[0]:
            ax.axvline(bp, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.6)
        ax.set_ylim(-0.05, 1.08)
        ax.set_ylabel("RG Bond\n& Action", fontsize=9)
        ax.legend(loc="center right", fontsize=7.5, ncol=3)
        ax.text(
            0.01,
            0.08,
            f"Scale contraction: {rg_trace['scale_lengths']}",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85),
        )

    # Row 2: Ground Truth
    ax = axes[2]
    ax.imshow(y_true[None, :], aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_yticks([])
    ax.set_ylabel("Ground\nTruth", fontsize=9, fontweight="bold")

    # Remaining rows: Model predictions + exact error ticks
    for row_i, name in enumerate(model_names):
        if name not in preds:
            continue
        ax = axes[3 + row_i]
        pr = preds[name]
        acc = (pr == y_true).mean() * 100.0
        ax.imshow(pr[None, :], aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        errs = np.where(pr != y_true)[0]
        if len(errs) > 0:
            ax.scatter(errs, np.zeros_like(errs), color="red", s=10, marker="s", alpha=0.85)
        ax.set_yticks([])
        short_lbl = MODEL_META[name][0].split(" (")[0]
        ax.set_ylabel(
            f"{short_lbl}\n({acc:.1f}%)",
            fontsize=8.5,
            fontweight=("bold" if name == ours_name else "normal"),
        )

    axes[-1].set_xlabel("1D Sequence Position t (Red markers = prediction errors)", fontsize=10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved anatomy figure to {out_path}")


if __name__ == "__main__":
    res_dir = Path("results")
    plot_extrapolation_curves(res_dir, res_dir / "fig1_1d_grand_slam.png")
    for task in ("polarity", "s3", "s5"):
        if (res_dir / f"results_1d_{task}.json").exists():
            plot_skeleton_and_predictions(task, res_dir, res_dir / f"fig2_anatomy_{task}_L128.png", length=128)
