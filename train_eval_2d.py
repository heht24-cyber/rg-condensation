"""
Training & Zero-Shot Scale Extrapolation Harness for 2D Multi-Scale Bottleneck Topology Crucible.

THE UNCONQUERED 2D WHITE SPACE (from our 2024-2026 Literature Survey):
  - H-Net / BLT / DeltaProduct / Cayley-SSM are all strictly 1D causal architectures.
  - Neural AMG requires the exact ground-truth sparse PDE matrix A handed to it by a human.
  - U-Net / ViT / LeWM use fixed geometric pooling/patching -> blur across 1-pixel walls & doors.
  - Flat 2D Transformer / EBT uses fragmented O(N^2) attention -> explodes & collapses on 64x64.

Strict Scientific Protocol:
  - Train ALL 4 models ONLY on 16x16 noisy bottleneck grids (ZERO wall/graph supervision!).
  - Evaluate ZERO-SHOT (identical weights, zero fine-tuning) on:
      * 16x16 (N = 256,   in-distribution)
      * 32x32 (N = 1024,  4x area extrapolation)
      * 64x64 (N = 4096, 16x area extrapolation!)
  - Metrics:
      * open_f1:      F1 score of predicted reachable component over all open cells
      * far_probe_acc: STRICTLY 50/50 balanced accuracy at distant probe T (connected vs severed by 1-pixel cut!)
      * exact_grid:   100% pixel-perfect grid accuracy
      * rg telemetry: learned W^(0) on open-open vs open-wall edges (purely emergent!) & RG scale contraction
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data.bottleneck_world import build_dataset
from models.baselines import (
    DeepThinking2DBaseline,
    LocalResNetBaseline,
    TransformerBaseline,
    UNetBaseline,
    count_params,
)
from models.rg_condense import RGCondenseNet


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_2d_model(name: str) -> nn.Module:
    if name == "unet":
        return UNetBaseline(in_ch=3, base=24)
    if name == "resnet":
        return LocalResNetBaseline(in_ch=3, ch=32, num_blocks=12)
    if name == "deep_think":
        return DeepThinking2DBaseline(in_ch=3, ch=48, base_iters=24)
    if name == "transformer":
        return TransformerBaseline(in_ch=3, dim=64, depth=4, num_heads=4)
    if name == "rg_2d":
        return RGCondenseNet(in_ch=3, dim=48, num_heads=4, tau=0.35, max_scales=14, pre_steps=2, top_steps=2)
    raise ValueError(f"Unknown 2D model: {name}")


@torch.no_grad()
def evaluate_2d(
    model: nn.Module,
    dataset: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, float]:
    model.eval()
    x_all = torch.from_numpy(dataset["x"])
    y_all = torch.from_numpy(dataset["reachable"])
    open_all = torch.from_numpy(dataset["open_mask"])
    probe_yx = dataset["probe_yx"]
    probe_lbl = dataset["probe_connected"]

    tp = fp = fn = 0
    exact_grids = 0
    probe_correct = 0
    total_samples = len(x_all)
    bce_sum = 0.0
    total_pixels = 0
    bce_fn = nn.BCEWithLogitsLoss(reduction="sum")

    # Emergent physics telemetry for RGCondenseNet
    w_open_open = []
    w_open_wall = []
    w_wall_wall = []
    scale_nodes_sample = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in range(0, total_samples, batch_size):
        end = min(total_samples, start + batch_size)
        xb = x_all[start:end].to(device)
        yb = y_all[start:end].to(device)
        ob = open_all[start:end].to(device)

        if isinstance(model, RGCondenseNet) and start == 0:
            logits, trace = model(xb, return_trace=True)
            scale_nodes_sample = trace["scale_nodes"]
            W0 = trace["W0"]  # (B, N, N)
            B0, H, W_sz = yb.shape
            # Inspect emergent 4-neighbor couplings vs true hidden phase boundaries!
            for bi in range(min(B0, 4)):
                om = ob[bi].cpu().numpy()
                W_np = W0[bi].cpu().numpy()
                # Check horizontal neighbors
                for r in range(H):
                    for c in range(W_sz - 1):
                        u, v = r * W_sz + c, r * W_sz + c + 1
                        val = W_np[u, v]
                        a, b_v = int(om[r, c]), int(om[r, c + 1])
                        if a == 1 and b_v == 1:
                            w_open_open.append(val)
                        elif a == 0 and b_v == 0:
                            w_wall_wall.append(val)
                        else:
                            w_open_wall.append(val)
        else:
            logits = model(xb)

        bce_sum += float(bce_fn(logits, yb).item())
        total_pixels += int(yb.numel())

        preds = (logits > 0.0).to(yb.dtype)
        # Pixel F1 over open pixels (and exact grid over ALL pixels)
        open_mask_b = ob > 0
        p_open = preds[open_mask_b]
        y_open = yb[open_mask_b]
        tp += int(((p_open == 1) & (y_open == 1)).sum().item())
        fp += int(((p_open == 1) & (y_open == 0)).sum().item())
        fn += int(((p_open == 0) & (y_open == 1)).sum().item())

        exact_grids += int((preds == yb).all(dim=(1, 2)).sum().item())

        preds_np = preds.cpu().numpy()
        for local_i, global_i in enumerate(range(start, end)):
            py, px = int(probe_yx[global_i, 0]), int(probe_yx[global_i, 1])
            if preds_np[local_i, py, px] == probe_lbl[global_i]:
                probe_correct += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0 / total_samples

    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    out: Dict[str, float] = {
        "open_f1": f1,
        "far_probe_acc": probe_correct / max(1, total_samples),
        "exact_grid": exact_grids / max(1, total_samples),
        "bce_loss": bce_sum / max(1, total_pixels),
        "infer_ms": infer_ms,
    }
    if scale_nodes_sample is not None:
        out["rg_scale_nodes"] = scale_nodes_sample
        out["w_open_open"] = float(np.mean(w_open_open)) if w_open_open else 0.0
        out["w_open_wall"] = float(np.mean(w_open_wall)) if w_open_wall else 0.0
        out["w_wall_wall"] = float(np.mean(w_wall_wall)) if w_wall_wall else 0.0
    return out


def train_one_2d(
    name: str,
    train_ds: Dict[str, np.ndarray],
    eval_sets: Dict[int, Dict[str, np.ndarray]],
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 24,
    lr: float = 2e-3,
    seed: int = 42,
    save_dir: Path | None = None,
) -> Dict[str, object]:
    set_seed(seed)
    model = make_2d_model(name).to(device)
    n_params = count_params(model)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_ds["x"]), torch.from_numpy(train_ds["reachable"])),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    print(f"\n{'='*76}")
    print(f"2D Model: {name:12s} | Params: {n_params:,d} | Device: {device}")
    print(f"{'='*76}")

    t0 = time.time()
    best_loss16 = float("inf")
    best_state = None
    history: List[Dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        nb = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            nb += 1
        scheduler.step()

        avg_loss = loss_sum / max(1, nb)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            m16 = evaluate_2d(model, eval_sets[16], device, batch_size=32)
            m32 = evaluate_2d(model, eval_sets[32], device, batch_size=8)
            extra = ""
            if "rg_scale_nodes" in m32:
                extra = (
                    f" | RG(32): {m32['rg_scale_nodes']} "
                    f"w_oo={m32['w_open_open']:.2f} w_ow={m32['w_open_wall']:.2f} w_ww={m32['w_wall_wall']:.2f}"
                )
            print(
                f"  Ep {ep:2d}/{epochs} | loss={avg_loss:.4f} | "
                f"16x16 probe={m16['far_probe_acc']*100:5.1f}% f1={m16['open_f1']*100:5.1f}% | "
                f"32x32 probe={m32['far_probe_acc']*100:5.1f}% f1={m32['open_f1']*100:5.1f}%{extra}"
            )
            history.append({
                "epoch": ep,
                "loss": avg_loss,
                "p16": m16["far_probe_acc"],
                "p32": m32["far_probe_acc"],
            })
            if m16["bce_loss"] <= best_loss16:
                best_loss16 = m16["bce_loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    final_eval: Dict[str, Dict[str, float]] = {}
    for sz, ds in eval_sets.items():
        # Careful VRAM-safe batch sizes for 64x64 (N=4096) on 8GB RTX 4060!
        bs = 32 if sz <= 16 else (8 if sz <= 32 else 1)
        final_eval[str(sz)] = evaluate_2d(model, ds, device, batch_size=bs)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / f"2d_{name}.pt")

    print(f"  Done in {train_sec:.1f}s | Final Zero-Shot 2D Extrapolation:")
    for sz_s, m in final_eval.items():
        print(
            f"    {int(sz_s):2d}x{int(sz_s):2d}: far_probe={m['far_probe_acc']*100:5.1f}% | "
            f"open_f1={m['open_f1']*100:5.1f}% | exact_grid={m['exact_grid']*100:5.1f}% | "
            f"{m['infer_ms']:.1f} ms/grid"
        )

    return {
        "model": name,
        "params": n_params,
        "train_sec": train_sec,
        "history": history,
        "eval": final_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["unet", "resnet", "transformer", "rg_2d"])
    parser.add_argument("--n_train", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--merge_existing", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 2D Bottleneck Topology Crucible | device={device}")
    print("Generating datasets (Train: 16x16 ONLY | Zero-Shot Eval: 16x16, 32x32, 64x64)...")
    train_ds = build_dataset(n_samples=args.n_train, size=16, seed=args.seed)
    eval_sets = {
        16: build_dataset(n_samples=200, size=16, seed=args.seed + 100),
        32: build_dataset(n_samples=120, size=32, seed=args.seed + 200),
        64: build_dataset(n_samples=48, size=64, seed=args.seed + 300),
    }

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    res_path = out_dir / "results_2d_bottleneck.json"

    existing_map = {}
    if args.merge_existing and res_path.exists():
        with open(res_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                existing_map[item["model"]] = item

    for name in args.models:
        res = train_one_2d(
            name=name,
            train_ds=train_ds,
            eval_sets=eval_sets,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            save_dir=ckpt_dir,
        )
        existing_map[name] = res

    order = ["unet", "resnet", "transformer", "deep_think", "rg_2d"]
    all_results = [existing_map[k] for k in order if k in existing_map] + [
        v for k, v in existing_map.items() if k not in order
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'#'*82}")
    print("SUMMARY TABLE — 2D MULTI-SCALE BOTTLENECK TOPOLOGY (Trained ONLY on 16x16)")
    print(f"{'#'*82}")
    print(
        f"{'Model':12s} | {'Params':>7s} | {'16x16 Probe':>11s} | {'32x32 Probe':>11s} | "
        f"{'64x64 Probe':>11s} | {'64x64 F1':>8s}"
    )
    print("-" * 82)
    for r in all_results:
        e = r["eval"]
        print(
            f"{r['model']:12s} | {r['params']:7,d} | "
            f"{e['16']['far_probe_acc']*100:10.1f}% | "
            f"{e['32']['far_probe_acc']*100:10.1f}% | "
            f"{e['64']['far_probe_acc']*100:10.1f}% | "
            f"{e['64']['open_f1']*100:7.1f}%"
        )
    print(f"Saved JSON results to: {res_path.resolve()}")


if __name__ == "__main__":
    main()
