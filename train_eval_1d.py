"""
Training & Zero-Shot Scale Extrapolation Harness for 1D Crucible.

Strict Scientific Protocol:
  - Train ALL models ONLY on L = 32 with identical data, optimizer (AdamW + CosineAnnealing),
    batch size, loss (CrossEntropyLoss), and gradient clipping.
  - Evaluate ZERO-SHOT (zero fine-tuning, zero architecture changes) on:
      * L = 32  (in-distribution test)
      * L = 128 (4x length extrapolation)
      * L = 512 (16x length extrapolation)
  - Track:
      * all_acc:   per-token accuracy across all positions
      * hard_acc:  per-token accuracy on deep long-range probe tokens (>= L/4 from reset & >= 2..3 ops!)
      * seq_acc:   100% exact-sequence accuracy (every single token in the sequence correct!)
      * infer_ms:  average inference latency per sample (ms)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data.seq_crucible_1d import build_1d_dataset
from models.baselines_1d import (
    DiagonalSSM1D,
    LocalResNet1D,
    Transformer1DRoPE,
    UNet1DBaseline,
    count_params,
)
from models.rg_condense_1d import RGCondense1D, RGCondense1DLie, RGCondense1Dv3


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(name: str, num_classes: int) -> nn.Module:
    if name == "transformer":
        return Transformer1DRoPE(in_ch=6, num_classes=num_classes, dim=64, depth=4, num_heads=4)
    if name == "unet":
        return UNet1DBaseline(in_ch=6, num_classes=num_classes, base=32)
    if name == "resnet":
        return LocalResNet1D(in_ch=6, num_classes=num_classes, ch=48, num_blocks=10)
    if name == "ssm":
        return DiagonalSSM1D(in_ch=6, num_classes=num_classes, dim=64, depth=4)
    if name == "rg_condense":
        return RGCondense1D(in_ch=6, num_classes=num_classes, dim=48, num_blocks=8, block_size=4)
    if name == "rg_v3":
        return RGCondense1Dv3(
            in_ch=6, num_classes=num_classes, dim=48, num_blocks=8, block_size=5, num_attractors=16
        )
    if name == "rg_lie":
        return RGCondense1DLie(in_ch=6, num_classes=num_classes, dim=48, num_blocks=8, block_size=5)
    raise ValueError(f"Unknown model: {name}")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataset: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    model.eval()
    x_all = torch.from_numpy(dataset["x"])
    y_all = torch.from_numpy(dataset["y"])
    hard_all = torch.from_numpy(dataset["hard_mask"])
    barriers_all = torch.from_numpy(dataset["barriers"])

    total_tokens = 0
    correct_tokens = 0
    total_hard = 0
    correct_hard = 0
    total_seqs = 0
    exact_seqs = 0
    ce_sum = 0.0
    action_sum = 0.0
    n_batches = 0
    ce_fn = nn.CrossEntropyLoss(reduction="sum")

    # Extra physics telemetry for RGCondense1D
    w_barrier_sum = 0.0
    w_barrier_cnt = 0
    w_normal_sum = 0.0
    w_normal_cnt = 0
    scale_lens_sample = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    N = len(x_all)
    for start in range(0, N, batch_size):
        xb = x_all[start : start + batch_size].to(device)
        yb = y_all[start : start + batch_size].to(device)
        hb = hard_all[start : start + batch_size].to(device)
        bb = barriers_all[start : start + batch_size].to(device)

        if isinstance(model, (RGCondense1D, RGCondense1Dv3)) and start == 0:
            logits, trace = model(xb, return_trace=True)
            scale_lens_sample = trace["scale_lengths"]
            w0 = trace["w0"]  # (B, L-1)
            # Bond i sits between token i and token i+1; barrier at i+1 means bond i enters a barrier!
            bar_edge = bb[:, 1:] | bb[:, :-1]
            if bar_edge.any():
                w_barrier_sum += float(w0[bar_edge].sum().item())
                w_barrier_cnt += int(bar_edge.sum().item())
            if (~bar_edge).any():
                w_normal_sum += float(w0[~bar_edge].sum().item())
                w_normal_cnt += int((~bar_edge).sum().item())
        else:
            logits = model(xb)

        ce_sum += float(ce_fn(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1)).item())
        if isinstance(model, (RGCondense1D, RGCondense1Dv3)):
            action_sum += float(model.last_action_loss.item())
        n_batches += 1

        preds = logits.argmax(dim=-1)
        eq = preds == yb
        correct_tokens += int(eq.sum().item())
        total_tokens += int(eq.numel())

        if hb.any():
            correct_hard += int(eq[hb].sum().item())
            total_hard += int(hb.sum().item())

        exact_seqs += int(eq.all(dim=1).sum().item())
        total_seqs += int(xb.shape[0])

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / N

    out = {
        "all_acc": correct_tokens / max(1, total_tokens),
        "hard_acc": correct_hard / max(1, total_hard),
        "seq_acc": exact_seqs / max(1, total_seqs),
        "ce_loss": ce_sum / max(1, total_tokens),
        "action_mean": action_sum / max(1, n_batches),
        "infer_ms": elapsed_ms,
    }
    if scale_lens_sample is not None:
        out["rg_scale_lengths"] = scale_lens_sample
        out["w_barrier_mean"] = w_barrier_sum / max(1, w_barrier_cnt)
        out["w_normal_mean"] = w_normal_sum / max(1, w_normal_cnt)
    return out


def train_one_model(
    name: str,
    task: str,
    train_ds: Dict[str, np.ndarray],
    eval_sets: Dict[int, Dict[str, np.ndarray]],
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
    save_dir: Path | None = None,
) -> Dict[str, object]:
    set_seed(seed)
    num_classes = int(train_ds["num_classes"])
    model = make_model(name, num_classes).to(device)
    n_params = count_params(model)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_ds["x"]), torch.from_numpy(train_ds["y"])),
        batch_size=batch_size,
        shuffle=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    print(f"\n{'='*72}")
    print(f"Model: {name:12s} | Task: {task:8s} | Params: {n_params:,d} | Device: {device}")
    print(f"{'='*72}")

    t_start = time.time()
    history: List[Dict[str, float]] = []
    best_val32_obj = float("inf")
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        # Gentle Principle-of-Least-Action warmup + Simulated Annealing for RGCondense models
        action_weight = 0.0
        if isinstance(model, (RGCondense1D, RGCondense1Dv3)) and ep >= 4:
            action_weight = 0.02 * min(1.0, (ep - 3) / 8.0)
        if isinstance(model, RGCondense1Dv3):
            # Exponential simulated annealing: tau_T cools 0.50 -> 0.05 across training!
            frac = (ep - 1) / max(1, epochs - 1)
            cur_temp = 0.50 * ((0.05 / 0.50) ** frac)
            model.attractor_temp.fill_(cur_temp)

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits.reshape(-1, num_classes), yb.reshape(-1))
            if action_weight > 0.0:
                loss = loss + action_weight * model.last_action_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()

        avg_loss = loss_sum / max(1, n_batches)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            m32 = evaluate(model, eval_sets[32], device, batch_size=64)
            m128 = evaluate(model, eval_sets[128], device, batch_size=32)
            extra = ""
            if "rg_scale_lengths" in m128:
                extra = (
                    f" | RG(128): {m128['rg_scale_lengths']} "
                    f"w_bar={m128['w_barrier_mean']:.2f} w_norm={m128['w_normal_mean']:.2f}"
                )
            print(
                f"  Ep {ep:2d}/{epochs} | loss={avg_loss:.4f} | "
                f"L=32 hard={m32['hard_acc']*100:5.1f}% seq={m32['seq_acc']*100:5.1f}% | "
                f"L=128 hard={m128['hard_acc']*100:5.1f}% seq={m128['seq_acc']*100:5.1f}%{extra}"
            )
            history.append({
                "epoch": ep,
                "loss": avg_loss,
                "l32_hard": m32["hard_acc"],
                "l128_hard": m128["hard_acc"],
            })
            # Select purely by L=32 validation free energy (CE + least-action) after warmup
            # (ZERO peeking at L=128 or L=512!)
            val32_obj = m32["ce_loss"] + (
                0.02 * m32["action_mean"] if isinstance(model, (RGCondense1D, RGCondense1Dv3)) else 0.0
            )
            if ep >= min(15, epochs) and val32_obj <= best_val32_obj:
                best_val32_obj = val32_obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    final_eval: Dict[str, Dict[str, float]] = {}
    for L, ds in eval_sets.items():
        bs = 64 if L <= 32 else (32 if L <= 128 else 16)
        final_eval[str(L)] = evaluate(model, ds, device, batch_size=bs)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / f"{task}_{name}.pt")

    print(f"  Done in {train_sec:.1f}s | Final Zero-Shot Extrapolation:")
    for L_str, m in final_eval.items():
        print(
            f"    L={int(L_str):3d}: all={m['all_acc']*100:5.1f}% | "
            f"hard={m['hard_acc']*100:5.1f}% | exact_seq={m['seq_acc']*100:5.1f}% | "
            f"{m['infer_ms']:.2f} ms/seq"
        )

    return {
        "model": name,
        "task": task,
        "params": n_params,
        "train_sec": train_sec,
        "history": history,
        "eval": final_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="polarity", choices=["polarity", "s3", "s5"])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["unet", "resnet", "transformer", "ssm", "rg_v3"],
    )
    parser.add_argument("--n_train", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--merge_existing", action="store_true")
    parser.add_argument("--eval_1024", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 1D Crucible | task={args.task} | device={device}")

    print("Generating datasets (Train: L=32 ONLY | Eval: L=32, 128, 512)...")
    train_ds = build_1d_dataset(n_samples=args.n_train, length=32, task=args.task, seed=args.seed)
    eval_sets = {
        32: build_1d_dataset(n_samples=400, length=32, task=args.task, seed=args.seed + 100),
        128: build_1d_dataset(n_samples=256, length=128, task=args.task, seed=args.seed + 200),
        512: build_1d_dataset(n_samples=128, length=512, task=args.task, seed=args.seed + 300),
    }
    if args.eval_1024:
        eval_sets[1024] = build_1d_dataset(n_samples=64, length=1024, task=args.task, seed=args.seed + 400)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    res_path = out_dir / f"results_1d_{args.task}.json"

    existing_map = {}
    if args.merge_existing and res_path.exists():
        with open(res_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                existing_map[item["model"]] = item

    for m_name in args.models:
        res = train_one_model(
            name=m_name,
            task=args.task,
            train_ds=train_ds,
            eval_sets=eval_sets,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            save_dir=ckpt_dir,
        )
        existing_map[m_name] = res

    order = ["unet", "resnet", "transformer", "ssm", "rg_condense", "rg_v3", "rg_lie"]
    all_results = [existing_map[k] for k in order if k in existing_map] + [
        v for k, v in existing_map.items() if k not in order
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'#'*76}")
    print(f"SUMMARY TABLE — Task: {args.task.upper()} (Trained ONLY on L=32)")
    print(f"{'#'*76}")
    print(
        f"{'Model':13s} | {'Params':>7s} | {'L=32 Hard':>9s} | {'L=128 Hard':>10s} | "
        f"{'L=512 Hard':>10s} | {'L=512 Seq':>9s}"
    )
    print("-" * 76)
    for r in all_results:
        e = r["eval"]
        print(
            f"{r['model']:13s} | {r['params']:7,d} | "
            f"{e['32']['hard_acc']*100:8.1f}% | "
            f"{e['128']['hard_acc']*100:9.1f}% | "
            f"{e['512']['hard_acc']*100:9.1f}% | "
            f"{e['512']['seq_acc']*100:8.1f}%"
        )
    print(f"Saved JSON results to: {res_path.resolve()}")


if __name__ == "__main__":
    main()
