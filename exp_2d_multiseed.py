"""
Multi-Seed Statistical Rigor Check (3 Independent Seeds: 42, 100, 2026) for RG-Condense2D!
Verifies that our 16x16 -> 32x32 / 64x64 zero-shot topological generalization is NOT single-seed luck.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data.bottleneck_world import build_dataset
from models.rg_condense import RGCondenseNet


def eval_rg(model: RGCondenseNet, ds: dict, device: torch.device, bs: int) -> dict:
    model.eval()
    logits_list = []
    with torch.no_grad():
        x_all = torch.from_numpy(ds["x"])
        for st in range(0, len(x_all), bs):
            logits_list.append(model(x_all[st : st + bs].to(device)).cpu().numpy())
    lg = np.concatenate(logits_list, axis=0)
    pr = (lg > 0.0).astype(np.float32)
    y = ds["reachable"]
    tp = float(((pr == 1) & (y == 1)).sum())
    fp = float(((pr == 1) & (y == 0)).sum())
    fn = float(((pr == 0) & (y == 1)).sum())
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    exact = float(np.mean(np.all(pr == y, axis=(1, 2))))
    py = ds["probe_yx"]
    pp = np.array([pr[i, py[i, 0], py[i, 1]] for i in range(len(pr))], dtype=np.float32)
    probe = float(np.mean(pp == ds["probe_connected"]))
    bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(lg), torch.from_numpy(y)).item())
    return {"probe": probe, "f1": f1, "exact": exact, "bce": bce}


def run_multiseed():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 3-Seed Rigor Validation for RG-Condense2D (16x16 Train -> 32x32 / 64x64 Zero-Shot) ===")
    train_ds = build_dataset(2000, 16, seed=42)
    val16 = build_dataset(200, 16, seed=142)
    test32 = build_dataset(120, 32, seed=242)
    test64 = build_dataset(48, 64, seed=342)

    seeds = [42, 100, 2026]
    per_seed = []

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        m = RGCondenseNet(in_ch=3, dim=48, num_heads=4, max_scales=16, top_steps=2).to(device)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_ds["x"]), torch.from_numpy(train_ds["reachable"])),
            batch_size=32,
            shuffle=True,
        )
        opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

        t0 = time.time()
        best_bce = 1e9
        best_st = None
        for ep in range(1, 31):
            m.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(m(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            sched.step()
            if ep >= 10 and ep % 5 == 0:
                v16 = eval_rg(m, val16, device, bs=32)
                if v16["bce"] < best_bce:
                    best_bce = v16["bce"]
                    best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        m.load_state_dict(best_st)
        r16 = eval_rg(m, val16, device, bs=32)
        r32 = eval_rg(m, test32, device, bs=8)
        r64 = eval_rg(m, test64, device, bs=2)
        dt = time.time() - t0
        rec = {"seed": sd, "sec": round(dt, 1), "16": r16, "32": r32, "64": r64}
        per_seed.append(rec)
        print(
            f"  Seed {sd:4d} ({dt:4.1f}s) | "
            f"16x16: Probe={r16['probe']*100:5.1f}% F1={r16['f1']*100:5.1f}% Exact={r16['exact']*100:5.1f}% | "
            f"32x32: Probe={r32['probe']*100:5.1f}% F1={r32['f1']*100:5.1f}% Exact={r32['exact']*100:5.1f}% | "
            f"64x64: Probe={r64['probe']*100:5.1f}% F1={r64['f1']*100:5.1f}% Exact={r64['exact']*100:5.1f}%"
        )

    summary = {}
    for sz in ("16", "32", "64"):
        summary[sz] = {}
        for met in ("probe", "f1", "exact"):
            vals = [r[sz][met] * 100.0 for r in per_seed]
            summary[sz][met] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
    print("\n=== 3-SEED SUMMARY (Mean +/- Std %) ===")
    for sz in ("16", "32", "64"):
        s = summary[sz]
        print(
            f"  {sz}x{sz}: Probe = {s['probe']['mean']:.2f} +/- {s['probe']['std']:.2f}% | "
            f"F1 = {s['f1']['mean']:.2f} +/- {s['f1']['std']:.2f}% | "
            f"Exact = {s['exact']['mean']:.2f} +/- {s['exact']['std']:.2f}%"
        )
    with open("results/results_2d_multiseed.json", "w", encoding="utf-8") as f:
        json.dump({"per_seed": per_seed, "summary": summary}, f, indent=2)


if __name__ == "__main__":
    run_multiseed()
