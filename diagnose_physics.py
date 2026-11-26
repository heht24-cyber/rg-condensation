"""Physics autopsy script: measure exact signal damping, phase drift, action sparsity, and barrier sharpness."""
import numpy as np
import torch

from data.seq_crucible_1d import build_1d_dataset
from models.rg_condense_1d import RGCondense1D, _cayley_orthogonal


def run_autopsy():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for task, nc in [("polarity", 3), ("s3", 6)]:
        m = RGCondense1D(6, nc, dim=48, num_blocks=8, block_size=4).to(device)
        m.load_state_dict(
            torch.load(f"results/checkpoints/{task}_rg_condense.pt", map_location=device, weights_only=True)
        )
        m.eval()
        ds = build_1d_dataset(32, 512, task=task, seed=777)
        x = torch.from_numpy(ds["x"]).to(device)
        y = ds["y"]
        toks = ds["tokens"]

        with torch.no_grad():
            h = m.encoder(x)
            gamma = torch.sigmoid(m.action_head(h))  # (B, L, 1)
            skew = gamma.unsqueeze(-1) * m.skew_head(h).view(32, 512, m.K, m.n_skew)
            Q = _cayley_orthogonal(skew, m.r)
            damp_raw = torch.tanh(2.5 * m.damp_head(h).view(32, 512, m.K, m.r))
            damp = 1.0 - gamma.unsqueeze(-1) * (1.0 - damp_raw)
            M0 = damp.unsqueeze(-1) * Q
            b0 = gamma.unsqueeze(-1) * m.bias_head(h).view(32, 512, m.K, m.r)
            w0 = torch.sigmoid(m.bond_net(torch.cat([h[:, :-1], h[:, 1:]], dim=-1)).squeeze(-1))
            wg = m._bond_gate(w0)
            I = torch.eye(4, device=device)

            logits, trace = m(x, return_trace=True)
            preds = logits.argmax(-1).cpu().numpy()

        filler = torch.from_numpy(toks == 0).to(device)
        active_op = torch.from_numpy(toks != 0).to(device)
        bar = torch.from_numpy(ds["barriers"]).to(device)
        norm_bond = ~(bar[:, 1:] | bar[:, :-1])

        wg_mean = wg[norm_bond].mean().item()
        g_flat = gamma.squeeze(-1)
        print(f"\n=== PHYSICS AUTOPSY v2 (LEAST-ACTION): {task.upper()} (L=512) ===")
        print(f"  RG scales: {trace['scale_lengths']}")
        print(
            f"  Action gate gamma: FILLER={g_flat[filler].mean():.5f} vs ACTIVE_OP={g_flat[active_op].mean():.5f}"
        )
        print(
            f"  w0 normal={w0[norm_bond].mean():.5f} -> w_gate={wg_mean:.6f} -> (w_gate)^128 = {wg_mean**128:.5f}"
        )
        print(
            f"  w0 left-of-barrier={w0[bar[:, 1:]].mean():.5f} | right-of-barrier={w0[bar[:, :-1]].mean():.5f}"
        )
        print(
            f"  FILLER ||M - I||_F: mean={(M0[filler] - I).norm(dim=(-2, -1)).mean():.5f} | "
            f"FILLER ||b0||_2: mean={b0[filler].norm(dim=-1).mean():.5f}"
        )

        dists = np.zeros_like(y)
        for bi in range(32):
            d = 0
            for t in range(512):
                if ds["barriers"][bi, t]:
                    d = 0
                else:
                    d += 1
                dists[bi, t] = d
        for lo, hi in [(1, 16), (16, 32), (32, 64), (64, 96), (96, 140)]:
            mask = (dists >= lo) & (dists < hi)
            if mask.any():
                print(f"  Acc at dist [{lo:3d}, {hi:3d}): {(preds[mask] == y[mask]).mean() * 100:5.1f}% (n={mask.sum()})")

        # Clean vs noisy L=512 probe (separates input sensor noise from operator precision!)
        from train_eval_1d import evaluate
        for sigma in (0.15, 0.05, 0.0):
            ds_s = build_1d_dataset(128, 512, task=task, seed=342, obs_noise_std=sigma)
            r_s = evaluate(m, ds_s, device, batch_size=16)
            print(
                f"  Noise probe sigma={sigma:.2f} -> L=512: all={r_s['all_acc']*100:5.1f}% | "
                f"hard={r_s['hard_acc']*100:5.1f}% | exact_seq={r_s['seq_acc']*100:5.1f}%"
            )

        # Check active operator unitarity / involution sharpness (for S3 swaps or Polarity flips)
        op_code = 3 if task == "polarity" else 1
        op_mask = torch.from_numpy(toks == op_code).to(device)
        if op_mask.any():
            M_op = M0[op_mask]  # (N_op, K, 4, 4)
            M_sq = torch.matmul(M_op, M_op)
            inv_err = (M_sq - I).norm(dim=(-2, -1)).mean(0)
            damp_op = damp[op_mask].abs().mean(dim=(0, 2))
            print(f"  Active op (code={op_code}) |damp| per-block max={damp_op.max():.5f}, mean={damp_op.mean():.5f}")
            print(f"  Active op ||M^2 - I||_F per-block min={inv_err.min():.5f}, mean={inv_err.mean():.5f}")

    # Compare ALL 5 models on clean sensor (sigma=0.00, distractor wave STILL present!) at L=512
    from train_eval_1d import evaluate, make_model
    for task, nc in [("polarity", 3), ("s3", 6)]:
        ds0 = build_1d_dataset(128, 512, task=task, seed=342, obs_noise_std=0.0)
        print(f"\n=== ALL 5 MODELS: CLEAN SENSOR (sigma=0.0, distractors ON) L=512 (16x) | {task.upper()} ===")
        for name in ("unet", "resnet", "transformer", "ssm", "rg_condense"):
            mdl = make_model(name, nc).to(device)
            mdl.load_state_dict(
                torch.load(f"results/checkpoints/{task}_{name}.pt", map_location=device, weights_only=True)
            )
            r = evaluate(mdl, ds0, device, batch_size=16)
            print(
                f"  {name:12s} | all={r['all_acc']*100:5.1f}% | "
                f"hard={r['hard_acc']*100:5.1f}% | exact_512_seq={r['seq_acc']*100:5.1f}%"
            )


if __name__ == "__main__":
    run_autopsy()
