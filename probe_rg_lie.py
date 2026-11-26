"""Probe clean vs noisy L=512 & L=1024 extrapolation for RGCondense1DLie on Polarity, S3, and S5."""
import torch
from data.seq_crucible_1d import build_1d_dataset
from train_eval_1d import evaluate, make_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for task, nc in [("polarity", 3), ("s3", 6), ("s5", 120)]:
    m = make_model("rg_lie", nc).to(device)
    m.load_state_dict(torch.load(f"results/checkpoints/{task}_rg_lie.pt", map_location=device, weights_only=True))
    m.eval()
    print(f"\n=== RGCondense1DLie Clean/Noisy Extrapolation: {task.upper()} ({nc} classes) ===")
    for L in (128, 512, 1024):
        for sigma in (0.15, 0.0):
            n = 128 if L <= 512 else 64
            ds = build_1d_dataset(n, L, task=task, seed=342, obs_noise_std=sigma)
            r = evaluate(m, ds, device, batch_size=16)
            print(
                f"  L={L:4d} ({L//32:2d}x) | sigma={sigma:.2f} | "
                f"all={r['all_acc']*100:5.1f}% | hard={r['hard_acc']*100:5.1f}% | exact_seq={r['seq_acc']*100:5.1f}%"
            )
