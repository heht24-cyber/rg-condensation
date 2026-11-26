"""2D Physics Autopsy: inspect W^(0) around source S, condensation macro-components, and signal propagation!"""
import numpy as np
import torch
from data.bottleneck_world import build_dataset
from train_eval_2d import make_2d_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = make_2d_model("rg_2d").to(device)
m.load_state_dict(torch.load("results/checkpoints/2d_rg_2d.pt", map_location=device, weights_only=True))
m.eval()

ds = build_dataset(16, 16, seed=777)
x = torch.from_numpy(ds["x"]).to(device)
with torch.no_grad():
    logits, trace = m(x, return_trace=True)
    W0 = trace["W0"].cpu().numpy()
    P_list = [P.cpu().numpy() for P in trace["P_list"]]
    W_top = trace["W_list"][-1].cpu().numpy()

print("=== 2D PHYSICS AUTOPSY (16x16) ===")
print("Scale nodes (sample 0):", trace["scale_nodes"])
print("Learned alpha:", torch.nn.functional.softplus(m.condense.alpha_raw).item())
print("Learned beta:", (torch.nn.functional.softplus(m.log_beta) * 2.0 + 0.1).item())
print("PhaseNet first-layer weights L2 norm per input channel [perm, source, distractor]:",
      m.phase_net[0].weight.norm(dim=0).detach().cpu().numpy())

# Check coupling around Source S vs normal open-open edges!
s_couplings = []
oo_couplings = []
for bi in range(16):
    sy, sx = int(ds["source_yx"][bi, 0]), int(ds["source_yx"][bi, 1])
    om = ds["open_mask"][bi]
    s_idx = sy * 16 + sx
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = sy + dy, sx + dx
        if 0 <= ny < 16 and 0 <= nx < 16 and om[ny, nx] == 1:
            s_couplings.append(W0[bi, s_idx, ny * 16 + nx])
    for r in range(16):
        for c in range(15):
            if om[r, c] == 1 and om[r, c + 1] == 1:
                oo_couplings.append(W0[bi, r * 16 + c, r * 16 + c + 1])

print(f"W0(Source S <-> open neighbor): mean={np.mean(s_couplings):.4f}, min={np.min(s_couplings):.4f}")
print(f"W0(open <-> open): mean={np.mean(oo_couplings):.4f}, p10={np.percentile(oo_couplings, 10):.4f}, p5={np.percentile(oo_couplings, 5):.4f}")

# Check whether Source S and Probe T actually end up in the SAME top macro-entity when connected vs disconnected!
same_when_conn = []
same_when_disc = []
for bi in range(16):
    cur = np.eye(256, dtype=np.float32)
    for P_s in P_list:
        cur = cur @ P_s[bi]
    assign = cur.argmax(axis=1)
    sy, sx = int(ds["source_yx"][bi, 0]), int(ds["source_yx"][bi, 1])
    ty, tx = int(ds["probe_yx"][bi, 0]), int(ds["probe_yx"][bi, 1])
    same = int(assign[sy * 16 + sx] == assign[ty * 16 + tx])
    if ds["probe_connected"][bi] > 0.5:
        same_when_conn.append(same)
    else:
        same_when_disc.append(same)
print(f"Top-scale SAME macro-entity | when CONNECTED: {np.mean(same_when_conn)*100:.1f}% | when DISCONNECTED: {np.mean(same_when_disc)*100:.1f}%")
print("Mean logits on reachable vs unreachable open pixels:",
      logits[torch.from_numpy(ds["reachable"] > 0.5).to(device)].mean().item(),
      logits[torch.from_numpy((ds["open_mask"] > 0) & (ds["reachable"] < 0.5)).to(device)].mean().item())
