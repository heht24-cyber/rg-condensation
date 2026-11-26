# RG-Condense: Least-Action Renormalization Group Condensation (1D, 2D & 3D)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24563761.svg)](https://doi.org/10.5281/zenodo.24563761)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Paper PDF](https://img.shields.io/badge/Paper_PDF-Zenodo_Preprint-b31b1b.svg)](paper/rg_condense_preprint.pdf)
[![Theory](https://img.shields.io/badge/Theory-8_Formal_Propositions-blue.svg)](THEORY.md)
[![Chinese Report](https://img.shields.io/badge/中文完整报告-REPORT__ZH.md-orange.svg)](docs/REPORT_ZH.md)

**Beyond fragmented $O(N^2)$ pairwise Attention and blurring geometric pooling**: an end-to-end physics-first neural architecture unifying **Least-Action Dynamic Condensation**, **Wilson–Kadanoff Renormalization Group (RG) Flows**, **$O(N)$ Implicit-Adjoint Algebraic Multigrid (AMG)**, and **Zero-Dilution Sparse `AMAX` Autoregressive Language Modeling** across 1D non-solvable groups, 1D context-free syntax trees, 2024–2025 **FineWeb-Edu** open-vocabulary LMs, 2D bottleneck percolation, continuum-limit PDEs ($\Delta x \to 0$), official **PDEBench** (steady Darcy + nonlinear 91-step Diffusion-Reaction), Polymathic AI's **The Well** (NeurIPS 2024/2025), and 3D volumetric fields ($64^3 = 262{,}144$ voxels).

> **Every single result below was trained and verified from scratch on a single consumer 8 GB RTX 4060 Laptop GPU** — with zero wall labels, zero boundary masks, zero parse-tree labels, and zero hardcoded PDE equations.

```mermaid
flowchart LR
    X["Raw Noisy Input (1D / 2D / 3D)"] --> Enc["Pointwise Local Field Encoder (Zero Cross-Boundary Blur)"]
    Enc --> Bond["Emergent Phase-Coherent Coupling W^(0) (Unsupervised)"]
    Bond --> RG["Weight-Tied Dynamic Condensation R_theta (Never Crosses Barriers)"]
    RG --> Renorm["Renormalized Effective Interaction (1D Lie / Kadanoff | 2D-3D Quartic / Galerkin)"]
    Renorm -->|"O(log N) Scales"| Top["Ultra-Compact Macroscopic Skeleton (2–26 Modes)"]
    Top --> VCycle["O(N) V-Cycle / Implicit-Adjoint AMG-PCG"]
    VCycle --> Out["Sharp Scale- & Resolution-Invariant Field (Delta x -> 0)"]
```

See [**THEORY.md**](THEORY.md) for all **eight formal mathematical propositions** (Surjective $\exp(\mathfrak{so}(5))$, Quartic Percolation RG, Euler-Planar $O(N)$ Sparsity + Corollary 3B, Helmholtz Screening & Monotonic SPD Energy Descent, Kadanoff Block-Spin Syntax-Tree Closure, Dimension-Agnostic $O(N)$ Implicit-Adjoint Sparse Multigrid, Strang-SDIRK2 Unconditional A-/L-Stability for Nonlinear PDEs, and Zero-Dilution Top-K Sparse `AMAX` Envelope Routing vs. Mean-Pooled Sparse Attention) and [**docs/REPORT_ZH.md**](docs/REPORT_ZH.md) for the full Chinese research report and honest failure autopsies.

---

## Headline Verified Benchmarks

### 0A. Nonlinear Time-Dependent PDEs: Official PDEBench 2D Diffusion-Reaction & *The Well* (NeurIPS 2024/2025)
Our **Strang-SDIRK2 Semi-Implicit `IMEX-RG-AMG`** (`models/imex_rg_amg.py`, **4.9K–8.6K params**, ZERO hardcoded PDE formulas, `float64` `gradcheck = True` for Neumann & Periodic BCs) combines a pointwise learned reaction MLP with an unconditionally A-/L-stable 2-stage $O(N)$ Sparse AMG implicit diffusion solve.

#### Official PDEBench 2D Diffusion-Reaction (FitzHugh–Nagumo, 100 Unseen Test Trajs × 91 Steps, `t=9→100`)
| Model (Train Trajs) | Params | Native `128×128` 91-Step `nRMSE` | **`32×32 → 128×128` Zero-Shot (`16×` Stiffer CFL!)** |
|---|---:|---:|---:|
| Published FNO (NeurIPS '22, **900** train) | ~1.2M | 0.1200 | — |
| Published U-Net (NeurIPS '22, **900** train) | ~7.8M | 0.8400 | — |
| `ExplicitFD` Ablation (120 train — Violates CFL!) | 4,948 | `10,536.0` (Explodes in 6 steps!) | `10,688.9` (Explodes!) |
| Transolver2D (ICML '24, 120 train) | 131K | 0.7310 | 0.7557 |
| FNO2D (ICLR '21, 120 train) | 2.67M | 0.3052 | 0.3449 |
| U-Net (PDEBench Std, 120 train) | 841K | 0.2358 | 0.8585 |
| **`IMEX-RG-AMG` (Ours, ONLY 120 train!)** | **4,948** (`540×` smaller!) | **`0.0593`** (`2.02×` better than pub. 900-traj FNO!) | **`0.1482`** (beats native `128×128` FNO & U-Net!) |

- Spontaneously recovers `[D_u, D_v] = [0.00098, 0.00477]` vs ground truth `[0.00100, 0.00500]` from raw trajectories alone.

![Official PDEBench 2D Diffusion-Reaction IMEX-RG-AMG](results/fig17_pdebench_diff_react_imex.png)

#### Polymathic AI *The Well* (NeurIPS 2024/2025) Gray-Scott Turing Mazes (`128×128`, 100 Steps `+1,000s`, Periodic BCs — Honest Boundary Test!)
| Model | Params | Native `128×128` 100-Step `VRMSE` | **`32×32 → 128×128` Zero-Shot (`16×` CFL) `VRMSE`** |
|---|---:|---:|---:|
| `ExplicitFD` Ablation (Violates CFL!) | 8,644 | `2,936.9` (Explodes!) | `53.92` (Explodes!) |
| U-Net | 841K | **`0.962`** | `2.459` |
| FNO2D (ICLR '21) | 2.67M | `1.154` | `1.208` |
| Transolver2D (ICML '24) | 131K | `1.237` | **`1.144`** |
| **`IMEX-RG-AMG` (Ours)** | **8,644** (`309×` smaller!) | `1.846` *(Honest slow-manifold boundary!)* | **`1.167`** (beats `2.67M` FNO2D & `841K` U-Net!) |

- **Honest scientific finding**: While our `SparseAMGSDIRK2Solve` hits `0.104` 100-step nRMSE given exact reaction dynamics and beats `2.67M` FNO2D & `841K` U-Net under `32→128` zero-shot CFL extrapolation, joint learning of `(D, N_theta)` directly on quasi-stationary `128×128` Turing mazes ($D\Delta w + R(w) \approx 0$ across 95% of pixels with stiff $\Delta t = 10\,\text{s}$) suffers slow-manifold `(D → 0, R → 0)` identifiability drift on native `128×128` — identifying implicit/dissipative-bounded reaction learning as a concrete open problem.

![Polymathic AI The Well Gray-Scott Turing Mazes](results/fig18_the_well_gray_scott_imex.png)

---

### 0B. 2025–2026 Frontier Open-Vocabulary Causal LM (`FineWeb-Edu` + `Python 3.12` + NVIDIA RULER MK-NIAH)
Trained strictly at `L_train = 256` raw bytes on **2024–2025 HuggingFace `FineWeb-Edu`** (`12.55 MB`, 1,954 train / 344 unseen test docs) + **Real Python 3.12 Stdlib** (zero BPE, zero 2015 toy corpora!), evaluated zero-shot up to **`L = 8,192 (32×)`** and profiled up to **`L = 32,768`** against fully-converged (`100.0%` ID!) modern 2022–2025 architectures (`exp_rg_lm_2025_frontier.py`):

| Model (Params) | MK-NIAH `256` (1×) | `1K` (4×) | `2K` (8×) | **`4K` (16×)** | **`8K` (32×!)** | Pure **FineWeb-Edu** BPB (`256→8K`) | Pure **Python** BPB (`8K`) | Speed `@32K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RG-LM v3` (Ours, `2.75M` — Parallel Sparse `AMAX` RG)** | `89.1%` | `75.0%` | `68.8%` | **`62.5%` (#1!)** | **`55.0%` (#1!)** | **`2.041 → 2.035`** (Zero drift!) | `1.889` | `407 ms` ($O(L\log L)$) |
| **`MoBA/NSA-MeanPool` (Feb '25 Ablation, `2.75M`, Identical Backbone!)** | `90.6%` | `49.2%` | `33.3%` | `20.8%` | `20.0%` | `2.057 → 2.026` | `1.784` | `275 ms` ($O(L\log L)$) |
| **`Gated DeltaNet` (ICLR '25, `2.73M`, Qwen3-Next Family)** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | **`2.023 → 2.003` (#1!)** | `1.810` | `952 ms` (PyTorch) |
| **`YaRN-RoPE-GPT` (ICLR '24, `3.28M`, FlashAttn-2)** | `100.0%` | `96.9%` | `87.5%` | `41.7%` | `40.0%` | `2.074 → 3.633` (Explodes!) | `4.119` (Explodes!) | **`212 ms`** ($O(L^2)$) |
| **`ALiBi-GPT` (ICLR '22, `3.28M`, Linear Bias)** | `100.0%` | **`99.2%`** | `81.2%` | `50.0%` | `0.0%` (Dead!) | `2.068 → 2.009` | **`1.553` (#1!)** | `2,528 ms` ($O(L^2)$) |
| **`RoPE-GPT` (Standard Llama, `3.28M`, FlashAttn-2)** | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `2.074 → 5.217` (Implodes!) | `5.457` (Implodes!) | **`212 ms`** ($O(L^2)$) |

- **Causal Proof vs. 2025 Mean-Pooled Sparse Attention (`MoBA / DeepSeek-NSA`)**: On the exact same `2,752,152`-param backbone (where `MoBA/NSA` slightly leads at `L=256`: `90.6%` vs `89.1%`), replacing `MeanPool1d` with Zero-Dilution Top-K Sparse `AMAX` yields **`3.00×` higher recall at `4K` (`62.5%` vs `20.8%`)** and **`2.75×` at `8K` (`55.0%` vs `20.0%`)**.
- **Honest Limitations**: At moderate `2×–8×` (`512–2K`), 4-layer dense $O(L^2)$ `ALiBi`/`YaRN` still lead our 2-RG-layer model; `ALiBi` still leads pure Python BPB (`1.553` vs `1.889` due to wider medium-range context); and pure-Python eager `torch.topk` remains `1.9×` slower than fused CUDA FlashAttention-2 at 32K (a custom Triton kernel is needed to turn $O(L\log L)$ into wall-clock superiority over FlashAttn-2 at 8K–32K).

![2025-2026 Frontier Causal LM Extrapolation on FineWeb-Edu](results/fig16_rg_lm_v3_2025_frontier.png)

---

### 1. Official Third-Party Benchmark: PDEBench 2D Darcy Flow (Takamoto et al., NeurIPS 2022)
Evaluated on the MD5-verified official DaRUS datasets (`2D_DarcyFlow_beta1.0_Train.hdf5` & `2D_DarcyFlow_beta100.0_Train.hdf5`) using the official held-out test split `[9000:10000]` and official `nRMSE` metric (`||u_pred - u_true||_2 / ||u_true||_2`).

| Model (Training Samples) | Params | `32→128` Zero-Shot (`beta=1.0`) | `128×128` (`beta=1.0`) | **`128×128` Hardest (`beta=100.0`, Full 1,000 Test)** |
|---|---:|---:|---:|---:|
| Published FNO (NeurIPS '22, **9,000** train) | ~1.2M | — | 0.0120 | 0.1100 |
| Published U-Net (NeurIPS '22, **9,000** train) | ~7.8M | — | 0.0064 | 0.0730 |
| Transolver2D (ICML '24, 500 train) | 131K | 0.1225 | 0.1111 | 0.1070 |
| U-Net (500 train) | 841K | 0.5559 | 0.1109 | 0.0755 |
| FNO2D (ICLR '21, 500 train) | 1.19M | 0.0743 | 0.0668 | 0.0533 |
| **`RG-AMG-2D` (Ours, ONLY 250–500 train!)** | **1,252** (`947×` smaller!) | **0.0379** (beats full-128 FNO!) | **0.00288** median* (`0.0249` mean) | **`0.00294` mean (`0.00152` med, $R^2=99.970\%$ — `37.4×` better than pub. 9K-FNO!)** |

- **Zero-prior physics recovery**: From 250 raw `(a, u)` pairs alone (`beta=100.0`), `RG-AMG-2D` spontaneously recovers `a_high/a_low = 9.933` (true `10.0`), `beta/a_high = 100.24` (true `100.0`), ghost-cell BC `0.994` (true `1.0`), and exact arithmetic interface flux (`alpha_harm = 0.038`).
- \*Forensic check on `beta=1.0` exposes finite-time parabolic relaxation artifacts in PDEBench's low-permeability (`a=0.1`) samples ($-\nabla\cdot(a\nabla u) \approx 1.35 \neq 1.0$).

![Official PDEBench 2D Darcy Flow Results](results/fig14_pdebench_darcy.png)

---

### 2. True 3D Volumetric Heterogeneous PDE (`16³` Train → Zero-Shot `64³` = 262,144 Voxels, 64× Volume!)
Trained strictly on `16×16×16` noisy 3D porous rock with 1-voxel impermeable baffles and 3D distractors (zero 3D wall/BC/matrix labels). Standard 3D Self-Attention requires **`>275 GiB` per head** at `64³`.

| Model | Params | `16³` (1×) | `32³` (8× Vol) | `48³` (27× Vol) | **`64³` (64× Vol, 262K Vox)** | `64³` MSE | `64³` Latency / VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3D U-Net | 380K | 88.9% | 16.6% | 23.5% | -4.3% | 0.6821 | 12 ms / 174 MB |
| 3D ResNet | 335K | 90.8% | 50.7% | 28.9% | 16.0% | 0.5491 | 42 ms / 188 MB |
| FNO3D (3D FFT) | 1.39M | 86.7% | 27.8% | 28.3% | 8.8% | 0.5966 | 11 ms / 198 MB |
| **`RG-AMG-3D` (Ours)** | **4,009** (`345×` smaller!) | **99.99%** | **99.98%** | **99.94%** | **99.57%** | **`0.00282` (`211×` lower!)** | **254 ms / 352 MB** |

![3D Heterogeneous Core-Flooding PDE up to 64x64x64](results/fig13_3d_pde_64cubed.png)

---

### 3. Strict $O(N)$ Sparse 2D Continuous PDE (`16×16` Train → Zero-Shot `256×256` & `512×512`, 1,024× Area!)
Using exact **Decoupled-Wall Schur Elimination** + **Ohm's-Law Dimensionless Ruge–Stüben RG** (`models/rg_ebm_sparse.py`), the exact same **2,952-parameter `16×16` checkpoint** (zero retraining!) scales cleanly to `256×256` (`90.0%` noisy / `96.8%` clean $R^2$ vs. `531K` FNO2D `-19.9%` & `841K` U-Net `-213.7%`) and **`512×512` (`262,144` nodes) in `134.5 ms / 262 MB` — `462×` faster than FlashAttention 2D Transformer (`62.1 s`)**, collapsing 262K nodes into **26 macro-modes** across 9 scales (`nnz/N = 8.26`).

![O(N) Sparse RG-EBM-SA-AMG up to 256x256 & 512x512 vs FNO2D](results/fig12_sparse_pde_256x256.png)

---

### 4. 1D Unsupervised Context-Free Syntax-Tree Renormalization (`Depth 1–3` Train → `Depth 7` Zero-Shot!)
Deeply nested non-associative Mod-5 quasigroup trees ($+, -, \otimes(a,b)=(2a+3b+1)\bmod 5$; 20.0% uniform chance at every depth, 100% leaf sensitivity, **ZERO parse-tree labels, ZERO intermediate labels**).

| Model | Params | `D2–3` (ID) | `D4` (OOD) | `D5` (OOD) | `D6` (OOD) | **`D7` Extreme (`max_len=301`)** |
|---|---:|---:|---:|---:|---:|---:|
| 1D U-Net | 166K | 58.2% | 21.0% | 20.0% | 23.5% | 18.3% |
| 3-Layer Bi-GRU | 209K | 53.4% | 19.8% | 21.0% | 22.0% | 16.7% |
| 4-Layer RoPE Transformer | 135K | 19.8% | 18.8% | 21.0% | 23.5% | 28.3% |
| **`RG-KadanoffTree1D` (Ours)** | **48.4K** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** (**1,520 / 1,520 ZERO ERRORS!**) |

![1D Context-Free Hierarchical Syntax-Tree Renormalization](results/fig10_cfg_hierarchy.png)

---

### 5. 1D Non-Solvable Group Crucible ($S_5$, 120 Classes) & 2D Bottleneck Topology / Continuum Limit
- **1D Non-Solvable $S_5$ (`L=32` train → `L=128 / 512 / 1024`)**: `RG-Condense Lie` (`72.7K`, surjective $\exp(\mathfrak{so}(5))$ + Principle of Least Action) hits **96.8% / 90.5% / 67.8%** noisy (**95.3%** clean at `L=512`, **81.5%** at `L=1024` — 32× length!), while U-Net, ResNet, RoPE Transformer, and Diagonal SSM ALL collapse to **0.8%–1.1%** at `L=512`.
- **2D Bottleneck Topology (`16×16` train, ZERO wall labels, 3-Seed Rigor `42/100/2026`)**: `RG-Condense2D` (`42K`) achieves **`100.00 ± 0.00%` far-probe / `99.87 ± 0.10%` F1 / `79.86 ± 4.28%` exact whole-grid** on `64×64` (all 4 baselines: `45.8%–55.0%` probe, `0.0%` exact). Sparse `RGCondenseSparse2D` hits **`100.0%` clean exact whole-grid / `0.000%` wall leak** on `256×256` (`11,651`-step corridors!) and runs **`512×512` in `102.4 ms / 517 MB` (`606×` faster than FlashAttn Transformer)**.
- **Continuum Limit ($\Delta x = 1/16 \to 1/32 \to 1/64$, unseen curved cavities, zero retraining)**: **`100.0%` F1 / `100.0%` Probe at all 3 resolutions** ([fig6](results/fig6_continuum_limit.png)).

<details>
<summary><b>Click to expand 1D S5 Grand Slam, 2D 512×512 Sparse Scaling & Continuum Limit Figures</b></summary>

![1D Grand Slam Extrapolation](results/fig1_1d_grand_slam.png)
![2D O(N) Sparse Scaling up to 512x512](results/fig8_sparse_scaling_256x256.png)
![Continuum Limit Discretization Invariance](results/fig6_continuum_limit.png)

</details>

---

## Quickstart & Full Reproduction

### 1. Environment Setup
```bash
git clone https://github.com/heht24-cyber/rg-condensation.git
cd rg-condensation
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

### 2. Reproduce Official PDEBench, *The Well* (NeurIPS '24/25), 3D Volumetric & 2025 *FineWeb-Edu* LM Benchmarks
```bash
# Download & MD5-verify official PDEBench HDF5 datasets (Darcy beta=1.0/100.0 + 2D Diffusion-Reaction)
python scripts/download_pdebench.py

# Run Official PDEBench 2D Darcy Flow & 2D Nonlinear Diffusion-Reaction (91-step rollout + 32->128 16x CFL!)
python exp_pdebench_darcy.py
python run_pdebench_rg_refined.py
python exp_pdebench_diff_react.py

# Run Polymathic AI 'The Well' (NeurIPS 2024/2025) Gray-Scott Turing Mazes (after placing valid/test_maze.hdf5 in data/the_well/)
python exp_the_well_gray_scott.py

# Fetch 2024-2025 FineWeb-Edu (12.55 MB) & run 6-Model Frontier Causal LM Showdown (RG-LM v3 vs MoBA/NSA, Gated DeltaNet, YaRN, ALiBi, RoPE)
python scripts/fetch_fineweb_edu.py
python exp_rg_lm_2025_frontier.py

# Run 3D Volumetric Heterogeneous PDE (16^3 train -> zero-shot 32^3, 48^3, 64^3 = 262,144 voxels)
python exp_3d_heterogeneous_pde.py
```

### 3. Reproduce 1D Group Automata, Hierarchical CFG Trees & 2D Sparse/PDE Suite
```bash
# 1D Group Automata (Polarity, S3, Non-Solvable S5) & Unsupervised Context-Free Trees
python train_eval_1d.py --task polarity --models unet resnet transformer ssm rg_lie --n_train 5000 --epochs 35
python train_eval_1d.py --task s3       --models unet resnet transformer ssm rg_lie --n_train 6000 --epochs 45
python train_eval_1d.py --task s5       --models unet resnet transformer ssm rg_lie --n_train 8000 --epochs 45
python visualize_1d.py
python exp_1d_kadanoff_tree.py

# 2D Bottleneck Topology, O(N) Sparse Scaling (up to 512x512), Continuum Limit & 3-Seed Rigor
python train_eval_2d.py --models unet resnet transformer deep_think rg_2d --n_train 2000 --epochs 35
python exp_2d_sparse_scaling.py
python probe_sparse_clean_256.py
python test_continuum_limit_2d.py
python exp_2d_multiseed.py
python visualize_2d.py

# 2D Continuous Harmonic PDE, Sparse RG-EBM-SA-AMG (512x512 vs FNO2D) & 3-Phase Darcy Flow
python exp_2d_harmonic_pde.py
python exp_2d_rg_ebm_amg.py
python exp_2d_rg_ebm_sa_amg.py
python exp_2d_pde_sparse_scaling.py
python exp_2d_darcy_flow.py
```

---

## Repository Layout
```text
rg-condensation/
├── paper/                          # Full TMLR-formatted LaTeX paper (preprint & double-blind PDFs)
├── THEORY.md                       # 8 formal mathematical propositions & proofs
├── docs/REPORT_ZH.md               # Full Chinese research report & honest failure autopsies
├── models/
│   ├── rg_condense_1d.py           # 1D RG-Condense Lie (surjective exp(so(5)) + Least Action)
│   ├── rg_lm.py / rg_lm_v3.py      # 100% GPU-Parallel Zero-Dilution Top-K Sparse AMAX RG-LM v3
│   ├── lm_frontier_baselines.py    # 2022-2025 Baselines: Gated DeltaNet (ICLR '25), MoBA/NSA, YaRN, ALiBi, RoPE
│   ├── rg_condense.py              # 2D Potts Phase-Coherence + Quartic Percolation RG
│   ├── rg_condense_sparse.py       # Strict O(N) Euler-Planar Sparse 2D Topology Engine (512x512)
│   ├── rg_ebm_sparse.py            # Strict O(N) Sparse Smoothed-Aggregation PDE Engine (512x512)
│   ├── rg_amg_implicit.py          # Universal 2D/3D O(N) Implicit-Adjoint Sparse AMG-PCG Engine
│   ├── imex_rg_amg.py              # 2nd-Order Strang-SDIRK2 Semi-Implicit IMEX-RG-AMG Nonlinear PDE Solver
│   ├── pde_rollout_baselines.py    # Residual Autoregressive FNO2D, U-Net, Transolver2D & ExplicitFD Ablation
│   ├── fno_baseline.py             # 2D Fourier Neural Operator (Li et al., ICLR 2021)
│   ├── transolver_baseline.py      # 2D Physics-Attention Transolver (Wu et al., ICML 2024)
│   ├── baselines.py                # 2D U-Net, ResNet, FlashAttn Transformer, DeepThinking
│   └── baselines_1d.py             # 1D U-Net, ResNet, RoPE Transformer, Diagonal SSM
├── data/
│   ├── seq_crucible_1d.py          # 1D Polarity / S3 / Non-Solvable S5 generators
│   └── bottleneck_world.py         # 2D 1-pixel bottleneck maze & continuum-limit generators
├── scripts/
│   ├── download_pdebench.py        # Resumable MD5-verified official PDEBench downloader (Darcy & Diff-React)
│   └── fetch_fineweb_edu.py        # Clean document-split 2024-2025 FineWeb-Edu fetcher
├── exp_*.py / train_eval_*.py      # End-to-end reproducible experiment & visualization scripts
└── results/                        # JSON logs + 18 publication-grade figures (fig1..fig18)
```

## Citation
```bibtex
@misc{he2026rgcondense,
  author    = {He, Haotian},
  title     = {RG-Condense: Least-Action Renormalization Group Condensation for Scale-Invariant Reasoning, Continuous Physics, and Long-Context Sequences},
  year      = {2026},
  month     = nov,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24563761},
  url       = {https://doi.org/10.5281/zenodo.24563761}
}
```
