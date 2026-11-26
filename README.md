# RG-Condense: Least-Action Renormalization Group Condensation (1D, 2D & 3D)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Theory](https://img.shields.io/badge/Theory-6_Formal_Propositions-blue.svg)](THEORY.md)
[![Chinese Report](https://img.shields.io/badge/中文完整报告-REPORT__ZH.md-orange.svg)](docs/REPORT_ZH.md)

**Beyond fragmented $O(N^2)$ pairwise Attention and blurring geometric pooling**: an end-to-end physics-first neural architecture unifying **Least-Action Dynamic Condensation**, **Wilson–Kadanoff Renormalization Group (RG) Flows**, and **$O(N)$ Implicit-Adjoint Algebraic Multigrid (AMG)** across 1D non-solvable groups, 1D context-free syntax trees, 2D bottleneck percolation, continuum-limit PDEs ($\Delta x \to 0$), official NeurIPS 2022 **PDEBench**, and 3D volumetric fields ($64^3 = 262{,}144$ voxels).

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

See [**THEORY.md**](THEORY.md) for all **six formal mathematical propositions** (Surjective $\exp(\mathfrak{so}(5))$, Quartic Percolation RG, Euler-Planar $O(N)$ Sparsity + Corollary 3B, Helmholtz Screening & Monotonic SPD Energy Descent, Kadanoff Block-Spin Syntax-Tree Closure, and Dimension-Agnostic $O(N)$ Implicit-Adjoint Sparse Multigrid) and [**docs/REPORT_ZH.md**](docs/REPORT_ZH.md) for the full Chinese research report and ablation autopsies.

---

## Headline Verified Benchmarks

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

### 2. Reproduce Official PDEBench & 3D Volumetric Benchmarks
```bash
# Download & MD5-verify official PDEBench 2D Darcy Flow HDF5 datasets (~2.5 GB total)
python scripts/download_pdebench.py

# Run Official PDEBench 2D Darcy Flow (beta=1.0 zero-shot 32->128, full 128, & hardest beta=100.0)
python exp_pdebench_darcy.py
python run_pdebench_rg_refined.py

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
├── THEORY.md                       # 6 formal mathematical propositions & proofs
├── docs/REPORT_ZH.md               # Full Chinese research report & physical autopsies
├── models/
│   ├── rg_condense_1d.py           # 1D RG-Condense Lie (surjective exp(so(5)) + Least Action)
│   ├── rg_condense.py              # 2D Potts Phase-Coherence + Quartic Percolation RG
│   ├── rg_condense_sparse.py       # Strict O(N) Euler-Planar Sparse 2D Topology Engine (512x512)
│   ├── rg_ebm_sparse.py            # Strict O(N) Sparse Smoothed-Aggregation PDE Engine (512x512)
│   ├── rg_amg_implicit.py          # Universal 2D/3D O(N) Implicit-Adjoint Sparse AMG-PCG Engine
│   ├── fno_baseline.py             # 2D Fourier Neural Operator (Li et al., ICLR 2021)
│   ├── transolver_baseline.py      # 2D Physics-Attention Transolver (Wu et al., ICML 2024)
│   ├── baselines.py                # 2D U-Net, ResNet, FlashAttn Transformer, DeepThinking
│   └── baselines_1d.py             # 1D U-Net, ResNet, RoPE Transformer, Diagonal SSM
├── data/
│   ├── seq_crucible_1d.py          # 1D Polarity / S3 / Non-Solvable S5 generators
│   └── bottleneck_world.py         # 2D 1-pixel bottleneck maze & continuum-limit generators
├── scripts/download_pdebench.py    # Resumable MD5-verified official PDEBench downloader
├── exp_*.py / train_eval_*.py      # End-to-end reproducible experiment & visualization scripts
└── results/                        # JSON logs + 14 publication-grade figures (fig1..fig14)
```

## Citation
```bibtex
@misc{he2026rgcondense,
  author = {He, Haotian},
  title  = {RG-Condense: Least-Action Renormalization Group Condensation for 1D, 2D, and 3D Scale-Invariant Reasoning and Physics},
  year   = {2026},
  url    = {https://github.com/heht24-cyber/rg-condensation},
  note   = {Open-source research release (6 formal propositions, 1D S5/CFG, 2D/3D O(N) Sparse RG-AMG, Official PDEBench)}
}
```
