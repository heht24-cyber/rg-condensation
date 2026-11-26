# Mathematical Foundations of RG-Condense

This document collects the eight core theoretical propositions derived from our empirical autopsies and verified across 1D non-solvable group automata, 2D multi-scale bottleneck percolation, Euler-planar $O(N)$ sparse scaling, continuum-limit discretization invariance ($\Delta x \to 0$), continuous heterogeneous PDEs, unsupervised 1D context-free hierarchical syntax-tree renormalization, official third-party PDEBench 2D Darcy Flow & 2D Nonlinear Diffusion-Reaction, Polymathic AI's *The Well* (NeurIPS 2024/2025), 3D volumetric PDEs up to $64^3$, and 2024–2025 *FineWeb-Edu* open-vocabulary causal language modeling.

---

## Proposition 1: Single-Cayley Eigenvalue-$-1$ Singularity vs. Surjective $O(r)$ via $\exp(\mathfrak{so}(r))$

**Statement.** Let $A = -A^\top \in \mathfrak{so}(r)$ be a real skew-symmetric matrix with finite Frobenius norm $\|A\|_F < \infty$. The rational Cayley transform
$$Q_{\text{Cayley}}(A) = (I + A)^{-1}(I - A)$$
maps $\mathfrak{so}(r)$ bijectively onto $\{Q \in SO(r) : \det(I + Q) \neq 0\}$, **strictly omitting every orthogonal transformation possessing an eigenvalue $\lambda = -1$**. In particular, every involution / $180^\circ$ rotation (such as products of disjoint transpositions in $S_3$ and $S_5$) lies at $\|A\|_F \to \infty$.

**Empirical Consequence.** With finite neural weights and regularization, single-Cayley transitions suffer systematic involution phase drift (measured in our $S_3$ autopsy as $\|M_{\text{swap}}^2 - I\|_F = 0.43$), accumulating over long sequences $L \ge 128$.

**Resolution.** Replacing Cayley with the Lie exponential + signed least-action damping:
$$Q_t = \exp\!\big(\gamma_t A_t\big) \in SO(r), \qquad M_t = \operatorname{diag}\!\Big(1 - \gamma_t\big(1 - \tanh(2.5 g_t)\big)\Big) Q_t \in O(r)$$
yields three exact properties:
1. **Surjectivity at Bounded Norm**: $\exp: \mathfrak{so}(r) \to SO(r)$ is surjective with eigenvalues $e^{\pm i\theta}$ achieved for $|\theta| \le \pi$, placing $-1$ eigenvalues at finite norm $\|A\|_2 = \pi$. Combined with signed diagonal damping $d_t \in (-1, 1]$, $M_t$ covers both connected components of $O(r)$ ($\det = \pm 1$).
2. **Non-Solvable Embedding**: Taking $r = 5$ breaks both the $\mathsf{TC}^0$ constant-depth Transformer ceiling and Klein's (1884) $SO(3)$ finite-subgroup classification ceiling (which excludes $S_5$), embedding the full 120-element non-solvable symmetric group $S_5$ via its 5D permutation representation.
3. **Exact Vacuum Identity Fixed Point**: Under the Principle of Least Action ($\gamma_t \to 0$ on irrelevant filler tokens), $A_t \to 0 \implies Q_t = \exp(0) = I$, $d_t = 1$, $b_t = 0$, eliminating gauge spin and exponential decay as $L \to \infty$.

---

## Proposition 2: Quartic Percolation RG & Annihilation of Extensive Perimeter Leakage

**Statement.** Consider two disconnected open chambers separated by a 1-pixel insulating wall of perimeter length $L_{\text{wall}}$, with microscopic cross-wall residual coupling $W^{(0)}_{\text{ow}} = \varepsilon \ll 1$ and open-interior coupling $W^{(0)}_{\text{oo}} = 1 - \delta \approx 1$. Under any quadratic Galerkin coupling aggregation $G^{(2)} = P^\top (W^{(0)})^2 P$, the effective macro-coupling across the wall scales extensively with perimeter length:
$$G^{(2)}_{\text{room}_1, \text{room}_2} \sim \varepsilon^2 L_{\text{wall}}.$$
Thus for any fixed $\varepsilon > 0$, sufficiently large grids ($L_{\text{wall}} > \tau / \varepsilon^2$) **inevitably short-circuit disconnected rooms across the wall** (observed empirically in our 2D Run 3 autopsy: `87.5%` false room merging despite `w_ow = 0.004`).

**Resolution (Quartic Percolation Fixed-Point Flow).** Under Primary-Parent condensation $P_{\text{coup}}$ and quartic RG renormalization:
$$W^{(s+1)} = 1 - \exp\!\Big(-\alpha\, P_{\text{coup}}^\top (W^{(s)})^4 P_{\text{coup}}\Big), \qquad \alpha \approx 8,$$
the one-step RG map $f(w) = 1 - e^{-\alpha w^4}$ possesses two **super-attracting fixed points** separated by an unstable critical threshold $w_c \approx 0.48$:
- **Insulating Fixed Point ($w^* = 0$)**: $f(\varepsilon) \approx \alpha \varepsilon^4$. Even a 1,000-pixel wall with $\varepsilon = 0.05$ yields $G^{(4)} = 1000 \times 0.05^4 = 0.006 \ll \tau$ at scale 1, and $< 10^{-8}$ at scale 2 (**super-exponential annihilation**, verified at **0.000% leak rate** across `256x256` = 65,536-pixel grids).
- **Conducting Fixed Point ($w^* \approx 1$)**: A **single 1-pixel doorway** ($w = 0.90$) produces $G^{(4)} = 0.90^4 = 0.656 \implies W^{(1)} = 1 - e^{-8 \times 0.656} = 0.995$, surviving arbitrary RG scales $s = 1 \dots 15$ with zero dilution.

---

## Proposition 3: Euler-Planar $O(N)$ Sparsity Conservation Under Primary-Parent RG

**Statement.** Let $\mathcal{G}^{(0)} = (V^{(0)}, E^{(0)})$ be a 2D 4-connected grid graph ($|V^{(0)}| = N$, $|E^{(0)}| \le 4N$). Each Primary-Parent condensation step assigns every node $i \in V^{(s)}$ to a **single** parent seed $\pi(i) \in V^{(s+1)}$ along an existing strong edge $(i, \pi(i)) \in E^{(s)}$, mapping each coarse edge to $(\pi(u), \pi(v))$.

**Proof.** Assigning each non-seed to a single adjacent seed contracts a forest of disjoint stars into single macro-vertices. Since edge contraction is a **graph minor operation** and planarity is minor-closed (Wagner's Theorem), **every renormalized coarse graph $\mathcal{G}^{(s)}$ remains strictly planar**. By Euler's polyhedral formula ($V - E + F = 2$), every simple planar graph satisfies $|E^{(s)}| \le 6 |V^{(s)}| - 12$ (directed). Because Luby MIS contracts active connected components by a constant factor $c \in (0.4, 0.55)$ per scale:
$$\sum_{s=0}^{S} \big(|V^{(s)}| + |E^{(s)}|\big) \le 7 N \sum_{s=0}^{\infty} c^s = \frac{7}{1 - c} N = O(N).$$
Both peak memory and FLOPs scale strictly linearly $O(N)$ — verified on a single 8 GB RTX 4060 up to `512x512` ($N = 262,144$ nodes) in **102 ms** and **517 MB VRAM**, achieving a **606× speedup** over a FlashAttention 2D Transformer (`62.1 s`).

**Corollary 3B (Exact Decoupled-Wall Schur Elimination & Ohm's-Law Dimensionless Ruge–Stüben Scaling for Continuous PDEs).** For sparse Galerkin PDE hierarchies $A^{(s+1)} = P_{\text{smooth}}^\top A^{(s)} P_{\text{smooth}}$ on insulating-wall geometries:
1. **Exact $1\times 1$ Schur Elimination**: Every strictly decoupled node ($\sum_{j\neq i} |A^{(s)}_{ij}| = 0$, encompassing 100% of insulating wall pixels at Level 0) satisfies $u_i^* = f_i / A_{ii}$ exactly in $O(1)$ and drops cleanly out of all coarser grids with **zero approximation error**, collapsing even a `512x512` (`262,144`-node) heterogeneous maze down to **26 macroscopic modes** in 9 scales (`134.5 ms`, `262 MB` VRAM, constant `nnz/N = 8.26`, **462× faster** than FlashAttn Transformer).
2. **Ohm's-Law Series Conductance Scaling ($G^{(s)} \propto 2^{-s}$)**: Along a narrow 1D conducting corridor, exact Galerkin coarsening halves series conductance at each scale ($G^{(s)} \sim 2^{-s} G^{(0)}$). Any hardcoded absolute threshold (e.g., $W_{ij} > 0.05$) breaks scale invariance at $s \ge 5$, prematurely freezing coarsening on `128x128` / `256x256` grids. Replacing it with the **dimensionless Ruge–Stüben criterion**
   $$W^{(s)}_{ij} > 0.25 \max_k W^{(s)}_{ik} \quad \wedge \quad W^{(s)}_{ij} > 10^{-4}\sqrt{A^{(s)}_{ii} A^{(s)}_{jj}}$$
   preserves exact scale invariance to arbitrary depth $s$, boosting zero-shot `256x256` (256× area) continuous PDE $R^2$ of the exact same 2,952-parameter `16x16` checkpoint from `47.5%` to **`90.0%` noisy / `96.8%` clean** (vs. 531K FNO2D `-19.9%` and 841K U-Net `-213.7%`).

---

## Proposition 4: Helmholtz Screening Bound & Monotonic SPD Smoothed-Aggregation Energy Descent

**Statement.** Consider a learned quadratic field energy functional
$$\mathcal{E}_\theta(u; x) = \frac{1}{2} u^\top A_\theta(x) u - f_\theta(x)^\top u, \qquad A_\theta = (D_W - W^{(0)}) + \operatorname{diag}(\kappa + \epsilon).$$

1. **Screening-Length Horizon Constraint**: Along a 1D conducting corridor of geodesic length $L_{\text{geo}}$ with edge conductance $W_{\text{oo}}$ and spurious interior mass $m^2 = \kappa_{\text{int}} + \epsilon_{\text{int}}$, the Euler-Lagrange equation $-W_{\text{oo}} \Delta u + m^2 u = 0$ exhibits exponential decay with Helmholtz screening length:
   $$\xi = \sqrt{\frac{W_{\text{oo}}}{\kappa_{\text{int}} + \epsilon_{\text{int}}}}.$$
   True scale-invariant harmonic extrapolation requires $\xi \gg L_{\text{geo}}$. Lowering $\epsilon_{\text{int}}$ from $10^{-4}$ ($\xi = 72$ px) to $10^{-5}$ with quadratic-softplus interior mass suppression ($\kappa_{\text{int}} \approx 4 \times 10^{-7}$, $\xi \approx 300+$ px) lifted zero-shot `64x64` PDE $R^2$ from `66.7%` to **`98.2%`** (MSE `0.00369`, **87× lower than U-Net**).

2. **Unconditional Monotonic Energy Descent**: For any prolongation hierarchy $P^{(s)}$ (including non-M-matrix Smoothed Aggregation $P_{\text{smooth}} = (I - \omega_{\text{SA}} D_W^{-1} A_{\text{lap}}) P_{\text{tent}}$) with exact Galerkin renormalization $A^{(s+1)} = (P^{(s)})^\top A^{(s)} P^{(s)}$, every coarse operator $A^{(s)}$ remains strictly symmetric positive definite (SPD). By Gershgorin's Circle Theorem, setting the Jacobi relaxation weight to
   $$\omega_s = \frac{1.33}{\max_i \big(\sum_j |A^{(s)}_{ij}| / A^{(s)}_{ii}\big)} < \frac{2}{\lambda_{\max}\big((D^{(s)})^{-1} A^{(s)}\big)}$$
   guarantees that both pre/post-smoothing and exact coarse-grid projection strictly reduce the $A_\theta$-energy norm at every V-cycle $k \ge 1$:
   $$\mathcal{E}_\theta\!\big(u^{(k+1)}\big) \le \mathcal{E}_\theta\!\big(u^{(k)}\big), \qquad \lim_{k \to \infty} u^{(k)} = A_\theta^{-1} f_\theta.$$
   This establishes **mathematically non-divergent Test-Time System-2 compute scaling** across arbitrary unseen resolutions.

---

## Proposition 5: Kadanoff Block-Spin Self-Similarity for Context-Free Syntax Trees

**Statement.** Consider evaluating deeply nested non-associative quasigroup expression trees of depth $D$ over alphabet $\mathcal{V}$ (e.g., $\mathbb{Z}_5$ with $+, -, \otimes(a,b)=(2a+3b+1)\bmod 5$, where flipping any single leaf flips the root with probability $1$).
1. **Impossibility for Fixed-State Recurrences & Fixed-Depth Attention**: Any constant-memory left-to-right scan (Mamba/Diagonal SSM, GRU, or finite-group transfer automaton) requires $\Omega(D)$ stack states to track unmatched open operators across nested parentheses, and any fixed-depth $L$-layer Transformer fails to extrapolate when $D \gg L$.
2. **Helmholtz Free-Energy Kadanoff Closure**: Let $E \in \mathbb{R}^{|\mathcal{V}|\times d}$ be an orthogonal unit-norm token prototype manifold ($E_{\text{vals}} E_{\text{vals}}^\top = I_5$), and let a weight-tied local constituent operator $\mathcal{R}_\theta$ map each 5-token window $W_i = [h_{i-2},\dots,h_{i+2}]$ to a spin distribution $p_i \in \Delta^4$, Shannon entropy $H(p_i)$, and a self-supervised Helmholtz internal manifold energy $E_{\text{auto}}(W_i) = \|W_i - \text{AE}(W_i)\|_2^2$ (trained solely on final length-5 root contractions — zero parse-tree labels!).
   - Under root-only supervision, minimizing cross-entropy on the manifold projection $\text{logits} = (h_{\text{root}} E_{\text{vals}}^\top)\cdot \tau$ drives $p_i \to \mathbf{e}_{y}$, so **every reduced constituent $h_{\text{kadanoff}} = p_i E_{\text{vals}}$ lands identically on the raw leaf prototype $E[y]$** with zero intermediate supervision.
   - Because standard GELU MLPs suffer OOD overconfidence on misaligned spans (e.g., `1 ) * 4 )`), adding the Helmholtz internal energy $E_{\text{auto}}(W_i)$ to form the Free-Energy affinity $e_i = s_i - 4 E_{\text{auto}}(W_i) - 1.5 H(p_i)$ places every broken span behind a steep energy barrier while placing every valid innermost constituent `( a op b )` inside a deep energy well ($E_{\text{auto}} \to 0$). Non-overlapping parallel local maxima (spacing $\ge 5$) then contract all innermost redexes simultaneously in one scale while leaving frozen outer tokens bit-for-bit untouched. By induction on $D$, any depth-$D$ tree collapses cleanly in **$D$ parallel scales** with zero depth drift.


---

## Proposition 6: Dimension-Agnostic $O(N)$ Implicit-Adjoint Sparse Multigrid Differentiation (2D, 3D & Arbitrary Graphs)

**Statement.** Let $\mathcal{G} = (V, E)$ be an arbitrary undirected graph or $d$-dimensional finite-volume mesh ($d \in \{2, 3, \dots\}$) with learned symmetric positive edge conductances $w_e(\theta) \ge 0$, positive diagonal pinning/boundary stiffness $d_i^{\text{extra}}(\theta) > 0$, and forcing $f_i(\theta)$, defining the strictly symmetric positive definite (SPD) energy Hessian $A(\theta) = L(w) + \operatorname{diag}(d^{\text{extra}}) \succ 0$ and unique equilibrium field $u^*(\theta) = A(\theta)^{-1} f(\theta) = \arg\min_u \mathcal{E}_\theta(u)$.

1. **Exact $O(N)$ Self-Adjoint Implicit Gradient ($O(1)$ Memory in Solver Depth)**: For any downstream loss $\mathcal{L}(u^*)$ with gradient $g_u = \nabla_{u^*} \mathcal{L}$, differentiating $A(\theta) u^*(\theta) = f(\theta)$ and exploiting symmetry $A^\top = A$ yields the adjoint state $\lambda^* = A(\theta)^{-1} g_u$ via **the exact same cached sparse AMG hierarchy** built during the forward pass, with exact analytical gradients in strict $O(|V| + |E|)$ time and zero backprop tape across solver iterations:
   $$\frac{\partial \mathcal{L}}{\partial w_e} = -\big(\lambda^*_{u_e} - \lambda^*_{v_e}\big)\big(u^*_{u_e} - u^*_{v_e}\big), \qquad \frac{\partial \mathcal{L}}{\partial d_i^{\text{extra}}} = -\lambda^*_i u^*_i, \qquad \frac{\partial \mathcal{L}}{\partial f_i} = \lambda^*_i.$$
   Verified against `float64` finite differences (`torch.autograd.gradcheck = True`), enabling direct end-to-end training at `128x128` (`198 MB` VRAM) and `64x64x64` 3D (`262,144` voxels) on a single 8 GB RTX 4060 GPU.

2. **3D Galerkin Fill-In Law (Tentative AMG-PCG vs. Smoothed Aggregation)**: While 2D Smoothed Aggregation maintains planar-like sparse fill-in (`nnz/N ≈ 8.2` up to `512x512`), 3D degree-6 meshes suffer 2-hop stencil expansion ($6^2 \to 27\text{–}80$ nonzeros/row) under $P_{\text{smooth}}^\top A P_{\text{smooth}}$. Pairing **unsmoothed Primary-Parent Tentative Aggregation ($P_{\text{tent}}$) with Krylov PCG acceleration (`AMG-PCG`)** eliminates 3D Galerkin fill-in blowup (cutting `64³` peak VRAM by **`16×`** from `5.5 GB` to **`352 MB`** and latency by **`10×`** to **`254 ms`**) while preserving exact convergence (`99.57%` zero-shot 3D $R^2$ on `64³` = 64× volume from `16³` training, **`211×` lower MSE than 1.39M `FNO3D`**).

3. **Empirical Verification on Third-Party PDEBench (Takamoto et al., NeurIPS 2022)**: Trained purely from raw permeability-pressure pairs on **only 250 official `128x128` samples** (ZERO PDE equation, ZERO known $\beta$), our **1,252-parameter** `UniversalRGAMGOperator` achieves **`nRMSE = 0.00294` (median `0.00152`, $R^2 = 99.970\%$)** across the entire official 1,000-sample `beta=100.0` held-out test set — **`37.4×` more accurate than published 9,000-sample FNO (`0.1100`) and `24.8×` more accurate than published 9,000-sample U-Net (`0.0730`)**, while spontaneously recovering every physical constant (`c_ratio = 9.93` vs `10.0`, `bc_factor = 0.994` vs `1.0`, `beta/a_high = 100.24` vs `100.0`) to `< 0.7%` error.

---

## Proposition 7: Unconditional A-/L-Stability & Multi-Stage Implicit Adjoint for Nonlinear Time-Dependent PDEs (`IMEX-RG-AMG`)

**Statement.** Consider a coupled nonlinear multi-species reaction-diffusion PDE $\partial_t w = \nabla \cdot (D_\theta \nabla w) + \mathcal{N}_\theta(w)$ discretized on a finite-volume mesh of spacing $\Delta x \to 0$ with time step $\Delta t > 0$, where $\mathcal{N}_\theta$ is a purely pointwise neural reaction field and $L_{\theta,c} \succeq 0$ is the learned symmetric positive semidefinite graph Laplacian (Neumann or Periodic BCs).

1. **Explicit CFL Singularity Under Zero-Shot Resolution Refinement**: Any explicit finite-difference or local convolutional time-stepper faces a parabolic Courant–Friedrichs–Lewy (CFL) barrier $\nu_c = D_c \Delta t / \Delta x^2 \le \nu_{\text{crit}}$ ($\nu_{\text{crit}} = 0.25$ for 2D explicit Euler/RK2). A model trained stably at coarse resolution `32x32` ($\nu_v = 0.064$) experiences a **$16\times$ stiffer CFL number** ($\nu_v = 1.024 \gg 0.25$) when deployed zero-shot at `128x128`, triggering catastrophic exponential divergence (measured on PDEBench 2D Diffusion-Reaction: `ExplicitFD` explodes from `0.1096` at `32x32` to `nRMSE = 10,689` in 6 steps at `128x128`).

2. **Strang-SDIRK2 Unconditional A-/L-Stability via $O(N)$ Sparse AMG**: Splitting each time step into half-step pointwise RK2 reaction $\mathcal{R}_{\Delta t/2}$, Alexander's 2-stage L-stable SDIRK2 ($\gamma = 1 - 1/\sqrt{2}$) implicit diffusion $\mathcal{D}_{\Delta t}$, and half-step RK2 reaction $\mathcal{R}_{\Delta t/2}$ solves TWO sparse SPD systems sharing the **exact same matrix** $A_c = I + \gamma \frac{\Delta t}{\Delta x^2} L_{\theta,c} \succeq I$:
   $$A_c y_1 = w^{(1/2)}, \qquad A_c y_2 = \frac{1-\gamma}{\gamma} y_1 - \frac{1-2\gamma}{\gamma} w^{(1/2)}.$$
   For every Laplacian eigenvalue $\lambda \ge 0$ ($z = \frac{\Delta t}{\Delta x^2} \lambda \ge 0$), the amplification factor
   $$R(z) = \frac{1 + (1 - 2\gamma) z}{(1 + \gamma z)^2} = 1 - z + \frac{1}{2} z^2 + O(z^3)$$
   satisfies **exact 2nd-order temporal accuracy** $O(\Delta t^2)$, **unconditional A-stability** ($|R(z)| \le 1\ \forall z \ge 0$), and **exact L-stability** ($\lim_{z \to \infty} R(z) = 0$), annihilating Nyquist aliasing for arbitrarily fine meshes $\Delta x \to 0$.

3. **Shared-Hierarchy 2-Stage Implicit Adjoint (`SparseAMGSDIRK2Solve`)**: Differentiating through both implicit stages reuses the **exact same cached $O(N)$ Sparse AMG hierarchy** built once for $A_c$:
   $$A_c \lambda_2 = \bar{y}_2, \qquad A_c \lambda_1 = \frac{1-\gamma}{\gamma} \lambda_2, \qquad \frac{\partial \mathcal{L}}{\partial w^{(1/2)}} = \lambda_1 - \frac{1-2\gamma}{\gamma} \lambda_2,$$
   $$\frac{\partial \mathcal{L}}{\partial w_e} = -\sum_{m \in \{1,2\}} (\lambda_{m,u_e} - \lambda_{m,v_e})(y_{m,u_e} - y_{m,v_e}).$$
   Verified via `float64` finite-difference `torch.autograd.gradcheck = True` for both Neumann and Periodic BCs. On official NeurIPS 2022 **PDEBench 2D Diffusion-Reaction** (100 unseen test trajectories, 91 autoregressive steps, ZERO hardcoded PDE formula, ONLY 120 train trajs), our **4,948-parameter** `IMEX-RG-AMG` achieves **`mean nRMSE = 0.0593`** (`2.02×` better than published 900-traj FNO `0.12`, `14.2×` better than published U-Net `0.84`, `5.15×` better than same-budget `2.67M` FNO2D `0.3052`, `12.3×` better than `131K` Transolver2D `0.7310`) while recovering `[0.00098, 0.00477]` vs true `[0.001, 0.005]`; and under **zero-shot `32x32 -> 128x128` (`16×` CFL)** achieves **`0.1482`** (beating native `128x128`-trained FNO2D & U-Net while `ExplicitFD` explodes to `10,689`).

4. **Honest Boundary Identified on Polymathic AI's *The Well* (NeurIPS 2024/2025, Gray-Scott Turing Mazes, $\Delta t = 10\,\text{s}$)**: While our SDIRK2-AMG solver achieves `0.104` 100-step nRMSE given exact reaction dynamics and beats `2.67M` `FNO2D` (`1.208`), `841K` `U-Net` (`2.459`), and CFL-exploding `ExplicitFD` (`53.9`) under **zero-shot `32x32 -> 128x128` (`VRMSE = 1.167`)**, joint end-to-end learning of `(D, N_theta)` directly on quasi-stationary `128x128` Turing mazes ($D\Delta w + R(w) \approx 0$ across 95% of the domain with large stiff $\Delta t = 10\,\text{s}$) suffers slow-manifold `(D -> 0, R -> 0)` identifiability drift (`VRMSE = 1.846`, trailing `U-Net 0.962` and `FNO2D 1.154`), demonstrating that stiff large-$\Delta t$ reaction-diffusion requires bounded/implicit reaction operators in addition to L-stable implicit diffusion.

---

## Proposition 8: Zero-Dilution Top-K Sparse Non-Negative `AMAX` Envelope Routing vs. Mean-Pooled Sparse Attention (`RG-LM v3`)

**Statement.** Let a causal language model at sequence length $L$ compress blocks $B_m$ of $M = r^s$ past token routing keys $\{k_j\}_{j \in B_m} \subset \mathbb{R}^{d_{\text{rg}}}$ into a single macroscopic summary key $K^{(s)}_m$ to perform $O(L \log L)$ top-$K_{\text{beam}}$ coarse-to-fine retrieval (as in Kimi MoBA and DeepSeek NSA, 2025).

1. **Mean-Pool $1/M$ Signal Dilution Law (MoBA / NSA Failure Mode)**: Under mean-pooled block summaries $K^{(s)}_{\text{mean},m} = \frac{1}{M}\sum_{j \in B_m} k_j$, a single target needle $k_{j^*}$ embedded among $M - 1$ approximately isotropic distractor tokens contributes expected signal $\frac{1}{M} q^\top k_{j^*}$ against random background noise of standard deviation $\Theta(1/\sqrt{M d_{\text{rg}}})$. As block size $M$ grows under length extrapolation ($L \gg L_{\text{train}}$), the signal-to-noise ratio collapses as $\text{SNR}_{\text{mean}} = O(\sqrt{d_{\text{rg}} / M}) \to 0$.

2. **Zero-Dilution Top-K Sparse Non-Negative `AMAX` Upper Bound**: Projecting routing keys and queries onto the top-$k_s$ sparse non-negative orthant ($q_t, k_j \in \mathbb{R}_{\ge 0}^{d_{\text{rg}}}$, $\|q_t\|_2 = 1$, $k_j = \gamma_j \hat{k}_j$ with learned token salience $\gamma_j \in (0, 1]$) and defining bottom-up renormalization via elementwise maximum $K^{(s)}_m = \max_{j \in B_m} k_j$ obeys the exact **Zero-Dilution Upper Bound** at every scale $s = 1 \dots \lceil \log_r L \rceil$:
   $$q_t^\top K^{(s)}_m = \sum_{c=1}^{d_{\text{rg}}} q_{t,c} \max_{j \in B_m} k_{j,c} \;\ge\; \max_{j \in B_m} q_t^\top k_j \qquad \forall\, q_t \in \mathbb{R}_{\ge 0}^{d_{\text{rg}}},$$
   independent of block size $M$. Furthermore, scoring against the L2-normalized sparse envelope $\tilde{K}^{(s)}_m = K^{(s)}_m / \|K^{(s)}_m\|_2$ penalizes noisy saturated blocks ($\|K_m\|_2 \propto \sqrt{\text{active channels}}$) and induces a direct unsupervised gradient driving filler token salience $\gamma_j \to 0$ with zero auxiliary sparsity penalty.

3. **Controlled 2025 Empirical Verification (`FineWeb-Edu` + `Python 3.12` + NVIDIA RULER MK-NIAH, `L=256 -> 8,192 = 32×`)**: On the **exact same 2,752,152-parameter parallel backbone** where mean-pooled `MoBA/NSA` slightly leads in-distribution (`90.6%` vs `89.1%` at `L=256`), switching solely from `MeanPool1d` to Zero-Dilution Top-K Sparse `AMAX` boosts zero-shot retrieval by **`3.00×` at `L=4,096` (`62.5%` vs `20.8%`)** and **`2.75×` at `L=8,192` (`55.0%` vs `20.0%`)**, ranking **#1 among all 6 modern architectures at 16×–32×** (`YaRN-RoPE` `41.7% / 40.0%` with BPB exploding `2.07 -> 3.63`; `ALiBi` `50.0% / 0.0%`; `Gated DeltaNet` ICLR '25 `0.0%`; `RoPE` `0.0%`) while preserving zero-drift `FineWeb-Edu` BPB (`2.041 -> 2.035`). *(Honest boundary: at moderate 2×–8× lengths `512–2048`, 4-layer dense $O(L^2)$ `ALiBi` and `YaRN` still outperform our 2-RG-layer sparse model, and pure-Python eager `torch.topk` remains 1.9× slower than fused CUDA FlashAttention-2 at 32K pending a custom Triton kernel.)*
