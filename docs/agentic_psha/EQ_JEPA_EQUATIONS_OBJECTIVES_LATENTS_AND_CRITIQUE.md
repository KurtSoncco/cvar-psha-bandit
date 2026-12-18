# Unified `EQ-JEPA + SeisGNO` Monograph: Equations, Latent Representations, Objectives, Assumptions & True-JEPA Critique

> **Companion LaTeX Manuscript**: [`docs/agentic_psha/eq_jepa_unified_monograph.tex`](eq_jepa_unified_monograph.tex)  
> **Unified Verification Runner (`G01–G27`)**: [`scripts/run_seisgno_hjepa_verification.py`](../../scripts/run_seisgno_hjepa_verification.py)  
> **Unified CUDA/ROCm GPU Training Pipeline**: [`scripts/train_unified_hjepa_seisgno_gpu.py`](../../scripts/train_unified_hjepa_seisgno_gpu.py)  
> **Lambda NVIDIA A10 (24 GB VRAM) Remote Runner**: [`scripts/sync_and_run_lambda_a10.sh`](../../scripts/sync_and_run_lambda_a10.sh)

---

## 1. Hierarchical World-Model Architecture & LeCun Configurator Boundary (`I1–I5`)

```mermaid
flowchart TB
    subgraph CFG["Semantic Configurator Boundary (Clef System-1 /v1/systemone -> System-2 /api/chat)"]
        M1["Field Inspection Memos"] -->|"Clamped [0,0.90] x [0.03,0.30]"| B0["Prior Belief b_0(theta_a)"]
        M2["Governance Directives"] -->|"Clamped alpha, CVaR caps, Budget"| C0["(alpha, r_macro, r_meso, B_max)"]
        M3["L4 Telemetry"] -->|"Gated by ParetoCertificationGatekeeper"| E0["Bounded EpistemicHJEPAConfig"]
    end

    subgraph WM["Certified Physical-Statistical World Model (PyTorch / NumPy)"]
        L0["L0: TwoScaleHJEPA (T-JEPA + EO-JEPA) — z_slow (64-D), z_fast_pure (128-D), Procrustes OOF NB r(z)"]
        L1["L1: Anisotropic Point-Process Decoder — Additive Bg + Omori Triggering + 2D Gauss-Legendre Disc"]
        L2["L2: 3D Finite-Fault Spectral & Waveform Generator — (R_JB, R_rup, R_x, Z_TOR), k_gm=14, z_dur, Exact H_PSA"]
        L3F0["L3 (f=0): PI-JEPA Operator-Split / AdditiveElastic — 4-Band z_band, 0-ODE Pretraining, Exact Slope=1"]
        L3F3["L3 (f=3): SeisGNO Graph Neural Operator — Buckingham-Pi, P_C Projectors, PICNN 2nd Law, Citardauq Energy"]
        L3F2["L3 (f=2): 3-Story Rayleigh MDOF / Multi-Story Frame NLTHA — 1.5*T1 Ring-Down + Static Unloading IDR_res"]
        L4["L4: 16-D Cornuet DM-AMIS + 3-Tier MFIS + Agentic-JEPA — Zhang-Stephens k_hat <= 0.50, Analytic W_max"]
        L5["L5: Two-Timescale POMDP-MPC & Portfolio MCKP+RU — Exact Particle Window Survival, 17-pt VoI, Autodiff Retrofit"]
    end

    L0 --> L1 --> L2
    L2 --> L3F0 & L3F3 & L3F2
    L3F0 & L3F3 & L3F2 --> L4 --> L5
    B0 --> L5
    C0 --> L4 & L5
    E0 --> L4
```

### Five Hard Certified Invariants
1. **I1 (Exogenous Hazard Separation)**: Infrastructure actions $a_t \in \mathcal{A}$ update only capacity $\theta_a$ or emit observations $o_t \sim p(o \mid D_t)$ into particle belief $b_t(\theta_a)$; $\partial \Lambda(z_{\text{eq}}, \Delta)/\partial a_t \equiv 0$.
2. **I2 (Prospective Seismicity Calibration)**: Undeclustered sequence counts preserve Negative-Binomial overdispersion $r(z_{\text{eq}})$ fit out-of-fold in a Procrustes-aligned latent gauge, with Helmstetter STAI completeness $M_c(t)$.
3. **I3 (Jointly Elicitable Tail Scoring)**: Tail forecasts $(\operatorname{VaR}_\alpha, \operatorname{CVaR}_\alpha)$ are scored strictly via bounded-domain exponential Fissler–Ziegel (2016) joint proper scoring rules ($\mathcal{G}_2(c) = 1 - e^{-c}$, $\gamma_1 = 0.25$):
   $$S_{\text{FZ}}^{\alpha}(v, c; y) = 0.25\bigl[(1-\alpha)(v-y)_+ + \alpha(y-v)_+\bigr] + (1 - e^{-c}) + e^{-c}\left(v + \frac{(y-v)_+}{1-\alpha} - c\right).$$
4. **I4 (Multi-Fidelity Physical Consistency)**: Every surrogate (`f=0` `AdditiveElasticHead`, `f=0` `PI-JEPA` `OperatorSplitStructuralHead`, and `f=3` `SeisGNO`) satisfies exact unit linear-elastic slope $\partial \ln \mu_d / \partial \ln(\mathrm{Sa}(T_1)/\eta) \to 1$ as $\mathrm{Sa} \to 0^+$.
5. **I5 (Unbiasedness & Tail Weight Stability)**: Exact 16-D Girsanov / Cornuet DM-AMIS likelihood ratios satisfy $\max_i w_i / \bar{w} \le W_{\max}$, $\hat{k}_{\text{ZS}} \le 0.50$, $\operatorname{ESS}/N \ge 0.15$, and 3-Tier Horvitz–Thompson + 2-fold cross-fitted control variates remain strictly unbiased.

---

## 2. Complete Latent-Representation Dictionary

| Layer | Latent Tensor | Space / Shape | Symmetry / Normalization | Cross-Layer Role |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | $z_{\text{slow}, t}$ | $\mathbb{R}^{64}$ | `LayerNorm` + $O(64)$ Procrustes | Secular 120-month gridded count/moment crustal loading state; drives macro planning & background rate $\lambda_{\text{bg}}$. |
| **L0** | $z_{\text{fast}, t}^{\text{pure}}$ | $\mathbb{R}^{128}$ | `LayerNorm`; **invariant** to $H_{\text{long}}, u_t$ | `T-JEPA` / `EO-JEPA` shortcut-free EMA target embedding of top-$M$ 30-day backward-age event tokens. |
| **L0** | $z_{\text{fast}, t}$ | $\mathbb{R}^{128}$ | `LayerNorm` + $O(128)$ Procrustes | Operational sequence latent fusing $z_{\text{fast}, t}^{\text{pure}}$, $z_{\text{slow}, t}$, 11-D Omori/moment excitation $x_{\text{exc}, t}$, and 6-D exogenous forcing $u_t$. |
| **L1** | $\psi_{\text{PP}}(z_{\text{eq}}, \Delta)$ | $\Delta^K \times \mathbb{R}_+^{4K+5}$ | Exact $\Delta$-linear bg additivity (`A5`) | $K$ rotated anisotropic fault Gaussians + $(K+1)$-th historical-cell background prior, $b$-value, and dispersion $r(z_{\text{eq}})$. |
| **L2** | $\xi_{\text{GM}} = (\varepsilon, z_{\text{dur}}, z_{\text{gm}})$ | $\mathbb{R}^{16} \sim \mathcal{N}(0, I_{16})$ | Orthogonal $O(14)$ Baker–Jayaram basis | Inter-event residual $\varepsilon$, Afshari–Stewart log-duration innovation $z_{\text{dur}}$, and 14-mode spectral shape vector $z_{\text{gm}}$. |
| **L2** | $(\delta S2S_{b,s}, \delta W_{e,s})$ | $\mathbb{R}^S \times \mathbb{R}^S$ | Off-diag spatial sill $\rho_0 = 0.486$, diag $1$ | Al Atik (2010) repeatable site-to-site epistemic branch residual & spatially correlated within-event residual ($\operatorname{Var} = \phi^2$). |
| **L3 (`f=0`)** | $z_{\text{band}}$ | $\mathbb{R}^4$ | Disjoint period bands (`Gate C5 = 1.0`) | `BandFactoredEncoder` embedding of $x_{\text{shape}}(T) = \ln\mathrm{Sa}(T) - \ln\mathrm{Sa}(T_{1,\text{eff}})$ across `[0.01–0.15, 0.15–0.50, 0.50–1.50, 1.50–10] s`. |
| **L3 (`f=0`)** | $(h_{\text{el}}, h_{\text{hy}}, h_{\text{in}})$ | $(\mathbb{R}^{32})^3$ | Zero-subtracted at $u_y = 0$ (`Gate C6`) | `PI-JEPA` Lie–Trotter operator-split sub-states for 3-story modal SRSS, hysteretic excursion/energy, and cyclic softening collapse. |
| **L3 (`f=3`)** | $(h_v, h_e)$ | $\mathbb{R}^{N_s \times D} \times \mathbb{R}^{\|E\| \times D}$ | $S_{N_s}$-equivariant, Buckingham $\Pi_{1:3}$ | `SeisGNO` nondimensionalized story-node and beam/column member embeddings enabling zero-shot $3\to 12+$ story transfer. |
| **L3 (`f=3`)** | $P_{\mathcal{C}}$ | $\mathbb{R}^{N_s \times N_s}$ | Sign & $\mathrm{SO}(\|\mathcal{C}\|)$-invariant (`Prop. 1`) | Cluster spectral projector $P_{\mathcal{C}} = \sum_{m \in \mathcal{C}} \phi_m \phi_m^\top M_L$ over near-degenerate modal frequencies. |
| **L3 (`f=3`)** | $z_m(t) = (\kappa_m^p, \beta_m)$ | $\mathbb{R}^2 \times \mathbb{R}_+^2$ per member | Discrete 2nd Law $\mathcal{D}_m^k \ge 0$ | Member-end plastic curvatures and PICNN hardening internal variables re-integrated on energy-projected $u^*(t)$ (`F5`). |
| **L4** | $(z_\theta, z_a, z_{\text{goal}})$ | $(\mathbb{R}^5)^3$ | Rolling replay buffer ($n \ge 16$) | `ActionConditionedLightweightJEPA` adaptive-IS proposal state, tilt-action latent, and batch-gain goal prototype. |
| **L4** | $z_{\text{cfg}}$ | $\mathbb{R}^8$ | EMA target + VICReg | `LatentArchiveCriticJEPA` embedding of 14-D `EpistemicHJEPAConfig` mutations ranking Pareto variance-reduction candidates. |
| **L5** | $b_t(\theta_a)$ | $\mathcal{P}(\Theta_a)$ ($N_p$ particles) | CRN-safe child RNG (`A31`) | Bayesian particle belief over hidden capacity $\theta_a = (\eta, \alpha_{\text{pv}}, D, T_1, \zeta, \text{closed})$. |

---

## 3. Exact Governing Equations & Training / Control Objectives

### 3.1 Level L0 & L1: `T-JEPA` + `EO-JEPA` + Structurally Additive Anisotropic Point Process

1. **Backward-Age Top-$M$ Window Selection & Horvitz–Thompson Scaling (`A1–A3`, `D2`, `F3`)**:
   At reference time $t_{\text{ref}} \in \{t_0\} \cup \{t_0 + \Delta_h\}_{h \in \{1, 7, 30\}\text{d}}$, trailing 30-day events $\mathcal{E}(t_{\text{ref}}) = \{e_i : t_i \in [t_{\text{ref}} - 30\text{d}, t_{\text{ref}})\}$ retain the $M_{\text{top}}$ largest events deterministically plus a uniform random subset of the remainder with Horvitz–Thompson weight $s_{\text{HT}}$, encoded using backward age $\tau_i = (t_{\text{ref}} - t_i)/30\text{d} \in (0, 1]$.
2. **Shortcut-Free Asymmetric Prediction**:
   $$z_{\text{fast}, t_0}^{\text{pure}} = E_{\text{fast}}^{\text{pure}}(X_{\text{ev}, t_0}, M_{t_0}), \qquad z_{\text{fast}, t_0} = \operatorname{LN}\!\Big(z_{\text{fast}, t_0}^{\text{pure}} + \phi_{\text{fuse}}([z_{\text{slow}, t_0}, x_{\text{exc}, t_0}, u_{t_0}])\Big)$$
   $$\hat{z}_{\text{fast}, t_0+\Delta}^{\text{pure}} = P_{\text{fast}}\big(z_{\text{fast}, t_0}, \operatorname{sg}[z_{\text{slow}, t_0}], u_{t_0}, \ln(1+\Delta)\big), \qquad \bar{z}_{\text{fast}, t_0+\Delta}^{\text{pure}} = \bar{E}_{\text{fast}}^{\text{pure}}(X_{\text{ev}, t_0+\Delta}, M_{t_0+\Delta})$$
   Because $\bar{E}_{\text{fast}}^{\text{pure}}$ receives zero slow-history or excitation inputs, $\partial \bar{z}_{\text{fast}, t_0+\Delta}^{\text{pure}} / \partial H_{\text{long}} \equiv 0$ (`Gate G13`).
3. **L0 Multi-Horizon Training Objective**:
   $$\mathcal{L}_{\text{L0}} = \sum_{h \in \{1, 7, 30\}\text{d}} w_h \left(\|\hat{z}_{\text{fast}, t_0+h}^{\text{pure}} - \bar{z}_{\text{fast}, t_0+h}^{\text{pure}}\|_2^2 + \frac{1}{2}\|\hat{z}_{\text{slow}, t_0+h} - \bar{z}_{\text{slow}, t_0+h}\|_2^2 - \frac{1}{|B|}\ell_{\text{PP}}(\mathcal{Y}_{t_0:t_0+h} \mid \hat{z}_{\text{eq}, t_0+h}, s_{\text{HT}, h})\right) + \lambda_{\text{sem}}\mathcal{L}_{\text{semigroup}} + \lambda_{\text{VIC}}\mathcal{L}_{\text{VICReg}} + \lambda_{\text{SIG}}\mathcal{L}_{\text{SIGReg}} + \lambda_{\text{PDC}}(1 - \operatorname{PDC}) + \lambda_{\text{K}}\mathcal{L}_{\text{Kostrov}}^{\text{bg}}$$
4. **Stage-2 Procrustes Basis-Aligned Out-of-Fold Dispersion (`A7`, `F11`, `Gate G02`)**:
   Fold encoders $Z_{\text{blk}}^{(f)}$ are rotated onto the deployment encoder basis $Z_{\text{blk}}^{\star}$ via orthogonal Procrustes $R_{\text{blk}}^{(f)} = \arg\min_{R \in O(d)} \|Z_{\text{blk}}^{(f)}[\mathcal{I}_{\text{trn}}^{(f)}] R - Z_{\text{blk}}^{\star}[\mathcal{I}_{\text{trn}}^{(f)}]\|_F^2$ fitted **exclusively on `trn_pos`**, before maximizing out-of-fold Negative-Binomial log-Janossy likelihood over $r_\psi(\tilde{z}, x_{\text{exc}})$.
5. **Exact Structural Background Additivity (`A5`, `F4`, `Gate G19`) & Rollout Dispersion (`EO-JEPA`, `D3`, `Gate G14`)**:
   $$\Lambda_{\text{bg}}(z_{\text{eq}}, \Delta_1 + \Delta_2) \equiv \Lambda_{\text{bg}}(z_{\text{eq}}, \Delta_1) + \Lambda_{\text{bg}}(z_{\text{eq}}, \Delta_2), \qquad r_{\text{eff}, k} = \left(r_{\text{nom}}(\hat{z}_{\text{eq}, k})^{-1} + \exp(\gamma_r^2 \sigma_{\text{lat}, k}^2) - 1\right)^{-1}$$

### 3.2 Level L2: 3D Finite-Fault Geometry, Exact PSA Transfer Function & Duration Scaling

- **3D Rupture Coordinates**: Inclined rectangular Wells–Coppersmith plane yields $(R_{\text{JB}}, R_{\text{rup}}, R_x, Z_{\text{TOR}})$ driving NGA-West2 medians $\mu_{\ln\mathrm{Sa}}$ and Baker–Jayaram rank-14 conditional spectral factor $B_{\text{BJ}} z_{\text{gm}}$.
- **Afshari–Stewart Significant Duration (`A12`, `D5`, `Gate G18`)**: $D_{5\text{--}95}(M, R_{\text{rup}}, z_{\text{dur}}) = D_{\text{med}}(M, R_{\text{rup}})\exp(0.45\,z_{\text{dur}})$ on adaptive grids up to $60\text{ s}$ across **both** `LatentL2Generator` and `NeuralL2Generator`.
- **Exact Pseudo-Spectral Acceleration Transfer Function & Parity (`A11`, `A14`, `F2`, `Gate G17`)**:
  $$H_{\text{PSA}}(\omega; \omega_0, \zeta) = \frac{-\omega_0^2}{\omega_0^2 - \omega^2 + 2i\zeta\omega_0\omega}$$
  followed by broadband $[0.2 T_1, 2.0 T_1]$ scaling **and** exact time-domain Newmark SDOF rescaling at $T_{1,\text{eff}}$.

### 3.3 Level L3: `PI-JEPA` Operator-Split Surrogate (`f=0`), Rayleigh MDOF (`f=2`) & `SeisGNO` (`f=3`)

1. **`PI-JEPA` Lie–Trotter Operator-Split (`f=0`, `Gate G15`)**:
   $$\ln\mu_d = \ln\!\left(\frac{\mathrm{Sa}(T_{1,\text{eff}})}{\eta_{\text{eff}}}\right) + \delta_{\text{elastic}}(z_{\text{band}}, c) + \Delta_{\text{hyst}}(u_y) + \Delta_{\text{instab}}(u_{\text{inst}})$$
   with exact zero-subtraction $\Delta_{\text{hyst}}(0) = \Delta_{\text{instab}}(0) = 0$ (`Gate G08 / C6` slope $= 1.0000$), disjoint 4-band spectral support (`Gate G09 / C5 = 1.0`), 0-ODE masked-band + physics-residual pretraining, and detached auxiliary EDP supervision for $(E_H, \mathrm{IDR}_{\text{res}})$.
2. **`SeisGNO` Physics-Guided Graph Neural Operator (`f=3`, `Gates G20–G25`, `F5`, `F10`)**:
   - **Exact Elastic Limit (`G20`)**: $u_{\text{raw}}(t) = u_{\text{lin}}(t) + u_y \tanh(\|z(t)\|_1 / z_{\text{ref}})\tilde{w}_\theta(\mathcal{G}, \tilde{a}_g)(t)$.
   - **Symmetry-Invariant Spectral-Temporal Convolution (`G23, G25`)**: 4 raised-cosine windows $\sum_{b=1}^4 \chi_b(\nu) + \chi_{\text{id}}(\nu) \equiv 1$ over cluster projectors $P_{\mathcal{C}} = \sum_{m\in\mathcal{C}} \phi_m\phi_m^\top M_L$.
   - **PICNN Midpoint Second Law (`G21`)**: $\mathcal{D}_m^k = s_m^* \cdot \Delta\kappa_m^{p,k}/\Delta t - y_{\beta,m}^* \cdot \Delta\beta_m^k/\Delta t \ge 0$ for both hardening and post-capping softening ($\alpha_{\text{pv}} < 0$).
   - **Citardauq Energy Projection & Post-Projection Plastic Re-Integration (`G22, F5`)**: Projects $\Delta u_k$ onto $E_I - E_K - E_S - E_D - E_H - E_G = 0$, then re-integrates member hysteresis on $u^*(t)$ so equilibrium $\mathrm{IDR}_{\text{res}}$ and $E_H$ match $u^*(t)$.
   - **Graph-Split Conformal Error Monitor (`G24, F10`)**: Splits calibration strictly at the topology/graph level to certify both RRMSE $\widehat{Q}_{1-\alpha}(\eta)$ and additive loss bound $\mathbb{P}(|Y_{\text{HF}} - Y_{\text{SeisGNO}}| \le \widehat{Q}^{\text{loss}}_{1-\alpha}(\eta)) \ge 1 - \alpha$.

### 3.4 Level L4: 16-D Cornuet DM-AMIS, 3-Tier MFIS & Replay-Buffered `Agentic-JEPA`

- **16-D Cornuet DM-AMIS (`G11'`, `A27`, `F13`)**: Evaluates the exact deterministic-mixture density over all $B$ batch snapshots on $(M, k, x, \varepsilon, z_{\text{dur}}, z_{\text{gm}, 1:14})$, certifying $\max w_i / \bar{w} \le W_{\max}$ and $\operatorname{ESS}/N \ge 1/W_{\max}$, audited by Zhang–Stephens $\hat{k}_{\text{ZS}} \le 0.50$.
- **3-Tier MFIS & 2-Fold Cross-Fitted Control Variates (`G26`, `A24–A26`, `D9`, `F10`)**:
  - **Tier-A**: Deterministic fallback $p_i = 1$ when `SeisGNO` flags $\eta_i > \eta^*$ or $d_M > d_{\text{OOD}}$.
  - **Tier-B**: Randomized unbiasing $p_i \in [p_{\min}(w_i), p_{\max}]$ capping Horvitz–Thompson leverage $w_i(1-p_i)/p_i \le L_{\max}\bar{w}$, paired with exact $O(N\log N)$ step-CDF $\hat{v}_\alpha$, 2-fold out-of-fold $\hat{\beta}_{(-f)}$ for **both** $\operatorname{CVaR}_\alpha$ and $\mathbb{E}[Y]$, and joint bootstrap re-estimation $(\hat{v}_\alpha^{(b)}, \hat{\beta}_{(-f)}^{(b)})$.
  - **Tier-C**: Deterministic worst-case conformal envelope $[\operatorname{CVaR}_\alpha^-, \operatorname{CVaR}_\alpha^+]$ from $Y_{\text{LF}, i} \pm (1-\xi_i)\widehat{Q}^{\text{loss}}_{1-\alpha}(\eta_i)$.

### 3.5 Level L5: Exact Particle Window Risk, 17-pt VoI, Lead-Time Rollout, Common-Shock MCKP & Autodiff Retrofit

- **Exact Particle-Mixture NB Window Survival (`D10–D11`, `G27`)**:
  $$S_W(y \mid b_t, a) = \sum_{i=1}^{N_p} w_t^{(i)} \left[1 - \left(1 + \frac{\Lambda\,\mathbb{P}(Y(\mathcal{T}_a(\theta_a^{(i)})) > y)}{r}\right)^{-r}\right] \ge S_W^{\text{como}}(y \mid b_t, a)$$
  integrating belief uncertainty *outside* the nonlinear NB survival map and scoring via the discretized window-PMF Fissler–Ziegel integral.
- **Unified Park–Ang Fatigue (`A35, F7`) & Lead-Time Ordering (`D12`)**: Zero-bias Park–Ang transition shared across environment, particle filter, and rollout planner, with mobilization counter $\ell_k \in \{0, \dots, L\}$ exposing un-upgraded capacity to shaking during construction steps $0, \dots, L-1$.
- **Exact MCKP DP + Common-Shock Rockafellar–Uryasev Portfolio (`A36, D13`)**: Globally optimal budget allocation on a $10^{-4}$ cost grid refined via common-shock correlated tail subgradients across the heterogeneous 3–12 story `CALIFORNIA_10SITE_PORTFOLIO` (`F9`).
- **Reverse-Mode `SeisGNO` Member Retrofit Gradients (`F12`, `G27`)**: Exact `torch.autograd.grad` of smooth Rockafellar–Uryasev $\widetilde{\operatorname{CVaR}}_\alpha(Y_{\text{SeisGNO}})$ wrt $(\ln M_{y, 1:|E|}, \ln EI_{1:|E|})$ in $O(|E|)$ single-pass reverse mode.

---

## 4. Resolved Audit & Merge-Trap Ledger (`D1–D14` & `F1–F13`)

| ID | Defect / Merge Trap | Unified Resolution | Gate |
| :--- | :--- | :--- | :---: |
| `D1 / F8` | Missing real CUDA/ROCm GPU training pipeline; Slurm script ran CPU-only checks | Added `scripts/train_unified_hjepa_seisgno_gpu.py` (AMP, CUDA A10 / ROCm MI250X, saves `l0_hjepa_v5_unified.pt` & `seisgno_v1_unified.pt`) + `scripts/sync_and_run_lambda_a10.sh` | Smoke + GPU |
| `D2 / F3` | `future_events` forward-offset tokens mismatched backward-age encoder; `origin/filippo` passed `target_long_history` | `_select_backward_window_tokens(t_0 + \Delta)` routed strictly through `encode_fast_pure` + `pure_to_fuse` supervision | `G13` |
| `D3` | Rollout `k=0` ignored `exogenous_u` & used `0.65` vs `0.75` $\Delta M_c$ exponent | Aligned `batch["exogenous_u"]` at `k=0`, causal decay for `k>=1`, unified `0.75` exponent | `G14` |
| `D4 / F1` | `comp == K` background drew flat `[min_lon, max_lon]` uniform while evaluating `bg_cell_probs` | Exact `bg_cell_probs` cell-weighted sampling (`local_radius_km > 0` guard) + `[min_depth, max_depth]` cancellation | `G19` |
| `D5 / F2` | `LatentL2Generator` ignored `z_dur`; `A14` broadband early-return skipped exact `T1` parity | Added Afshari–Stewart `z_dur` + dynamic `60 s` grid to `LatentL2Generator`; broadband `[0.2 T1, 2.0 T1]` followed by exact `T1` SDOF parity | `G17, G18` |
| `D6 / F5` | MDOF modal ratios/ring-down; `f=0` lacked `Y_res`; `SeisGNO` computed `residual_idr, E_H` on `u_raw` | Exact modal ratios `(1, 0.3895, 0.2661)`, `1.5 T1` ring-down, `Y_res` in `f=0`, `A20` smooth mixing, post-projection `hyst_post` on `u_star` | `G08, G22` |
| `D7 / D8` | `agentic_jepa` level-vs-gain mismatch, batch-size 1 collapse, dummy seed self-transition | Rolling replay buffer ($n \ge 16$) in batch-gain coordinates; removed dummy self-transition in `GatedEvolutionaryAgent` | `G16` |
| `D9` | `mean_cv` discarded; bootstrap held `(v_hat, beta)` fixed | Retained 2-fold cross-fitted `mean_cv`; joint bootstrap re-estimation of `(v_b, beta_{b,(-f)})` | `G26` |
| `D10 / D11` | Single-point `[mean_w]` FZ score; `exp(-Lambda E_b[p])` Jensen bias; `use_nb_window=False` | Discretized window-PMF FZ integral; exact per-particle survival mixture outside NB map; `use_nb_window=True` + joint `(eps, z_gm0, z_dur)` tilt | `G12, G27` |
| `D12` | Multi-step rollout upgraded capacity *before* step-0 shaking when `retrofit_lead_steps >= 1` | `_step_belief_with_lead_time` tracks `pending_lead`, exposing `noop` capacity during mobilization and retaining 50% mobilization fatigue | `G12` |
| `D13 / F9` | Oscillating dual ascent, marginal-only portfolio, homogeneous 3-story `Vs30=760` defaults | Heterogeneous 3–12 story `FrameStructureGraph` & NEHRP `Vs30` portfolio + Exact MCKP DP (`1e-4` grid) + Common-Shock RU refinement | `G12` |
| `D14` | Uncalibrated `MultiFidelityL3`, static cache, `voi_gain` bug in `mcp_server.py` | Cached PI-JEPA-calibrated `MultiFidelityL3`, Omori-decaying caches, `net_voi/gross_voi`, new `SeisGNO`/DM-AMIS Configurator operators | MCP test |
| `F4` | Unconditional `A5` broke `strict=True` legacy `l0_hjepa_v4.pt` loading | Gated `enforce_exact_bg_additivity: bool | None` auto-detecting legacy nonzero `horizon_emb[-1]` | `G13, G19` |
| `F6 / F13` | `origin/filippo` dropped 3D finite-fault & `z_dur` (15-D AMIS) | Full 16-D finite-fault + `z_dur` + gain-scaled Cornuet DM-AMIS snapshots & analytic $W_{\max}$ | `G11', G16` |
| `F7` | Rectified Gaussian `max(d_inc + N(0,0.01), 0)` added `+0.004`/event upward filter drift | Unified `park_ang_damage_increment` with zero-mean inelastic-gated diffusion (`0.000` elastic drift) | `G27` |
| `F10` | `n = 24 < 30` skipped split-conformal (`n_conf=0`); RRMSE bound plugged into loss space | Graph-level split conformal active down to `n >= 8` + calibrated additive loss bound `q_loss_bound` | `G24` |
| `F11` | Fold models rotated wrt deployment `self` encoder basis in `fit_endogenous_dispersion_oof` | Block-orthogonal Procrustes alignment ($O(d_s) \times O(d_f)$) fit strictly on `trn_pos` | `G02` |
| `F12` | Linear elastic proxy labeled as nonlinear `CVaR` retrofit gradient | Reverse-mode `torch.autograd.grad` through differentiable `SeisGNO(..., d_ln_my, d_ln_ei)` | `G27` |

---

## 5. Six True-JEPA World-Model Critiques & Next-Generation Roadmap

1. **Critique 1 — 3D Crustal Fault-Graph & Geodetic GNSS/InSAR JEPA**: Replace point-catalog transformer tokens with a 3D fault-patch message-passing JEPA coupled by static/viscoelastic Okada Coulomb stress kernels $K_{\text{CFS}}$ and continuous GNSS/InSAR strain-rate encoders.
2. **Critique 2 — Non-Ergodic 3D Basin Wavefield Conditional Flow JEPA**: Replace ergodic NGA-West2 medians and 1D wavelet matching with latent rupture-kinematics + 3D crustal velocity basin embeddings trained on 3-component broadband waveforms via conditional flow matching.
3. **Critique 3 — Sequential Multi-Shock Tensorial Hysteretic Persistence**: Carry terminal member plastic tensors $z_{\text{struct}, j}^+ = (\kappa_m^p(T_j), \beta_m(T_j), u_{\text{res}, j})$ from mainshock $j$ directly into aftershock $j+1$ initial conditions, assimilated online from strong-motion/ambient SHM modal frequency drops $\Delta \hat{\omega}_{1:3}$.
4. **Critique 4 — Multi-Modal SHM & FEMA P-58 Component-Graph Observation JEPA**: Replace 1-D scalar $o \sim \mathcal{N}(D, \sigma^2)$ with joint latent assimilation of tri-axial floor accelerometers, drone crack imagery, and story-level structural/nonstructural component damage states.
5. **Critique 5 — Coupled Regional Lifeline Flow & Post-Earthquake Recovery Graph JEPA**: Replace additive $\sum_s \omega_s Y_s$ with coupled transportation–power–water–hospital network flow dynamics predicting time-to-functionality recovery curves $\mathcal{R}_s(t)$.
6. **Critique 6 — Pretrained Cross-Site Amortized Adaptive-IS Proposal Critic**: Replace per-run online ridge `ActionConditionedLightweightJEPA` with a cross-sequence, cross-topology pretrained transformer proposal critic amortizing optimal 16-D Girsanov tilts from Batch 1.

### 5.1 Pre-Registered H9 Latent Diagnosis ("Why the JEPA Latent Was Not Good — Not Just Patching Around It")

Pre-registered evaluations on 2019–2024 California seismicity (`audit/EXPLORATION.md`) originally revealed that the pooled-intensity `TwoScaleHJEPA` lost to `ETASLite` at 1 day ($\Delta\mathrm{IG} = -1.141$, CI $[-1.83, -0.57]$), lost to its own kernel at 1 day ($-0.199$ / $-0.047$), was unresolved at 7 days ($+0.038$, CI $[-0.013, +0.089]$), and failed a synthetic 2-state hidden-regime positive control (`C2+`: $-0.087$, CI $[-0.151, -0.024]$; `C2-`: $-0.186$). Before touching the locked 2019–2024 test split, diagnostic ablations isolated **four mathematical mechanisms** and closed each by construction (`src/cvar_psha/eq_jepa/model_hjepa.py`):

1. **Pooled Spatial Smearing of Parent-Localized Omori Triggering**: Summing `bg_count + trig_count` into one scalar before multiplying by 24 coarse Gaussians smeared 1-day triggered aftershocks across $\sim 35\text{ km}$ + 14% statewide floor. **Fix**: Decomposed exact per-parent HKJ06 isotropic power-law cell masses $F_i(c)$ ($d(M_i) = 0.5 + 6\times 10^{-5}10^{0.5 M_i}\text{ km}$, lowering $c_{\min} \to 0.001\text{ d}$ so $c = 0.0035\text{ d}$ is reachable) + Cauchy-semigroup multi-generation cascade spread ($d_{\ge 2} = d_1 + 0.65\text{ km}$), trained under exact 3D non-separable Ogata teacher-forced MLE and warm-started by 25-step stochastic-declustering EM (`fit_etas_anchor`).
2. **Spatial Blindness & 99.8% Target Overlap in `z_slow` (`F27`)**: Statewide monthly sums `(120, 2)` erased regional North/South coordinates while `future_long_history` overlapped `long_history` by $3,643/3,650\text{ d}$. **Fix**: Precomputed strictly causal HKJ06 background innovation responsibilities $\phi_i \in (0, 1]$ over a $4\times 4 = 16$-zone grid across trailing `[3, 10, 30, 60, 120, 240] d` (`regime_context`) paired with a zero-overlap post-$t_0$ `[t_0, t_0 + 28\text{d})` innovation target (`regime_target`).
3. **The `-0.0814` `VICReg/SIGReg` Noise-Overfitting Tax**: Even after decomposing HKJ06 triggering (`C2+ = +0.0023`, `C2- = -0.0814`), feeding all 192 `VICReg/SIGReg` unit-variance dimensions $[z_{\text{slow}}, z_{\text{fast}}]$ (including 128-D 30-day aftershock tokens) into `regime_bottleneck` imposed a Stein/Akaike $d_{\text{eff}}/(2N_{\text{train}}) \approx -0.0814\text{ nats/event}$ overfitting penalty across 337 training windows that canceled the $+0.0837$ true regime signal. **Fix**: Decoupled a compact Variational Information Bottleneck (VIB) innovation latent $z_{\text{reg}} \in \mathbb{R}^4$ (exempt from `VICReg/SIGReg` variance inflation and strictly isolated from 128-D $z_{\text{fast}}$), predicting a non-collapsing 4-harmonic orthonormal + EMA sufficient statistic of `regime_target` with explicit stationary vs dynamic parameter separation.
4. **Small-Sample BYOL EMA Target Stagnation**: An ImageNet-calibrated $\tau_{\text{base}} = 0.992$ cosine ramp over $K \approx 308$ steps left $\prod_{k=1}^{308} \tau_k \approx 0.54$ ($>50\%$) at random initialization. **Fix**: Step-invariant BYOL scaling $\tau_{\text{base,eff}} = \min(\tau_{\text{base}}, \max(0.85, 1 - 10/K))$ guarantees $\prod_{k=1}^K \tau_k \le e^{-5} < 0.007$.

#### Pre-Registered Verification Ledger (`audit/experiments/analyze.py`, Expanded 1981–2024 USGS ComCat: `243,633` $M \ge 2.0$, `40,692` $M \ge 2.8$, $M_c(t) \le 2.45$)
- **Gate A (`C2` Synthetic Controls, 5 seeds, $H=7\text{ d}$)**:
  - **`C2-` (No Hidden Regime)**: `(a) - (c) = +0.0001`, 95% $t$-CI `[-0.0001, +0.0002]` ($|\mathrm{C2-}| \le 0.01$; `-0.0814` overfitting tax eliminated), `+0.2167` over `ETASLite`.
  - **`C2+` (2-State 180-Day Hidden Regime)**: `(a) - (c) = +0.0619`, SE `0.0023` ($t_4 = +26.9$), **95% $t$-CI `[+0.0555, +0.0684]` (`5/5` seeds $\to$ `BETTER`)**, `+0.1711` over `ETASLite`.
- **Gate B (`2016–2018` Time-Carved Validation, 4 seeds)**: Every `1984–2015` ComCat run beat every `2006–2015` run in raw out-of-sample log-likelihood (`-5.082` vs `-5.140` LL/event). Locked primary winner `1984_s7_lam085` achieved `(a) - (c) = +0.0122 +/- 0.0011` (`+0.1047` vs `ETASLite`) at `1 d` and `+0.0132 +/- 0.0020` (`+0.1209` vs `ETASLite`) at `7 d`.
- **Gate C (Single Locked `2019–2024` Evaluation, 8 seeds `0..7`, 28 epochs — Full Honest CIs)**:
  - **`H = 1 d` (`1984_s7_lam085`)**: `H-JEPA = 1.7322` (`1.7708` vs 2006–2018 Poisson), `Kernel = 1.7280`, `ETASLite = 1.5860` $\to$ **`JEPA - kernel = +0.0042`, 95% $t_7$-CI `[+0.0020, +0.0064]` (`7/8` seeds $\to$ `BETTER`)**; **`JEPA - ETASLite = +0.1462`, block-bootstrap 95% CI `[+0.0437, +0.2325]` $\to$ `BETTER`**.
  - **`H = 7 d` (`1984_s7_lam085`, Locked `Look #1`)**: `H-JEPA = 0.5727` (`0.9375` vs 2006–2018 Poisson), `Kernel = 0.5838`, `ETASLite = 0.2944` $\to$ **`JEPA - ETASLite = +0.2783`, block-bootstrap 95% CI `[+0.1233, +0.3527]` $\to$ `BETTER`**; pooled independent-Poisson `JEPA - kernel = -0.0111`, 95% $t_7$-CI `[-0.0173, -0.0048]`.
- **Path A Forensic Breakdown of `Look #1` (`audit/experiments/forensic_ridgecrest_w13.py`)**:
  - **Post-Ridgecrest CSEP Wilcoxon `W-test` (Savran et al., *BSSA* 2020)**: Across all 154 test windows at `H = 7 d`, `Look #1` H-JEPA `(a)` **beats** its own kernel `(c)` in **`91 / 154` windows (`59.1%`, median `+0.0231` nats/win, $p = 0.0058$)** (`101 / 154 = 65.6%`, median `+0.0832` nats, $p = 2.4\times 10^{-5}$ on `2006_s14_w020`; `113 / 154 = 73.4%`, median `+0.2355` nats, $p = 6.1\times 10^{-7}$ on `2006_s14_lam085`) and at `H = 1 d` wins **`104 / 154` windows (`67.5%`, median `+0.0244` nats, $p = 0.0011$)**.
  - **Single-Window Localization (`w = 13`, `2019-07-02 -> 2019-07-09`)**: **100%** of the `-0.0111` 7-day pooled Poisson deficit comes from a single forecast issued ~58 hours before the unheralded July 4/5 2019 M6.4+M7.1 Ridgecrest mainshock (`N_13 = 1,130 / 3,190 = 35.42%` of all 6-year events; `-40.19` nats $= -0.01260$ IG/ev from a `-3.49%` pre-mainshock quiescence rate ratio `0.9651` multiplied linearly `1,130` times by independent-Poisson scoring). Across the other `153` windows, `(a) - (c) = +0.00238` (`7/8` seeds ahead; `+0.00727` and `+0.00910` `BETTER` in `8/8` seeds on `2006_s14_lam085` and `2006_s14_w020`), confirming **Hard Invariant `I2` (Endogenous Negative-Binomial Dispersion $r_{\text{med}} = 2.994$)**, which weights correlated intra-window cascades logarithmically (`+0.00208` / `+0.00668` / `+0.00884` across all 154 windows).
- **Path B (`Look #2`, `tectonic_floor_additive=True`) — Additive Secular Tectonic Floor + Non-Negative Swarm Superposition**:
  - Eliminates cross-zone `softmax` rate-stealing and below-secular quiescence discounting by enforcing cell-by-cell:
    $$\mu_{\text{bg}, c}(u_{\text{reg}}) = \mu_{\text{sec}, c} + \Delta\mu_{\text{swarm}, c}(u_{\text{reg}}) \ge \mu_{\text{sec}, c}, \qquad \Delta\mu_{\text{swarm}, c}(u_{\text{reg}}) = \mu_{\text{sec}}\sum_{z=1}^{16} B_{c,z}\,\phi_+(W_z u_{\text{reg}}) \ge 0$$
    verified across all 440 spatial cells by `test_additive_tectonic_floor_cellwise_monotonicity`, with $L_1 + L_2$ sparsity shrinkage and zero-initialized $W_z$.
  - **Path B Gate A (`c2_tectonic_floor_summary.json`)**: **`C2+ = +0.0604`**, SE `0.0026` ($t_4 = +23.2$), **95% $t$-CI `[+0.0532, +0.0675]` (`5/5` seeds $\to$ `BETTER`)**; **`C2- = 0.0000`**, SE `0.0000`, **95% $t$-CI `[-0.0000, +0.0000]`** (exact zero spurious latent variance).
  - **Path B Gate B (`validation_tectonic_floor_summary.json`, `2016–2018` Time-Carved Validation, 4 seeds)**: All three schedules beat both `(c)` and `ETASLite`; locked winner `tf_1984_s7_lam085` achieved **`+0.0128 +/- 0.0006`** (`+0.1054` vs `ETASLite`) at `1 d` and **`+0.0077 +/- 0.0007`** (`+0.1154` vs `ETASLite`) at `7 d`.
  - **Path B Gate C (`h9_tectonic_floor_1984_s7_2019_2024.jsonl`, Explicitly Labeled `Look #2` on `2019–2024`, 8 seeds `0..7`)**:
    - **`H = 1 d`**: **`JEPA - kernel = +0.00462`**, 95% $t_7$-CI **`[+0.00200, +0.00725]` (`7/8` seeds $\to$ `BETTER`)**; **`JEPA - ETASLite = +0.1466`**, block-bootstrap 95% CI **`[+0.0442, +0.2327]` $\to$ `BETTER`**; CSEP `W-test` wins **`105 / 154` (`68.2%`, median `+0.0259` nats, $p = 8.46 \times 10^{-4}$)**; Equal-Window proper score **`+0.02983` (`8/8` seeds `BETTER`)**.
    - **`H = 7 d`**: **`JEPA - ETASLite = +0.2808`**, block-bootstrap 95% CI **`[+0.1251, +0.3556]` $\to$ `BETTER`**; post-Ridgecrest **CSEP Wilcoxon `W-test` vs `(c)` jumps from `91/154` (`59.1%`) in `Look #1` up to `112 / 154` windows (`72.7%`, median `+0.0542` nats/win, $p = 1.06 \times 10^{-8}$)**! Across the other `153` windows (`w != 13`), `(a) - (c) = +0.00393`, CI `[+0.00290, +0.00497]` (**`8/8` seeds `BETTER`**); Equal-Window proper score across all `154` windows (`w = 13` included) is **`+0.00840`, CI `[+0.00556, +0.01125]` (`8/8` seeds `BETTER`)**; Hard Invariant `I2` NB cluster-weighted proper score ($r_{\text{med}} = 2.994$, all `154` windows) is **`+0.00365`, CI `[+0.00268, +0.00463]` (`8/8` seeds `BETTER`)**; and unweighted event-pooled independent-Poisson `(a) - (c)` improves from `-0.01112` (`Look #1`) to **`-0.00858`, CI `[-0.01090, -0.00625]`** (`w = 13` reduced from `-40.19` to `-35.47` nats, pre-shock rate ratio `0.9691`).
    - **Why `-35.47` nats remains on `w = 13` under Independent-Poisson Event Pooling (Law-of-Total-Expectation Conservation)**: Because stationary reference `(c)` is fit separately with constant background $\mu_{\text{stat}}^{(c)} = \mu_{\text{sec}}^{(a)} + \mathbb{E}_t[\Delta\mu_{\text{swarm}}(u_{\text{reg}})]$, any calibrated state-dependent intensity matching the empirical catalog rate must have $\mu_{\text{bg}}^{(a)}(t_{\text{quiet}}) / \mu_{\text{stat}}^{(c)} \approx 0.969 < 1$ during quiet pre-mainshock periods (which is *why* `(a)` wins **72.7%** of 7-day windows!). When an unheralded M7.1 mainshock triggers `1,130` correlated intra-window aftershocks (`35.42%` of the 6-year catalog), independent-Poisson scoring multiplies $\ln(0.9691) = -0.0314$ linearly by `1,130`, mathematically demonstrating why multi-day clustered seismicity must be evaluated with Endogenous Negative-Binomial dispersion (**Hard Invariant `I2`**) and the CSEP `W-test` (Savran et al., *BSSA* 2020).

#### Side-by-Side Pre-Registered H9 Ledger: Pre-Fix vs. Locked `Look #1` (Untouched) vs. Tectonic-Floor `Look #2`

| Benchmark / Metric (`2019–2024` 8 seeds `0..7` unless noted) | Pre-Fix Pooled H-JEPA (`C1` / `C3`) | Locked `Look #1` (`1984_s7_lam085`, Untouched) | Locked `Look #1` (`2006_s14_w020`, Pure Arch.) | Explicitly Labeled `Look #2` (`1984_s7_lam085`, Tectonic Floor) |
| :--- | :---: | :---: | :---: | :---: |
| **Gate A `C2-`** (No Regime, Overfitting Tax Check) | `-0.186` (`[-0.234, -0.137]`, `WORSE`) | **`+0.0001`** (`[-0.0001, +0.0002]`, `0 tax`) | `+0.0001` (`0 tax`) | **`0.0000`** (`[-0.0000, +0.0000]`, `exact 0`) |
| **Gate A `C2+`** (2-State 180d Hidden Regime, 5 seeds) | `-0.087` (`[-0.151, -0.024]`, `WORSE`) | **`+0.0619`** (`[+0.0555, +0.0684]`, `5/5 BETTER`) | `+0.0619` (`5/5 BETTER`) | **`+0.0604`** (`[+0.0532, +0.0675]`, `5/5 BETTER`) |
| **Gate B `2016–2018` Val** (`1d` / `7d` `(a) - (c)`) | — / `+0.021` (2006 split) | **`+0.0122` / `+0.0132`** (`LL/ev -5.082`) | `-0.0012` / `+0.0071` (`-5.140`) | **`+0.0128` / `+0.0077`** (`LL/ev -5.084`) |
| **`1d` Held-Out: `JEPA - ETASLite` (Block-Bootstrap 95% CI)** | `-1.141` (`[-1.826, -0.570]`, `WORSE`) | **`+0.1462`** (`[+0.0437, +0.2325]`, **`BETTER`**) | **`+0.1287`** (`[+0.0280, +0.2127]`, **`BETTER`**) | **`+0.1466`** (`[+0.0442, +0.2327]`, **`BETTER`**) |
| **`1d` Held-Out: `JEPA - kernel (c)` (Paired 95% $t$-CI)** | `-0.047` (`[-0.068, -0.026]`, `WORSE`) | **`+0.0042`** (`[+0.0020, +0.0064]`, `7/8` **`BETTER`**) | `-0.0022` (`[-0.0026, -0.0018]`) | **`+0.0046`** (`[+0.0020, +0.0073]`, `7/8` **`BETTER`**) |
| **`1d` CSEP Wilcoxon `W-test` vs `(c)` (Win Rate, $p$)** | — | **`104 / 154` (`67.5%`, $p = 0.0011$)** | `62 / 154` (`40.3%`) | **`105 / 154` (`68.2%`, $p = 8.5\times 10^{-4}$)** |
| **`7d` Held-Out: `JEPA - ETASLite` (Block-Bootstrap 95% CI)** | `+0.045` (`[-1.086, +0.711]`, `unres.`) | **`+0.2783`** (`[+0.1223, +0.3525]`, **`BETTER`**) | **`+0.5325`** (`[+0.1053, +0.8016]`, **`BETTER`**) | **`+0.2808`** (`[+0.1251, +0.3556]`, **`BETTER`**) |
| **`7d` CSEP Wilcoxon `W-test` vs `(c)` (All 154 Windows)** | — | **`91 / 154` (`59.1%`, med `+0.0231`, $p = 0.0058$)** | **`101 / 154` (`65.6%`, $p = 2.4\times 10^{-5}$)** | **`112 / 154` (`72.7%`, med `+0.0542`, $p = 1.06\times 10^{-8}$)** |
| **`7d` Other 153 Windows (`w != 13` Excl. Ridgecrest Onset)** | — | **`+0.00238`** (`[+0.00010, +0.00465]`, `7/8` **`BETTER`**) | **`+0.00910`** (`[+0.00531, +0.01290]`, `8/8` **`BETTER`**) | **`+0.00393`** (`[+0.00290, +0.00497]`, `8/8` **`BETTER`**) |
| **`7d` Equal-Window Proper Score (All 154 Windows Incl. `w=13`)** | — | `+0.00315` (`[-0.00368, +0.00998]`, `7/8` ahead) | **`+0.01975`** (`[+0.01279, +0.02670]`, `8/8` **`BETTER`**) | **`+0.00840`** (`[+0.00556, +0.01125]`, `8/8` **`BETTER`**) |
| **`7d` Invariant `I2` NB Cluster-Weighted ($r_{\text{med}}=2.994$, All 154)** | — | `+0.00208` (`[-0.00024, +0.00440]`, `7/8` ahead) | **`+0.00884`** (`[+0.00513, +0.01256]`, `8/8` **`BETTER`**) | **`+0.00365`** (`[+0.00268, +0.00463]`, `8/8` **`BETTER`**) |
| **`7d` Event-Pooled Indep.-Poisson `(a) - (c)` (All 154 Windows)** | `+0.030` (`[-0.026, +0.085]`, `unres.`) | `-0.01112` (`[-0.01730, -0.00481]`, `w13 = -40.19` nats) | `-0.00240` (`[-0.00524, +0.00044]`, `not resolved`) | `-0.00858` (`[-0.01090, -0.00625]`, `w13 = -35.47` nats) |

#### Full-Capacity CUDA H9 JEPA Approach & Multi-Agent Interaction Ablation Suite (`scripts/run_jepa_and_agent_ablations.py`, `audit/experiments/results/jepa_and_agent_ablations.json`)

Executed on NVIDIA A10 (`24 GB VRAM`, `dim_slow=64, dim_fast=128, n_components=24`, 28 epochs, 4 seeds `0..3` on `1984–2015 -> 2016–2018` time-carved validation across both `H = 1 d` and `H = 7 d`, zero access to `2019–2024`):

1. **`JEPA-1` — Self-Supervised Innovation-JEPA Objective & Pure Frozen-Encoder Probe**:
   - **2-Stage Pure Self-Supervised JEPA Probe (`lam = 1.0`, encoder trained strictly on $\mathcal{L}_{\text{JEPA}}$ with `0` point-process gradients, then frozen for head fitting)**: achieves the **highest out-of-sample skill at both horizons** (`1d`: `(a)-(c) = +0.00275`, `66.1%` windows, `+0.08815` vs `ETASLite`; `7d`: `(a)-(c) = +0.00653`, `72.4%` windows, `+0.11501` vs `ETASLite`).
   - **Full Joint Innovation-JEPA (`lam = 0.85`)**: positive at both `1d` (`+0.00026`, `62.2%` windows) and `7d` (`+0.00368`, `69.4%` windows).
   - **No JEPA Loss — MLE Only (`w_JEPA = 0`)**: `1d` `(a)-(c)` drops negative to **`-0.00266`** and window win rate collapses by **`-20.8` percentage points** (`62.2% -> 41.4%`).
   - **No Causal 16-Zone Innovation Context (`F27` spatial blindness, M2)**: degrades both `1d` (`+0.00026 -> -0.00005`) and `7d` (`+0.00368 -> +0.00271`, win rate `69.4% -> 66.8%`).
2. **`JEPA-2` — VIB Bottleneck Dimensionality Curve (Mechanism M3 Stein/Akaike Tradeoff)**:
   - Monotone `1d` skill curve across $d_{\text{reg}} \in \{1, 2, 4, 16, 48, 192\}$: `+0.00643` (`69.4%`) $\to$ `+0.00303` (`62.8%`) $\to$ `+0.00026` (`62.2%`) $\to$ `-0.00159` $\to$ `-0.00375` $\to$ `-0.0470` (192-D coupled `z_fast`), confirming $d_{\text{reg}} \in \{1..4\}$ is the unique regime where both `1d` and `7d` remain positive (`7d` $d_{\text{reg}}=1$ wins **`84.5%`** of windows).
3. **`JEPA-3` — Physical Point-Process Decoder & Secular Tectonic Floor**:
   - **Legacy Pooled 24-Gaussian Head (M1)**: collapses to **`-0.3315` at `1d`** (`-0.2461` vs `ETASLite`) and **`-0.3321` at `7d`** (`-0.2236` vs `ETASLite`, `20.7%` windows) $\implies$ **`+0.332` nats/ev** gain from decomposed per-parent HKJ06 + Volterra triggering.
   - **Additive Secular Tectonic Floor (Path B) vs. Two-Sided `softmax` (Path A)**: removing $\mu_{\text{bg}, c} \ge \mu_{\text{sec}, c}$ drops `1d` `(a)-(c)` from **`+0.00026` to `-0.00291`** (`+0.00317` nats/ev gain).
4. **`JEPA-4` — Multi-Decade Seismic-Cycle Span (`2006` vs. `1994` vs. `1984`)**:
   - `2006–2015` (10 yr): `1d` raw LL `-5.9720` (`(a)-(c) = -0.0397`); `7d` raw LL `-4.2642` (`(a)-(c) = -0.0257`).
   - `1994–2015` (22 yr, incl. Northridge & Hector Mine): `1d` raw LL jumps **`+0.0766`** to `-5.8954`; `7d` raw LL jumps **`+0.0595`** to `-4.2047` and flips `(a)-(c)` positive (**`+0.0096`**).
   - `1984–2015` (32 yr, incl. Loma Prieta & Landers): flips **both `1d` (`+0.0003`) and `7d` (`+0.0037`)** positive simultaneously.
5. **Multi-Agent World-Model Interaction & LeCun Configurator Boundary (`Agent-1..3`)**:
   - **`Agent-1` (JEV System-1 `/v1/systemone` + System-2 Cascade & Hard Invariant `I1`)**: Zero-token System-1 (`output_tokens = 0`) fast-accepts routine walkdowns (`damage_mean = 0.0568`, `escalated = False`), escalates conflicting post-M6.4 SHM-vs-visual memos (`noul_conflict = 0.94 -> damage_mean = 0.46, std = 0.14`) and compound `ESS_COLLAPSE + PSIS_HEAVY_TAIL` telemetry to System-2, rejects `100%` of fabricated `0.9999` sitrep decimals via JEV-as-a-Judge, clamps `100%` of adversarial payloads, and certifies exact Invariant `I1` ($\|\Delta \Lambda_{\text{L0}}\|_\infty = 0.0$ at `94.9994` events/7d).
   - **`Agent-2` (L4 `GatedEvolutionaryAgent` + `LatentArchiveCriticJEPA` + `ParetoCertificationGatekeeper` on Ridgecrest `CVaR_0.99 = 0.3709`, `N = 192` draws, 2 gens)**: Ungated greedy `SE * sqrt(Cost)` promotion passes Invariant `I5` on `0/4` seeds ($\hat{k}_{\text{PSIS,worst}} = 0.8073 > 0.70$, $\min \text{ESS}/N = 0.0959 < 0.15$). With `ParetoCertificationGatekeeper`, mean $\hat{k}_{\text{PSIS}}$ drops from `0.6256 -> 0.4506` and $\min \text{ESS}/N$ rises to `0.1572`, certifying `2/4` seeds (`50%`) within 2 generations and flagging the remaining `2/4` seeds ($\hat{k}_{\max} = 0.5409 > 0.50$) as uncertified for direct Tier-A/B fallback (4-seed `|CVaR_0.99|` differences `0.092 ± 0.029` vs. `0.129 ± 0.047` have overlapping CIs and are not claimed as a resolved accuracy gain). Note also on H9 chronology and attribution: `Look #0` (pre-registered audit) saw 2019–2024 first and failed, making `Look #1` a locked post-audit second exposure and `Look #2` an exploratory post-hoc third exposure; furthermore, ~97% of `Look #1`'s gain over `ETASLite` (`+0.142` of `+0.146` at 1 d) comes from the physics-structured Hawkes–Volterra + HKJ06 kernel `(c)`, while the learned latent adds `+0.0042` at 1 d and `-0.0111` on 7 d pooled Poisson.
   - **`Agent-3` (Closed-Loop Tactical Bellman Horizon `H = 4` vs. Myopic `H = 1`)**: Across `6/6` sustained swarm episodes, 4-step Bellman MPC commits at `step 0` to permanent structural restoration (`seismic_retrofit`), whereas myopic `H = 1` greedy control defaults `6/6` times to non-restorative `temporary_closure` leaving `D = 0.48` unrepaired.
6. **Next-Gen Multi-Scale Frozen-SSL `EQ-JEPA`, Git-Sealed First-Look `Blind Gate C` (`commit 74296e2`), and 20-Seed `Track 3` Cross-Layer Tail-JEPA**:
   - **Pre-Registration & Permanent Retirement of `2019–2024`**: Frozen `Gate B` checkpoints (`eqjepa_v6_gate_b_ssl_marginal_frozen_H1_seed0.pt`, `_H7_seed0.pt`), SHA-256 digests, and hyperparameters (`lam = 1.0`, `marginal_csep_readout = True`, `context_mag_min = 2.0`, `target_mag_min = 2.8`) were committed and pushed (`commit 74296e2`, [`PREREGISTRATION_BLIND_GATE_C.md`](PREREGISTRATION_BLIND_GATE_C.md)) while `experiments/blind_2026/` did not exist on disk.
   - **`Gate A` Exact Causal Bayes Oracles (3 seeds)**: `C2-` stationary noise `+0.00005` (`95% CI [-0.00034, +0.00042]`); `C3+` multi-scale sub-threshold + `4.5:1` strike-anisotropy benchmark: **`+0.2382 ± 0.0051` nats/ev** over `(c)` (`95% CI [+0.1757, +0.3057]`, **`88.7%` Latent Gain Share over `ETASLite`**, `63.4%` Bayes Oracle recovery, $p = 5.74 \times 10^{-21}$).
   - **`Gate B` Pre-2019 California Validation (`1984–2015 -> 2016–2018`, 3 seeds, zero `2019–2024` access)**: **`1d`: `+0.0935 ± 0.0012` nats/ev** (`95% CI [+0.0496, +0.1490]`, **`42.7%` Latent Gain Share**, $p = 3.72 \times 10^{-7}$); **`7d`: `+0.1139 ± 0.0056` nats/ev** (`95% CI [+0.0908, +0.1411]`, **`65.4%` Latent Gain Share**, $p = 2.44 \times 10^{-16}$).
   - **First-Look `Blind Gate C` (`nextgen_blind_gate_c_first_look.json`, 3 seeds, `12/12` runs `(a) > (c)`)**:
     - **8-Year Out-of-Region CSEP Italy (`2018–2025` INGV, zero Italy tuning)**: **`1d`: `+0.1551 ± 0.0036` nats/ev** (`95% block CI [+0.0783, +0.2500]`, `+0.3632` over `ETASLite`, **`42.7%` Latent Gain Share**, `526/832 = 63.2%` windows, $p = 9.85 \times 10^{-9}$); **`7d`: `+0.1056 ± 0.0050` nats/ev** (`95% block CI [+0.0700, +0.1465]`, `+0.3673` over `ETASLite`, **`28.7%` share**, `281/416 = 67.5%` windows, $p = 1.13 \times 10^{-14}$).
     - **2-Year Prospective California (`2024-04 -> 2026-03` USGS ComCat)**: **`1d`: `+0.0501 ± 0.0118` nats/ev** (`95% block CI [-0.0110, +0.1069]`, `+0.4753` over `ETASLite`, `10.5%` share, `133/209 = 63.6%` windows, Wilcoxon $p = 2.11 \times 10^{-4}$); **`7d`: `+0.0210 ± 0.0078` nats/ev** (`95% block CI [-0.0341, +0.0785]`, `+0.3912` over `ETASLite`, `74/105 = 70.5%` windows, $p = 2.45 \times 10^{-4}$).
   - **`Track 3` 20-Seed `L2–L4` Cross-Layer Tail-JEPA & Pretrained Proposal-Critic (`nextgen_track3_l4_benchmark.json`)**: **`20/20 = 100.0%` Invariant-`I5` certification** (median $\hat{k}_{\text{PSIS}} = 0.1456 \le 0.50$) and **`8.58x` variance-reduction efficiency** over matched-HF Crude MC (`CVaR_0.99` RMSE `0.0860` vs. `0.2520`, `-11%` HF calls vs. `no_jepa_ucb`).

---

## 6. Certified NVIDIA A10 GPU Training & `27 / 27` Gate Verification Summary

Full CUDA training and certification were executed on an NVIDIA A10 GPU (`24 GB VRAM`, `device = cuda`) via `scripts/train_unified_hjepa_seisgno_gpu.py` and `scripts/run_seisgno_hjepa_verification.py --use-trained-checkpoints --device cuda` (full ledger in [`results/agentic_psha/UNIFIED_G01_G27_AUDIT_REPORT.md`](../../results/agentic_psha/UNIFIED_G01_G27_AUDIT_REPORT.md)):

- **Trained Checkpoints**:
  - `results/l0_l3/checkpoints/l0_hjepa_v5_unified.pt`: 36 epochs over 527 California catalog windows (`19,152` raw events, `5,491` declustered), 5-fold block-orthogonal Procrustes OOF dispersion $r_{\text{med}} = 1.391$, structural background additivity error `0.0` (`G19`).
  - `results/l0_l3/checkpoints/seisgno_v1_unified.pt`: 120 epochs over 64 planar RC frame topologies (3–6 stories) + 18 disjoint graph-split calibration topologies (`n_conf = 48`), calibration Pearson $r = 0.778$, held-out conformal coverage `95.83%` (`85.0%` overall including zero-shot 8–12 story frames, `G24`).
- **Key Certified Metrics (`27 / 27 PASS`)**:
  - **2026 JEPA Pillars (`G13–G16`)**: `T-JEPA` slow-shortcut leakage `0.0` vs legacy `0.4217` (`G13`); `EO-JEPA` 4-step 128-D latent rollout $\operatorname{PDC} = 0.9688$ with monotone $r_{\text{eff}} \le r_{\text{nom}}$ (`G14`); `PI-JEPA` 0-ODE pretraining (`0` HF solves) lowers 48-shot 3-story MDOF $\ln\mu_d$ RMSE from `0.5009` to `0.4685` (`G15`); `Agentic-JEPA` replay-buffered proposal discrimination gap `+1.9951` (`G16`).
  - **SeisGNO Physics Certificates (`G20–G25`)**: Exact small-amplitude elastic slope `0.9999993` and $|u_{\text{raw}} - u_{\text{lin}}|_\infty = 0.0$ (`G20`); PICNN midpoint dissipation $\min \mathcal{D}_m^k = 0.0 \ge 0$ (`G21`); $T_1$-scaled Citardauq energy projection contracts 4S median EGR `27.58% -> 0.00%` and 12S zero-shot EGR `21.02% -> 17.87%` with $\mathrm{EGR}_{\text{post}} \le \mathrm{EGR}_{\text{raw}}$ (`G22`); permutation/sign/$\mathrm{SO}(2)$ invariance `3.82e-8` (`G23`); raised-cosine partition of unity `0.0` (`G25`).
  - **L4 & L5 Risk/Control (`G10–G12, G26–G27`)**: 16-D Cornuet DM-AMIS + MFIS achieves `4.38x` variance reduction vs Crude MC (`1.78x` vs Scalar Disagg IS) on July 5, 2019 Ridgecrest ($\operatorname{CVaR}_{0.99}^{\text{ref}} = 0.4789$, $\hat{k}_{\text{ZS}} = -1.541 \le 0.50$, $\max w / \bar{w} = 25.4 \le W_{\max} = 12487.69$); 200-rep 3-arm MFIS eliminates `-14.485%` deterministic-fallback bias down to `-0.617%` (`G26`); L5 17-point SHM inspection VoI peaks at `+0.0081` (`\ge 0`), Exact MCKP spends `0.0832 <= 0.085` lowering common-shock portfolio $\operatorname{CVaR}_{0.99}$, and `SeisGNO` reverse-mode `torch.autograd.grad` ranks all member retrofit sensitivities cleanly (`G12, G27`).

### Publication Figures
- [`figures/fig1_seisgno_zeroshot_and_energy.png`](figures/fig1_seisgno_zeroshot_and_energy.png) — Zero-shot 10-story roof waveform, 4S–12S cross-topology scaling, and energy-manifold contraction.
- [`figures/fig2_seisgno_error_indicator_conformal.png`](figures/fig2_seisgno_error_indicator_conformal.png) — Graph-split conformal bound $\widehat{Q}_{0.90}(\eta)$ and 120-epoch A10 convergence.
- [`figures/fig3_g22_mfis_unbiasedness_and_l4_cvar.png`](figures/fig3_g22_mfis_unbiasedness_and_l4_cvar.png) — 200-rep MFIS unbiasedness certificate, L4 multi-seed $\operatorname{CVaR}_{0.99}$ (`4.38x` VRF), and Fissler–Ziegel proper score surface.
- [`figures/fig4_l0_l2_l5_statistical_verification.png`](figures/fig4_l0_l2_l5_statistical_verification.png) — Afshari–Stewart duration scaling, 17-point preposterior SHM VoI curve, and $O(|E|)$ autodiff member retrofit sensitivities.

---

## 7. Remote GPU Execution Commands (Lambda NVIDIA A10 24 GB VRAM)

From WSL (where passwordless SSH to `ubuntu@170.9.17.255` is configured):

```bash
cd /mnt/c/Users/kurt-/Desktop/eqjepa
bash scripts/sync_and_run_lambda_a10.sh ubuntu@170.9.17.255 /home/ubuntu/eqjepa_unified
```

This syncs the unified branch, trains unfrozen `TwoScaleHJEPA` (`l0_hjepa_v5_unified.pt`) and 64-topology 120-epoch `SeisGNO` (`seisgno_v1_unified.pt`) on the NVIDIA A10 (`--device cuda --amp`), runs all 35 unit tests and the 27-gate `G01–G27` certification suite, rebuilds the figures and HTML monograph, and pulls all checkpoints and certified JSON/NPZ/Markdown reports back into `results/`.
