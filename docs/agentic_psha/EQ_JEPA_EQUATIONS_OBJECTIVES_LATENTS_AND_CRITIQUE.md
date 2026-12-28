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

### 5.1 Pre-Registered H9 Latent Diagnosis, Complete-ETAS Audit (`Look R1/R2`), and Honest Credit Attribution

> **Governance & Executable Multiverse Specification**: Reconciled under `AGENTS.md §0` (Research-Integrity Protocol), [`../../astra.yaml`](../../astra.yaml), [`../../critique/PR5_CRITIQUE_AND_PREREGISTRATION.md`](../../critique/PR5_CRITIQUE_AND_PREREGISTRATION.md), and [`../../critique/LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md`](../../critique/LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md).

Pre-registered evaluations on 2019–2024 California seismicity (`audit/EXPLORATION.md`, **`Look #0`**) originally revealed that the pooled-intensity `TwoScaleHJEPA` lost to `ETASLite` at 1 day ($\Delta\mathrm{IG} = -1.141$, CI $[-1.83, -0.57]$), lost to its own kernel at 1 day ($-0.199$ / $-0.047$), was unresolved at 7 days ($+0.038$, CI $[-0.013, +0.089]$), and failed a synthetic 2-state hidden-regime positive control (`C2+`: $-0.087$, CI $[-0.151, -0.024]$; `C2-`: $-0.186$). Diagnostic ablations on synthetic `C2` and `2016–2018` validation isolated **four mechanisms** (`src/cvar_psha/eq_jepa/model_hjepa.py`):

1. **Pooled Spatial Smearing of Parent-Localized Omori Triggering (`M1`)**: Summing `bg_count + trig_count` into one scalar before multiplying by 24 coarse Gaussians smeared 1-day triggered aftershocks across $\sim 35\text{ km}$ + 14% statewide floor. **Fix**: Decomposed exact per-parent HKJ06 isotropic power-law cell masses $F_i(c)$ ($d(M_i) = 0.5 + 6\times 10^{-5}10^{0.5 M_i}\text{ km}$, lowering $c_{\min} \to 0.001\text{ d}$ so $c = 0.0035\text{ d}$ is reachable) + Cauchy-semigroup multi-generation cascade spread ($d_{\ge 2} = d_1 + 0.65\text{ km}$), trained under exact 3D non-separable Ogata teacher-forced MLE and warm-started by 25-step stochastic-declustering EM (`fit_etas_anchor`).
2. **Spatial Blindness & 99.8% Target Overlap in `z_slow` (`F27` / `M2`)**: Statewide monthly sums `(120, 2)` erased regional North/South coordinates while `future_long_history` overlapped `long_history` by $3,643/3,650\text{ d}$. **Fix**: Precomputed strictly causal HKJ06 background innovation responsibilities $\phi_i \in (0, 1]$ over a $4\times 4 = 16$-zone grid across trailing `[3, 10, 30, 60, 120, 240] d` (`regime_context`) paired with a zero-overlap post-$t_0$ `[t_0, t_0 + 28\text{d})` zone-count summary (`regime_target`).
3. **The Empirical `-0.0814` `VICReg/SIGReg` High-Dimensional Overfitting Penalty (`M3`)**: Even after decomposing HKJ06 triggering (`C2+ = +0.0023`, `C2- = -0.0814`), feeding all 192 `VICReg/SIGReg` unit-variance dimensions $[z_{\text{slow}}, z_{\text{fast}}]$ (including 128-D 30-day aftershock tokens) into `regime_bottleneck` incurred an empirical `-0.0814 nats/event` variance overfitting penalty across 337 training windows that canceled the $+0.0837$ true regime signal. **Fix**: Decoupled a **deterministic L2-regularized linear bottleneck** $z_{\text{reg}} \in \mathbb{R}^4$ (`reg_head`, penalized by `0.06 * ||z_reg||^2`; note per `AGENTS.md §0` Rules 9–10 that this is a deterministic L2 bottleneck, not a stochastic Variational Information Bottleneck with KL divergence), predicting an **anchored 4-harmonic spatial linear projection (`reg_tgt_anchor`) plus `0.20 *` a small EMA residual MLP** of post-$t_0$ `regime_target` counts (supervised auxiliary future-count prediction rather than context-encoder EMA I-JEPA).
4. **Small-Sample EMA Target Decay (`M4`)**: An ImageNet-calibrated $\tau_{\text{base}} = 0.992$ cosine ramp over $K \approx 308$ steps (10-year 2006–2015 split) retained $\prod_{k=0}^{307} \tau_k \approx 0.29$ of initial copied weights. Scaling $\tau_{\text{base,eff}} = \min(\tau_{\text{base}}, \max(0.85, 1 - 10/K))$ lowers $\tau_{\text{base}}$ whenever $K < 1250$; **note transparently** that on the 1984-start H9 runs ($K = 1596$) and 2016–2018 ablations ($K = 1456$), $\max(0.85, 1 - 10/K) > 0.992$, so `update_target_ema` left $\tau_{\text{base}} = 0.992$ unchanged (a no-op on those runs).

#### Reconciled H9 Verification Ledger (`audit/H9_REVIEW.md`, `astra.yaml` `Look R1/R2`, Expanded 1981–2024 USGS ComCat)
- **Gate A (`C2` Synthetic Controls, 5 seeds, $H=7\text{ d}$)**:
  - **`C2-` (No Hidden Regime)**: `(a) - (c) = +0.0001`, 95% $t$-CI `[-0.0001, +0.0002]` ($|\mathrm{C2-}| \le 0.01$; `-0.0814` overfitting penalty eliminated).
  - **`C2+` (2-State 180-Day Hidden Regime)**: `(a) - (c) = +0.0619`, SE `0.0023` ($t_4 = +26.9$), 95% $t$-CI `[+0.0555, +0.0684]` (`5/5` seeds).
- **Gate B (`2016–2018` Time-Carved Validation, 4 seeds)**: `1984_s7_lam085` achieved `(a) - (c) = +0.0122 +/- 0.0011` at `1 d` and `+0.0132 +/- 0.0020` at `7 d`.
- **Gate C (`2019–2024` Post-Audit `Look #1` & Complete-ETAS Re-Tests `Look R1/R2`, 8 seeds `0..7` — Joint Window+Seed Block-Bootstrap CIs)**:
  - Because `Look #0` already evaluated `2019–2024` and failed, `Look #1` is a **post-audit second exposure** (exploratory wrt `2019–2024`), and `Look #2` (`tectonic_floor_additive=True`) is an **exploratory post-hoc third exposure**.
  - **Against Complete `ETASLite` (`in_window_cascade=True, decluster_background=True`, `Look R1/R2`)**: Legacy `ETASLite` applied HKJ06 Eq. 9 directly (first-generation offspring only, undeclustered histogram background, predicting `7.63` vs. `20.71` observed events/7d). Once `ETASLite` includes the Helmstetter–Sornette Volterra renewal cascade and EM background declustering (`results/baseline/h9_retest_eval.json`), `ETASLite` IG rises from `1.5860 -> 1.7061` at `1 d` (`1.7652` with `M >= 2.0` parents) and from `0.2944 -> 0.6229` at `7 d`, reducing `Look #1` `(a) - ETASLite` from `+0.1462 / +0.2783` to **`+0.0261` (`95% joint block CI [-0.0157, +0.0777]`, `not resolved`) at `1 d`** (`-0.0330 [-0.1049, +0.0372]` vs `M >= 2.0` complete `ETASLite`) and **`-0.0502` (`[-0.1286, +0.0792]`, `not resolved`) at `7 d`**.
  - **Against Own Constant-Latent Physics Kernel `(c)` (`AGENTS.md §0` Rule 7 Joint Block Bootstrap)**: Including test-window uncertainty via joint 4-window + seed block bootstrap, `Look #1` (`1984_s7_lam085`) gives **`(a) - (c) = +0.0042` (`95% joint block CI [-0.0040, +0.0142]`, `not resolved`; seed-only $t_7$ `[+0.0020, +0.0064]`) at `1 d`** and **`-0.0111` (`joint block CI [-0.0251, +0.0056]`, `not resolved`; seed-only `[-0.0173, -0.0048]`) at `7 d`**. On the two 2006–2018 start runs, `(a) - (c)` is negative at both horizons (`locked_2006`: `-0.0024` at `1 d`, `-0.0189` at `7 d`; `repo2006_w020`: `-0.0022` at `1 d`, `-0.0024` at `7 d`).
  - **Forensic Diagnosis of Window `w = 13` & Scoring-Rule Qualifications (`AGENTS.md §0` Rules 8 & 10)**:
    - Across the 154 `7 d` windows, a **per-window Wilcoxon signed-rank test** (distinct from Rhoades et al. 2011's per-earthquake W-test; Savran et al. 2020 defines no W-test) finds `(a) > (c)` on `91/154` (`59.1%`) windows in `Look #1` (**two-sided $p = 0.0115$**; `104/154 = 67.5%`, two-sided $p = 0.0023$ at `1 d`) and `112/154` (`72.7%`, two-sided $p = 2.12 \times 10^{-8}$) in exploratory `Look #2`.
    - Window `w = 13` (`2019-07-02 -> 2019-07-09`, issued ~58 h before the July 4/5 M6.4+M7.1 Ridgecrest sequence, $N_{13} = 1,130 / 3,190 = 35.42\%$) contributes `-40.19` nats in `Look #1` (`a/c = 0.9651`) and `-35.47` nats in `Look #2` (`a/c = 0.9691`) by Law-of-Total-Expectation pre-mainshock background conservation.
    - **Strictly exploratory / non-evidential post-hoc diagnostics**: Excluding `w = 13` (`argmax N_w`) is post-hoc outcome selection and yields `+0.00238` (**95% $t_7$-CI `[-0.00003, +0.00478]`, `not resolved`** in `Look #1`; `+0.00393 [+0.00290, +0.00497]` in `Look #2`); dividing per-window log-likelihoods by realized count `max(N_w, 1)` ("equal-window score", `+0.00571 [-0.00027, +0.01170]` in `Look #1`) is an **improper scoring rule** that rewards under-forecasting; and post-hoc NB cluster re-weighting (`+0.00208 [-0.00019, +0.00435]` in `Look #1`) cannot overturn the pre-registered Poisson IG endpoint.

#### Side-by-Side Reconciled H9 Ledger (`2019–2024` California, 154 Windows, 8 Seeds `0..7`)

| Benchmark / Metric (`AGENTS.md §0` Joint 4-Window + Seed Block Bootstrap where applicable) | `Look #0`: Blind Audit (`C1/C3`) | `Look #1`: `1984_s7_lam085` (2nd Look) | `Look #1`: `locked_2006` / `repo2006_w020` (2006 Start) | `Look #2`: `1984_s7` Tectonic Floor (3rd, Expl.) |
| :--- | :---: | :---: | :---: | :---: |
| **Gate A `C2-` / `C2+`** (Synthetic 7 d, 5 seeds) | `-0.186` / `-0.087` (`WORSE`) | `+0.0001` / **`+0.0619`** (`5/5`) | `+0.0001` / `+0.0619` | `0.0000` / `+0.0604` (`5/5`) |
| **`1d` `(a) - Complete M>=2.8 ETASLite`** (`1984–2018` ETAS, `Look R1/R2`) | — | `+0.0261` (`[-0.0157, +0.0777]`, **not res.**) | `+0.0291` / `+0.0294` (**not res.**) | `+0.0265` (`[-0.0151, +0.0782]`, **not res.**) |
| **`1d` `(a) - Complete M>=2.0 ETASLite`** (`1984–2018` ETAS, `Look R2`) | — | `-0.0330` (`[-0.1049, +0.0372]`, **not res.**) | `-0.0299` / `-0.0297` (**not res.**) | `-0.0326` (`[-0.1047, +0.0375]`, **not res.**) |
| **`1d` `(a) - Legacy 1st-Gen ETASLite`** (`1984–2018` ETAS Ref.) | `-1.141` (`[-1.826, -0.570]`) | `+0.1462` (`[+0.0435, +0.2312]`) | `+0.1492` / `+0.1495` (`2006` ETAS: `+0.1285`/`+0.1287`) | `+0.1466` (`[+0.0443, +0.2318]`) |
| **`1d` `(a) - Kernel (c)`** (Joint Block CI / Seed $t_7$ CI) | `-0.047` (`[-0.068, -0.026]`) | `+0.0042` (`[-0.0040, +0.0142]` **not res.**; $t_7$ `[+0.0020, +0.0064]`) | `-0.0024` / `-0.0022` (seed `WORSE` on `locked`) | `+0.0046` (`[-0.0036, +0.0148]` **not res.**) |
| **`1d` Per-Window Wilcoxon vs `(c)`** (Win Rate, 2-Sided $p$) | — | `104/154` (`67.5%`, $p = 0.0023$) | `53/154` ($p=0.0018$, worse) / `62/154` ($p=0.125$) | `105/154` (`68.2%`, $p = 0.0017$) |
| **`7d` `(a) - Complete M>=2.8 ETASLite`** (`1984–2018` ETAS, `Look R1/R2`) | — | `-0.0502` (`[-0.1286, +0.0792]`, **not res.**) | `-0.0676` / `-0.0511` (**not res.**) | `-0.0477` (`[-0.1252, +0.0827]`, **not res.**) |
| **`7d` `(a) - Complete M>=2.0 ETASLite`** (`1984–2018` ETAS, `Look R2`) | — | `+0.0178` (`[-0.0135, +0.0535]`, **not res.**) | `+0.0004` / `+0.0169` (**not res.**) | `+0.0203` (`[-0.0133, +0.0569]`, **not res.**) |
| **`7d` `(a) - Legacy 1st-Gen ETASLite`** (`1984–2018` ETAS Ref.) | `+0.045` (`[-1.086, +0.711]`) | `+0.2783` (`[+0.1223, +0.3534]`) | `+0.2610` / `+0.2775` (`2006` ETAS: `+0.5160`/`+0.5325`) | `+0.2808` (`[+0.1251, +0.3559]`) |
| **`7d` `(a) - Kernel (c)`** (Joint Block CI / Seed $t_7$ CI) | `+0.030` (`[-0.026, +0.085]`) | `-0.0111` (`[-0.0251, +0.0056]` **not res.**; $t_7$ `[-0.0173, -0.0048]`) | `-0.0189` / `-0.0024` (seed `WORSE` on `locked`) | `-0.0086` (`[-0.0192, +0.0061]` **not res.**) |
| **`7d` Per-Window Wilcoxon vs `(c)`** (Win Rate, 2-Sided $p$) | — | `91/154` (`59.1%`, $p = 0.0115$) | `113/154` ($p=1.2\times 10^{-6}$) / `101/154` ($p=4.8\times 10^{-5}$) | `112/154` (`72.7%`, $p = 2.12\times 10^{-8}$) |
| **`7d` Excl. `w=13`** (*Outcome-Selected, Exploratory Only*) | — | `+0.00238` (`[-0.00003, +0.00478]`, **not res.**) | `+0.00727` / `+0.00910` | `+0.00393` (`[+0.00290, +0.00497]`) |

#### Full-Capacity CUDA H9 Ablations (`JEPA-1..4`), Multi-Agent Interaction (`Agent-1..3`), and ASTRA `Look R2` Audit of Next-Gen `Gate A/B/C` & `Track 3`

Executed on NVIDIA A10 (`24 GB VRAM`, `dim_slow=64, dim_fast=128, n_components=24`, 28 epochs, 4 seeds `0..3` on `1984–2015 -> 2016–2018` validation):

1. **`JEPA-1` — Two-Stage Anchored Auxiliary Pretraining vs. Joint & MLE-Only**:
   - **2-Stage Frozen Anchored-Target Probe (`lam = 1.0`, Stage 1 trained strictly on anchored post-`t0` innovation summary $\mathcal{L}_{\text{aux}}$ with `0` point-process likelihood gradients, then frozen for head fitting)**: achieves the highest validation skill (`1d`: `(a)-(c) = +0.00275`, `66.1%` windows; `7d`: `(a)-(c) = +0.00653`, `72.4%` windows).
   - **Full Joint (`lam = 0.85`)**: `+0.00026` (`1d`) and `+0.00368` (`7d`).
   - **MLE Only (`w_JEPA = 0`)**: `1d` `(a)-(c)` drops to `-0.00266` (`62.2% -> 41.4%` windows).
   - **No Causal 16-Zone Innovation Context (`F27` / `M2`)**: degrades `1d` (`+0.00026 -> -0.00005`) and `7d` (`+0.00368 -> +0.00271`).
2. **`JEPA-2` — Deterministic L2-Regularized Bottleneck Dimensionality Curve (`M3`)**:
   - Monotone `1d` validation curve across $d_{\text{reg}} \in \{1, 2, 4, 16, 48, 192\}$: `+0.00643` $\to$ `+0.00303` $\to$ `+0.00026` $\to$ `-0.00159` $\to$ `-0.00375` $\to$ `-0.0470` (192-D coupled `z_fast`).
3. **`JEPA-3` — Physical Point-Process Decoder & Secular Tectonic Floor**:
   - **Legacy Pooled 24-Gaussian Head (`M1`)**: collapses to `-0.3315` (`1d`) and `-0.3321` (`7d`) $\implies$ `+0.332 nats/ev` structural gain from per-parent HKJ06 + Volterra triggering.
   - **Additive Secular Tectonic Floor vs. Two-Sided `softmax`**: `+0.00026` vs `-0.00291` at `1d` (`+0.00317` gain).
4. **`JEPA-4` — Multi-Decade Seismic-Cycle Span (`2006` vs. `1994` vs. `1984`)**:
   - `2006–2015` (10 yr): `(a)-(c) = -0.0397` (`1d`) and `-0.0257` (`7d`); `1994–2015` (22 yr): raw LL improves `+0.0766` (`1d`) and `+0.0595` (`7d`, `(a)-(c) = +0.0096`); `1984–2015` (32 yr): both `1d` (`+0.0003`) and `7d` (`+0.0037`) positive on `2016–2018` validation.
5. **Multi-Agent World-Model Interaction & LeCun Action-Consequence Boundary (`Agent-1..3`, [`LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md`](../../critique/LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md))**:
   - **`Agent-1` (JEV System-1 `/v1/systemone` + System-2 Cascade & Invariant `I1`)**: Zero-token System-1 (`output_tokens = 0`) fast-accepts routine walkdowns (`damage_mean = 0.0568`), escalates conflicting visual-vs-SHM memos (`noul_conflict = 0.94 -> damage_mean = 0.46, std = 0.14`), rejects `100%` of fabricated `0.9999` sitrep claims, and certifies exact Invariant `I1` ($\|\Delta \Lambda_{\text{L0}}\|_\infty = 0.0$).
   - **`Agent-2` (Cold-Start 2-Gen `GatedEvolutionaryAgent`, `N = 192` draws)**: Ungated greedy selection passes `I5` on `0/4` seeds ($\hat{k}_{\max} = 0.8073$); `ParetoCertificationGatekeeper` certifies `2/4` seeds (`50%`, $\hat{k}_{\text{mean}} = 0.4506$) and flags the remaining `2/4` seeds as uncertified (note `no_jepa_archive_critic_ucb_only` produces identical 2-gen cold-start metrics, and 4-seed `|CVaR_0.99|` errors `0.092 ± 0.029` vs. `0.129 ± 0.047` overlap).
   - **`Agent-3` (Closed-Loop Tactical Bellman Horizon `H = 4` vs. Myopic `H = 1`)**: Across `6/6` sustained swarm episodes, 4-step Bellman MPC anticipates cumulative multi-window Park–Ang damage under L0 Volterra cascades and commits at `step 0` to permanent `seismic_retrofit`, whereas myopic `H = 1` defaults `6/6` times to non-restorative `temporary_closure`.
6. **Next-Gen Multi-Scale Two-Stage Anchored `EQ-JEPA`, `Blind Gate C` (`commit 74296e2`), ASTRA `Look R2` Complete-ETAS Audit, and `Track 3` Full Gate Verdicts**:
   - **Terminology & Input Parity Disclosure (`AGENTS.md §0` Rules 4, 9 & 10)**: Stage 1 (`lam = 1.0`) trains `cell_enc` ($20\times 22\times 6$) and `seq_enc` ($d_{\text{seq}}=4$) against **anchored post-`t0` cell/sequence count and strike summaries (`cell_tgt_anchor`, `seq_tgt_anchor`)** (including post-`t0` `M >= 2.8` counts in channel 3), rather than label-free EMA-encoder I-JEPA. In addition, at `74296e2`, `(a)` received `M 2.0–2.8` microseismicity (`s_bg_cap = 1.25`) while `(c)` received only `M >= 2.8` (`s_bg_cap = 0.85`).
   - **`Gate A` Synthetic Causal-Bayes Oracles (`nextgen_gate_a_oracle_summary.json`, `"all_passed": false`)**: `C2-` stationary noise passed (`+0.00005`, `[-0.00034, +0.00042]`); `C2+` 2-state telegraph scored `+0.0267` (`16.6%` oracle recovery vs. `80%` threshold -> **FAIL**); `C3+` multi-scale anisotropic scored `+0.2193` joint / `+0.2382` 2-stage (`[+0.1757, +0.3057]`, `58.4%` / `63.4%` oracle recovery vs. `75%` and `+0.26` thresholds -> **FAIL** on pre-set gate bars).
   - **`Gate B` Pre-2019 CA Validation (`1984–2015 -> 2016–2018`, 3 seeds, `Look R2`)**: `(a) - (c) = +0.0935` (`joint block CI [+0.0482, +0.1522]`) at `1 d` and `+0.1139` (`[+0.0882, +0.1444]`, or `+0.0829 [+0.0608, +0.1053]` vs. best teacher-forced `(c)` `0.5269`) at `7 d`; the `M >= 2.8`-only arm `m28_only_field_aniso_jepa` gave `+0.0028 [-0.0070, +0.0119]` (`1 d`) and `+0.0170 [-0.0041, +0.0344]` (`7 d`), both unresolved. Against complete `M >= 2.8` `ETASLite` (`baseline`), `(a)` achieves **`+0.1505` (`[+0.0850, +0.2347]`, `62.2%` share)** at `1 d` and **`+0.1706` (`[+0.1255, +0.2184]`, `66.7%` share)** at `7 d`; against information-matched `M >= 2.0` complete `ETASLite` (`m20_info_matched_etas`), `(a)` achieves **`+0.0651` (`[+0.0120, +0.1244]`)** at `1 d` and **`+0.1250` (`[+0.0863, +0.1649]`)** at `7 d` (*note: `Gate B` is the validation split used for model selection, not a blind test confirmation*).
   - **First-Look `Blind Gate C` (`nextgen_blind_gate_c_first_look.json`, executed once at `74296e2`, audited in ASTRA `Look R2`)**:
     - **2-Year Prospective California (`2024-04 -> 2026-03` USGS)**: `(a) - (c) = +0.0501` (`6-win block CI [-0.0110, +0.1069]`) at `1 d` and `+0.0210` (`[-0.0341, +0.0785]`) at `7 d` — **not resolved at either horizon**. Completing `ETASLite` shrinks `(a) - ETASLite` point differences from `+0.4753 / +0.3912` (legacy) down to `+0.1096 / +0.0616` (`M >= 2.8` complete) and `+0.0859 / +0.0685` (`M >= 2.0` complete; no stored `Gate C` `ll_w`).
     - **8-Year Out-of-Region CSEP Italy (`2018–2025` INGV)**: `(a) - (c) = +0.1551` (`[+0.0783, +0.2500]`) at `1 d` and `+0.1056` (`[+0.0700, +0.1465]`) at `7 d` — resolved above `M >= 2.8` `(c)`, **but confounded by `M 2.0–2.8` input/capacity asymmetry**; meanwhile fixed Southern California HKJ06 parameters yield supercritical branching on Italy (`n = 1.0438` at `M >= 2.8`, `n = 1.0905` at `M >= 2.0` -> pre-registered **`no_verdict`**), proving out-of-region benchmarks require jointly ML-fitted `(alpha, c, p, b)` ETAS baselines on an untouched region.
   - **`Track 3` 20-Seed 5-Arm `L2–L4` Cross-Layer Tail-JEPA & Proposal Critic (`nextgen_track3_l4_benchmark.json`, `"all_passed": false`)**: Across all 5 recorded arms, `cold_start_jepa_gated_agent` (`CrossLayerTailJEPA` + online critic) achieves `20/20` `I5` pass, `CVaR_0.99` RMSE `0.0839` (`9.01x` vs. Crude MC `0.2520`, `102.50` `Fid-2` calls), and best OOS FZ (`-1.3921`); `no_jepa_ucb_gated_agent` achieves `20/20` `I5` pass, `RMSE 0.0866` (`8.46x` vs. Crude MC, `102.55` `Fid-2` calls, OOS FZ `-1.3773`); and `pretrained_cross_layer_jepa_agent` achieves `20/20` `I5` pass, `RMSE 0.0860` (`8.58x` vs. Crude MC) with `-10.7%` fewer `Fid-2` calls (`91.55`) at worse OOS FZ (`-0.9685`, `"oos_fz_strictly_better_than_no_jepa": false`).

---

## 6. Certified NVIDIA A10 GPU Training & `29`-Gate / `139`-Test Verification Summary

Full CUDA training and verification were executed on an NVIDIA A10 GPU (`24 GB VRAM`, `device = cuda`) via `scripts/train_unified_hjepa_seisgno_gpu.py` and `scripts/run_seisgno_hjepa_verification.py` (telemetry recorded in `results/agentic_psha/gpu_training_manifest.json`, `results/agentic_psha/seisgno_hjepa_verification.json`, and [`results/agentic_psha/RECONCILIATION_SUMMARY.md`](../../results/agentic_psha/RECONCILIATION_SUMMARY.md)):

- **Trained Checkpoints (`gpu_training_manifest.json`)**:
  - `results/l0_l3/checkpoints/l0_hjepa_v5_unified.pt`: 32 epochs on 1981–2024 California ComCat, 5-fold frozen-encoder OOF Negative-Binomial dispersion $r_{\text{med}} = 2.9945$, structural background additivity error `0.0` (`G15`).
  - `results/l0_l3/checkpoints/seisgno_v1_unified.pt`: 32 coarse-to-fine epochs over 64 planar RC frame topologies (3–8 stories) + 18 disjoint graph-split calibration topologies (`n_conf = 48`), calibration Pearson $r = 0.6716$, held-out disjoint-graph conformal coverage `93.75%`, zero-shot 10S `rrmse = 37.1%` (`0.00%` energy gap) and 12S `rrmse = 27.1%` (`0.01%` energy gap).
- **Key Certified Metrics (`29` Gates `G01–G29`, `139` Collected `pytest` Cases)**:
  - **2026 JEPA Pillars**: `T-JEPA` slow-shortcut leakage `0.0` vs legacy `0.4217`; `EO-JEPA` 4-step 128-D latent rollout $\operatorname{PDC} = 0.9688$ with monotone $r_{\text{eff}} \le r_{\text{nom}}$; `PI-JEPA` 0-ODE pretraining (`0` HF solves) lowers 48-shot 3-story MDOF $\ln\mu_d$ RMSE from `0.5009` to `0.4685`; `Agentic-JEPA` replay-buffered proposal discrimination gap `+1.9951`.
  - **SeisGNO Physics Certificates (`G16–G21, G26–G27`)**: Exact small-amplitude elastic slope `1.000001` (`G16`); PICNN midpoint dissipation $\min \mathcal{D}_m^k = 0.0 \ge 0$ (`G17`); Citardauq energy projection contracts CPU benchmark 4–12S EGR `30.7–48.7% -> 0.00–0.59%` (`G18`); permutation/sign/$\mathrm{SO}(2)$ invariance `7.45e-8` (`G19`); raised-cosine partition of unity `0.0` (`G21`); strict prefix causality `< 10^{-11}` (`G26`); and nonzero $z_0$ semigroup restart `< 10^{-9}` (`G27`).
  - **L4 & L5 Risk/Control (`G10–G12, G22–G23, G28–G29`)**: 4-level Cornuet DM-AMIS + MFIS achieves `5.18x` (`--use-trained-checkpoints`, `cvar_ref = 0.2437`, $\hat{k}_{\text{ZS}} = 0.0617$, $w/\bar{w} = 10.09 \le W_{\max} = 477.1$) to `8.32x` (3-story MDOF Ridgecrest benchmark, $w/\bar{w} = 10.68 \le W_{\max} = 331.66$) variance reduction vs Crude MC; 200-rep 3-arm MFIS eliminates `-14.49%` deterministic-fallback bias down to `-0.63%` (`G22`); and L5 Bayes-consistent filtering achieves `0.880` 90% CI coverage, `-38.2%` CRPS, and $\le 3.8 \times 10^{-8}$ martingale error (`G28–G29`).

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

This syncs the unified branch (`ubuntu@64.181.248.85` / NVIDIA A10 24 GB VRAM), trains `TwoScaleHJEPA` (`l0_hjepa_v5_unified.pt`) and 64-topology `SeisGNO` (`seisgno_v1_unified.pt`) on CUDA (`--device cuda --amp`), runs the 139-case `pytest` suite and 29-gate `G01–G29` verification runner, and pulls all checkpoints and JSON/NPZ/Markdown reports back into `results/`.
