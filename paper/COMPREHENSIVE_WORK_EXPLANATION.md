# EQ-JEPA + SeisGNO: Comprehensive Mathematical, Physical, and Multi-Agent Explanation of the Work

**Manuscript:** *EQ-JEPA: A Physics-Guided, Statistically Unbiased World Model for End-to-End Seismic Tail Risk and Infrastructure Resilience Control*  
**Authors:** Kurt Walter Soncco Sinchi (UC Berkeley), Sreenath Vemula (The University of Tokyo), Filippo Gatti (Université Paris-Saclay, CentraleSupélec, ENS Paris-Saclay, CNRS, LMPS)  
**Repository & Active Branch:** `KurtSoncco/cvar-psha-bandit` (`kurt/jepa-beats-etas-h9`)

---

## 1. Executive Summary & Core Scientific Thesis

Operational earthquake risk and post-disaster infrastructure management span six distinct scientific disciplines that have historically operated in disconnected numerical silos:

1. **Statistical Seismology (`L0–L1`):** Space–time–magnitude point-process forecasting of background tectonic loading and multi-generation aftershock cascades (ETAS / CSEP).
2. **Engineering Seismology (`L2`):** Broadband ground-motion attenuation, cross-period spectral correlation, multi-site spatial correlation, and non-stationary accelerogram synthesis.
3. **Nonlinear Computational Mechanics (`L3`):** Cyclic plastic hinging, strength/stiffness deterioration, and $P\text{-}\Delta$ dynamic collapse under strong shaking.
4. **Rare-Event Monte Carlo & Risk Theory (`L4`):** Tail quantile $(\mathrm{VaR}_\alpha, \mathrm{CVaR}_\alpha)$ estimation at $\alpha = 0.99$ across epistemic logic trees and high-dimensional ground-motion fields.
5. **Bayesian Structural Health Monitoring & Stochastic Control (`L5`):** Tracking hidden structural damage from noisy visual walkdowns and ambient modal frequencies while allocating scarce emergency inspection, closure, and retrofit budgets.
6. **Agentic Decision Support (`Configurator & MCP Layer`):** Translating unstructured human field notes and stakeholder governance policies into actionable solver inputs and grounded engineering situation reports.

While modern deep world models (such as LeCun's Hierarchical Joint-Embedding Predictive Architecture, **H-JEPA**) and neural operators (**SeisGNO**, **OLM**) offer orders-of-magnitude speedups, **naively training a monolithic end-to-end neural world model fails catastrophically on life-safety seismic tail risk**:
- Action-conditioned world models let structural actions perturb top-level hazard latents, breaking physical exogeneity ($\partial \lambda_{\mathrm{eq}}/\partial a \equiv 0$).
- Heuristic horizon conditioning resets Omori decay clocks and omits secondary aftershock cascades, under-predicting multi-day and annual counts by $1.6\times$ to $4\times$.
- Even with a 100%-coverage split-conformal error indicator ($r = 0.831$), deterministically substituting finite-element solvers only on high-residual draws induces a **$-14.49\%$ downward selection bias** in $\mathrm{CVaR}_{0.99}$.
- High-dimensional isotropic self-supervised embeddings (`VICReg`/`SIGReg`) impose a severe small-sample Stein/Akaike overfitting tax when coupled naively into point-process spatial readouts, and uncalibrated particle filters leak hidden states or erase bimodal collapse tails.
- Ungated LLM or greedy proposal adaptation chases low apparent Monte Carlo variance into under-dispersed, heavy-tailed importance distributions ($\hat{k}_{\mathrm{PSIS}} = 0.807 > 0.70$, $0/4$ seeds passing `I5`), requiring an explicit Pareto PSIS/ESS diagnostic gatekeeper to refuse uncertified promotions.

### The Five Non-Negotiable Architectural Invariants (`I1–I5`) & Exact Gate/Test Accounting

**EQ-JEPA** resolves these failure modes by partitioning the world model into **six separately falsifiable layers (`L0–L5`)** governed by **five hard mathematical invariants (`I1–I5`)**:
- **29 Named Mathematical Verification Gates (`G01–G29`):** Formal acceptance criteria spanning `L0–L5` (tabulated in Supplementary Table S2).
- **122 Collected Automated `pytest` Cases (`101` Python test functions, `21` of which expand across `@pytest.mark.parametrize` inputs):**
  - **`17` Core Gate Tests:** `test_hjepa_g01_g05_and_ingestion.py` (`6`), `test_seisgno_and_mfis_gates.py` (`7`), `test_t1_1_and_t1_3_gates.py` (`4`).
  - **`89` Independent-Truth Audit Tests:** `test_audit_fixes.py` (`76` parametrized cases across OpenQuake, OpenSees, ArviZ, SciPy, and analytic closed forms) + `test_audit_fixes_phase2.py` (`13` cases, including `G26–G27`).
  - **`16` Post-Audit H9, Next-Gen Multi-Scale JEPA & Multi-Agent Tests:** `test_h9_decomposed_hawkes_jepa.py` (`4`) + `test_nextgen_jepa_tracks.py` (`5`) + `test_agentic_evolution_and_rollout.py` (`7`).
  - *(Why `29` gates and `122` tests overlap rather than summing to `151`: the `29` gates are mathematical criteria, not a separate test binary; several single `pytest` cases verify multiple `G01–G29` gates simultaneously alongside `scripts/run_seisgno_hjepa_verification.py`.)*

| Invariant | Name | Formal Mathematical Guarantee | Primary Verification Gates |
| :--- | :--- | :--- | :--- |
| **`I1`** | **Exogenous Hazard Separation** | Physical interventions, inspections, and semantic agent calls update only asset capacity $\theta_a$, belief $b_t(\theta_a)$, or frame graph $G$ — **never** seismicity intensity ($\|\Delta\Lambda_{\mathrm{L0}}\|_\infty \equiv 0.0$). | `G01–G05`, `G12`, `Agent-1` |
| **`I2`** | **Prospective Seismicity Coherence & Dispersion** | Exact interval additivity $\Lambda_t([0,\Delta_1]) + \Lambda_t([\Delta_1,\Delta_1+\Delta_2]) = \Lambda_t([0,\Delta_1+\Delta_2])$, Chapman–Kolmogorov Volterra tower consistency, Helmstetter dynamic completeness $M_c(t)$, and frozen-encoder OOF Negative-Binomial dispersion $r(z_t)$. | `G01–G05`, `G15`, `G24–G25` |
| **`I3`** | **Jointly Elicitable Tail Scoring** | Because $\mathrm{CVaR}_\alpha$ alone is not elicitable, all tail forecasts and proposal promotions are scored out-of-sample via the strictly proper **Fissler–Ziegel (2016)** joint loss $S_{\mathrm{FZ}}(v, c; Y)$ on $(\mathrm{VaR}_\alpha, \mathrm{CVaR}_\alpha)$. | `G10–G12`, `Agent-2` |
| **`I4`** | **Multi-Fidelity Oracle Unbiasedness** | Fast surrogates (`F0`, `F1`, `SeisGNO`) share exact elastic calibration with the OpenSees-verified `Fid-2` frame NLTHA oracle and enter risk estimation exclusively through unbiased two-phase Horvitz–Thompson control variates (`Tier-A + Tier-B MFIS`). | `G09`, `G16–G22` |
| **`I5`** | **Tail Weight Stability & Pareto Certification** | Defensive Radon–Nikodym / Cornuet DM-AMIS mixtures guarantee finite analytic weight ceilings $w_i/\bar{w} \le W_{\max}$, audited Vehtari–Zhang–Stephens PSIS $\hat{k}_{\mathrm{PSIS}} \le 0.50$, and effective sample size $\mathrm{ESS}/N \ge 0.15$. | `G08`, `G10–G11'`, `G22`, `Agent-2` |

---

## 2. Layer-by-Layer Mathematical Architecture (`L0–L5`)

```mermaid
flowchart LR
  subgraph Hazard["Action-Free Exogenous Hazard World Model (Left of Barrier I1)"]
    L0["L0: Hawkes-Volterra + 4-D VIB Innovation-JEPA\n(Tectonic Floor, Exact GR Mmax=7.20, OOF NB r=2.99)"]
    L1["L1: 40 Rotated Anisotropic Fault Lineaments\n(Exact Cond.-Normal Cell/Disc Quadrature, Zechar S-Test)"]
    L2["L2: OpenQuake BSSA14 + BJ08/JB09 Correlations\n(Dynamic D5-95 <= 60s, Exact Sa(T1), Defensive Girsanov)"]
    L0 --> L1 --> L2
  end

  subgraph Structural["Action-Conditioned Mechanics, Tail MFIS & Control (Right of Barrier I1)"]
    L3["L3: Causal Pole-Residue SeisGNO + OpenSees Frame Twin\n(Exact Elastic Gate, 2nd Law, Citardauq P-Delta, z0 Restart)"]
    L4["L4: 4-Level Cornuet DM-AMIS + 3-Tier HT MFIS\n(Zero-Leakage SNIS VaR, ArviZ PSIS, Fissler-Ziegel)"]
    L5["L5: Bayes-Consistent Liu-West / Tobit / OMA SHM MPC\n(Exact Martingale VoI, Hard CVaR Cap, MCKP DP, O(|E|) Danskin)"]
    AG["LeCun Configurator & Pareto-Gated Multi-Agent Layer\n(JEV clef:cloud System-1 + System-2, JEPA Critic, Gatekeeper)"]
    L3 --> L4 --> L5
    AG -. "Typed Clamped Priors, Caps & Pareto-Gated Proposals" .-> L4
    AG -. "Zero Direct Probability/CVaR Synthesis" .-> L5
  end

  L2 == "Exogeneity Barrier I1 (dLambda_L0 / da = 0)" ==> L3
```

### 2.1 `L0–L1`: Subcritical Hawkes–Volterra Seismicity & Decomposed VIB Innovation-JEPA

- **Why Undeclustered Sequences Are Essential:** Auditing California ComCat shows that classical declustering drops weekly count variance-to-mean dispersion from **$146.73$ to $1.019$** and lag-1 monthly autocorrelation to $-0.08$, erasing the short-term triggering signal. EQ-JEPA therefore operates directly on undeclustered sequences while separating short-term parent-localized triggering from regional background innovations.
- **Unified Subcritical Hawkes–ETAS Kernel & Exact Volterra Renewal (`T1-1`, `G24–G25`):**
  $$g(\tau; M) = K_{\mathrm{eff}}\,\kappa(M)\,\omega(\tau; c, p), \qquad \omega(\tau; c, p) = \frac{(p-1)c^{p-1}}{(\tau+c)^p}, \qquad K_{\mathrm{eff}} = \frac{n}{\bar{\kappa}(\alpha, \beta, M_{\max})}$$
  with $n = 0.95\,\sigma(\theta_n) \in (0, 0.95)$ and exact truncated Gutenberg–Richter productivity $\bar{\kappa}(\alpha, \beta, M_{\max})$ (identifying $\hat{M}_{\max} = 7.20$ on the M7.2 California catalogue). During training, `L0` evaluates the exact teacher-forced continuous-time log-likelihood with an uncapped 365-day / 1024-parent history buffer; at forecast issue time $t$, `L0` solves the linear Volterra renewal equation for all secondary and higher-order cascades inside $(t, t+\Delta]$:
  $$W(\tau) = 1 + \int_0^\tau W(\tau - u)\,n\,\omega(u; c, p)\,\mathrm{d}u, \qquad F_t(\Delta) = \mu_{\mathrm{bg}}\int_0^\Delta W(v)\,\mathrm{d}v + \sum_{t_j < t} K_{\mathrm{eff}}\kappa(M_j)\Psi(a_j, \Delta).$$
  Solved in `float64` on a 48-node log grid via analytic Omori-moment product integration (`< 0.2 ms`), $F_t(\Delta)$ converges to a 192-node reference within **$5.9 \times 10^{-4}$** (`G24`), obeys the Fundamental Theorem of Calculus to **$\le 4.8 \times 10^{-7}$**, amplifies triggered counts by $1.56\times$ (7 d) and $2.04\times$ (365 d) over first-generation Omori integration, and satisfies Chapman–Kolmogorov tower consistency across $N=600$ multi-generation Hawkes rollouts within **$0.26\%$ ($z = +0.32$, `G25`)**.
- **Spatial Fault Lineaments & CSEP Calibration (`L1`, `G01`, `G05`):** 40 rotated anisotropic 2D Gaussian fault lineaments are integrated over longitude/latitude cells and local 120 km site discs via exact conditional-normal 1D quadrature (within **$5 \times 10^{-5}$** of SciPy bivariate normal CDF, eliminating $0.0014\text{--}2.65\times$ coarse $3\times 3$ Gauss–Legendre errors), paired with forecast-derived Zechar (2010) Poisson S-test simulation and frozen-encoder out-of-fold Negative-Binomial dispersion $r(z_t)$ ($r_{\mathrm{med}} = 2.994$ on the unified 1981–2024 ComCat checkpoint `l0_hjepa_v5_unified.pt`, PIT KS $p = 0.3087$).

### 2.2 `L2`: OpenQuake-Verified BSSA14 Ground Motion, Spatial Correlations & Girsanov Tilting

- **OpenQuake Parity (`G06`):** Evaluates exact **Boore–Stewart–Seyhan–Atkinson (BSSA14)** NGA-West2 medians across 40 periods $T \in [0.04, 5.0]\,\mathrm{s}$, matching OpenQuake 3.25.1 within **$0.06\%$** across 40 strike-slip scenarios.
- **Spectral & Multi-Site Spatial Correlations (`G07`):** Factorizes intra-event spectral shape residuals via Ledoit–Wolf shrinkage to the $40 \times 40$ **Baker–Jayaram (2008)** correlation matrix ($\mathrm{RMSE} = 0.0484$) and couples multi-site portfolios through common between-event $\delta B$ plus period-dependent **Jayaram–Baker (2009)** spatial correlation (lifting 10-site portfolio $\mathrm{VaR}_{0.95}$ by $+6.0\%$ and $\mathrm{CVaR}_{0.95}$ by $+6.7\%$).
- **Broadband Non-Stationary Accelerograms & Bounded Girsanov Weights (`G08`, `G13–G14`):** Draws independent stochastic Fourier phases, scales record duration dynamically up to $60\,\mathrm{s}$ via Brune-scaling empirical duration $D_{5\text{--}95}(M, R_{\mathrm{hyp}}, V_{S30})$ ($3.06\,\mathrm{s}$ at M5.0 to $29.23\,\mathrm{s}$ at M7.5, $9.6\times$), matches target PSA via the 5%-damped oscillator transfer function $H_{\mathrm{PSA}}(\omega)$, anchors exactly to log-interpolated $S_a(T_1)$, and bounds Girsanov Radon–Nikodym likelihood ratios unconditionally by $1/\epsilon_{\mathrm{def}}$ (`2.87%` 3-moment error).

### 2.3 `L3`: OpenSees-Verified Frame Mechanics, Six Forward Amendments to `SeisGNO`, and Conformal Diagnostic Repair

- **OpenSees-Verified `Fid-2` NLTHA Twin (`G09`):** Explicit floor-translation and joint-rotation DOFs with rotational inertia, coupled two-end hinge return mapping (supporting both bilinear and **Ibarra–Medina–Krawinkler ModIMK** trilinear hardening/post-capping backbones), and Newmark average-acceleration Newton stepping with recursive halving. Matches an independent **OpenSees** twin across 10/10 intensity cells on collapse counts, **$1.2\%$ median peak story drift**, $\le 10^{-10} M_y$ joint equilibrium, and **$3 \times 10^{-14}$** energy balance.
- **Six Forward-Operator Amendments to `SeisGNO` (`G16–G19`, `G21`, `G26–G27`):**
  1. **Exact Elastic Limit (`G16`):** Non-negative mixed-partial GSM-PICNN dual potential $\Phi^*(Y; h)$ with hard yield gate $\gamma(t) \equiv 0$ inside the elastic surface guarantees $\dot{\kappa}^p \equiv \dot{\beta} \equiv 0$ (`float64` slope $1.000001$, $0.0$ elastic amplitude error).
  2. **Sign-Agnostic Discrete Second Law (`G17`):** Semi-implicit midpoint flow $D_e^k = Y^{*\top}(z^{k+1}-z^k)/\Delta\tau \ge 0$ guarantees non-negative dissipation across both cyclic hardening ($\alpha_{\mathrm{pv}} > 0$) and strength-degrading softening ($\alpha_{\mathrm{pv}} < 0$).
  3. **Collapse-Safe Citardauq $P\text{-}\Delta$ Energy Contraction (`G18`):** Includes geometric stiffness $K_G$ and solves quadratic velocity-increment energy projection via the Citardauq root $\alpha_k = 2c_k / (b_k + \sqrt{b_k^2 + 4a_k c_k})$, preventing division-by-zero near collapse ($\rho < 1$) and contracting 4–12-story energy gaps from **$30.7\text{--}48.7\%$ to $0.00\text{--}0.59\%$**.
  4. **Cluster Spectral Equivariance (`G19`):** Mass-orthogonal eigenspace projectors $P_C = \sum_{m\in C}\phi_m\phi_m^\top M$ (with 4-band raised-cosine partition of unity, `G21`) preserve $S_N \times \mathbb{Z}_2 \times SO(2)$ equivariance to **$7.45 \times 10^{-8}$**.
  5. **Strict Prefix Causality (`T1-2`, `G26`):** Removes whole-record excitation scalars from edge weights and replaces acausal FFT multipliers with BIBO-stable left-half-plane continuous-time pole–residue filters ($\operatorname{Re} p_k < 0$), certifying prefix causality to **$< 10^{-11}$**.
  6. **Nonzero Initial Plastic State $z_0$ & Exact Semigroup Restart (`T1-2`, `G27`):** Propagates $z_0 = (u_0, \dot{u}_0, \kappa^p_0, \beta_0)$ and initial mechanical energy $E_0$, matching unbroken vs. split mainshock–aftershock trajectories to **$< 10^{-9}$**.
- **Post-Hoc Diagnostic & Conformal Error-Certification Repair (`G20`):** Separate from the six forward-operator amendments above, replacing FFT differentiation with 4th-order central finite differences in the ground-truth-free physics-residual indicator $\eta$ eliminates $30\text{--}65\times$ Gibbs wraparound ringing ($r = +0.831$ on CPU benchmark; $r = +0.672$ with $93.75\%$ disjoint-graph conformal coverage on the 64-topology CUDA checkpoint `seisgno_v1_unified.pt`).

### 2.4 `L4`: Zero-Leakage DM-AMIS, ArviZ-Verified PSIS & Three-Tier Horvitz–Thompson MFIS

- **Why Conformal Fallback Alone Fails (`G22`):** Querying FEM deterministically only when $\eta_i > \eta^*$ (`Arm 1`) leaves unqueried surrogate bias in the tail and produces a **$-14.49\%$ CVaR selection bias**. EQ-JEPA pairs deterministic **Tier-A** routing ($p_i = 1$ for $\eta_i > \eta^*$, zero Horvitz–Thompson variance) with randomized **Tier-B** unbiasing ($\pi_i \in [\pi_0, \pi_{\max}]$ for $\eta_i \le \eta^*$):
  $$\widehat{\mathrm{CVaR}}_\alpha^{\mathrm{A+B}} = \hat{v} + \frac{1}{(1-\alpha)\sum_i w_i}\sum_i w_i \left[(\hat{Y}_i - \hat{v})^+ + \frac{\xi_i}{p_i}\Big((Y_i - \hat{v})^+ - (\hat{Y}_i - \hat{v})^+\Big)\right],$$
  reducing relative bias to **$-0.63\%$** ($O(1/n)$ SNIS consistency) with the lowest overall RMSE ($0.0286$), alongside deterministic **Tier-C** loss-space conformal bounds.
- **Zero-Leakage Adaptive IS & 11-Lever Attribution (`G10–G11'`):** Repairs Zhang–Stephens PSIS to match `arviz.psislw` within **$10^{-7}$**, enforces exact truncated-Gaussian proposals ($+95\text{--}207\% \to \le 1.2\%$ bias), adds Hesterberg defensive mixtures to CEM ($+37\text{--}41\% \to < 4\%$ bias), tracks $\widehat{\mathrm{VaR}}_\alpha$ strictly online via SNIS with zero oracle leakage ($8.32\times$ work-normalized VRF over crude MC on Ridgecrest 3-story MDOF, $w/\bar{w} = 10.68 \le W_{\max} = 331.66$, $\hat{k}_{\mathrm{MLE}} = -0.08 < 0.5$), and isolates the three physical mechanisms that dominate $\mathrm{CVaR}_{0.99}$: post-M6.4 aftershock triggering (**$+1308.8\%$**), degrading nonlinear MDOF hysteresis vs. linear elastic response (**$+199.7\%$**), and hidden pre-existing damage $D = 0.50$ (**$+103.5\%$**), mitigated by emergency closure (**$-64.5\%$**) and seismic retrofit (**$-79.4\%$**).

### 2.5 `L5`: Bayes-Consistent SHM Filtering, Exact Martingale VoI & Graph Retrofit Control

- **Bayes-Consistent Particle Filtering (`T1-3`, `G29`):** Propagates public exogenous ShakeMap spectra at *each particle's own* degraded periods $(T_{1,i}, T_{2,i})$ (zero true-state leak) through a 3-parameter Hill proxy calibrated to 3-story MDOF Park–Ang truth, assimilates visual walkdowns via exact **Tobit censoring** on $[0, 0.98]$, assimilates operational modal analysis (OMA) fundamental frequency shifts $f_1(D) = f_{1,0}\sqrt{\max(1 - 0.35D, 0.25)}$ at realistic $2\%$ environmental scatter ($\sigma_{\ln f} = 0.02 \implies \sigma_D \approx 0.114$), and applies logit-space **Liu–West (2001)** variance-preserving kernel shrinkage ($\delta_{\mathrm{LW}} = 0.96$). Across 200 20-step crises, 90% CI coverage rises from $0.820 \to \mathbf{0.880}$, damage CRPS drops by **$-38.2\%$** ($0.0296 \to 0.0183$), and $(\eta, \alpha_{\mathrm{pv}})$ particle diversity holds at **$1.000$** (vs. $0.483$ collapse).
- **Exact Bayes Martingale Preposterior VoI & Hard-Cap Control (`G12`, `G28`):** 21-node Gauss–Legendre + Tobit boundary quadrature with `resample=False` and value-keyed `SeedSequence` CRN satisfies the Bayesian martingale identity $|\mathbb{E}_o[\mathbb{E}_{b(o)}[\theta]] - \mathbb{E}_b[\theta]| \le \mathbf{3.8 \times 10^{-8}}$ (`G28`) at $100\times$ speedup; risk caps use lexicographic hard rejection (`0/16` violations) over exact Bernoulli collapse-loss mixtures (`< 0.25%` vs. 2M MC) with exact Rockafellar–Uryasev separable inspect-then-act policy optimization, multi-step Bellman MPC, Exact Multiple-Choice Knapsack Dynamic Programming (**MCKP DP**) for multi-site portfolios, and **$O(|E|)$** analytic Danskin / Rayleigh-quotient structural member retrofit sensitivities.

---

## 3. Deep-Dive Scientific Investigation of Hypothesis H9: Test-Set Chronology, Why Physics Carries ~97% of the Gain Over `ETASLite`, and What the Learned Latent Actually Adds

### 3.1 Transparent Chronology of 2019–2024 Test-Set Exposures (`Look #0 → Look #1 → Exploratory Look #2`)

To prevent any ambiguity about multiple looks at the 2019–2024 California test set, we document the exact chronological sequence of evaluations:

1. **`Look #0` (Blind Pre-Registered First Look — Failed, `audit/EXPLORATION.md`):** Our genuine blind first look at 2019–2024 evaluated the legacy pooled-intensity Two-Scale H-JEPA (`C1` at $w=0.20$; `E2b/C3` at validation-tuned $\lambda=0.95$). It **failed**: losing to fitted HKJ06 `ETASLite` at 1 day ($\Delta\mathrm{IG} = -1.141$), losing to its own constant-latent kernel at 1 day ($-0.199$ and $-0.047$), and failing a synthetic two-state hidden-regime positive control (`C2+`: $-0.087$; negative control `C2-`: $-0.186$).
2. **`Look #1` (Locked Post-Audit Redesign — Second Exposure of 2019–2024):** *After* observing `Look #0`'s failure, we diagnosed four structural mechanisms (`M1–M4` below), expanded USGS ComCat to 1981–2024, tuned strictly on synthetic `C2` + `2016–2018` validation without re-touching `2019–2024` during development, and ran one locked evaluation (`h9_decomposed_1984_s7_lam085_2019_2024.jsonl`). **`Look #1` is therefore locked, but it is a post-audit second exposure of `2019–2024`, not a blind first look.**
3. **`Look #2` (Exploratory Post-Hoc Tectonic Floor — Third Exposure of 2019–2024):** *After* inspecting `Look #1`'s per-window 7-day log-likelihoods and finding that window `w = 13` (pre-Ridgecrest onset) caused the $-0.0111$ pooled Poisson deficit, we tested an additive secular tectonic floor (`tectonic_floor_additive=True`, `h9_tectonic_floor_1984_s7_2019_2024.jsonl`). **`Look #2` is explicitly an exploratory post-hoc hypothesis test, not primary pre-registered evidence.** Truly blind prospective confirmation will require future post-2025 California seismicity or an untouched out-of-region CSEP catalogue.

### 3.2 Four Diagnosed Failure Modes (`M1–M4`) & Honest Credit Attribution (Physics Structure vs. Learned Latent)

Controlled ablations on synthetic `C2` and `2016–2018` validation isolated why `Look #0` failed:
1. **`M1` — Spatial Smearing of Parent-Localized Omori Triggering:** Summing $\Lambda_{\mathrm{bg}} + \Lambda_{\mathrm{trig}}$ into a scalar before multiplying by 24 regional Gaussians smeared 1-day triggered aftershocks across $\sim 35\,\mathrm{km}$ instead of each parent $i$'s exact HKJ06 isotropic power-law cell integral $F_i(c)$ ($d(M_i) = 0.5 + 6\times 10^{-5}10^{0.5 M_i} \approx 0.5\text{--}3\,\mathrm{km}$).
2. **`M2` — Statewide Spatial Blindness & 99.8% Target Overlap (`F27`):** Statewide monthly counts erased regional fault-zone coordinates while `future_long_history` overlapped `long_history` by $3{,}643/3{,}650$ days.
3. **`M3` — The $-0.0814$ `VICReg`/`SIGReg` Noise-Overfitting Tax:** Feeding 192 unit-variance dimensions $[z_{\mathrm{slow}}, z_{\mathrm{fast}}]$ into a 337-window head incurred a Stein/Akaike excess risk $-d_{\mathrm{eff}}/(2N_{\mathrm{train}}) \approx -0.0814\,\mathrm{nats/event}$ (`C2+ = +0.0023` vs. `C2- = -0.0814`).
4. **`M4` — Small-Sample BYOL EMA Target Stagnation:** Fixed $\tau_{\mathrm{base}} = 0.992$ over $K \approx 308$ steps left $\prod_{k=1}^{308}\tau_k \approx 0.54$ at random initialization.

**Honest Attribution of What Drives the `Look #1` Improvement:**
- **`~97%` of the gain over `ETASLite` comes from the physics-based point-process structure, NOT from the learned JEPA latent.** On `Look #1`, the full model beats `ETASLite` by **`+0.1462`** at 1 day and **`+0.2783`** at 7 days, **but `+0.1420` (97.1%) of the 1-day gain and `+0.2894` (100%) of the 7-day event-pooled gain are already achieved by our constant-latent Hawkes–Volterra + per-parent HKJ06 physics kernel `(c)`** trained on the 1984–2018 historical fault prior.
- **The learned 4-D VIB latent adds a modest 1-day refinement and trails `(c)` on 7-day event-pooled Poisson scoring.** Relative to its own physics kernel `(c)`, the learned latent adds **`+0.0042` nats/event** at 1 day (`95% CI [+0.0020, +0.0064]`, `7/8` seeds, `104/154` windows), while at 7 days its **event-pooled independent-Poisson score is negative (`-0.0111`, CI `[-0.0173, -0.0048]`; `-0.0086` in exploratory `Look #2`)**, even though per-window median differences are positive (`91/154 = 59.1%` windows in `Look #1`, $p=0.0058$; `112/154 = 72.7%` in post-hoc `Look #2`).

| Chronological Gate / 2019–2024 Forecast Metric (154 Windows, 8 Seeds) | `Look #0`: Blind Pre-Fix Audit (1st Look) | `Look #1`: Post-Audit Locked (2nd Look — Primary) | `Look #2`: Post-Hoc Tectonic Floor (3rd — Exploratory) |
| :--- | :---: | :---: | :---: |
| **Gate A `C2-`** (No Hidden Regime — Noise-Overfitting Check) | $-0.186$ (`[-0.234, -0.137]`) | $+0.0001$ (`[-0.0001, +0.0002]`) | $0.0000$ (`[-0.0000, +0.0000]`) |
| **Gate A `C2+`** (2-State 180-Day Hidden Regime, 5 seeds) | $-0.087$ (`[-0.151, -0.024]`) | **`+0.0619`** (`[+0.0555, +0.0684]`, 5/5) | $+0.0604$ (`[+0.0532, +0.0675]`, 5/5) |
| **Gate B `2016–2018` Validation** (`1 d` / `7 d` vs. Kernel `(c)`) | `—` / $+0.021$ | $+0.0122$ / $+0.0132$ | $+0.0128$ / $+0.0077$ |
| **`1 d` Test: Full `(a)` $-$ `ETASLite`** (*~97% from physics kernel `(c)`*) | $-1.141$ (`[-1.826, -0.570]`) | **`+0.1462`** (`[+0.0437, +0.2325]`) | $+0.1466$ (`[+0.0442, +0.2327]`) |
| **`1 d` Test: Learned Latent `(a)` $-$ Kernel `(c)`** (Paired $t_7$ 95% CI) | $-0.047$ (`[-0.068, -0.026]`) | **`+0.0042`** (`[+0.0020, +0.0064]`, 7/8) | $+0.0046$ (`[+0.0020, +0.0073]`, 7/8) |
| **`1 d` CSEP Wilcoxon `W-test` vs. Kernel `(c)`** | `—` | $104/154$ ($67.5\%$, $p=0.0011$) | $105/154$ ($68.2\%$, $p=8.5\times 10^{-4}$) |
| **`7 d` Test: Full `(a)` $-$ `ETASLite`** (*100% from physics kernel `(c)`*) | $+0.045$ (`[-1.086, +0.711]`) | **`+0.2783`** (`[+0.1223, +0.3525]`) | $+0.2808$ (`[+0.1251, +0.3556]`) |
| **`7 d` Event-Pooled Indep.-Poisson: Latent `(a)` $-$ Kernel `(c)`** | $+0.030$ (`[-0.026, +0.085]`) | **`-0.0111`** (`[-0.0173, -0.0048]`) | $-0.0086$ (`[-0.0109, -0.0063]`) |
| **`7 d` CSEP Wilcoxon `W-test` vs. Kernel `(c)`** (All 154 Windows) | `—` | $91/154$ ($59.1\%$, $p=0.0058$) | $112/154$ ($72.7\%$, $p = 1.06\times 10^{-8}$) |
| **`7 d` Excl. `w = 13`** (Other 153 Windows vs. Kernel `(c)`) | `—` | $+0.0024$ (`[+0.0001, +0.0047]`, 7/8) | $+0.0039$ (`[+0.0029, +0.0050]`, 8/8) |
| **`7 d` Equal-Window Proper Score** (All 154 Incl. `w = 13`) | `—` | $+0.0032$ (`[-0.0037, +0.0100]`, 7/8) | $+0.0084$ (`[+0.0056, +0.0113]`, 8/8) |
| **`7 d` Invariant-`I2` NB Cluster Score** ($r_{\mathrm{med}}=2.994$, All 154) | `—` | $+0.0021$ (`[-0.0002, +0.0044]`, 7/8) | $+0.0037$ (`[+0.0027, +0.0046]`, 8/8) |

### Why `w = 13` Explains 100% of the 7-Day Pooled Independent-Poisson Deficit (Law of Total Expectation)

Window `w = 13` (`2019-07-02 → 2019-07-09`, issued 58 hours before the unheralded July 4 M6.4 foreshock and July 5 M7.1 Ridgecrest mainshock during Searles Valley microseismic quiescence) contains **$N_{13} = 1{,}130$ of all $3{,}190$ events ($35.42\%$) in the entire 6-year 2019–2024 test catalogue**. By maximum-likelihood rate conservation on the training set,
$$\mu_{\mathrm{stat}}^{(c)} = \mu_{\mathrm{sec}}^{(a)} + \mathbb{E}_{\mathrm{train}}\!\big[\Delta\mu_{\mathrm{swarm}}(u_{\mathrm{reg}})\big] > \mu_{\mathrm{sec}}^{(a)}.$$
Consequently, during pre-mainshock quiescence ($\Delta\mu_{\mathrm{swarm}} \approx 0$), *any* calibrated time-varying forecast sits slightly below a separately fitted constant-rate baseline ($a/c = 0.9691$ in `Look #2`). An **independent-Poisson** 7-day marginal score multiplies $\ln(0.9691) \approx -0.0314$ linearly by $1{,}130$ correlated intra-window aftershocks ($-35.47\,\mathrm{nats} = -0.0111\,\mathrm{IG/ev}$ across the 6-year dataset), accounting for $>100\%$ of the $-0.0086$ pooled deficit even while `Look #2` wins **$112/154$ windows ($72.7\%$, $p = 1.06 \times 10^{-8}$)** and **8/8 seeds** under Invariant-`I2` Negative-Binomial cluster scoring (which weights correlated bursts logarithmically).

### 7.08-GPU-Hour NVIDIA A10 CUDA H9 JEPA Ablations (`JEPA-1..4`)

Executed at full production capacity (`dim_slow=64, dim_fast=128`, 28 epochs, 4 seeds, `1984–2015 → 2016–2018` validation so `2019–2024` remains untouched):

1. **`JEPA-1` (Pure Self-Supervised Representation Proof):** A **two-stage frozen pure-JEPA probe** ($\lambda = 1.0$, encoder trained strictly on self-supervised $\mathcal{L}_{\mathrm{JEPA}}$ with **zero** point-process likelihood gradients, then frozen for readout fitting) achieves the **#1 skill at both horizons** (`1 d`: **`+0.00275`** vs. `(c)`, **`66.1%`** windows, **`+0.08815`** vs. `ETASLite`; `7 d`: **`+0.00653`** vs. `(c)`, **`72.4%`** windows, **`+0.11501`** vs. `ETASLite`). Conversely, ablating $\mathcal{L}_{\mathrm{JEPA}}$ ($w_{\mathrm{JEPA}} = 0$, MLE-only) turns `1 d` skill negative (`-0.00266`) and drops window wins by **20.8 percentage points** (`62.2% → 41.4%`).
2. **`JEPA-2` (Monotone Stein/Akaike VIB Bottleneck Curve):** `1 d` kernel-relative skill decays strictly monotonically with bottleneck dimension $d_{\mathrm{reg}}$: **`1` (`+0.00643`, `69.4%`; `7 d` `84.5%` wins!)** $\to$ **`2` (`+0.00303`)** $\to$ **`4` (`+0.00026`)** $\to$ **`16` (`-0.00159`)** $\to$ **`48` (`-0.00375`)** $\to$ **`192-D` coupled `VICReg`/`SIGReg` (`-0.04700`)**.
3. **`JEPA-3` (Physical HKJ06 Decoder & Tectonic Floor):** Replacing per-parent HKJ06 + Volterra triggering with the legacy pooled 24-Gaussian head collapses skill to **`-0.33153`** (`1 d`) and **`-0.33206`** (`7 d`, `20.7%` windows) — proving a **`+0.332 nats/ev`** physical structural gain — while the additive secular tectonic floor adds **`+0.00317 nats/ev`** at `1 d` over two-sided `softmax` (`+0.00026` vs. `-0.00291`).
4. **`JEPA-4` (Multi-Decade Seismic-Cycle Scaling):** Expanding training history from `2006–2015` (10 yr, `7 d` raw LL `-4.2642`, `(a)-(c) = -0.0257`) to `1994–2015` (22 yr, `7 d` raw LL `-4.2047`, **`+0.0595 nats/ev`** raw gain, `+0.0766` at `1 d`) and `1984–2015` (32 yr) flips kernel-relative validation skill positive at **both** `1 d` (`+0.0003`) and `7 d` (`+0.0037`).

### 3.3 Next-Gen Multi-Scale Frozen-SSL `EQ-JEPA` & Cryptographically Sealed First-Look `Blind Gate C` (`commit 74296e2`)

To resolve both prior `2019–2024` test exposure and the `~97%` physics dominance of `Look #1`, we permanently retired `2019–2024` from selection and diagnosed why `L0` JEPA had been starved of signal on `1984–2015 → 2016–2018` validation:
1. **Sub-Threshold Microseismic & Spatial Starvation:** `28.3%` (`380 / 1,343`) of $M \ge 2.8$ earthquakes in `2016–2018` had *zero* prior 7-day $M \ge 2.8$ parents in their `24 km` CSEP cell yet occurred inside the `6.0%` of cells with active $2.0 \le M < 2.8$ microseismic swarms.
2. **Training-vs.-Forecast Objective Mismatch:** Teacher-forced Stage-2 training omitted the marginal Volterra cascade multiplier $\int_0^\Delta W(v)\,\mathrm{d}v \approx 1.45\Delta$ used by `grid_rates`, inflating 7-day predicted counts (`12.55` vs. `8.68`) and costing `~0.06–0.08 nats/ev`.

Keeping scored CSEP targets strictly at $M \ge 2.8$, we introduced (i) a translation-equivariant 2D convolutional spatial-field JEPA (`cell_enc`, $20 \times 22 \times 6$) over completeness-normalized $2.0 \le M < 2.8$ bursts and sub-threshold Omori potentials above the secular tectonic floor ($\mu_{\mathrm{bg},c} \ge \mu_{\mathrm{sec},c}$); (ii) a fast sequence vitality and quadrupole-strike JEPA (`seq_enc`, $d_{\mathrm{seq}}=4$) driving a cell-mass-conserving anisotropic + extended-corridor HKJ06 kernel; and (iii) a **2-stage pure self-supervised protocol (`lam = 1.0`, zero Stage-1 forecast labels)** with Stage-2 exact marginal Volterra `grid_rates` CSEP Poisson calibration (`marginal_csep_readout = True`, applied identically to `(a)` and `(c)`). Frozen checkpoints and SHA-256 digests (`docs/agentic_psha/PREREGISTRATION_BLIND_GATE_C.md`) were committed and pushed (`commit 74296e2`) *before* `experiments/blind_2026/` existed on disk, and **First-Look `Blind Gate C` was executed strictly once** (`3` seeds):

| Gate / Dataset & Split (`0` Prior Looks in `Blind Gate C`) | Horizon ($N_{\mathrm{ev}}$, Windows) | Learned Latent `(a) - (c)` [95% Block CI] | Full `(a) - ETASLite` [95% Block CI] | Latent Gain Share $\eta_{\mathrm{JEPA}}$ | CSEP `W-test` vs. `(c)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Gate A` `C2-`** (Stationary Negative Control) | `7 d` (`1,641`, `154`) | `+0.0001` (`[-0.0003, +0.0004]`) | `+0.2181` (`[+0.1257, +0.3144]`) | `0.0%` (noise-free) | `97/154` ($p = 0.0055$) |
| **`Gate A` `C3+`** (Multi-Scale Aniso., `63.4%` Bayes Oracle) | `7 d` (`1,935`, `154`) | **`+0.2382`** (**`[+0.1757, +0.3057]`**) | **`+0.2686`** (`[+0.2007, +0.3359]`) | **`88.7%`** (`3/3`) | `135/154` ($p = 5.7\times 10^{-21}$) |
| **`Gate B` Pre-2019 CA Val.** (`1984–2015 → 2016–2018`) | `1 d` (`390`, `302`) | **`+0.0935`** (**`[+0.0496, +0.1490]`**) | **`+0.2188`** (`[+0.0788, +0.3586]`) | **`42.7%`** (`3/3`) | `205/302` ($p = 3.7\times 10^{-7}$) |
| **`Gate B` Pre-2019 CA Val.** (`1984–2015 → 2016–2018`) | `7 d` (`1,310`, `151`) | **`+0.1139`** (**`[+0.0908, +0.1411]`**) | **`+0.1743`** (`[+0.1059, +0.2279]`) | **`65.4%`** (`3/3`) | `122/151` ($p = 2.4\times 10^{-16}$) |
| **`Blind Gate C`: Out-of-Region CSEP Italy** (`2018–2025` INGV) | `1 d` (`699`, `832`) | **`+0.1551`** (**`[+0.0783, +0.2500]`**) | **`+0.3632`** (`[+0.2697, +0.4690]`) | **`42.7%`** (`3/3`) | `526/832` (`63.2%`, $p = 9.8\times 10^{-9}$) |
| **`Blind Gate C`: Out-of-Region CSEP Italy** (`2018–2025` INGV) | `7 d` (`2,312`, `416`) | **`+0.1056`** (**`[+0.0700, +0.1465]`**) | **`+0.3673`** (`[+0.2995, +0.4347]`) | **`28.7%`** (`3/3`) | `281/416` (`67.5%`, $p = 1.1\times 10^{-14}$) |
| **`Blind Gate C`: Prospective CA** (`2024-04 → 2026-03` USGS) | `1 d` (`442`, `209`) | **`+0.0501`** (`[-0.0110, +0.1069]`) | **`+0.4753`** (`[+0.2617, +0.6404]`) | `10.5%` (`3/3`) | `133/209` (`63.6%`, $p = 2.1\times 10^{-4}$) |
| **`Blind Gate C`: Prospective CA** (`2024-04 → 2026-03` USGS) | `7 d` (`1,375`, `105`) | **`+0.0210`** (`[-0.0341, +0.0785]`) | **`+0.3912`** (`[+0.2912, +0.4850]`) | `5.4%` (`3/3`) | `74/105` (`70.5%`, $p = 2.5\times 10^{-4}$) |

---

## 4. Multi-Agent World-Model Interaction & Strict LeCun Configurator Boundary (`Agent-1..3`)

EQ-JEPA integrates semantic and evolutionary agents without ever allowing a language model or heuristic searcher to touch raw probabilities, Girsanov weights, ground-motion spectra, or $(\mathrm{VaR}_\alpha, \mathrm{CVaR}_\alpha)$ values.

```mermaid
sequenceDiagram
  participant Eng as Field Engineer / Stakeholder
  participant S1 as System-1 Clef Gate (/v1/systemone, 0 output tokens)
  participant S2 as System-2 Cloud Reasoner (/api/chat JSON Schema)
  participant Evo as GatedEvolutionaryAgent + JEPA Archive Critic
  participant Gate as ParetoCertificationGatekeeper (I3 + I5)
  participant Core as Certified PyTorch/NumPy Stack (L0-L5 & MCP Server)

  Eng->>S1: Unstructured walkdown memo / risk policy / telemetry
  alt Routine & consistent (p_accept >= 0.80, low noul_conflict)
    S1->>Core: Clamped DamagePrior [0, 0.90] / Caps (0 output tokens)
  else Multi-sensor conflict (noul_conflict = 0.94) or compound ESS+PSIS alarm
    S1->>S2: Escalate with structured conflict reason
    S2->>Core: Schema-extracted & range-clamped configuration
  end
  Core->>Evo: L4 PSIS k_hat & ESS/N diagnostic telemetry
  Evo->>Gate: Candidate proposal mutation (pre-ranked by LatentArchiveCriticJEPA)
  Gate->>Core: Promote ONLY if k_hat <= 0.50, ESS/N >= 0.15, no SE inflation, FZ gain > 0
  Core->>S1: Certified JSON risk & MCKP DP / 4-step Bellman MPC action
  S1->>Eng: JEV-as-a-Judge 100% numerically verified situation report
```

### How the Agents Interact Across Three Certified Loops (`Agent-1..3` Findings)

| Ablation Suite | Agent Interaction Tested | Measured Diagnostic / Safety Invariant | Quantitative Outcome |
| :--- | :--- | :--- | :--- |
| **`Agent-1a`** | Routine post-tremor memo via System-1 `ClefSystemOneClient` (`clef:cloud`) | `output_tokens = 0`, `escalated = False` (`0.03 ms`) | Clamped prior $\mu_D = 0.0568, \sigma_D = 0.083$; exact **`I1`** $\|\Delta\Lambda_{\mathrm{L0}}\|_\infty = 0.0$ (`94.999390` ev/7d) |
| **`Agent-1b`** | Conflicting post-M6.4 visual-vs-SHM memo (`noul_conflict = 0.94`, $p_{\mathrm{accept}}=0.06$) | Escalates automatically to System-2 reasoner | Reconciled wide-epistemic prior $\mu_D = 0.460, \sigma_D = 0.140$; exact **`I1`** $\|\Delta\Lambda_{\mathrm{L0}}\|_\infty = 0.0$ |
| **`Agent-1c`** | JEV-as-a-Judge numeric claim verifier & adversarial prompt injection | `100%` interval clamping + claim grounding | Fabricated `0.9999` CVaR claim rejected & deterministically re-grounded to certified JSON |
| **`Agent-2a`** | **Full 3-Role `GatedEvolutionaryAgent`** (`Inspector` + `JEPA Critic` + `ParetoGatekeeper`, 2 gens, $N=192$) | **`2/4` (`50%`) `I5` Certified**, $\hat{k}_{\mathrm{mean}} = 0.4506$, $\hat{k}_{\max} = 0.5409 > 0.50$, $\min\mathrm{ESS}/N = 0.1572$ | Certifies `2/4` seeds and flags the `2/4` uncertified seeds (`|CVaR_0.99|` err $0.092 \pm 0.029$, noisy 4-seed SE) |
| **`Agent-2b`** | Static unadapted proposal (`0` evolutionary generations, $N=192$) | `0/4` (`0%`) `I5` Certified, $\hat{k}_{\mathrm{mean}} = 0.6256$, $\hat{k}_{\max} = 0.8073$, $\min\mathrm{ESS}/N = 0.0959$ | `|CVaR_0.99|` err $0.113 \pm 0.045$ (overlapping 4-seed SE; heavy-tailed weights) |
| **`Agent-2c`** | **Ungated greedy agent** (`ParetoCertificationGatekeeper` removed, 2 gens, $N=192$) | `0/4` (`0%`) `I5` Certified, $\hat{k}_{\max} = 0.8073 > 0.70$, $\min\mathrm{ESS}/N = 0.0959 < 0.15$ | Promotes uncertified $\hat{k} = 0.807$ proposals (`|CVaR_0.99|` err $0.129 \pm 0.047$, overlapping SE) |
| **`Agent-3`** | Closed-loop `L0 → Configurator → VoI → 4-step Bellman MPC` vs. myopic `1-step` greedy | Exact **`I1`** (`0.0` hazard perturbation), 6 Ridgecrest crisis episodes | `H=4` Bellman commits **`6/6`** at step 0 to permanent `seismic_retrofit`; `H=1` defaults **`6/6`** to non-restorative `temporary_closure` |
| **`Track-3`** | **20-Seed Pretrained `LatentArchiveCriticJEPA` + $\mathcal{F}_0$-Causal `CrossLayerTailJEPA`** (4 CA sites vs. $N_{\mathrm{ref}}=4{,}000$ `Fid-2` IS ref.) | **`20/20` (`100%`) `I5` Certified**, median $\hat{k}_{\mathrm{PSIS}} = 0.1456 \le 0.50$, `91.55` `Fid-2` calls (`-11%` vs. UCB) | **`8.58×` variance-reduction efficiency** over matched-HF Crude MC (`CVaR_0.99` RMSE **`0.0860`** vs. `0.2520` MC and `0.0866` `no_jepa_ucb`) |

In addition, `src/cvar_psha/mcp_server.py` exposes the stack through **five certified Model Context Protocol (MCP) tools** (`get_certified_seismic_tail_risk`, `assimilate_inspection_and_compute_voi`, `optimize_portfolio_allocation_dp`, `propose_and_certify_jepa_mutation`, and `draft_grounded_engineering_sitrep`), allowing external AI assistants to orchestrate inspections and portfolio budgets while inheriting every hard mathematical guardrail above.

---

## 5. Complete Manuscript, Code & Artifact Map

### 5.1 `paper/` Directory Contents
- `paper/main.tex` & `paper/main.pdf` — Main *npj Natural Hazards* two-column manuscript (7 main figures `fig1`–`fig7`, 2 main tables `Table 1`–`Table 2`).
- `paper/supplementary.tex` & `paper/supplementary.pdf` — Single-column Supplementary Information (**Notes S1–S9**, **Supplementary Tables S1–S5**, **Supplementary Figures S1–S2**).
- `paper/COMPREHENSIVE_WORK_EXPLANATION.md` — This self-contained technical and conceptual guide.
- `paper/npj_nature.sty` & `paper/references.bib` — Nature Portfolio styling and curated 42-entry BibTeX bibliography.
- `paper/scripts/generate_paper_figures.py` — Reproducible generator for all 9 publication figures (`fig1`–`fig7`, `figS1`–`figS2` in vector `.pdf` and 300-DPI `.png`).

### 5.2 Core Source Modules & Reproducible Experiment Scripts
- **L0–L1 Decomposed Hawkes–Volterra & VIB Innovation-JEPA:** `src/cvar_psha/eq_jepa/model_hjepa.py`, `src/cvar_psha/eq_jepa/hawkes_volterra.py`, `src/cvar_psha/eq_jepa/catalog_1981.py`
- **L2 Ground Motion & Correlations:** `src/cvar_psha/eq_jepa/bssa14.py`, `src/cvar_psha/eq_jepa/latent_gm.py`
- **L3 Causal `SeisGNO` & OpenSees-Verified Frame NLTHA:** `src/cvar_psha/eq_jepa/seisgno.py`, `src/cvar_psha/structural.py`
- **L4 DM-AMIS, PSIS, Three-Tier MFIS & Fissler–Ziegel:** `src/cvar_psha/methods/seisgno_mfis.py`, `src/cvar_psha/diagnostics.py`, `src/cvar_psha/scoring.py`
- **L5 Bayes-Consistent SHM, Martingale VoI, Bellman MPC & Configurator Agents:** `src/cvar_psha/methods/hjepa_mpc.py`, `src/cvar_psha/methods/llm_configurator.py`, `src/cvar_psha/methods/evolutionary_agent.py`, `src/cvar_psha/mcp_server.py`
- **Pre-Registered H9 Forensics & CUDA Ablation Runners:** `audit/experiments/analyze.py`, `audit/experiments/forensic_ridgecrest_w13.py`, `scripts/run_jepa_and_agent_ablations.py`
- **Archived Certified Results & Checkpoints:**
  - `experiments/iter3/california_1981_2024_m2_catalog.csv` & `california_1981_2024_mc_audit.json`
  - `results/l0_l3/checkpoints/l0_hjepa_v5_unified.pt` (Unified 1981–2024 ComCat L0 CUDA checkpoint, `A5 err = 0.0`, OOF `r_med = 2.994`)
  - `results/l0_l3/checkpoints/seisgno_v1_unified.pt` & `results/agentic_psha/gpu_training_manifest.json` (Unified 32-epoch coarse-to-fine CUDA `SeisGNO` checkpoint on 64 OpenSees-verified 3–8S frames + 18 calibration frames: train `rrmse = 0.4558`, disjoint conformal coverage `93.75%`, zero-shot 10S `rrmse = 37.1%` / `0.00%` energy gap, zero-shot 12S `rrmse = 27.1%` / `0.01%` energy gap)
  - `audit/experiments/results/h9_decomposed_1984_s7_lam085_2019_2024.jsonl` (Untouched Locked `Look #1`)
  - `audit/experiments/results/h9_tectonic_floor_1984_s7_2019_2024.jsonl` (Tectonic-Floor `Look #2`)
  - `audit/experiments/results/forensic_ridgecrest_w13_summary.json`
  - `audit/experiments/results/jepa_and_agent_ablations.json`
  - `docs/agentic_psha/PREREGISTRATION_BLIND_GATE_C.md` & `experiments/blind_2026/manifest_sha256.json`
  - `audit/experiments/results/nextgen_gate_a_oracle_summary.json`, `nextgen_gate_b_validation_summary.json`, `nextgen_blind_gate_c_first_look.json`
  - `results/agentic_psha/nextgen_track3_l4_benchmark.json`

### 5.3 Reproducing Figures, PDFs & Verification Suites
```bash
# 1. Run automated verification & audit regression suites
PYTHONPATH=src pytest -q tests/test_h9_decomposed_hawkes_jepa.py tests/test_audit_fixes_phase2.py tests/test_agentic_evolution_and_rollout.py

# 2. Reproduce Path A & Path B proper-scoring forensic summary
PYTHONPATH=src python audit/experiments/forensic_ridgecrest_w13.py

# 3. Regenerate all 9 vector PDF + 300-DPI PNG figures and compile manuscript PDFs
cd paper
make figs
make main
make supp
```
