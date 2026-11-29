# Master Before vs. After Upgrade Comparison (L0 → L5)

This report compares the complete `eqjepa` / `cvar_psha` stack **Before** (point-source $R_{\text{hyp}}$, 2-component spatial correlation, unadapted L4 MFIS, instantaneous `lead=0` 1-step myopic MPC) vs. **After** (analytical 3D finite-fault $R_{\text{rup}}, R_{JB}, R_x, Z_{\text{TOR}}$, 3-component Al Atik + Jayaram–Baker + site-$V_{S30}$ spatial correlation, STAI $M_c(t)$ + symmetric ETAS audit, 3-role Pareto-certified L4 MFIS with 2-fold cross-fitted $\hat{\beta}^*$, and 1-step construction lead-time $H=4$ rollout POMDP-MPC).

- **Pre-Upgrade Snapshots**: [`nature_ablations_summary_before.json`](nature_ablations_summary_before.json) | [`deep_audit_summary_before.json`](deep_audit_summary_before.json)
- **Post-Upgrade Summaries**: [`nature_ablations_summary.json`](nature_ablations_summary.json) | [`deep_audit_summary.json`](deep_audit_summary.json) | [`evolution_benchmark_summary.json`](evolution_benchmark_summary.json)
- **Visual Scorecards**: [`figures/fig18_master_before_after_comparison.png`](figures/fig18_master_before_after_comparison.png) | [`figures/fig14_before_after_scorecard.png`](figures/fig14_before_after_scorecard.png)

---

## 1. L0–L2 Seismological Distance, Spatial Residual & Waveform Physics

| Critique / Physical Metric | Before Upgrade | After Upgrade | Quantitative Impact |
|---|---|---|---|
| **Station `CI.CCC` (2019 M7.1 Ridgecrest, Obs `0.506 g`)** | Point-source $R_{\text{hyp}} = 35.39\text{ km} \rightarrow$ **`0.0901 g`** (`-82.2%` error) | 3D SE Finite-Fault $R_{JB} = R_{\text{rup}} = 1.01\text{ km} \rightarrow$ **`0.6145 g`** | **`6.82x` amplification**, reconciling recorded `0.506 g` within $0.19\,\sigma_{\ln}$ |
| **Ridgecrest 7-Day Window `CVaR_0.99` (Fixed Scenarios)** | Point-source $R_{\text{hyp}}$: **`0.4788`** | Full 3D $R_{\text{rup}} + R_{JB} + Z_{\text{TOR}} + R_x$: **`0.7606`** | **`+58.9%`** previously hidden near-fault tail risk captured |
| **Deep-Audit Lever #5 (`L1/L2 Fault` CRN Waterfall)** | Not modeled (`0.0%`, point-source only) | `0.4379 -> 0.8537` | **`+95.0%`** conditional MDOF `CVaR_0.99` shift |
| **10-Site Portfolio Spatial Correlation (`CVaR_0.99`)** | 2-comp fixed 96 km: **`0.0955`** (indep `0.0741`) | 3-comp Al Atik + JB2009 $T$-dep + site-$V_{S30}$ + FF: **`0.2059`** | **`+177.9%`** vs. independent (`+115.6%` vs. 2-comp) |
| **STAI Completeness $M_c(t)$ & Symmetric ETAS Audit** | Unchecked fixed $M_c=2.80$; unrescaled ETAS Poisson comparison | Dynamic $M_c(t)$ audited (`2.80 -> 3.77 -> 2.80` in `21h`); symmetric OOS rate calibration | `TwoScaleHJEPA` beats `SpatiotemporalETAS` by **`+0.0552 nats/ev`** even after exact count parity |
| **Real-Waveform Median $I_A$ / $D_{5-95}$ (94 CA Records)** | `0.0129 m/s` / `4.61 s` (Obs `0.0611` / `20.16 s`) | **`0.0563 m/s`** / **`27.90 s`** | Median Arias error cut from **`78.8%` to `7.8%`**; duration nearly **`3x` closer** |

---

## 2. L4 Hierarchical Multi-Fidelity Importance Sampling (MFIS) — Before vs. After

Enabling 3D finite-fault geometry (`use_finite_fault=True`) raises the true Ridgecrest reference `CVaR_0.99` from **`0.4767`** (point-source) to **`0.5707`** and introduces random along-strike nucleation (`u_nuc`) variance. Under finite-fault physics, untuned 4-level H-JEPA already beats Flat AMIS (`Work×MSE = 14.20`, `1.31x` vs. Flat AMIS), while our canonical Pareto-evolved operator (`gen1_ht_weight_aware_crossfit`: `fault_focus=0.88`, `weight_aware_hf_gate=True`, 2-fold `crossfit_cv_beta=True`, `k_tilt=2`, `ridge_zgm=1.80`) achieves **strict Pareto dominance** over every baseline:

| Estimator Regime | Ref `CVaR_0.99` | Mean `CVaR` | `RMSE` | Mean Cost | `Work × MSE` | VRF vs. Crude MC | VRF vs. Disagg (HF) | VRF vs. Flat AMIS | Max PSIS `k_hat` |
|---|---|---|---|---|---|---|---|---|---|
| **Before**: `hjepa_4level_mfis` (Point-Source $R_{\text{hyp}}$) | `0.4767` | `0.4957` | `0.1159` | `1032.6` | `13.87` | `5.34x` | `2.89x` | `1.19x` | `0.254` |
| **After (Baseline)**: `flat_amis_mfis` (3D Finite-Fault) | `0.5707` | `0.4936` | `0.1431` | `906.6` | `18.57` | `11.20x` | `3.32x` | `1.00x` | `0.148` |
| **After (Unadapted)**: `hjepa_4level_mfis` (3D Finite-Fault) | `0.5707` | `0.5883` | `0.1060` | `1264.8` | `14.20` | `14.65x` | `4.34x` | `1.31x` | `-0.083` |
| **After (Ours)**: `hjepa_4level_mfis_pareto` (3D Finite-Fault) | `0.5707` | **`0.5813`** | **`0.1042`** | **`867.6`** | **`9.43`** | **`22.06x`** | **`6.54x`** | **`1.97x`** | **`-0.111`** |

---

## 3. L5 Two-Timescale POMDP-MPC Lifecycle Control — Before vs. After

Previously (`retrofit_lead_steps = 0`), capital seismic retrofits took effect instantaneously in the same step they were ordered, collapsing `two_timescale_hjepa_mpc` and `single_timescale_meso_only` onto identical costs (`0.2536`) with `8.3%` safety violations. Modeling realistic 1-step construction mobilization lag (`retrofit_lead_steps = 1`) and equipping L5 with multi-step belief-hazard rollout (`H = 4`) cleanly separates foresighted planning from myopic control:

| Policy & Environment Regime | Mean Lifecycle Cost | `CVaR_0.95` Lifecycle Cost | Safety Violation Rate | Key Takeaway |
|---|---|---|---|---|
| **Before (`lead=0`)**: `two_timescale_hjepa_mpc` (Myopic `H=1`) | `0.2536` | `0.3597` | `8.3%` | Degenerate with `single_timescale_meso_only` (`0.2536`, `8.3%` viol) |
| **After (`lead=1`)**: `two_timescale_rollout_mpc` (**`H=4`, Ours**) | **`0.2909`** | **`0.3926`** | **`0.0%`** | **Zero safety violations**; initiates retrofit on foreshock ramp + bridges lag with temporary closure |
| **After (`lead=1`)**: `two_timescale_hjepa_mpc` (Myopic `H=1`) | `0.2763` | `0.6539` | `33.3%` | Cannot anticipate mainshock across construction lag (`33.3%` violations) |
| **After (`lead=1`)**: `single_timescale_meso_only` (`H=1`, no macro cap) | `0.2757` | `0.6552` | `33.3%` | `+66.9%` higher `CVaR_0.95` tail cost + `33.3%` violations |
| **After (`lead=1`)**: `risk_neutral_mpc` | `0.5723` | `1.4434` | `50.0%` | Severe unmitigated mainshock tail damage |
| **After (`lead=1`)**: `static_calendar` | `0.3431` | `1.0785` | `50.0%` | Blind to triggered foreshock-mainshock clustering |

---

## 4. Master 12-Gate Verification Ledger (`G01`–`G12`): Before vs. After

| Gate | Layer | Verification Check | Before Value | After Value | Threshold | Verdict |
|---|---|---|---|---|---|---|
| **G01** | `L0` | Endogenous NB r(z_t) PIT Calibration (KS p >= 0.05) | `0.3087` | **`0.3087`** | `>= 0.05` | **PASS** |
| **G02** | `L0` | H9 Prospective Skill vs. Excitation (> 0 nats/ev) | `2.9888` | **`2.9888`** | `> 0.00` | **PASS** |
| **G03** | `L0` | Backbone Anti-Collapse Participation Ratio (>= 8.0) | `17.3214` | **`17.3214`** | `>= 8.0` | **PASS** |
| **G04** | `L0` | M13 Kostrov Moment-Rate Budget Ratio ([0.4, 2.0]) | `0.6303` | **`0.6303`** | `in [0.4, 2.0]` | **PASS** |
| **G05** | `L1` | H10 Anisotropic Gain & Clustered ETAS S-test (>= 80%) | `0.9156` | **`0.9156`** | `>= 0.80 & gain > 0` | **PASS** |
| **G06** | `L2` | Standardized GM Residual Normality & Unit SD | `0.0246` | **`0.0183`** | `|sd - 1| < 0.04` | **PASS** |
| **G07** | `L2` | Baker-Jayaram (2008) Cross-Period Correlation RMSE | `0.0515` | **`0.0418`** | `< 0.08` | **PASS** |
| **G08** | `L2` | Gate P2 Joint (eps, z_gm) Girsanov Unbiasedness | `0.0287` | **`0.0344`** | `< 0.05` | **PASS** |
| **G09** | `L3` | Gate C5 Band Selectivity & Gate C6 Elastic Slope | `1.0014` | **`1.0014`** | `|slope - 1| < 0.02` | **PASS** |
| **G10** | `L4` | Gate P3 4-Level H-JEPA MFIS Efficiency vs. MC & Disagg | `5.3408` | **`22.0614`** | `>= 2.5x MC & >= 1.25x Disagg` | **PASS** |
| **G11** | `L4` | Invariant I5 Pareto-Smoothed Weight Stability (k_hat < 0.5) | `0.2544` | **`-0.1106`** | `max_seed < 0.50` | **PASS** |
| **G12** | `L5` | Gate P4 Positive Inspection VoI & Lifecycle Tail Safety | `0.0833` | **`0.0000`** | `VoI > 0 & Viol < RN,Cal & Tail < RN,Cal` | **PASS** |
