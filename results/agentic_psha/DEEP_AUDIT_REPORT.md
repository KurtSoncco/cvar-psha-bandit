# Comprehensive Statistical, Physical & CVaR Layer Audit (L0 → L5)

- **Gates Passed**: **12 / 12** (`all_gates_passed = True`)
- **Machine-Readable JSON**: [`deep_audit_summary.json`](deep_audit_summary.json)
- **Saved Arrays**: [`deep_audit_arrays.npz`](deep_audit_arrays.npz)

## 1. Master 12-Gate Verification Ledger

| Gate | Layer | Verification Check | Measured | Criterion | Verdict |
|---|---|---|---|---|---|
| **G01** | `L0` | Endogenous NB r(z_t) PIT Calibration (KS p >= 0.05) | `0.3087` | `>= 0.05` | **PASS** |
| **G02** | `L0` | H9 Prospective Skill vs. Excitation (> 0 nats/ev) | `2.9888` | `> 0.00` | **PASS** |
| **G03** | `L0` | Backbone Anti-Collapse Participation Ratio (>= 8.0) | `17.3214` | `>= 8.0` | **PASS** |
| **G04** | `L0` | M13 Kostrov Moment-Rate Budget Ratio ([0.4, 2.0]) | `0.6303` | `in [0.4, 2.0]` | **PASS** |
| **G05** | `L1` | H10 Anisotropic Gain & Clustered ETAS S-test (>= 80%) | `0.9156` | `>= 0.80 & gain > 0` | **PASS** |
| **G06** | `L2` | Standardized GM Residual Normality & Unit SD | `0.0183` | `|sd - 1| < 0.04` | **PASS** |
| **G07** | `L2` | Baker-Jayaram (2008) Cross-Period Correlation RMSE | `0.0418` | `< 0.08` | **PASS** |
| **G08** | `L2` | Gate P2 Joint (eps, z_gm) Girsanov Unbiasedness | `0.0344` | `< 0.05` | **PASS** |
| **G09** | `L3` | Gate C5 Band Selectivity & Gate C6 Elastic Slope | `1.0014` | `|slope - 1| < 0.02` | **PASS** |
| **G10** | `L4` | Gate P3 4-Level H-JEPA MFIS Efficiency vs. MC & Disagg | `22.0614` | `>= 2.5x MC & >= 1.25x Disagg` | **PASS** |
| **G11** | `L4` | Invariant I5 Pareto-Smoothed Weight Stability (k_hat < 0.5) | `-0.1106` | `max_seed < 0.50` | **PASS** |
| **G12** | `L5` | Gate P4 Positive Inspection VoI & Lifecycle Tail Safety | `0.0000` | `VoI > 0 & Viol < RN,Cal & Tail < RN,Cal` | **PASS** |

## 2. Undeclustered L0/L1 Frontier Closures (G01 & G05)

- **Endogenous State-Dependent Dispersion `r(z_t) = softplus(W_r z_t)` (G01)**: Replaces scalar `r = 3.56` (`KS p = 0.4027`) with pre-2019 out-of-fold calibrated state-dependent dispersion (`r_quiet_med = 2.55` vs. `r_active_med = 2.00`, range `[1.51, 3.07]`), achieving prospective 2019–2024 **PIT KS `p = 0.3087`** (`>= 0.05`).
- **Clustered Hawkes/ETAS CSEP S-Test Null (G05)**: Upgrades conditionally i.i.d. multinomial draws (`58.4%` pass rate) to daughter-swarm rollouts calibrated strictly on 2006–2018 declustered immigrant rate (`lambda_imm = 4.10 / 7d`), achieving **`91.6%` pass rate** (`>= 80%`) while preserving **`+0.083 nats/ev`** anisotropic spatial gain over the isotropic ablation.

## 3. Layer-by-Layer CVaR_0.99 Attribution (12 Controlled Levers)

| Layer | Physical / Agentic Lever | Baseline `CVaR_0.99` | Perturbed `CVaR_0.99` | Relative Effect |
|---|---|---|---|---|
| `L0 (Rate)` | Post-M6.4 Triggered Sequence vs. Quiet Background (7d Window) | `0.0234` | `0.3335` | **`+1324.1%`** |
| `L0 (Mag)` | Open Top Magnitude Bin (Mmax=8.45) vs. Truncated GR | `0.4379` | `0.4572` | **`+4.4%`** |
| `L1 (Depth)` | Surface Distance R_epi (z=0) vs. Hypocentral R_hyp | `0.4379` | `0.5018` | **`+14.6%`** |
| `L1 (Space)` | Diffuse Isotropic Kernel vs. Anisotropic Fault Lineament | `0.4379` | `0.3316` | **`-24.3%`** |
| `L1/L2 (Fault)` | 3D Finite-Fault R_rup/R_JB vs. Point-Source R_hyp | `0.4379` | `0.8537` | **`+95.0%`** |
| `L2 (Sigma)` | Physics-Only Half Sigma (0.33) vs. Full Ergodic Sigma (0.66) | `0.4379` | `0.1950` | **`-55.5%`** |
| `L2 (z_gm)` | Frozen Median Shape (z_gm=0) vs. Full Waveform Latent z_gm | `0.4379` | `0.3040` | **`-30.6%`** |
| `L2 (Spatial)` | Correlated 10-Site Field (rho0=0.49, 96 km) vs. Independent | `0.0236` | `0.0244` | **`+3.2%`** |
| `L3 (Hyst)` | Linear Elastic Oscillator vs. Degrading 3-Story MDOF | `0.0041` | `0.4379` | **`+10470.1%`** |
| `L3 (Damage)` | Hidden Prior Damage (D=0.50) vs. Pristine Asset (D=0.00) | `0.2606` | `0.6088` | **`+133.6%`** |
| `L5 (Close)` | Evacuated Closure Action vs. Unmitigated noop | `0.4379` | `0.1613` | **`-63.2%`** |
| `L5 (Retrofit)` | Seismic Retrofit Action vs. Unmitigated noop | `0.4379` | `0.0527` | **`-88.0%`** |

## 4. Individual Diagnostic Figures (`results/agentic_psha/figures/`)

1. `fig1_L0_poissonian_and_mark_distributions.png` — Raw vs. declustered overdispersion, PIT uniformity (Stationary Poisson vs. Conditional Poisson vs. Conditional NB), truncated GR magnitude CCDF, and hypocentral depth PDF.
2. `fig2_L1_spatial_anisotropy_and_csep_diagnostics.png` — 40-segment rotated fault lineaments + smoothed seismicity floor, H9/H10 prospective log-likelihood gains, and official CSEP S-test quantile ECDF.
3. `fig3_L2_ground_motion_statistical_audit.png` — Distance/magnitude attenuation curves, standardized residual Q–Q normality & unit-dispersion ratio, and empirical vs. Baker–Jayaram (2008) 40×40 correlation matrix.
4. `fig4_L2_synthesized_waveforms_and_spectra.png` — Non-stationary acceleration waveforms `a_g(t)`, target vs. realized 5%-damped SDOF response spectra, and `z_gm` spectral-shape modes.
5. `fig5_L3_hysteresis_multifidelity_and_loss_atom.png` — Cyclic force-displacement loops (elastic vs. hardening vs. degrading dynamic instability), held-out LF-vs-HF MDOF parity, and loss CCDF with discrete collapse atom.
6. `fig6_CVaR_effects_across_all_levels.png` — 11-lever tornado attribution chart + extreme-tail loss exceedance curves across L0–L5.
7. `fig7_L4_cvar_estimators_and_fissler_ziegel.png` — 10-seed `CVaR_0.99` convergence vs. MDOF truth, PSIS `k_hat` stability, and 2D Fissler–Ziegel proper score contour map.
8. `fig8_L5_agentic_pomdp_ridgecrest_and_gates.png` — SHM inspection Value of Information (VoI) curve, 10-site DDMAC Ridgecrest allocation, and Master 12-Gate Scoreboard.
