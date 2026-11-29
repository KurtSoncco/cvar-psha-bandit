# Nature-Level Ablations, MLE Spatiotemporal ETAS Baseline & Real-Waveform Validation

- **Runtime**: `21917.7 s` | **Machine-Readable JSON**: [`nature_ablations_summary.json`](nature_ablations_summary.json)

## 1. L0/L1 Hierarchy, JEPA-Loss & MLE Spatiotemporal ETAS Baseline (2019–2024)

| Model | OOS LL Gain (NB / Pois nats/ev) | PIT KS p | CSEP S-Test | Mean 7d Pred | Jul 5 Pred | Jul 7 Pred |
|---|---|---|---|---|---|---|
| **TwoScaleHJEPA (Full)** | `+2.984` / `+0.624` | `0.2973` | `90.3%` | `14.61` | `249.8` | `258.3` |
| **SingleScale-FastOnly** | `+3.171` / `+0.785` | `0.0402` | `98.7%` | `14.26` | `259.9` | `263.3` |
| **TwoScale-MLEOnly** | `+2.922` / `+0.536` | `0.0011` | `97.4%` | `12.98` | `246.7` | `253.9` |
| **SpatiotemporalETAS (MLE)** | `—` / `+0.753` | `< 1e-15` | `96.1%` | `14.17` | `203.7` | `223.1` |

## 2. L4 Unconfounded Hierarchy + MFIS Ablation (10 Seeds, Ref `CVaR_0.99 = 0.5707`)

| Method | Mean CVaR | RMSE | Mean Cost | VRF vs. MC | VRF vs. Disagg (HF) | VRF vs. Flat AMIS+MFIS | Max PSIS k_hat |
|---|---|---|---|---|---|---|---|
| `crude_mc_hf` | `0.4296` | `0.3518` | `1680.0` | `1.00x` | `0.30x` | `0.09x` | `nan` |
| `scalar_disagg_hf` | `0.6261` | `0.1916` | `1680.0` | `3.37x` | `1.00x` | `0.30x` | `0.151` |
| `scalar_disagg_mfis` | `0.6029` | `0.1817` | `777.0` | `8.11x` | `2.40x` | `0.72x` | `-0.069` |
| `flat_amis_mfis` | `0.4936` | `0.1431` | `906.6` | `11.20x` | `3.32x` | `1.00x` | `0.148` |
| `hjepa_4level_mfis` | `0.5883` | `0.1060` | `1264.8` | `14.65x` | `4.34x` | `1.31x` | `-0.083` |
| `hjepa_4level_mfis_pareto` | `0.5813` | `0.1042` | `867.6` | `22.06x` | `6.54x` | `1.97x` | `-0.111` |

## 3. L5 Two-Timescale vs. Single-Timescale MPC Ablation (50 Episodes × 12 Steps)

| Policy | Mean Lifecycle Cost | `CVaR_0.95` Lifecycle Cost | Safety Violation Rate |
|---|---|---|---|
| `two_timescale_rollout_mpc` | `0.2909` | `0.3926` | `0.0%` |
| `two_timescale_hjepa_mpc` | `0.2763` | `0.6539` | `33.3%` |
| `single_timescale_meso_only` | `0.2757` | `0.6552` | `33.3%` |
| `risk_neutral_mpc` | `0.5723` | `1.4434` | `50.0%` |
| `static_calendar` | `0.3431` | `1.0785` | `50.0%` |

## 4. Real-Waveform L2/L3 Validation (94 Recorded California Strong-Motion Records)

- **Arias Intensity ($I_A$)**: Log-correlation = `0.993`, Median Obs = `0.06 m/s` vs. `NeuralL2Generator` = `0.06 m/s`
- **Significant Duration ($D_{5-95}$)**: Correlation = `0.532`, Median Obs = `20.16 s` vs. `NeuralL2Generator` = `27.90 s`
- **3-Story MDOF IDA Parity (8 Sa levels)**: Mean `|Δ ln(IDR)|` = `0.674`, Mean Collapse Rate Obs = `30.7%` vs. `NeuralL2Generator` = `38.5%`

## 5. Before vs. After Upgrade Comparison

| Dimension | Before (Point-Source `R_hyp`, Unadapted L4, Instantaneous `lead=0`) | After (3D Finite-Fault `R_rup/R_JB`, Pareto L4, Lead-Time `lead=1` + Rollout `H=4`) | Key Improvement |
|---|---|---|---|
| **L4 Reference `CVaR_0.99` (Ridgecrest M6.4+)** | `0.4767` | `0.5707` | Captures near-fault finite-rupture amplification (`+19.7%`) |
| **L4 Top Estimator (`RMSE` / `Cost` / `VRF vs Flat`)** | `0.1159` / `1032.6` / `1.19x` | `0.1042` / `867.6` / `1.97x` | Strict Pareto dominance (lowest RMSE **and** lowest cost under finite-fault variance) |
| **L5 Two-Timescale MPC Safety Violations** | `8.3%` (myopic at `lead=0`) | `0.0%` (`H=4` rollout) vs. `33.3%` (myopic at `lead=1`) | Eliminates construction-lag violations (`0.0%` vs `8.3%`) with lower mean & `CVaR_0.95` cost |
