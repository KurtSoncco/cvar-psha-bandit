# California Finite-Fault Distance Audit, 3-Role Pareto Evolution & Lead-Time Rollout Report

- **Runtime**: `303.6 s` | **All 7 California Gates Passed**: `True`
- **Machine-Readable Summary**: [`evolution_benchmark_summary.json`](evolution_benchmark_summary.json)

## 0. Finite-Fault Distance (`R_rup` / `R_JB` / `R_hyp`) & Nature Critique Audit

- **M7.1 Ridgecrest `CI.CCC` Station Case Study**: Obs PGA = `0.506 g` at `R_hyp = 35.39 km` (`R_epi = 34.47 km`), reconciled by SE finite-fault `R_JB = 1.01 km`, `R_rup = 1.01 km` -> median PGA jumps from `0.0901 g` (point) to `0.6145 g` (`6.82x`).
- **Symmetric Rate-Calibrated Baseline Check**: `TwoScaleHJEPA` (`×3.0321`) vs. `SpatiotemporalETAS` (`×4.2619`) -> `+0.0552 nats/ev`.

| Distance Formulation (`2019-07-07` Ridgecrest) | Conditional Event `CVaR_0.99` | 7-Day Window `CVaR_0.99` | Expected M5+ Events |
|---|---|---|---|
| `R_epi_surface_z0` | `0.6691` | `0.5223` | `0.641` |
| `R_hyp_point_source` | `0.6264` | `0.4788` | `0.641` |
| `R_JB_finite_fault` | `0.9088` | `0.7503` | `0.641` |
| `R_rup_JB_Ztor_Rx_full` | `0.9203` | `0.7606` | `0.641` |
| `R_rup_full_with_radius_buffer` | `0.7980` | `0.6560` | `0.727` |

## 1. California L4 Ridgecrest (`2019-07-05`, Finite-Fault) 3-Role Pareto Evolution (10 OOS Seeds)

Promoted operator: `gen1_ht_weight_aware_crossfit` (`structural_ht_crossfit`, Ref `CVaR_0.99 = 0.5707`).

| Method | Mean CVaR | RMSE | Mean Cost | Work × MSE | VRF vs. Flat AMIS | Min ESS/N | Max PSIS k_hat |
|---|---|---|---|---|---|---|---|
| `flat_amis_mfis` | `0.4936` | `0.1431` | `906.6` | `18.57` | `1.00x` | `0.291` | `0.148` |
| `hjepa_4level_mfis_baseline` | `0.5883` | `0.1060` | `1264.8` | `14.20` | `1.31x` | `0.166` | `-0.083` |
| `hjepa_4level_mfis_evolved` | `0.5813` | `0.1042` | `867.6` | `9.43` | `1.97x` | `0.162` | `-0.111` |

## 2. California L5 Lead-Time Foresight Lifecycle (`retrofit_lead_steps=1`, 50 Ep. × 12 Steps)

| Policy | Mean Lifecycle Cost | `CVaR_0.95` Lifecycle Cost | Safety Violation Rate |
|---|---|---|---|
| `two_timescale_rollout_mpc` | `0.2909` | `0.3926` | `0.0%` |
| `two_timescale_myopic_mpc` | `0.2763` | `0.6539` | `33.3%` |
| `single_timescale_meso_only` | `0.2757` | `0.6552` | `33.3%` |
| `risk_neutral_mpc` | `0.5723` | `1.4434` | `50.0%` |
| `static_calendar` | `0.3431` | `1.0785` | `50.0%` |

## 3. Rollout-Enabled 10-Site California Portfolio DDMAC (`2019-07-05 -> 2019-07-07`)

- **Budget**: `0.0850` | **Total Spend**: `0.0730` | **Site Cap**: `0.12` | **Dual Multiplier**: `10.000`

| Site | Action | Expected Cost | Pre-Action `CVaR_0.99` | Post-Action `CVaR_0.99` |
|---|---|---|---|---|
| `Ridgecrest_Hwy178_Overpass` | **`minor_repair`** | `0.0550` | `0.7290` | `0.0511` |
| `ChinaLake_Critical_Facility` | **`temporary_closure`** | `0.0180` | `0.4510` | `0.1801` |
| `SanBernardino_I10_Interchange` | **`noop`** | `0.0000` | `0.0076` | `0.0076` |
| `LosAngeles_Civic_Hospital` | **`noop`** | `0.0000` | `0.0054` | `0.0054` |
| `Pasadena_Arroyo_Bridge` | **`noop`** | `0.0000` | `0.0062` | `0.0062` |
| `Bakersfield_Aqueduct_Pump` | **`noop`** | `0.0000` | `0.0166` | `0.0166` |
| `Riverside_Substation` | **`noop`** | `0.0000` | `0.0032` | `0.0032` |
| `LongBeach_Port_Crane` | **`noop`** | `0.0000` | `0.0040` | `0.0040` |
| `PalmSprings_Lifeline_Viaduct` | **`noop`** | `0.0000` | `0.0076` | `0.0076` |
| `SantaBarbara_Coastal_Bridge` | **`noop`** | `0.0000` | `0.0028` | `0.0028` |

## 4. Gate Summary

- **G_CA_DIST_FINITE_FAULT_RECONCILES_CICCC**: `PASS`
- **G_CA_L4_PSIS_SAFE**: `PASS`
- **G_CA_L4_ESS_SAFE**: `PASS`
- **G_CA_L4_PARETO_NO_RMSE_INFLATION**: `PASS`
- **G_CA_L5_ROLLOUT_DECISIVELY_BEATS_MYOPIC_AND_MESO**: `PASS`
- **G_CA_L5_BEATS_RISK_NEUTRAL_AND_CALENDAR**: `PASS`
- **G_CA_DDMAC_BUDGET_FEASIBLE**: `PASS`

## 5. Semantic Configurator & Certified Situation Report

- **Ollama Model**: `disabled` | **LLM Proposals Audited by Gatekeeper**: `0`

- Certified Tail Risk (CVaR): 0.5813
- PSIS Tail Stability (k_hat): -0.1106
- Selected POMDP-MPC Action: minor_repair
- Portfolio Emergency Spend: 0.073
