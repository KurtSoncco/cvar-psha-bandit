# Agentic H-JEPA PSHA — Unified Model Reconciliation Summary (L0 → L5)

## 1. Unified Physical & Statistical Stack Across All Suites
All benchmark, audit, ablation, evolution, and live LLM-configurator suites (`summary.json`, `deep_audit_summary.json`, `evolution_benchmark_summary.json`, `nature_ablations_summary.json`, and `ollama_agent_interaction_trace.json`) share the **exact same reconciled physical-statistical model**:

- **L0/L1 Spatiotemporal Forecast**: Shared checkpoint `results/agentic_psha/checkpoints/l0_hjepa_v4.pt` (`TwoScaleHJEPA` + 40-segment `AnisotropicPointProcessHead` with `bg_uniform_eps=0.14`, smoothed Helmstetter historical floor, and endogenous Negative-Binomial dispersion $r(z_t)$).
- **L1/L2 3D Finite-Fault Geometry**: Analytical Wells & Coppersmith (1994) rupture dimensions + NGA-West2 $(R_{\text{rup}}, R_{\text{JB}}, R_x, Z_{\text{TOR}})$ finite-fault scaling across **both** L4 importance sampling (`use_finite_fault=True`) and L5 `HazardScenarioCache.from_l0_l2` / `from_catastrophic_rupture` (reconciling Station `CI.CCC` at $R_{\text{rup}} = R_{\text{JB}} = 1.01\text{ km}$, `0.615 g` vs. observed `0.506 g`, consistently labeled in `Fig 17(b)` and `EVOLUTION_BENCHMARK_REPORT.md`).
- **L2/L3 Recalibrated `NeuralL2Generator` + `MultiFidelityL3`**: Modal-damped high-order `z_gm` phase scaling + 6-D capacity/duration/modal-ratio context in `MultiFidelityL3`, cutting held-out $\ln(\mu_d)$ RMSE from `0.5016` down to **`0.2554`** (below the `0.2899` pre-upgrade baseline) while preserving Gate C5 (`1.000`) and Gate C6 (`1.0014`).
- **L4 Hierarchical MFIS & Unit-Loss Support Bounds**:
  - Level-1 near-site fault-frame localization (`fault_focus`) + Level-2 analytical minimum-norm collapse-contour Girsanov shifts + unpenalized ridge intercept + Hájek self-normalized Horvitz–Thompson control variate (`estimate_mfis_tail_risk`, strictly bounded in $[0, 1]$ with **zero** $\text{CVaR} > 1.0$ runs).
  - Canonical promoted sampler `gen1_ht_weight_aware_crossfit` (`structural_ht_crossfit` = `CANONICAL_PARETO_L4_KWARGS`) across every script (`Ref CVaR_0.99 = 0.5707`): untuned 4-level H-JEPA achieves **`1.31x`** over Flat AMIS (`14.65x` vs. Crude MC), and Pareto-promoted 4-level H-JEPA achieves **`1.97x`** over Flat AMIS (`22.06x` vs. Crude MC, `6.54x` vs. Scalar Disagg, `mean CVaR = 0.5813`, `max PSIS k_hat = -0.111`).
- **L5 Lead-Time Rollout POMDP-MPC & 10-Site DDMAC**:
  - Shared `retrofit_lead_steps = 1`, `rollout_horizon = 4`, Blackwell-consistent matched-quadrature VoI (`peak_shm_net_voi = +0.0159 > 0`), and two-stage expected follow-up cost accounting (`expected_direct_cost = c_insp + E_o[c(a*(o))]`).
  - On `2019-07-05` (`max_emergency_budget = 0.085`, `cvar_cap_per_site = 0.12`), 10-site DDMAC allocates emergency `minor_repair` (`cost = 0.055`) to `Ridgecrest_Hwy178_Overpass`, reducing `CVaR_0.99` from `0.7290` to **`0.0511 <= 0.12`**, and `temporary_closure` (`cost = 0.018`) to `ChinaLake_Critical_Facility` (`total_spend = 0.073 <= 0.085`).

## 2. Gate Verification Scoreboard
- **Deep Layer Audit (`deep_audit_summary.json`)**: **`12 / 12` PASS** (`G01`–`G12`)
- **End-to-End Benchmark (`summary.json`)**: **`4 / 4` PASS** (`P1`–`P4`)
- **California Evolution & Finite-Fault Benchmark (`evolution_benchmark_summary.json`)**: **`7 / 7` PASS**
