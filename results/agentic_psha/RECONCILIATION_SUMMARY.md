# Agentic H-JEPA PSHA — Reconciliation & `NeuralL2Generator` Summary

## 1. Reconciled Audit vs. Benchmark Runs
- Shared L0 checkpoint (`checkpoints/l0_hjepa_v4.pt`), `max_events=256`, `bg_uniform_eps=0.14`, `test_stride_days=14.0`, `2019-07-05` Ridgecrest L4 target, `belief_rc`, `dual_penalty_lambda=6.0`, and the 50-episode / 12-step POMDP lifecycle protocol.
- `run_deep_layer_audit.py` writes `deep_audit_summary.json` and `DEEP_AUDIT_REPORT.md` without overwriting `summary.json` or `SUMMARY.md`.
- Both runs agree on the July 7 Ridgecrest action (`inspect_visual`) and the lifecycle ranking (`hjepa_two_timescale_mpc` beats `static_calendar`, `risk_neutral_mpc`, and `reactive_only`).

## 2. Gate & Physics Fixes
- **Gate P4 / G12**: Explicitly checks `hjepa_two_timescale_mpc` against both `risk_neutral_mpc` and `static_calendar`.
- **L0 Ridgecrest ETAS Triggering**: Added learnable `raw_alpha_etas` and calibrated `local_trig_gain = -2.0` to align 7-day background counts while boosting foreshock triggering.
- **L0 Depth & Magnitude**: Clamped `min_depth = 0.0` km (no above-surface depths) and decoupled `b_val`.
- **M7.5 Action Table**: Capped `fidelity=0` `mu_est` at `mu_coll` in `l3_multifidelity.py` (aligning `mean_max_idr` with the MDOF drift curve) and added `prior_best_action` to `compute_inspection_voi`.
- **Sensitivity (`Mmax = 8.45`)**: Preserved `iw_spatial_base` with CRN quantile coupling (`N_att = 2500`), fixing the sign to positive.
- **Narrow Gates (G07 & G11) & L4 MFIS (G10 / P3)**: Raised `k_gm = 10` (`G07 < 0.08`), restricted `W_tilt` Girsanov shifts to the leading `k_tilt = 4` modes with `ridge = 0.25`, `max_zgm_tilt = 0.55`, and `defensive_eps = 0.14` (`G10 / P3 >= 1.25x` vs Disagg and `G11 max_seed < 0.50`).
- **Catalog Config**: Documented in `experiments/agentic_psha/config.yaml` that `california_catalog_declustered_vetted.csv` contains both undeclustered (`19,152`, `~14.5/wk`) and G-K declustered (`5,491`, `~4.2/wk`) flags.

## 3. `NeuralL2Generator` (SOTA Wavelet-Packet Ground Motion)
- Implemented `NeuralL2Generator` in `src/cvar_psha/eq_jepa/l2_generator.py` subclassing `LatentL2Generator` with a PyTorch conditional neural wavelet-packet decoder (`_NeuralWaveletDecoder`) inspired by **HEGGS** and **CGM-GM**, self-calibrated on `spectra.npz` via differentiable FFT 5%-damped spectral matching.
- Wired into both `run_deep_layer_audit.py` and `run_agentic_hjepa_benchmark.py`.
