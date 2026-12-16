# Unified EQ-JEPA + SeisGNO Verification Ledger (`G01–G27`)

- **Timestamp (UTC)**: `2026-12-16T02:07:15.845261+00:00`
- **Device**: `cuda`
- **Runtime**: `531.87 s`
- **Overall Verdict**: **27 / 27 GATES PASSED**

| Gate ID | Status | Measured Metric | Criterion |
| :--- | :---: | :---: | :--- |
| `G01_nb_janossy_poisson_limit` | **PASS** | `3.845965022009068e-07` | `< 1e-4` |
| `G02_procrustes_oof_dispersion` | **PASS** | `1.391` | `basis-aligned OOF r_med > 0` |
| `G03_csep_nb_s_test_calibration` | **PASS** | `0.5031` | `in [0.30, 0.70]` |
| `G04_invariant_i1_hazard_separation` | **PASS** | `0.0` | `== 0.0` |
| `G05_helmstetter_stai_completeness` | **PASS** | `1.074` | `> 1.0 mag` |
| `G06_l2_unit_variance_residuals` | **PASS** | `0.0211` | `< 0.06` |
| `G07_baker_jayaram_correlation` | **PASS** | `0.0346` | `< 0.05` |
| `G08_l3_gate_c6_elastic_slope` | **PASS** | `1.00136` | `1.0 +/- 0.02` |
| `G09_l3_gate_c5_band_selectivity` | **PASS** | `1.0` | `>= 0.99` |
| `G10_l4_mfis_efficiency_vrf` | **PASS** | `4.38` | `VRF > 1.0 & k_ZS <= 0.50` |
| `G11_prime_zs_psis_and_16d_wmax` | **PASS** | `0.002` | `max_w/mean_w <= W_max` |
| `G12_l5_blackwell_voi_and_mckp_budget` | **PASS** | `0.0832` | `gross_voi >= 0 & spend <= B` |
| `G13_tjepa_slow_shortcut_elimination` | **PASS** | `0.0` | `== 0.0 (legacy > 1e-3)` |
| `G14_eojepa_128d_rollout_and_pdc` | **PASS** | `0.9688` | `128-D rollout PDC > 0.25 & r_eff <= r_nom` |
| `G15_pijepa_0ode_fewshot_advantage` | **PASS** | `-0.0323` | `0 HF pretrain & RMSE_pi < RMSE_sc` |
| `G16_agentic_jepa_replay_and_16d_amis` | **PASS** | `1.9951` | `score(good) > score(bad)` |
| `G17_broadband_psa_and_t1_parity` | **PASS** | `0.0813` | `broadband < 0.15 & T1 err < 1e-4` |
| `G18_afshari_stewart_duration_scaling` | **PASS** | `9.05` | `D(M7.5)/D(M5.0) > 2.5` |
| `G19_structural_bg_temporal_additivity` | **PASS** | `0.0` | `< 1e-5` |
| `G20_seisgno_exact_elastic_limit` | **PASS** | `0.0` | `slope=1 & err < 1e-9` |
| `G21_seisgno_discrete_second_law` | **PASS** | `0.0` | `>= -1e-12` |
| `G22_seisgno_citardauq_energy_projection` | **PASS** | `44.0` | `EGR_post <= EGR_raw` |
| `G23_seisgno_prop1_perm_sign_so2` | **PASS** | `3.818422555923462e-08` | `< 1e-6` |
| `G24_seisgno_graph_split_conformal` | **PASS** | `0.85` | `graph-split & cov >= 0.75` |
| `G25_raised_cosine_partition_of_unity` | **PASS** | `0.0` | `< 1e-6` |
| `G26_200rep_3arm_mfis_unbiasedness` | **PASS** | `0.617` | `|bias_AB| < 1.5% & < det bias` |
| `G27_comonotone_bracket_no_nan_autodiff` | **PASS** | `0` | `como <= iid, 0 NaN, autograd=True` |
