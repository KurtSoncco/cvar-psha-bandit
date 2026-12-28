# Technical Critique of PR #5 (`sreenath/h9-review`), Reciprocal Audit of Local Results (`e89d114`), and Pre-Registration of ASTRA v0.1 Multiverse (`Look R2`)

**Date:** 18 December 2026  
**Branch:** `kurt/jepa-beats-etas-h9` (local merge of `e89d114` + `origin/sreenath/h9-review` `0cf15d9`; `git push` held per `AGENTS.md §0`)  
**Executable Specification:** [`../astra.yaml`](../astra.yaml) (`spec_version: "0.1.0"`, `astra validate --verify-evidence`: `0` errors, `6/6` verbatim quotes verified)

---

## 1. Independent Review & Critique of PR #5 (`0cf15d9`)

### 1.1 Findings of PR #5 Validated and Adopted in Full

1. **`AGENTS.md §0` Research-Integrity Protocol (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `SKILL.md`)**:
   - Adopted as binding governance for every session and every AI/human contributor: pre-registration before claim-testing runs, single look per pre-registered question logged in `audit/EXPLORATION.md`, positive/negative controls prior to real data, full-strength baselines on identical data/information plus component-isolating ablations, and an independent skeptical checker.
2. **Completion of `ETASLiteBaseline` & `Look R1` (`2019–2024` California)**:
   - Legacy `ETASLite` applied HKJ06 Eq. 9 directly (first-generation offspring of pre-issue events only, undeclustered histogram background), predicting `7.63` events/7d when `20.71` were observed.
   - Adding the Helmstetter & Sornette (2002) Volterra renewal cascade (`in_window_cascade=True`) and Zhuang et al. (2002) stochastic declustering EM (`decluster_background=True`) closes H9 `Look #1`'s apparent gain over `ETASLite` from `+0.146 / +0.278` nats/event to **`+0.026` (`95% block CI [-0.016, +0.078]`, not resolved)** at 1 day and **`-0.050` (`[-0.129, +0.079]`, not resolved)** at 7 days.
   - Joint 4-window + seed block bootstrap on H9 `Look #1` `(a) - (c)` yields **`+0.0042` (`[-0.0040, +0.0142]`, not resolved)** at 1 day and **`-0.0111` (`[-0.0251, +0.0056]`, not resolved)** at 7 days, while both 2006-start 2019–2024 runs (`h9_decomposed_locked_2019_2024`, `h9_decomposed_repo2006_w020_2019_2024`) are negative at both horizons.
3. **Methodological & Statistical Label Corrections**:
   - `z_reg` (`reg_head`) is a deterministic linear bottleneck with L2 shrinkage (`0.06 * z_reg^2`), not a stochastic Variational Information Bottleneck (no variational posterior or KL rate term).
   - `encode_future_regime_target` fits a fixed linear spatial-harmonic projection (`reg_tgt_anchor`) of future zone counts plus `0.20 *` a small EMA MLP, i.e., supervised count forecasting rather than I-JEPA/BYOL context-encoder EMA representation prediction.
   - `update_target_ema` only lowers `tau_base` when `total_steps < 1250`, making it a no-op in H9 `Look #1/#2` (`K = 1596`) and the 2016–2018 ablations (`K = 1456`).
   - Dividing per-window log-likelihood differences by observed window counts `max(N_w, 1)` ("equal-window score") is an improper scoring rule rewarding under-forecasting; excluding or NB-reweighting `w = 13` (`argmax N_w`) is post-hoc outcome selection; and the per-window Wilcoxon signed-rank test is not Rhoades et al. (2011)'s per-earthquake W-test (nor is any W-test defined in Savran et al. 2020).
4. **Gate C Information Asymmetry (`audit/PLAN_GATE_C_AMENDMENT.md` §2)**:
   - Correctly identifies that in `scripts/run_nextgen_jepa_experiments.py`, `(a)` receives `M 2.0–2.8` microseismicity via four pathways plus `s_bg_cap = 1.25`, whereas `(c)` and `ETASLite` receive only `M >= 2.8` (`s_bg_cap = 0.85`).

### 1.2 Constructive Technical Critique of PR #5's Code & Scope

Line-by-line review of PR #5 (`0cf15d9`) identified four technical items that we address in code and formalize in `astra.yaml`:

1. **`b == 0.5` Singularity Bug in `ETASLiteBaseline.mean_child_d()` (`src/cvar_psha/eq_jepa/baselines.py`)**:
   - PR #5 computed `e_pow = beta / (beta - h) * (1 - exp(-(beta - h) * dm)) / (1 - exp(-beta * dm))` with `h = 0.5 * ln(10)` without guarding `beta == h` (`b == 0.5`), raising `ZeroDivisionError` (unlike `mean_productivity()` in the same class, which guards `abs(beta - a) < 1e-12`).
   - **Resolution**: Added the exact continuous limit `beta * dm / (1 - exp(-beta * dm))` when `abs(beta - h) < 1e-12` and verified continuity in `tests/test_etaslite_complete.py::test_mean_child_d_continuous_at_b_half`.
2. **In-Cell Background Cascade Spatial Approximation (`astra.yaml` Decision `etas_background_cascade_spread`)**:
   - PR #5 sets `rate = self.mu_s * self.mu0 * cas["bg_int_W"]`, keeping 100% of secondary/higher-generation earthquakes triggered by in-window background immigrants inside their birth cell rather than convolving the cascade excess `(bg_int_W - H)` with the child bivariate Cauchy kernel `d_extra = E[d(m)]`.
   - **Resolution**: Parameterized `bg_cascade_spread in {"in_cell_local", "cauchy_convolved"}` in `ETASLiteBaseline` (tested in `test_cauchy_bg_cascade_spread_diffuses_interior_source_without_mass_gain`) and declared universe `cauchy_bg_cascade` in `astra.yaml` to measure its exact impact across all benchmarks.
3. **Estimation-vs.-Forecast Calibration Mismatch & Sub-Threshold Parent Cutoff (`astra.yaml` Decision `etas_parent_cutoff`)**:
   - `ETASLiteBaseline.fit()` estimates `(mu_s, k, mu_0)` via instantaneous continuous-time point-process EM (`n = 0.786` on 1984–2018 CA) while holding `alpha = 0.8` fixed at HKJ06's *effective* 1-day forecast value (`c = 0.0035 d, p = 1.18, b = 1.0`). Plugging point-process `(mu_s, k)` + effective `alpha = 0.8` into the Volterra renewal cascade causes `ETASLite-complete` to **over-forecast 2019–2024 1-day counts by `+23.5%`** (`2.25` predicted vs. `1.82` observed, compared with `1.94` for `(a)` and `2.02` for `(c)`).
   - Furthermore, `ETASLite` in PR #5 fixed `m_d = grid.magnitude_edges[0] = 2.8`, so it could not ingest the `M 2.0–2.8` parent history given to Next-Gen `(a)`.
   - **Resolution**: Added optional `m_d: float | None = None` to `ETASLiteBaseline` (verified against a 50,000-replicate `M >= 2.0 -> M >= 2.8` Monte Carlo branching simulation in `test_m20_parent_cutoff_marginalized_to_m28_matches_branching_mc`) and declared universe `m20_info_matched_etas` in `astra.yaml`. *(Note: `m20_info_matched_etas` still keeps `alpha=0.8, c=0.0035, p=1.18, b=1.0` fixed at HKJ06 values and assumes catalog completeness down to `M 2.0`; a full ML-fitted `(alpha, c, p, b)` ETAS `B0/B1` with incompleteness modeling remains required for a fresh-region test.)*
4. **Architectural Scope (`H9_REVIEW.md` §3 vs. Next-Gen `5d87519`–`e89d114`) & Explicit CLI Modes**:
   - `H9_REVIEW.md` §3's observation that *"the JEPA encoders never reach the forecast"* applies specifically to the historical H9 `Look #1/#2` runs (`enable_spatial_field_jepa=False, fast_sequence_jepa=False`). In `5d87519`–`e89d114`, `cell_enc` (`u_cell`) and `seq_enc` (`u_seq`) modulate `pp_head.grid_rates` directly, and `CrossLayerTailJEPA` + `LatentArchiveCriticJEPA` operate in `L2–L4`.
   - Changing `ETASLiteBaseline.__init__` defaults silently alters callers unless modes are passed explicitly; all ASTRA recipe scripts and `scripts/run_nextgen_jepa_experiments.py` now pass explicit flags and record `etas_mode`.

---

## 2. Reciprocal `AGENTS.md §0` Audit of Local Results (`e89d114`)

Applying `AGENTS.md §0` skeptically to our own local commit `e89d114` establishes four mandatory disclosures:

1. **Blind Gate C Was Already Downloaded and Executed Once Prior to PR #5 (`PLAN_GATE_C_AMENDMENT.md` §8.5)**:
   - At commit `74296e2`, `experiments/blind_2026/` was fetched (`2026-12-18T10:08:05Z`) and `nextgen_blind_gate_c_first_look.json` was executed once (`2026-12-18T11:37:16Z`) before PR #5 was pushed (`15:55Z`).
   - **Prospective California (`2024-04-01 → 2026-03-30`, 3 seeds)**: `(a) - (c) = +0.0501` (`95% block CI [-0.0110, +0.1069]`) at 1 day and `+0.0210` (`[-0.0341, +0.0785]`) at 7 days — **not resolved at either horizon** under the pre-registered primary endpoint.
   - **Out-of-Region CSEP Italy (`2018-01-01 → 2025-12-20`, 3 seeds)**: `(a) - (c) = +0.1551` (`[+0.0783, +0.2500]`) at 1 day and `+0.1056` (`[+0.0700, +0.1465]`) at 7 days — resolved above `M >= 2.8` `(c)`, **but** confounded by `M 2.0–2.8` input/capacity asymmetry (`s_bg_cap = 1.25` vs `0.85`) and benchmarked in `e89d114` against legacy 1st-generation `ETASLite`.
   - Per `AGENTS.md §0` Rule 2, `2024–2026` California and `2018–2025` Italy now have **1 blind look** (`Gate C Look #1`), plus the zero-tuning baseline-completion look pre-registered in §3 below (`Look R2`). Any modified or redesigned JEPA model **must** be tested on genuinely untouched data (e.g., CSEP New Zealand GeoNet or CSEP Japan JMA).
2. **Stage-1 `cell_tgt_anchor` and `seq_tgt_anchor` Are Anchored Future-Summary Projections, Not Label-Free EMA-Encoder I-JEPA (`Rules 9 & 10`)**:
   - In `model_hjepa.py` (`encode_future_cell_target`, `encode_future_seq_target`, lines 716–738 and 3581–3602), `tgt_cell` and `tgt_seq` project hand-built post-`t0` cell/sequence count summaries (`cft @ cell_tgt_anchor + 0.20 * tgt_cell_tgt_mlp(cft)`), including post-`t0` `M >= 2.8` target cell counts in channel 3 (`mk_t7 = ~self.ctx_is_sub[i_t0:j_7]`), while `tgt_cell_enc` and `tgt_seq_enc` are never invoked to build the target. All documentation and figures must label Stage 1 accurately as **two-stage anchored post-`t0` summary auxiliary pretraining**, not `"zero forecast labels"` I-JEPA.
3. **Complete Gate Verdicts for `Gate A` and `Track 3` (`Rules 4 & 6`)**:
   - **`Gate A` (`nextgen_gate_a_oracle_summary.json`)**: `"all_passed": false`. `C2-` stationary noise passed (`+0.00005`); `C2+` regional hidden-telegraph control achieved `+0.0267` (`16.6%` Bayes oracle recovery vs. `80%` threshold -> `false`); `C3+` multi-scale anisotropic control achieved `+0.2193` joint / `+0.2382` 2-stage (`58.4%` / `63.4%` Bayes oracle recovery vs. `75%` and `+0.26` thresholds -> `false`).
   - **`Track 3` (`nextgen_track3_l4_benchmark.json`)**: `"all_passed": false` (`"oos_fz_strictly_better_than_no_jepa": false`). Across all **5** recorded arms, `cold_start_jepa_gated_agent` (`CrossLayerTailJEPA` + online critic) achieved the lowest RMSE (`0.0839`, `9.01x` vs. Crude MC, `20/20` `I5` pass, `102.50` `Fid-2` calls) and best OOS Fissler–Ziegel score (`-1.3921`); `no_jepa_ucb_gated_agent` **already** achieved `8.46x` (`RMSE 0.0866`, `20/20` `I5` pass, `102.55` `Fid-2` calls, OOS FZ `-1.3773`); and `pretrained_cross_layer_jepa_agent` achieved `8.58x` (`RMSE 0.0860`, `20/20` `I5` pass) with `10.7%` fewer `Fid-2` calls (`91.55` vs. `102.55`) at the cost of worse OOS FZ (`-0.9685`). Thus UCB-gated three-tier MFIS drives the `~8.5x` variance gain over Crude MC (`0.2520`).
4. **Raw Per-Window Persistence Gap in `e89d114`**:
   - `run_nextgen_jepa_experiments.py` at `74296e2` persisted per-window `ll_w` for `Gate B` (via `nextgen_gate_b_ep18_progress.jsonl`, now git-tracked for ASTRA) and `H9` (`*.jsonl`), whereas `nextgen_blind_gate_c_first_look.json` stored aggregate `a_ig_per_seed` and 6-window block-bootstrap CIs without per-window `ll_w` arrays. `run_nextgen_jepa_experiments.py` is now fixed to persist per-window `ll_w`, `llb_w`, `n_w` and joint 4-window + seed block-bootstrap CIs on all future runs; for `Gate C` in `Look R2`, `(a) - etas_universe` is therefore reported as an exact point difference (with CIs available on `H9` and `Gate B`).

---

## 3. Pre-Registration of ASTRA v0.1 Multiverse Evaluation (`Look R2`)

Committed locally **prior** to running `scripts/astra_h9_etas_retest.py`, `scripts/astra_gate_bc_etas_eval.py`, or `scripts/astra_multiverse_summary.py` (`AGENTS.md §0` Rule 1).

- **Questions**:
  1. Do the stored `Gate B` (`2016–2018` CA) and `Blind Gate C` (`2024–2026` CA, `2018–2025` Italy) `(a) - ETASLite` margins survive once `ETASLite` includes multi-generation Volterra cascades and declustered EM backgrounds (`baseline` universe)?
  2. Does cross-cell Cauchy spreading of in-window background cascades (`cauchy_bg_cascade` universe) materially alter `ETASLite-complete` forecasts relative to PR #5's `in_cell_local` approximation (`|ΔIG| >= 0.005` nats/event)?
  3. What happens when `ETASLite-complete` with fixed HKJ06 `(alpha=0.8, c=0.0035, p=1.18, b=1.0)` is conditioned and fitted directly on `M >= 2.0` sub-threshold seismicity (`m20_info_matched_etas` universe, marginalized onto `M >= 2.8` bins) across California and Italy?
- **Models**: Stored `(a)` and `(c)` forecasts from `H9` (`Look #1/#2` + 2006-start runs), `Gate B` (`2016–2018` CA), and `Gate C` (`2024–2026` CA, `2018–2025` Italy). **Zero retraining or hyperparameter modification of `(a)` or `(c)`.**
- **Six Declared Universes (`astra.yaml`)**:
  1. `baseline`: `complete` + `in_cell_local` + `m28_target_matched` + `window_seed_block_bootstrap` + `event_pooled_poisson_ig`
  2. `legacy_etaslite`: `legacy_first_gen` (mandatory harness check: must match stored `d_etas_ig` to `< 1e-6` on Gate B/C and `< 1e-4` on H9 `ll_w`, otherwise **abort with no verdict**)
  3. `cascade_only_undeclustered`: `cascade_only`
  4. `cauchy_bg_cascade`: `cauchy_convolved`
  5. `m20_info_matched_etas`: `m20_subthreshold_matched`
  6. `window_only_ci`: `window_only_block_bootstrap`
- **Edge-Case & Decision Rules**:
  - Any fit with non-converged EM (`converged == False`) or supercritical branching ratio (`branching_ratio >= 1.0`) receives **`no_verdict`** (never clamped or post-hoc tuned) and is reported as such (`Rule 6`).
  - On `H9` and `Gate B` (where raw per-window `ll_w` exist), `"BETTER"` requires the 95% joint 4-window + seed block-bootstrap CI (`10,000` replicates, `rng = 20261218`) to lie strictly above `0`; `"WORSE"` strictly below `0`; otherwise `"not resolved"`.
  - On `Gate C` (where `e89d114` saved seed-level `ig_per_event` rather than per-window `ll_w` for `(a)`), `(a) - etas_universe` is reported descriptively as an exact point difference alongside the pre-registered `(a) - (c)` 95% block-bootstrap verdicts (`CA: not resolved`; `Italy: resolved vs M>=2.8 (c), confounded with M 2.0–2.8 inputs`).

---

## 4. Results of Locally Pre-Registered ASTRA Multiverse Evaluation (`Look R2`, Local Commit `a5ece60`, Push Held)

Executed after local pre-registration commit `a5ece60` (`git push` intentionally held per user directive; `results/multiverse_comparison.csv`, zero retraining or parameter changes to stored `(a)` or `(c)`).

### 4.1 Harness Reproduction Check (`legacy_etaslite`)

- **Passed across 8/8 suite-horizons (`max |ΔIG| <= 1.3e-14`, `llb_w <= 2.8e-14`, per-window `ll_w <= 1.65e-12`)**:
  - `H9 2019–2024 CA`: `1d = 1.586016` (stored `1.586016`), `7d = 0.294356` (stored `0.294356`).
  - `Gate B 2016–2018 CA`: `1d = 0.533368` (stored `0.533368`), `7d = 0.435543` (stored `0.435543`).
  - `Gate C Prospective CA 2024–2026`: `1d = 0.776272` (stored `0.776272`), `7d = 0.496855` (stored `0.496855`).
  - `Gate C CSEP Italy 2018–2025`: `1d = 1.107820` (stored `1.107820`), `7d = 0.896010` (stored `0.896010`).

### 4.2 Complete Multiverse Ledger (`results/multiverse_comparison.csv`)

| Benchmark Suite (`H`) | `(a)` IG | `(c)` IG | `(a) - (c)` [95% Joint Block CI] | `legacy_etaslite` IG | `baseline` (`M>=2.8` Complete) IG | `(a) - baseline` [95% CI / Verdict] | `cauchy_bg_cascade` IG | `m20_info_matched_etas` (`M>=2.0` Complete) IG | `(a) - m20_etas` [95% CI / Verdict] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H9 CA 2019–2024` Look #1 (`1d`)** | `1.7322` | `1.7280` | `+0.0042` (`[-0.0040, +0.0142]`, **not res.**) | `1.5860` | `1.7061` (`n=0.786`) | `+0.0261` (`[-0.0157, +0.0777]`, **not res.**) | `1.7065` | `1.7652` (`n=0.849`) | `-0.0330` (`[-0.1049, +0.0372]`, **not res.**) |
| **`H9 CA 2019–2024` Look #1 (`7d`)** | `0.5727` | `0.5838` | `-0.0111` (`[-0.0251, +0.0056]`, **not res.**) | `0.2944` | `0.6229` (`n=0.786`) | `-0.0502` (`[-0.1286, +0.0792]`, **not res.**) | `0.6217` | `0.5549` (`n=0.849`) | `+0.0178` (`[-0.0135, +0.0535]`, **not res.**) |
| **`Gate B CA 2016–2018` Val (`1d`)** | `0.7522` | `0.6586` | `+0.0935` (`[+0.0482, +0.1522]`, **BETTER**) | `0.5334` | `0.6017` (`n=0.784`) | **`+0.1505` (`[+0.0850, +0.2347]`, BETTER)** | `0.6013` | `0.6870` (`n=0.847`) | **`+0.0651` (`[+0.0120, +0.1244]`, BETTER)** |
| **`Gate B CA 2016–2018` Val (`7d`)** | `0.6098` | `0.4959` | `+0.1139` (`[+0.0882, +0.1444]`, **BETTER**) | `0.4355` | `0.4392` (`n=0.784`) | **`+0.1706` (`[+0.1255, +0.2184]`, BETTER)** | `0.4397` | `0.4847` (`n=0.847`) | **`+0.1250` (`[+0.0863, +0.1649]`, BETTER)** |
| **`Gate C CA 2024–2026` Blind (`1d`)** | `1.2516` | `1.2015` | `+0.0501` (`[-0.0110, +0.1069]`\*, **not res.**) | `0.7763` | `1.1420` (`n=0.794`) | `+0.1096` (point only; no stored `ll_w`) | `1.1408` | `1.1657` (`n=0.839`) | `+0.0859` (point only; no stored `ll_w`) |
| **`Gate C CA 2024–2026` Blind (`7d`)** | `0.8880` | `0.8670` | `+0.0210` (`[-0.0341, +0.0785]`\*, **not res.**) | `0.4969` | `0.8264` (`n=0.794`) | `+0.0616` (point only; no stored `ll_w`) | `0.8256` | `0.8196` (`n=0.839`) | `+0.0685` (point only; no stored `ll_w`) |
| **`Gate C Italy 2018–2025` Blind (`1d`)** | `1.4710` | `1.3159` | `+0.1551` (`[+0.0783, +0.2500]`\*, vs `M>=2.8` `(c)`) | `1.1078` | `no_verdict` (`n=1.044`) | **`no_verdict`** (`n = 1.0438 >= 1.0`) | `no_verdict` | `no_verdict` (`n=1.091`) | **`no_verdict`** (`n = 1.0905 >= 1.0`) |
| **`Gate C Italy 2018–2025` Blind (`7d`)** | `1.2634` | `1.1578` | `+0.1056` (`[+0.0700, +0.1465]`\*, vs `M>=2.8` `(c)`) | `0.8960` | `no_verdict` (`n=1.044`) | **`no_verdict`** (`n = 1.0438 >= 1.0`) | `no_verdict` | `no_verdict` (`n=1.091`) | **`no_verdict`** (`n = 1.0905 >= 1.0`) |

*\*On Gate C, `(a) - (c)` 95% CIs are the stored 6-window block-bootstrap CIs from `nextgen_blind_gate_c_first_look.json`. All four stored H9 runs (`look1_1984`, `look2_tectonic_floor_1984`, `locked_2006`, `repo2006_w020`) are also unresolved against `baseline` and `m20_info_matched_etas` at both 1 d and 7 d (see `results/baseline/h9_retest_eval.json`).*

### 4.3 Five Verdicts from `Look R2` (`AGENTS.md §0` Interpretation)

1. **Question 1 (`H9` vs. `Gate B` vs. `Gate C` under `baseline` Complete `ETASLite`)**:
   - **`H9 (2019–2024 CA)`**: Reproduces PR #5's `Look R1` identically (`+0.0261` at 1d, `-0.0502` at 7d; **not resolved** at either horizon, nor in `Look #2` or the 2006-start runs).
   - **`Gate B (2016–2018 CA Validation)`**: **Survives complete `ETASLite`** (`+0.1505 [+0.0850, +0.2347]` at 1d, `62.2%` latent share; `+0.1706 [+0.1255, +0.2184]` at 7d, `66.7%` latent share). Note per `AGENTS.md §0` Rule 2 that `2016–2018` is the validation split on which the Next-Gen configuration was selected, not a held-out blind test confirmation.
   - **`Gate C Prospective CA (2024–2026)`**: Completing `ETASLite` increases baseline IG massively (`+0.3658` at 1d, `+0.3296` at 7d!), cutting `(a) - ETASLite` by `4.3x–6.4x` (from `+0.4753/+0.3912` down to `+0.1096/+0.0616`), while the primary `(a) - (c)` comparison remains **not resolved** at both horizons.
2. **Question 2 (`cauchy_bg_cascade` Spatial Critique)**:
   - Convolving in-window background cascades across CSEP cells from cell centroids via scale $E[d(m)]$ shifts `ETASLite-complete` IG by **`0.0004–0.0012` nats/event** across all suites and horizons (*note: integrating uniform-in-cell parent locations spills `~3.39x` more mass across cell edges than cell-centroid point sources — `6.29%` vs. `1.85%` in 1st generation — which scales the shift to `~0.0014–0.0041` nats/event, still `< 0.005` and altering zero verdicts*).
3. **Question 3 (`m20_info_matched_etas` Sub-Threshold Information Parity)**:
   - Conditioning `ETASLite-complete` on `M >= 2.0` earthquakes (`185k–222k` training events) substantially strengthens `ETASLite` at 1 day (`+0.0591` on H9 `2019–2024`, overtaking `M >= 2.8` H9 `Look #1`; `+0.0853` on Gate B `2016–2018`, overtaking `M >= 2.8` `(c)`; `+0.0236` on Prospective CA `2024–2026`).
   - Even against information-matched `M >= 2.0` complete `ETASLite`, Next-Gen `(a)` remains **`BETTER` on `Gate B` (`2016–2018` validation)** at both 1 day (`+0.0651 [+0.0120, +0.1244]`) and 7 days (`+0.1250 [+0.0863, +0.1649]`), and ahead in point estimate on `Prospective CA 2024–2026` (`+0.0859` at 1d, `+0.0685` at 7d, uncertainty unresolved).
4. **Question 4 (`CSEP Italy 2018–2025` Supercriticality of Fixed-HKJ06 `ETASLite`)**:
   - Fitting `ETASLite` on `2005–2017` INGV Italy while holding `(alpha=0.8, c=0.0035, p=1.18, b=1.0)` fixed at Southern California HKJ06 constants yields **`n = 1.0438 > 1.0`** (`M >= 2.8`) and **`n = 1.0905 > 1.0`** (`M >= 2.0`), triggering our pre-registered **`no_verdict`** rule because the Volterra renewal cascade diverges for `n >= 1`. By contrast, `(a)` and `(c)` fit `(alpha, c, p, b)` with enforced subcriticality `n < 0.95`. This proves out-of-region CSEP evaluations **must** use jointly ML-fitted `(alpha, c, p, b)` ETAS baselines (`PLAN_GATE_C_AMENDMENT.md` `B0/B1`) and `M >= 2.0` information-matched `(c)` controls on a genuinely untouched region (e.g., CSEP New Zealand or Japan).
5. **Decision on `git push` Constraint**:
   - Per the user's explicit rule (*"hold `git push` until significant advantages have been shown in the use of JEPA compared to ETAS or physics levels"* under `AGENTS.md §0`), **held-out blind superiority over an information-matched, jointly-fitted full-strength ETAS / physics baseline is NOT yet established** (`H9 2019–2024` unresolved; `Prospective CA 2024–2026` `(a)-(c)` unresolved; `Italy 2018–2025` confounded by `M 2.0–2.8` input asymmetry and fixed-HKJ06 ETAS supercriticality; `Track 3` `8.58x` vs `8.46x` `no_jepa_ucb` with worse OOS FZ). Therefore **`git push` remains strictly held**.
