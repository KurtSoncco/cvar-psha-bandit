# Cryptographic Pre-Registration for Single First-Look Blind Evaluation (`Gate C`)

## 1. Purpose & Anti-Leakage Attestation

To resolve the peer-review critique that California `2019–2024` had been evaluated across sequential audit stages (`Look #0` pre-audit $\to$ `Look #1` post-audit decomposed Hawkes–Volterra $\to$ `Look #2` additive tectonic floor), California `2019–2024` is **permanently retired from model selection and blind claims** (retained unmodified in the manuscript strictly as historical audit provenance).

At the moment this pre-registration document is committed and pushed to GitHub:
- **`experiments/blind_2026/` does not exist on disk** (`blind_2026 exists: False`).
- Neither **Prospective Post-Cutoff California (`2024-04-01 → 2026-03-30`)** nor **Out-of-Region CSEP Italy (`2005–2025` INGV FDSN)** has ever been downloaded, inspected, or evaluated by any script in this repository.
- All architectural development and hyperparameter locking were performed exclusively on synthetic controls (`Gate A`) and strictly pre-2019 California validation (`1984–2015` train $\to$ `2016–2018` validation, `Gate B`).

---

## 2. Locked Validation Evidence Unlocking `Gate C`

1. **`Gate A` (Synthetic Controls, 3 seeds)**:
   - `C2-` (Stationary ETAS Negative Control): `(a) - (c) = +0.00005 ± 0.00026 nats/event` (`95% CI [-0.00034, +0.00042]`, zero noise overfitting).
   - `C3+` (Multi-Scale Sub-Threshold $M \ge 2.0$ Swarm + Sequence Vitality + `4.5:1` Strike-Anisotropic Benchmark): 2-Stage Frozen SSL JEPA (`lam = 1.0`) achieved **`+0.2382 ± 0.0051 nats/event`** over `(c)` (`95% CI [+0.1757, +0.3057]`, `88.7%` share of total gain over `ETASLite`, `135/154` windows won, Wilcoxon $p = 5.74 \times 10^{-21}$).
2. **`Gate B` (California `1984–2015` Train $\to$ `2016–2018` Validation, 3 seeds, Zero `2019–2024` Access)**:
   - **1-Day Horizon (`H = 1.0 d`, `302` disjoint windows, `N = 390` events)**:
     - Frozen SSL + Marginal Volterra CSEP Readout `(a)` = `+0.7522` vs. matched `(c)` = `+0.6586` vs. `ETASLite` = `+0.5334`:
       **`(a) - (c) = +0.0935 ± 0.0012 nats/event`** (`95% block-bootstrap CI [+0.0496, +0.1490]`, **`42.7%` Latent Gain Share over `ETASLite`**, `205/302` windows won = `67.9%`, Wilcoxon $p = 3.72 \times 10^{-7}$).
   - **7-Day Horizon (`H = 7.0 d`, `151` disjoint windows, `N = 1,310` events)**:
     - `(a)` = `+0.6098` vs. matched marginal `(c)` = `+0.4959` (`ETASLite` = `+0.4355`):
       **`(a) - (c) = +0.1139 ± 0.0056 nats/event`** (`95% block-bootstrap CI [+0.0908, +0.1411]`, **`65.4%` Latent Gain Share**, `122/151` windows = `80.8%`, Wilcoxon $p = 2.44 \times 10^{-16}$); and even against the strongest teacher-forced `(c)` (`+0.5269`), **`+0.0829 ± 0.0072 nats/event`** (`95% CI [+0.0608, +0.1053]`, **`47.6%` share**, $p = 7.47 \times 10^{-10}$).
3. **`Track 3` (`L2–L4` Cross-Layer Tail-JEPA & Pretrained Proposal-Critic JEPA, 20 seeds across 4 California portfolio sites)**:
   - **`20/20 = 100.0%` Invariant-`I5` certification rate** ($\hat{k}_{\mathrm{PSIS}} \le 0.50$, $\mathrm{ESS}/N \ge 0.15$) and **`8.58x` `Fid-2` MDOF NLTHA variance-reduction efficiency** over matched-`Fid-2` Crude MC (`CVaR_0.99` RMSE `0.0860` vs. `0.2520`).

---

## 3. Frozen Artifacts, Source Hashes & Hyperparameters

### Frozen Source File SHA-256 Digests (at Pre-Registration Commit `74296e2`)
- `src/cvar_psha/eq_jepa/model_hjepa.py`: `26f0b28b582e37b8be7e51b8d46b55a80870bb1c21feb4fc0273d82328e1bac5`
- `scripts/run_nextgen_jepa_experiments.py`: `30c53c68cbaaf4058687c9c023c2abb2e0c54127873067174d9b4fdb835b6115`
- `scripts/fetch_blind_prospective_catalogs.py`: `3b73c8ca3876c1869eb1bb908acc0f1130f7c2e7ae4450f3506d87fea98e05c3`

> *Post-merge provenance note (2026-12-18, PR #5 integration):* The digests above verify identically against immutable commit `74296e2` (`git show 74296e2:<path> | sha256sum`), under which `nextgen_blind_gate_c_first_look.json` was executed once at `2026-12-18T11:37:16Z` (the historical text below is preserved unmodified as committed at `74296e2`; per `AGENTS.md §0` Rules 9–10, note that Stage 1 in `model_hjepa.py` at `74296e2` used anchored post-`t0` count/strike projections `cell_tgt_anchor`/`seq_tgt_anchor` rather than label-free EMA-encoder I-JEPA, and the secondary endpoint was a per-window Wilcoxon signed-rank test rather than Rhoades et al. 2011's per-earthquake W-test). Subsequent merges (`sreenath/h9-review` PR #5) added `AGENTS.md §0` review docstrings to `model_hjepa.py` and completed `ETASLiteBaseline` in `baselines.py`; see `critique/PR5_CRITIQUE_AND_PREREGISTRATION.md` and `astra.yaml`.

### Frozen `Gate B` Validation Checkpoint SHA-256 Digests
- `eqjepa_v6_gate_b_ssl_marginal_frozen_H1_seed0.pt`: `20eca0f79107583118d1dec0b1ae219f2756420041893603e05b29e1c5569469`
- `eqjepa_v6_gate_b_ssl_marginal_frozen_H7_seed0.pt`: `e642be1d9c66b64dfe7b2cea66cfbb4e35d47a581eb8aebeb2924557db7e46d8`

### Frozen Hyperparameters (Applied Identically to Both Blind Suites with Zero Tuning)
- `lam = 1.0` (Stage 1: 100% pure self-supervised `L_JEPA` encoder training with `fc_w = 0.0`, zero forecast labels; Stage 2: frozen encoder + `marginal_csep_readout = True` exact marginal Volterra `grid_rates` CSEP Poisson calibration, applied identically to `(a)` and constant-latent `(c)`).
- `context_mag_min = 2.0`, `target_mag_min = 2.8`, `MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)`, `20 x 22` spatial CSEP grid, `max_depth = 60.0 km`.
- `enable_spatial_field_jepa = True`, `fast_sequence_jepa = True`, `tectonic_floor_additive = True`.
- `epochs = 18` (Stage 1 SSL) + `16` (Stage 2 marginal CSEP readout), `lr = 0.003` (Stage 1) / `0.008` (Stage 2), `batch_size = 32`, `train_stride_days = 14.0`, `n_seeds = 3` (`seeds = 0, 1, 2`).

---

## 4. Pre-Declared Blind Test Suites & Primary Statistical Endpoints

`scripts/run_nextgen_jepa_experiments.py --stage blind_gate_c` will execute **strictly once** on:

1. **Suite 1 — Prospective Post-Cutoff California (`prospective_california_2024_2026`)**:
   - Domain: `[32.0°N, 42.0°N] x [-125.0°E, -114.0°E]`, depth `<= 60 km`, USGS FDSN ComCat.
   - Training split: `1984-01-01 → 2024-03-24` (`14.0 d` stride).
   - Blind test split: **`2024-04-01 → 2026-03-30`** (`H = 1.0 d` at `3.5 d` disjoint stride; `H = 7.0 d` at `7.0 d` disjoint stride; `0` prior looks).
2. **Suite 2 — Out-of-Region 8-Year CSEP Italy (`csep_italy_ingv_2018_2025`)**:
   - Domain: `[36.0°N, 47.0°N] x [6.0°E, 19.0°E]`, depth `<= 60 km`, INGV FDSN (`webservices.ingv.it`).
   - Training split: `2005-01-01 → 2017-12-20` (`14.0 d` stride, using the exact frozen California hyperparameters above with zero Italy hyperparameter tuning).
   - Blind test split: **`2018-01-01 → 2025-12-20`** (`H = 1.0 d` at `3.5 d` disjoint stride; `H = 7.0 d` at `7.0 d` disjoint stride; `0` prior looks).

### Primary & Secondary Endpoints (All Reported Unmodified Regardless of Outcome)
- **Primary Endpoint 1**: Event-pooled CSEP Poisson Information Gain difference `(a) - (c)` (`nats/event`) and 95% moving-block bootstrap CI against the constant-latent physics kernel `(c)` at `H = 1.0 d` and `H = 7.0 d`.
- **Primary Endpoint 2**: Event-pooled CSEP Poisson Information Gain difference `(a) - ETASLite` (`nats/event`), 95% moving-block bootstrap CI, and **Latent Gain Share** $\eta_{\mathrm{JEPA}} = \frac{\mathrm{IG}(a) - \mathrm{IG}(c)}{\mathrm{IG}(a) - \mathrm{IG}(\mathrm{ETASLite})}$.
- **Secondary Endpoint**: Post-Ridgecrest CSEP Wilcoxon signed-rank `W-test` window win fraction and one-sided $p$-value of `(a)` vs. `(c)`.
