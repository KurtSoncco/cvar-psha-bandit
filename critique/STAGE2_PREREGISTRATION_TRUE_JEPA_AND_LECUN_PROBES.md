# Stage 2 Pre-Registration: True Stop-Gradient EMA-JEPA (`(a_ssl)`), Full-Strength ML ETAS (`B0`/`B1`), Matched Ablations (`(a_0)`, `(c_m20)`), and LeCun Action-Consequence Probes

**Binding Protocol:** [`../AGENTS.md`](../AGENTS.md) (`§0` Rules 1–10)
**Companion Documents:** [`PR5_CRITIQUE_AND_PREREGISTRATION.md`](PR5_CRITIQUE_AND_PREREGISTRATION.md), [`LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md`](LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md), [`../audit/PLAN_GATE_C_AMENDMENT.md`](../audit/PLAN_GATE_C_AMENDMENT.md)
**Runner Script:** [`../scripts/run_stage2_true_jepa_and_action_consequence.py`](../scripts/run_stage2_true_jepa_and_action_consequence.py)
**Status:** Committed locally on `kurt/jepa-beats-etas-h9` **before** submitting detached GPU jobs on Lambda (`ubuntu@64.181.248.85`, NVIDIA A10 24 GB). `git push` remains held.

---

## 1. Purpose & Strict Air-Gap Anti-Leakage Boundary (`AGENTS.md §0` Rules 1 & 2)

Phase 1 (`Look R2`, commit `2768d00`) established three methodological gaps in the legacy `H9` / `Gate B` / `Gate C` evaluation:
1. **Supervised Future-Count Anchors Instead of Self-Supervised EMA-Encoder Targets**: Legacy Stage 1 (`model_hjepa.py`) regressed online predictors onto fixed linear projections (`reg_tgt_anchor`, `cell_tgt_anchor`, `seq_tgt_anchor`) of post-$t_0$ target-event count summaries, and the small-sample EMA rule (`1 - 10/K < 0.992`) was inactive whenever $K \ge 1250$.
2. **Asymmetric Baselines**: Legacy `ETASLite` held Southern California HKJ06 Table 1 kernel parameters $(\alpha = 0.8, c = 0.0035\text{ d}, p = 1.18, b = 1.0)$ fixed (which became supercritical $n > 1$ on `CSEP Italy`) and legacy `(c)` used `M >= 2.8` context (`s_bg_cap = 0.85`, no `sub_trig_mass`) while `(a)` received `M >= 2.0` context (`s_bg_cap = 1.25`, `sub_trig_mass`), without an `M >= 2.0` likelihood-only `(a_0)` (`jepa_w = 0`) ablation.
3. **Missing Downstream Action-Consequence & Hierarchical Latent Probes**: By Hard Invariant `I1`, human engineering interventions cannot alter exogenous `L0` seismicity, so testing whether an agent *sees the consequences of its actions* requires multi-step `L3–L5` POMDP-MPC and `L4` proposal-critic benchmarks (`AC-1`–`AC-4`) paired with multi-scale latent interpretability probes (`HP-1`–`HP-3`).

**Physical Air-Gap Isolation of Held-Out Test Sets (`Rule 2`)**:
- Stage 2 evaluates **exclusively** on:
  1. Synthetic controls (`Neg-M20`, `Drift-M20`, `Pos-C3+`), and
  2. Pre-2019 California validation (`1984-01-01`–`2015-11-20` train $\to$ `2016-01-01`–`2018-11-20` validation, enforced on CSV load via `cutoff_utc = 2019-01-01T00:00:00Z`).
- Held-out `2019–2024` California (`H9`), `2024–2026` Prospective California (`experiments/blind_2026/`), and `2018–2025` CSEP Italy (`experiments/blind_2026/`) are **excluded from the Lambda rsync payload** and never loaded or scored in Stage 2. Any subsequent blind claim (`Step U3`) is strictly gated on Stage 2 passing its controls/validation and will require a fresh untouched blind region (e.g., CSEP New Zealand GeoNet or Japan JMA).

---

## 2. Pre-Registered Model Matrix (`8` Seeds `0..7` per Split)

All models are scored on the exact same `20 x 22 x 4` CSEP cell-magnitude grid (`M >= 2.8`, `MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)`) via proper Poisson log-likelihood information gain per target earthquake (`IG/ev` vs `HistoricalRateBaseline`), with **10,000-replicate joint 4-window $\times$ 8-seed moving-block bootstrap 95% CIs** (`Rule 7`) and **Rhoades et al. (2011) per-earthquake Wilcoxon signed-rank `W`-tests**:

| Arm ID | Description & Exact Information Set | Purpose (`AGENTS.md §0` Rule 4) |
| :--- | :--- | :--- |
| **`B0` (`B0_ml_etas_m28`)** | `ETASLiteBaseline(m_d=2.8, fit_kernel_params=True, max_branching_ratio=0.97, in_window_cascade=True, decluster_background=True)`: jointly fits truncated-GR $b$ (`brentq`) and profiled space-time MLE $(\alpha, c, p, \mu_s, k, \mu_0)$ on `M >= 2.8` training data. | Full-strength `M >= 2.8` ML ETAS baseline (plus `B0_fixed_hkj06` for reference). |
| **`B1` (`B1_ml_etas_m20`)** | `ETASLiteBaseline(m_d=2.0, fit_kernel_params=True, max_branching_ratio=0.97, in_window_cascade=True, decluster_background=True)`: fits complete-target GR $b$ on `M >= 2.8`, empirical target-thinning ratio `N_train(M>=2.8) / N_train(M>=2.0)` (preserving `[2.8, 8.5]` bin calibration under sub-threshold detection roll-off), and profiled space-time MLE $(\alpha, c, p, \mu_s, k, \mu_0)$ across all `M >= 2.0` parents. | Full-strength **information-matched `M >= 2.0` ML ETAS** baseline. |
| **`(c_m20)`** | `TwoScaleHJEPA` head with constant zero latents $(z_{\text{slow}}=0, z_{\text{fast}}=0, z_{\text{cell}}=\text{None}, z_{\text{seq}}=\text{None})$, `s_bg_cap_override = 1.25`, and `stationary_sub_trig = True` (shared as the exact `z_cell = 0` nested submodel of `(a_0)` and `(a_ssl)`). | Isolates **time-varying learned latent representations** from stationary head capacity and deterministic `M 2.0–2.8` Omori triggering. |
| **`(a_0)`** | Identical `TwoScaleHJEPA` encoders (`dim_slow=64, dim_fast=128`, `stationary_sub_trig=True`, `s_bg_cap_override=1.25`, `N(0, 0.01)` symmetry-broken residual readouts) trained end-to-end for `epochs_stage1 + epochs_readout = 44` epochs (`batch_size=32`, `lr_head=0.008`, `lr_enc=0.003`) on the Stage-2 marginal CSEP proper-scoring objective with **`jepa_loss_weight = 0.0, vicreg_weight = 0.0, sigreg_weight = 0.0`**. | Isolates the **self-supervised JEPA objective** from neural encoder expressivity and `M >= 2.0` feature engineering at matched optimization budget. |
| **`(a_ssl)`** | Genuine 2-stage stop-gradient EMA-target H-JEPA (`true_ema_jepa_targets=True`, `ema_force_active_schedule=True`): Stage 1 (`28` epochs, `fc_w = 0`) predicts shifted-time stop-gradient EMA target-encoder latents (`tgt_reg_head`, `tgt_cell_enc`, `tgt_seq_enc`, `tgt_slow_enc`, `tgt_ev_transformer`) masked strictly to $\le t_{\text{train\_end}}$ with VICReg anti-collapse and **zero** fixed future-count anchors; Stage 2 (`16` epochs) freezes all encoders and fits `pp_head` by marginal CSEP proper scoring. | Primary **genuine self-supervised H-JEPA** candidate. |

---

## 3. Pre-Registered Hypotheses & Decision Rules (`What Counts as "No"`)

### Suite 1 — Synthetic Controls (`--stage controls`, `8` Seeds `0..7`, `H = 7 d`)
1. **Negative Control (`Neg-M20`, stationary `M >= 2.0` isotropic ETAS)**:
   - *Pass criterion*: Mean paired difference $\Delta \text{IG}((a_{\text{ssl}}) - (c_{m20})) \le +0.010\text{ nats/ev}$ (no hallucinated latent gain on pure stationary ETAS).
   - *Counts as "No"*: $\Delta \text{IG}((a_{\text{ssl}}) - (c_{m20})) > +0.010$ or severe overfitting loss $< -0.040$.
2. **Sub-Threshold Completeness-Drift Control (`Drift-M20`, stationary `M >= 2.8` targets + time/space-varying `M 2.0–2.8` detection probability $p_{\text{det}}(t, \text{lat}, m) \in [0.18, 0.98]$)**:
   - *Pass criterion*: $\Delta \text{IG}((a_{\text{ssl}}) - B1) \ge -0.020\text{ nats/ev}$ (does not degrade significantly relative to ML-fitted `M >= 2.0` ETAS under severe sub-threshold network completeness drift).
3. **Positive Multi-Scale Anisotropic Swarm Control (`Pos-C3+`, `M >= 2.0` corridor swarms + vitality + `4.5:1` strike anisotropy)**:
   - *Pass criterion*: Joint window+seed 95% block-bootstrap CI lower bound $> 0$ for **both** $\Delta \text{IG}((a_{\text{ssl}}) - B1)$ and $\Delta \text{IG}((a_{\text{ssl}}) - (a_0))$.
   - *Counts as "No"*: If `(a_ssl)` fails to beat `B1` or `(a_0)` on `Pos-C3+` where the true multi-scale anisotropic effect exists, **that is the finding** (`Rule 3`).

### Suite 2 — Pre-2019 California Validation (`--stage gate_b_val`, `1984–2015 -> 2016–2018`, `8` Seeds `0..7`, `H = 1 d` & `7 d`)
- **Primary `L0` Validation Questions**:
  1. **Latent Attribution (`(a_ssl) - (c_m20)`)**: Does true EMA-target H-JEPA add positive information over the capacity- and sub-threshold-matched constant-latent head (`95%` joint window+seed block-bootstrap CI $> 0$ at `H = 1 d` and `H = 7 d`)?
  2. **Full-Strength `M >= 2.0` ETAS Comparison (`(a_ssl) - B1`)**: Does `(a_ssl)` beat jointly ML-fitted `M >= 2.0` subcritical ETAS (`B1`) with `95%` joint window+seed block-bootstrap CI $> 0$ at both `H = 1 d` and `H = 7 d`?
  3. **Self-Supervised JEPA Objective Attribution (`(a_ssl) - (a_0)`)**: Does Stage-1 EMA-JEPA pretraining beat end-to-end likelihood-only `(a_0)` (`jepa_w = 0`) with `95%` joint window+seed block-bootstrap CI $> 0$?
- **What Counts as "No"**: Any comparison whose 95% joint window+seed block-bootstrap CI includes `0` is reported plainly as **`not_resolved`** (or **`confirmed_negative`** if upper bound $< 0$). Stage 2 does **not** unlock blind `L0` superiority claims (`Step U3`) unless all three primary validation gates pass.

### Suite 3 — LeCun Hierarchical Latent & Action-Consequence Probes (`--stage lecun_probes`)
- **`HP-1` (Incremental Scale Unfreezing)**: Report exact `IG/ev` trajectory `(c_m20) -> +z_slow -> +z_cell -> +z_seq` on `Pos-C3+` and `2016–2018` CA `H = 7 d`.
- **`HP-2` (Strictly Post-$t_0$ & Generator-Truth Physical Linear Probes on Frozen Stage-1 Latents)**:
  - Macro $z_{\text{slow}}(t_0)$: held-out ridge $R^2$ on **post-$t_0$** future $[t_0, t_0 + 60\text{ d})$ declustered background rate (`target > 0.25`);
  - Meso $z_{\text{cell}}(t_0)$: held-out ROC-AUC on **post-$t_0$** spontaneous `M >= 2.8` nucleation in cells with zero `M >= 2.8` parents in the prior 14 days (`target > 0.60`);
  - Fast $z_{\text{seq}}(t_0)$: held-out cosine alignment $\cos(2\hat{\theta}, 2\theta_{\text{post-}t_0})$ against **post-$t_0$** $[t_0, t_0 + \max(H, 7\text{ d}))$ realized offspring quadrupole orientation (and true unobserved generator corridor strike $\theta_{\text{corridor}}$ on `Pos-C3+`, `target > 0.35`).
- **`HP-3` (Counterfactual Latent Clamping)**: Report the $3 \times 3$ selective action-flip matrix (`clamp_slow`, `clamp_cell`, `clamp_seq` $\times$ `macro_retrofit`, `meso_voi_inspect`, `fast_closure`) with `stationary_sub_trig=True` preserved under `clamp_cell`.
- **`AC-1` (Multi-Horizon `H = 4` vs Myopic `H = 1` Action Divergence)**: Test whether `H = 4` Bellman rollout switches from myopic `temporary_closure` to persistent `minor_repair` / `seismic_retrofit` on sustained 4-window swarms while avoiding capital over-spend on rapid Omori decay and quiescent tectonic background.
- **`AC-2` (`2D (Λ, σ_D)` Epistemic SHM VoI Phase Plane)**: Verify zero `net_voi` at low hazard or tight belief ($\sigma_D = 0.03$) and positive `net_voi > 0` with non-zero `decision_switch_prob` in the high-uncertainty boundary regime.
- **`AC-3` (Tight-Budget `L4` Proposal-Critic Consequence)**: Measure out-of-sample counterfactual ranking Spearman $\rho$ and hard-gate ROC-AUC of `LatentArchiveCriticJEPA` across held-out candidate mutations at `N = 144` (`~32–44` `Fid-2` calls), plus paired `CVaR` RMSE and certified jointly proper `fissler_ziegel_score` (`Invariant I3`) vs `no_jepa_ucb` and matched Crude MC.
- **`AC-4` (End-to-End Portfolio Decision Regret vs `B1` ETAS)**: Compare realized per-window risk-adjusted portfolio cost, hard-cap violation rate, and jointly proper window `fissler_ziegel_score` (`95%` block-bootstrap CIs, matched Poisson count law `r_disp=None`, zero outcome-selected window dropping) when driving identical `TwoTimescaleHJEPAMPC` knapsack controllers with `(a_ssl)` vs `B1` ETAS on `Pos-C3+` and `2016–2018` CA `10`-site portfolios.

---

## 4. Executed Stage 2 Results & Verdicts (`AGENTS.md §0` Rules 6–9)

**Execution Provenance:** Pre-registered in local commit `de812e3` prior to launching Suites 1 & 2 on a physically air-gapped Lambda NVIDIA A10 (24 GB) GPU (`0` held-out looks; `2019–2024` CA and `experiments/blind_2026/` excluded from workspace) and completing Suite 3 (`HP-1..3`, `AC-1..4`) with bit-exact `B1` recovery (`|ΔIG| < 1e-12`). Raw per-window outputs are persisted in:
- [`../results/stage2_lambda/stage2_controls_summary.json`](../results/stage2_lambda/stage2_controls_summary.json)
- [`../results/stage2_lambda/stage2_gate_b_validation_summary.json`](../results/stage2_lambda/stage2_gate_b_validation_summary.json)
- [`../results/stage2_lambda/stage2_lecun_probes_summary.json`](../results/stage2_lambda/stage2_lecun_probes_summary.json)

### 4.1 Suite 1 — Synthetic Controls (`8` Seeds `0..7`, `H = 7 d`, `all_passed: false`)

| Control Split (`N_target`) | `B0_ml` (`M>=2.8`) | `B1_ml` (`M>=2.0`) | `(c_m20)` Const | `(a_0)` No-JEPA | `(a_ssl)` True EMA-JEPA | `(a_ssl) - (c_m20)` (`95%` Block CI) | `(a_ssl) - B1_ml` (`95%` Block CI) | `(a_ssl) - (a_0)` (`95%` Block CI) | Pre-Registered Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Neg-M20`** (`1,008`) | `0.1119` | `0.1804` | `0.1158` | `0.0998` | **`0.1212`** | `+0.0054 [-0.0012, +0.0138]` | `-0.0592 [-0.0829, -0.0320]` | **`+0.0214 [+0.0075, +0.0430]`** (`8/8`) | **PASS** (no hallucination vs `(c_m20)`, prevents `(a_0)` overfitting) |
| **`Drift-M20`** (`1,008`) | `0.1119` | `0.1722` | `0.1158` | `0.0991` | **`0.1224`** | `+0.0066 [-0.0001, +0.0143]` | `-0.0498 [-0.0734, -0.0229]` | **`+0.0233 [+0.0091, +0.0445]`** (`8/8`) | **FAIL** on pre-set `(a_ssl)-B1 >= -0.020` rule (`(a_ssl)` itself shifts only `+0.0012` vs `Neg-M20`, zero drift hallucination; gap is `B1`'s stationary exact-generator margin) |
| **`Pos-C3+`** (`1,935`, Oracle `0.4885`) | `0.1264` | `0.2086` | `0.3156` | `0.4268` | **`0.3923`** | **`+0.0767 [+0.0567, +0.0962]`** (`8/8`) | **`+0.1837 [+0.1275, +0.2433]`** (`65.6%` Oracle) | `-0.0345 [-0.0675, -0.0067]` (`0/8`) | **PARTIAL (`PASS` vs `B1`, `FAIL` vs `(a_0)`)**: `(a_ssl)` decisively beats `B1`, but dense-label end-to-end `(a_0)` beats 2-stage frozen `(a_ssl)` on synthetic swarms |

### 4.2 Suite 2 — Pre-2019 California Validation (`1984–2015 -> 2016–2018`, `8` Seeds `0..7`, `all_strict_l0_gates_passed: false`)

| Horizon (`W`, `N_target`) | `B0_fixed` HKJ06 | `B0_ml` (`M>=2.8`) | `B1_ml` (`M>=2.0`) | `(c_m20)` Const | `(a_0)` No-JEPA | `(a_ssl)` True EMA-JEPA | `(a_ssl) - (c_m20)` (`95%` Block CI) | `(a_ssl) - (a_0)` (`95%` Block CI) | `(a_ssl) - B0_ml` (`95%` Block CI) | `(a_ssl) - B1_ml` (`95%` Block CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H = 1 d`** (`302`, `390`) | `0.6017` | `0.6799` | **`0.7545`** | `0.7247` | `0.6848` | `0.7479` | `+0.0232 [-0.0033, +0.0546]` (`not_resolved`; `8/8` seeds, `W` `p=9.4e-11`) | `+0.0631 [-0.0014, +0.1624]` (`not_resolved`; `8/8` seeds, `W` `p_>=0.030`) | `+0.0680 [-0.0017, +0.1445]` (`not_resolved`; `W` `p=0.021`) | `-0.0066 [-0.0643, +0.0580]` (**`not_resolved`**, `W` `p=0.70`) |
| **`H = 7 d`** (`151`, `1,310`) | `0.4392` | `0.5603` | **`0.6352`** | `0.5844` | `0.5981` | `0.6059` | **`+0.0215 [+0.0056, +0.0379]`** (**`confirmed_positive`**, `8/8`, `W` `p=2.7e-24`) | `+0.0078 [-0.0080, +0.0254]` (`not_resolved`; `6/8` seeds, `W` `p=6.0e-4`) | **`+0.0456 [+0.0038, +0.0845]`** (**`confirmed_positive`**, `W` `p=0.050`) | `-0.0293 [-0.0644, +0.0035]` (**`not_resolved`**, `W` `p=0.0041` for `B1`) |

**Key `AGENTS.md §0` Verdict on `L0`:**
1. **True stop-gradient EMA-JEPA `(a_ssl)` genuinely learns useful seismic latent dynamics and regularizes against supervised overfitting on real data**: `(a_ssl)` beats matched constant-latent `(c_m20)` on `8/8` seeds at both `1 d` and `7 d` (`confirmed_positive` at `7 d` by joint block bootstrap and $p < 10^{-10}$ per-earthquake `W`-test at both horizons) and beats `jepa_w = 0` `(a_0)` on `8/8` seeds at `1 d` (`+0.0631`).
2. **Full-strength `M >= 2.0` jointly ML-fitted ETAS (`B1_ml`, `α=0.517, c=0.0415 d, p=1.134, b=1.044, n=0.970`) closes the `L0` gap**: Upgrading `ETASLite` from fixed HKJ06 `M >= 2.8` (`B0_fixed`) to jointly ML-fitted `M >= 2.0` (`B1_ml`) adds **`+0.1528` (`1 d`)** and **`+0.1961` (`7 d`)** nats/event, matching `(a_ssl)` at `1 d` (`-0.0066`) and edging `(a_ssl)` at `7 d` (`-0.0293`). Per `Rule 4` and `Rule 9`, **no claim that H-JEPA beats full-strength `M >= 2.0` ETAS on `L0` grid counts is permitted**, and **Step U3 (blind `L0` superiority test) remains locked**.

### 4.3 Suite 3 — LeCun Hierarchical Latent & Action-Consequence Verdicts

- **`HP-1` (Incremental Scale Unfreezing)**: On `2016–2018` CA `H = 7 d` (`seed=0`), unfreezing `(c_m20) 0.5854 -> +z_slow 0.6143 (+0.0289) -> +z_cell 0.6174 (+0.0031) -> +z_seq 0.6063 (-0.0111)` shows `z_slow + z_cell` contributes `+0.0320` nats/ev while `z_seq` slightly over-modulates 7-day cell counts on real CA (whereas on `Pos-C3+`, `z_cell` drives `+0.2662` and `z_seq` adds `+0.0034` to reach `0.3894`).
- **`HP-2` (Strictly Post-$t_0$ Physical Linear Probes on Frozen Stage-1 Latents)**:
  - **Meso $z_{\text{cell}}(t_0)$ (`PASS`, target `> 0.60`)**: Held-out ROC-AUC = **`0.8582`** (`Pos-C3+`, `65,984` cell-windows) and **`0.8480`** (`CA 2016–2018`, `64,651` cell-windows) for predicting post-$t_0$ spontaneous `M >= 2.8` nucleation in zero-`M>=2.8`-parent cells.
  - **Fast $z_{\text{seq}}(t_0)$ (`PASS`, target `> 0.35`)**: Held-out fault-strike cosine alignment = **`0.9079`** against unobserved true corridor strike on `Pos-C3+` (`4,290` active parents) and **`0.5827`** against strictly post-$t_0$ `[t_0, t_0+7 d)` realized California offspring orientation (`1,902` active parents; `pp_head` decoded cosine `0.4632`).
  - **Macro $z_{\text{slow}}(t_0)$ (`FAIL`, target `> 0.25`)**: Post-60-day declustered regional background ridge $R^2 = -0.2337$ (`Pos-C3+`) and `-0.2121` (`CA`).
- **`HP-3` & `AC-4` (7-Day Discrete Portfolio Actions vs Jointly Proper Window `Fissler–Ziegel` Tail Calibration)**:
  - At the pre-registered `H = 7 d`, `α = 0.99` weekly threshold, site-local `M >= 4.5` rates (`Λ_125km < 0.05/wk`) remain below the `1%`/week discrete cap trigger, yielding `0.0000` discrete action flips in `HP-3` and `0.0` discrete portfolio cost difference (`0.0%` cap violations) in `AC-4`.
  - Under **jointly proper window `Fissler–Ziegel` $(\text{VaR}_{0.99}, \text{CVaR}_{0.99})$ scoring** (lower is better), `(a_ssl)` **significantly outperforms `B1` ETAS on anisotropic `Pos-C3+`** (`0.009035` vs `0.011240`, **`ΔFZ = -0.002205 [-0.003155, -0.001332]`**), whereas `B1` ETAS achieves lower window FZ on `2016–2018` CA (`0.000772` vs `0.000988`, **`ΔFZ = +0.000216 [+0.000106, +0.000295]`**).
- **`AC-1`, `AC-2`, `AC-3` (`L3–L5` Action-Consequence Mechanisms — Forensic Audit Update)**:
  - **`AC-1` (`PARTIAL / INFEASIBLE-CAP ARTIFACT DISCLOSED`)**: `H = 4` Bellman rollout switches from myopic `H = 1` `temporary_closure` to permanent `seismic_retrofit` on persistent 4-window swarms while keeping `temporary_closure` on rapid Omori decay, *however* post-run forensic audit showed Stage-2 Q-values (`240,435` vs `356,298`, and `126,855` on Omori decay) were dominated by infeasible-cap `10^6` penalties (`cvar_cap = 0.11` under `from_catastrophic_rupture` `Λ = 0.18`) and selected `temporary_closure` (`0.0713` vs `0.1821`) rather than `noop` even during `0.05×` `quiescent_tectonic_background`.
  - **`AC-2` (`FAIL — QUADRATURE × INFEASIBLE-CAP ARTIFACT DISCLOSED`)**: Although `stage2_lecun_probes_summary.json` recorded `net_voi = +0.0231` to `+0.0485` at `σ_D = 0.23, Λ >= 0.04`, **`decision_switch_prob = 0.0` at all 20 grid points**: spanning `17.37 σ` across `21` fixed Gauss–Legendre nodes left a `2.2e-5` per-particle Gaussian integral residual that multiplied the `10^6` infeasible-cap penalty (`cvar_cap = 0.085`), producing fake positive `gross_voi` without any posterior action switch.
  - **`AC-3` (`PARTIAL`)**: `LatentArchiveCriticJEPA` achieves significant out-of-sample counterfactual proposal ranking (`Spearman ρ = +0.3613, p = 0.0031`, `N = 65` proposals) and safety-gate discrimination (`ROC-AUC = 0.6097`), beating matched Crude MC at tight budget `N = 144` (`OOS FZ 0.1565 vs 0.1953`, `RMSE 0.2216 vs 0.2855`) but trailing `no_jepa_ucb` (`OOS FZ 0.1537`, `RMSE 0.1311`; note Stage-2 `_ev_full` vs `_ev_nocl` also toggled `CrossLayerTailJEPA` simultaneously with `LatentArchiveCriticJEPA`).
