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
