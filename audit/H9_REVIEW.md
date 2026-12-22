# Review of `kurt/jepa-beats-etas-h9`: does H-JEPA beat ETAS?

Sreenath Vemula, 18 December 2026, with Claude Opus 5.5 (read-only checking agents on a separate account; every
finding below was re-checked against the code, the saved results or the cited paper before it was written here).
Branch reviewed: `kurt/jepa-beats-etas-h9` at 74296e2. This branch (`sreenath/h9-review`) adds the fixes in §6.

## Summary

**No: on the evidence in the branch, H-JEPA does not beat ETAS.** The rebuilt ETAS-type kernel is good work and
is implemented correctly. But the reported gain over "ETASLite" is a gain of that kernel over a *reduced* ETAS
baseline, and the learned JEPA latent adds nothing that can be told apart from noise.

| 2019–2024, 154 windows, 8 seeds, nats per event | 1 day | 7 days |
|---|---|---|
| Full model (a) − ETASLite (d) | +0.146 | +0.278 |
| Kernel alone (c), latent held constant − ETASLite (d) | +0.142 | +0.289 |
| **Learned latent: (a) − (c)** | **+0.0042** | **−0.0111** |
| (a) − (c), 95% block bootstrap over test windows and seeds | [−0.0040, +0.0142] | [−0.0251, +0.0056] |

(Look #1, `h9_decomposed_1984_s7_lam085_2019_2024.jsonl`; recomputed from the per-window log-likelihoods, all
numbers match the branch's own table.)

- About 97% (1 day) and over 100% (7 days) of the gain over ETASLite is already in the kernel (c).
- The latent's +0.0042 at 1 day has a t-interval over seeds that excludes 0, but that interval holds the test
  catalogue fixed. Resampling the test windows as well gives an interval that includes 0. At 7 days the latent
  is worse than its own kernel on the pre-registered Poisson score.
- Two more 2019–2024 runs in the branch (training from 2006, `h9_decomposed_locked_2019_2024.jsonl` and
  `h9_decomposed_repo2006_w020_2019_2024.jsonl`) are not in the paper's table. In both, (a) − (c) is negative at
  both horizons (for example −0.0024 and −0.0189 for the "locked" one).
- In these runs the scored forecast depends on the learned representation only through a 4-D latent computed from
  hand-built regime summaries; the event transformer and slow encoder, which carry the main JEPA losses, have no
  path to it (§3).
- ETASLite leaves out the aftershocks triggered inside the forecast window. In the Look #1 7-day windows it
  forecasts 7.6 events per window on average; 20.7 were observed, and kernel (c) forecasts 14.7.

So "beats ETAS" meant "a complete ETAS-type kernel beats a first-generation-only ETAS". **In a pre-registered
comparison with ETASLite made complete (in-window cascades, declustered background; §7–8), the gain over ETASLite
is no longer resolved: (a) − complete = +0.026 nats/event (95% [−0.016, +0.078]) at 1 day and −0.050
([−0.129, +0.079]) at 7 days. "H-JEPA beats ETAS" is therefore not supported; the data do not show that it is
worse either.** The 7-day sign depends on the Ridgecrest window alone (without it, +0.048; an outcome-selected
check, quoted only to show that the sign means little). This baseline still keeps α, c, p and b at HKJ06 values.

## 1. What is correct

- **The rebuilt kernel.** The per-parent HKJ06 power-law kernel (Eqs. 17, 19), its exact cell integrals, the
  Omori–Utsu density and CDF, the magnitude density (Baker 2022 Eq. 3.19), and the in-window cascade (the renewal
  equation of Helmstetter & Sornette 2002, solved numerically) were checked against the papers and numerically:
  the kernel integrates to 1 over the plane, the closed-form rectangle masses match 2-D quadrature to 12 digits,
  and the cascade solver, which the complete ETASLite in this branch reuses, matches an independent branching
  simulation (§6, `tests/test_etaslite_complete.py`).
- **The 365-day, 2,048-event parent history** fixes the old cap that lost 55–70% of the triggered rate in large
  sequences (earlier audit item E7).
- **No data leakage was found.** Every input at issue time t0 (event tokens, parent buffer, long history,
  excitation, regime context) uses only events before t0 (`searchsorted(..., side="left")`); targets enter only
  training losses; the ETAS anchor, the warm start, the observed-M_max floor and the reference Poisson rate use
  training years only. (Checked by reading `MultiScaleCatalogDataset`, `hjepa_eval.py` and `fit_etas_anchor`.)
- The branch's own text reports the 97% attribution and the 7-day loss. The problem is the headline, the branch
  name and the scores added afterwards, not hidden numbers.

## 2. Why the gain over ETASLite is not a gain over ETAS

ETASLite (`src/cvar_psha/eq_jepa/baselines.py`, from the earlier audit) forecasts with HKJ06 Eq. 9 directly:
background plus the *direct* offspring of past events. HKJ06 itself says this "may significantly underestimate the
number of earthquakes", because events triggered by not-yet-observed events inside the window are missing
(`Literature_MD: 2006 - Helmstetter - Comparison of Short-Term and Time-Independent Earthquake Forecast Models for
Southern California.md#L151-L155`); HKJ06 compensates with effective parameters fitted on the forecast likelihood.
ETASLite does neither: its parameters are point-process maximum-likelihood values and its forecast has no cascade.
Kernel (c) is scored with the full cascade. Two smaller differences: ETASLite's background map is the histogram of
all events (aftershocks included), whereas HKJ06 Eq. 14 uses a declustered map (HKJ06 L29, L69; HKJ06 L289 notes
this matters little for short-term forecasts); and ETASLite fits only μ_s and k, with α, c, p and b fixed at HKJ06
values, while (c) learns n, α, c, p, b and its background terms.

## 3. The JEPA part

- **In the H9 runs the scored forecast sees the learned representation only through the 4-D regime latent
  z_reg, and z_reg is not computed by the JEPA encoders.** The warm start calls `fit_etas_anchor`, which switches
  the head to its decomposed form (`etas_decomposed_active`). In that form the rates, the background map and the
  b-value read the latents only through `u_reg = tanh(regime_proj(z_reg))` (`model_hjepa.py` lines 1961–2068 and
  `grid_rates`); `disp_r(z)` feeds only the negative-binomial count term, which the binned Poisson scores do not
  use. z_reg is produced by a small MLP (`reg_zone_temporal`, `reg_head`) from the hand-built causal regime
  summaries (16 zones × 6 look-back scales × 3 channels), not by the event transformer or the slow encoder. The
  transformer and slow encoder are trained with the JEPA losses but have no path to the scored forecasts (the
  regime encoder that produces z_reg is trained by the regime-prediction loss described below). Model (a) therefore
  differs from (c) by a time-varying 4-D function of engineered rate summaries, plus head parameters that are
  fitted separately in the two models; this is consistent with the tiny (a) − (c) differences.
- **The "4-D VIB" latent is not a variational information bottleneck.** `reg_head` is a deterministic
  `nn.Linear`; there is no stochastic encoder and no KL rate term (compare Kingma & Welling 2014, App. B). z_reg is
  constrained by its dimension, an L2 penalty `0.06 * z_reg^2`, `tanh` in the head and `regime_modulation_penalty`.
- **The regime "JEPA" objective is supervised forecasting.** Its target is a *fixed* QR projection
  (`reg_tgt_anchor`: global rate, N–S, E–W, quadrupole) of hand-built future counts (16 zones × log background rate,
  background share, log triggered rate on [t0, t0 + max(H, 28 d))), plus 0.2 × a small EMA MLP. In I-JEPA/BYOL the
  target is the latent of a learned EMA encoder; here the EMA copy of the regime encoder never enters the target.
  So even a positive latent effect would be evidence for an auxiliary count-forecasting target, not for JEPA.
- **The EMA "small-sample fix" changes nothing in the reported runs.** The rule lowers τ_base only when the
  number of steps K < 1250. Look #1/#2 have K = 28 × ⌈1821/32⌉ = 1596 and the ablations K = 1456, so τ_base stays
  0.992; the "naive fixed EMA" ablation reproduces the full model to every printed digit. The quoted
  ∏τ_k ≈ 0.54 at K = 308 is 0.29 with the cosine ramp (0.084 with constant τ).
- **The "−0.0814 Stein/Akaike tax"** is not derived. The formula d_eff/(2N) gives nats *per window*; with the 192
  dimensions named in the text and N = 337 windows it is 0.285 per window. 0.0814 would need d_eff ≈ 55 per
  window, and no conversion to "per event" is given; the paper does not state d_eff.
- **The "frozen pure-JEPA probe" (JEPA-1)** removes the point-process likelihood in stage 1, but stage 1 still fits
  the future-count target above, and stage 2 refits the whole point-process head (background, Hawkes, b-value,
  mixture, regime readout), not a readout probe.
- The branch's own ablations (4 seeds, 2016–2018 validation, no intervals) are mixed: against (c), the model
  trained **without** the JEPA loss beats the full model at 7 days (+0.0064 vs +0.0037), the full model beats it
  at 1 day (+0.0003 vs −0.0027), and the two-stage probe is best at both (+0.0028, +0.0065). All are within a
  few thousandths of a nat per event of zero.

## 4. Use of the test years and statistics

- **The "locked" order cannot be verified.** `validation_locked_choice.json`, all three "Look #1" test files, the
  Ridgecrest window analysis (`forensic_ridgecrest_w13.py`) and the tectonic-floor validation first appear together
  in commit ee5973c (16 Dec 2026, 19:32 −0800); git cannot show which came first. Look #2 follows in b47c29d.
- **2019–2024 has been scored at least eight times**: E2, E2b, C1 and C3 of the earlier audit (pre-registered runs
  that I approved; EXPLORATION.md counts C3 as two looks, and earlier exploratory F2 variants were also scored on
  these years), Kurt's three Look #1 runs and Look #2. The run pre-registered in §7 adds one more. Nothing is
  tuned on it, but its motivation, the ETASLite under-forecast (7.6 vs 20.7 events per window), is itself a
  test-year observation.
- **The two 7-day scores that turn the result positive were added after the test results and are not valid
  evidence.** The "equal-window proper score" (LL_a − LL_c)/max(N_w, 1) divides each window's difference by its
  observed count and is improper: under a Poisson truth with mean 13 its expected value is maximised by forecasting 11.9, so it
  rewards the lower forecaster; in the Ridgecrest window the log-likelihood difference corresponds to a rate
  ratio (a)/(c) of 0.965. The "Invariant I2 NB cluster score" is not
  a negative-binomial likelihood (both models issue Poisson cell rates); it down-weights the one window chosen
  because it had the most events (Ridgecrest, w = 13) from 1,130 to about 16.5.
- **The "CSEP W-test" is not the W-test.** Rhoades et al. 2011 (§2.4) apply the Wilcoxon signed-rank test to
  per-earthquake log-rate differences X_i − Y_i against (N̂_A − N̂_B)/N. The code ranks 154 per-window differences
  against 0 and reports one-sided p; the windows are serially dependent. Savran et al. 2020, which is cited for
  it, contains no W-test. Rhoades et al. 2011 also advise accepting a model only when the T- and W-tests agree; at
  7 days the pooled Poisson score is negative.
- **Two printed numbers do not match the saved results** (`COMPREHENSIVE_WORK_EXPLANATION.md` and `main.tex`,
  Look #1, 7 days): "excluding w = 13" is printed as [+0.0001, +0.0047] but the data give [−0.00003, +0.0048]
  (not resolved; seed 1 is −0.0034); the equal-window value is printed as +0.0032 [−0.0037, +0.0100] but is
  +0.0057 [−0.0003, +0.0117].
- The 1-day test scores 1 day in 14 (281 earthquakes in total; 44 of 154 windows are empty). In window counts,
  (a) beats ETASLite in only 69 of the 154 one-day windows.

Smaller items: the moment-rate target (7.70e18 N·m/yr, the 2006–2018 rate) lies outside its own hinge band for the
1984–2018 runs (observed 1.40e19); the cache key of `hjepa_eval.py` ignored the catalogue; the completeness
magnitude is computed as a feature but targets are not cut at m_c(t) (HKJ06 Eq. 15–16); the documentation cites
`hawkes_volterra.py` and `catalog_1981.py`, which do not exist.

## 5. Literature used for this review

All in `Literature_MD`: HKJ06; Helmstetter & Sornette 2002; Helmstetter et al. 2007; Ogata 1988, 1998; Ogata &
Zhuang 2006; Zhuang et al. 2002; Zechar et al. 2010; Rhoades et al. 2011; Savran et al. 2020; Nandan et al. 2019;
Kagan 2010; Hawkes 1971, 1974; Field et al. 2017; Baker 2022; Havskov 2010; Assran et al. 2023 (I-JEPA); Grill et
al. 2020 (BYOL); Bardes et al. 2022 (VICReg); Balestriero & LeCun 2025 (LeJEPA); Kingma & Welling 2014. Not in the
library: Alemi et al. 2017 (VIB; the code has no stochastic encoder, so the standard definition sufficed),
Woessner & Wiemer 2005, Utsu et al. 1995, Kagan & Jackson 1991, Akaike 1973/74; none affects the conclusions.

## 6. Changes in this branch

1. **ETASLite is now a complete ETES forecast** (`baselines.py`; defaults on, the old behaviour with
   `in_window_cascade=False, decluster_background=False`). **The default changes**: every caller that builds
   `ETASLiteBaseline(grid)` now gets the complete version (`hjepa_validation.py`, `run_nextgen_jepa_experiments.py`,
   `run_jepa_and_agent_ablations.py`, `results/l0_l3/iter2/scripts/step1_forecasts.py`, and `hjepa_eval.py etas`
   unless `F2_ETAS_MODE=legacy`). Stored results are unchanged; reproducing a stored "ETASLite" number needs the
   legacy flags. The EM now reports `converged` and warns if it stops at `max_iter`.
   - in-window cascade: N = μ_s μ_0 ∫₀^Δ W + k Σ_i 10^{α(m_i−m_d)} Ψ_i, with W from the renewal equation (the same
     solver as the H-JEPA head) and later generations spread with scale d_i + E[d(m)] (the q = 1.5 kernel is the
     bivariate Cauchy law, so scales add);
   - declustered background: μ_0 estimated in the same EM as the background-responsibility-weighted histogram
     (stochastic declustering, Zhuang et al. 2002).
   - `tests/test_etaslite_complete.py`: against an independent branching simulation, one M5 parent (n = 0.54)
     gives 7.715 (1 d) and 9.943 (7 d) events vs simulated 7.750 ± 0.023 and 9.956 ± 0.032; the legacy forecast
     gives 5.137 and 5.995, matching the simulated first generation (5.159 ± 0.009, 6.018 ± 0.010); a parent 2
     days old is tested too. Background cascades, the Poisson limit and the declustered EM (parameters and map)
     are tested. Limits: the tests check totals, not the cell distribution, and use m_max = 6 to keep the
     simulation variance manageable. Approximations: all later generations use the scale d_i + E[d(m)], and the
     offspring of in-window background events stay in their source cell; with d ≈ 0.5–0.7 km against 45–55 km
     cells both are negligible. The joint EM maximises the likelihood plus the 0.1-per-cell smoothing prior
     (a penalised estimate), as the legacy histogram did. Two existing tests
     that check the first-generation formula now pass the legacy flags explicitly.
2. **Statistics** (`analyze.py`, `forensic_ridgecrest_w13.py`): block bootstrap over test windows and seeds for
   (a) − (c); the per-window Wilcoxon is labelled as such with two-sided p; the equal-window, NB-weighted and
   "excluding the largest window" results are labelled improper, post hoc or outcome-selected. Existing JSON keys
   are kept; the forensic summary was regenerated from the saved results and every earlier number reproduced.
3. **Harness** (`hjepa_eval.py`): the cache key includes the catalogue's checksum, which every run checks; each
   result row stores its settings (catalogue and checksum, start year, strides, horizon, tectonic floor, weights,
   threads, device, commit); `F2_ETAS_MODE` selects the ETASLite variant.
4. **Comments only** (`model_hjepa.py`): the "VIB" latent, the regime target and the EMA rule are described as
   they are; behaviour is unchanged.
5. **Research-integrity protocol for every AI model** (`AGENTS.md` §0, loaded through `CLAUDE.md`, `GEMINI.md`
   and the agent skill): pre-registration, one look at the test years, controls, full-strength baselines and an
   independent skeptical checker.

## 7. Pre-registration: one look at 2019–2024 with the complete ETASLite

Written and pushed before the run (commit dd978e1). Nothing in it was changed after the results were seen.

- **Question.** Do Kurt's stored Look #1 models beat ETASLite once ETASLite includes in-window cascades and a
  declustered background?
- **Baselines.** `complete` (primary): in-window cascade and declustered background. `cascade_only` (secondary,
  for attribution): cascade, undeclustered background. `legacy`: the stored (d), recomputed as a harness check.
  α = 0.8, p = 1.18, c = 0.0035 d, b = 1, m_max = 8 stay fixed (HKJ06 values); μ_s, k (and μ_0 for `complete`) are
  fitted by maximum likelihood on 1984-01-01 to 2019-01-01, depth ≤ 60 km, M ≥ 2.8, the H9 box, from
  `experiments/iter3/california_1981_2024_m2_catalog.csv`.
- **Models.** (a) and (c) of Look #1 (`h9_decomposed_1984_s7_lam085_2019_2024.jsonl`, primary) and (a) of Look #2
  (secondary), from their stored per-window log-likelihoods; nothing is retrained.
- **Windows and scoring.** The 154 H9 test windows (2019-01-01 every 14 days to 2024-11-20), horizons 1 and 7
  days, 20 × 22 cells × 4 magnitude bins, Poisson log-likelihood, as in `hjepa_eval.py`.
- **Harness check, required before any verdict.** The re-implemented scoring must reproduce the stored n_w exactly,
  the stored reference log-likelihoods llb_w to 1e-6, and the `legacy` baseline the stored ETASLite ll_w to 1e-4.
  If it fails, no verdict is reported, only the failure.
- **Metric.** ΔIG per event = mean over seeds of Σ_w (LL_x,w − LL_d,w) / Σ_w N_w.
- **Interval and decision rule.** 95% percentile block bootstrap over test windows (blocks of 4 consecutive
  windows) that also resamples seeds, 10,000 replicates, rng 20261218. "Better" if the interval lies above 0,
  "worse" if below 0, otherwise "not resolved", for each horizon separately.
- **Primary comparison: (a) − `complete`, Look #1, at 1 day and at 7 days** (two intervals). Everything else is
  secondary and descriptive: (c) − `complete` says whether the kernel alone beats the complete ETASLite;
  `cascade_only` attributes the change between cascade and declustering; Look #2 and the `legacy` comparisons are
  for reference.
- **What counts as "no".** If (a) − `complete` is not "better" at a horizon, "H-JEPA beats ETAS" is not supported
  at that horizon. The claim is supported for this baseline only if (a) − `complete` is "better" at both horizons;
  if at one only, the result is stated for that horizon only. Even then it is limited to "beats an ETAS with α, c,
  p and b fixed at HKJ06 values": α = 0.8 is an HKJ06 *effective* value (fitted on the 1-day forecast likelihood,
  partly compensating for the missing cascade), so this baseline does not yet meet rule 4 of `AGENTS.md` §0 (fitted
  parameters). A fully fitted ETAS and new test data are still needed for "beats ETAS".
- **Edge cases.** If a fitted branching ratio n ≥ 1, the cascade is undefined and that baseline gets no verdict.
  If the EM stops at max_iter without converging, that baseline gets no verdict. Either outcome is reported as
  such. If `legacy` fails the harness check, there is no verdict at all.
- **Controls** (`etas_complete_eval.py synthetic`, results in `results/etas_complete_synthetic_controls.json`),
  run before this commit; see §7.1. Pass rule: positive control (simulated ETES, n ≈ 0.45) — `complete` beats
  `legacy` at 7 days in every seed (block-bootstrap interval above 0) and its forecast/observed count ratio is
  closer to 1 than legacy's; negative control (simulated Poisson) — fitted n < 0.05 and |`complete` − `legacy`|
  < 0.005 nats per event. Honest note: this rule was written while the controls were running, after 4 of the 12
  control results had been printed.
- This is a single run. Its output, whatever it is, is reported in §8 in a later commit.

### 7.1 Control results (simulated catalogues, before any real-data run)

Three simulated catalogues per control (`sim_etas.py`, 1996–2024, regime off; seeds 11–13), fitted on 1996–2018
and scored on the 154 H9 test windows. In the positive control the true branching ratio is n = 0.10 × 4.544 =
0.454.

| Control | H | complete − legacy, nats/event (seeds 11, 12, 13) | Block bootstrap | Forecast/observed, complete | Forecast/observed, legacy | Fitted n |
|---|---|---|---|---|---|---|
| Positive (ETES) | 1 d | +0.094, +0.046, +0.046 | not resolved ×3 | 0.95, 1.08, 1.18 | 0.71, 0.80, 0.87 | 0.455, 0.452, 0.467 |
| Positive (ETES) | 7 d | +0.070, +0.107, +0.107 | better ×3: [+0.027, +0.114], [+0.073, +0.140], [+0.051, +0.151] | 1.08, 0.99, 1.02 | 0.74, 0.69, 0.69 | same |
| Negative (Poisson) | 1 d | 0, 0, 0 | — | 1.11, 1.06, 1.14 | identical | 0.000 ×3 |
| Negative (Poisson) | 7 d | 0, 0, 0 | — | 0.96, 1.03, 1.02 | identical | 0.000 ×3 |

**Both controls pass the rule.** The fitted n recovers the true 0.454. Note: at 1 day the complete version is
better in all seeds but not resolved, and in one seed its forecast/observed ratio (1.18) is farther from 1 than the
legacy one (0.87); 1-day windows hold few events.

## 8. Results of the pre-registered run

Run once at commit dd978e1 after it was pushed (pushed 23:34 JST on 18 Dec; output written 00:18 on 19 Dec;
`etas_complete_eval.py test`, 44 min on one CPU); output in `results/etas_complete_2019_2024.json`. That run did
not record its commit, bootstrap settings or the fitted background map; a `provenance` entry was added to the JSON
afterwards (marked as such), and the script now records these for future runs.

**Harness check: passed.** The re-implemented scoring reproduces the stored n_w exactly and llb_w to 3e-14; the
legacy ETASLite reproduces the stored (d) per-window log-likelihoods to 1.2e-12; the windows of (a) and (c) are
identical. **Fits** (1984–2018, 31,226 events; EM converged in every case): legacy and cascade_only μ_s =
0.6115/day, k = 0.1724, n = 0.783; complete μ_s = 0.6041/day, k = 0.1731, n = 0.786.

| 2019–2024, 154 windows | 1 day | 7 days |
|---|---|---|
| IG per event, ETASLite legacy / cascade_only / complete | 1.586 / 1.626 / 1.706 | 0.294 / 0.641 / 0.623 |
| IG per event, H-JEPA (a) / kernel (c), Look #1 | 1.732 / 1.728 | 0.573 / 0.584 |
| Mean forecast per window: legacy, complete, (a), (c) (observed) | 1.27, 2.25, 1.94, 2.02 (1.82) | 7.63, 16.56, 14.56, 14.70 (20.71) |
| **Primary: (a) − complete** | **+0.026 [−0.016, +0.078], not resolved** | **−0.050 [−0.129, +0.079], not resolved** |
| (c) − complete | +0.022 [−0.017, +0.069], not resolved | −0.039 [−0.107, +0.078], not resolved |
| Look #2 (a) − complete | +0.027 [−0.015, +0.078], not resolved | −0.048 [−0.125, +0.083], not resolved |
| (a) − cascade_only | +0.107 [+0.033, +0.187], better | −0.068 [−0.187, +0.127], not resolved |
| (a) − legacy (the stored comparison) | +0.146 [+0.044, +0.231], better | +0.278 [+0.122, +0.353], better |

(nats per event; 95% block bootstrap over test windows and seeds.)

**Verdict under the pre-registered rule: (a) − complete is not "better" at either horizon, so "H-JEPA beats ETAS"
is not supported.** Neither interval excludes 0, so the data also do not show that H-JEPA is worse. Completing
ETASLite removes 82% of the 1-day gap (+0.146 → +0.026) and the whole 7-day gap (+0.278 → −0.050, not resolved).
The kernel alone (c) is in the same position. Sensitivity (outcome-selected, not evidence either way): the 7-day
sign is set by the Ridgecrest window, which contributes −260 nats to the seed-averaged (a) − complete sum; without
it the 7-day value is +0.048. Without the largest 1-day window (w = 36) the 1-day value is +0.042.

Observations outside the decision rule: the in-window cascade is what matters at 7 days (IG 0.294 → 0.641);
declustering the background helps at 1 day (1.626 → 1.706) and costs a little at 7 days (0.641 → 0.623). Every
model still under-forecasts the 7-day counts on average, mostly because of the Ridgecrest window. The complete
ETASLite keeps α, c, p and b at HKJ06 values; a fully fitted ETAS was not tested.

## 9. What would support "H-JEPA beats ETAS"

1. A full-strength ETAS baseline: in-window cascades (or HKJ06 effective parameters), declustered background, and
   α, c, p, b fitted on the training years.
2. The claim made for the component that is new: the learned latent against the same model with a constant latent
   (c), with intervals that resample the test windows.
3. A JEPA objective that is self-supervised in the sense claimed, or a description that says what it is.
4. A test on data nobody has looked at: post-2025 California seismicity or another region (the branch's Blind
   Gate C pre-registration points in this direction), under the protocol in `AGENTS.md` §0.
