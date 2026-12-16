# Implementation audit: cvar-psha-bandit, branch `filippo` (commit bf09012)

16 Dec 2026. Scope: every module in `src/cvar_psha` (about 17,000 lines) plus the gate tests, checked against the primary literature in Literature_MD. Six Opus 5.5 reviewers (high effort, literature-kg MCP) did one layer each. I then re-checked the high-impact findings myself by reading the code and, where possible, by running an independent numerical test. Nothing in the repository was changed.

## Summary: what was wrong

Status key:
- **Fixed**: fixed on branch `audit-fixes` and checked against an independent truth.
- **Measured**: a design question, answered with exploratory experiments (§6.4, `Exploration.md`).
- **Open**: needs the authors' decision.

Every finding in this table was checked by me, either numerically (§2, §6) or by reading the baseline code at the cited lines.

| # | Layer | What was wrong | Effect | Status |
|---|---|---|---|---|
| 1 | L0 | M_max not identified: the truncated-GR likelihood had no m ≤ M_max indicator (V15) | Fitted M_max went to the 6.5 lower bound, below the observed M7.2 | Fixed (fits 7.20) |
| 2 | L0 | Spatial normaliser computed with coarse quadrature but called "exact" (V10) | Normaliser off by 0.001–2.7×; the likelihood could be gamed | Fixed (within 5e-5) |
| 3 | L0 | Seismic moment missing the 10^9.1 factor (V5) | Moment input channel was effectively zero | Fixed |
| 4 | L0 | Hawkes history capped at the last 96/256 events, which drops the mainshock (F04) | Lost 93% of the triggered rate in sequences | Partly fixed: mainshock kept; the cap still loses 55–70% |
| 5 | L0 | H9 information gain scored on different event sets; stationary baseline rate wrong (F03, F07) | The H9 gate was not a real information gain | Fixed in the script (not rerun) |
| 6 | L0 | S-test null from a hand-tuned simulator, not from the forecast (F01) | Test is lenient | Open |
| 7 | L0 | Moment-rate target includes the test period (F08) | Leakage; the old 1.26e19 was also 1.6× the catalogue's own release | Fixed: 7.70e18 from 2006–2018 |
| 8 | JEPA | JEPA loss ≤ 0.031, added at weight 1 to a likelihood summed over ~256 bins (V4) | The latent is a supervised rate regressor, not a JEPA | Measured (§6.4): in EQ-JEPA v1/v2, weights 0 and 1 give identical results. This does not apply to H-JEPA, where the term matters. |
| 9 | JEPA | Short-term skill comes from a fixed ETAS kernel, not the latent (F2) | H9 "JEPA beats ETAS" is not supported without an ablation | Measured (§6.4): at the repo's weight, H-JEPA loses to its own kernel in every setting. Tuned: on par at 7 days (not resolved). At 1 day both repo and tuned versions are **worse** than the kernel and far worse than fitted ETAS (pre-registered, §6.4). The positive control fails. |
| 10 | JEPA | v2 samples one lognormal with averaged parameters, not the magnitude mixture (F4) | CVaR −10% biased | Fixed: −10.6% → +0.3% |
| 11 | JEPA | Windowed mixture weights are biased (F5); background sampling does not match its IS weight (F22) | Biased IS | Fixed: background sampling bias z = −329 → within ±1 |
| 12 | JEPA | ETASLite baseline mis-specified; no held-out train/test split (F19, F20, F23) | Comparisons against the baseline are unfair | Fixed: ETAS fit recovers known parameters; split by time |
| 13 | L2 | GMM was invented, not BSSA14 (V12, V14) | Vs NGA-West2: PGA 0.08–0.94×, 3 s up to 19× | Fixed (OpenQuake BSSA14, within 0.06%) |
| 14 | L2 | iid site residuals: no between-event term, no spatial correlation (V8) | Portfolio VaR/CVaR 6–7% too low | Fixed |
| 15 | L2 | Duration scaling never reaches L3; 10 s records cut M ≥ 7 shaking (F2–F4) | Long-duration effects missing | Open |
| 16 | L2 | Deterministic phases; band calibration misses Sa(T1); "exact" ground truth biased at rare levels (F6, F7, F17) | Not a stochastic ground-motion model | Open |
| 17 | L3 | Frame NLTHA solver: joint rotations slaved after yielding; hinge ends clipped separately | Storey strengths 13–66% too high; collapses missed (OpenSees 3/8, 7/8, 7/8 vs repo 0, 1, 2) | Fixed: matches OpenSees (same collapse counts, drift within about 1%) |
| 18 | L3 | Collapse ductility discontinuous in α (V9) | A retrofit could lower capacity | Fixed |
| 19 | L3 | Fast fidelities F0/F1 not tied to the frame's capacity | Collapse rate off by 0.02–8× vs the ModIMK reference | Open (redesign) |
| 20 | L3 | Repo hinge model softens from first yield, with no hardening or capping | Collapse median 0.94 g vs 1.17 g from ModIMK (−20%) | Open |
| 21 | L3 | Fidelities use different ductility definitions; MDOF energy overcounted; conformal bound in-sample; "exact" MFIS not exact (F5, F8, F9, F13–F15) | Overstated claims | Open |
| 22 | L3 | G16 test tolerance too tight for float32 (V11) | Test failed | Fixed |
| 23 | L4 | PSIS: sign error in the Pareto fit (V1) | k̂ always negative; the reliability diagnostic could never fail | Fixed |
| 24 | L4 | IS draws clipped to the bounds but weighted as unclipped (V2) | P(Y>v) +95% to +207%; G-PMC hazard curves 1.6–2× too high | Fixed |
| 25 | L4 | True CVaR passed into JEPA-CVaR and CVaR-CPO (V3) | Methods saw the answer | Fixed |
| 26 | L4 | Continuous experiment crashed with NaN (V16) | Results not reproducible | Fixed |
| 27 | L4 | Reported CVaR used the true VaR; "variance" was trajectory variance (F4, F5) | Errors hidden: JEPA v2 −10% and CEM +37–41% only appear once VaR is estimated | Fixed; methods still adapt toward the true VaR (open) |
| 28 | L4 | CEM ignored the likelihood ratio (F3) and collapses onto one branch | CVaR +37–41% once VaR is estimated | Ratio fixed; defensive mixture needed (open) |
| 29 | L5 | CVaR "hard constraint" was a fixed soft penalty (V6) | Cap broken in 4 of 16 test cases | Fixed |
| 30 | L5 | CVaR taken of the conditional mean loss (V7) | CVaR understated; P(collapse) ≈ 0 | Fixed |
| 31 | L5 | Inspection risk understated; budget exceeded 2× in expectation (F5, F6) | Wrong actions chosen | Fixed |
| 32 | L5 | L4 output never reaches L5; epistemic term dropped; one-step greedy "MPC"; no damage accumulation; no ESS/CI (F3, F7–F9) | Pipeline not end to end | Open |

**What was correct:**
- the SDOF integrator (V13, checked against an independent Newmark integrator);
- the Omori/renewal and ETAS likelihood maths;
- the NB likelihood;
- the closed-form lognormal VaR/CVaR;
- the Fissler–Ziegel formula;
- the L5 Bayes updates.

**Conclusions that change:**
- JEPA-CVaR v2 was −10% biased; after the fix it is unbiased (+0.3%). v1 has 10× the error of plain Monte Carlo.
- H-JEPA's JEPA weight (hard-coded 0.20) was badly chosen. Tuned on validation years it gains +0.16 IG on the test period, but its advantage over its own ETAS kernel is not resolved. At a 1-day horizon a properly fitted ETAS model is far ahead (§6.4).
- On the continuous and spatial problems no adaptive method clearly beats plain Monte Carlo. On the logic-tree problems the bandit methods do (1.3–4× lower error).
- Ranking methods by "distance to q*" is the wrong yardstick for CVaR.
- Every trained-model number must be regenerated after the fixes: learned M_max, log-likelihoods, information gains, SeisGNO targets.

**Your pipeline (the reference):** two numerical settings to change.
- Analyse at dt ≈ 0.005 s, not 0.02 s: at 0.02 s the collapse median is 31% low.
- Use a 1–2 mm pushover step: the default gives μT = 1.29 instead of 7.65.


## 1. What the tests do and do not show

- **16 of 17 tests pass.** G16 fails: it expects slope 1.0 to 5 decimals and gets 0.99998, which is float32 rounding at 1e-6 g inputs.
- Passing does not validate the science. Most gates compare the code with itself (telescoping additivity, permutation invariance, clamps that equal their own bounds, an RNG that is never used). Only a few compare with an independent truth: G22 (200k-sample Monte Carlo), the NB Poisson limit and PMF normalisation, and Monte Carlo branching vs the Volterra mean.
- There are no tests for PSIS, the Fissler–Ziegel score, `weighted_quantile`, `OnlineCVaRTracker`, the CEM baseline, the bandit/AIS weights, EMA/SIGReg/VICReg, `data.py`, `train.py` or `baselines.py`.

## 2. High-impact findings I verified myself

| # | Finding | Where | How verified | Effect |
|---|---|---|---|---|
| V1 | **PSIS shape fit has a sign error.** k is the negative of Vehtari's k; σ comes out negative and is clamped to 1e-12. | `core/psis.py:61-78` | On GPD samples with true k = 0.2, 0.5, 0.7, 0.9, 1.2 the code returns k̂ = −2.29 … −2.71 every time. | The "reliable" diagnostic never fails, so gate G11 (k̂ < 0.5) cannot fail. Weights are truncated, not Pareto-smoothed. |
| V2 | **Clip-then-weight importance sampling is biased.** Proposal draws are clipped onto the truncated prior's bounds, then weighted by the proposal density at the clipped point. The defensive component samples the truncated prior but uses an untruncated Gaussian density. | `methods/gpmc_ais.py:59-69`, `continuous_env.py:362-370`, used by `hazard_curve.py` | In the repo's own continuous environment (true P(Y>v) = 0.00100 from 400k plain draws): default proposal puts 47% of draws on a bound and estimates **0.00201 (+101%)**; tail-shifted proposal puts 79% on a bound and estimates **+207%**. The self-normalised tail mean is only +1%. | Hazard curves and VaR levels from IS are off by a factor of 2–3. The m_max prior (mean 7.0, sd 0.3, bound 7.1) is heavily truncated exactly where the tail lives. |
| V3 | **Ground-truth CVaR leaks into the method.** `true_cvar=gt.cvar` is passed into JEPA-CVaR and used as its dual target. CVaR-CPO also receives it. | `experiment/run_continuous.py:117`, `methods/jepa_cvar.py:94-95`, `run_3node.py:142` | Code read. | Contradicts the claim that the method never sees the closed-form answer; comparisons against it are not fair. |
| V4 | **The JEPA loss is effectively switched off.** MSE on L2-normalised 128-d vectors, mean-reduced (≤ 4/128 ≈ 0.031), is added unweighted to an NB NLL summed over all cells and magnitude bins. | `eq_jepa/model.py:113-120`, `model_v2.py:143-158` | Code read; the magnitude bound is arithmetic. | The latent acts as a supervised rate regressor. The participation ratio of 1.09 (design note §10.2) is not evidence of a world model. |
| V5 | **Seismic moment is missing 10^9.1.** It is computed as `10**(1.5*M)/1e18`. | `eq_jepa/data.py:52,63` | Code read: for M5 the channel is about 3e-11, i.e. zero after log1p. | The moment input channel is dead. |
| V6 | **The L5 CVaR "hard constraint" is a fixed soft penalty.** λ = 6 times (v + 2v²), with no dual update. | `methods/hjepa_mpc.py:319-321` | Code read. | Actions that break the cap are chosen whenever the cost saving exceeds the penalty. |
| V7 | **L5 takes CVaR of the conditional expected loss** (1−p_coll)·loss + p_coll·coll_loss, not of the loss itself. | `l3_multifidelity.py:583-592`, `hjepa_mpc.py:299,465`; `prob_collapse` = y ≥ 0.999 at `hjepa_mpc.py:107` | Code read. | CVaR is understated (convex order) and P(collapse) is about 0 by construction. |
| V8 | **The spatial portfolio has independent residuals per site.** No between-event term, no spatial correlation. | `spatial_env.py:207-214` (`eps = rng.normal(size=(n, K))`) | Code read. | Portfolio VaR/CVaR are biased low because diversification is built in. Baker (2021) ch. 11 and the design note itself say correlation is required. |
| V9 | **Collapse ductility is discontinuous and inconsistent.** It is (1−α)/|α| with no upper cap (34.3 at α = −0.03), but a flat 30 for α ≥ −1e-4. The torch fragility path caps at 30, this path does not. | `l3_multifidelity.py:60-65` vs `:143-146` | Code read. | A retrofit raising α toward 0 lowers collapse capacity. The two code paths disagree. |
| V10 | **The L0 spatial normaliser is not exact.** It uses 3×3 Gauss–Legendre on 0.5° cells while σ_min can be 0.025°. | `eq_jepa/model_hjepa.py:609-633, 820` | Same quadrature on rotated Gaussians: normaliser/true is 0.008–2.2 at σ_min = 0.025°, 0.47–1.63 at 0.05°, ≈1 at ≥ 0.1°. | The likelihood can be gamed by narrow kernels placed between nodes. The effect on reported log-likelihood and information gain depends on the learned widths (not yet checked). |
| V11 | **G16 is a float32 tolerance failure, not a model error.** | `tests/test_seisgno_and_mfis_gates.py:70` | Ran it: slope 0.99998. | Relax the tolerance or run in float64. |
| V12 | **The "BSSA14-calibrated" GMM is not BSSA14.** It uses an invented functional form and coefficients. | `eq_jepa/l2_generator.py:101-149` | Compared with the user's BSSA14 implementation (`Projects/Seismic Agents/IS 1893 2025 MCP/GMMs/BSSA_2014_nga.py`; California, strike-slip, R_hyp = √(R_jb²+8²)) for M 5–7.8, R_jb 1–200 km, Vs30 760 and 360. Repo/BSSA14 median: **PGA 0.08–0.82**, 0.2 s 0.35–1.2, **1 s 1.1–5.4**, **3 s 1.7–25**. σ is 0.59–0.70 against BSSA14's 0.66–0.79. | The spectral shape is wrong: short periods too weak, long periods far too strong, and σ too small, which thins the tail. Every L2→L3→L4 drift, loss and CVaR number inherits this. |
| V13 | **The SDOF integrator is correct.** | `eq_jepa/sdof.py:40-98` | Compared with an independent Newmark average-acceleration integrator (Newton iterations) on 16 synthetic records. Elastic peaks agree within 0.05% (T = 1 s) and 0.6% (T = 0.3 s). Nonlinear peak ductility for α = +0.05, 0, −0.03, −0.10 has a median difference of 0.0–0.2% (max 3.9%), with identical collapse flags. | Positive check. The L3 problems are around the integrator (collapse cap V9, mixed ductility definitions, the frame solver), not in it. |
| V14 | **The repo GMM is outside the whole NGA-West2 family**, not just BSSA14. | `eq_jepa/l2_generator.py:101-149` | OpenQuake 3.25.1 (conda env `seismic`), same 40 scenarios as V12. The user's BSSA14 code matches OpenQuake's BSSA14 within 0.1–1.5%. Repo / geometric mean of BSSA14, ASK14, CB14, CY14: **PGA 0.08–0.94 (median 0.44)**, 0.2 s 0.35–1.74 (0.68), **1 s 0.89–4.57 (1.73)**, **3 s 1.39–19.1 (4.41)**. The same pattern holds against each model separately. | The spectral shape is wrong whichever NGA model is the reference. |
| V15 | **M_max is not identified by the likelihood.** The truncated-GR log-density has no indicator m ≤ M_max. | `eq_jepa/model_pp.py:129-132` (same structure in `model_hjepa`) | On the repo's catalogue (19,152 events M ≥ 2.8, largest M 7.2), the repo LL is highest at the lower bound M_max = 6.5 (−2453.8) and decreases monotonically to 8.5. The correct LL is −∞ below 7.2. The gradient at the 7.5 initial value is −4.6e-5 for the whole catalogue. | "Learned M_max ≈ 7.45" (design note §10.3) is the initial value 6.5 + 2·sigmoid(0) = 7.5. The tail bound that drives CVaR is not learned from data. |
| V16 | **The canonical continuous experiment does not run to completion.** | `experiment/run_continuous.py` → `methods/jepa_cvar.py:117-119` → `continuous_env.py:329` | `run_continuous(config_continuous.yaml)` crashes in replication 1: the JEPA-CVaR proposal mean becomes NaN, so `np.arange` fails. | The method comparison from that experiment cannot be reproduced from this commit. |

Not run: frame NLTHA vs OpenSees. OpenSees is not installed on this laptop, so finding L3 F1/F2 rests on code reading.

## 2b. Structural model adequacy against the user's ModIMK + FEMA P695 pipeline

**Set-up.** Reference: the user's `agentic-seismic-design` pipeline (lumped ModIMK hinges with Haselton backbones, FEMA P695 multiple-stripe analysis, `fit_msa_mle`) in OpenSees (conda env `seismic`).
- **Frames:** the repo's 3- and 6-storey frames (2 bays, 6 m), mapped member by member. The yield moments are identical, and T1 and V_max/W are matched via `stiffness_scale`/`strength_scale`.
- **Records:** 24 synthetic records at 11 Sa(T1) stripes, 528 reference analyses.
- **Checked:** I compared the numbers below with the saved results.

| Repo model | Collapse median Sa vs reference (3S / 6S) | Annual collapse rate vs reference | Verdict |
|---|---|---|---|
| Frame NLTHA (`frame_nltha_reference`), defaults | −15% / −23% (3S: 1.00 g vs 1.17 g) | ×1.35 / ×1.74 (×1.08 / ×1.18 with a 10% drift cap) | Adequate as a first-order, conservative collapse model, partly through cancelling errors. Drift is concentrated in too few storeys. The solver itself was wrong after yielding; corrected: 0.94 g (−20%), §6.3. |
| L3-F2 generic 3-storey MDOF | −20% / −11% | ×1.6 / ×1.3 | Collapse median close only by coincidence. EDPs are wrong for frames other than 3 storeys. |
| L3-F1 SDOF | +17% / +48% | ×0.90 / ×0.45 | Not adequate (unconservative for the taller frame) |
| L3-F0 LF, calibrated (used by the MPC and as the MFIS low fidelity) | −37% / −56% | ×3.4 / ×8.0 | Not adequate |
| L3-F0 LF, uncalibrated closed form (median = η·μc = 21η) | +373% / +227% | ×0.02 / ×0.05 | Not adequate; event-loss CVaR₀.₉₉ understated about 3× |
| SeisGNO | — | — | Not tested: no trained checkpoint in the repo |

**Main causes:**
- Collapse is tied to a capped "collapse ductility" μc = (1−α)/|α| (clamped to [2.5, 30]) instead of the frame's own capacity.
- The low-fidelity model is not conditioned on T1 or the structure (it was trained only at T1 = 0.6 s).
- The repo's frames are about 2× too stiff (0.55/0.40·EIg vs Haselton's ≈ 0.2–0.26).

**Notes on the reference pipeline itself:**
1. At the records' native dt = 0.02 s, 16–24% of runs are censored and the collapse median falls 31–35% (3S: 0.81 g vs 1.17 g at dt = 0.005 s), which roughly doubles λc. Use a small analysis time step.
2. `pushover_mu.run_pushover` with its default increment (0.0005·H ≈ 5.5 mm) shows a spurious one-step strength drop and reports μT = 1.29. A 1 mm step gives 7.65.

**Recommended next step (design decision for the authors):** model the portfolio with BRAILS++ inventories and SimCenter MDOF-LU nonlinear models. These are generated from building attributes, so no design is needed. Use ModIMK frames for detailed checks.

## 3. Other high-impact findings (reviewer-reported)

I re-read the baseline code at the cited lines for these findings. All of them are confirmed. Two notes from that check:
- **L2 F4:** the duration law's own comments disagree with its formula: 1.6 s vs 1.8 s at M5, and 8.8 s vs 6.5 s at M6.5.
- **L2 F17:** the "exact" ground truth does integrate a step function with Gauss–Legendre, but at the default level the effect is small: quadrature CVaR 0.215315 vs brute force 0.21530.

- **L0/L1:**
  - The "clustered ETAS S-test" null comes from a hand-tuned simulator, not from the forecast under test, so it is lenient (L0 F01).
  - H9 information gain scores H-JEPA and the baseline on different event sets (L0 F03).
  - The Hawkes history is capped at `max_events`, which drops the mainshock during sequences (L0 F04).
  - M_max is not identified by the likelihood (L0 F05).
  - The moment-rate target includes the test windows (L0 F08).
  - The ETASLite baseline is mis-specified (JEPA F19).
  - Short-term skill comes from a fixed ETAS kernel, not the latent; a frozen-latent ablation is needed (JEPA F2).
- **L2:**
  - The A12 duration scaling never reaches L3 (F2).
  - The "BSSA14-calibrated" GMM has an invented form and coefficients (F5).
  - Waveform phases are deterministic, so this is not a stochastic GM model (F6).
  - Band calibration does not reproduce the sampled Sa(T1) (F7).
  - The "exact" continuous ground truth integrates a step function with Gauss–Legendre, so the rare-level targets are biased (F17).
- **L3:**
  - The "exact" frame NLTHA reuses elastic static condensation after yielding, so joint equilibrium fails (F1, F2).
  - The three fidelities feed one loss with different ductility definitions (F5, F7, F8).
  - MDOF hysteretic energy is overcounted (F9).
  - The SDOF model has no cyclic degradation (F19).
  - "Split-conformal bound, 100% coverage" is in-sample, with a clipped multiplier and non-exchangeable rows (F13).
  - "Exactly unbiased MFIS" is not exact, and the attribution is wrong (F14, F15).
- **L4:**
  - The CEM baseline omits the likelihood ratio (F3).
  - The benchmark estimator uses the oracle VaR, and "estimator variance" is trajectory variance (F4, F5).
  - The Fissler–Ziegel score is correct but evaluated in-sample only (F8, F9).
- **JEPA:** v2 samples from a moment-collapsed lognormal instead of the GR mixture (F4).
- **L5:**
  - L4 output never reaches L5; the epistemic term is dropped (F3).
  - The inspection option's risk is understated (F5).
  - The knapsack breaks its budget in expectation (F6).
  - The "MPC" is one-step greedy (F8).

## 4. What is correct (reviewers' line-by-line checks)

- **Point-process maths:** Omori–Utsu pdf/CDF and panel moments; the renewal (Volterra) mean, Ψ and dΨ/ds.
- **Lognormal machinery:** closed-form VaR/CVaR/disaggregation, Baker–Jayaram correlation, Gaussian tilt likelihood ratio.
- **SDOF:** the central-difference recursion (Chopra).
- **Scoring rule:** the Fissler–Ziegel score formula itself.
- **L5 building blocks:** Bayes and Tobit updates; preposterior quadrature; compound-Poisson and NB window-maximum CDFs; the Rockafellar–Uryasev identity; defensive-mixture and truncated-GR likelihood ratios; Liu–West constants.

## 5. What to do first

1. **Fix V2 (IS bias) and V1 (PSIS)**, then re-run every hazard curve, VaR/CVaR and variance-reduction number. Several headline numbers rest on them.
   - V2: sample from the truncated proposal and use its truncated density, or reject out-of-support draws; do not clip.
   - V1: follow Vehtari's `gpdfit` signs.
2. **Remove the leakage (V3)** and recompute the method comparisons.
3. **Fix the data and physics bugs:**
   - V5 (moment), V9 (collapse cap).
   - V8 (spatial correlation: add a between-event term and Jayaram–Baker within-event correlation).
   - V10 (adaptive or analytic cell integration, or a σ_min of at least 0.1°).
4. **L5:**
   - Make the constraint real: a dual update, or reject violating actions.
   - Use CVaR of the loss, not of its conditional mean.
   - Pass the L4 weights and the epistemic term into L5.
5. **Add tests against independent truth:**
   - ETAS simulate-and-recover.
   - IS estimators vs brute-force MC over many seeds.
   - Frame NLTHA vs OpenSees on 2–3 records.
   - An L0 ablation with the latent frozen.
   - Out-of-sample CSEP tests on real catalogues.

Cost of this audit: six Opus reviewers $27.61, plus my verification runs.

## 6. Fixes applied (branch `audit-fixes`, local only, not pushed)

`audit-fixes` = `filippo` (bf09012) + the four area branches `audit/l4`, `audit/l0`, `audit/l2`, `audit/l3l5` + one benchmark-scoring commit. Commits are authored by Sreenath Vemula.
- **How:** each area was fixed by an Opus agent in its own worktree. I then read each diff, reran its tests, and ran my own independent checks (last column).
- **Tests:** `tests/test_audit_fixes.py` (54 tests) with fixture `tests/test_audit_fixes_bssa14_openquake.json`. Every test compares with an independent truth: a closed form, brute-force Monte Carlo, scipy/ArviZ, or OpenQuake.
- **Full suite on the merged branch: 93 passed.** That is the 17 original tests, G16 included, plus 76 new ones: 54 for the fixes in the table below, 10 for the frame solver (§6.3) and 12 for JEPA (§6.4).

| Finding | Fix | Evidence, before → after | My own check |
|---|---|---|---|
| V1 PSIS | Zhang–Stephens/Vehtari signs; reliability threshold min(1 − 1/log₁₀S, 0.7) | k̂ for true k 0.2–1.2: −2.2 to −2.6 → 0.19–1.18; smoothed weights equal `arviz.psislw` to 1e-7 | k̂ vs scipy MLE (true 0.2/0.5/0.9): 0.212/0.524/0.937 vs 0.209/0.523/0.939 |
| V2 clipped IS | Exact truncated-Gaussian draws and density; G-PMC defensive density = prior | P(Y>v): +95% / +98% (46–53% of draws on a bound) → 0.0% / +1.2%; G-PMC +64% → −0.1% | Brute force (300k θ): prior-matched +0.1% (SE 2.4%), tail-shifted −3.9% (SE 29%), no draws on a bound |
| V3 leakage | `true_cvar` removed from all drivers; dual cost counts only the drift the action's own sample causes | No runner receives `gt.cvar` (stubbed test); a useless arm no longer captures the policy (q 0.992 → 0.069) | grep: `true_cvar` now appears only in output summaries |
| V16 NaN crash | Follows from V2 (truncated score has bounded mean) | Crash at step 655 → full 20,000-step run | Reran the whole continuous experiment on `audit-fixes`: no crash |
| L4 F3 CEM | Multilevel CE with likelihood ratio (Kurtz & Song 2013) | TV distance to the CE optimum 0.508 → 0.023 | My own 4-arm problem: TV 0.022 to the closed-form optimum |
| L4 F4/F5 | VaR estimated by SNIS; CVaR by Rockafellar–Uryasev/Hong; reported variance = MCSE² | CVaR at a threshold of 0.5–1.5 × VaR: −44% to +43% → +0.6% at all; variance / true variance 0.074 → 1.02 | Lognormal IS, 60 seeds: VaR +0.10%, CVaR +0.04% (SE 0.10%); MCSE²/variance 0.96 |
| V15 M_max | Support indicator m ≤ M_max; M_max floored at the observed maximum; Kijko–Sellevoll option | Fitted M_max 6.502 → 7.203 (catalogue max 7.2); synthetic true 7.0: 6.50 → 6.97–7.00 | Log-density exact, −∞ above M_max; Kijko–Sellevoll 7.0470 = my own Baker B.21 solver |
| V10 normaliser | Exact conditional-normal integral over each cell | Normaliser / truth 0.0014–2.65 → within 5e-5 of scipy's bivariate CDF | Narrow kernel (σ_min 0.025°) between nodes vs 4M-sample MC: cells within 0.3% |
| V5 moment | 10^(1.5M + 9.1) / 1e18 | Channel value for M5: 3e-11 → 0.04 after log1p | Vs IASPEI Eq. 6.20: −1.2% (constant 9.1 vs 9.105, both standard) |
| L0 F04 mainshock | Mainshock kept in the triggering tokens | Share of the uncapped trigger sum kept: 0.069 → 0.423 | — |
| L0 F03 / F07 | Benchmark scores H-JEPA on the same Horvitz–Thompson event set as the baselines; softplus-inverse for the stationary rate | Not rerun: needs trained models | Fixed by me (diff of 8 lines) |
| V12 / V14 GMM | BSSA14 with OpenQuake's coefficients; R_hyp → R_JB for a point source at 8 km | Repo / BSSA14 PGA median 0.08–0.82 → 1.00 | Against my own OpenQuake run (40 scenarios × 4 periods): within 0.06% |
| V8 spatial | Between-event term plus Jayaram–Baker within-event correlation | Mean inter-site correlation 0.000 → 0.335 (model 0.335) | 200k fields: τ²+φ² = σ²; covariance within 0.0018 of the model |
| V9 collapse ductility | μ_c = clip((1 − α)/\|α\|, 2.5, 30), one function for numpy and torch | Largest jump in μ_c 9,062 → 0.008; torch vs numpy p_coll difference 0.038 → 6e-8 | Sweep of α: non-decreasing, no jumps; μ_c(−0.1) = 11.00 |
| V6 L5 constraint | Lexicographic rejection: exact for a finite action set | Cap violations 4/16 → 0/16 | Code read: exact rejection (offset 1e3, violation ×1e6) |
| V7 CVaR of the loss | CVaR of the mixture loss, not of its conditional mean | Closed case: CVaR 0.382 → 0.420 (MC 0.420); P_coll 0 → 0.0138 (MC 0.0138) | Window CVaR vs my brute force (2M windows, Poisson and NB): within 0.25% |
| L5 F5 inspection | Risk of the inspect-then-act policy itself | 0.250 → 0.330 (MC 0.331) | — |
| L5 F6 budget | Follow-up actions count against the budget | Expected spend 0.162 (2× the budget) → 0.072 | — |
| V11 G16 | float64 | Fails → passes | Full suite |

### 6.1 Effect on the continuous experiment

`config_continuous.yaml`, 5 replications × 20k samples. Before = baseline, with JEPA v1 stubbed because it crashes. After = CVaR at each method's own estimated VaR (α = 0.99). Truth: CVaR = 0.215315. I reran it on the merged `audit-fixes` branch and got the same numbers to all digits shown.

| Method | Before: bias / RMSE | After: bias / RMSE | After: VaR bias |
|---|---|---|---|
| Naive MC | +0.3% / 0.0024 | +1.3% / 0.0052 | +1.2% |
| Disagg-IS (oracle) | +1.1% / 0.0054 | +0.8% / 0.0057 | −0.2% |
| G-PMC AIS | +0.8% / 0.0036 | +2.5% / 0.0057 (16 reps: +0.25%) | +0.8% |
| JEPA-CVaR v1 | crash | −8.8% / 0.0487 | +7.8% |
| JEPA-CVaR v2 | +0.4% / 0.0024 | **−10.0% / 0.0217** | −11.4% |
| CVaR-BF AIS | +0.8% / 0.0082 | +0.4% / 0.0137 | +0.0% |
| QR-SRM AIS | +0.6% / 0.0032 | +1.3% / 0.0041 | +0.9% |

**Conclusions that change:**
- **JEPA-CVaR v2 is no longer among the most accurate methods.** The ground-truth VaR had hidden that it samples a light-tailed single lognormal (JEPA F4). After the JEPA fix (§6.4) it is unbiased: +0.3%, 4 seeds, SD 0.0036.
- **JEPA-CVaR v1 runs but has 10× the error of naive MC.**
- **At this budget no adaptive method clearly beats naive MC** once VaR has to be estimated.
- **Hazard curves from G-PMC were 1.6–2× too high**, and must be regenerated.

### 6.2 Effect on the 1-node, 3-node and spatial experiments

Repo configs, 5 replications each, run before (bf09012) and after (`audit-fixes`). The baseline driver reported only the tail mean at the true VaR and the distance of each proposal to q*. The fixed driver also reports each method's CVaR at its own estimated VaR, against the truth.

| Method | 1-node: bias / RMSE | 3-node: bias / RMSE | Spatial: bias / RMSE (×1e-3) |
|---|---|---|---|
| Naive MC | +0.9% / 0.034 | +1.4% / 0.059 | +0.6% / 0.71 |
| q* oracle | −2.9% / 0.188 | −13.0% / 0.835 | +53.0% / 35.5 |
| Disagg-IS oracle | +2.3% / 0.094 | +2.1% / 0.153 | — |
| CEM-IS | **+36.8% / 0.843** | **+40.8% / 1.055** | — |
| Exp3 (flat) | +0.0% / 0.026 | +0.3% / 0.016 | — |
| REINFORCE (flat) | +0.3% / 0.020 | +0.4% / 0.025 | +0.7% / 0.68 |
| CO-STC | +0.3% / 0.015 | −0.1% / 0.019 | — |
| Hierarchical | — | −0.3% / **0.015** | +1.2% / 1.16 |
| CVaR-CPO | — | +0.4% / 0.023 | +0.7% / 0.73 |

**What this shows:**
- **The bandit-type methods are unbiased and do help on the logic-tree problems.** Their CVaR RMSE is 1.3–2.3× lower than naive MC on 1-node and 2.3–4× lower on 3-node (Hierarchical best). With 5 replications, differences below about 2× are not resolved.
- **Proposals concentrated on the tail fail once VaR must be estimated.**
  - The "optimal" q* (optimal for the tail mean at a *known* VaR) has 5–14× the RMSE of naive MC.
  - CEM-IS is 37–41% biased. Its proposal collapses onto one arm: arms with a small share of q* get no exceedance in most batches, and each such batch cuts their mass by 70% until they hit the 1e-8 floor. This happened before the fix too (proposals identical in 1-node). The fix improved the 3-node proposal (TV to q* 0.551 → 0.140), but SNIS has no samples on the collapsed arms.
  - So **"distance to q*", used in the paper to rank methods, is not the right yardstick for CVaR estimation.** A defensive mixture with the prior is needed in CEM (§6.2).
- **Spatial:**
  - The correlated residuals (V8) raise the true portfolio VaR95 by 6% (0.0402 → 0.0426) and CVaR by 6.7% (0.0627 → 0.0669); the old iid model understated portfolio tail risk.
  - No adaptive method beats naive MC there: RMSE 0.68–1.16 vs 0.71 (×1e-3).

### 6.3 Frame NLTHA solver rewritten and checked against OpenSees

**What was wrong:**
- After yielding, joint rotations stayed tied to the floor displacements through the *elastic* condensation T_cr, so joint moment equilibrium failed.
- Hinge moments were clipped end by end after a coupled 2×2 product.

**Effect:**
- Storey strengths were 13–66% too high, and post-peak softening was too slow.
- Collapses were missed. OpenSees vs repo, per 8 records: 6-storey moderate 3 vs 0, high 7 vs 1; 3-storey strong 7 vs 2.

**Fix** (`audit/frame`, Opus agent, $11.83):
- Joint rotations are degrees of freedom, with moment equilibrium in the Newton residual and a small rotational inertia as in the OpenSees twin.
- Rigid-plastic hinges with an exact two-end return mapping and consistent tangent.
- Newmark average acceleration with Newton iterations and step halving; P-Δ and damping as before.
- The repo's constitutive data (M_y, α) are unchanged, and so is the public API.

**Evidence** (truth = OpenSees twin):

| Check | Before | After |
|---|---|---|
| Story push to 4% drift (3S, 6S) | Peak 1.13–1.66×, up to 3.4× at 2% drift | Within 0.06% (3S), 0.12% (6S) |
| Cyclic push | 1.26× at +2% | Within 0.8% |
| Single member, far-end moment | 0.96 M_y (closed form 0.424) | 0.424 M_y |
| Joint equilibrium residual | Median 0.48–0.70 M_y, up to 1.38 | ≤ 1e-10 M_y |
| Energy balance error | 1–3% | 3e-14 |
| **My check:** 8 records × 5 levels × 2 frames vs stored OpenSees results | Collapse counts wrong in 3 cells | **Identical in all 10 cells**; per-storey peak drift: median deviation ≤ 1.2%, p90 ≤ 3.8% |

**Runtime:** 2.6–6.7× slower (implicit Newton at h = 0.004 s).

**Collapse fragility vs your ModIMK reference** (3-storey, 24 records, 11 stripes, MSA fit):

| Model | Median (g) | 90% CI |
|---|---|---|
| Your pipeline (ModIMK, reference) | 1.172 | 1.07–1.32 |
| Old repo solver | 1.000 | 0.93–1.09 |
| Corrected solver | **0.941** | 0.88–1.02 |

**The correct solver moves the median further from the reference, to −20%.** The old solver's overstated storey strength had partly cancelled the real gap, which is the repo's hinge model: it softens from first yield (α = −0.02), with no hardening branch and no capping, while ModIMK hardens to about 3.3% roof drift. Every SeisGNO training target and L3 fidelity-2 loss changes, so trained models must be regenerated.

### 6.4 JEPA fixes and measurements

`audit/jepa`: an Opus agent drafted the fixes; it was stopped early at your request. I then reviewed every changed line, corrected one problem, checked each fix numerically and merged. The cited HKJ06 Eqs. 9–14, 17, 19 and BYOL's EMA rule were checked against the PDFs.

| Finding | Fix | My check |
|---|---|---|
| F4: v2 samples one lognormal | Y \| θ drawn from the GR magnitude mixture, as in `env.sample_y`; the tilt ratio stays exact | CVaR at estimated VaR, 4 seeds: −10.6% (SE 0.3%) → +0.3% (SE 0.8%) |
| F5: windowed mixture weights | Each draw comes from the window mixture it is weighted by, which makes a valid IS weight | Covered by the F4 run; agent's test against brute force (bias was −22.5%) |
| F22: background sampling | Background candidates drawn from `bg_cell_probs`, the density the weight assumes | Fine-grid truth: P(top cell) 0.036 vs 0.254 (z = −329) → |z| < 1 everywhere |
| F19, F20: ETASLite | Rewritten per HKJ06 Eqs. 9–14, 17, 19 and 22: GR offspring magnitudes, Omori integral over the window, exact normalised kernel per cell, μ_s and K by maximum likelihood; rate divided by the history window | Kernel and Omori integral exact against scipy. On a catalogue I simulated with known parameters the fit gives μ_s 1.174 (true 1.2) and K 0.082 (true 0.08). |
| F23: no train/test split | Split by time; training windows overlapping the test period dropped; forecasts for test times only; seeded | Checked on a toy configuration |
| F12: target encoder | Eval mode (no dropout); BYOL cosine EMA ramp; H-JEPA target branch has its own EMA head | Ramp 0.996 → 1.0, as in BYOL (PDF) |
| F24, F25 | Metric keys fixed; moment target from the training years | 7.70e18 = the 2006–2018 release I recomputed. The old 1.26e19 was 1.6× this catalogue's own 2000–2024 release (7.80e18). |

**Correction I made:** `results/l0_l3/iter2/scripts/step1_forecasts.py`, which produced the design-note comparisons, would have crashed on the corrected baseline. It now fits ETASLite before use and passes the true history window to the rate baseline. I tested this on the real declustered catalogue: branching ratio 0.05, as expected after declustering. Note for the authors: scoring an ETAS model against declustered targets is an inconsistent comparison.

**Measurements: exploratory evidence for the authors, not conclusions.** The setup is described in `Exploration.md`, together with the protocol and the items not run.
- **Test period:** 2019–2024.
- **Metric:** information gain per event against the 2006–2018 Poisson rate.
- **Scoring:** binned Poisson likelihood with the same events for every model; I checked the harness.
- **Caveat:** several variants were scored on the same test period; only E2 was pre-registered.

*F1, EQ-JEPA v1/v2: does the JEPA loss matter?* 3 seeds, held-out IG per event.

| Model | Weight 0 | Weight 1 (repo) | Gradient-balanced weight |
|---|---|---|---|
| v1 (`model.py`) | 1.640 ± 0.021 | 1.640 ± 0.021 | 1.658 ± 0.070 |
| v2 (`model_v2.py`) | 1.294 ± 0.060 | 1.294 ± 0.060 | 1.448 ± 0.017 |

- **At the repo's weight the JEPA loss has no effect.** Weights 0 and 1 agree to 4 decimals for every seed. At the start of training the likelihood gradient is 2,500–9,200× the JEPA gradient.
- **With a balanced weight,** v2 gains 0.15 and v1 does not (its latent stays collapsed, participation ratio about 1.2).

*F2, TwoScaleHJEPA: does the latent beat its own ETAS kernel (H9)?* Unlike EQ-JEPA, its JEPA term is **not** negligible: at the repo's weight 0.20 its gradient roughly equals the likelihood gradient. The 0.20 itself is a hard-coded constant (`model_hjepa.py`, commit 541172d) with no documented tuning.

| Setting (repo weight 0.20) | (a) Trained | (b) Latent frozen | (c) ETAS kernel alone | (d) Fitted ETASLite | (a) − (c), paired |
|---|---|---|---|---|---|
| 1-day horizon, 3 seeds | 0.41 | 0.50 | 0.57 | **1.65** | −0.16 ± 0.04 (worse in 3/3) |
| 7-day horizon, 8 seeds | 0.30 | 0.37 | 0.42 | 0.40 | −0.12 ± 0.05 (worse in 7/8) |
| 7-day, history cap 1024, 3 seeds | 0.33 | 0.36 | 0.43 | 0.40 | −0.11 ± 0.05 (worse in 3/3) |
| 30-day horizon, 3 seeds | 0.15 | 0.26 | 0.23 | 0.15 | −0.09 ± 0.05 (worse in 3/3) |

*JEPA weight, chosen on validation years.* Fit 2006–2015, validate 2016–2018, 3 seeds:

| Weight | 0 | 0.05 | 0.2 (repo) | 0.5 | 1.0 |
|---|---|---|---|---|---|
| Validation IG | 0.260 | 0.273 | 0.349 | 0.370 | 0.386 |

w = 1.0 beats 0.2 by +0.037 ± 0.001, in all seeds. The best value is at the edge of the grid; going beyond it is E1, not run.

*Pre-registered held-out test (E2):* w = 1.0, 8 seeds, 7-day horizon.
- (a) = 0.458 vs (c) = 0.419: difference **+0.039, 95% CI [−0.010, +0.088]**, ahead in 5/8 seeds. **Not resolved.**
- Against the repo's weight, w = 1.0 gains +0.16 ± 0.06, and the seed spread narrows from −0.05…0.57 to 0.38…0.52.

*Pre-registered confirmation tests* (plans written before each run; details in `Exploration.md` E2b and C1–C3):

| Test | Comparison | ΔIG | 95% interval | Verdict |
|---|---|---|---|---|
| C1, fresh seeds 8–15, repo weight | JEPA − kernel, 1 day | −0.199 | [−0.248, −0.149] | **Worse** |
| C1 | JEPA − kernel, 7 days | −0.130 | [−0.265, +0.006] | Not resolved (seeds 0–7: −0.123, interval below 0) |
| E2b, tuned λ = 0.95 | JEPA − kernel, 7 days | +0.038 | [−0.013, +0.089] | Not resolved |
| C3, tuned | JEPA − fitted ETASLite, 7 days | +0.045 | [−1.09, +0.71] (block bootstrap) | Not resolved |
| C3, tuned | JEPA − kernel, 1 day | −0.047 | [−0.068, −0.026] | **Worse** |
| C3, tuned | JEPA − fitted ETASLite, 1 day | −1.141 | [−1.83, −0.57] | **Worse** |
| C2, synthetic, repo weight | JEPA − kernel with a real hidden regime | −0.087 | [−0.151, −0.024] | **Positive control fails** |

**Verdict:**
- H9 ("the JEPA latent beats ETAS") is **not supported**.
- At the 1-day horizon the evidence goes against it: both the repo and the tuned H-JEPA are worse than their own ETAS kernel and far worse than a fitted ETAS model.
- At 7 days the data cannot distinguish the models.
- The repo model cannot exploit a real hidden background regime on synthetic data, so the negative result reflects the model, not a blind test harness (the harness does detect ETASLite's skill).

**Reading:**
- At the repo's weight, H-JEPA is worse than its own ETAS kernel in every setting tested.
- With a tuned weight it is level with or slightly ahead of the kernel, but not significantly.
- H9 is therefore neither shown nor refuted by this evidence.
- At the 1-day horizon a properly fitted ETAS model (1.65) is far ahead of every neural variant.

### 6.5 Source equations checked against the original PDFs

Every equation the fixes cite was compared with the PDF page image of its paper. The PDF pages were rendered and read by eye, independently of the Markdown extraction.

| Paper | Equations | Match |
|---|---|---|
| Vehtari et al. 2015 (PSIS) | Eq. 4 (GPD), M = ⌊min(0.2S, 3√S)⌋, smoothed weights, threshold min(1 − 1/log₁₀S, 0.7), Eq. 5 (MCSE) | Yes. The paper itself omits the minus sign in the k = 0 branch of Eq. 4; the `.md` copies the paper, and the code does not use that branch. |
| Hong et al. 2014 | IS estimators of VaR and CVaR; Theorem 2.2 | Yes |
| Hesterberg 1995 | Eqs. 6.1, 6.2 (defensive mixture) | Yes |
| Koravos et al. 2006 | Eqs. 1, 2 | Yes |
| Ogata & Zhuang 2006 | Eq. 8 (space–time log-likelihood) | Yes |
| Jayaram & Baker 2009 | Eqs. 17–20 (range b, ρ(h) = exp(−3h/b)) | Yes |
| Havskov & Ottemöller 2010 | Eq. 6.20 (Mw = ⅔ log M0 − 6.07) | Yes |
| Ibarra et al. 2005; Ibarra 2005 thesis | Backbone definitions; spring stiffness split | Yes |
| Baker et al. 2022 | Eq. 3.19; Eqs. B.18–B.21 and the non-convergence condition; §11 simulation steps | Yes |
| Boore et al. 2014 (BSSA14) | Eqs. 2–8, 13–17 | Yes |
| Andriotis & Papakonstantinou 2021 | Eq. 5 | Yes |
| Chopra 2020 | §16.3.3 (Newmark with Newton–Raphson) | Yes (text) |
| Helmstetter, Kagan & Jackson 2006 (JEPA fixes) | Eqs. 9–14, 17, 19; c = 0.0035 d | Yes. The paper writes Eq. 13 as "∝" and the `.md` as "="; no effect, because the code normalises. |
| Grill et al. 2020 (BYOL) | Eq. 1 (EMA update) and the cosine τ schedule | Yes |
| Kurtz & Song 2013; Liu et al. 2020 | CE update (Eqs. 7, 17); Rockafellar–Uryasev identity | No PDF in the library: the text comes from the publishers' XML/HTML. Both are standard results, and the code using them passes closed-form and brute-force tests. |

**Result: no transcription error in any equation the fixes rely on.**

### 6.6 Not fixed: needs the authors' decision

- **L4:**
  - Every method still adapts toward the oracle VaR `gt.v95`; the reported estimates no longer use it. Removing it needs online VaR tracking in about 10 method files.
  - JEPA-CVaR v1 step-size scaling (natural gradient or trust region).
  - CEM needs a defensive mixture with the prior instead of the 1e-8 floor: the collapsed proposal gives a +37–41% CVaR bias once VaR is estimated (§6.2).
- **L0:**
  - An uncapped parent list for the Hawkes sums (F04: the 96/256-token cap still loses 55–70% of the triggered sum in large sequences).
  - V10 in `sample_scenarios`.
  - All trained-model numbers must be regenerated: learned M_max, log-likelihoods, information gains, S-tests.
- **JEPA** (details and the deferred experiments are in `Exploration.md`):
  - the JEPA loss weight (E1, the optimum may be above 1.0);
  - whether H-JEPA beats ETAS (E2: not resolved);
  - VICReg with batch smaller than the latent dimension (F10);
  - W_r fitted on fold models (F9);
  - the S-test null (F21);
  - a near-trivial slow-level target (F27);
  - ETAS scored against declustered targets in `step1_forecasts.py`.
- **L2:**
  - The duration law is not Afshari & Stewart 2016, whose coefficients are not in the library.
  - The 10 s record length cuts M ≥ 7 envelopes.
  - Hypocentral depth is not passed by three callers.
  - `sample_portfolio_spectra` still uses the repo's own correlation model.
- **L3:**
  - μ_c for α ≥ 0 needs IMK capping parameters.
  - The F0/F1 fidelities are 0.02–8× off in collapse rate (§2b) and need redesign around the frame's capacity.
- **L5:**
  - The optimal inspect-then-act policy under an unconditional cap (Rockafellar–Uryasev separable form).
  - Hard vs expected budget.
  - L5 F3 (L4 → L5 chain), F7 (damage accumulation), F8 (greedy MPC), F9 (no ESS/CI).

---

# Appendix: the six layer reports (reviewer output, unedited)


## Layer report: L0_L1_seismicity

### Audit: L0 seismicity and L1 forecast validation (branch `filippo`)

Scope read in full: `src/cvar_psha/eq_jepa/catalog.py`, `model_pp.py`, `model_hjepa.py`, `src/cvar_psha/core/scoring.py`, `tests/test_t1_1_and_t1_3_gates.py` (G24/G25), `tests/test_hjepa_g01_g05_and_ingestion.py`. I followed imports and call sites into `scripts/run_agentic_hjepa_benchmark.py` (the L0/L1 gate driver) and `results/l0_l3/iter2/scripts/csep_scoring.py` (the pycsep path behind design-doc §8–§10). Design notes read: `EQ-JEPA_sequential_definition.md` §2 (L0/L1), §8–§10; `COAUTHOR_BRIEFING.md`.

Paths in the Source column are relative to `Literature_MD/`. Paths in the Location column are relative to the repo root. "HKJ06" = Helmstetter, Kagan and Jackson (2006).

---

### Summary

- **The "clustered ETAS S-test" is not a test of the forecast** (F01). `csep_clustered_etas_s_quantiles` builds its null distribution from a hand-tuned clustering simulator (hard-coded immigrant rate, α, b, Mmax, rupture-length dispersal) rather than from the forecast under test. That makes it systematically lenient. Its own unit test only asserts that it passes at least as often as the iid test. The L0 gate `s_pass_aniso ≥ 0.80` uses it.
- **The anisotropic spatial density is not normalised the way the code claims** (F02). `norm_k` and `cell_k` come from 3×3 Gauss–Legendre quadrature on 0.5° cells. The kernel width can go down to 0.025°, while the quadrature nodes are about 0.19° apart. Normalisation errors of 0.01× to about 2× per component are possible, and the likelihood can be gamed by moving a mean between nodes. This affects every log-likelihood and information-gain (IG) number from `AnisotropicPointProcessHead`, the "anisotropic beats isotropic" gain, and the S-test cell probabilities.
- **The H9 information gain is computed asymmetrically** (F03). The test log-likelihood for H-JEPA omits the Horvitz–Thompson (HT) scale. The excitation baseline includes it. Any window with more than 512 future events, such as aftershock weeks, is therefore scored on different event sets, so `gain_hjepa_vs_exc`, which is part of the gate, is not a Rhoades information gain.
- **The Hawkes/Volterra history is cut to the most recent `max_events` within 30 days** (F04). During a large sequence the mainshock drops out of the conditioning set within hours to days, so its offspring term disappears. The parametric baseline's 90-day, uncapped excitation features keep it. This is a material bias on exactly the undeclustered short-horizon target that design-doc §10.9 (M11/H9) says comes next.
- **Mmax is not identified by the likelihood** (F05). The truncated Gutenberg–Richter (GR) log-density has no indicator for m ≤ Mmax, and the only Mmax-dependent term pushes Mmax down. In `model_pp` the "learned Mmax = 7.45" (doc §10.3) is essentially the initial value of 7.5. In `model_hjepa` the lower bound of 6.8 sits below the observed M7.1/7.2, so Mmax is set by the moment-rate hinge. The moment-budget claims inherit this.
- **Leakage and scaling errors in the comparison set-up:**
  - The moment-rate target (1.26e19 N·m/yr) is the 2000–2024 observed release, which includes the 2019–2024 test windows (F08).
  - The "stationary" baseline is mis-scaled by a log vs. softplus-inverse mix-up, so its rate is about 0.54× what was intended (F07).
  - The out-of-fold (OOF) negative-binomial dispersion head `r(z)` is fitted on fold-model latents and then applied to the main model's latents, which live in an unrelated coordinate system (F06).
- **The core point-process maths is correct as written** (F11–F16, F18–F21):
  - Omori–Utsu pdf, CDF and panel moments (checked line by line, including the Taylor branch).
  - The renewal (Volterra) mean, Ψ and dΨ/ds.
  - Truncated-GR productivity and branching ratio.
  - The temporal ETAS teacher-forced log-likelihood (Ogata form).
  - The branching-cluster simulator.
  - The NB pmf and the Janossy factor log(N!·P_NB).
  - The pycsep N/S/M/CL/T usage.
- **`core/scoring.py` contains no CSEP tests or information gain** (F26). It is the L4 Fissler–Ziegel/CVaR scorer. L1 is split between pycsep (correct) and two in-repo S-test re-implementations (F01, F09). Most gate tests check the code against itself (see Tests).

---

### Findings table

| id | location | issue | verdict | impact | source |
|---|---|---|---|---|---|
| F01 | model_hjepa.py:2123-2205; benchmark.py:70-87, 324, 339 | S-test null simulated from an ad-hoc ETAS-like generator with fixed parameters, not from the forecast; daughters land in cells the forecast gives low probability | incorrect | high | Zechar 2010 `Hazards/Seismic Hazard and Risk/2010 - Zechar - Likelihood-Based Tests for Evaluating Space-Rate-Magnitude Earthquake Forecasts.md#L133-L149`; Hardebeck 2023 `Hazards/Seismic Hazard and Risk/2023 - Hardebeck - Aftershock Forecasting.md#L208-L208` |
| F02 | model_hjepa.py:609-633, 819-832, 1108-1110, 1318-1323 | Rotated-Gaussian normaliser and cell masses from 3×3 GL on 0.5° cells; σ_min ≥ 0.025°; called "exact" | approximation (unstated; mis-stated as exact) | high | Ogata 2006 `Hazards/Seismic Hazard and Risk/2006 - Ogata - Space–time ETAS models and an improved extension.md#L79-L83` |
| F03 | benchmark.py:273-275, 293-296, 327-330; model_hjepa.py:2091-2092 | Test log-likelihood: H-JEPA uses capped events with ht=1, baseline uses HT-scaled sum; per-event denominator uses capped count | incorrect | high | Rhoades 2011 `Hazards/Seismic Hazard and Risk/2011 - Rhoades - Efficient testing of earthquake forecasting models.md#L137-L139` |
| F04 | model_hjepa.py:421-425 (and 474-477); used at 768-780, 1236-1243, 1017-1028 | Triggering sum over at most `max_events` most recent events in 30 d; drops mainshock and the Omori tail | approximation (unstated) | high | HKJ06 `Hazards/Seismic Hazard and Risk/2006 - Helmstetter - Comparison of Short-Term and Time-Independent Earthquake Forecast Models for Southern California.md#L113-L115`; Ogata 2006 `...Space–time ETAS models and an improved extension.md#L47-L49` |
| F05 | model_pp.py:96-97, 129-132; model_hjepa.py:651-652, 1132-1137 | Truncated-GR log-density lacks the m ≤ Mmax indicator; ∂LL/∂Mmax < 0; lower bound 6.8 is below observed M7.2 | incorrect | medium | Baker 2022 `Books/Seismology/2022 - Baker - Seismic Hazard and Risk Analysis - Cambridge University Press.md#L1114-L1116`; Koravos 2006 `Hazards/Japan/Earthquake/2006 - Koravos - Probabilistic Seismic Hazard Assessment for Japan.md#L67-L71` |
| F06 | model_hjepa.py:1858-1960 (1915, 1923, 1936) | W_r fitted on fold-model latents `oof_z`, applied to main-model z at 848 | incorrect | medium | NB form: Bayona 2022 `Hazards/Seismic Hazard and Risk/2022 - Bayona - Prospective evaluation of multiplicative hybrid earthquake forecasting models in California.md#L151-L153` |
| F07 | benchmark.py:180-185 vs model_hjepa.py:2026, 2067 | `weights[0]=log(rate)` under a softplus link gives a daily rate of log(1+r), not r | incorrect | medium | Rhoades 2011 `...Efficient testing of earthquake forecasting models.md#L137-L139` (the IG contains −(N̂_A−N̂_B)/N) |
| F08 | catalog.py:24, 35; model_hjepa.py:1816-1823; benchmark.py:332-338; doc §10.4 L704 | Moment target equals the observed 2000–2024 release, which includes the test period (Ridgecrest 2019) | incorrect (leakage) | medium | n/a (data hygiene) |
| F09 | model_hjepa.py:2096-2120 | "iid S-test" statistic is Σ log p_c (ordered multinomial); omits −Σ log n_c! of the Poisson joint LL | approximation (unstated) | medium | Zechar 2010 `...Likelihood-Based Tests....md#L87-L91, #L133-L147` |
| F10 | model_hjepa.py:313-323, 414 | HKJ06 M_c(t) formula is correct but used only as an input feature; sub-M_c(t) events stay in targets and triggering sums | approximation (unstated) | medium | HKJ06 `...Southern California.md#L161-L167` |
| F11 | model_hjepa.py:50-115 | Omori–Utsu pdf, CDF, panel moments I0, I1 (closed form + Taylor branch) | correct | low | HKJ06 `...Southern California.md#L125-L127` |
| F12 | model_hjepa.py:118-271, 763-780 | Renewal mean W = 1 + nω∗W, product integration, μ∫W, Ψ, dΨ/ds | correct (converged discretisation) | low | Helmstetter 2002 `Hazards/Multi Hazard/Methods/Hawkes and Point Processes/2002 - Helmstetter - Subcritical and supercritical regimes in epidemic models of earthquake aftershocks.md#L106-L114`; Reinhart 2018 `Hazards/Multi Hazard/Methods/Hawkes and Point Processes/2018 - Reinhart - A Review of Self-Exciting Spatio-Temporal Point Processes and Their Applications.md#L57-L61` |
| F13 | model_hjepa.py:654-685, 751-754 | E[10^{α(M−m0)}] under truncated GR; n = K·κ̄; α·ln10 ≥ β handled by truncation | correct | low | Helmstetter 2002 `...Subcritical and supercritical....md#L62-L74` |
| F14 | model_hjepa.py:1216-1258 | Teacher-forced ETAS log-likelihood (λ_i and compensator) | correct (temporal part) | low | Ogata 2006 `...Space–time ETAS....md#L41-L51` |
| F15 | model_hjepa.py:983-1087 | Branching-cluster simulation: truncated-Omori inverse CDFs, Poisson offspring | correct | low | Reinhart 2018 `...Self-Exciting....md#L57-L61` |
| F16 | model_pp.py:129-132, 154-156, 183-185; model_hjepa.py:1031-1033, 1325-1335 | Truncated-GR pdf, CDF and inverse-CDF sampler | correct | low | Baker 2022 `...Seismic Hazard and Risk Analysis....md#L1114-L1126` |
| F17 | model_pp.py:132; model_hjepa.py:1137, 2053-2054 | Continuous GR with m0 = M_c on rounded magnitudes; no Δm/2 shift | approximation (unstated) | low | Ogata 2011 `Hazards/Seismic Hazard and Risk/2011 - Ogata - Significant improvements of the space-time ETAS model for forecasting of accurate baseline seismicity.md#L165-L165` |
| F18 | model_hjepa.py:1140-1176, 1268-1276 | NB pmf (mean μ, size r) and Janossy log(N!·P_NB) + Σ log marks | correct | low | Bayona 2022 `...multiplicative hybrid....md#L151-L153`; Daley 2004 `Hazards/Seismic Hazard and Risk/2004 - Daley - Scoring probability forecasts for point processes the entropy score and information gain.md#L95-L95`; Reinhart 2018 `...#L105-L113` |
| F19 | model_pp.py:37-53, 118-138 | Marked inhomogeneous-Poisson LL with exactly normalised truncated-normal factors | correct | low | Reinhart 2018 `...#L143-L152`; Daley 2004 `...#L147-L149` |
| F20 | model_hjepa.py:47, 361, 1286-1316 | M0 = 10^{1.5M+9.1}; truncated-GR E[M0]; secular rate μ/(1−n) | correct (magnitude-type caveat) | low | Havskov 2010 `Books/Seismology/2010 - Havskov - Routine Data Processing in Earthquake Seismology - With Sample Data, Exercises and Software.md#L1678-L1682`; Reinhart 2018 `...#L61-L61` |
| F21 | results/l0_l3/iter2/scripts/csep_scoring.py:75-92 | pycsep N (δ1, δ2 ≥ 0.025), S/M/CL (quantile ≥ 0.05), paired T | correct | low | Zechar 2010 `...#L65-L71`; Rhoades 2011 `...#L137-L149` |
| F22 | catalog.py:111, 225-234, 263-278 | FDSN column 10 = magnitude (correct); MagType ignored; `limit=20000` silently truncates; malformed rows silently dropped | approximation (unstated) | low | FDSN text spec [not in library] |
| F23 | model_hjepa.py:729-730, 697-707 | Excitation kernel hard-codes California cos²(34°) ≈ 0.68 and 0.32°; rotated kernel in degree space (no cos φ) | approximation (unstated) | low | Ogata 2006 `...#L75-L75` |
| F24 | model_pp.py:101-103 | Λ_Δ = softplus(·)·Δ·softplus(g(z, log Δ)) is not additive in Δ | approximation (stated, design doc L83-86 and §10.7) | low | design doc only |
| F25 | benchmark.py:273-275; model_hjepa.py:1278-1284 | Test scoring uses a Poisson count for undeclustered windows; the NB head is not used | approximation (unstated) | low | Bayona 2022 `...#L147-L147` |
| F26 | core/scoring.py (whole file) | No CSEP test or information gain present; L4 FZ/CVaR code only | unverifiable (out of layer) | low | n/a |
| F27 | model_hjepa.py:1488-1505 | Fallback "exact inverse-CDF" draw is uniform within a quadrature sub-cell, not f_c; importance weights ignore it | approximation (mis-stated as exact) | low | n/a |
| F28 | model_hjepa.py:454-462, 500, 1245-1258 | HT subsample is fixed per item (seeded), so one draw is reused every epoch; log of HT-estimated λ is Jensen-biased | approximation (stated as "unbiased") | low | n/a |

---

### Details

**F01: the clustered S-test does not test the forecast.** As implemented, for each simulation s:

$$\hat S_s=\sum_{k=1}^{N_{obs}}\log p_{c(x_k^{(s)})},\quad x^{(s)}\sim \text{Cluster}(k_{imm}\!\sim\!\text{Pois}(4.1),\ \alpha{=}0.85,\ b{=}0.95,\ M_{max}{=}7.7,\ \sigma_{km}=0.012\cdot10^{0.5m}),$$

with $\zeta=\#\{\hat S_s\le S_{obs}\}/n$. Zechar defines $\hat S_x=L(\hat\Omega^s_x\mid\Lambda^s)$, with simulated catalogs drawn from the normalised forecast itself ("the simulation procedure is the same as for the M-test", L141). The catalog-based version (Savran 2020, via Hardebeck L208) uses "a suite of simulated catalogs that are consistent with the forecast". Here the daughters are scattered along random strikes, Student-t along strike, up to 42 km, regardless of `p_cell`. Simulated likelihoods therefore fall into low-p cells far more often than the observations do, which pushes ζ up. The design is lenient by construction (docstring: "so sharp fault-aligned priors are not falsely rejected"). The parameters are global constants, not the model's fitted n, α, c, p. This statistic feeds the L0 gate (`s_pass_aniso ≥ 0.80`) and the briefing's "Clustered ETAS S-Test (G05)". **Fix:** simulate the S-test from the model's own `simulate_hawkes_window` plus its spatial mixture, or use pycsep's catalog-based `spatial_test`.

**F02: the GL "exact normalisation" fails for narrow kernels.**

- Implemented normaliser: $Z_k \approx \sum_{q} w_q\,\phi_k(x_q)$ with 3-point GL per 0.5°×0.5° cell. Nodes sit at the cell centre ±0.194°, so the node gap is about 0.19°.
- Allowed kernel widths: $\sigma_{min}\ge 0.025°$ (clamp at L820), and the warm start clips at 0.03°.
- If a component mean lies midway between nodes across strike, the nearest node is about 3.2σ away, so $Z_k$ is underestimated by up to roughly $e^{-0.5\cdot3.2^2}\approx 0.006$ along that axis.
- If the mean lies on a node, $Z_k$ is overestimated (GL weight 0.139° × peak 13.3 ≈ 1.85 for σ = 0.03).

So $\log f_{xy}=\log\phi_k-\log Z_k$ is not a normalised density. Ogata's eq. 8 requires the exact integral $\int\!\!\int_A\lambda$. The gradient of $-\log Z_k$ moves means away from nodes, so maximum-likelihood training can raise its likelihood by shrinking the normaliser rather than by fitting the data. The isotropic ablation (σ ≥ 0.55°) is well resolved, which biases `gain_aniso_vs_iso` in favour of the anisotropic model. `spatial_cell_probs`, which feeds the S-tests, uses the same `cell_k` and is likewise mis-allocated. **Fix:** compute exact bivariate-normal rectangle masses (rotate and use the bivariate-normal CDF), or use adaptive or much finer quadrature with a σ floor tied to node spacing; add a unit test that compares Z_k to a Monte Carlo or `scipy.stats.multivariate_normal` box mass.

**F03: the information gain compares different event sets.** The Rhoades IG is

$$I_N(A,B)=\tfrac1N\sum_i(\ln\lambda_A-\ln\lambda_B)-(\hat N_A-\hat N_B)/N,$$

with the same N observed events for both models. The benchmark computes `ll_hjepa` via `log_likelihood(par, …, h)` with no `ht_scale` or `future_count`, so `ht = 1` and the sum runs over at most 512 sub-sampled events. The baseline multiplies by `ht_b = item["ht_scale"]`, so it effectively sums all $n_{true}$ events. The per-event denominator `total_test_events` counts capped events. In aftershock weeks the two models are scored on different event totals, so the sign of `gain_hjepa_vs_exc` (a gate criterion) is not interpretable. **Fix:** pass `ht_scale` and `future_count` to both, or score uncapped event lists.

**F04: history truncation in the Hawkes terms.** ETAS sums $\sum_{t_i<t}\phi_{m_i}(t-t_i)$ over all past events (HKJ06 eq. 9; Ogata eq. 3). The dataset keeps events in [t₀−30 d, t₀) and then only the last `max_events` of them (96 by default; 256 in the benchmark). After an M7 in California at M ≥ 2.8, hundreds of events occur within the first day, so the mainshock, whose productivity $10^{\alpha\cdot4.3}$ dominates the triggered rate, leaves the token set within hours to days. The 30-day cut also discards the long Omori tail, which with p ≈ 1.1 still carries a substantial share of the expected aftershocks. `MultiScaleCatalogDataset` is documented for the *undeclustered* short-horizon target, so the bias is largest where H9/M11 intend to test. The parametric baseline's `_compute_excitation` uses an uncapped 90-day window, so the comparison is tilted against H-JEPA. **Fix:** keep a separate, uncapped parent list, for example all events in 1–2 years above a magnitude threshold, for the triggering sums.

**F05: Mmax non-identifiability.**

- As implemented: $\log f(m)=\log\beta-\beta(m-m_0)-\log(1-e^{-\beta(M_{max}-m_0)})$ for all m.
- As published (Baker eq. 3.19): "$f_M(m)=0$ for magnitudes outside this range".
- Consequence: $\partial\ell/\partial M_{max}=-\beta e^{-\beta\Delta}/(1-e^{-\beta\Delta})<0$, and no term penalises observed m > Mmax.
- In `model_pp` (no moment loss) the maximum-likelihood estimate drifts towards the lower bound of 6.5. The gradient is tiny (≈ 5e-5 per event), so the reported 7.45 is the sigmoid(0) initial value of 7.5 after slight downward drift. It is not a learned quantity.
- In `model_hjepa` the floor of 6.8 is below the catalog maximum, which is impossible under a truncated law (Koravos L71: Mmax ≥ $M^{obs}_{max}$). Mmax is effectively pinned by the moment hinge, which is itself leaky (F08).
- Doc §10.3's "0.38× budget" and its well-posed-moment argument rest on this parameter.

**Fix:** clamp Mmax at or above the observed maximum (or use a Kijko-type estimator) and add $-\infty$ (or a steep penalty) for m > Mmax.

**F06: the OOF dispersion fit uses the wrong latent space.** $r(z)=\text{softplus}(W_r z)$ is fitted by NB maximum likelihood on `oof_z` from five independently initialised fold models (L1894, 1915, 1936). It is then applied to the main model's $z$ (L848). Independently trained encoders have unrelated latent coordinates (arbitrary rotation and permutation), so $W_r$ has no meaning on the main model's latents. Strong L2 (0.8) probably collapses it to a constant softplus(bias), which would make "endogenous r(z_t)" a single constant. There is also a hidden prior: the monotonicity penalty `relu(corr + 0.35)` forces a negative correlation of r with excitation. The NB formula itself is correct (F18). **Fix:** fit $W_r$ on the main model's latents for held-out windows (time-blocked), or fit a scalar r.

**F07: the stationary baseline is mis-scaled.** The link is $\text{daily}=\log(1+e^{\ell})$, but the code sets $\ell=\log\bar r$, so daily = $\log(1+\bar r)$. For California M ≥ 2.8 ($\bar r\approx 2.1$/day) the result is 1.13/day, about 0.54× the intended rate. The IG term $-(\hat N_A-\hat N_B)/N$ plus the log-ratio then inflates `gain_*_vs_stationary` by roughly 0.1–0.2 nats/event, the same order as the H9 effects reported in doc §10.7. **Fix:** use `log(expm1(r))`, as `fit` already does at L2032.

**F08: the moment target leaks the test period.** `target_moment_rate_nm_yr = 1.26e19` is, per doc L704, the observed 2000–2024 full-catalog release, and the test windows run 2019–2024 (Ridgecrest M7.1). It is used both as a training penalty (hinge [0.5, 1.6]) and as the gate check `0.35 ≤ m0_ratio ≤ 2.5`. Because the moment release is dominated by the few largest events, this is not a negligible leak. The other regions' targets (catalog.py L46-79) have no stated source.

**F09: the iid S-test uses a non-standard statistic.**

- Implemented: $S=\sum_{k}\log p_{c_k}$, with simulated catalogs drawn multinomially with N fixed.
- Zechar's statistic (eqs. 12, 20–21): $L=\sum_c[-\lambda_c+\omega_c\log\lambda_c-\log\omega_c!]$ with $\lambda_c=N_{obs}p_c$.
- With N fixed the two differ by $-\sum_c\log\omega_c!$, which varies between catalogs and penalises within-cell clustering. The code's version is therefore more lenient for clustered observations, and it is not the pycsep S-test, so its pass rates are not comparable with §10's pycsep numbers.
- The quantile definition ($\le$) and the one-sided rule are correct.

**F10: dynamic completeness is applied only as a feature.** HKJ06 eq. 15 is $m_c=m-4.5-0.75\log_{10}t$, and the code reproduces it exactly. HKJ06 then use it to select only events with $m > m_c$ for the rate and likelihood (L167). Here it is only an input feature (`excitation[8]`). Missing early aftershocks remain in the targets, so the teacher-forced fit of c, p and α is biased in exactly the undeclustered windows the dataset targets. **Fix:** censor targets and parents below $m_c(t)$ and integrate the compensator over the time-varying $[m_c(t), M_{max}]$.

**F11: Omori–Utsu primitives (correct).** Implemented:

$$\omega(s)=\tfrac{q}{c}(1+s/c)^{-p},\qquad \Omega(s)=1-(1+s/c)^{-q},\quad q=p-1.$$

This matches HKJ06 eq. 12, $\psi=(p-1)c^{p-1}/(t+c)^p$. I re-derived the panel moments:

- $I_0=(c/A)^q[1-(1+r)^{-q}]$
- $I_1/\!\Delta = (q\,\text{pref}\int_0^r(1+\xi)^{-q}d\xi-I_0)/r$
- the 4-term Taylor series for r < 1e-3 and the q → 1 expansion

All of these are exact. Cancellation at the branch switch costs about 3 digits in float64, which is acceptable.

**F12: renewal (Volterra) mean (correct).** Implemented:

- $W(\tau)=1+\int_0^\tau W(\tau-u)\,n\,\omega(u)\,du$
- $F(\Delta)=\mu\int_0^\Delta W+\sum_j K\kappa_j\Psi(a_j,\Delta)$, with $\Psi=\int_0^\Delta W(v)\,\omega(a+\Delta-v)\,dv$
- $\partial_\Delta\Psi=\omega(a+\Delta)+\int_0^\Delta W'(v)\,\omega(a+\Delta-v)\,dv$

This is the mean-field self-consistency equation of Helmstetter–Sornette (eqs. 7–9, with source term) restricted to an issue-time origin. For a background event, W−1 integrates the resolvent, consistent with the cluster-size result $1/(1-m)$ (Reinhart L61). The product-integration indices (`coef_lo`/`coef_hi`, diagonal solve) and the integration-by-parts identity for dΨ are correct. Piecewise-linear W is a discretisation, and the G24 48-vs-192 check bounds its error below 1e-3. The original Hawkes & Oakes (1974) paper is [not in library]; Helmstetter 2002 L94-96 cites its equivalence.

**F13: productivity and branching ratio (correct).**

$$\bar\kappa=\frac{\beta}{1-e^{-\beta\Delta m}}\cdot\frac{e^{(\alpha\ln10-\beta)\Delta m}-1}{\alpha\ln10-\beta},\qquad K_{\text{eff}}=n/\bar\kappa.$$

This is the truncated-GR analogue of Helmstetter 2002 eqs. 3–5. Allowing $\alpha\ln 10\ge\beta$ under truncation matches their eq. 5 discussion. Hidden assumption: offspring magnitudes follow the window-specific b(z).

**F14: teacher-forced ETAS likelihood (correct temporally).**

$$\ell=\sum_i\log\lambda(\tau_i)-\Big[\mu\Delta+\sum_{past}K\kappa_j(\Omega(a_j{+}\Delta)-\Omega(a_j))+\sum_i K\kappa_i\Omega(\Delta-\tau_i)\Big]+\sum_i\log f_{xy z}+\log f_m.$$

This is Ogata's eq. 2–3 form with a separable marked factor (Daley 2004 eq. 9). The spatial term is a mixture reweighted by $\log(1+\text{exc}_k)$, not a triggering kernel $g(x-x_j)$ as in Ogata eq. 4–5. That is an approximation the code labels as "ETAS-informed".

**F15–F16: simulators and GR sampler (correct).**

- Offset sampling for a parent of age a: $s=A[(1-U\,\Omega_{span})^{-1/q}-1]$, with $A=a+c$.
- In-window child sampling: $\tau=c[(1-U\,\Omega(\Delta-u))^{-1/q}-1]$.
- GR inverse CDF: $m=m_0-\log(1-U(1-e^{-\beta\Delta m}))/\beta$, which matches Baker eq. 3.20.

All verified. The `max_generations = 32` cut is harmless for n < 0.95.

**F17: no magnitude-binning correction.** The Aki/Utsu estimator for rounded data replaces $M_c$ with $M_c-\Delta m/2$ (Ogata 2011 L165). The code uses $m_0=M_c$ in the density and in the baseline's $\hat\beta=1/\overline{(m-m_0)}$, which biases $\hat\beta$ upward if magnitudes are rounded to 0.1. The size of the effect depends on catalog resolution, which is not documented. For ComCat's 0.01-resolution magnitudes it is small, so it does not by itself explain doc §10.3's b = 1.00 vs. 0.84.

**F18: NB count terms (correct).**

$$\log P=\log\Gamma(N+r)-\log\Gamma(r)-\log N!+r\log\tfrac{r}{r+\mu}+N\log\tfrac{\mu}{r+\mu},$$

with variance $\mu+\mu^2/r$, matching Bayona eq. 9 with τ = r. The Janossy version adds $\log N!$, which is correct for indistinguishable points: Daley 2004 L95 gives the "$r!\,s_r$" factor, and the Poisson limit is $N\log\mu-\mu$. Using the marginal time density $m_t(\tau)/F$ with iid marks defines a mixed-Poisson forecast, not the ETAS predictive law. That is an approximation (count correlation only, no within-window ordering).

**F19: `model_pp` likelihood (correct).** The intensity is

$$\lambda=N\cdot\Delta^{-1}\cdot\sum_k w_k\,\mathcal{TN}_{lon}\,\mathcal{TN}_{lat}\,\mathcal{TN}_{dep}\cdot f_{GR}(m),\qquad \ell=\sum\log\lambda-N.$$

This matches Reinhart eq. 8 and its marked form. Axis-aligned truncated normals are normalised exactly via erf, unlike F02.

**F20: moment conversions (correct, with a magnitude-type caveat).** $M_0=10^{1.5M+9.1}$ N·m is consistent with IASPEI $M_W=\tfrac23\log M_0-6.07$. Applying it to ML/Md catalog magnitudes treats them as Mw (F22). The quantity computed is the catalog/GR-implied moment rate; calling it a "Kostrov" rate is a misnomer, since Kostrov relates moment rate to strain rate. Using $\mu/(1-n)$ as the stationary mean rate is correct.

**F21: pycsep usage (correct).** The pycsep path uses $\delta_1,\delta_2\ge0.025$ for the N-test (Zechar L65-71), one-sided quantile ≥ 0.05 for S/M/CL, and `paired_t_test` IG and confidence intervals (Rhoades eqs. 17–18). The `_simulate_catalog` monkey-patch only clips a float-error index and does not change the distribution.

**F22: catalog adapter.** Column 10 of the FDSN text format is the magnitude, so the parsing is correct. However:

- MagType (column 9) is discarded, so mixed magnitude scales are treated as one scale.
- `limit=20000` makes ComCat silently return at most 20k events per chunk. That is safe for California at M2.8 in 90 days but not guaranteed for Japan M3.5 during the 2011 Tohoku sequence.
- Parse failures are silently skipped.
- There is no declustering here: `load_california_catalog_csv` trusts an external `is_mainshock` column, so the Gardner–Knopoff fix of doc §8 cannot be audited from this layer.

**F23: hard-coded California constants and degree-space geometry.**

- The excitation spatial kernel hard-codes 0.68 (≈ cos²(34.4°)) and 0.32° for every region preset. NZ at about 41°S has cos² ≈ 0.57.
- The rotated Gaussian lives in lon/lat degrees, so the learned "strike" is not the geographic strike.
- Ogata uses degree units but scales longitude implicitly through $S_j$.

**F24, F25, F27, F28: minor approximations.**

- **F24:** the design doc already concedes that model_pp's horizon additivity holds only empirically.
- **F25:** a Poisson count is acceptable for relative IG between two Poisson forecasts, but absolute N-type consistency on undeclustered windows needs NB (Bayona L147).
- **F27:** the "exact" fallback draw is a sub-cell uniform, used only after 40 rejections, so it is rare.
- **F28:** the HT estimator is unbiased over draws, but one fixed draw per window is reused every epoch.

**F26: scoring.py is out of layer.** `core/scoring.py` implements Fissler–Ziegel, Rockafellar–Uryasev CVaR and MFIS estimators (L4). It contains no N/L/S/M test or IG and should be audited with L4.

---

### Assumptions (hidden or unstated)

1. **Magnitudes.** All catalog magnitudes are treated as homogeneous and as Mw (moment conversion), and as continuous (no binning correction). MagType is ignored.
2. **Completeness.** M_c = 2.8 is constant in space and time, including the first hours after large mainshocks. HKJ06 M_c(t) is only a feature (F10).
3. **Units.** Space is a lon/lat rectangle with densities per deg² per km. There is no equal-area correction, and the rotated-kernel anisotropy is in degree space. The CSEP grid is the same 0.5° rectangle, not the RELM polygon.
4. **Separable intensity.** λ = total(t) · f_space(z) · f_depth|component · f_GR(m). Within a window the magnitude is independent of location, and depth is independent of (x, y) within a component. Triggered events are placed by reweighting mixture components, not by a triggering kernel.
5. **History.** It is truncated to 30 days and `max_events` (F04). The ETAS parameters n, α, c, p are global scalars shared across regions and windows, while b varies with z and therefore K_eff = n/κ̄(b) varies too.
6. **Declustering.** It happens upstream via a CSV flag (`is_mainshock`). The vetted Gardner–Knopoff port is not in scope or tested. The L0 dataset docstring says "undeclustered", while §8–§10 results are on declustered data: two different targets share one code path.
7. **Moment targets.** They are taken from observed releases that overlap the test period (F08); non-California targets are unsourced.
8. **Branching subcriticality.** It is imposed by the parameterisation n = 0.95·σ(·), not estimated. A supercritical fit is impossible by construction.
9. **NB dispersion.** The prior that r decreases with excitation is injected by a penalty (F06).

### Numerical problems

- **Normalisation:** F02 (GL normaliser) and F05 (support indicator) are the two places where the "density" is not a density.
- **Units and links:** F07 (softplus vs. log). The rest is consistent: rates per day, horizon in days, β = b·ln10, base-10 productivity 10^{α(M−m0)} as in HKJ06 eq. 11. Ogata 2006 eq. 3 uses e^{α(M−Mc)}, so α values are not directly comparable across these sources.
- **Clamps:**
  - `total.clamp_min(1e-6)` and `m_ev.clamp_min(1e-12)` are harmless.
  - The diagonal clamp `diag ≥ 1e-6` in the Volterra solve hides a near-critical blow-up rather than flagging it.
  - `kappa` caps M at Mmax for productivity even when observed M > Mmax (interacts with F05).
- **Seeds:** HT subsample seeds are deterministic per window (F28). The fold-model seeds in OOF are independent of the main model's, which is the root of F06. `torch.get/set_rng_state` around `disp_r` init preserves reproducibility, which is fine.
- **Leakage:**
  - F08 (moment target).
  - `run_seisgno_hjepa_verification.py:424` sets the spatial prior from *all* raw events. That is an L4 driver, so it is noted here only.
  - The benchmark's warm start, baseline and dispersion fit use train indices only.
  - The JEPA target view uses future events only inside the no-grad target encoder; I found no path into the rate head.

---

### Tests

| test | what it checks | independent truth? |
|---|---|---|
| G24 (1) interval additivity | `F(d1)−F(0) + F(d12)−F(d1) = F(d12)` | **Tautological**: telescoping of the code's own differences on one shared grid. |
| G24 (2) "FTC vs Gauss–Legendre" | integral of `conditional_mean_intensity` vs `F` | Self-consistency of Ψ vs dΨ on the same W grid. Catches a Ψ/dΨ mismatch but not a wrong W. |
| G24 (3) 48 vs 192 grid | discretisation convergence | Convergence only, not a truth check. A closed-form comparison (exponential kernel: $W(\tau)=1+\frac{n}{1-n}(1-e^{-(1-n)\tau/\theta})$) is missing. |
| G24 (4) age awareness | qualitative ratio | Weak. |
| G25 Chapman–Kolmogorov / mean | Monte Carlo branching simulation vs Volterra mean, plus a re-issue tower | **The only genuinely independent check** (two different algorithms). Tolerance 3·SE + 3–5% with 400 sims at n ≈ 0.75 is loose. |
| G25 secular ratio | `sec/bg == 1/(1−n)` | **Tautological** (that is the definition at L1315). |
| G25 teacher-forced LL | finite, non-zero gradients | No value check against a reference ETAS likelihood (e.g., brute-force O(N²) or an external package). |
| NB Poisson limit + pmf sum | NB pmf normalisation; large-r limit | Independent and valid, but covers the formula only. |
| `test_fit_endogenous_dispersion_oof` | r in [0.1, 251], LL finite | No calibration check; cannot detect F06. |
| `test_csep_clustered_etas_s_quantiles` | asserts `q_clust ≥ q_iid` | **Enshrines the leniency** of F01. A valid gate would draw observed catalogs from the forecast and check that quantiles are uniform (≈ 5% rejection at α = 0.05). |
| streamer test | dedup, mock FDSN | Mock only; does not exercise the 20k truncation or MagType handling. |

**Tests that are missing:**

- rotated-kernel and cell-mass normalisation vs Monte Carlo (would catch F02);
- GR sampler vs analytic CDF (KS test);
- Mmax support and identifiability (F05);
- S-test calibration under its own null (F01, F09);
- symmetric HT scoring in the IG (F03).

The briefing's "13/13 PASS" therefore says little about statistical correctness of L0/L1.


## Layer report: L2_ground_motion

### Audit: L2 ground motion and the hazard integral (branch `filippo`)

Scope: `eq_jepa/l2_generator.py`, `eq_jepa/l2_neural.py`, `hazard_curve.py`, `ground_truth.py`, `continuous_ground_truth.py`, `spatial_ground_truth.py`, `tree_ground_truth.py`, `core/disaggregation.py`, `core/gaussian.py`. I followed imports into `continuous_env.py`, `spatial_env.py`, `tree_env.py`, `methods/gpmc_ais.py`, `eq_jepa/l3_multifidelity.py` and the tests and scripts only where needed. Literature paths are relative to `Literature_MD/`. "BakerBook" means `Books/Seismology/2022 - Baker - Seismic Hazard and Risk Analysis - Cambridge University Press.md`.

### Summary

- **The spatial portfolio ground truth draws iid residuals at each site.** `spatial_env.sample_pga_field_batch` has no between-event term and no spatial correlation. Diversification is therefore built into L = Σ PGA_k, so portfolio VaR and CVaR, and every method benchmarked against them, are biased low (F1). The design notes themselves say that portfolio CVaR is undefined without this correlation.
- **The advertised Afshari–Stewart duration scaling (A12) never reaches L3.** Every L3 call to `synthesize_waveforms` omits `mag` and `r_hyp_km`. The `NeuralL2Generator` class that the benchmark scripts use ignores them anyway. In practice every waveform therefore has the same M-independent envelope of about 6 s (F2). When the scaling is active, the fixed 10-s record cuts off M ≥ 7 envelopes before their peak (F3). The duration law itself is not the published model (F4).
- **`ergodic_crustal_gmm` is not BSSA14.** It is described as "NGA-West2 / BSSA14-calibrated", but its functional form and coefficients are invented. It uses R_hyp with an M-dependent fictitious depth h(M), a linear-only Vs30 term, and M-independent τ and φ. No fitting code or comparison against published BSSA14 values exists. Every L2 median and sigma depends on it (F5).
- **The waveform phases are deterministic functions of the same z_gm that sets spectral shape.** There is no white noise, so this is not a stochastic ground-motion model. Record-to-record variability at fixed Sa(T₁) is not independently represented, which undercuts the "waveform-borne variance floor" argument (design doc §4.2) if it is run on this generator (F6).
- **The importance weights used by `hazard_curve_from_samples` are not p/q (cross-layer issue).** `gpmc_ais` clips Gaussian proposal draws onto the bounds of the truncated priors, which creates point masses there. It also evaluates the defensive component with an untruncated Gaussian density while sampling it from the truncated prior. The "plain, unbiased" IS hazard curve is therefore biased (F16).
- **The "exact" continuous ground truth is not exact.** It integrates a step function of m_max (0.1-unit magnitude grid) with 8-point Gauss–Legendre quadrature. By hand calculation, the prior mass with m_max ≥ 7.0 (the configurations that contain the M7.0 bin) is 0.124 under the quadrature against 0.207 in truth, so the rarest-level targets are biased (F17).
- **The default band calibration does not reproduce the sampled Sa(T₁).** With `band_calibrate=True` the realised Sa(T₁) of the waveform is not the hazard-sampled Sa(T₁), and L3 hard-codes T₁ = 0.60 s in some calls. The hazard consistency at T₁ that L2 exists to provide is lost (F7).
- **The closed-form lognormal machinery is correct, and there are no L2 truth tests.** The lognormal VaR/CVaR/disaggregation code (`core/disaggregation.py`), the Baker–Jayaram correlation and the Gaussian tilt likelihood ratio all match their sources. None of the tests checks L2 against an independent truth; they are monotonicity or self-consistency checks only.

### Findings table

| id | location | issue | verdict | impact | source |
|---|---|---|---|---|---|
| F1 | spatial_env.py:206-214 → spatial_ground_truth.py:40-54 | iid per-site ε; no δB, no spatial correlation, so portfolio tail biased low | incorrect | high | BakerBook#L5249-L5257 |
| F2 | l2_generator.py:425-458, 619-697; l3_multifidelity.py:398,528,619 | A12 duration scaling never wired into L3; the benchmark class ignores mag and R | incorrect | high | Gong 2023#L57; Withers 2019#L137 (AS16 itself not in library) |
| F3 | l2_generator.py:173-174, 427-433 | 10-s record with D5-95 up to 45 s; M ≥ 7 envelope peak falls after the record ends | incorrect | medium | Hu 2018 (R&DK q(t))#L75-L79 |
| F4 | l2_generator.py:79-98; l2_neural.py:136 | "Afshari–Stewart-style" duration is an invented law; comments disagree with the formula; the two modules use different M-scaling | approximation (unstated) | medium | Gong 2023#L57; Withers 2019#L137 |
| F5 | l2_generator.py:101-149 | "BSSA14-calibrated" GMM uses an invented form and coefficients, R_hyp + h(M), linear site term, M-independent τ/φ | unverifiable | high | Boore 2014#L353-L383 |
| F6 | l2_generator.py:414-458 | deterministic phases from z_gm; no stochastic excitation; shape and phase share one latent | approximation (unstated) | high | Hu 2018#L63-L79 |
| F7 | l2_generator.py:460-468, 690-697 | default band calibration leaves Sa(T₁) unmatched (±0.5 ln clip); L3 passes T₁ = 0.60 | approximation (unstated) | medium | BakerBook#L3429-L3435 |
| F8 | l2_generator.py:354-378 | PSA by FFT: transfer function correct, but response truncated at record end, with wrap-around at long T | approximation (unstated) | low | [not in library] Chopra, *Dynamics of Structures*, ch. 6 |
| F9 | l2_generator.py:207-244, 299-303 | CS construction: marginal N(μ,σ²) exact, but cross-period correlation and AvgSa-ε consistency only approximate | approximation (partly stated) | medium | BakerBook#L3429-L3435; BJ2008#L49-L59 |
| F10 | l2_generator.py:34-59 | Baker–Jayaram 2008 ρ(T₁,T₂) | correct | low | BJ2008#L49-L59 |
| F11 | l2_generator.py:152-163, 341-349 | Gaussian mean-shift likelihood ratio and inter-event tilt | correct | low | [not in library] Owen 2013, *MC theory*, §9.1 |
| F12 | l2_generator.py:171-172, 336-343 | within-event spatial correlation ρ₀·exp(−d/96 km) with a 0.51 nugget; provenance is an internal "gate"; not the J&B form | unverifiable | medium | BakerBook#L5155-L5161, #L5185-L5189; Weatherill 2015#L112-L116 |
| F13 | l2_neural.py (whole file) | dead code; flow trained at cond = 0 but evaluated at real cond; promised renormalisation missing; env decoder unused; duplicate class name | incorrect | low | — |
| F14 | l2_generator.py:541-617 | neural decoder "calibration": 25 Adam steps, ad hoc z_est, in-sample; then mostly undone by the 3-step refinement | unverifiable | low | — |
| F15 | core/disaggregation.py:56-168; ground_truth.py | lognormal exceedance, partial expectation, mixture VaR root, CVaR, q_disagg | correct | low | BakerBook#L3247-L3257, #L3090-L3092 |
| F16 | hazard_curve.py:82-102 (with gpmc_ais.py:54-69) | iw ≠ p/q: clipped proposal draws plus wrong defensive density, so the "unbiased" curve is biased | incorrect | high | BakerBook#L3118-L3144 (MC PSHA); [not in library] Owen 2013 §9.1 |
| F17 | continuous_ground_truth.py:64-125; continuous_env.py:237-265 | GR point-mass grid; hazard is a step function of m_max but is integrated by Gauss–Legendre; "exact" truth is biased | approximation (unstated) | medium | BakerBook#L1247-L1249 |
| F18 | continuous_ground_truth.py:228-257; hazard_curve.py:38-79 | `percentile` ignored (v is per-event VaR₀.₉₉, stored as `v95`); "hazard" in two units (P vs λ = νP); two fractile definitions | approximation (unstated) | low | BakerBook#L3096-L3104 |
| F19 | spatial_ground_truth.py:40-71 | "ground truth" is MC (500k draws); q* from 128 draws per path (zeros for rare paths); shared env.rng | approximation (unstated) | medium | — |
| F20 | tree_ground_truth.py; tree_env.py:113-127; ground_truth.py | closed-form targets over path mixtures (equivalent to the mean-hazard distribution) | correct | low | BakerBook#L3090-L3094 |
| F21 | l2_generator.py:62-76 | flat-earth epicentral distance plus R_hyp = √(R_epi² + z²) | correct | low | design doc §9.3 |
| F22 | scripts/hazard_curve_example.py:52-56, 156-160 | `PERCENTILES` unused; `spec.mu0`, `tau_mu`, … do not exist, so the script crashes at the summary step | incorrect | low | — |

### Details

**F1 (spatial portfolio residuals).** As implemented:

$$\ln PGA_{k}=\mu_a+\mu_b(M-M_{ref})-\gamma\ln(d_k+r_0)+\sigma\,\varepsilon_k,\qquad \varepsilon_k\stackrel{iid}{\sim}N(0,1).$$

Baker's procedure is to "Sample a between-event residual, δB_i … Sample within-event residuals, δW_{i,j}, for all sites … from the joint distribution specified by the GMM and the correlation model" (BakerBook#L5255-L5256). With iid ε, the variance of the sum L = Σ_k PGA_k shrinks roughly as 1/K, so VaR₉₅ and CVaR₉₅ for 10 sites are strongly biased low. `spatial_ground_truth` and every spatial method inherit this. The rupture is also a point that does not scale with M. The correct structure already exists in `LatentL2Generator.sample_portfolio_spectra`, but the spatial benchmark does not use it.

**F2 (duration scaling not wired).** `LatentL2Generator.synthesize_waveforms` applies D5-95(M, R) only `if mag is not None and r_hyp_km is not None`. All three L3 calls (`l3_multifidelity.py:398,528,619`) omit both arguments. The class instantiated by the benchmark and audit scripts (`l2_generator.NeuralL2Generator`) overrides the method and never uses `mag` or `r_hyp` except when splitting into chunks. Every waveform in the pipeline therefore uses the same base envelope (`_envelope_tf`) whatever the magnitude. COAUTHOR_BRIEFING lists "Afshari-Stewart D_5-95 (A12)" as an L2 feature; it is inactive.

**F3 (fixed 10-s window).** `waveform_duration_s = 10.0`. The envelope is

$$e_f(t)=\big(t_{rel}/(2.2/s)\big)^{1.6+0.3f_n}e^{-(0.42+0.36f_n)s\,t_{rel}},\qquad s=\mathrm{clip}(6/D_{5-95},0.25,2.2).$$

At M ≥ 7 (s ≈ 0.25–0.36) the low-frequency envelope peaks at about 1.6/(0.42 s) + 0.65 ≈ 11–16 s, which is after the record ends. The record then stops at peak amplitude and is renormalised by its in-window maximum. Rezaeian–Der Kiureghian modulating functions q(t) = α₁t^{α₂−1}e^{−α₃t} are tied to D5-95 and t_mid over the full record (Hu 2018#L75-L79). Duration effects on degrading-SDOF collapse saturate artificially.

**F4 (duration law).** As implemented:

$$D=\mathrm{clip}\big[(e^{1.12(M-5.5)+1.05}+0.075\min(R,80)+0.035(R-80)^+)\,(V_{S30}/760)^{-0.28},\;2,\;45\big].$$

The published source term is the Brune inverse corner frequency, $D_S=(\Delta\sigma/M_0)^{-1/3}/(4.9\cdot10^6\beta)$ with M-dependent Δσ (Gong 2023#L57). The path term has "distance breaks at 10 and 50 km", and the site term depends on Vs30 and basin depth (Withers 2019#L137). The code comments say the source term gives about 6.5 s at M6.5 and about 18 s at M7.5. The formula actually gives 8.8 s and 26.8 s. `l2_neural` uses ln D ∝ 0.43 M against 1.12 M here. AS16 coefficients are [not in library] (Afshari & Stewart 2016, *Earthquake Spectra* 32(4)).

**F5 (GMM is not BSSA14).** The implementation is

$$\mu=c_0(T)+f_{mag}+c_{geom}\ln(\sqrt{R_{hyp}^2+h(M)^2}/10)+c_{anel}(R_{eff}-10)+c_{site}\ln(V_{S30}/760),$$

with every coefficient written as an ad hoc tanh or quadratic function of ln T. BSSA14 is $\ln Y=F_E+F_P(R_{JB},M)+F_S+\varepsilon_n\sigma(M,R_{JB},V_{S30})$, with $F_P=[c_1+c_2(M-M_{ref})]\ln(R/R_{ref})+(c_3+\Delta c_3)(R-R_{ref})$ (Boore 2014#L353-L379). BSSA14 uses R_JB with a period-dependent constant h. Using R_hyp for large ruptures overstates distance and understates near-fault motion. BSSA14 also has nonlinear site terms and M-dependent τ and φ. Nothing in the repository fits or compares these coefficients to BSSA14 tables. The "calibrated" claim is unsupported, and the absolute hazard level is unverifiable.

**F6 (deterministic phases).** The phase is

$$\phi_f=1.73f+0.618\,s_{off}+\sum_k z_k\sin(0.91k(f+1)),\qquad a(t)=9.81\sum_f A_f\,e_f(t)\cos(2\pi f t+\phi_f).$$

The waveform is a deterministic function of (Sa, z_gm). The same z_gm sets both the spectral shape and the phases, and z_gm = 0 always gives the same waveform. R&DK instead filter white noise ω(τ) through a time-varying SDOF filter (Hu 2018#L65-L73). The doc's §4.2 claims that 24–33% of the variance is "waveform-borne" at fixed Sa; any reproduction of that with this generator measures a parametrisation artefact, not record-to-record variability.

**F7 (Sa(T₁) not preserved).** Band calibration multiplies the waveform by $\exp(\mathrm{clip}(\overline{\ln(Sa^{tgt}/Sa^{real})}_{[0.2T_1,2T_1]},\pm0.5))$. Only the non-default branch rescales so that the realised Sa(T₁) equals the target exactly. The 3-step matching uses ratios clipped to [0.35, 2.85] with no convergence check. The CS target (BakerBook#L3431-L3433) is honoured in distribution only before synthesis. L3 also synthesises at a hard-coded T₁ = 0.60 (line 398) regardless of the asset's period.

**F8 (FFT PSA).** $H(\omega)=-\omega_0^2/(\omega_0^2-\omega^2+2i\zeta\omega_0\omega)$ is the correct pseudo-acceleration transfer function for numpy's $e^{-i\omega t}$ convention. However, `resp[:, :Nt]` drops the free vibration after the record ends. Padding is only up to the next power of two (≈10.5 s), so for T = 5 s the wrapped tail keeps about e^{−0.063·10.5} ≈ 0.52 of its amplitude. Long-period matching is biased; T₁ ≈ 0.6 s is negligibly affected.

**F9 (conditional-spectrum construction).** As implemented:

$$\ln Sa_i=\mu_i+\rho_i\varepsilon\sigma_i+\sigma_i\sqrt{1-\rho_i^2}\,(Bz)_i,$$

where B holds the top-10 eigenvectors with rows renormalised to unit norm. This matches the CMS and conditional standard deviation of BakerBook Eq. 7.27–7.28 (#L3431-L3433), and the marginal is exactly N(μ_i, σ_i²). It is correct for single-period hazard. However:

- ρ_i uses R_bj w / √(wᵀR_bj w), which assumes equal σ across periods.
- Truncating to rank 10 and renormalising rows distorts the off-diagonal correlations.
- B is not constrained to be orthogonal to the AvgSa direction, so ε is not exactly the AvgSa epsilon.
- With a bank present, 60% of the covariance comes from raw-spectrum residuals about ln AvgSa, not GMM residuals. These include M- and R-driven shape differences between records, which are not aleatory correlation.

**F10.** C1–C4 and the case logic match BJ2008 Eqs. 5–6 exactly (BJ2008#L49-L59). BJ2008 was fitted to GMRotI50, while the bank is RotD50; this is a minor difference.

**F11.** The tilt likelihood ratio is $\log(p/q)=-\delta^\top(z-\tfrac12\delta)$ for p = N(0, I) and q = N(δ, I), which is correct. Clipping at ±60 biases the weights only in extreme cases. "Girsanov" is a misnomer for a finite-dimensional likelihood ratio. In `sample_portfolio_spectra` only η is tilted and the weight covers only η, which is consistent.

**F12 (portfolio spatial correlation).** The code uses $C_{jk}=0.486\,e^{-d/96}$ for j ≠ k. J&B use $\rho(h)=e^{-3h/b}$ with $b=8.5+17.2T$ km for T < 1 s, about 19 km at T = 0.6 s (Weatherill 2015#L114). The code's e-folding distance is 96 km against roughly 6 km there, combined with a 0.51 nugget. A nugget-plus-exponential form is admissible (BakerBook#L5185-L5189). The parameters come from an internal "Gate E1b site-term sill" that I cannot verify, and a site-term (δS2S) correlation is being applied to within-event residuals.

**F13 (`l2_neural.py`).** No script imports it, but:

- The flow's MLE is trained with `cond_dummy = zeros` and evaluated at real (M, R, Vs30).
- The comment "Re-normalize marginally so unit-variance … holds strictly" has no matching code, so marginal σ ≠ GMM σ.
- The "BJ2008 covariance regulariser" penalises only per-dimension variance.
- `env_decoder` is trained but never used in synthesis.
- The duration RMSE is in-sample.
- A second class with the same name exists in `l2_generator.py`.

**F14 (neural decoder calibration).** `z_est = centered @ B / k` is not an inverse of the generator, and 25 optimiser steps on 94 records leave the decoder close to its random initialisation. The 3-step amplitude refinement largely overrides `d_log_amp`. Its effect cannot be verified.

**F15 (closed-form lognormal targets).** The code computes:

- $P(Y>v)=\Phi((\mu-\ln v)/\sigma)$;
- $E[Y1\{Y>v\}]=e^{\mu+\sigma^2/2}\Phi((\mu+\sigma^2-\ln v)/\sigma)$;
- $F(v)=\sum_s p_s\Phi((\ln v-\mu_s)/\sigma_s)$ solved by Brent's method;
- $\mathrm{CVaR}=\sum_s p_s E[Y1\{Y>v\}|s]/(1-\alpha)$;
- $q_{disagg}(s)\propto p_s P(Y>v|s)$.

All are correct for a continuous lognormal mixture. q_disagg is BakerBook Eq. 7.10 (#L3257) with branch prior in place of rupture rate. q_star is zero-variance only for the numerator at known v; the code states this.

**F16 (biased IS hazard curve).** `hazard_curve_from_samples` computes $\hat H(y)=n^{-1}\sum_i w_i1\{y_i>y\}$, which is unbiased only if $w_i=p(\theta_i)/q(\theta_i)$ with q the true sampling law. Two things break that:

- In `gpmc_ais`, proposal draws are clipped onto [b_lo, b_hi] × [mmax_lo, mmax_hi], creating atoms. With the prior mean 7.0 and standard deviation 0.3, about 37% of proposal draws land exactly at m_max = 7.1. These atoms are weighted with a Gaussian *density*.
- The defensive draws come from the truncated prior, but q_mix uses the untruncated Gaussian density, understating that component's density by about 1/0.53.

Both the mean and the fractile hazard curves are therefore biased.

**F17 (quadrature over m_max).** Magnitudes are point masses on 5.0, 5.1, …, ≤ m_max with weights ∝ e^{−β(m−m_min)}. Interior ratios match Baker's bin probabilities (BakerBook#L1249), but the end bins get full rather than half weight. Exceedance is a step function of m_max with jumps every 0.1. Gauss–Legendre on [5.9, 7.1] puts nodes at 6.978 and 7.076. Its normalised weight for "M7.0 bin present" is 0.124, while the truncated-normal prior gives P(m_max ≥ 7.0) = 0.207. Sampling methods integrate the true prior, so part of their measured "error" is quadrature bias in the truth. The bias is largest at the rarest thresholds, where M7.0 dominates. I have not run anything, so its size in hazard or CVaR terms is unquantified.

**F18 (naming, units, fractiles).** v solves $\sum_k w_k\nu P_k(Y>v)=10^{-4}$ with ν = 0.01, so it is the per-event VaR at 0.99, not VaR₉₅. `percentile` is stored but unused. `exact_hazard_curve` returns per-event P, while `compute_hazard_curves` returns λ = νP. `weighted_quantile` interpolates mid-CDF points, whereas BakerBook Eq. 6.39–6.40 (#L3098-L3102) and `compute_hazard_curves` use the step inverse. `node_mus` and `node_sigmas` are arbitrary leaf slices.

**F19 (spatial ground truth is Monte Carlo).** v is `np.quantile` of 500k MC losses, and CVaR is the empirical tail mean, so the "ground truth" carries MC error. $q^*(s)\propto p_s\hat P\hat E[L|L>v]$ uses 128 draws per path, so rare high-loss paths can get q* = 0. The result also depends on the RNG state of `env.rng`, which is shared with the methods.

**F20 (tree and logic-tree targets).** Each path is a single lognormal leaf, and the path-weighted mixture is the distribution behind the mean hazard curve (BakerBook#L3092). The code is correct for this toy model. There is no rate ν, so these are per-event, not annual, quantities.

**F21 (distance).** Equirectangular distance in km with R_hyp = √(R_epi² + z²) is accurate to well under 1% at the scales used. Correct.

**F22 (example script).** `y_grid_from_percentiles` ignores `PERCENTILES` and returns the default 0.05–2 g grid. The summary dict reads `spec.mu0`, `tau_mu`, `tau_sigma` and `s_max`, which do not exist on `ContinuousEpistemicSpec`, so the script raises AttributeError after plotting.

### Assumptions (hidden or unstated)

- **Hazard is per event, not annual, everywhere except `continuous_ground_truth`.** The discrete and tree environments have no activity rate. VaR/CVaR are taken over the mixture of epistemic and aleatory uncertainty, i.e. the mean-hazard distribution. CVaR over epistemic fractiles is never computed.
- **The GMM is ergodic, with a point source at R_hyp and M-independent σ.** There is no hanging-wall, directivity, basin or nonlinear site effect. Vs30 is a single number per run (`cfg.vs30`) shared by all sites.
- **ε is untruncated.** This is consistent with BakerBook#L2000-L2002 and Strasser et al. The ln Sa clip to [−12, 4] (Sa ≤ 55 g) is immaterial.
- **The spectral-shape latent is assumed to be N(0, I)** and independent of (M, R). The flow version claims conditioning but was trained without it (F13).
- **The fixed 10-s record and 0.02-s time step** (Nyquist 25 Hz) are taken as adequate for all M; DEFAULT_PERIODS reach 0.04 s, which is exactly at Nyquist.
- **The same 94-record bank** fits the PCA basis, calibrates the decoder and, per the docstring, underpins "Gate G22b 2.8% deviation". If that gate is evaluated on the same bank, the result is in-sample.
- **The IS hazard curve from one run "answers every threshold".** This is true of the expectation only. Low fractiles (5%) need samples in low-hazard θ regions, which a proposal tilted toward the tail undersamples, so their variance is high and unreported.

### Tests

- **No test checks the hazard integral, disaggregation, VaR/CVaR or the ground-truth modules** (`ground_truth`, `continuous_ground_truth`, `spatial_ground_truth`, `tree_ground_truth`, `hazard_curve`, `core/disaggregation`). There is no comparison with MC, with BakerBook worked examples (e.g. Table 3.4 or §6.3.3), or between quadrature orders (deg 8 vs 32).
- **The L2 tests are tautological or monotonic only:**
  - `test_seisgno_and_mfis_gates.py:231-233` checks that D(M7.5) > 2.5·D(M5.0) for the code's own law, not against AS16 values.
  - `test_hjepa_g01_g05_and_ingestion.py:187-194` checks only that Sa is larger on soft soil than on rock.
  - `test_hjepa_g01_g05_and_ingestion.py:203-227` checks only shapes, positivity and that the larger M gives larger IDR.
  - The G11′ `W_max` certificate tests the code's weights against its own analytic bound.
- **Nothing tests BJ2008 against published values** (e.g. ρ(0.1, 1.0)), the GMM against BSSA14 medians, the realised Sa(T₁) of synthesized waveforms against the target, or the empirical cross-period correlation of generated spectra against R_bj.
- **No test exercises `l2_neural.py`.**
- **The `hazard_curve_example.py` "exact vs IS" comparison** would inherit both F16 (biased weights) and F17 (biased quadrature truth), and it crashes before writing its summary (F22).


## Layer report: L3_structural

### Audit — L3 asset response, SeisGNO surrogate, multi-fidelity estimation (branch `filippo`)

Scope: `eq_jepa/seisgno.py`, `eq_jepa/l3_multifidelity.py`, `eq_jepa/sdof.py`, `eq_jepa/test_sdof.py`, `tests/test_seisgno_and_mfis_gates.py`. I followed imports into `core/scoring.py` (`estimate_mfis_tail_risk`, `_exact_mfis_var_and_mono_violation`), `methods/hjepa_pipeline_is.py::query_probability`, `eq_jepa/l2_generator.py` (only for `waveform_dt`, the period grid and Sa scaling) and `envs/asset_pomdp.py:510-525` (the consumer of `hysteretic_energy_ratio`). Literature paths are relative to `Literature_MD/`. I read everything and ran nothing.

### Summary (most serious first)

- **The "exact" frame NLTHA reference solver (fidelity 2 truth and the SeisGNO training target) is not an exact frame analysis.** Joint rotations are recovered with the *elastic* static-condensation matrix `T_cr` after hinges yield, so moment equilibrium at the joints no longer holds. Each member's two ends are also clipped one at a time against a coupled 2×2 stiffness, which is not a valid plastic return mapping (F1, F2).
- **Collapse ductility is discontinuous and does not rise steadily with α.** Any α ≥ −1e-4 gets an imposed cap of μ_c = 30, while α = −0.03 gets 34.3. A retrofit that raises α from −0.03 to 0 therefore *lowers* collapse capacity. The cap of 30 is also exactly the "imposed ductility cap" that the design note rules out (F4).
- **The MFIS estimator is not "exactly unbiased", despite the docstring.** VaR `v_hat` is computed from the same Bernoulli HF draws ξ, and the estimator is self-normalised. The formula is a Horvitz–Thompson difference estimator: it is neither the Peherstorfer–Willcox MFMC estimator nor Hansen–Hurwitz, so both attributions are wrong. The Tier-C "envelope" applies a *displacement*-RRMSE bound as if it bounded *loss*, so it is not a valid bound (F15, F14).
- **"Split-conformal bound, 100 % coverage" is overstated.** The multiplier is clipped to [1, 2.5], which removes the finite-sample guarantee. Coverage and Pearson r are computed in-sample on the whole calibration set. Rows are grouped (4 records per graph), so they are not exchangeable. The SeisGNO paper itself says this coverage is "an empirical property rather than a distribution-free guarantee" (F13).
- **The three fidelities feed the same loss function and the same μ_c with different quantities.** μ_d means SDOF global ductility at fidelities 0/1, maximum *story* ductility for the 3-story MDOF, and roof drift over *first-yield* roof displacement for the frame and SeisGNO. Fidelity 1 also uses PGA as "peak floor acceleration". On top of that, the LF head hard-codes the SDOF identity ln μ = ln(Sa/η), yet by default it is trained on MDOF story ductility (F5, F7, F8).
- **MDOF hysteretic energy is overcounted.** Per-step work is clamped at ≥ 0, so the elastic loading work of every half-cycle is counted, even for a structure that never yields. This energy feeds the Park–Ang damage update in the POMDP (F9).
- **The SDOF "cyclic degradation" model is only in-cycle negative stiffness** (bilinear kinematic hardening). It has no cyclic strength or stiffness degradation, contrary to the design note and the module docstring (F19). The central-difference recursion itself matches Chopra (F18).
- **Most SeisGNO "gate" tests are tautological** (G16, G17, G21, A16/A17, the retrofit softmax sum, and the G11′ ESS clause). No test compares `frame_nltha_reference`, `mdof_3story_response` or a trained SeisGNO against an independent solver.

### Findings table

| id | location | issue | verdict | impact | source |
|---|---|---|---|---|---|
| F1 | seisgno.py:512-524, 887-890, 926, 1004-1005, 1550 | Elastic condensation `u_c = T_cr u_r` (T_cr from elastic K_cc) is reused after yielding, so joint moment equilibrium fails | incorrect (as an "exact" reference); unstated approximation | high | Books/Seismology/2020 - Chopra - Dynamics of Structures …md#L1557-L1557 |
| F2 | seisgno.py:927-930 | Hinge update `s_h ← clip(s_h + (1-α) k_bend Δκ)` clips each end of a coupled 2×2 stiffness separately; not a consistent return map (a yielded end still passes 2EI/L·Δκ to the other end) | incorrect | medium-high | standard elastoplastic return mapping (Simo & Hughes 1998) [not in library] |
| F3 | sdof.py:69-94; l3_multifidelity.py:528-533 | No sub-stepping; dt = 0.02 s against periods from 0.04 s violates Δt/T < 1/π. The resulting NaN is reported as "collapse" | incorrect (latent: the fidelity ≥ 1 path is currently uncalled) | low (now) / high if used | Books/Seismology/2020 - Chopra …md#L200-L204 |
| F4 | l3_multifidelity.py:60-65, 141-148 | μ_c = max(2.5,(1-α)/|α|) for α < −1e-4, otherwise 30: discontinuous, and not monotone in α. The 30 is an imposed cap | incorrect vs design note | medium-high (L5 retrofit ranking, collapse atom) | docs/l0_l3/EQ-JEPA_sequential_definition.md L128-133 (design note) |
| F5 | l3_multifidelity.py:130-134, 369-424 | AdditiveElasticHead forces ln μ → ln(Sa/η) as Sa → 0. That identity holds only for an SDOF with Sa = PSA at the exact T1, ζ. Default `target_fidelity=2` (MDOF story ductility) breaks it; Sa is also snapped to the grid and waveforms are synthesised at T1 = 0.60 regardless of damage | incorrect constraint for the HF target | medium | Books/Seismology/2022 - Baker - Seismic Hazard and Risk Analysis …md#L1801-L1807 |
| F6 | l3_multifidelity.py:143-148 vs 576-579 | Collapse-fragility input ln μ_c is clamped to ≤ 30 in training but not in evaluation | incorrect (train/test mismatch) | low-medium | n/a (code consistency) |
| F7 | l3_multifidelity.py:677 | Fidelity 1 uses PFA = PGA; fidelities 2/3 use computed total floor acceleration; fidelity 0 uses a spectral blend | unstated approximation | medium-low (nonstructural weight 0.28) | Books/Seismology/2022 - Baker …md#L1807 |
| F8 | l3:296, 997; seisgno.py:2389; l3:698 | μ_d definition changes across fidelities but one loss function and one μ_c are used | unstated approximation | medium | design note L125 (μ_d = max|u|/u_y) |
| F9 | l3_multifidelity.py:281-282 | `hyst += max(Σ ½(fh+fh_new)Δdrift, 0)` counts recoverable elastic work; E_H > 0 even for elastic response | incorrect | medium (Park–Ang damage path, asset_pomdp.py:516-525) | Multi-Hazard Structures/Mainshock-Aftershock Sequences/2010 - Hatzigeorgiou …md#L106-L110 |
| F10 | l3:294, 679, 699-701 | Residual drift is taken as the drift at the last sample (MDOF), as a heuristic 0.15(IDR − IDR_y) (SDOF), or from a static solve (frame). A deterministic 1.2 % threshold is labelled "FEMA P-58" | approximation / mislabelled | low-medium | Structural Engineering/Performance Based Earthquake Engineering/2015 - Hutt …md#L223-L230 |
| F11 | seisgno.py:2174-2208 vs 820/893 | `linear_modal_response` docstring says it solves with K_L − K_G but uses ω, φ of K_L only. The NLTHA target includes P-Δ, and gate G16 forces u = u_lin while elastic | incorrect (code ≠ doc) | low-medium | Structural Engineering/Reinforced Concrete/Research Papers/2027 - Li - SeisGNO …md#L75-L81 |
| F12 | seisgno.py:1671-1888 | Discrete energy terms (backward-difference v, per-step clamp of E_D, trapezoid a_g) are not those of the integrator, so an exact trajectory still has g ≠ 0. Eq. 22 is replaced by a quadratic root plus a trust cap, so ρ < 1 is not guaranteed | approximation (partly stated) | medium-low | 2027 - Li - SeisGNO …md#L190-L208 |
| F13 | seisgno.py:1999, 2053-2072 | Order-statistic index ⌈(n+1)(1−α)⌉ is right, but the multiplier is clipped to [1, 2.5]; coverage and r are reported in-sample; grouped rows; no conformal step at all when n < 30 | incorrect (as a guarantee) | medium | Hazards/Multi Hazard/Methods/Uncertainty Quantification/2022 - Angelopoulos …(arXiv v6).md#L741-L743; 2027 - Li - SeisGNO …md#L212, #L220 |
| F14 | core/scoring.py:353-362 | Tier-C envelope y_lf(1 ± Q̂) treats a displacement-RRMSE quantile as a relative *loss* error | incorrect | medium | 2027 - Li - SeisGNO …md#L220 (e is relative response error) |
| F15 | core/scoring.py:282-320 | "Exact unbiased MFIS": v_hat depends on ξ and y_HF, and the estimator is SNIS, so bias is O(1/n). Formula is HT difference/two-phase, not Peherstorfer–Willcox MFMC, not Hansen–Hurwitz | approximation (unstated); citation incorrect | medium | Methods, ML and Statistics/Bayesian Neural Networks/2022 - Gloeckler …md#L83; Peherstorfer–Willcox–Gunzburger 2016 SISC [not in library]; Horvitz & Thompson 1952 [not in library] |
| F16 | core/scoring.py:324-330 | `var_hh` = Σw²ξ(1−p)/p²Δ² / (W²(1−α)²) | correct as a *conditional* (fixed v, fixed ω) HT variance estimator; omits outer IS variance | low | Horvitz–Thompson [not in library] |
| F17 | eq_jepa/test_sdof.py:54-81 | Reference "Sa" is peak *total* acceleration, not PSA, yet the docstring claims exactness; masked by rtol = 5 % | approximation | low | Books/Seismology/2022 - Baker …md#L1803-L1807 |
| F18 | sdof.py:80-94; l3:224-256; seisgno.py:838-901 | Explicit central difference; u₋₁ = 0 rather than (Δt²/2)ü₀; forcing time is off by +½ sub-step (frame) or −(Δt−Δt_s) (MDOF, when n_sub > 1) | correct (minor approximation) | low | Books/Seismology/2020 - Chopra …md#L162-L188 |
| F19 | sdof.py:18-24, 87-90; design note L128-130 | Kinematic bilinear model with α < 0 is in-cycle negative stiffness only; no cyclic degradation exists in code | backbone/μ_c formula correct; description incorrect | medium (claims tested by pilot) | Structural Engineering/Performance Based Earthquake Engineering/2008 - Haselton …md#L937-L941 |
| F20 | seisgno.py:485-589 | Slope-deflection member stiffness, Eq. 3 condensation, K_G, Rayleigh, modal ξ, Eq. 5 u_y, η_eff, Rathje T_m, Jacobsen ξ_eq | correct (closed-form pinching κ_rc instead of fiber analysis: stated approximation) | low | 2027 - Li - SeisGNO …md#L79-L99; Multi-Hazard Structures/…/2014 - Song …md#L49; Chopra …md#L1543 |
| F21 | seisgno.py:727-786 | dω²/dθ = φᵀ(dK − ω²dM)φ and dK_L/d ln EI_m = B_mᵀk_mB_m (envelope theorem) are correct. The "CVaR sensitivity" is a heuristic score using an unweighted PGA quantile (IS weights ignored) | correct / unstated approximation | low-medium | Fox & Kapoor 1968 [not in library] |
| F22 | seisgno.py:1296-1664 | GSM-PICNN dissipation ≥ 0 at the evaluated Y* (Prop. 2) holds. F^h uses a midpoint rule, so Y_β ≠ −∂F^h/∂β exactly; β is clamped after the flow step | correct (Prop. 2) / approximation (energy accounting) | low | 2027 - Li - SeisGNO …md#L176-L182, #L405 |
| F23 | seisgno.py:2625-2635 | Mavroeidis–Papageorgiou *velocity* pulse added directly to an acceleration trace | unstated approximation | low (synthetic data only) | Mavroeidis & Papageorgiou 2003 [not in library] |
| F24 | l3_multifidelity.py:343-362; sdof.py:128-132 | Two different loss maps (0.06μ^1.4 cap 0.9 vs 0.055(μ−0.85)^1.45 cap 0.88). Docstring says the closed-asset cap is 0.62; code gives 0.42 / 0.25× | inconsistent / doc ≠ code | low-medium (pilot table in design note not reproducible with pipeline) | design note L125 |

### Details

**F1 (high).** `build_rc_frame_graph` computes `T_cr = -K_cc^{-1}K_cr` once from the elastic stiffness. `B_mem = A_mem [I; T_cr]` is then used in every nonlinear step to map floor displacements to member-end rotations, $\kappa = B u_r$. The implemented model is therefore $f_s(u)=\sum_m B_m^\top\big(\alpha k_m B_m u + s_{h,m}\big)$, with joint rotations slaved elastically. Once a hinge forms, the true joint rotations must re-solve $\sum M_{joint}=0$ with the tangent stiffness. Chopra states that after yielding "the tangent stiffness matrix varies with time, Eq. (20.7.2) is no longer valid" (#L1557). The code calls this solver an "exact Euler-Bernoulli" frame NLTHA. It serves as fidelity 2 when a `frame_graph` is passed, it is the target used to train and calibrate SeisGNO (`train_and_calibrate_seisgno`), and its errors therefore pass straight into the HF "truth" and into the conformal error labels. The same recovery is used for κ inside `integrate_members`. The SeisGNO paper does recover κ through Eq. 3 there (#L164), but its ground truth comes from a full FE model, not from this condensation.

**F2.** With $k=\tfrac{EI}{L}\begin{bmatrix}4&2\\2&4\end{bmatrix}$, once end 1 is at cap the correct increment at end 2 is $\Delta s_2=(k_{22}-k_{12}^2/k_{11})\Delta\kappa_2=3\tfrac{EI}{L}\Delta\kappa_2$. The code keeps $\Delta s_2=(1-\alpha)(2\Delta\kappa_1+4\Delta\kappa_2)EI/L$. The implied plastic rotations ($\kappa_p=\kappa-k^{-1}s$) are therefore not normal to the yield surface, and the moment redistribution after the first hinge is wrong.

**F3.** `waveform_dt = 0.02` (l2_generator.py:173) and `DEFAULT_PERIODS` start at 0.04 s. The central-difference limit Δt < T/π (Chopra #L202), further reduced by damping, fails for roughly the five shortest periods (≤ 0.066 s). `sdof_max_ductility` has no sub-stepping, and non-finite `umax` sets `dead`, so blow-up is reported as μ = 1.001 μ_c, i.e. collapse. The fidelity ≥ 1 path of `inelastic_spectrum` is currently uncalled (all call sites pass `fidelity=0`).

**F4.** In `collapse_ductility`, for example, α = −0.03 gives 34.3, α = −1e-4 gives 10001, and α ∈ (−1e-4, ∞) gives 30. The value 30 is an arbitrary cap applied to non-softening systems, and it manufactures a collapse atom (Y = 1) for ductile assets. That is precisely what the design note says it must not do: "not an imposed ductility cap" (L129-133). Because μ_c does not rise steadily with α, any L5 action that raises α across 0 is scored as *more* collapse-prone. The frame and SeisGNO likewise use an imposed IDR = 8 % cap.

**F5.** $\ln\mu=\ln(Sa/\eta)$ is exact only for a linear SDOF with Sa defined as $\omega^2 SD$ (Baker #L1801-1803) at exactly the oscillator's T and ζ. Calibration uses `j_t1 = argmin|periods - t1_eff|` (40-point grid), synthesises waveforms at T1 = 0.60 whatever the damage-elongated t1_eff, and by default targets `mdof_3story_max_ductility`. For the MDOF target the elastic limit is $\mu_s = c_s\,Sa/\eta$ with $c_s\neq1$, set by Γ₁φ₁, the story strength profile [1, 0.82, 0.58] and the stiffness profile. The "exact" constraint therefore biases the LF surrogate at low intensity. Gate C6 only verifies the construction (see Tests).

**F6.** During training `ln_mu_coll=None`, so μ_c is inferred and clamped to [2.5, 30]. At evaluation the true μ_c is passed, which exceeds 30 whenever |α_eff| < 0.033.

**F7, F8.** At fidelity 1, `pfa_g = max|a_g|/g`, which is the ground PGA and not the mass's total acceleration (≈ min(Sa, η g …) for an SDOF). The nonstructural loss therefore differs systematically between LF and HF. μ_d at fidelity 2 is max_s |drift_s|/u_{y,s}; at the frame/SeisGNO level it is roof displacement / first-yield roof displacement (Eq. 5 is a first-yield, not global-yield, measure). All are compared with the same SDOF-derived μ_c and the same loss curve. MFIS remains unbiased *for whichever HF is chosen*, but the LF↔HF correlation suffers, and the reported CVaR depends on the definition rather than only on the fidelity.

**F9.** Park–Ang uses the *hysteretic energy absorbed*, ∫dE_h (Hatzigeorgiou #L108-110). Clamping each step's work at ≥ 0 discards the negative work of elastic unloading, so even a never-yielding structure accumulates about twice its peak elastic energy per cycle. `frame_nltha_reference` does this correctly by integrating s·dκ_p. The overcount flows into `asset_pomdp.py:525` (`beta_pa*0.12*hyst_r`).

**F10.** FEMA P-58 irreparability is a lognormal fragility with median 1 % and β = 0.3 (Hutt #L223-230). The code uses a hard 1.2 % threshold with a linear ramp. The MDOF "residual" is the drift at the final sample, which still contains free vibration; that is a biased estimate.

**F11.** `graph.omega` and `phi` come from `_solve_generalized_modal_basis(M_L, K_L, …)`, so P-Δ is absent from u_lin. The NLTHA target subtracts K_G u. Gate G16 forces w = 0 whenever z = 0, so in the elastic range the surrogate can never reproduce the P-Δ period shift that its own target contains.

**F12.** In `energy_balance_projection`, $E_K$ uses $v=\Delta u/\Delta t$ and $E_D$ uses $\Delta u^\top C\Delta u/\Delta t$, clamped per step. These are first-order, so an exact central-difference trajectory has $g=O(\Delta t)\neq0$ and the projection moves it. The code solves $g_- + b\tau - c_2\tau^2=0$ with the stable root $\tau=-2g/(b+\sqrt{b^2+4c_2g})$, which is algebraically correct. It then trust-caps the step, so the contraction premise ρ < 1 of Prop. 3 (#L204-206) is not guaranteed; the code only monitors it.

**F13.** `k_ord = ceil((n+1)τ) - 1` gives the correct order statistic (Angelopoulos #L741). Three things break the guarantee: `np.clip(…, 1.0, 2.5)` (the upper clip voids it), `min(n_conf, …)` (it should be +∞ when ⌈(n+1)(1−α)⌉ > n), and the absence of any conformal step when n < 30. `empirical_coverage_cal` and `pearson_r_cal` are evaluated on all calibration rows, including the fit split used for γ refitting and knot fitting, so they are in-sample. Rows come 4 per graph with a constant d_M, so a row-level split is not exchangeable at the graph level, and zero-shot topologies break exchangeability anyway (paper #L212, #L220). The briefing's "Split-Conformal Bound (r = 0.831, 100 % Cov.)" is therefore not a finite-sample guarantee.

**F14.** `y_lo/hi = y_lf(1 ∓ q̂)`. Here q̂ bounds the relative L2 error of the *displacement history*, while Y is a nonlinear function of the peak (power 1.45, a collapse step, and residual-drift penalties). An 8 % displacement error can flip a collapse (Y: 0.3 → 1), and the bound is a 90 % marginal quantile, not deterministic.

**F15.** The estimator is $\hat c=v+\frac{1}{1-\alpha}\frac{\sum w_i[e^{LF}_i+\frac{\xi_i}{p_i}(e^{HF}_i-e^{LF}_i)]}{\sum w_i}$ with $e=(y-v)^+$. Conditional on $\mathcal F$ and *fixed v*, this is unbiased for the all-HF SNIS value. However, `v_hat` comes from the MFIS step-CDF, which uses ξ and y_HF, so $E[\xi_i/p_i\mid\mathcal F]=1$ no longer licenses unbiasedness. The SNIS normalisation adds O(1/n) bias of its own (Gloeckler #L83). Negative masses w(1 − ξ/p) are monotonised by cummax, which adds further bias (this part is acknowledged). Peherstorfer–Willcox MFMC uses fixed nested sample sets with optimal control-variate coefficients, and Peherstorfer–Cui–Marzouk–Willcox MFIS uses the LF model to build the biasing density; neither is this estimator [not in library]. The correct name is a Horvitz–Thompson / two-phase difference estimator. G22 shows < 1.5 % bias at n = 400, which is consistent with O(1/n) bias, not with exactness.

**F17.** `_nigam_jennings_Sa` returns $\max|{-2\zeta\omega\dot u-\omega^2u}|$, the total acceleration. `sdof_max_ductility(elastic=True)` returns $\omega^2\max|u|/(\eta g)$, i.e. PSA/(ηg). Baker notes the two are only "approximately equivalent" (#L1807). The test is a genuine independent check, but it cannot confirm the claimed "exact algebra".

**F18.** The recursion `un = (-a_g - f_s + 2u/dt² - a3 u_prev)/a1` is Chopra Eq. 5.3.3 with $p_i=-a_g$ (#L162). The start u₋₁ = 0 ignores Eq. 5.3.9 (#L188), which is negligible for records that start at zero. The forcing time-shifts amount to small delays; peaks are unaffected, but the frame target is shifted by Δt_s/2 relative to u_lin.

**F19.** The force is $F=\alpha k u+f_h$ with $|f_h|\le(1-\alpha)f_y$. On a monotonic backbone this gives $F/f_y=\alpha\mu+1-\alpha$, so $\mu_c=(1-\alpha)/|\alpha|$; the formula is correct. Strength never degrades from cycle to cycle, however. This is the "in-cycle" mode, which Haselton (#L939-941) explicitly distinguishes from "cyclic" degradation. The note's "plus cyclic strength/stiffness degradation" (L128-130) and M4 are not implemented.

**F20.** The element relation $M=\frac{EI}{L}[4\ 2;2\ 4](\theta-\psi)$ is slope-deflection. Eq. 3 matches SeisGNO #L79. $u^{(1)}=\varphi_1/\omega_1^2$ solves $Ku^{(1)}=M\varphi_1$ (#L89). Rayleigh $a_0=2\zeta\omega_1\omega_3/(\omega_1+\omega_3)$ and $a_1=2\zeta/(\omega_1+\omega_3)$ follow Chopra Eq. 11.4.8 (form shown at #L1543). $T_m$ matches Rathje (Song #L49). For records shorter than about 10 s at dt = 0.02, Δf exceeds the recommended 0.05 Hz. ξ_eq matches Eq. 7, with a closed-form bilinear loop and an invented pinching factor in place of fiber analysis.

**F21.** Static condensation minimises energy over u_c, so by the envelope theorem $dK_L/d\ln EI_m=B_m^\top k_mB_m$ holds exactly. `cvar_sensitivity_*` is `tail_pga × (score)`: it is not $E[\partial Y/\partial\theta\mid Y>\mathrm{VaR}]$, and the PGA quantile ignores IS weights.

**F22.** Prop. 2 holds because Φ* is convex in Y, Φ*(0) = 0 and Φ* ≥ 0 (#L405). The code's all-non-negative PICNN applied to r = relu(g(Y)), with g convex, preserves this. The bound is checked on the rate at Y*, not on the clamped increments actually applied.

### Assumptions (hidden or unstated)

- Joint equilibrium is enforced only elastically (F1). Damping is initial-stiffness Rayleigh even after yielding (Chopra #L1557 flags spurious damping forces in this setting).
- Per-member yield rotation is floored at 1.5e-3 rad, which decouples θ_y from M_y·L/(6EI).
- `frame_graph_from_asset_state` matches the SDOF η to the frame's *first-yield* η_eff, so frame overstrength makes the HF frame systematically stronger than the SDOF with the "same" θ_a.
- The waveforms that fidelity 1/2/3 consume are rescaled in L2 so that SDOF PSA at T1_eff matches the target. This makes fidelity 1 nearly an Sa/η identity in the elastic range, by construction.
- LF `max_idr = μ·u_y,SDOF/h_story` treats spectral displacement as interstory drift (Γ and the H/h ratio are ignored); this feeds Park–Ang via max_idr/0.06.
- The 3-story MDOF has no P-Δ; the frame model has P-Δ. The two HF options therefore differ in collapse mechanism.
- `FIDELITY_COST_UNITS` (SeisGNO 0.12 < SDOF 1.0) are asserted, not measured; cost-normalised VRF claims (e.g. "8.32×") depend on them.
- SeisGNO is trained without the projection and evaluated with it; the paper embeds the projection in training (#L202).
- Synthetic records: the pulse is added in velocity form to an acceleration trace, and the mean is removed after PGA scaling, so the target PGA is not met exactly.
- Seeds and leakage: `train_and_calibrate_seisgno` uses disjoint graph lists and record arrays only if the caller supplies them. Inside `calibrate`, the γ-refit, knot fit and conformal split are disjoint at row level but not at graph level.

### Tests

- **Tautological (they check the code against its own construction):**
  - G16 (`u_raw == u_lin` and slope 1 at a 1e-6 scale): the gate is `tanh(z/z_ref)` with z ≡ 0 by construction, and u_lin is linear in a_g. u_lin is never compared with an independent elastic solver, and the test would pass even though P-Δ is omitted (F11).
  - G21: the partition of unity is a telescoping sum of differences, and y0 ∈ [0.8, 1.2] follows from 1 + 0.2 tanh.
  - G17: min dissipation ≥ 0 is guaranteed architecturally for an *untrained* model, and it is evaluated on the rate rather than on the applied increments.
  - A16/A17 slope / intercept / p_coll: at ln(Sa/η) ≈ −9.5 the softplus gate is about e⁻⁵⁰, so the result follows from the construction.
  - `calibrate_lf_surrogate` returns `gate_c5_band_selectivity: 1.0` as a hard-coded constant, and `gate_c6_elastic_slope` is likewise true by construction.
  - The retrofit test checks that a softmax sums to 1.
  - G11′: `ess_total/N ≥ 1/W_max` follows algebraically from `max/mean ≤ W_max` (ESS/N = mean²/mean(w²) ≥ mean/max), so the second assertion adds nothing.
- **Weak, but checked against something real:**
  - G19 (permutation, sign and rotation invariance) is a genuine property test, although the degenerate case is hand-built.
  - G22 compares against a 200k-sample Monte Carlo truth (independent), but uses an analytic chain with no collapse atom, an oracle `v_true` in `query_probability`, and a 1.5 % tolerance. It cannot detect O(1/n) bias, and it never calls the L3 code.
  - The A18/A19 MDOF test checks only that results are finite and NaN-free.
  - `test_linear_closed_form_ductility` is a genuine independent check (Nigam–Jennings), but against total rather than pseudo acceleration, at 5 % tolerance (F17).
  - `test_softening_collapses_before_hardening` and `test_response_surface_monotone_in_intensity` assert properties that do not hold in general (IDA curves can be non-monotone) and could fail spuriously.
- **Missing:**
  - No test compares `frame_nltha_reference` or `mdof_3story_response` with an independent solver (OpenSees, or an elastic modal/Nigam–Jennings run of the MDOF), or checks energy closure of the reference.
  - No test checks SeisGNO accuracy after training.
  - No test covers SDOF stability at short periods (F3).
  - No test checks held-out conformal coverage at the graph level.
  - No test checks monotonicity of μ_c in α (F4).


## Layer report: L4_tail_risk

### Audit — L4 tail-risk estimation (VaR/CVaR, IS, PSIS, FZ scoring, bandit/AIS allocation)

Repo: `cvar-psha-bandit` @ branch `filippo` (read-only). Scope: `core/{estimators,psis,categorical,policy,metrics,scoring}.py`, `methods/{cvar_bf,gpmc_ais,qr_srm,sto_assign,mc,tree_mc,hierarchical,continuous_methods,spatial_methods}.py`. I also followed imports into `continuous_env.py`, `core/gaussian.py`, `core/disaggregation.py`, `tree_env.py`, `plot.py`, `experiment/run_3node.py`, `methods/jepa_cvar.py`, and `methods/hjepa_pipeline_is.py`. I did not run any code: every verdict comes from reading the code and the source papers. Literature paths are relative to `Literature_MD/`.

### Summary

- **The PSIS Zhang–Stephens fit has a sign error (F1, high).** In `psis.py:64-75`, $k(\theta)$ has the opposite sign to Vehtari's $k$, and the scale $\sigma$ always comes out negative and is clamped to $10^{-12}$. As a result:
  - The reported $\hat k$ is always below about 0.34, so it is always flagged "reliable".
  - The repo's G11 gate (`k_hat < 0.5`, scripts `run_deep_layer_audit.py:1073`, `run_agentic_hjepa_benchmark.py:534`) cannot fail. The pinned value "$\hat k_{ZS}=-1.66$" in the HTML report is a symptom of the bug.
  - When smoothing is actually applied (`jepa_cvar.py:408-410`), the top $M$ weights are hard-truncated rather than Pareto-smoothed.
- **G-PMC AIS and the continuous "Disagg-IS oracle" weights are biased (F2, high).** Proposal draws are clipped onto the prior support, but the weight uses the Gaussian density at the clipped point. This creates point masses at $b\in\{0.7,1.1\}$ and $m_{max}\in\{5.9,7.1\}$ that get density weights. In addition, the defensive component's density is the untruncated Gaussian while its draws come from the truncated prior. The tail-relevant boundary $m_{max}=7.1$ is only $0.33\sigma$ above the prior mean, so the bias falls exactly where CVaR is measured.
- **The "CEM-IS" categorical baseline is not cross-entropy IS (F3, medium).** The elite update omits the likelihood ratio $W=p/q$ (compare Kurtz 2013 Eq. 15–17), so it converges toward the argmax arm rather than toward $q^*$. This handicaps the baseline in the method comparisons.
- **The main benchmark estimator is not the Rockafellar–Uryasev / Hong IS estimator (F5, medium).** `OnlineCVaRTracker` computes the self-normalised tail mean $E[Y\mid Y>v_{95}]$ at the **oracle** VaR supplied from ground truth. VaR is never estimated. The figure labelled "Estimator Variance" is the variance of the running-estimate trajectory, not the estimator's sampling variance (F4).
- **Fissler–Ziegel score: the formula is correct, the way it is used is not.** The score in `scoring.py:58-63` is a valid upper-tail mapping of FZ Cor. 5.5 with $G_1(v)=\gamma_1 v$ and a strictly convex $\mathcal G_2$ (F8). However, it is only ever evaluated in-sample, on the same weighted sample that produced $(\hat v,\hat c)$ (F9). That makes it optimistic and unusable for ranking methods or proposals, which defeats invariant I3.
- **"Exact unbiased MFIS" overstates the result (F7, medium).** The Hansen–Hurwitz difference is conditionally unbiased only for a fixed $v$ and fixed unnormalised weights. The reported $\hat c$ uses a plug-in $\hat v$ from a monotonised step-CDF, self-normalisation, and a Poisson bootstrap that ignores AMIS dependence (F10). The citation to Peherstorfer's MFIS is also a mis-attribution.
- **CVaR-CPO is given the ground-truth CVaR (`run_3node.py:142` etc.), and its dual penalty cannot steer anything (F12, medium).** The penalty is a scalar that does not depend on the action, so its expected policy-gradient contribution is zero. It is leakage without effect.
- **Gate tests are weak.** G22 does use an independent truth (200k-sample MC), which is good. G11′'s second assertion follows mathematically from its first (tautological). PSIS, the FZ score, `weighted_quantile`, `OnlineCVaRTracker`, CEM, and the bandit and AIS weights have no tests at all.

### Findings table

| id | location | issue | verdict | impact | source |
|---|---|---|---|---|---|
| F1 | `core/psis.py:61-78,126-136` | ZS GPD fit: $k$ sign flipped, $\sigma<0$ clamped to 1e-12; $\hat k<0.34$ always; smoothing becomes truncation at $u$; threshold 0.7 only | incorrect | high | `Methods, ML and Statistics/Extremes, Dragon Kings and Heavy Tails/2015 - Vehtari - Pareto Smoothed Importance Sampling.md#L47-L61`, `#L534-L534`; Zhang & Stephens 2009 [not in library] |
| F2 | `methods/gpmc_ais.py:48,59,63-69`; `continuous_env.py:366-370` | clipped proposal draws weighted by Gaussian pdf (point masses); defensive density = untruncated Gaussian while draws come from truncated prior | incorrect | high | `Hazards/Multi Hazard/Methods/Rare Event Simulation and Surrogates/1995 - Hesterberg - Weighted Average Importance Sampling and Defensive Mixture Distributions.md#L174-L182`; `Methods, ML and Statistics/Risk Measures and CVaR/2014 - Hong - Monte Carlo Methods for Value-at-Risk and Conditional Value-at-Risk A Review.md#L147-L149` |
| F3 | `core/categorical.py:207-222` | CE elite update unweighted by $p/q$; elite set = top 5 % of batch $y$ (not $Y>v$); floor 1e-8 lets weights reach $10^8 p_i$ | incorrect | medium | `Hazards/Multi Hazard/Methods/Rare Event Simulation and Surrogates/2013 - Kurtz - Cross-entropy-based adaptive importance sampling using Gaussian mixture.md#L57-L61`, `#L107-L119` |
| F4 | `core/estimators.py:79-85`; `plot.py:171-172` | "variance" = sample variance of last ≥200 running estimates (strongly autocorrelated), plotted as "Estimator Variance" | incorrect | medium | `.../2015 - Vehtari - Pareto Smoothed Importance Sampling.md#L63-L63` (proper SNIS MCSE) |
| F5 | `core/estimators.py:58-77` | estimand $\sum w y 1\{y>v\}/\sum w 1\{y>v\}$ with oracle $v_{95}$; not RU; VaR never estimated; differs from CVaR when atoms exist | approximation (unstated) | medium | `Methods, ML and Statistics/Risk Measures and CVaR/2000 - Rockafellar - Optimization of conditional value-at-risk.md#L57-L77`; Hong 2014 `#L155-L159` |
| F6 | `core/scoring.py:76-88,206-208` | SNIS quantile + SNIS RU (normalised by $\sum w$, not $n$) | approximation (stated in I5) | low | Hong 2014 `#L151-L159` |
| F7 | `core/scoring.py:282-291,311-318` | "exact unbiased" MFIS CVaR: plug-in $\hat v$, monotonised signed-mass CDF, SNIS normalisation → $O(1/n)$ bias; Peherstorfer mis-attributed | approximation (claim incorrect) | medium | `Hazards/Multi Hazard/Methods/Rare Event Simulation and Surrogates/2015 - Peherstorfer - Multifidelity importance sampling.md#L21-L21` |
| F8 | `core/scoring.py:58-63` | FZ joint score, upper-tail mapping of Cor. 5.5 with $G_1(v)=\gamma_1 v$, $\mathcal G_2$ strictly convex | correct | low | `Methods, ML and Statistics/Risk Measures and CVaR/2016 - Fissler - Higher order elicitability and Osband’s principle.md#L253-L255` |
| F9 | `core/scoring.py:214,342-351` | FZ score evaluated in-sample on the same IS sample that produced $(\hat v,\hat c)$, under each method's own weights | incorrect (use) | medium | Fissler 2016 `#L255` (consistency is for $E_F[S]$ under the true $F$) |
| F10 | `core/scoring.py:221-235,370-385` | Poisson bootstrap treats adaptive (AMIS/PMC) draws as iid; percentile CI on heavy-tailed SNIS ratio | approximation (unstated) | medium | `Hazards/Multi Hazard/Methods/Rare Event Simulation and Surrogates/2012 - Cornuet - Adaptive Multiple Importance Sampling.md#L119-L119` |
| F11 | `core/estimators.py:14-18`; `core/categorical.py:133-141,173-179`; `methods/hierarchical.py:57-64` | reward $r=(p/q)\,y\,1\{y>v\}$ depends on $q$; $E_q[r]$ is $q$-independent; REINFORCE/Exp3 drift to $q\propto p\,E[Y1\{Y>v\}]$, not the SNIS-optimal $q$; no regret notion | approximation (unstated) | low | `Hazards/Multi Hazard/Methods/Rare Event Simulation and Surrogates/2019 - Owen - Importance sampling the union of rare events with an application to power systems analysis.md#L388-L398`; Auer et al. 2002 Exp3 [not in library] |
| F12 | `core/categorical.py:254-280`; `experiment/run_3node.py:142` (also `run_spatial.py:96`, `run_continuous.py:117`) | ground-truth CVaR passed to CVaR-CPO; penalty is action-independent (zero expected gradient) | incorrect | medium | — (design/leakage) |
| F13 | `methods/cvar_bf.py:72-90` | Gaussian lower and upper CVaR closed forms | correct | low | Rockafellar 2000 `#L57-L65` (definition); Gaussian closed form [not in library] |
| F14 | `methods/cvar_bf.py:19-23,97-120,274-279` | claims "$\ln Y\mid\theta$ exactly Gaussian"; it is a GR mixture over $M$; $\sigma_{\rm eff}$ = weighted mean of $\sigma$ (no between-$M$ variance); $\mu_0$ fixed at $M=6.5$ | incorrect | low | — (internal model `continuous_env.py:334-341`) |
| F15 | `methods/qr_srm.py:152-156,159-177` | Kusuoka mix kernel $\sum m_a (y-q_a)^+$ omits $1/a$; pinball step correct | approximation (unstated) | low | Koenker & Bassett 1978 [not in library]; Rockafellar 2000 `#L59` |
| F16 | `core/policy.py:109-112` | entropy "gradient" $-\log q - H$ lacks factor $q_i$ (that is the natural gradient), mixed with a vanilla PG step | incorrect | low | standard softmax calculus (cf. correct form `sto_assign.py:224`) |
| F17 | `core/scoring.py:76-88` | weighted quantile $\inf\{y:\hat F_w(y)\ge\alpha\}$ | correct | low | Hong 2014 `#L157` |
| F18 | `estimators.py:10-11`; `categorical.py:56-59`; `tree_env.py:176,195`; `sto_assign.py:103-104`; `cvar_bf.py:202-209`; `qr_srm.py:238-241` | IS weights $p/q$, path product, defensive mixtures | correct | low | Hesterberg 1995 `#L174-L182` |
| F19 | `core/scoring.py:314-330` | HH difference $\ell+\frac{\xi}{\pi}(h-\ell)$ and its variance term for fixed $v$ | correct (conditional) | low | Peherstorfer 2015 `#L21` (different estimator; see F7) |
| F20 | `core/estimators.py:26-33` | Kish ESS $(\sum w)^2/\sum w^2$ | correct | low | Vehtari 2015 `#L65` (Eq. 8) |
| F21 | `core/scoring.py:209,319-320` | "projection onto $[\hat v,1]$ cannot increase MSE" — the set is data-dependent | incorrect (claim) | low | — |
| F22 | `methods/spatial_methods.py:197-230` | samples at temperature $T\neq1$ but updates with untempered score | approximation (unstated) | low | Williams 1992 REINFORCE [not in library] |

### Details

**F1 — PSIS / Zhang–Stephens shape fit (incorrect, high).**

What Vehtari defines. Vehtari Eq. 4 writes the GPD as $\frac1\sigma(1+k\frac{y-u}{\sigma})^{-1/k-1}$, with $k>0$ meaning a heavy tail ("$1/k$ finite fractional moments when $k>0$", `…Vehtari…md#L47`). Reparameterise with $\theta=-k/\sigma$, as the code's docstring does. The profile MLE is then
$$k(\theta)=\tfrac1n\sum_i\log(1-\theta x_i),\qquad \sigma(\theta)=-k(\theta)/\theta,\qquad \ell(\theta)=-n[\log\sigma(\theta)+k(\theta)+1].$$

What the code implements:
$$k_{\rm code}=-\tfrac1n\sum\log(1-\theta x)=-k(\theta)\ (\text{l.64}),\qquad \sigma_{\rm code}=-k_{\rm code}/\theta=-\sigma(\theta)<0\ (\text{l.66}).$$
Line 67 then clamps $\sigma_{\rm code}$ to $10^{-12}$ at every grid point. Consequences:
- The log-likelihood becomes $n[26.6+k(\theta)]$, which increases monotonically as $\theta$ decreases. The quadrature posterior therefore piles onto the most negative grid point, whatever the data.
- The returned $\hat k=(M(-k(\hat\theta))+5)/(M+10)$ is negative for any data with $\hat\theta<0$, and is bounded above by $5/(M+10)\le 0.34$.
- The returned scale is $\hat\sigma=10^{-12}$.
- `genpareto.ppf(·, k<0, scale=1e-12)` returns about 0, so lines 130–131 set every one of the $M$ largest weights to the threshold $u$. That is truncated IS at the $(S-M)$-th order statistic, not PSIS (compare `#L59`).
- `reliable = k<0.7` (l.136) is therefore always true. Vehtari's own threshold is $\min(1-1/\log_{10}S,0.7)$ (`#L61`).

Downstream effects. The scipy MLE `k_hat_mle` (l.121) uses the correct sign, so comparing it with `k_hat` would expose the bug. The shrinkage formula (l.77) matches Vehtari App. G (`#L534`), but it is applied to a quantity with the wrong sign.

Impact: the I5 reliability diagnostic and gate G11 are vacuous. Any path with `use_psis=True` (`jepa_cvar.py:408-410`) reports a CVaR estimated from truncated weights, which biases it low for heavy-tailed weights.

**F2 — Continuous-env proposal clipping (incorrect, high).**

What the code does. At `gpmc_ais.py:59`, `_clip_theta` (`continuous_env.py:229-235`) projects proposal draws onto $[0.7,1.1]\times[5.9,7.1]$. The weight is then computed as
$$w=\frac{p_{\rm trunc}(\theta_c)}{(1-\epsilon)\,\phi_{\Sigma}(\theta_c-\mu)+\epsilon\,\phi_{\rm prior}(\theta_c)}$$
at the clipped point $\theta_c$ (l.63-69).

Why it is wrong:
- The law of $\theta_c$ has atoms on the boundary, yet each atom receives a density-ratio weight.
- Without clipping, out-of-support draws would correctly receive $w=0$.
- `prior_gauss` (l.48) is the *untruncated* Gaussian, but prior draws come from the truncated prior (l.61). The true defensive density is therefore $\epsilon\phi/Z$, with $Z\approx0.84\times0.63$.
- Hesterberg's bound $W\le1/\lambda$ requires the mixture to contain the target $f$ itself (`…Hesterberg…md#L176-L182`). Here it does not, so the bound fails.
- Hong's IS identity requires $F\ll G$ with the correct $l=dF/dG$ (`…Hong…md#L147-L149`).

How big. At the initial proposal (prior mean and scale) about 37 % of $m_{max}$ draws land on the atom at 7.1, each with weight $\approx1/Z_m\approx1.6$. As adaptation moves the proposal toward large $m_{max}$, that share grows. The tail estimand is therefore distorted toward $m_{max}=7.1$. The same clipping is in `rollout_with_proposal` (`continuous_env.py:366-370`), used by `run_continuous_oracle`. `qr_srm.py` and `cvar_bf.py` do not clip and use `prior.pdf`, so they are correct.

Magnitude is unverified (I did not run anything). Re-checking against the closed-form target is required.

**F3 — "CEM-IS" (incorrect, medium).**

The cross-entropy update for IS (Kurtz Eq. 6–8 and 15–17, `…Kurtz…md#L57-L61`, `#L107-L119`; Rubinstein 1997 Eq. 1.3–1.5) is
$$q_{t+1}(i)\propto\sum_k H(x_k)\,W(x_k)\,1\{i_k=i\},\qquad W=p/q_t.$$
The code instead uses $q_{t+1}(i)\propto\#\{\text{elite}: i_k=i\}$, with "elite" meaning the top 5 % of $y$ drawn under $q_t$. Without $W$, after the first round it converges to $\arg\max_i$ of the tail under $q_t$, not to $q^*\propto p\,h$. The $10^{-8}$ floor keeps the estimator unbiased in principle, but it allows weights up to $10^8p_i$, so variance can blow up. By contrast, `sto_assign._leaf_masses` does include $W$ (l.324).

Impact: the CEM baseline is weaker than a correct CE-IS would be, which skews the method comparisons.

**F4 — "Estimator Variance" (incorrect, medium).** The code computes $\widehat{\rm Var}=\mathrm{var}(\hat c_{n-k+1},\dots,\hat c_n)$, the variance of the last $k\ge200$ *running* estimates. These are nested and almost identical, so this tends to 0 roughly as $k^2/n^2\cdot{\rm Var}$ and badly understates the sampling variance. The proper SNIS MCSE is $\sum\tilde w_s^2(h_s-\tilde\mu)^2$ (Vehtari Eq. 5, `#L63`), or simply the across-replication variance, which `_aggregate_replications` already has. Rankings drawn from the plotted "Estimator Variance" panel are unreliable.

**F5 — `OnlineCVaRTracker` estimand (approximation, unstated; medium).**

The code computes
$$\hat c=\frac{\sum_t w_t y_t 1\{y_t>v_{95}\}}{\sum_t w_t 1\{y_t>v_{95}\}},$$
with $v_{95}$ taken from the ground truth (`gt.v95`). The design note (L4) and Rockafellar–Uryasev define $c_\alpha=v_\alpha+(1-\alpha)^{-1}E[(Y-v_\alpha)^+]$ with $v_\alpha$ estimated (`…Rockafellar…2000…md#L57-L77`). Hong's IS estimator, $\hat c=\hat v+\frac1{n(1-\alpha)}\sum(L_i-\hat v)^+l_i$ (`…Hong…md#L159`), is unnormalised.

The tracker's ratio equals the tail-conditional mean, which coincides with CVaR only if $P(Y>v_{95})=1-\alpha$ exactly (no atom at $v$). It fails in the "collapse-pinned" regime that the design note itself warns about. Because every method is handed the true VaR, the benchmark measures the variance of a ratio estimator at a known threshold. It omits the VaR-estimation variance, which is usually the dominant term for $\alpha\to1$.

**F6 — SNIS VaR/CVaR (approximation, stated in I5; low).**

The code computes
$$\hat v=\inf\{y:\textstyle\sum_{y_i\le y}w_i/\sum w\ge\alpha\},\qquad \hat c=\hat v+\frac{\sum w_i(y_i-\hat v)^+}{(1-\alpha)\sum w_i}.$$
Hong uses $\frac1n$ in place of $1/\sum w$ (`#L153-L159`). Both versions are consistent. The SNIS version has $O(1/n)$ bias, and Owen shows its optimal-proposal variance is bounded away from zero for rare events (`…Owen…md#L388-L398`). Plugging the empirical VaR into RU is exact for the weighted empirical law, so atoms at $Y=1$ are handled correctly here, unlike in F5.

**F7 — MFIS "exact unbiased" (approximation; the claim is incorrect; medium).**

For a fixed $v$ and weights,
$$\textstyle\sum w_i\big[e^{LF}_i+\frac{\xi_i}{\pi_i}(e^{HF}_i-e^{LF}_i)\big]$$
is conditionally unbiased for $\sum w_i e^{HF}_i$. The reported $\hat c$, however:
- uses $\hat v$ from a signed-mass step CDF (masses $w(1-\xi/\pi)<0$ when $\xi=1,\pi<1$), monotonised by a running max (l.137);
- divides by $\sum w$;
- clips $\pi$ at $10^{-4}$ (l.295). If the sampler ever used $\pi<10^{-4}$, the Hansen–Hurwitz identity breaks.

The result is consistent but not unbiased. The G22 test only demonstrates a bias below 1.5 % at $n=400$. The docstring attributes the estimator to Peherstorfer–Willcox MFIS, but that method uses the low-fidelity model only to build the biasing density and evaluates the high-fidelity model on every sample (`…Peherstorfer…MFIS.md#L21`). The estimator here is a randomised-fidelity, two-phase (Poisson) sampling estimator.

**F8 — FZ score (correct, low).**

Code:
$$S=\gamma_1(1\{y\le v\}-\alpha)(v-y)+(1-e^{-c})+e^{-c}\Big(v+\tfrac{(y-v)^+}{1-\alpha}-c\Big).$$

Mapping $y\to-y$, $x_1=-v$, $x_2=-c$, $\alpha\to1-\alpha$ into FZ Cor. 5.5 (`…Fissler…Osband…md#L255`) gives the following:
- $G_1(x)=\gamma_1x$, which is increasing.
- $\mathcal G_2(x_2)=e^{x_2}-1$, which is strictly increasing and strictly convex.
- The pinball term differs from the mapped quantile term only by $-(1-\alpha)\gamma_1y$, a function of $y$ alone.

So the score is strictly consistent for (VaR, CVaR) of losses on $\{c\ge v\}$, for distributions with a finite mean and a unique $\alpha$-quantile. The derivative check in the docstring is correct. The score is not homogeneous, which the docstring states.

**F9 — In-sample FZ (incorrect use; medium).** $\bar S$ is computed with $(\hat v,\hat c)$ fitted on the same $(y,w)$, and each method uses its own proposal's weights. Strict consistency concerns $E_F[S(\cdot,Y)]$ for an independent $Y\sim F$ (`#L255`). In-sample scores are optimistically biased and depend on the proposal, so "lower FZ" cannot rank proposals or hazards. That is exactly the failure invariant I3 was meant to prevent. Score on a common held-out sample drawn from $p$ (or on a reference IS sample) instead.

**F10 — Bootstrap SE/CI (approximation, unstated; medium).** The Poisson bootstrap multiplies the weights by iid $\mathrm{Pois}(1)$ draws. Adaptive draws (PMC/AMIS, with DM-AMIS reweighting) are not iid. Cornuet notes that the bias in AMIS weights vanishes only in a specific asymptotic regime (`…Cornuet…md#L119`). Percentile intervals for a heavy-tailed SNIS ratio also under-cover. The reported `cvar_se`/CI95 are therefore likely too narrow. When PSIS is not applied, the bootstrap at least re-estimates $\hat v$ in every replicate, which is good.

**F11 — Bandit reward and fixed points (approximation, unstated; low).**

Why the reward is unusual. With $r=(p_i/q_i)\,y\,1\{y>v\}$, the expected reward $E_q[r]=\sum_ip_if_i$ (where $f_i=E[Y1\{Y>v\}\mid i]$) does not depend on $q$. So "regret" has no meaning, and none is computed.

Where the learners actually go:
- REINFORCE ignores $\nabla_q w$ (score, `policy.py:23-27`). Its expected update $\propto p\circ f-q\sum p f$ has fixed point $q\propto p f$.
- Exp3 (`categorical.py:135-140`, consistent with Auer et al. [not in library]) equalises $p_if_i/q_i$ in expected log-weight growth, so it reaches the same point.

Why that point is not optimal. It is zero-variance only for the numerator with deterministic per-arm outcomes. For the ratio estimator, the optimal proposal is $\propto p\,|h-\mu|$ (Owen, `#L390`), or $\propto p\sqrt{E[(Y-c)^21\{Y>v\}\mid i]}$ within the arm family (design note §4.3). Unbiasedness is preserved, so the cost is efficiency only.

**F12 — CVaR-CPO (incorrect, medium).** `true_cvar=gt.cvar` gives the benchmarked method oracle access to the evaluation target. Separately, `advantage = r - λ·pen` subtracts an action-independent scalar, so $E[\text{pen}\cdot(e_{idx}-q)]=0$: the "constraint" adds only noise. Reported CPO results are not a legitimate comparison.

**F13 — Gaussian CVaR (correct, low).** The code implements $\mu-\sigma\,\varphi(\Phi^{-1}(\beta))/\beta$ for the lower tail and $\mu+\sigma\,\varphi(\Phi^{-1}(1-\beta))/\beta$ for the upper tail at tail mass $\beta$. Both are the standard results. The QP floor $\theta_\mu\ge\ln v-\mu_0+\sigma\Phi^{-1}(1-\beta)+\Delta$ correctly encodes $P(Y>v)\ge1-\beta$ for a single Gaussian, and $\partial\text{floor}/\partial\beta=-\sigma/\varphi(z)$ is correct.

**F14 — CVaR-BF model claim (incorrect, low).** `sample_y` draws $M$ from the truncated GR law and then $\ln Y\sim N(\mu(M),\sigma(M))$. So $\ln Y\mid\theta$ is a mixture, not "exactly Gaussian". `leaf_params` averages $\mu$ and $\sigma$ and drops the between-$M$ spread. `closed_form_cvar_lnY` is the CVaR of $\ln Y$, not of $Y$ (CVaR does not commute with $\exp$), evaluated at a single $\theta$. Only diagnostics and the proposal shape are affected; the IS weights are correct.

**F15 — QR-SRM (approximation, low).** Kusuoka/RU gives $\sum_a m_a\,\mathrm{CVaR}_a=\sum_a m_a\,[q_a+a^{-1}E(Y-q_a)^+]$. The code's kernel $\sum_a m_a(y-q_a)^+$ drops the $a^{-1}$ factors, so the 5 % level is under-weighted by 5× relative to the 25 % level. The pinball step $q\leftarrow q+\eta\,\tfrac{\sum w(\tau-1\{y<q\})}{\sum w}$ is the correct SNIS QR gradient. This affects the proposal only.

**F16 — Entropy gradient (incorrect, low).** $\partial H/\partial z_i=-q_i(\log q_i+H)$. The code computes $-\log q_i-H$ (`policy.py:110-111`), which is unbounded as $q_i\to0$ and inconsistent with the vanilla policy-gradient term. `sto_assign.py:224` has the correct form.

**F17–F20 (correct, low).** `weighted_quantile` returns the left-continuous inverse of the SNIS CDF. The IS weights are correct throughout: per-node path products, $(1-\epsilon)q+\epsilon p$ mixtures that use the same $p$ as the sampler (Hesterberg Eq. 6.1, `#L176`), and the CVaR-BF and QR-SRM densities. The Hansen–Hurwitz variance term $\sum w^2\xi(1-\pi)\Delta^2/\pi^2$ is conditionally unbiased for $\sum w^2(1-\pi)\Delta^2/\pi$. Kish ESS matches Vehtari Eq. 8 (`#L65`). The tail ESS uses only tail weights, which is reasonable.

**F21 — `c_proj` claim (incorrect claim, low).** Projecting onto $[\hat v,1]$ cannot increase error only if the set contains the truth. With noise, $\hat v$ can exceed the true CVaR, so the "cannot increase MSE" comment is false in general.

**F22 — Tempered sampling (approximation, low).** Spatial-hierarchical samples from $\pi_T$ (and the IW correctly uses $\pi_T$), but updates with $\nabla\log\pi_1$. The result is a biased policy gradient. The estimator is unaffected.

### Assumptions (hidden or unstated)

- **Losses lie in $[0,1]$.** Hard-coded in `c_proj` clipping (`scoring.py:209`), in the collapse thresholds $y\ge0.999$ and $y_{LF}\ge0.95$ (l.211, 336-337), and in the exp-clip at $\pm20$ in FZ. A different loss scale silently breaks the collapse flags and the projection.
- **The true VaR is available.** `v95` is passed from ground truth to every online method and to the tail reward (F5).
- **Conditional unbiasedness of the HH estimator needs $\pi_i$ to be measurable with respect to $(\omega,y_{LF})$ only**, and requires $\pi_i\ge10^{-4}$. The G22 test computes `query_probability` using $v_{\rm true}$, which is an oracle input.
- **$\theta$ support.** The continuous env assumes clipped $\theta$ is harmless (F2). `cvar_bf` assumes $M=6.5$ for $\mu_0$.
- **iid samples** are assumed in the bootstrap and in the ESS formulas despite adaptive proposals (F10).
- **Kish ESS on all weights** is used as the tracker's ESS, although the tail-relevant quantity is the tail or $h$-specific ESS (Vehtari Eq. 7).
- **RNG and leakage.** The method RNGs come from `env.rng`. In `run_3node.py` each method gets a separately seeded env, so there are no common random numbers across methods: variance comparisons carry extra between-method noise, but there is no leakage. The one true leakage is `true_cvar` into CVaR-CPO (F12) and `v95` into every method (F5).
- **Log base.** All logs are natural (`np.log`). The Vehtari thresholds use $\log_{10}$, but the code uses only 0.7, so there is no base error.

### Tests

- **`test_g22_mfis_unbiasedness_three_arms_analytic_chain` is a genuine test.** Its truth comes from a 200k-sample MC that is independent of the estimator code. Two caveats:
  - Power is modest: 200 replications × $n=400$, with a 1.5 % relative-bias tolerance, is about 2 Monte Carlo standard errors.
  - It also hard-codes the expectation that Arm 1 must *fail* (>2 %). This is a property of the data-generating process, not of the estimator.
- **`test_g11_prime_dm_amis_weight_certificate…` is tautological in its second half.**
  - The second assertion, $ESS/N\ge1/W_{max}$, follows from the first: $ESS/N=\bar w^2/\overline{w^2}\ge\bar w/\max w$.
  - The first assertion checks $\max w/\bar w$ against a loose analytic bound ($W_{max}\ge 400/r$ from $\epsilon\cdot0.25\cdot\epsilon$ with $\epsilon=0.1$). It can hardly fail.
  - PSIS $\hat k$ is not tested at all.
- **Script gate "G11: k_hat < 0.5"** (`run_deep_layer_audit.py:1073`, `run_agentic_hjepa_benchmark.py:534-535`) can never fail, because $\hat k<0.34$ by construction (F1). It is a self-referential check on a broken diagnostic.
- **No tests exist for:**
  - `psis_smooth` and `_gpd_fit_zhang_stephens`. A known-Pareto recovery test, e.g. $k=0.3$ and $0.8$, would have caught F1.
  - `fissler_ziegel_score`. A minimiser-equals-true-(VaR, CVaR) test on a known law is needed.
  - `weighted_quantile`, `OnlineCVaRTracker` against closed-form tail means, CEM, Exp3, REINFORCE fixed points, and continuous-env IS unbiasedness. A test with $E_q[w]=1$ and the tail estimate against `lognormal_tail_conditional_mean` would have caught F2.
- **The PSIS module imports `psis_smooth` into the test file but never calls it.** `fissler_ziegel_score` is likewise imported but not exercised directly.


## Layer report: JEPA_models

### Audit: JEPA representation models (branch `filippo`, cvar-psha-bandit)

Scope: `eq_jepa/model.py`, `eq_jepa/model_v2.py`, `eq_jepa/model_hjepa.py`, `eq_jepa/train.py`, `eq_jepa/data.py`, `eq_jepa/baselines.py`, `jepa.py`, `methods/jepa_cvar.py`. Where needed I followed imports into `continuous_env.py`, `experiment/run_continuous.py`, `model_pp.py`, two scripts and `experiments/agentic_psha/config.yaml`.
Literature paths are relative to `Literature_MD/`. I did not run any code. Every verdict comes from reading the code next to the source.

### Summary

- **v2 JEPA-CVaR estimates the wrong distribution (F4, high).** `run_jepa_cvar_v2` draws $\ln Y\sim\mathcal N(\bar\mu(\theta),\bar\sigma(\theta))$, using the GR-weighted *averages* of $\mu$ and $\sigma$ from `env.leaf_params`. The environment's own `sample_y`/`tail_mean` use the magnitude *mixture*. The CVaR it reports is therefore for a moment-collapsed surrogate, not for the target behind `gt.cvar`.
- **v1 JEPA-CVaR uses the answer during adaptation (F3, high).** `run_continuous.py:117` passes `true_cvar=gt.cvar`. Its dual penalty $|\widehat{\mathrm{CVaR}}-\mathrm{CVaR}_{true}|$ then steers the proposal toward the ground truth. This contradicts the claim that the method "never sees" the closed form.
- **In `model.py`/`model_v2.py` the JEPA loss is in effect switched off (F1, high).** BYOL-style MSE on L2-normalised 128-d vectors with `reduction='mean'` is $(2-2\cos)/d\le 0.031$. It is added with unit weight to an NB NLL summed over ~256 bins, so the latent is effectively a supervised rate regressor. The participation ratio of 1.09 in §10.2 is what such a regressor needs (≈ one scalar plus an allocation), not evidence about a "world model".
- **In `TwoScaleHJEPA`, short-term skill comes from a hard-coded Hawkes/ETAS kernel, not the latent (F2, high).** The kernel acts on raw past events with global parameters $(n,\alpha,c,p)$; the latent only modulates background rate, mixture weights and $b$. H9 ("JEPA latent beats an ETAS feature") is confounded unless a frozen-latent ablation of *this* head is run.
- **The ETASLite baseline is mis-specified (F19, high).** Offspring are assigned the parent's magnitude bin, the rate is not integrated over the window, the spatial kernel is unnormalised, and K is not fitted. Paired T-tests and the "60× moment overshoot" in §10.4 inherit this.
- **Spatial likelihood and S-test are fragile (F8, F21, medium).** The anisotropic mixture is normalised with 3-point Gauss–Legendre on 0.5° cells, while minor-axis widths can go down to 0.025°. The normaliser can be badly underestimated, which makes the log-likelihood exploitable; the code calls it "exact". The "clustered" S-test null uses hard-coded cascade parameters, not catalogs simulated from the forecast (unlike Savran et al.), and is built to be more lenient.
- **Data-layer bugs (F7, F17, F18, medium).**
  - `data.py` computes moment as $10^{1.5M}/10^{18}$, missing $10^{9.1}$, so the moment channel is about $10^{-14}$–$10^{-8}$ and dead after `log1p`.
  - The Helmstetter $M_c(t)$ is only an input feature; incomplete events stay in the likelihood.
  - `max_events` truncation drops mainshocks from the Hawkes history during sequences.
- **The gate tests mostly check the code against itself.** Additivity (telescoping), secular ratio, and OOF bounds that equal the clamp are tautological. The only independent checks are the NB Poisson limit and PMF normalisation, and the Monte Carlo branching simulation vs the Volterra mean. There are no tests at all for EMA, SIGReg, VICReg, `data.py`, `train.py`, `baselines.py`, `jepa.py` or `jepa_cvar.py`.

### Findings table

| id | location | issue | verdict | impact | source |
|---|---|---|---|---|---|
| F1 | model.py:113-120; model_v2.py:143-158 | JEPA term $\tfrac1{Bd}\sum\lVert\bar p-\bar t\rVert^2=(2-2\cos)/d$ added unweighted to NB NLL summed over $n_{cell}n_{mag}$ bins, so the JEPA gradient is negligible | approximation (unstated) | high | BYOL `Waveforms/Cross Domain Papers/Cross-Domain Transfer Learning/2020 - Grill - Bootstrap your own latent - a new approach to self-supervised learning.md#L52-L58` |
| F2 | model_hjepa.py:734-800, 850-873, 1216-1258 | Trigger count from fixed-form ETAS on raw tokens; latent enters only $\mu_{bg}$, $\log w$, $b$. Latent contribution to short-term skill not identified | unverifiable | high | `Hazards/Seismic Hazard and Risk/2006 - Helmstetter - Comparison of Short-Term and Time-Independent Earthquake Forecast Models for Southern California.md#L113-L127` |
| F3 | jepa_cvar.py:94-147; run_continuous.py:117 | `true_cvar=gt.cvar` drives the dual penalty, so oracle information leaks into the proposal update | incorrect | high | — (code evidence) |
| F4 | jepa_cvar.py:370-396; continuous_env.py:309-320 vs 294-303, 334-341 | v2 samples $Y$ from a single lognormal with mixture-averaged $(\mu,\sigma)$, not from the GR mixture | incorrect | high | `…/2006 - Helmstetter - Comparison….md#L113-L117` (mixture over $P_m(m)$); law of total probability [not in library] |
| F5 | jepa_cvar.py:363-367, 399-416 | Windowed deterministic-mixture denominators with weights frozen in an online tracker; not DM-PMC/AMIS, biased | incorrect | medium | Cornuet et al. 2012, AMIS; Elvira et al. 2019 [not in library] |
| F6 | jepa_cvar.py:116-127, 146 | $\theta$ clipped after sampling but $q$ evaluated as an unclipped Gaussian, so boundary atoms get wrong IS weights and score | incorrect | medium | Owen 2013, *MC theory* ch. 9 [not in library] |
| F7 | data.py:52, 63 | $M_0$ proxy $10^{1.5M}/10^{18}$ omits $10^{9.1}$; the moment channel is ~0 | incorrect | medium | `Books/Seismology/2010 - Havskov - Routine Data Processing in Earthquake Seismology - With Sample Data, Exercises and Software.md#L1678-L1680` |
| F8 | model_hjepa.py:609-633, 817-832, 1108-1110 | GL-3 quadrature on 0.5° cells normalises Gaussians with $\sigma_{min}\ge0.025°$; normaliser can be underestimated, inflating density. Docstring says "exact" | approximation (unstated) | medium | `…/2006 - Helmstetter….md#L117-L129` (normalised $f$); quadrature error [not in library] |
| F9 | model_hjepa.py:1858-1960 | $W_r$ fitted on latents from independently initialised fold models, then applied to the main model's latent; ad hoc monotone penalty | incorrect | low | — (code evidence) |
| F10 | model_hjepa.py:1570-1581, 1646-1664, 1827; config batch 32, d=128 | VICReg with $n<d$ has an irreducible covariance floor; LayerNorm(no affine) puts the variance hinge at the feasibility boundary; regulariser inflates PR, so PR is not independent evidence | approximation (unstated) | medium | `Waveforms/Cross Domain Papers/Learned Representations and Layerwise Disentanglement/2022 - Bardes - VICReg - Variance-Invariance-Covariance Regularization for Self-Supervised Learning.md#L59-L73` |
| F11 | model_v2.py:112-126 | Epps–Pulley closed form; matches LeJEPA up to factor $N$ and $1/\sqrt{2\pi}$; exact integral instead of trapezoid | correct | low | `Methods, ML and Statistics/JEPA and Representation Learning/2025 - Balestriero - LeJEPA Provable and Scalable Self-Supervised Learning Without the Heuristics.md#L255-L259`, `#L284-L298`, `#L338-L346` |
| F12 | model.py:85-87, 109-112; model_hjepa.py:1666-1678, 1714-1722, 1729-1740 | Constant EMA τ (no ramp to 1); target encoder runs with dropout 0.1 in train mode; H-JEPA target branch uses *online* `pp_head` parameters for `comp_act` | approximation (unstated) | low | `Waveforms/Cross Domain Papers/Cross-Domain Transfer Learning/2023 - Assran - Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.md#L202`; BYOL `#L52-L54` |
| F13 | model.py:80, 91-108; train.py:26-31 | Predictor has no Δ; $\Lambda=\mathrm{softplus}(\cdot)\,\Delta\,\mathrm{softplus}(g(z,\log\Delta))$ is not additive; NB $r$ independent of Δ | approximation (stated in §2/§3 of design note) | low | design note L73-86, L195-197 |
| F14 | model.py:66-74; model_hjepa.py:1140-1176 | NB log-PMF and Janossy factor $\log(N!\,p_N)$ | correct | low | `Hazards/Multi Hazard/Methods/Hawkes and Point Processes/2018 - Reinhart - A Review of Self-Exciting Spatio-Temporal Point Processes and Their Applications.md#L105-L113` |
| F15 | model_hjepa.py:50-271 | Omori pdf/cdf, panel moments, Volterra renewal $W=1+n\omega*W$, $\Psi$, $\partial_s\Psi$ derived and check out; product integration is $O(h^2)$, not "exact" | correct | low | `…/2006 - Helmstetter….md#L125-L127`; `Hazards/Multi Hazard/Methods/Hawkes and Point Processes/2002 - Helmstetter - Subcritical and supercritical regimes in epidemic models of earthquake aftershocks.md#L106-L118` |
| F16 | model_hjepa.py:1216-1258, 1268-1276 | Teacher-forced Hawkes LL correct in form; HT factor inside $\log\lambda$ is Jensen-biased under subsampling | approximation (unstated) | low | Reinhart `#L111-L113`; Helmstetter 2006 `#L113-L119` |
| F17 | model_hjepa.py:313-323, 400-415 | Helmstetter $M_c(t,m)$ formula correct but used only as a feature; no event selection $m>m_c$, no $\rho^*$ correction | approximation (unstated) | medium | `…/2006 - Helmstetter….md#L161-L173` |
| F18 | model_hjepa.py:421-425 | History = last `max_events` within 30 d; mainshock drops out of trigger sum during sequences | approximation (unstated) | medium | `…/2006 - Helmstetter….md#L113-L115` (sum over all $t_i<t$) |
| F19 | baselines.py:18-35 | ETASLite: offspring in parent's mag bin; rate × horizon (no Omori integral); unnormalised $(d+r)^{-q}$ summed over cells; unfitted K | incorrect | high | `…/2006 - Helmstetter….md#L111-L127`; Helmstetter–Sornette 2002 `#L116` |
| F20 | baselines.py:9-16 | Rate divides by span first→last event, not by window length | incorrect | low | Zechar 2010 (rate forecast definition) [standard] |
| F21 | model_hjepa.py:2123-2205 (iid version 2096-2120) | "Clustered" S-test null uses fixed external ETAS-like cascade, not the forecast's own simulations; designed to be lenient. iid version matches Zechar | incorrect | medium | `Hazards/Seismic Hazard and Risk/2022 - Savran - pyCSEP - A Python Toolkit for Earthquake Forecast Developers.md#L92-L93`; `Hazards/Seismic Hazard and Risk/2010 - Zechar - Likelihood-Based Tests for Evaluating Space-Rate-Magnitude Earthquake Forecasts.md#L133-L147` |
| F22 | model_hjepa.py:1403-1422, 1460-1468, 1488-1505 | Background component sampled uniform-in-disc while the target is $\propto$ `bg_cell_probs` (non-uniform once `set_historical_spatial_prior` is called), so IS ratio ≠ 1; fallback draws are approximate | incorrect | medium | IS identity $w=p/q$ [not in library] |
| F23 | train.py:41-48, 50-68 | No held-out split; forecast written from shuffled *training* batch, averaged; no seed; NB $r$ averaged | incorrect | medium | design note L191-194 (acknowledged) |
| F24 | model_hjepa.py:1963-1984 | Key mismatch (`mean_cosine` vs `mean_abs_centered_cosine`); $|\cos|$ of centred vectors is not the "mean pairwise cosine" quoted in §10.2 | incorrect | low | — |
| F25 | model_hjepa.py:537, 1819-1823; config train 2006-2018 / test 2019-2024 | Moment-budget target 1.26e19 is computed on the full 2000-2024 catalog, which includes the test period | incorrect (leak) | low | design note L704-705 |
| F26 | jepa.py:106-197 | Hand-derived gradients check out; latent $z_c=\tanh(W\theta+b)$ is a reparametrisation of $\theta$ trained on proposal-dependent targets ($iw$, $r/r_{max}$) | correct (math) | low | VICReg `#L59-L67`; BYOL `#L54` |
| F27 | model_hjepa.py:1584-1615, 1793-1795 | Diagonal-Gaussian predictor NLL correct; slow-level target (120 monthly bins shifted by ≤7 d) ≈ context, so the slow JEPA is near-trivial | correct | low | LeCun 2022 H-JEPA (library: `Waveforms/Cross Domain Papers/LLM and Autoregressive Signal Models/2022 - LeCun - A Path Towards Autonomous Machine Intelligence.md`) |

### Details

**F1 — JEPA loss magnitude (model.py, model_v2.py).**
- Implemented: $\mathcal L=\frac{1}{Bd}\sum_{b}\lVert \bar p_b-\bar t_b\rVert_2^2+\sum_{c,m}\mathrm{NLL}_{NB}$, with $\bar\cdot=x/\lVert x\rVert$ and $d=128$.
- BYOL defines $\mathcal L=\lVert\bar q-\bar z'\rVert_2^2=2-2\cos$ (Grill #L56-L58). I-JEPA uses the sum of squared $L_2$ distances over target patches (Assran #L54-L56). The code's `F.mse_loss` default therefore divides the JEPA term by $d$.
- The term is bounded by $4/128$, while the NB term is a sum over 256 bins (default 8×8×4).
- Consequence: the encoder is trained almost entirely by the count likelihood. This is the most parsimonious explanation of §10.2's PR≈1.1 and of the finding that "a frozen latent is as good". The 2×2 ablation's "SIGReg cannot rescue" conclusion is therefore about a supervised regressor, not a JEPA.
- Verdict: approximation/weighting not stated anywhere.

**F2 — What the H-JEPA latent can be credited with.**
- In `AnisotropicPointProcessHead`, `trig_count` $=\sum_j k_{eff}\kappa_j\Psi(a_j,\Delta)$ uses only raw event ages and magnitudes and *global* scalars $(n,\alpha,c,p)$.
- The excitation features `comp_act` feed both the encoder and the mixture logits.
- The latent affects only $\mu_{bg}=\mathrm{softplus}(w^\top z_{slow})\cdot g(z)$, the mixture weights and $b(z)$.
- So any skill over `ParametricExcitationBaseline` may come from the embedded ETAS (with Volterra cascades) rather than from the representation. Helmstetter's ETES (#L113-L127) already contains exactly this structure.
- Without a constant-latent ablation of this head (the §10.2 control was done only on the old gridded model), H9 cannot attribute gain to the JEPA.

**F3 — Oracle leakage in v1.**
- Update: $\lambda\leftarrow[\lambda+\eta(|\widehat C-C^\*|-\tau|C^\*|)]_+$ and $A=r/r_{max}-\lambda|\widehat C-C^\*|/|C^\*|-b$, with $C^\*$ = `gt.cvar` supplied by `run_continuous.py:117`.
- The proposal is pushed toward configurations whose running estimate matches the true CVaR. Reported errors for "Hierarchical JEPA-CVaR" are not comparable with methods that do not receive $C^\*$.
- All methods also receive `gt.v95`; that is common to all of them but is still oracle information.

**F4 — Surrogate target in v2.**
- `leaf_params` returns $\bar\mu=\sum_m w_m\mu_m$ and $\bar\sigma=\max(\sum_m w_m\sigma_m,0.08)$.
- v2 samples $\ln y\sim\mathcal N(\bar\mu+\delta,\bar\sigma)$ and weights with the Girsanov ratio against $\mathcal N(\bar\mu,\bar\sigma)$. The tilt ratio $e^{\delta(\delta/2-u)/\sigma^2}$ itself is correct.
- The true model is the mixture $\sum_m w_m\mathcal N(\mu_m,\sigma_m)$, which `sample_y` and `tail_mean` use (eq. 9 of Helmstetter 2006 likewise mixes over $P_m(m)$).
- A single lognormal with averaged parameters has a lighter upper tail than the mixture (the high-$M$ components dominate the tail), so v2's CVaR is biased, probably low.
- This is a modelling bug, not variance.

**F5 — Windowed DM weights.**
- Implemented: $w_i=p(\theta_i)/\big[(1-\epsilon)\tfrac1W\sum_{j\in\text{win}(b)}q_j(\theta_i)+\epsilon p(\theta_i)\big]$ for $\theta_i\sim(1-\epsilon)q_b+\epsilon p$, accumulated online with no later re-weighting.
- $\sum_b\mathbb E_{q_b}[f p/\psi_b]=\int fp\sum_b q_b/\psi_b$ equals $B\int fp$ only if $\psi_b$ is the common mixture of all pooled proposals (full DM-AMIS re-weights every past sample).
- With a sliding window it is biased. The bias shrinks as proposals stabilise. AMIS is not in the library.

**F6 — Clipping in v1.** `theta = env._clip_theta(mean + std*eps)` maps out-of-support mass onto the $b$ and $M_{max}$ bounds. `log_q` is the unclipped Gaussian density at the clipped point and `prior.pdf` is non-zero there, so $w=p/q$ is not the Radon–Nikodym derivative of the actual sampling law, and the score $(\theta-\mu)/\sigma^2$ is evaluated at the wrong point.

**F7 — Moment units.** The code computes $\sum 10^{1.5M}/10^{18}$. With $\log_{10}M_0=1.5M_w+9.1$ (Havskov eq 6.20, #L1680, rearranged) the correct value is $10^{1.5M+9.1}/10^{18}$, so the code is smaller by $1.26\times10^9$. For M7 the channel is $3\times10^{-8}$. After `log1p` in `LongHistoryEncoderV2` it is numerically zero, so §10.2's "log-compressed long-history channels" fix carried only counts. `model_hjepa.py:361` gets this right ($10^{1.5m-8.9}$).

**F8 — Spatial normalisation.**
- $\log f(x)=\log\mathcal N_2(x;\mu,R\Sigma R^\top)-\log\hat Z_k$, where $\hat Z_k=\sum_q w_q\mathcal N_2(x_q)$ uses 3-point GL nodes per 0.5° cell (node spacing 0.11–0.19°).
- With $\sigma_{minor}$ clamped down to 0.025°, a ridge lying between node rows gives $\hat Z_k\ll Z_k$. That inflates $f$ at the data and rewards narrow components, so maximum likelihood can exploit the quadrature.
- Helmstetter's kernels are analytically normalised (#L129).
- Fix: analytic Gaussian mass over the rectangle (rotated case via finer adaptive quadrature), or floor $\sigma_{minor}$ at the node spacing.

**F9 — OOF dispersion.**
- $r(z)=\mathrm{softplus}(W_r z)$ is fitted on $z^{(f)}$ from *separately initialised* fold models (`TwoScaleHJEPA(copy.deepcopy(cfg))` after `torch.manual_seed(seed+101 f)`), then evaluated on the main model's $z$, whose coordinates are unrelated.
- The fitted $\mu^{oof}$ also come from 16-epoch fold models, not the deployed one.
- The heavy L2 penalty (0.8) mostly reduces $r$ to a constant, which limits the damage; hence low impact. §10.6 also finds dispersion moves CVaR by only ~7%.

**F10 — VICReg/SIGReg sizing.**
- VICReg: $v=\frac1d\sum_j\max(0,1-\sqrt{\mathrm{Var}+\epsilon})$, $c=\frac1d\sum_{i\ne j}C_{ij}^2$ (Bardes #L61-L73); the code matches.
- But with batch $n=32<d=128$ the empirical covariance has rank ≤31. If all variances are 1, $\sum_{i\ne j}C_{ij}^2\ge d^2/(n-1)-d\approx 400$, so $c\ge3.1$ is irreducible and the term fights the variance hinge.
- With `LayerNorm(elementwise_affine=False)`, each sample has $\lVert z\rVert^2\approx d$, so $\sum_j\mathrm{Var}_j\le d$ and the hinge "std ≥ 1 in every dimension" is only attainable at zero batch mean.
- The regulariser mechanically raises participation ratio, so PR/mean-cosine/Gaussianity are partly outputs of the loss, not independent collapse evidence.

**F11 — SIGReg.**
- Code: $\frac{1}{|A|}\sum_a\big[\frac1{n^2}\sum_{ij}e^{-(y_i-y_j)^2/2}-\sqrt2\,\frac1n\sum_i e^{-y_i^2/4}+\frac1{\sqrt3}\big]$.
- This is $\int|\hat\phi-e^{-t^2/2}|^2\,\varphi(t)\,dt$ in closed form with $\varphi$ the standard-normal density.
- LeJEPA's Algorithm 1 uses weight $e^{-t^2/2}$, a trapezoid on $[-5,5]$, and a factor $N$ (#L284-L298). The code differs only by the constant $N\sqrt{2\pi}$.
- The $O(1/n)$ V-statistic bias is as in LeJEPA Thm 6 (#L340-L344).
- Memory is $O(n^2|A|)$ rather than $O(n)$ (fine for $n=32$).
- In model_hjepa the input is batch-centred first, which disables the mean part of the test.

**F12 — EMA and target branch.**
- $\bar\theta\leftarrow\tau\bar\theta+(1-\tau)\theta$ with constant τ = 0.996 (model.py) or 0.992 (hjepa). BYOL and I-JEPA ramp τ to 1 (Assran #L202).
- `nn.TransformerEncoderLayer` defaults to dropout 0.1, so targets are noisy in training mode.
- In `TwoScaleHJEPA.encode(target=True)`, `comp_act` uses online (not EMA) Hawkes/anchor parameters, so the target is not a pure EMA function.

**F13 — Horizon handling in the gridded model.**
- $\Lambda_\Delta=\mathrm{softplus}(w^\top z)\,\Delta\,\mathrm{softplus}(h(z,\log\Delta))$ satisfies $\Lambda_{\Delta_1+\Delta_2}=\Lambda_{\Delta_1}+\Lambda_{\Delta_2}$ only if $h$ is constant in Δ.
- The predictor ignores Δ, so in multi-horizon training (train.py) the JEPA target varies with Δ but the prediction cannot.
- Acknowledged in design note §3 item 2. The §10.7 additivity evidence is empirical, not structural.

**F14 — Count likelihoods.**
- $\log p_{NB}=\log\Gamma(k+r)-\log\Gamma(r)-\log k!+r\log\frac{r}{r+\mu}+k\log\frac{\mu}{r+\mu}$: correct. The $+\epsilon$ inside the logs adds a negligible bias.
- The Janossy factor $\log(N!p_N)$ times i.i.d. normalised mark densities matches $J_n=n!\,p_n\,\Pi^{sym}_n$ (Reinhart #L107).

**F15 — Hawkes/Volterra algebra.** I re-derived each piece:
- $\omega(s)=(p-1)c^{p-1}(s+c)^{-p}$ matches Helmstetter eq 12 (#L127).
- The panel moment $i_1$, its large-$r$ form $(q\,\mathrm{pref}\int_0^r(1+\xi)^{-q}d\xi-i_0)/r$ and its 4-term Taylor series are correct.
- The renewal $W=1+n\omega*W$ is the self-consistency equation (Helmstetter–Sornette eq 7-10, #L106-L118). It implies $m(s)=\mu W(s)$ and per-parent expected count $\int_0^\Delta W(v)\omega(a+\Delta-v)dv$.
- The FTC derivative $\omega(a+s)+\int_0^sW'(v)\omega(a+s-v)dv$ is correct.
- The only issue is wording: piecewise-linear product integration is second-order accurate, not "exact".

**F16 — Teacher-forced likelihood.**
- $\ell=\hat h\sum_i[\log\lambda(\tau_i)+\log f_{xyz}+\log f_m]-\Lambda$, with $\lambda=\mu+\sum_{past}g+\hat h\sum_{k<i}g$.
- The form is correct.
- When the 512-event cap subsamples, $\hat h\sum\log\lambda$ with an HT-scaled in-window sum is not unbiased (log of an unbiased sum).
- Marks are separable and the spatial density does not depend on parent location, which is a simplification relative to ETAS's $f(\vec r-\vec r_i,m)$ (Helmstetter #L117-L119).

**F17 — Completeness.** The formula $m_c=m-4.5-0.75\log_{10}t$ (days), floored at the base value, is correct (#L163). Helmstetter then "select[s] only earthquakes with $m>m_c$" for the rate and the likelihood (#L167) and corrects productivity (#L171). The code does neither, so on undeclustered short horizons (the H9 regime) early-aftershock incompleteness biases both $n$ and the count likelihood.

**F18 — History truncation.** `i0 = i1 - max_events` keeps the newest events. Days after an M7 with hundreds of M2.8+ aftershocks, the mainshock (largest $\kappa_j$) leaves the trigger sum and the teacher-forced likelihood. The 30-day window also drops older sequences that still contribute Omori tails. ETAS sums over all $t_i<t$ (#L115).

**F19 — ETASLite.**
- Implemented: $\lambda_{c,m}\mathrel{+}=k10^{\alpha(M_j-3)}(a_j+c)^{-p}\Delta\,(r_{cj}+d)^{-q}$, added to *the parent's own magnitude bin*.
- ETES uses $P_m(m)\sum\rho(m_i)\psi(t)f(\vec r)$ with $P_m$ independent of the parent (#L115-L117; Helmstetter–Sornette #L116 "independent of the magnitude of the mother").
- Also: no temporal integral over $[0,\Delta]$ (large overestimate when $a_j\lesssim\Delta$); $f$ unnormalised over cells (total offspring scales with grid resolution); parameters not fitted.
- An M6+ parent therefore puts all its offspring in the open top bin, which plausibly explains the "60×" moment overshoot. This baseline should not anchor T-tests.

**F20 — HistoricalRate.** The duration is $t_{last}-t_{first}$ of the supplied history, not the window length. A sparse or late-starting history inflates the rate.

**F21 — Clustered S-test.**
- The S-test quantile $\zeta=|\{\hat S\le S\}|/|\{\hat S\}|$ with $N_{sim}=N_{obs}$ (Zechar #L133-L147) is what `csep_iid_s_quantiles` computes; it is correct.
- `csep_clustered_etas_s_quantiles` replaces the forecast's own sampling distribution with a cascade whose parameters (`imm_rate_7d=4.1`, `etas_alpha`, $\sigma_{km}$, t-distributed dispersal) are external. pyCSEP's catalog-based S-test uses catalogs simulated *from the forecast* (#L92-L93).
- The test docstring says the null exists "so sharp fault-aligned priors are not falsely rejected". That tunes the null to the model, so pass rates from it are not CSEP S-test pass rates.

**F22 — Scenario sampler.**
- `w_p_cond[K]` uses $p_{in}=\sum$ `bg_cell_probs` over in-disc nodes, i.e. the target is non-uniform within the disc.
- Background draws are uniform in the disc, and `log_iw_comp` assumes equal within-component densities.
- After `set_historical_spatial_prior`, this mismatch makes the IS weights biased for background scenarios.
- The post-40-rejection fallback (quadrature node + uniform jitter) does not sample $f_k$ restricted to the disc, despite the "no biased fallback" comment.

**F23 — train.py.** Design note defect 1 is still present: `write_forecast(model, next(iter(dl)), …)` writes an in-sample forecast averaged over a shuffled training batch, and no seed is set. Averaging NB $r$ across issue times does not give the dispersion of the averaged forecast.

**F24 — Collapse diagnostics.** $PR=(\sum\lambda)^2/\sum\lambda^2$ is the standard participation ratio (correct). However, the degenerate branch returns `mean_cosine` while the main branch returns `mean_abs_centered_cosine`. The latter is $|\cos|$ after centring; for isotropic $d=128$ data it is ≈0.07, whereas the §10.2 figure of 0.958 is an uncentred cosine. The two are not comparable.

**F25 — Moment target leakage.** The default `target_moment_rate_nm_yr=1.26e19` is the "full catalog" release (design note L704-705). Under the benchmark config (train ≤2018, test 2019–2024) it includes Ridgecrest-era release. The effect is small given the [0.5, 1.6] hinge, but it is test information in the training loss.

**F26 — LightweightJEPA.**
- The gradients check out: $\partial/\partial\hat z=2e/n$; variance hinge $\partial\,\mathrm{std}_k/\partial z_{ik}=(z_{ik}-\bar z_k)/(n\,\mathrm{std}_k)$; tanh chain rule; Jacobian $\mathrm{diag}(1-z^2)W^\top$.
- The context latent is a fixed-width tanh reparametrisation of θ (`embed_dim=4`, input dim 2–5). Its regression targets (`tanh(r_scaled)`, `log iw`) depend on the current proposal and on the batch maximum, so they are non-stationary and not properties of θ.
- The "JEPA" acts as a learned random-feature basis for the tilt; no hazard structure is identifiable from it.

**F27 — Stochastic predictor.** $\tfrac12[(z-\mu)^2e^{-2\log\sigma}+2\log\sigma]$ is the correct diagonal-Gaussian NLL up to a constant. For Δ ≤ 7 d, `future_long_history` is the 120-month context shifted by ≤7 days, so the slow-level target is nearly identical to the context input: the slow "hierarchy" receives almost no predictive signal.

### Assumptions (hidden or unstated)

- **"Latent = world model."** The losses in model.py/model_v2.py can identify at most what the NB count head needs (F1). In model_hjepa the short-term dynamics are hard-coded ETAS (F2). The claims in the docs and docstrings that the latent represents seismic dynamics are not identifiable from these losses.
- **Isotropic-Gaussian target geometry.** LeJEPA's optimality argument is about downstream probes on embeddings of rich data. Here the signal is low-dimensional (design note §10.7: the declustered monthly target is Poisson). Forcing 128-d isotropy then adds nuisance variance rather than information (F10).
- **Separable marks.** Space, depth and magnitude are independent of the triggering parent; offspring of a parent are not spatially localised in the likelihood, only through the mixture logits.
- **Stationarity of Hawkes parameters.** $(n,\alpha,c,p)$ are global and do not depend on the latent or the region; $M_{max}$ is a global learned scalar.
- **Completeness.** Constant $M_c=2.8$ in the likelihood (F17).
- **Leakage.**
  - No train/test separation in `train.py` (F23).
  - Moment target uses test years (F25).
  - v1 JEPA-CVaR uses `gt.cvar` (F3).
  - All continuous methods use `gt.v95` as the tail threshold.
  - The OOF folds in F9 are contiguous blocks of rolling windows, which is acceptable for dispersion only.
  - `CatalogWindowDataset` itself is leakage-safe (strict `< t` for context and long history, future-only counts). I agree with design note §3 on that.
- **Units and normalisation.**
  - Moment units are wrong in data.py (F7).
  - The rotated Gaussian is in degree space without $\cos\phi$ scaling, while `compute_component_excitation` uses a 0.68 factor, so geometric conventions are inconsistent.
  - The SIGReg scale differs from LeJEPA by $N\sqrt{2\pi}$, so `sigreg_weight` values are not transferable.
- **"Exact" labels.** "Exact" is used in docstrings for product integration (F15), quadrature normalisation (F8), the DM-AMIS weights (F5) and the scenario sampler (F22); each is an approximation.

### Tests

Tests that touch this layer are `tests/test_hjepa_g01_g05_and_ingestion.py`, `tests/test_t1_1_and_t1_3_gates.py`, and a smoke use in `tests/test_seisgno_and_mfis_gates.py`.

**Independent truth (good):**
- `test_nb_count_log_janossy_poisson_limit`: the r→∞ limit against the Poisson form, and the PMF summing to 1.
- `test_g25…`, first part: Monte Carlo branching simulation (`simulate_hawkes_window`) against the Volterra expected count, including the re-issued second window. This is a separate algorithm, although it shares the kernel parameterisation.

**Self-consistency or tautological:**
- G24 "exact I2 additivity": `interval_expected_count` returns $F(b)-F(a)$ on a shared grid, so $c_{01}+c_{12}=c_{02}$ holds by telescoping.
- G24 "FTC": compares two code paths built on the same piecewise-linear $W$.
- G24 "grid convergence": 48 vs 192 points is self-convergence. No analytic reference is used, e.g. the exponential-kernel Hawkes closed form, or the $n\to0$ limit against $\int\omega$.
- G25 secular ratio: `secular/bg_only == 1/(1-n)` restates the formula.
- G25 teacher-forced LL: only checks that gradients are finite and non-zero.
- `test_fit_endogenous_dispersion_oof`: asserts $r\in(0.1,251)$, which is guaranteed by `.clamp(0.15, 250.0)`.
- `test_csep_clustered_etas_s_quantiles`: asserts the clustered null is *more lenient* than iid. That is the design intent (F21), not correctness.

**Missing:**
- Any test of `model.py`, `model_v2.py`, `train.py`, `data.py` (units, F7) or `baselines.py` (F19).
- EMA update and stop-gradient.
- `sigreg_epps_pulley`: should be ≈ the $O(1/n)$ bias for N(0, I) samples and large for collapsed or anisotropic samples.
- `vicreg_anti_collapse_loss`.
- `latent_collapse_diagnostics` (key bug, F24).
- Spatial normaliser accuracy against a fine-grid or analytic integral (F8).
- `sample_scenarios` unbiasedness: weighted moments against target moments (F22).
- `jepa.py` gradients against finite differences.
- `run_jepa_cvar*` estimates against `gt.cvar` without oracle inputs (F3–F5).


## Layer report: L5_decision

### Audit — L5 decision layer and end-to-end pipeline (branch `filippo`)

Scope: `methods/hjepa_mpc.py`, `methods/hjepa_pipeline_is.py`, `envs/asset_pomdp.py`, `tree_env.py`, `spatial_env.py`, `continuous_env.py`, `env.py`, `methods/tree_common.py`, `methods/llm_configurator.py`, `tests/test_t1_1_and_t1_3_gates.py` (G28/G29). I followed imports into `eq_jepa/l3_multifidelity.py` (`AssetCapacityState`, `evaluate`, `_loss_with_exposure`), `eq_jepa/model_hjepa.py::sample_scenarios`, `eq_jepa/l2_generator.py::generate_spectra`, and `scripts/run_agentic_hjepa_benchmark.py` (how L5 is driven and scored). I read the code only; I did not run it.

Design intent I checked against: `docs/l0_l3/EQ-JEPA_sequential_definition.md` L156–166 says L5 should solve "min_a c(a) subject to CVaR_α[Y | a, λ] ≤ r̄ … as a **constrained finite-horizon MPC**". L361 says the L4→L5 interface is "`(v_α, c_α)` plus the weighted tail-scenario set". L150–154 says "Always report the pair `(α, Pr(collapse))` together." The coauthor briefing claims "POMDP-MPC … 17-Pt Mixture Signed VoI … Exact MCKP DP".

Note on the library: `Early Warning/.../2017 - Straub - Value of information A roadmap….md` actually contains a DAS supplement, not Straub's paper, so I cite Giordano 2022 and Andriotis 2021 for VoI and POMDPs instead. Sopasakis, Chow, Baudry, Cassel, Rockafellar–Uryasev (primary), Cornuet AMIS, Liu & West (primary), Park & Ang (primary), Sadigh 1997, Houng 2025, Ruszczyński and Acerbi are **not in the library**. Where I rely on them they are marked [not in library].

---

### Summary

- **The CVaR "hard constraint" is not enforced.** All planners minimise $c+\bar W+6(v+2v^2)$, where $v=(\mathrm{CVaR}-\bar r)^+$. That is a fixed soft penalty with no multiplier update, so it is not an augmented Lagrangian. Any action whose cost saving exceeds the penalty is selected even though it breaks the cap. For example, skipping a retrofit (cost 0.18) is preferred whenever the resulting violation is below about 0.028, which is 35% of the 0.08 meso cap. (F1)
- **L5 takes the CVaR of the wrong random variable.** The loss fed to the window-risk routine is the fidelity-0 *conditional expected* loss $E[Y\mid Sa]$, a smooth mixture over `p_coll`. CVaR of a conditional mean is never larger than CVaR of the loss itself (convex order), and the collapse atom is smeared out. As a result `prob_collapse` (computed as $y\ge0.999$) is ≈0 by construction. (F2)
- **L4 never feeds L5.** L5 builds its own 200–320-draw cache with a fixed tilt. That cache has no epistemic GMM term (σ_ep = 0.18 is dropped), no multi-fidelity (MFIS) high-fidelity correction, and no ESS or confidence intervals. The variance reduction and bias control claimed for L4 therefore do not reach any decision. (F3, F9)
- **Inspection looks safer than it is.** The inspect-then-act option reports and is penalised with $E_o[\mathrm{CVaR}(W\mid b_o,a^*(o))]$ rather than the CVaR of the policy's unconditional loss. CVaR is concave on mixtures, so this understates the risk of the inspection policy. The same number is passed to the portfolio allocator as `post_action_cvar`. (F5)
- **The "MPC" is a one-step greedy choice**, not a finite-horizon MPC. The "annual" planner charges a retrofit's full cost against a single window of losses, with no horizon or discounting, and sets the meso cap with an ad-hoc formula. In the benchmark script the "annual" planner is actually given the 7-day crisis cache. (F8)
- **The portfolio allocator (labelled DDMAC; it is in fact a knapsack DP) breaks its budget in expectation.** Inspection is charged only its own cost (0.004 or 0.012), but its "gain" already includes expected follow-up repairs or retrofits (up to 0.18). Sites are treated as independent, and there is no portfolio-level CVaR. (F6)
- **`continuous_env.rollout_with_proposal` is a biased importance sampler.** Gaussian proposal draws are clipped onto the truncation bounds and then weighted by a density ratio at the clipped point. With the default proposal about 37% of draws land on an atom at m_max = 7.1, and about 16% on b = 1.1. (F10)
- **What is correct:** the Bayes and Tobit (censored-observation) updates, the preposterior quadrature, the compound-Poisson and negative-binomial window-maximum CDFs, the Rockafellar–Uryasev CVaR identity, the defensive-mixture and truncated Gutenberg–Richter likelihood ratios, the W_max bound and the Liu–West constants. The gate tests are mostly self-referential: the G28 "CRN bit-identity" exercises an RNG that is never used, and G29 grades decisions with the planner's own model and cache. (Tests)

---

### Findings table

| id | location | issue | verdict | impact | source |
|---|---|---|---|---|---|
| F1 | `hjepa_mpc.py:319-321` (used 339, 499, 536, 599) | Fixed quadratic-plus-linear penalty λ=6 stands in for the hard CVaR constraint; no dual update | incorrect | high | Andriotis 2021 `…/2021 - Andriotis - Deep reinforcement learning driven inspection….md#L229-L255` |
| F2 | `hjepa_mpc.py:299,465` → `l3_multifidelity.py:583-592`; `hjepa_mpc.py:107` | CVaR is taken of $E[Y\mid Sa]$ (collapse smeared out); `prob_collapse` ≈ 0 by construction; with closure the collapse loss is 0.42 and is never counted | incorrect | high | Liu 2020 `…/2020 - Liu - Quantifying the seismic risk for electric power distribution systems.md#L147-L161`; design note L150-154 |
| F3 | `hjepa_mpc.py:170-215` vs `hjepa_pipeline_is.py:440-441,588-614` | L4 output (MFIS weights, HF correction, θ_ep) never reaches L5; the L5 cache has no epistemic term | incorrect (vs design) | high | design note L361 |
| F4 | `hjepa_mpc.py:308-311, 478-484` | Belief mixed at the single-event level, $\exp(-\Lambda E_b p_\theta)$, instead of $E_b\exp(-\Lambda p_\theta)$ | incorrect | medium | Andriotis `#L64-L85` (predictive, eq 4–5) |
| F5 | `hjepa_mpc.py:549, 613-614, 689-690, 731` | Inspection option's risk = $E_o[\mathrm{CVaR}]$, which understates the unconditional CVaR of the policy | incorrect | high | Giordano 2022 `…/2022 - Giordano - The value of seismic structural health monitoring….md#L121-L145`; [not in library: Acerbi 2002 on mixture concavity] |
| F6 | `hjepa_mpc.py:686-719` | Knapsack budget counts only the inspection's own cost while its gain includes follow-ups; no portfolio CVaR; no spatial correlation | incorrect | high | Andriotis `#L233-L241` (hard cumulative-cost constraint); Bonstrom 2014 `#L19` |
| F7 | `hjepa_mpc.py:57-117, 315` | Window loss = max single-event loss at a frozen state; expected cost uses $E[\max]$ not $E[\sum]$; no damage accumulation within the window | approximation (unstated) | medium | P.G.d.Q. 2025 `#L23` |
| F8 | `hjepa_mpc.py:323-356, 578-630`; `run_agentic_hjepa_benchmark.py:699` | One-step greedy "MPC"; no horizon or discounting for retrofits; heuristic subgoal; "annual" planner given crisis cache | incorrect (vs stated design) | high | design note L156-166; Giordano `#L153-L157` (life-cycle discounting) |
| F9 | `hjepa_mpc.py:84,178-215`; `run_agentic_hjepa_benchmark.py:723-727` | 200–320 self-normalised IS draws at α=0.99 with no ESS or CI; the "true" violation is scored on the same cache and model (in-sample) | approximation (unstated) | medium | Liu 2020 `#L163-L165` (estimator from i.i.d. samples) |
| F10 | `continuous_env.py:362-370` | θ clipped onto bounds, then weighted by the density ratio p/q at the clipped point, which gives a biased IS estimator | incorrect | high | [not in library: Owen, *MC theory*, ch. 9 support condition] |
| F11 | `asset_pomdp.py:88, 346-358, 477, 486-490` | SHM: true T1 handed to the belief; the same f(D) law in truth and filter ("inverse crime"); 2% noise excludes environmental variability | approximation (unstated) | medium | Prendergast 2018 `#L117` |
| F12 | `asset_pomdp.py:380-426` | Liu–West constants correct, but applied in logit space and then clipped, so "exactly preserves mean/cov" is false; jitter also applied to the dynamic damage state | approximation | low | Moradkhani 2004 `#L185-L197` |
| F13 | `asset_pomdp.py:307-358`; `hjepa_mpc.py:358-423, 512-556` | Bayes reweighting, Tobit atoms, preposterior node weights | correct | low | Andriotis `#L64-L85`; Giordano `#L121-L139` |
| F14 | `hjepa_mpc.py:82-105, 482-492` | Poisson and NB window-maximum CDF; RU tail-integral CVaR; grid error ≤ Δg | correct | low | Liu 2020 `#L153-L161`; [not in library: NB probability generating function] |
| F15 | `hjepa_pipeline_is.py:151-180, 369-419, 556-588`; `hjepa_mpc.py:198-204` | Defensive-mixture likelihood ratios and truncated-GR tilt correct; W_max bound valid; DM-AMIS form correct, but "exact/unbiased" is overstated for adaptive proposals | approximation | low | [not in library: Cornuet 2012; Marin et al. 2019] |
| F16 | `model_hjepa.py:1410-1412` vs `1460-1465` (chained into L4/L5 weights) | Background component proposed uniform-in-disc, while the target uses the fitted `bg_cell_probs` histogram; the density ratio is missing from `iw_scenario` | incorrect | medium | [standard IS identity] |
| F17 | `asset_pomdp.py:514-536` | "Park–Ang" truth model: extra 0.35 scaling and 0.08 offset; deformation term summed per event | approximation (mislabelled) | medium | Hatzigeorgiou 2010 `#L106-L110` |
| F18 | `asset_pomdp.py:37-72` | HAZUS-type expected loss $\sum_k[P(\ge k)-P(\ge k{+}1)]r_k$ | correct | low | Giordano `#L105-L111` (eq 4–5) |
| F19 | `llm_configurator.py:28-45` | LLM turns free text into prior (μ, σ), with silent defaults 0.25/0.15 if parsing fails; contradicts the "never computes probabilities" docstring | unverifiable | low | — |
| F20 | `spatial_env.py:207-214` | Independent ε per site (no between-event term, no spatial correlation), so the tail of the portfolio sum is underestimated | approximation (unstated) | medium | Bonstrom 2014 `#L19` |
| F21 | `continuous_env.py:37-63, 251-265` | Sadigh 1997 rock PGA coefficients and σ; discretised truncated GR | correct | low | [not in library: Sadigh et al. 1997; Houng et al. 2025] |
| F22 | `tree_env.py:165-208`; `spatial_env.py:247-291`; `tree_common.py` | Sequential IS weight $\prod_t p(a_t)/q(a_t)$ | correct | low | [standard] |
| F23 | `hjepa_mpc.py:119-126` | "Exact" Fissler–Ziegel score evaluated against the forecast's own distribution, so it is a self-score, not verification | approximation | low | design note I3 L49-51 |

---

### Details

**F1 — soft penalty presented as a hard constraint.**
- Implemented: $J(a)=c(a)+\int_0^1 S_W(g)\,dg+\lambda\,[v+2v^2]$, with $v=(\mathrm{CVaR}_\alpha(W\mid a)-\bar r)^+$ and $\lambda=6$ fixed.
- Published: Andriotis eq 24 relaxes risk constraints as $\max_{\lambda\ge0}\min_\pi V^\pi_\lambda$, with "Lagrange multipliers, λ_m, constitute the dual variables of the max-min dual problem" (#L245-L255). Budgets are hard constraints handled by state augmentation (#L243).
- An l1 penalty is exact only when λ exceeds the optimal multiplier [not in library: Nocedal & Wright §17.2]. With a finite action set this means λ > Δcost/violation for every competing pair, which λ = 6 does not guarantee.
- The docstring (L20) says "hard constraint"; the config comment says "Augmented-Lagrangian". Neither is true.
- Impact: high. Every L5 action, the risk-neutral vs risk-averse comparison, and the H5 test hinge on this.

**F2 — CVaR of a conditional mean.**
- At fidelity 0 the loss is $y=(1-p_c)\,\ell(\mu)+p_c\,c_{coll}$ mixed with a non-structural term (`l3_multifidelity.py:585-592`), i.e. $E[Y\mid Sa,\theta]$.
- Liu eq 7 defines CVaR on the loss distribution itself: "$\mathrm{CVaR}_\alpha=\mathbb{E}\{P_{loss}\mid P_{loss}\ge \mathrm{VaR}_\alpha\}$" (#L151). By Jensen / convex order, $\mathrm{CVaR}_\alpha(E[Y\mid Sa])\le\mathrm{CVaR}_\alpha(Y)$ [standard].
- `prob_collapse` counts $y\ge0.999$. A smooth mixture almost never reaches that, and with `closed=True` the collapse loss is 0.42. So the reported pair (α, Pr(collapse)) that the design note demands is meaningless.
- Impact: high. CVaR is biased low exactly in the collapse regime that drives H5.

**F3 — the L4→L5 chain is broken.**
- `HazardScenarioCache.from_l0_l2` calls `generate_spectra` with the default `epistemic_ln_scale=0` and never multiplies by $e^{\theta_{ep}}$. L4 does both (`hjepa_pipeline_is.py:198,441`).
- L5 also uses only the LF surrogate, so the L4 HF correction (the HT-weighted term, gate G22: −14.5% bias for the deterministic-only estimator) never reaches decisions.
- Omitting σ_ep = 0.18 in log space narrows the Sa distribution, so tail risk is biased low.
- Impact: high. L4's verified estimator is not what L5 decides on.

**F4 — wrong mixing order over the belief.**
- Implemented: $F_W(y)=\exp\{-\Lambda\sum_i w_i\,p_i(y)\}$, where $p_i(y)=P(Y>y\mid\theta_i)$.
- Correct predictive (θ is fixed for the whole window): $F_W(y)=\sum_i w_i\exp\{-\Lambda p_i(y)\}$. This follows from eq 5 in Andriotis (#L78), which marginalises the state *after* conditioning.
- Since exp(−x) is convex, the code overstates $P(W>y)$. The error is negligible when $\Lambda p\ll1$ but material in aftershock windows with Λ of order 1.
- The docstring claims "predictive-mixture risk $\mathrm{CVaR}_\alpha(E_b[P(W\mid\theta)])$". That is not what is computed.
- Impact: medium (conservative direction).

**F5 — inspection risk is a nested risk.**
- Implemented: `expected_post_cvar` $=\sum_k q_k\,\mathrm{CVaR}_\alpha(W\mid b_{o_k},a^*(o_k))$, and the objective is $c_I+\sum_k q_k\min_a J(b_{o_k},a)$.
- Giordano eq 12 / 13 (#L139-L145) uses *expected cost*, which is linear in the belief, so averaging over outcomes is exact there. For a risk functional it is not: CVaR is a concave distortion, so $\mathrm{CVaR}(\sum_k q_k F_k)\ge\sum_k q_k\mathrm{CVaR}(F_k)$ [not in library: Acerbi 2002].
- The code therefore compares an unconditional risk (direct actions) with a conditional-average risk (inspection). This systematically favours inspection, and the understated value is passed to the knapsack as `post_action_cvar`.
- A signed (possibly negative) VoI is plausible for non-linear J, and is correctly reported (A33). By contrast, Andriotis #L227 shows VoI ≥ 0 only for expected-cost POMDPs.
- Impact: high.

**F6 — the portfolio knapsack.**
- The DP itself is a correct multiple-choice knapsack (I traced the recursion and backtracking).
- The problem is the inputs. Each site's gain for an inspection includes $E_o[\text{follow-up cost}]$, but $c_u$ uses only `ACTIONS[insp].direct_cost`. A budget of 0.08 can therefore "buy" several inspections whose expected follow-up retrofits cost several times 0.18. Andriotis treats such budgets as hard cumulative constraints (#L236).
- Sites are coupled only through the budget. Each site has an independent cache (`seed+idx`) and a per-site cap, so the joint tail is ignored. Bonstrom: "Disregarding the spatial correlation in ground motion intensity has been shown to significantly reduce the variance in loss" (#L19).
- `dual_multiplier` is a two-unit backward difference of a step function, not a dual variable. "Decentralized … Lagrangian dual" describes code that is no longer there.
- Impact: high for the portfolio results.

**F7 — window maximum at a frozen state.**
- $W=\max_{j\le N}Y_j$ with marks i.i.d. and independent of N, all evaluated at the pre-window θ. For aftershock windows this ignores cumulative damage between events: "repeated ground shaking … progressively reduces the structural capacity" (P.G.d.Q. 2025 #L23).
- `expected_total_cost` adds $E[W]$, which is below the expected *sum* of losses when Λ is large.
- The comonotone "A30" lower bracket is valid: $1-e^{-\Lambda p}\ge p(1-e^{-\Lambda})$ by concavity.
- Impact: medium.

**F8 — not an MPC.**
- `plan_macro_annual` and `plan_meso_operational` each enumerate actions for a single window and take the arg-min. Nothing is propagated over a horizon, and the receding-horizon or constraint-satisfaction logic the design note asks for is absent (L160).
- Retrofit (0.18) is weighed against one window of loss even though its benefit persists. Giordano discounts benefits over the life cycle (eq 15, #L155).
- The subgoal is $\mathrm{clip}(0.08\,(1-0.35\,\mathrm{CVaR}/0.28),\,0.05,\,0.18)$. Its upper bound 0.18 can never bind, and the formula has no derivation.
- In `run_agentic_hjepa_benchmark.py:699` the "annual" planner is fed `cache_active` (a 7-day crisis cache), while `macro_cvar_cap = 0.28` is labelled annual.
- Impact: high (retrofit-vs-closure decisions).

**F9 — Monte Carlo noise and in-sample scoring.**
- $F_W$ is a nonlinear plug-in of a self-normalised IS estimate built from 200–320 draws. At α = 0.99 with Λ ≈ 1 the tail is set by $P(Y>g)\approx0.01$, i.e. a handful of effective samples.
- No ESS, bootstrap or tail-ESS is computed at L5, contrary to I5. Actions share the cache (common random numbers, which is good for ranking), but absolute CVaR-versus-cap tests are noisy.
- The benchmark scores "true" violations on the same `h_cache` and the same fidelity-0 L3 model the planner used. That is in-sample optimism with no model error.
- At step 8 the realised event is drawn from the top 8% of Sa, not according to the hazard.
- Impact: medium.

**F10 — biased IS in `continuous_env`.**
- `theta = clip(q.sample())` and then $w=p(\tilde\theta)/q(\tilde\theta)$. Clipping turns the proposal mass outside $[b_{lo},b_{hi}]\times[m_{lo},m_{hi}]$ into point masses, but those draws are weighted by a density ratio.
- With the default proposal (mean 7.0, sd 0.3) $P(m_{max}>7.1)=0.37$, each such draw has $w\approx1.59$, and $E_q[w]\approx1.6\neq1$. For b, $P(b>1.1)=0.16$.
- Correct alternatives: sample without clipping and use $w=p/q$ (p = 0 outside the support), or use a truncated proposal.
- Impact: high for any result using the continuous (Houng) environment.

**F11 — SHM likelihood ("inverse crime").**
- $\ln f_{obs}\sim N(\ln f_1(\theta),0.02^2)$ with $f_1=\sqrt{1-0.35D}/T_1$. The sensitivity is ≈0.19 per unit D, so σ_D ≈ 0.10, matching the comment.
- The belief is initialised with the *true* T1 (L477), and the same f(D) law generates the truth. The SHM observation therefore pins D with no model or T1 uncertainty, and it carries no information on (η, α_pv).
- Prendergast: "temperature … can induce an apparent shift in frequency which can overshadow the changes due to damage" (#L117).
- Impact: medium. SHM VoI is inflated.

**F12 — Liu–West.**
- $a=(3\delta-1)/(2\delta)$, $h^2=1-a^2$, $m_i=a\theta_i+(1-a)\bar\theta$ all match Moradkhani eq 29–30 (#L191-L197).
- Mean/covariance preservation holds only in logit space before `_from_logit_space` clips to narrower bounds, so the docstring's "exactly preserves" is false.
- Applying kernel jitter to the dynamic damage state compounds the process noise added in `transition_action_and_aging`.
- Impact: low.

**F13 — Bayes and Tobit updates.**
- Interior observations: $\ell=\phi((o-D)/\sigma)$. Atoms: $\Phi((lo-D)/\sigma)$ and $\Phi((D-hi)/\sigma)$. Normalised posterior: Andriotis eq 4 (#L66-L72); Giordano eq 8 (#L123).
- Preposterior node weights $q_k\propto\Delta_k\sum_i w_i\,p(o_k\mid\theta_i)$ match Giordano eq 9 (#L127). They are consistent with the generator in `observe_inspection` (clip to [0, 0.98]).
- With 21 Gauss–Legendre nodes the spacing is about 1.4σ_lnf in the SHM case, so quadrature error is small.
- Impact: low.

**F14 — window CDF and CVaR.**
- Poisson thinning gives $F_W=e^{-\Lambda\bar F_Y}$. The NB probability generating function gives $(1+\Lambda\bar F_Y/r)^{-r}$; both correct.
- $\mathrm{CVaR}=v+(1-\alpha)^{-1}\int_v^1 S_W$ matches Liu eq 8–9 (#L155-L161), using $E(W-v)^+=\int_v S_W$ with $W\le1$.
- Trapezoid integration on a step function and the grid VaR add at most about Δg: 0.001 for the main estimate, 0.005 for the per-particle n_grid = 201.
- Impact: low.

**F15 — IS weights in the pipeline.**
- Defensive Gaussian shift: $q/p=(1-\delta)e^{d(\epsilon-d/2)}+\delta$, correct. Epistemic and joint Girsanov ratios are correct. Truncated-GR ratio (`model_hjepa.py:1529`) is correct.
- W_max $=1/(\delta\cdot0.25\cdot\delta\cdot\min r_{mag})$ is a valid upper bound, because each DM summand is bounded below by the product of the minima.
- Deterministic-mixture weights $T/\sum_t q_t/p$ have the right form. However, the proposals were adapted on earlier samples, and Cornuet AMIS has no unbiasedness proof in that setting [not in library: Marin, Pudlo & Sedki 2019]. "Exact/unbiased" is overstated.
- Impact here: low.

**F16 — background component density (chained from L1).**
- The proposal for component K is uniform in the disc, $q(x\mid K)\propto 1/\text{area}$. The target is $p(x\mid K,\text{disc})\propto$ `bg_cell_probs[cell(x)]`, which is replaced by a data histogram at line 1098.
- `iw_scenario` includes only the component-weight and magnitude ratios. The ratio $p(x\mid K)/q(x\mid K)$ is missing, which biases L4 and L5 weights by up to the background share (`bg_uniform_eps`).
- Impact: medium. Flag to the L1 auditor.

**F17 — "Park–Ang" truth model.**
- Published: $DI=\delta_m/\delta_u+\beta\int dE_h/(\delta_u P_y)$, with β ≈ 0.05–0.20 (Hatzigeorgiou #L108-L110).
- Code: $0.35(\mathrm{IDR}/0.06-0.08)^++0.018\min(E_r,10)$, *added* per event. Park–Ang's first term is the maximum deformation over the history, not a sum over events.
- This "truth" drives the G29 coverage gate and the benchmark.
- Impact: medium.

**F18 — fragility expected loss.**
- Same structure as Giordano eq 4–5 (#L107-L111). Enforcing monotonicity with a running minimum is fine.
- Impact: low.

**F19 — LLM configurator.**
- The LLM output is used as a prior and is uncalibrated. Silently falling back to (0.25, 0.15) when keys are missing hides failures.
- Impact: low.

**F20 — `spatial_env` residuals.**
- ε is drawn i.i.d. across sites (`size=mu.shape`), with no between-event term. The tail of $L=\sum_k PGA_k$ is underestimated (Bonstrom #L19).
- Impact: medium for portfolio CVaR from this environment.

**F21 — continuous-environment physics.**
- Coefficients match Sadigh 1997 rock PGA as I recall it: (−0.624, 1.0, −2.1, 1.29649, 0.25) for M ≤ 6.5 and (−1.274, 1.1, −2.1, −0.48451, 0.524) above, with σ = 1.39 − 0.14M floored at 0.38 [not in library].
- `leaf_params` is defined twice (identical; harmless).
- Impact: low.

**F22 — sequential IS in the tree environments.**
- Correct, provided `action_fn` returns the probability of the action actually sampled; this is the caller's responsibility.
- Flooring `q_prob` at 1e-12 can only matter if a zero-probability action is sampled.
- Impact: low.

**F23 — Fissler–Ziegel self-score.**
- `fz_exact` scores $(v,c)$ against the same $F_W$ it was derived from. This is the expected score under the forecast's own distribution, not a score against outcomes, so it cannot rank models (I3).
- Impact: low (diagnostic only).

---

### Assumptions (hidden or unstated)

1. θ is fixed within a window and marks are i.i.d. and independent of N (F4, F7). Asset damage does not change between events in a window.
2. Losses are bounded on [0, 1] (the grid assumes $W\le1$). A closed asset's collapse loss is 0.42. The non-structural loss uses its own collapse mixture.
3. The belief knows T1 exactly. SHM and visual likelihoods have no model error and no environmental confounders (F11).
4. Inspections are instantaneous: the follow-up action takes effect before any event in the window.
5. Action effects are deterministic (repair → 0.25D; retrofit → η ≥ 0.38, α_pv ≥ 0.02, D = 0.02) with no uncertainty in the retrofit's effectiveness.
6. Expected-loss and CVaR units are mixed directly with direct costs. Costs are not discounted and time scales are not reconciled (F8).
7. Sites in the portfolio are independent apart from the budget (F6). There is no portfolio-level risk measure.
8. Belief aging adds Gaussian noise that the true state does not have (`transition_action_and_aging` vs `step_physical`). This is a deliberate but unstated mismatch.
9. Particles above 64 are reduced to 5 stratified, equal-weight representatives (midpoint rule on the quantiles of `eta_eff*mu_coll`). This loses within-stratum tail mass (Jensen). It is inactive at the default N = 48.
10. Self-normalised IS weights in L5 carry no ESS or variance control, so the O(1/N) bias of the self-normalised plug-in is ignored (F9).

### Tests

- **G28 bit-identity under node permutation / extra `copy()` — tautological.** In `compute_inspection_voi`, `resample=False`, so the per-node keyed RNG is never consumed. The gate only checks that sorting before summation removes floating-point order effects. The "value-keyed CRN" machinery is dead code on this path.
- **G28 martingale < 1e-3 — closure check, not a correctness check.** $\sum_k q_k E[\theta\mid o_k]=E[\theta]$ holds for *any* likelihood used consistently in both the node weights and the update. It tests quadrature closure, not whether the likelihood matches the environment's generating model.
- **G28 zero true-state leak — genuinely independent and useful.** It does not catch the T1 leak through `SeismicAssetPOMDP.__init__` (L477). The check $0.8f<f_{obs}<1.2f$ with σ = 2% is vacuous (10σ).
- **G29 90% CI coverage in [0.80, 0.96] over 80 episodes — the most independent check.** The truth evolves from MDOF EDPs while the belief uses the proxy. But the proxy was fitted to the same MDOF code, and F17 affects the "truth".
- **G29 CRPS / diversity — relative only.** Both are measured against a hand-written "legacy" filter (a strawman), not absolute targets.
- **G29 decision non-inferiority — partly tautological.** Both policies are graded with `evaluate_belief_risk` on the same `crisis_cache` and the same fidelity-0 L3 the planner uses (in-sample, no model error). Inspection choices are mapped to `noop`, ignoring follow-ups. Tolerances of +0.02 on cost and violation are 11% of the cap. There is no comparison with a known optimum, which the design note's M7 requires ("validated against the known optimum").
- **Missing independent tests:**
  - (a) `compound_poisson_window_cvar` against brute-force simulation of N ~ Poisson/NB and the maximum of marks;
  - (b) the knapsack DP against exhaustive enumeration on small instances;
  - (c) the IS mean of `continuous_env.rollout_with_proposal` against `exceedance_prob` quadrature (would expose F10);
  - (d) the L5 CVaR against an L4 MFIS estimate on the same θ (would expose F2/F3);
  - (e) checking whether planner actions satisfy the CVaR cap (would expose F1).
