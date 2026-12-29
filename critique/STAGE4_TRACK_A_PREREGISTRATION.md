# Stage 4, Track A: catalogue-only pre-registration (residual-target JEPA nested in ETAS)

**Status: PRE-REGISTERED (`Push A_A`, 29 Dec 2026) — agreed by Kurt, Sreenath, and Filippo; committed and
pushed prior to any full Stage 4 Track A run. Development decisions in Steps A1-A3 lock at `Push B_A` before
Steps A4-A5 run once.**
Drafted 28 Dec 2026 (Kurt, with Claude); finalized & signed off 29 Dec 2026. Follows `AGENTS.md` section 0.
Track B (GNSS and waveforms) gets its own document.

## 1. Questions and claims

| Claim | Question | Primary comparison |
|---|---|---|
| A1 (JEPA objective) | Does JEPA pretraining help, beyond supervised pretraining on the same simulations? | `a_jepa_arm_i - a0_sim_ft` |
| A2 (framework) | Does the ETAS-nested model beat full-strength ETAS without inventing signal? | `a_jepa_arm_i - B1_ml(Y)` and `a_jepa_arm_i - B1_fixed(Y)` |
| A3 (hierarchy) | Do several scales beat the best single scale? | `a_jepa_multi - a_jepa_single` |

The three claims are judged separately. A failure of one does not decide the others.

Background that motivates the design (hypotheses, not established causes): in Stage 3, `(a_ssl) - (a_0)` was
about 0 on all real data; the three latent scales added about 0 on 2016-2018 (seed 0); and `B1_ml` sat on its
branching cap (n = 0.985, alpha about 0.33) in every fold, as did `B0_ml`.

## 2. Data roles

| Data | Role | Rule |
|---|---|---|
| Simulations, seeds 2026-2033 | Development | Any use |
| California 1992-1997 (train 1981-1991) | Development, active (Landers M7.3, Cape Mendocino M7.2, Northridge M6.7) | Any use |
| California 2016-2018 | Development, quiet (largest event M5.6) | Models train on 1984-2009 only. 2010-2015 enters as event history, never as training labels or scores |
| California 1998-2009, four 3-year folds | Step A4 retrospective test | Not opened in Steps A1-A3. Scored once after Push B_A |
| California 2010-2015 | Reserved for Track B | Not scored and not used as labels in Track A. ETAS convergence checks use 1984-2009, not 1984-2015 |
| External simulator, seeds 10000-10023 (positive), 11000-11009 (negative), 12000-12009 (drift) | Step A5 confirmation | Not generated before Push B_A. Scored once |
| California 2019-2024, 2024-04 to 2026-03; Italy 2018-2025 | Retired | Blocked in Track A |
| Anything after 2026-04-07 | Future blind test | Never fetched. Fetchers clamp at t < 2026-04-01 |

Disclosure: the 1998-2009 folds are not untouched. Stage 3 scored them with 8 seeds, and they were re-analysed
on 28 Dec 2026. The choice of 7 days as the primary horizon was informed by those results. Real-data results
from Track A are therefore *retrospective validation*, never *blind* or *confirmed*.

## 3. Step A1: baseline gates (applied to `B0_ml`, M >= 2.8, and `B1_ml`, M >= 2.0)

Fits for the gates use 1981-1991 and 1984-2009.

**Gate 1, convergence.** At least 4 starting points; all converge; projected gradient infinity-norm <= 1e-4;
fitted parameters agree across starts (alpha within 0.02, n within 0.01); no parameter on a box bound; the
branching cap (n_max = 0.99) does not bind (n_hat < 0.985). Fitted values of alpha, c, p, n are reported and
are not themselves pass criteria.

**Gate 2, prediction.** On both development splits, 7-day information gain of the fitted model is at least that
of the fixed-parameter model (alpha = 0.80, c = 0.0035 d, p = 1.18): point estimate of
`IG(B_ml) - IG(B_fixed)` >= 0. In addition, on 1992-1997, summed log-likelihood over the 30 days after each
M >= 6.5 event (evaluated on non-overlapping mainshock-anchored 1-day windows starting 1e-3 d after each
M >= 6.5 rupture) is at least that of the fixed-parameter model. This is a development gate, not a claim.

**Diagnostic A1.0.** Fit the uncorrected model to 5 simulated ETAS catalogues censored by the short-term
incompleteness relation. If it does not reproduce alpha_hat < 0.5 with n at the cap in at least 4 of 5,
short-term incompleteness is not a sufficient cause, and this is recorded; candidates 1A and 1B are still
both run.

**Candidates, in order. The first that passes both gates is the backbone.**
- **1A.** Float64 multi-start optimisation, plus short-term incompleteness: Mc(t) = M - 4.5 - 0.75 log10(t),
  t in days, floor 2.0, due to all prior M > 5.0 earthquakes (checked against Werner et al. 2011, p. 25,
  eqs 18-20, who reuse the Helmstetter et al. 2006 relation). Events below Mc(t) leave the event sum and the
  compensator is restricted to m >= Mc(t). Forecasts are of *detected* events, with Mc(t) computed from events
  before the issue time only and weighted across the forecast window by the pre-issue Omori intensity profile.
- **1B.** 1A plus fitted rupture-scale parameters (d0, fd) of the isotropic spatial kernel.
- **1C, if neither passes.** The fixed-parameter model is the backbone. The failure of maximum likelihood is
  reported as a finding. The project does not halt.

Constants of the incompleteness correction, pi_min = 0.02 and kappa_max = 25: these are this plan's own
choices, not taken from the literature. They are fixed here; a sensitivity run uses (0.05, 10).

Short catalogues: `B1_ml(Y)` is fitted on the last Y years only and may fail Gate 1 at small Y. It is used as
fitted and flagged. This is why Claim A2 also requires beating `B1_fixed(Y)`.

## 4. Steps A2-A3: model, regulariser, scale nomination (development data only)

- Self-supervised targets are residuals from the backbone forecast, for context and target blocks alike.
- One regulariser for every fine-tuned arm: lr_head 3e-3, lr_enc 3e-4, readout penalty
  0.06 * out_l2 + 0.025 * w_l2, proximal encoder anchor weight 0.05, and out-of-fold scalar damping with
  gamma in {0, 0.25, 0.5, 0.75, 1}. **Damping opens only if the best gamma > 0 beats gamma = 0 by more than
  1 standard error**; otherwise gamma = 0 and the model equals the backbone.
- Scale nomination: `a_jepa_single` is the best single scale at 7 days on development data. `a_jepa_multi` adds
  a scale only if it gains >= +0.002 nats/event at 7 days with >= 6 of 8 seeds positive, loses no more than
  0.003 at 1 day, and is >= 0 on the positive development simulations. Nomination does not decide the name;
  Claim A3 does.
- Anything changed during Steps A1-A3 is logged and frozen at Push B_A.

## 5. Steps A4-A5: arms (run unchanged after Push B_A, each scored once)

Y is the number of most recent real-catalogue years visible to every primary model. No event before T_eval - Y
is seen by any primary arm (the Y = 4 full-history JEPA attribution control pretrains on pre-T_eval history
for mechanism attribution only, then fine-tunes on the Y = 4 years). Simulations for pretraining are drawn
from `B1_ml(Y)` with added non-ETAS structure.

| Arm | Pretraining | Fine-tuning |
|---|---|---|
| `B1_ml(Y)`, `B1_fixed(Y)`, `B0_ml(Y)` | none | ETAS fit on the Y years |
| `a_jepa_arm_i(Y)` | JEPA on simulations + daily-stride real windows from the Y years | end to end on the Y years |
| `a0_sim_ft(Y)` | supervised likelihood on the same simulations | identical |
| `a0_real_ft(Y)` | none | identical |
| `a_jepa_single(Y)` / `a_jepa_multi(Y)` | as arm (i), with the nominated scale sets | identical |
| Attribution, Y = 4 only: real-only JEPA, simulation-only JEPA, full-history JEPA (mechanism only) | as named | identical |

- **A4:** four folds 1998-2009, 8 seeds, Y in {2, 4, 8, 16}. Scale contrast at Y in {2, 4, 8}.
- **A5:** 24 positive catalogues, Y in {2, 4, 8}, 3 seeds each; 10 negative and 10 drift catalogues,
  **also at Y in {2, 4, 8}**, 3 seeds each.

## 6. Endpoint and statistics

- Information gain per event (Poisson, 20 x 22 cells x 4 magnitude bins) against the historical-rate reference.
- **Primary: 7 days, events pooled over Y in {2, 4, 8}, evaluated on contiguous non-overlapping 7-day windows
  (7-day stride, covering 100% of each evaluation period).** 1 day (7-day stride) and Y = 16 are secondary.
- 95% percentile intervals, 10,000 replicates. Test windows are resampled in blocks of 4 **jointly across Y and
  arms** (the same windows are drawn for every Y), and seeds are resampled. In A5 the catalogues are resampled
  as the outer level.
- Indicative precision only (from Stage 3 models, which differ from these arms): on the four folds the standard
  error of the paired neural contrast at 7 days was 0.0086, so the smallest effect detectable with 80% power is
  about 0.024 nats/event.

## 7. Decision rules, including what counts as "no"

| Claim | Confirmed in simulation (A5) if | Retrospective label (A4) |
|---|---|---|
| A1 | interval of `a_jepa_arm_i - a0_sim_ft` lies above 0 | above 0: "consistent in California"; includes 0: "not resolved"; below 0: "worse" |
| A2 | on positives, intervals against `B1_ml(Y)` and against `B1_fixed(Y)` both lie above 0; **and** on negative and on drift catalogues the whole interval of `a_jepa_arm_i - backbone` lies inside [-0.005, +0.005] | same three labels, against both baselines |
| A3 | interval of `a_jepa_multi - a_jepa_single` lies above 0, **and** the same contrast has a point estimate >= 0 in A4 | reported |

"No" for any claim: its interval includes 0 or lies below 0. A claim that is not confirmed is reported as such.

Naming follows the evidence (Rule 9):

| Outcome | Name used everywhere |
|---|---|
| A1 and A3 confirmed | ETAS-nested H-JEPA |
| A1 confirmed, A3 not | ETAS-JEPA |
| A2 confirmed, A1 not | ETAS-nested neural readout; "self-supervision gave no measurable benefit" |
| none | negative result, reported |

Permitted wording: "confirmed in simulation" (A5) and "retrospective validation" (A4). Not permitted for any
real-data result in Track A: "blind", "confirmed", "prospective".

## 8. Order of commits

1. **Push A_A:** this document, agreed by all three authors, before any full run.
2. Steps A1-A3 on development data.
3. **Push B_A:** locks the backbone candidate, scale sets, all constants, git blob hashes of code and config,
   and the hash and interface of the external simulator. Nothing is changed after this.
4. Steps A4 and A5, each run once. A rerun is allowed only for a crash and is logged with its reason.

## 9. External confirmation simulator

- Written by someone who has not seen Stage 4 development results and does not write model code.
- **The source stays outside this repository until A5 has finished.** Push B_A contains only the SHA-256 of the
  source archive and the interface:
  `simulate --mode {positive,negative_etas,completeness_drift} --seed INT --out PATH`,
  writing `id,time,lat,lon,depth,mag,magtype` for M >= 2.0 in the California box, at least 12 years per
  catalogue, short-term incompleteness applied; the last 4 years are the test period.
- `positive` contains structure that ETAS cannot represent, with its size fixed by the author without model
  results. `negative_etas` is ETAS plus incompleteness only. `completeness_drift` changes detection of
  M 2.0-2.8 with no change at M >= 2.8.
- No model is scored on any output before Push B_A. Only event count, b-value and largest magnitude may be
  shared for a sanity check. After A5 the source is committed and its hash verified.
- The paper states that a simulation result shows the model finds planted structure of this kind; it does not
  show that such structure exists in California.

## 10. Independent checks (Rule 5)

- Before Push B_A: a session or person that did not write the code checks the incompleteness likelihood, the
  Mc(t) relation and the spatial kernel against the primary papers.
- After A5: someone other than the person who ran it recomputes every interval from the raw per-window outputs.

## 11. Provenance and reporting

- `.gitattributes` enforces LF; hashes are git blob hashes, not working-tree bytes.
- Guards refuse to open 2010-2015 scores, post-2018 data, and anything at or after 2026-04-01.
- Every run, including failures and reruns, is logged in `audit/EXPLORATION.md` with its verdict.
- At the end, Track A models are frozen with hashes so that seismicity after 2026-04-07 can test them later.

## 12. Open items to settle before sign-off

1. Equation numbers in Helmstetter et al. 2006 for Mc(t) and for d(m), and the Hainzl, Christophersen and
   Enescu 2008 citation for rupture-extension bias: **checked against primary text (`arXiv:0910.4981` PDF
   + `audit/AUDIT_REPORT.md`):**
   - `Mc(t) = M - 4.5 - 0.75 log10(t)` (floor `2.0`, `t` in days): **Eqs. (18)-(19), p. 25** of Werner,
     Helmstetter, Jackson & Kagan (2011, *BSSA* 101(4), 1630-1648, `arXiv:0910.4981`), reusing **Eq. (15)**
     of Helmstetter, Kagan & Jackson (2006, *BSSA* 96(1), 90-106, `doi:10.1785/0120050067`); undetected
     aftershock productivity imputation is **Eq. (20), p. 25** of Werner et al. (2011).
   - `d(m) = 0.5 + f_d * 0.01 * 10^(0.5 m)` km: **Eq. (21), p. 26** of Werner et al. (2011), reusing
     **Eq. (19)** of Helmstetter, Kagan & Jackson (2006).
   - Downward bias on fitted `alpha` under purely isotropic point-source aftershock kernels: verified on
     **p. 29 & p. 41** of Werner et al. (2011), citing **Hainzl, Christophersen & Enescu (2008), *BSSA*
     98(4), 2066-2072, `doi:10.1785/0120070256`** ("Impact of earthquake rupture extensions on parameter
     estimations of point-process models"); Werner et al. (2011) Supplement 5, Table 5, p. 58 also report
     `alpha = 0.33, f_d = 0.006` on 1981-2009 California `m >= 2.0` targets (`Model 4`).
2. Name the author of the external simulator: **Settled (29 Dec 2026)** — an **independent fresh agent
   session** with zero access to Stage 4 development outputs or model source code; the simulator source archive
   remains outside this repository until Step A5 completes, with only its SHA-256 and CLI contract committed at
   `Push B_A` (§9).
3. Agree the Gate 1 tolerances and the +-0.005 equivalence band: **Agreed (29 Dec 2026)** — Gate 1 tolerances
   (`>= 4` starts, `||grad_proj||_inf <= 1e-4`, `Delta_alpha <= 0.02`, `Delta_n <= 0.01`, no box bound hit,
   `n_max = 0.99` non-binding `n_hat < 0.985`) and the `[-0.005, +0.005]` whole-CI equivalence band on negative
   and completeness-drift catalogues across `Y in {2, 4, 8}` are fixed as written in §§3 & 7.
4. Whether a rate-dependent incompleteness model is run as a sensitivity analysis (only if its equations are
   verified): **Settled (29 Dec 2026)** — omitted from Track A (only primary HKJ06/Werner et al. 2011 dynamic
   STAI Eqs. 18-20 with `(0.02, 25)` and sensitivity `(0.05, 10)` is run).

## 13. Sign-off

| Author | Agreed (date) |
|---|---|
| Kurt Soncco Sinchi | 2026-12-29 |
| Sreenath | 2026-12-29 |
| Filippo | 2026-12-29 |
