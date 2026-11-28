# EQ-JEPA roadmap, re-based on what is measured

*Results, scripts and figures: [`results/l0_l3/roadmap_v2/`](../../results/l0_l3/roadmap_v2/). Slides: [`EQ-JEPA_roadmap_results.pptx`](EQ-JEPA_roadmap_results.pptx).*

**3 November 2026.** The progress note *eq-jepa-progress-implementation.md* set out three phases
and seven engineering items. This report audits those seven against the project's saved evidence,
corrects three statements the artifacts do not support, and reports the four items that were
genuinely open, now implemented and gated.

The headline is that the largest item on the list — off-period hazard consistency — turned out to
be a defect in how the generator transmits an event's intensity to periods other than the anchor,
not a shortcoming of single-period conditioning. Fixing it brings all four evaluation periods
inside the ±10% gate from one generator, at 2.8% worst deviation against the published 10.3%.

---

## 1. Audit of the seven planned items

![Audit of the seven plan items](../../results/l0_l3/roadmap_v2/figures/fig_roadmap_audit.png)

Full table with the artifact that settles each verdict: [roadmap_audit.csv](../../results/l0_l3/roadmap_v2/data/roadmap_audit.csv).

| item | the plan's target | verdict | what the evidence says |
|---|---|---|---|
| P1.1 L2 absolute σ | eliminate the +18.5% / +25.1% "artificial inflation" in portfolio CVaR | **misstated** | Those numbers are arm D of `level_e_cvar.csv`: the lift from adopting the *measured* absolute σ (0.76–0.86, 54 real events) in place of the synthetic layer's. Not an artefact to remove. The real-record L2 layer already carries BSSA14's own σ. |
| P1.2 off-period hazard (G17) | remove the +24% / +19% short-period overprediction | **open — now closed** | §2 |
| P2.1 event-level latent | posterior magnitude sd ≤ 0.239 | **already closed** | Met on 30 Oct: 0.423 → 0.158, PIT *p* = 0.50 — and met *without* the learned level, which lost to exact GLS conditioning by 0.592 nats/record. |
| P2.2 spatial correlation | capture the 9.1% portfolio CVaR penalty | **open — now closed, with a defect found** | §5 |
| P3.1 band-factored encoder | keep selectivity 1.00, σ ≤ 0.2903 | **open (integration only)** | §6 |
| P3.2 additive-elastic head | keep slope 1.000047 | **open (integration only)** | §6 |
| P3.3 SIGReg | effective rank ≥ 4.0 of 16 | **already closed, and bounded** | Rank 4.03 achieved, but the whole factorial spans 1.1 points of the 57-point gap to the latent-rate oracle, and the result is synthetic — there is no real-catalog instance to standardise it into. |

Two of the seven were finished work, one had its target written backwards, and four were open.

---

## 2. Off-period hazard consistency: the mechanism is in the generator, not the conditioning period

The published generator scales each selected record so that its anchor intensity equals the event's
sampled anchor level. That transmits the event's anchor residual **rigidly** to every period: the
realised dispersion of ln Sa(T) away from the anchor is σ(T\*) rather than ρ(T,T\*)·σ(T) for the mean
shift plus σ(T)·√(1−ρ²) for the conditional spread. Because tail hazard is exponential in
dispersion, over-transmitting the anchor residual inflates the off-period hazard. That is the whole
of the measured +24% / +19%.

The repair is to take the **level** at each period from the event's own BSSA14 conditional mean
given its (M, R, ε), and let the record supply only the **standardised residual** about that
conditional mean:

ln Sa_e(T) = [ μ(T | M_e, R_e) + ρ(T,A)·ε_e·σ(T) ]  +  [ σ(T)·√(1−ρ²) · u_r(T) ]

with the first bracket the level, from the GMM, and the second the shape, from the record.

Ratios to the official NSHM 2023 curve, median over the five hazard levels
([hazard_consistency_repair.csv](../../results/l0_l3/roadmap_v2/data/hazard_consistency_repair.csv); per-level curves in [hazard_consistency_curves.csv](../../results/l0_l3/roadmap_v2/data/hazard_consistency_curves.csv)):

| configuration | 0.3 s | 0.5 s | 1.0 s | 2.0 s | worst deviation |
|---|---|---|---|---|---|
| single-period Sa(1.0 s), ratio-shape — the published generator | 1.129 | 1.227 | 0.991 | 1.002 | **22.7%** |
| AvgSa(0.2–2.0 s), ratio-shape — the published best configuration | 0.989 | 0.897 | 0.938 | 0.958 | **10.3%** |
| single-period, residual-shape | 1.106 | 1.039 | 0.990 | 0.883 | 11.7% |
| AvgSa, residual-shape, raw residuals | 0.965 | 0.909 | 1.009 | 0.981 | 9.1% |
| **AvgSa, residual-shape, variance-renormalised** | **1.011** | **1.024** | **0.972** | **0.975** | **2.8%** |
| analytic calibration floor, single global *c* = 2.2398 | 1.010 | 1.032 | 0.995 | 0.975 | 3.2% |
| analytic calibration floor, per-period *c*(T) | 1.013 | 1.002 | 1.000 | 1.002 | 1.3% |

![Hazard consistency by configuration](../../results/l0_l3/roadmap_v2/figures/fig_hazard_consistency_repair.png)

Three things are worth separating.

**The conditioning period is not the lever it looked like.** Residual-shape with a single-period
anchor still misses at 2.0 s (11.7%); ratio-shape with an AvgSa anchor still misses at 0.5 s
(10.3%). Only the combination clears the gate everywhere. The AvgSa anchor helps because it
correlates more evenly across the band; the residual-shape formulation helps because it stops
over-transmitting the anchor residual. Both are needed.

**The generator is now at its calibration floor.** The fitted two-source hazard model reproduces
the official NSHM curve to 3.2% with one global median scale and to 1.3% with a per-period *c*(T)
([recalibration_c.json](../../results/l0_l3/roadmap_v2/data/recalibration_c.json): 2.2417 / 2.2135 / 2.2440 / 2.2661 at 0.3 / 0.5 / 1.0 / 2.0 s). The
repaired generator's 2.8% is inside the single-*c* floor, so there is no remaining conditioning
error to chase — further improvement has to come from the hazard model, not from record selection.

**Rebuild provenance.** The generator was rebuilt from the saved `gmm.py` / `psha.py` / `cs.py`
modules ([l2core.py](../../results/l0_l3/roadmap_v2/l2/l2core.py), [l2gen.py](../../results/l0_l3/roadmap_v2/l2/l2gen.py), [step3_hazard_consistency.py](../../results/l0_l3/roadmap_v2/l2/step3_hazard_consistency.py)) and reproduces the published
suites exactly — 44 / 31 / 25 / 19 eligible candidates at the five return periods, anchors
0.2166 / 0.3264 / 0.4684 / 0.7138 g — with a refitted global *c* = 2.2398 giving model-vs-NSHM
rms 2.71% and max 5.96% against the published 2.6% and 6.2%.

---

## 3. What the 94-record bank cannot supply

The residual-shape formulation makes the bank's limitation measurable in its own units: the
standardised residual *u* has unit variance by definition, so the ratio of the suite's realised
conditional sd to the GMM conditional target is exactly the fraction of dispersion the bank
delivers ([dispersion_budget.csv](../../results/l0_l3/roadmap_v2/data/dispersion_budget.csv), [step4_dispersion_budget.py](../../results/l0_l3/roadmap_v2/l2/step4_dispersion_budget.py)).

![Conditional dispersion delivered by the record bank](../../results/l0_l3/roadmap_v2/figures/fig_dispersion_budget.png)

| anchor return period | 224 yr | 475 yr | 975 yr | 2,475 yr | 4,975 yr |
|---|---|---|---|---|---|
| suite sd / GMM conditional sd, mean over four periods | 0.950 | 0.885 | 0.834 | 0.796 | **0.770** |
| distinct records in the suite of 20 | 13 | 13 | 13 | 13 | 11 |

Per period the means are 0.843 / 0.783 / 0.882 / 0.882 at 0.3 / 0.5 / 1.0 / 2.0 s, with a minimum
of 0.609. The deficit grows monotonically with hazard level because the ×6 scale-factor cap thins
the eligible bank exactly where the tail is controlled. Renormalising the *real* records to unit
residual variance — rather than adding a synthetic random field — recovers it: worst hazard
deviation falls from 9.1% to 2.8%. Gate **G22c** records the raw bank's shortfall as a FAIL and
**G22b** the repaired generator as a PASS.

---

## 4. The σ excess is mostly not explained by the mechanisms the plan names

P1.1's target is replaced by a decomposition. On the 54-event / 5,631-record ShakeMap set, crossed
event-and-station random-effects fits (lme4, REML) were run as a nested sequence, adding one named
mechanism at a time ([step5_sigma_attribution.R](../../results/l0_l3/roadmap_v2/step5_sigma_attribution.R), [sigma_attribution_models.csv](../../results/l0_l3/roadmap_v2/data/sigma_attribution_models.csv); fixed effects
in [sigma_attribution_fixed.csv](../../results/l0_l3/roadmap_v2/data/sigma_attribution_fixed.csv), rebuilt by [make_sigma_long.py](../../results/l0_l3/roadmap_v2/make_sigma_long.py)).

![Variance budget by intensity measure](../../results/l0_l3/roadmap_v2/figures/fig_sigma_attribution.png)

| intensity measure | measured σ | ergodic BSSA14 σ | attributed σ | share of the variance excess explained |
|---|---|---|---|---|
| PGA | 0.817 | 0.647 | 0.802 | **9.9%** |
| PGV | 0.748 | 0.678 | 0.729 | 28.1% |
| Sa(0.3 s) | 0.845 | 0.651 | 0.814 | 17.8% |
| Sa(1.0 s) | 0.852 | 0.694 | 0.813 | 26.6% |
| Sa(3.0 s) | 0.810 | 0.710 | 0.772 | 39.8% |

Proxy *V*<sub>S30</sub> is the largest of the four and the only one that grows with period
(0.0071 ln² at PGA to 0.0531 at 3.0 s); mixed magnitude types contribute 0.005–0.018 ln²;
unmodelled regional path contributes ≤ 0.002 ln² once the site level is in the model; the
geometric-mean-versus-RotD50 definition scatter contributes 0.003–0.009 ln² where it was measured.
Adding a free magnitude term as a diagnostic for unmodelled source scaling changes σ by less than
0.004, so the residual is not a scaling error either.

Re-running the portfolio cascade at the attributed σ ([step5c_cvar_sigma.py](../../results/l0_l3/roadmap_v2/l2/step5c_cvar_sigma.py),
[cvar_sigma_rerun.csv](../../results/l0_l3/roadmap_v2/data/cvar_sigma_rerun.csv)) moves the CVaR(0.99) lift from **1.185 to 1.152** and the CVaR(0.90) lift
from 1.251 to 1.205. Three of the eighteen-and-a-half points are attributable to the named
reconciliations; the rest is a real property of this dataset against a single ergodic GMM. Gate
**G36** records this as a FAIL against a 50% threshold, which is the honest verdict: the plan's
target of eliminating the lift is not reachable this way.

*Caveat.* The rebuilt M0 fit gives σ 2–3% below the 30 October values (0.817 against 0.836 at PGA)
on identical row counts (5,019 / 5,210 / 5,041 / 5,286 / 5,369) and identical event and station
counts. The difference is in the fitting call, not the data, and it does not affect the shares.

---

## 5. The spatial kernel was applied to the wrong component

The Level E portfolio run applies the Jayaram–Baker (2009) kernel to the **site** term φ_S2S and
draws the record term φ_SS spatially independent. JB2009 is fitted to *total* within-event
residuals, so that implementation realises only

ρ_W(h) = ρ_JB(h) · φ_S2S² / (φ_S2S² + φ_SS²)

of the intended correlation — 33–44% at these variance components. Measured directly: 0.171 at the
nearest site pair where the correct deployment gives 0.398, a factor 2.33
([portfolio_realised_correlation.csv](../../results/l0_l3/roadmap_v2/data/portfolio_realised_correlation.csv)).

![Spatial correlation arms and their effect on portfolio CVaR](../../results/l0_l3/roadmap_v2/figures/fig_portfolio_spatial.png)

Five arms, five seeds each, two portfolio footprints, all carrying the Level E measured rank-3
event covariance so that only the spatial kernel changes ([step6_portfolio_spatial.py](../../results/l0_l3/roadmap_v2/l2/step6_portfolio_spatial.py),
[step6b_seeds.py](../../results/l0_l3/roadmap_v2/l2/step6b_seeds.py), [portfolio_spatial_summary.csv](../../results/l0_l3/roadmap_v2/data/portfolio_spatial_summary.csv)):

| within-event spatial field | ρ_W, nearest pair (25 / 80 km) | CVaR(0.99) / independent, 25 km | 80 km |
|---|---|---|---|
| independent | 0.00 | 1.000 ± 0.009 | 1.000 ± 0.004 |
| JB2009 on the site term only — as implemented | 0.33 / 0.17 | 1.015 ± 0.008 | 0.997 ± 0.005 |
| JB2009 on the whole within-event field — correct | 0.75 / 0.40 | 1.022 ± 0.012 | 0.993 ± 0.003 |
| measured site-term correlation (ρ₀ = 0.486, range 96 km) | 0.45 / 0.38 | **1.059 ± 0.009** | **1.048 ± 0.006** |
| fully correlated — upper bound | 1.00 | 1.198 ± 0.009 | 1.218 ± 0.006 |

The correction more than doubles the realised correlation and still moves CVaR(0.99) by under a
point, because JB2009's range is short relative to any portfolio wider than about 40 km
([portfolio_footprint_sweep.csv](../../results/l0_l3/roadmap_v2/data/portfolio_footprint_sweep.csv): JB/independent runs 1.017 at a 10 km footprint to 0.966 at
320 km). The **measured** field, fitted to the project's own site terms, has a lower sill but a much
longer range, and it is the only arm that lands inside the Level E gate band of 1.046–1.289 while
leaving CVaR(0.90) within 1%.

So the two gates that stood NOT EVALUATED now resolve, and they resolve differently depending on
which correlation model is deployed: **E1 FAIL** with JB2009, **E1b PASS** with the measured field.
The Level E report's prediction that the penalty would land *above* 1.046 holds only for the
measured field. **E2** passes as an identity: a correlation matrix with unit diagonal cannot move a
single-site marginal, and the realised Monte Carlo spread across arms is 8.1%.

*Caveat.* The measured kernel is fitted to shrunk site BLUPs. The shrinkage depresses the sill, and
the long range may partly reflect network clustering rather than ground-motion physics; the Level E
report already flags the maximum-likelihood fit of this field as untrustworthy.

---

## 6. Both L3 repairs survive being deployed together

The band-factored encoder (C5) and the additive-elastic head (C6) were each validated on the real
94-record set against a dense encoder with a free head, in separate scripts. Deployment needs them
together, and the combination constrains the model twice — the encoder restricts what the latent
may carry, the head restricts how it may enter. All four cells of the 2 × 2 were run on identical
data, folds, optimiser and epoch-budget sweep ([step7_l3_production.py](../../results/l0_l3/roadmap_v2/step7_l3_production.py),
[l3_production_gates.csv](../../results/l0_l3/roadmap_v2/data/l3_production_gates.csv), [l3_production_budget_sweep.csv](../../results/l0_l3/roadmap_v2/data/l3_production_budget_sweep.csv)).

![Elastic-limit law and band-to-coordinate response](../../results/l0_l3/roadmap_v2/figures/fig_l3_production.png)

| model | held-out σ(ln IDR) | selectivity | elastic slope at Sa = 0.001 g | C5 | C6 | sufficiency |
|---|---|---|---|---|---|---|
| dense encoder + free head | **0.2834** (450 ep) | 0.367 | 1.5953 | FAIL | FAIL | PASS |
| band-factored encoder only | 0.2881 (450 ep) | **1.000** | 1.0997 | PASS | FAIL | PASS |
| additive-elastic head only | 0.2969 (300 ep) | 0.404 | **1.000087** | FAIL | PASS | PASS |
| **band-factored + additive-elastic, integrated** | 0.3014 (300 ep) | **1.000** | **1.000169** | **PASS** | **PASS** | **PASS** |

The integration costs +0.018 in σ(ln IDR) against the unconstrained baseline and stays well inside
the 0.3420 scalar-Sa sufficiency bound. One incidental finding: the band-factored encoder alone
pulls the elastic slope from 1.595 to 1.100 without being asked to — restricting the latent to read
one period band per coordinate removes most of the spurious power-law curvature, though not enough
to clear C6 on its own.

---

## 7. Ledger

![Gate ledger after this session](../../results/l0_l3/roadmap_v2/figures/fig_gates_v3.png)

Twelve gates registered, taking the ledger to **80 gates: 58 PASS, 22 FAIL** ([gates_all.csv](../../results/l0_l3/roadmap_v2/data/gates_all.csv),
version 3). Four of the twelve are FAILs, and each is informative rather than fatal: G22c bounds
what a 94-record bank can supply, G36 refutes the σ-reconciliation premise, E1 shows JB2009 is too
short-ranged to matter at realistic footprints, E1c records the kernel-placement defect now fixed.

---

## 8. Re-prioritised next steps

Ordered by measured error magnitude, as the original note asked, but against the numbers now in
hand rather than the ones it assumed.

1. **The hazard model is the binding constraint on L2 now, not the generator.** The repaired
generator sits at 2.8% against a calibration floor of 1.3–3.2%. Further gain needs a less
statistical source model — more than two sources, several GMMs averaged, basin terms — not more
work on record selection. The per-period *c*(T) in [recalibration_c.json](../../results/l0_l3/roadmap_v2/data/recalibration_c.json) is a stopgap that hides
the departure rather than modelling it.
2. **Grow the record bank before trusting the tail.** The bank supplies 77% of the required
conditional dispersion at the 4,975-year anchor, from 11 distinct records. This is the single
largest quantified deficiency in the real chain, and no reweighting fixes it.
3. **Find where the σ excess actually lives.** Four named mechanisms explain 10–40%. The remaining
60–90% sits in τ (0.48 measured against BSSA14's 0.35 at PGA) as much as in φ, and a free magnitude
term does not absorb it. Candidates not yet tested: station class and housing (ShakeMap carries
many non-free-field instruments), event-specific source complexity, and the ergodic bias of −0.58
to 0.00 that varies systematically with period.
4. **Decide which spatial correlation model the portfolio layer deploys.** JB2009 and the measured
field give different gate verdicts (E1 FAIL, E1b PASS). Resolving this needs the measured field
re-estimated without BLUP shrinkage, a tractable fit on data already in hand.
5. **Resolve the event-latent dimension from above.** Still the cheapest decisive experiment in the
hierarchy thread: five intensity measures can only probe five directions, and every rank increment
to five was significant.

---

### Grades

[T] theorem or exact identity · [M-real] measured against real data or an official product ·
[M-synth] synthetic

| claim | grade |
|---|---|
| residual-shape conditioning, worst deviation 2.8% over four periods | [M-real], official NSHM 2023 |
| calibration floor 3.2% global *c*, 1.3% per-period *c*(T) | [M-real], analytic quadrature |
| bank supplies 0.950 → 0.770 of the conditional dispersion | [M-real], 94 gated records |
| σ excess 9.9–39.8% explained; CVaR lift 1.185 → 1.152 | [M-real], 5,631 records, 54 events |
| spatial kernel realises φ_S2S²/φ_W² of the intended correlation | [T], verified at 0.171 vs 0.398 |
| portfolio CVaR ratios, five seeds per cell | [M-synth], 600k events per run |
| integrated L3: selectivity 1.000, slope 1.000169, σ 0.3014 | [M-real], 490 NLTHA runs, 94 records |
