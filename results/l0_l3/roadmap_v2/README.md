# Roadmap v2 — re-basing the cascade roadmap on what is measured

Audits the seven engineering items of the November progress note against the project's saved
evidence, then implements the four that were genuinely open. Narrative, with every measured
value and its caveats: [`docs/l0_l3/EQ-JEPA_roadmap_v2.md`](../../../docs/l0_l3/EQ-JEPA_roadmap_v2.md)
(PDF: [`roadmap_v2.pdf`](roadmap_v2.pdf)); slides:
[`docs/l0_l3/EQ-JEPA_roadmap_results.pptx`](../../../docs/l0_l3/EQ-JEPA_roadmap_results.pptx).

**Three statements in the progress note are not supported by the artifacts** and are corrected
here: P1.1 read the +18.5% / +25.1% portfolio-CVaR figures as an inflation to remove when they
are the lift from adopting the *measured* absolute sigma in the first place; P2.1 (the event-level
latent) was already closed on 30 October, and was met without the learned level; P3.3 (SIGReg) was
already closed and is worth 1.1 points of the 57-point gap to the latent-rate oracle, on synthetic
data. Do not re-run those three as open work.

## Headline results

| | measured |
|---|---|
| Off-period hazard consistency (G17 / G22) | worst deviation over 0.3 / 0.5 / 1.0 / 2.0 s: **22.7%** published single-period, **10.3%** published AvgSa best, **2.8%** repaired — inside the hazard model's own calibration floor (3.2% global *c*, 1.3% per-period *c*(T)) |
| What the 94-record bank supplies | suite sd / GMM conditional sd falls monotonically **0.950 → 0.770** from the 224- to the 4,975-year anchor, from 11 distinct records |
| Sigma attribution | proxy V_S30 + mixed magnitude types + regional path + geometric-mean-vs-RotD50 explain **9.9% (PGA) to 39.8% (Sa 3.0 s)** of the variance excess over ergodic BSSA14; the CVaR(0.99) lift falls only 1.185 → 1.152 |
| Spatial kernel | applied to the site term alone it realises **0.171** of the within-event correlation at the nearest pair where the correct deployment gives **0.398** — exactly the phi_S2S^2 / phi_W^2 factor |
| L3 integration | band-factored encoder + additive-elastic head in ONE model: selectivity **1.000**, elastic slope **1.000169**, held-out sigma(ln IDR) **0.3014** — C5, C6 and the 0.3420 scalar-Sa bound all PASS |

## The generator change, in one line

The published L2 generator scales a record so its anchor equals the event's sampled anchor level,
which transmits the anchor residual **rigidly** to every period. The repair takes the level at each
period from the event's own BSSA14 conditional mean given (M, R, eps) and lets the record supply
only the standardised residual about it:

    ln Sa_e(T) = mu(T | M_e, R_e) + rho(T,A) eps_e sigma(T)  +  sigma(T) sqrt(1 - rho^2) u_r(T)

`l2/l2gen.py` implements both formulations (`generate` = ratio-shape, `generate_residual` =
residual-shape) so the comparison is paired on identical suites and events.

## Layout and how to re-run

Everything runs from this directory. Scripts that read the L2 working set run from `l2/`:

| step | command | writes |
|---|---|---|
| hazard-consistency matrix | `cd l2 && python step3_hazard_consistency.py` | `hazard_consistency_repair.csv`, `hazard_consistency_curves.csv`, `recalibration_c.json` |
| dispersion budget | `cd l2 && python step4_dispersion_budget.py` | `dispersion_budget.csv`, `dispersion_marginal.csv` |
| sigma attribution | `python make_sigma_long.py && Rscript step5_sigma_attribution.R && Rscript step5b.R` | `sigma_attribution_models*.csv`, `sigma_attribution_fixed*.csv` |
| CVaR at the attributed sigma | `cd l2 && python step5c_cvar_sigma.py` | `cvar_sigma_rerun.csv` |
| spatial portfolio | `cd l2 && python step6_portfolio_spatial.py && python step6b_seeds.py` | `portfolio_*.csv` |
| L3 integration | `python step7_l3_production.py` | `l3_production_gates.csv`, `l3_production_budget_sweep.csv` |

`l2/` also carries the inherited modules the steps import (`gmm.py`, `psha.py`, `cs.py`,
`generator.py`, `risk.py`, `spectrum_engine.py`) and the inputs they read — the 94 gated RotD50
record spectra, the fitted hazard model and official NSHM curve, the official disaggregation, the
54-event / 5,631-record ShakeMap set, the measured variance components and site correlation, and
the 490 real-record NLTHA runs. The raw waveforms (`records.npz`, 24 MB) are **not** checked in;
they are refetched by the earlier `l2_fetch_records.py` and only `spectra.npz` is needed here.

Environments: `gm-l2` (openquake-hazardlib 3.25.1, scipy) for everything under `l2/`; `eq-jepa`
(torch 2.14) for `step7_l3_production.py`; R with `lme4` for the two `.R` scripts.

## Gate outcomes

Twelve gates registered in [`data/gates_all.csv`](data/gates_all.csv) (version 3, 80 gates,
58 PASS / 22 FAIL). Eight PASS — G17b, G22b, G22d, E1b, E2, C5d, C6d, C7 — and four FAIL, each of
which bounds something rather than breaking it:

- **G22c** the raw 94-record bank delivers 0.61-1.00 of the GMM conditional dispersion, below the 0.90 threshold.
- **G36** the named sigma reconciliations explain under half the variance excess.
- **E1** with JB2009 correctly deployed the portfolio CVaR(0.99) penalty is 1.022 (25 km footprint) and 0.993 (80 km), below the 1.046-1.289 band.
- **E1c** records the kernel-placement defect, now fixed.

**E1 and E1b disagree by design**: the verdict depends on whether the portfolio layer deploys
JB2009 or the project's own measured site-term field (rho0 = 0.486, range 96 km). The measured
field is fitted to shrunk site BLUPs, so both its low sill and its long range are suspect;
re-estimating it without shrinkage is the open task.

## Caveats carried forward

1. The rebuilt mixed-model sigma sits 2-3% below the 30 October values (0.817 against 0.836 at PGA)
   on identical row, event and station counts. The difference is in the fitting call, not the data,
   and it does not affect the attribution shares — but the two sets of tau/phi numbers should not be
   quoted side by side.
2. The L2 generator rebuild is not bit-exact: `hazard_curve_comparison.csv`'s saved `afe_model`
   column cannot be reproduced from `hazard_model_fit.json` alone. The global median scale is
   refitted here against the official `afe_nshm` column instead, which reproduces the published fit
   quality (2.71% rms / 5.96% max against 2.6% / 6.2%) and the published suites exactly.
3. Per-period *c*(T) is a stopgap that hides the hazard model's departure from NSHM rather than
   modelling it.
