# Plan: ETAS-constrained JEPA, and amendments to Gate C before its one look

**Status: DRAFT for agreement by Sreenath, Kurt and Filippo.** Nothing in this plan is run until all three
agree and the agreed version is committed; that commit is the pre-registration. It follows `AGENTS.md` §0 and
would amend `docs/agentic_psha/PREREGISTRATION_BLIND_GATE_C.md`. Drafted 19 Dec 2026 (Sreenath, with Claude Opus 5.5).

## 1. The idea

Use a full-strength ETAS as the physics backbone, and let JEPA add only what ETAS cannot use: information that
is not in the M ≥ 2.8 catalogue (here, the M 2.0–2.8 earthquakes). The latent enters only through bounded,
zero-initialised multipliers on the ETAS background and productivity, so the model starts as ETAS and can only
depart from it where the data support it.

Why this and not "JEPA instead of ETAS": in `Literature_MD`,
- Stockman et al. 2026 (EarthquakeNPP, California) found that none of five neural point-process models beat
  ETAS, and that they were weakest in active periods after large earthquakes;
- Zlydenko et al. 2023 (FERN, Japan) matched ETAS when trained on the same catalogue, and did better only when
  given earthquakes below the completeness magnitude.

Gains come from extra information, not from the architecture. So the test must separate "small earthquakes
help" from "JEPA helps".

## 2. Why Gate C needs amending before it runs

Gate C is already this idea (`context_mag_min = 2.0`), and its blind data (California 2024-04-01 → 2026-03-30,
Italy 2018–2025) can be scored only once. As written, its comparisons cannot separate the two effects:

1. **The kernel-only model (c) gets none of the M 2.0–2.8 information.** In the Gate B/C runner the sub-threshold
   triggering mass is passed only when the latents are learned (`scripts/run_nextgen_jepa_experiments.py:241`;
   the marginal-readout (c) at line 509 passes neither it nor the cell latents). In the head, that triggering term
   is multiplied by a gate computed from the cell latent, which is zero when the latent is zero
   (`src/cvar_psha/eq_jepa/model_hjepa.py:2055–2056`). The kernel's own parents are M ≥ 2.8 only
   (`mag_min=2.8`, `max_parents=512`, runner lines 618–619). So (a) − (c) measures *the value of the small
   earthquakes plus the value of the learned latent*, not the latent alone. The Gate B gains quoted in the
   pre-registration (+0.094 at 1 day, +0.114 at 7 days) are therefore not yet evidence that JEPA adds anything
   beyond an ETAS given the same data.
2. **ETASLite is fitted and conditioned on M ≥ 2.8 only** (`ev28`, runner lines 743, 880, 1266) and, on
   `kurt/jepa-beats-etas-h9`, forecasts the first generation only (`audit/H9_REVIEW.md` §2). Endpoint 2,
   (a) − ETASLite, and the "latent gain share" are measured against a baseline with less information and no
   in-window cascade. If PR #5 is merged, `ETASLiteBaseline(grid)` becomes the complete version, which changes
   Gate C's baseline relative to its frozen pre-registration; either way this must be declared.
3. **The secondary endpoint is the per-window Wilcoxon test with one-sided p.** It is not the W-test of Rhoades
   et al. 2011, which works per earthquake (`audit/H9_REVIEW.md` §4).
4. The kernel's parent cap is 512 in Gate C (2,048 in H9); whether it binds during a large sequence should be
   checked on training years.

## 3. Proposed models

- **B0 — full-strength ETAS, M ≥ 2.8 parents and targets.** In-window cascade and declustered background (as in
  PR #5), plus α, c and p fitted by maximum likelihood and b by the Aki–Utsu estimator on the training years. New
  code: ETASLite currently fixes α, c, p and b at HKJ06 values.
- **B1 — the same ETAS with M ≥ 2.0 earthquakes as parents** (targets stay M ≥ 2.8). This is ETAS given the same
  information as (a), and it is the primary comparator.
- **(c′) — Gate C's kernel with the sub-threshold triggering term switched on**, with a learned constant gain instead
  of the latent gate, and constant latents otherwise.
- **(a) — Gate C's frozen model**, unchanged.
- *Optional, secondary, only if agreed:* **(a_sim)** — the encoder pre-trained self-supervised on ETAS simulations
  (parameters drawn around B1's fit, plus simulated swarms and time-varying background) and on the real training
  catalogue, then frozen, reading out only bounded multipliers on B1. This addresses the small number of training
  windows.

## 4. Controls, before any real data

Pass rules are written into this plan before the controls run.
- **Negative:** simulated ETAS with M ≥ 2.0 parents, so all information is already in ETAS. (a) − B1 must include
  0. If (a) beats B1 here, the comparison is broken.
- **Positive:** Kurt's C3+ generator (sub-threshold swarms, fault anisotropy), in which the small earthquakes carry
  information beyond ETAS. (a) − B1 must be above 0. If it is not, this design cannot show that JEPA extracts more
  than ETAS, and that is the finding.
- **Completeness drift:** a simulated catalogue in which the detection of M 2.0–2.8 events changes over time with
  no change in the M ≥ 2.8 seismicity. (a) − B1 must include 0.

## 5. Endpoints and decision rule

- **Primary:** (a) − B1, information gain per event (Poisson, 20 × 22 cells × 4 magnitude bins), at 1 day and
  7 days, on each blind suite. 95% block bootstrap over test windows (blocks of 4) that also resamples seeds. At
  least 8 seeds; the number is fixed beforehand from a power estimate on the 2016–2018 validation spread.
- **Decision:** "JEPA adds value beyond ETAS with the same data" only if the interval lies above 0 at both
  horizons in California; Italy is reported as an out-of-region replication under the same rule. Below 0 at a
  horizon means "worse"; anything else is "not supported".
- **Secondary:** B1 − B0 (what the small earthquakes are worth to ETAS itself), (a) − (c′), (c′) − B1, (a) − B0, and
  Gate C's original endpoints for continuity, clearly labelled as such.
- **Not evidence:** the per-window Wilcoxon test, and equal-window or outcome-weighted scores. If a W-test is
  wanted, use the per-earthquake test of Rhoades et al. 2011 with two-sided p.

## 6. Data

- **Blind data:** Gate C's two suites, scored once, with all models in the same run. Before anything else, confirm
  and record that no blind data has been downloaded or inspected; if any has, list what and when.
- **Choices:** made on California up to 2018 only (train 1984–2015, validate 2016–2018); 2019–2024 stays retired.
- **Completeness of the M 2.0 inputs:** settled on training years only, before the run. Either estimate Mc(t) by
  region and restrict the inputs to where Mc ≤ 2.0, or model the incompleteness (Hainzl 2021; Mizrahi 2021).
- **Italy:** INGV catalogue, same settings, no tuning.

## 7. Independent checking

- **Before the run:** a fresh session or a different model checks the code of B0, B1 and (c′), and the harness,
  against the papers, with the brief "find what is wrong". The review and its fixes are committed.
- **After the run:** someone other than the person who ran it recomputes the endpoints from the raw per-window
  outputs.
- Every step is committed and pushed as it happens, so each of us can follow the others.

## 8. Decisions needed from the three of us

1. Amend Gate C as above, or keep Gate C as it is and run this as a separate study (which would then need its own
   unseen data)?
2. Include the simulation-pretrained encoder (a_sim) now, or later?
3. Primary horizons: both 1 and 7 days, or one?
4. Who implements B0 and B1 (fitted α, c, p, b; M ≥ 2.0 parents) and (c′)? About 1–2 days of code, plus checks.
5. Has any Gate C blind data already been downloaded or looked at?
6. Agree which ETASLite Gate C uses (the complete version from PR #5, or B0), and record it.
