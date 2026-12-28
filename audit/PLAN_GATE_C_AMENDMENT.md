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

1. **The kernel-only model (c) gets none of the M 2.0–2.8 information; (a) gets it through four inputs.** In
   (a), small earthquakes enter through the cell field (all ten channels count them, three are small-event only),
   the parent-sequence context, the sub-threshold triggering mass, and the self-supervised targets
   (`src/cvar_psha/eq_jepa/model_hjepa.py:543–548, 653–713, 786–818`). In (c), every input is built from the
   M ≥ 2.8 catalogue (`mag_min=2.8`, `max_parents=512`, runner lines 618–619); the runner passes the triggering
   mass and cell latents only when the latents are learned (`scripts/run_nextgen_jepa_experiments.py:241`; the
   marginal-readout (c) at line 509 passes neither), and the triggering term is gated by the cell latent, which is
   zero when the latent is zero (`model_hjepa.py:2055–2056`). (c) is also built without the spatial-field track,
   so its stationary background cap is 0.85 rather than 1.25 (`model_hjepa.py:1969`). So (a) − (c) measures *the
   value of the small earthquakes, plus extra capacity, plus the learned latent*, not the latent alone. The Gate B
   gains quoted in the pre-registration (+0.094 at 1 day, +0.114 at 7 days) are therefore not yet evidence that
   JEPA adds anything beyond an ETAS given the same data.

   Kurt's Gate B already contains a telling arm: the same JEPA model *without* small earthquakes
   (`m28_only_field_aniso_jepa`, 3 seeds) gives (a) − (c) = +0.0028 [−0.0070, +0.0119] at 1 day and +0.0170
   [−0.0041, +0.0344] at 7 days (`audit/experiments/results/nextgen_gate_b_validation_summary.json`), both not resolved. This suggests
   that most of the Gate B gain comes from the small earthquakes, although that arm used a different recipe
   (λ = 0.8, joint training). Gate A already ran controls (C2−, C3+); none tested whether small-event inputs can
   produce a spurious gain, because C2− used `context_mag_min = 2.8` (runner line 735).
2. **ETASLite is fitted and conditioned on M ≥ 2.8 only** (`ev28`, runner lines 880 for Gate B and 1266 for
   Gate C; 743 for Gate A) and, on
   `kurt/jepa-beats-etas-h9`, forecasts the first generation only (`audit/H9_REVIEW.md` §2). Endpoint 2,
   (a) − ETASLite, and the "latent gain share" are measured against a baseline with less information and no
   in-window cascade. If PR #5 is merged, `ETASLiteBaseline(grid)` becomes the complete version, which changes
   Gate C's baseline relative to its frozen pre-registration; either way this must be declared. The pre-registration
   pins SHA-256 hashes of the model and runner files, and the runner refuses to run if they differ
   (runner lines 1214–1219), but `baselines.py` is not pinned; any amendment has to re-pin the hashes and add it.
3. **The secondary endpoint is the per-window Wilcoxon test with one-sided p.** It is not the W-test of Rhoades
   et al. 2011, which works per earthquake (`audit/H9_REVIEW.md` §4).
4. The kernel's parent cap is 512 in Gate C (2,048 in H9); whether it binds during a large sequence should be
   checked on training years.

## 3. Proposed models

- **B0 — full-strength ETAS, M ≥ 2.8 parents and targets.** In-window cascade and declustered background (as in
  PR #5), plus α, c and p fitted by maximum likelihood and b by the Aki–Utsu estimator on the training years. New
  code: ETASLite currently fixes α, c, p and b at HKJ06 values.
- **B1 — the same ETAS fitted on all M ≥ 2.0 earthquakes** (full likelihood, parents and offspring M ≥ 2.0), with
  the forecast integrated to M ≥ 2.8 and the in-window cascade running through future small earthquakes too. This is
  ETAS given the same events as (a), and it is the primary comparator. Its settings (fitted parameters, handling of
  incompleteness) are fixed on training and validation years and committed before the blind run, as (a)'s were.
- **(a₀) — the same model and inputs as (a), trained without the JEPA objective** (likelihood only; same head,
  same small-earthquake inputs, same capacity). (a) − (a₀) isolates what the self-supervised JEPA objective adds,
  given identical information.
- **(a) — Gate C's frozen model**, unchanged.
- **(c) — Gate C's constant-latent kernel**, kept for continuity with the original endpoints.
- *Optional, secondary, only if agreed:* **(a_sim)** — the encoder pre-trained self-supervised on ETAS simulations
  (parameters drawn around B1's fit, plus simulated swarms and time-varying background) and on the real training
  catalogue, then frozen, reading out only bounded multipliers on B1. This addresses the small number of training
  windows.

## 4. Controls, before any real data

Pass rules are written into this plan before the controls run.
- **Negative:** simulated ETAS with M ≥ 2.0 parents, so all information is already in ETAS. (a) − B1 must include
  0. If (a) beats B1 here, the comparison is broken.
- **Positive:** Kurt's C3+ generator (sub-threshold swarms, sequence vitality, fault anisotropy). Its swarms also
  produce M ≥ 2.0 events, so B1 may capture part of them; the expected size of (a) − B1 and the number of seeds
  needed to detect it are estimated (on C3+ simulations only) before the rule is fixed. (a) − B1 must then be above
  0. If it is not, this design cannot show that JEPA extracts more than ETAS, and that is the finding.
- **Completeness drift:** a simulated catalogue in which the detection of M 2.0–2.8 events changes over time with
  no change in the M ≥ 2.8 seismicity. (a) − B1 must include 0.

## 5. Endpoints and decision rule

- **Primary:** (a) − B1, information gain per event (Poisson, 20 × 22 cells × 4 magnitude bins), at 1 day and
  7 days, on each blind suite. 95% block bootstrap over test windows (blocks of 4) that also resamples seeds. At
  least 8 seeds; the number is fixed beforehand from a power estimate on the 2016–2018 validation spread.
- **Decision:** "JEPA adds value beyond ETAS with the same data" only if the interval lies above 0 at both
  horizons in California; Italy is reported as an out-of-region replication under the same rule. Below 0 at a
  horizon means "worse"; anything else is "not supported".
- **Co-primary:** (a) − (a₀), same rule: does the JEPA objective help when the inputs are identical?
- **Secondary:** B1 − B0 (what the small earthquakes are worth to ETAS itself), (a₀) − B1, (a) − B0, and Gate C's
  original endpoints for continuity, clearly labelled as such.
- **Not evidence:** the per-window Wilcoxon test, and equal-window or outcome-weighted scores. If a W-test is
  wanted, use the per-earthquake test of Rhoades et al. 2011 with two-sided p.

## 6. Data

- **Blind data:** Gate C's two suites, scored once, with all models in the same run. Before anything else, confirm
  and record that no blind data has been downloaded or inspected; if any has, list what and when.
- **Choices:** made on California up to 2018 only (train 1984–2015, validate 2016–2018); 2019–2024 stays retired.
- **Completeness of the M 2.0 inputs:** one choice, applied identically to every model, settled on training years
  only, before the run. Either all models keep (a)'s current M ≥ 2.0 inputs and B1 models the incompleteness
  (Hainzl 2021; Mizrahi 2021), or the inputs are restricted to where Mc ≤ 2.0 for all models, in which case (a) and
  (a₀) are retrained on the training years before the blind run. Incompleteness that varies in time and space
  biases the ETAS productivity fit, and missing small aftershocks favour (a); the completeness-drift control (§4)
  checks the net effect.
- **Italy:** INGV catalogue, same settings, no tuning.

## 7. Independent checking

- **Before the run:** a fresh session or a different model checks the code of B0, B1 and (a₀), and the harness,
  against the papers, with the brief "find what is wrong". The review and its fixes are committed.
- **After the run:** someone other than the person who ran it recomputes the endpoints from the raw per-window
  outputs.
- Every step is committed and pushed as it happens, so each of us can follow the others.

## 8. Decisions needed from the three of us

1. Amend Gate C as above, or keep Gate C as it is and run this as a separate study (which would then need its own
   unseen data)?
2. Include the simulation-pretrained encoder (a_sim) now, or later?
3. Primary horizons: both 1 and 7 days, or one?
4. Who implements B0 and B1 (fitted α, c, p, b; M ≥ 2.0 likelihood) and (a₀)? About 1–2 days of code, plus checks.
5. Has any Gate C blind data already been downloaded or looked at?
   - **Answered 2026-12-18 (Kurt, post-merge disclosure under `AGENTS.md` §0 Rules 2 & 6; see [`../critique/PR5_CRITIQUE_AND_PREREGISTRATION.md`](../critique/PR5_CRITIQUE_AND_PREREGISTRATION.md)):** **Yes.** Prior to PR #5 (`15:55Z`), `experiments/blind_2026/` was fetched at `2026-12-18T10:08:05Z` and `scripts/run_nextgen_jepa_experiments.py --stage blind_gate_c --confirm-preregistered-sha 74296e2` was executed once at `2026-12-18T11:37:16Z` (committed locally in `e89d114`, `audit/experiments/results/nextgen_blind_gate_c_first_look.json`). Prospective California (`2024-04-01 → 2026-03-30`) gave `(a) - (c) = +0.0501` (`95% block CI [-0.0110, +0.1069]`, **not resolved**) at 1 day and `+0.0210` (`[-0.0341, +0.0785]`, **not resolved**) at 7 days; CSEP Italy (`2018-01-01 → 2025-12-20`) gave `+0.1551` (`[+0.0783, +0.2500]`) at 1 day and `+0.1056` (`[+0.0700, +0.1465]`) at 7 days against `M >= 2.8` `(c)` and legacy 1st-generation `ETASLite`. Consequently, `2024–2026` California and `2018–2025` Italy cannot be treated as unseen for any modified model: fixed-baseline disambiguation on those stored predictions is logged as `Look R2` (`astra.yaml`), while any redesigned model (`B0/B1/(a_0)/(a_ssl)`) requires a genuinely untouched blind dataset (e.g., CSEP New Zealand GeoNet or Japan JMA).
6. Agree which ETASLite Gate C uses (the complete version from PR #5, or B0), and re-pin the frozen hashes,
   adding `baselines.py`.
7. Which completeness option in §6.
