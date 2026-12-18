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

SECTION_2

## 3. Proposed models

SECTION_3

## 4. Controls, before any real data

SECTION_4

## 5. Endpoints and decision rule

SECTION_5

## 6. Data

SECTION_6

## 7. Independent checking

SECTION_7

## 8. Decisions needed from the three of us

SECTION_8
