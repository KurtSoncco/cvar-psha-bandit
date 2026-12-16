# Audit of branch `filippo` and corrections (branch `audit-fixes`)

Audit of `filippo` at commit `bf09012`, December 2026, by Sreenath Vemula with AI assistance (Claude Opus agents for drafting; every claim checked as described below). This branch contains the corrected code, regression tests against independent truths, and the full audit.

## Files

| File | Content |
|---|---|
| [`AUDIT_REPORT.md`](AUDIT_REPORT.md) | One-table summary of what was wrong; verified findings; every fix with before/after evidence; effect on the experiments; the frame solver vs OpenSees; JEPA fixes and measurements; source equations checked against the paper PDFs; what is left for the authors |
| [`EXPLORATION.md`](EXPLORATION.md) | Rules for reliable exploration; every pre-registered JEPA experiment with its plan (written before running) and result; deferred items |
| [`experiments/`](experiments/) | Scripts and committed results for the JEPA experiments; `analyze.py` recomputes every verdict |
| `../tests/test_audit_fixes.py` | 76 regression tests, each against an independent truth (closed forms, brute-force Monte Carlo, scipy/ArviZ, OpenQuake BSSA14, an OpenSees twin of the frame) |

## Bottom line

- **Correctness:** many components were wrong. The main ones:
  - importance sampling clipped to the prior bounds (+95 to +207% bias);
  - a PSIS sign error;
  - ground-truth CVaR/VaR leaking into the methods;
  - an invented GMM in place of BSSA14;
  - iid site residuals;
  - a frame solver that missed collapses;
  - L5 "hard constraint" and CVaR errors;
  - M_max not identifiable;
  - the JEPA-CVaR v2 sampling.

  All are fixed on this branch and checked against independent references (`AUDIT_REPORT.md` §6).
- **Methods comparison after the fixes:**
  - The bandit-type methods are unbiased and help on the logic-tree problems.
  - JEPA-CVaR v1 does not work.
  - JEPA-CVaR v2 is unbiased after the fix.
  - CEM needs a defensive mixture.
- **JEPA forecasting (H9, "the JEPA latent beats ETAS"): not supported** (pre-registered tests, `EXPLORATION.md`):
  - At a 1-day horizon both the repository H-JEPA and a version with a validation-tuned JEPA weight are worse than their own ETAS kernel, and far worse than a fitted ETAS model.
  - At 7 days the models cannot be distinguished.
  - On synthetic catalogues with a real hidden regime, the repository model does not exploit it.
- **Your own results need regenerating.** Trained models, design-note numbers and hazard curves from the old code must be recomputed.

## Running

```bash
# tests (the ml conda env; MKL's threaded layer crashes numpy linear algebra there)
MKL_THREADING_LAYER=SEQUENTIAL PYTHONPATH=src python -m pytest tests -q -p no:cacheprovider   # 93 passed

# JEPA verdicts from the committed results
python audit/experiments/analyze.py

# re-running an experiment, e.g. C1 at 1 day, seed 8 (build the cache once, then run)
F2_TAG=real F2_H=1 F2_W=0.2 MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS=3 python audit/experiments/hjepa_eval.py cache
F2_TAG=real F2_H=1 F2_W=0.2 MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS=3 python audit/experiments/hjepa_eval.py run 8 28
```

Runs are deterministic for a fixed thread count; a different `F2_THREADS` changes JEPA training slightly (floating-point order). The synthetic catalogues for C2 are regenerated with `python audit/experiments/sim_etas.py synth_pos.csv synth_neg.csv`.

## Citations

Code comments and the report cite papers as `Literature_MD/<path>.md#Lx-Ly`. These are lines in a Markdown library of the papers that is not part of this repository. The equations the fixes rely on were checked against the original PDFs (`AUDIT_REPORT.md` §6.5).
