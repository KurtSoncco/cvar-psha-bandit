# SeisGNO Integration & Audited EQ-JEPA (L0 → L5) Verification Report

- **Branch**: `filippo`
- **Unit Test Suite**: **13 / 13 PASS** (`tests/test_hjepa_g01_g05_and_ingestion.py` + `tests/test_seisgno_and_mfis_gates.py`)
- **Offline Interactive Monograph**: [`docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html`](../../docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html) (100% self-contained: 29 compiled LaTeX equations, 8 inline SVGs, 4 Retina plots, 3 live labs, full Point Process & Statistical Tests primer)
- **GPU Production Script**: [`scripts/run_seisgno_hjepa_adastra.slurm`](../../scripts/run_seisgno_hjepa_adastra.slurm)

## 1. Master 23-Gate Ledger (G01–G23)

| Gate | Layer | Type | Verification Check | Measured | Threshold | Verdict |
|---|---|---|---|---|---|---|
| **G01** | `L0` | Empirical | Endogenous NB `r(z_t)` Strictly-OOF PIT Calibration (`A7`) | `KS p = 0.3087` | `>= 0.05` | **PASS** |
| **G02** | `L0` | Empirical | H9 Prospective Skill vs. Excitation (`A1–A3` HT Subsample) | `+2.9888 nats/ev*` | `> 0.00` | **PASS*** |
| **G03** | `L0` | Empirical | Backbone Anti-Collapse Participation Ratio (VICReg + SIGReg) | `PR = 17.321` | `>= 8.0` | **PASS** |
| **G04** | `L0` | Empirical | M13 Kostrov Moment-Rate Ratio (`A4` BG-Only Hinge) | `0.6303*` | `in [0.4, 2.0]` | **PASS*** |
| **G05** | `L1` | Empirical | H10 Anisotropic Gain & Clustered ETAS CSEP S-Test | `91.6% (+0.083 nats)` | `>= 80% & gain > 0` | **PASS** |
| **G06** | `L2` | Exact | Standardized GM Residual Normality & Unit SD | `|sd - 1| = 0.0193` | `< 0.04` | **PASS** |
| **G07** | `L2` | Empirical | Baker–Jayaram (2008) 40×40 Cross-Period Correlation RMSE | `0.0465` | `< 0.08` | **PASS** |
| **G08** | `L2` | Exact | Gate P2 Joint `(eps, z_gm)` Defensive Girsanov 3-Moment Identity | `0.0287` | `< 0.05` | **PASS** |
| **G09** | `L3` | Exact | Gate C5 Band Selectivity & Elastic Slope (`A16` LF Surrogate) | `slope = 0.9918, sel = 1.0` | `|s-1|<0.02` | **PASS** |
| **G10** | `L4` | Empirical | 4-Level H-JEPA Cornuet DM-AMIS MFIS Efficiency | `8.32x MC / 3.90x Disagg` | `>= 2.5x / 1.25x` | **PASS** |
| **G11'** | `L4` | Exact | Upgraded I5 DM-AMIS Weight Certificate (`k_hat_ZS` + `W_max`) | `k_ZS=-1.66, w/w_bar=10.7<=331.7` | `k_ZS<0.5 & w<=W_max` | **PASS** |
| **G12** | `L5` | Empirical | CRN-Safe Signed VoI, Exact MCKP DP & Window Tail Safety | `VoI in [-0.030, +0.011], DP exact` | `CRN exact, DP opt.` | **PASS** |
| **G13** | `L2` | Empirical | Broadband `[0.2 T1, 2.0 T1]` Exact PSA Match (`A11+A14`) | `med |ln err| = 0.0702` | `< 0.12` | **PASS** |
| **G14** | `L2` | Empirical | Afshari–Stewart Duration Scaling `D_{5-95}(M,R)` (`A12`) | `M5: 3.13s -> M7.5: 28.34s (9.1x)` | `ratio >= 4.0` | **PASS** |
| **G15** | `L0` | Exact | Structural Temporal Additivity (`I2`, `A5`) | `0.0` | `< 1e-12` | **PASS** |
| **G16** | `L3` | Exact | SeisGNO Exact Elastic Limit (Slope & Amplitude, Amend. 1) | `slope=1.000001, amp=0.0` | `|s-1|<1e-4 & amp=0` | **PASS** |
| **G17** | `L3` | Exact | SeisGNO Discrete 2nd Law Across Softening & Hardening (Amend. 2) | `min D = 0.0 (exact >= 0)` | `min D >= 0` | **PASS** |
| **G18** | `L3` | Exact | SeisGNO Citardauq Energy Projection Contraction (Amend. 4) | `EGR 31-49% -> 0.00-0.59%, rho<1` | `rho < 1 & EGR < 1%` | **PASS** |
| **G19** | `L3` | Exact | SeisGNO Prop. 1 Perm. Equivariance + Sign + `SO(2)` Rotation | `max err = 7.45e-8` | `< 1e-5` | **PASS** |
| **G20** | `L3` | Empirical | SeisGNO Online Indicator `eta` & Split-Conformal `Q_hat(eta)` | `Cal r = 0.831, Cov = 100%` | `r>=0.70, Cov>=90%` | **PASS** |
| **G21** | `L3` | Exact | SeisGNO 4-Band Raised-Cosine Partition of Unity & Yield Bounds | `max |sum chi - 1| = 0.0` | `< 1e-6` | **PASS** |
| **G22** | `L4` | Empirical | 200-Rep MFIS Unbiasedness Certificate (3 Arms) | `Det:-14.49% / HH:-0.47% / A+B:-0.63%` | `|bias|<2% (A+B), Det fails` | **PASS** |
| **G23** | `L5` | Exact | A29/A30 Window Bracket + A19 Zero NaN Collapses | `como=0.158 <= iid=0.201, NaN=0` | `como<=iid, NaN=0` | **PASS** |

*\*G02 and G04 retain pre-retrain checkpoint values from `DEEP_AUDIT_REPORT.md`; A1–A5 & A7 are merged in `model_hjepa.py` for the next GPU retrain.*

## 2. SeisGNO Cross-Topology Verification (CPU-Fast 12-Epoch Preset, 54.2 s)

| Frame Topology | Regime | `T1` (s) | `u_y` (cm) | `RRMSE` (%) | `PDE` (%) | `IDRE` (%) | `LSE` (dB) | `EGR Raw -> Proj` | Med `max rho` | Conf. Cov. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4-Story / 2-Bay RC | In-Dist | 0.831 | 4.97 | 59.85% | 15.21% | 23.12% | 3.03 | `48.1% -> 0.00%` | 0.0027 | **100%** |
| 6-Story / 2-Bay RC | In-Dist | 1.103 | 6.73 | 53.97% | 19.71% | 20.03% | 3.59 | `48.7% -> 0.00%` | 0.0059 | **100%** |
| 8-Story / 3-Bay RC | Zero-Shot | 1.264 | 10.53 | 50.55% | 15.40% | 17.40% | 3.96 | `46.1% -> 0.00%` | 0.0109 | **100%** |
| 10-Story / 3-Bay RC | Zero-Shot | 1.463 | 12.82 | 47.24% | 18.80% | 20.05% | 4.37 | `37.0% -> 0.59%` | 0.4492 | **100%** |
| 12-Story / 4-Bay RC | Zero-Shot | 1.566 | 16.58 | 36.57% | 14.11% | 17.76% | 2.99 | `30.7% -> 0.00%` | 0.1348 | **100%** |

## 3. Summary of Key Architectural & Statistical Improvements

1. **SeisGNO (`src/cvar_psha/eq_jepa/seisgno.py`)**: Implements Jie Li (IEEE Access 2026) Eqs. (2)–(28) + Props. 1–3 with 4 mathematical amendments: hard elastic multi-surface GSM-PICNN yield gate + Non-Negative Mixed-Partial Lemma (`G16`), unconstrained-sign free energy `F^h(beta)` with sign-agnostic Discrete 2nd Law for softening & hardening (`G17`), P-$\Delta$ geometric stiffness `K_G`, collapse-safe Citardauq quadratic energy projection (`G18`), and 4th-order central finite-difference time derivatives eliminating 30–65× FFT wraparound Gibbs ringing (boosting calibration Pearson `r` from `-0.322` to `+0.831`).
2. **L4 Exact Cornuet DM-AMIS & 3-Tier Unbiased MFIS (`core/scoring.py`, `core/psis.py`, `methods/hjepa_pipeline_is.py`)**: Exact 4-level Cornuet DM snapshots with analytic weight ceiling `W_max = 331.7` (`G11'`), Zhang–Stephens empirical-Bayes PSIS `k_hat_ZS`, exact `O(n log n)` step-CDF VaR + `mono_violation` (`A26`), bootstrap `v_b` re-estimation (`A25`), explicit A24 leverage guard (`max_hh_leverage=4.0`), and SeisGNO Tier-A (`p=1`, zero HH variance) + Tier-B (`pi_i > 0`) + Tier-C envelope (`G22`).
3. **L0/L1/L2 & L5 Rigor (`model_hjepa.py`, `l2_generator.py`, `l3_multifidelity.py`, `envs/asset_pomdp.py`, `methods/hjepa_mpc.py`)**: Unbiased HT subsampling (`A1–A2`), shifted-issue-time EMA targets (`A3`), background-only Kostrov hinge (`A4`), exact structural temporal additivity (`A5`), Gauss–Legendre `p_in_disc` & unified background depth (`A6`), strictly-OOF NB dispersion (`A7`), exact PSA transfer function (`A11`), Afshari–Stewart duration (`A12`), `u`-gated elastic offset & lognormal collapse fragility (`A16–A17`), Rayleigh damping (`A18`), pre-energy NaN guard (`A19`), CRN-safe `SeedSequence` belief copies (`A31`), exact 17-pt truncated-mixture signed VoI (`A33–A34`), Exact MCKP DP (`A36`), and `O(|E|)` Danskin/eigenvalue graph-retrofit ranking.
