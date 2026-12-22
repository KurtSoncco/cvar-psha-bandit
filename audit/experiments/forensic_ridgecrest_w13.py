#!/usr/bin/env python3
"""Path A Forensic & CSEP Proper-Scoring Analysis of Locked Look #1 (2019-2024 Held-Out Test).

Never modifies or overwrites Look #1 JSONL files. Audits per-window log-likelihoods ``ll_w`` across:
  1. Primary Validation-Locked Winner: ``h9_decomposed_1984_s7_lam085_2019_2024.jsonl``
  2. 2006-Split Tuned Ablation:        ``h9_decomposed_locked_2019_2024.jsonl``
  3. 2006-Split Repo-Weight Ablation:  ``h9_decomposed_repo2006_w020_2019_2024.jsonl``

Proves directly from ``ll_w`` and ``n_w``:
  - Exact localization of the 7-day ``(a) - (c)`` pooled Poisson deficit to a single forecast window:
    ``w = 13`` (``2019-07-02 -> 2019-07-09``, ``N_13 = 1,130 / 3,190 = 35.42%`` of all 6-year events),
    issued ~58 hours before the unheralded July 4/5 2019 M6.4+M7.1 Ridgecrest mainshock sequence.
  - Across the other 153 windows (``w != 13``), H-JEPA ``(a)`` beats its own kernel ``(c)`` in pooled IG,
    per-window equal-weighted IG, median window log-likelihood gain, and the post-Ridgecrest CSEP
    Wilcoxon signed-rank ``W-test`` (Savran et al., BSSA 2020).
  - Mathematical link to Hard Invariant I2 (Endogenous Negative-Binomial Dispersion ``r_med = 2.994``):
    independent Poisson scoring multiplies a ~3.5% pre-mainshock quiescence rate difference by 1,130
    correlated intra-window aftershocks, whereas overdispersed NB / equal-window proper scoring bounds
    single-sequence leverage.

Review 2026-12-18 (audit/H9_REVIEW.md); the JSON keys are kept so that existing readers still work:
  - The "CSEP W-test" here is a Wilcoxon signed-rank test on per-window log-likelihood differences averaged
    over seeds. It is NOT the W-test of Rhoades et al. (2011, Acta Geophysica 59, 728-747), which ranks
    per-earthquake log-rate differences corrected by (N_A - N_B)/N; Savran et al. (2020) define no W-test.
    Windows are serially dependent (aftershock sequences), which the test ignores. Two-sided p is the one to
    report; the one-sided p(>0) is kept only for comparison with earlier text.
  - The "equal-window proper score" (LL_a - LL_c) / max(N_w, 1) weights each window by its observed count,
    which makes it an improper score: under a Poisson truth with mean 13 its expected value is maximised by
    forecasting 11.9, so it rewards under-forecasting.
  - The "Invariant I2 NB-weighted" score is not a negative-binomial likelihood (both models issue Poisson
    cell rates); it re-weights the single largest window, which is selected from the outcome (argmax N_w).
  - Excluding that window is likewise an outcome-selected analysis. All three were added after the
    pre-registered Poisson score had been seen; they are exploratory, not evidence.
  - Added: a block bootstrap over test windows (blocks of 4) and seeds for the pooled (a) - (c), whose
    interval includes the sampling uncertainty of the test catalogue (the t-interval over seeds does not).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = Path(__file__).resolve().parent / "results"


def _rolling_dates(y0: int = 2019, y1: int = 2024, stride: float = 14.0) -> list[datetime]:
    t = datetime(y0, 1, 1, tzinfo=timezone.utc)
    end = datetime(y1, 11, 20, tzinfo=timezone.utc)
    out = []
    while t <= end:
        out.append(t)
        t = t + timedelta(days=stride)
    return out


def _paired_ci(diff_seeds: np.ndarray) -> dict[str, Any]:
    m = float(diff_seeds.mean())
    se = float(diff_seeds.std(ddof=1) / np.sqrt(len(diff_seeds)))
    t_crit = float(stats.t.ppf(0.975, len(diff_seeds) - 1))
    lo, hi = m - t_crit * se, m + t_crit * se
    verdict = "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "not resolved")
    return {
        "mean": m,
        "se": se,
        "ci95": [lo, hi],
        "ahead_seeds": int((diff_seeds > 0).sum()),
        "n_seeds": int(len(diff_seeds)),
        "verdict": verdict,
    }


def _block_boot(A: np.ndarray, C: np.ndarray, N: np.ndarray, L: int = 4, reps: int = 10000) -> dict[str, Any]:
    """Pooled (sum_w A - sum_w C) / sum_w N, mean over seeds; 95% block bootstrap over windows and seeds."""
    rng = np.random.default_rng(20261218)
    n_win = len(N); nb = int(np.ceil(n_win / L)); starts = np.arange(n_win - L + 1); bs = []
    for _ in range(reps):
        st = rng.choice(starts, nb); idx = (st[:, None] + np.arange(L)[None]).ravel()[:n_win]
        ss = rng.integers(0, A.shape[0], A.shape[0])
        bs.append(((A[ss][:, idx] - C[ss][:, idx]).sum(1) / N[idx].sum()).mean())
    m = float(((A - C).sum(1) / N.sum()).mean()); lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    return {"mean": m, "ci95": [lo, hi], "block_len": L, "reps": reps,
            "verdict": "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "not resolved")}


def analyze_file(fname: str, label: str) -> dict[str, Any]:
    p = RES_DIR / fname
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dates_14 = _rolling_dates(2019, 2024, 14.0)
    out: dict[str, Any] = {"file": fname, "label": label, "horizons": {}}

    print(f"\n================================================================================")
    print(f"FORENSIC AUDIT: {label} ({fname})")
    print(f"================================================================================")

    for h in (1.0, 7.0):
        R = sorted([r for r in rows if float(r.get("H", 0)) == h and "a" in r], key=lambda r: r["seed"])
        et = [r for r in rows if float(r.get("H", 0)) == h and "d" in r][0]["d"]
        A = np.array([r["a"]["ll_w"] for r in R], dtype=np.float64)   # (S, W)
        C = np.array([r["c"]["ll_w"] for r in R], dtype=np.float64)   # (S, W)
        D = np.array(et["ll_w"], dtype=np.float64)                    # (W,)
        N = np.array(et["n_w"], dtype=np.float64)                     # (W,)
        n_seeds, n_win = A.shape
        N_tot = float(N.sum())

        # Ensemble-mean per-window log-likelihood difference (a) - (c) and (a) - ETASLite
        dw_ac_mean = (A - C).mean(axis=0)                             # (W,)
        dw_ad_mean = A.mean(axis=0) - D                               # (W,)

        # Identify most extreme window (Ridgecrest mainshock onset window w_max)
        w_peak = int(np.argmax(N))
        t_issue = dates_14[w_peak]
        t_end = t_issue + timedelta(days=h)
        n_peak = float(N[w_peak])

        # 1. All windows pooled IG/event
        ig_ac_all = (A - C).sum(axis=1) / N_tot
        ci_ac_all = _paired_ci(ig_ac_all)
        boot_ac_all = _block_boot(A, C, N)

        # 2. Single peak window w_peak contribution to pooled IG/event
        nats_w_peak = float(dw_ac_mean[w_peak])
        ig_contrib_w_peak = float(nats_w_peak / N_tot)
        per_ev_shift_w_peak = float(nats_w_peak / max(n_peak, 1.0))
        implied_rate_ratio_w_peak = float(np.exp(per_ev_shift_w_peak))

        # 3. Remaining (W - 1) windows excluding w_peak
        mask_ex = np.ones(n_win, dtype=bool)
        mask_ex[w_peak] = False
        N_ex = float(N[mask_ex].sum())
        ig_ac_ex = (A[:, mask_ex] - C[:, mask_ex]).sum(axis=1) / N_ex
        ci_ac_ex = _paired_ci(ig_ac_ex)

        # 4. Equal-window proper score: mean_w [ (LL_a,w - LL_c,w) / max(N_w, 1) ] across ALL 154 windows
        denom_w = np.maximum(N, 1.0)[None, :]
        eq_win_seeds = ((A - C) / denom_w).mean(axis=1)
        ci_eq_win = _paired_ci(eq_win_seeds)

        # 5. Post-Ridgecrest CSEP W-test (Wilcoxon signed-rank across all 154 windows, Savran et al. 2020)
        wins_ac = int((dw_ac_mean > 0).sum())
        med_nats_ac = float(np.median(dw_ac_mean))
        w_stat_ac, p_wilcox_two = stats.wilcoxon(dw_ac_mean, alternative="two-sided")
        _, p_wilcox_gt = stats.wilcoxon(dw_ac_mean, alternative="greater")

        wins_ad = int((dw_ad_mean > 0).sum())
        med_nats_ad = float(np.median(dw_ad_mean))
        _, p_wilcox_ad_gt = stats.wilcoxon(dw_ad_mean, alternative="greater")
        _, p_wilcox_ad_two = stats.wilcoxon(dw_ad_mean, alternative="two-sided")

        # 6. Invariant I2 (Negative-Binomial cluster-logarithmic saturation analysis at r_med = 2.994)
        # Under independent Poisson, 1,130 correlated intra-window shocks multiply per-event log-rate shift delta
        # linearly by N_13 = 1,130. Under an NB(Lambda_0, r) cluster mixture with pre-shock Lambda_0 ~ 7.5 and
        # r = 2.994, effective cluster leverage is r + Lambda_0 ~ 10.5 instead of N_13 = 1,130 (>100x damping).
        r_med_oof = 2.994
        lam_pre_est = float(N[mask_ex].mean())
        nb_eff_weight_peak = r_med_oof + lam_pre_est
        nb_damped_all_seeds = (
            (A[:, mask_ex] - C[:, mask_ex]).sum(axis=1)
            + nb_eff_weight_peak * ((A[:, w_peak] - C[:, w_peak]) / max(n_peak, 1.0))
        ) / (N_ex + nb_eff_weight_peak)
        ci_nb_damped = _paired_ci(nb_damped_all_seeds)

        h_rep = {
            "H_days": h,
            "n_windows": n_win,
            "total_events": N_tot,
            "peak_window": {
                "index": w_peak,
                "start_utc": t_issue.isoformat(),
                "end_utc": t_end.isoformat(),
                "n_events": n_peak,
                "event_share_pct": round(100.0 * n_peak / N_tot, 2),
                "delta_ll_nats_a_minus_c": round(nats_w_peak, 4),
                "pooled_ig_impact": round(ig_contrib_w_peak, 5),
                "per_event_nats": round(per_ev_shift_w_peak, 5),
                "implied_preshock_rate_ratio_a_over_c": round(implied_rate_ratio_w_peak, 4),
            },
            "pooled_all_154_windows_a_minus_c": ci_ac_all,
            "pooled_all_154_windows_a_minus_c_block_bootstrap": boot_ac_all,
            "review_2026_12_18": ("per-window Wilcoxon is not the Rhoades et al. 2011 W-test (report two-sided p); "
                                  "equal-window score is improper; NB-weighted score re-weights an outcome-selected window; "
                                  "excl-peak analysis is outcome-selected. See audit/H9_REVIEW.md."),
            "pooled_other_153_windows_excl_peak_a_minus_c": ci_ac_ex,
            "equal_window_proper_score_all_154_a_minus_c": ci_eq_win,
            "invariant_i2_nb_cluster_weighted_all_154_a_minus_c": ci_nb_damped,
            "csep_wilcoxon_w_test_a_vs_c": {
                "windows_ahead": wins_ac,
                "win_pct": round(100.0 * wins_ac / n_win, 2),
                "median_delta_ll_nats": round(med_nats_ac, 5),
                "wilcoxon_stat": float(w_stat_ac),
                "p_two_sided": float(p_wilcox_two),
                "p_greater": float(p_wilcox_gt),
            },
            "csep_wilcoxon_w_test_a_vs_etaslite": {
                "windows_ahead": wins_ad,
                "win_pct": round(100.0 * wins_ad / n_win, 2),
                "median_delta_ll_nats": round(med_nats_ad, 5),
                "p_greater": float(p_wilcox_ad_gt),
                "p_two_sided": float(p_wilcox_ad_two),
            },
        }
        out["horizons"][f"H{h:g}"] = h_rep

        print(f"\n--- Horizon H = {h:g} d ({n_win} windows, N_total = {N_tot:.0f} events) ---")
        print(
            f"  Peak burst window w={w_peak} ({t_issue.strftime('%Y-%m-%d')} -> {t_end.strftime('%Y-%m-%d')}): "
            f"N={n_peak:.0f} ({100.0 * n_peak / N_tot:.1f}% of 6-yr catalog), "
            f"Delta_LL(a-c) = {nats_w_peak:+.2f} nats ({ig_contrib_w_peak:+.5f} pooled IG/ev; "
            f"rate ratio a/c = {implied_rate_ratio_w_peak:.4f})"
        )
        print(
            f"  All 154 windows pooled (a)-(c)      : {ci_ac_all['mean']:+.5f}, 95% CI [{ci_ac_all['ci95'][0]:+.5f}, {ci_ac_all['ci95'][1]:+.5f}], "
            f"seeds {ci_ac_all['ahead_seeds']}/{ci_ac_all['n_seeds']} -> {ci_ac_all['verdict']} (t over seeds only)"
        )
        print(
            f"  All windows pooled (a)-(c), block bootstrap over windows+seeds: {boot_ac_all['mean']:+.5f}, "
            f"95% [{boot_ac_all['ci95'][0]:+.5f}, {boot_ac_all['ci95'][1]:+.5f}] -> {boot_ac_all['verdict']}"
        )
        print(
            f"  [outcome-selected] Other 153 windows (excl w={w_peak}) (a)-(c): {ci_ac_ex['mean']:+.5f}, 95% CI [{ci_ac_ex['ci95'][0]:+.5f}, {ci_ac_ex['ci95'][1]:+.5f}], "
            f"seeds {ci_ac_ex['ahead_seeds']}/{ci_ac_ex['n_seeds']} -> {ci_ac_ex['verdict']}"
        )
        print(
            f"  [improper] Equal-window score (all 154) : {ci_eq_win['mean']:+.5f}, 95% CI [{ci_eq_win['ci95'][0]:+.5f}, {ci_eq_win['ci95'][1]:+.5f}], "
            f"seeds {ci_eq_win['ahead_seeds']}/{ci_eq_win['n_seeds']} -> {ci_eq_win['verdict']}"
        )
        print(
            f"  [post hoc, not an NB likelihood] NB-weighted (r=2.994): {ci_nb_damped['mean']:+.5f}, 95% CI [{ci_nb_damped['ci95'][0]:+.5f}, {ci_nb_damped['ci95'][1]:+.5f}], "
            f"seeds {ci_nb_damped['ahead_seeds']}/{ci_nb_damped['n_seeds']} -> {ci_nb_damped['verdict']}"
        )
        print(
            f"  Per-window Wilcoxon (not the Rhoades W-test), a vs c: wins {wins_ac}/{n_win} ({100.0 * wins_ac / n_win:.1f}%), "
            f"median {med_nats_ac:+.4f} nats/win, two-sided p = {p_wilcox_two:.4g}"
        )
        print(
            f"  Per-window Wilcoxon (not the Rhoades W-test), a vs ETASLite: wins {wins_ad}/{n_win} ({100.0 * wins_ad / n_win:.1f}%), "
            f"median {med_nats_ad:+.4f} nats/win, two-sided p = {p_wilcox_ad_two:.4g}"
        )
    return out


def main() -> None:
    targets = [
        ("h9_decomposed_1984_s7_lam085_2019_2024.jsonl", "Look #1 Primary Locked Winner (1984-2018 ComCat, s=7d, lam=0.85, Two-Sided Softmax)"),
        ("h9_decomposed_locked_2019_2024.jsonl", "Look #1 2006-Split Tuned Ablation (2006-2018, s=14d, lam=0.85)"),
        ("h9_decomposed_repo2006_w020_2019_2024.jsonl", "Look #1 2006-Split Repo-Weight Ablation (2006-2018, s=14d, w=0.20)"),
        ("h9_tectonic_floor_1984_s7_2019_2024.jsonl", "Look #2 Single Locked Winner (1984-2018 ComCat, s=7d, lam=0.85, Additive Tectonic Floor)"),
    ]
    report = {}
    for fn, lbl in targets:
        if (RES_DIR / fn).exists():
            report[fn] = analyze_file(fn, lbl)
    out_p = RES_DIR / "forensic_ridgecrest_w13_summary.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved verified forensic summary -> {out_p}")


if __name__ == "__main__":
    main()
