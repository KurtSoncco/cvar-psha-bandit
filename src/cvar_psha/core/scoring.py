"""Phase 3: Elicitable (VaR, CVaR) Scoring, Diagnostics, and Multi-Fidelity IS (L4).

Enforces Invariant I3 (risk is scored only through jointly elicitable pairs via
Fissler & Ziegel 2016) and Invariant I5 (self-normalized and multi-fidelity IS
proposals are pure variance-reduction devices accompanied by ESS, tail-ESS,
Pareto-k, Pr(collapse), and bootstrap confidence intervals).

Upgraded per Claude xhigh audit (Batch I: A24, A25, A26):
  - Vectorized ``fissler_ziegel_score(..., reduce=False)`` with explicit Nolde-Ziegel
    concavity sign-convention proof in docstring.
  - Exact O(n log n) MFIS step-CDF on ``unique(y_lf U y_hf[xi])`` replacing 251-pt grid,
    reporting total monotonization violation ``mono_violation = sum max(0, F(v)-F(v+))``.
  - Bootstrap inside ``estimate_mfis_tail_risk`` re-estimates ``v_b`` on every replicate
    so VaR estimation uncertainty is properly propagated into ``cvar_se`` and ``CI95``.
  - Reports canonical unbiased ``cvar_alpha`` (= ``cvar_alpha_raw``) alongside convex-set
    projected ``cvar_alpha_proj = clip(cvar_alpha_raw, var_alpha, 1.0)`` plus
    ``n_negative_excess_cv``, ``min_excess_cv``, ``var_hh_term``, ``p_hf_min``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cvar_psha.core.estimators import ess
from cvar_psha.core.psis import psis_smooth


def fissler_ziegel_score(
    v: float | np.ndarray,
    c: float | np.ndarray,
    y: np.ndarray,
    alpha: float = 0.99,
    weights: np.ndarray | None = None,
    gamma1: float = 0.25,
    reduce: bool = True,
) -> float | np.ndarray:
    """Strictly consistent Fissler-Ziegel (2016) joint score for ``(VaR_alpha, CVaR_alpha)``.

    Exact correspondence to Fissler & Ziegel (2016, Thm. 5.2) / Nolde & Ziegel (2017):
    Let ``RU(v, y) = v + (y - v)^+ / (1 - alpha)``, ``G2_cal(c) = 1 - exp(-c)`` (strictly
    increasing ``G2(c) = G2_cal'(c) = exp(-c) > 0`` and strictly CONCAVE ``G2_cal''(c) = -exp(-c) < 0``).
    This function implements the negatively-oriented score (negative of Nolde-Ziegel's convex form):
        S(v, c; y) = gamma1 * L_alpha(v; y) + G2_cal(c) + G2(c) * (RU(v, y) - c).
    Two-line strict-consistency verification:
      1) dE[S]/dc = G2_cal''(c) * (E[RU] - c) = -exp(-c) * (E[RU] - c) = 0  <=>  c = E[RU(v, Y)],
         with d^2E[S]/dc^2 = +exp(-c) > 0  => unique minimum!
      2) dE[S]/dv = (F(v) - alpha) * [gamma1 + exp(-c)/(1 - alpha)] = 0  <=>  F(v) = alpha,
         with positive bracket  => unique minimum at (v*, c*) = (VaR_alpha, CVaR_alpha)!
    Note: not 0-homogeneous (comparable only at identical alpha and Y scale in [0, 1]),
    and curvature decays as exp(-c) at high CVaR, while remaining smooth and bounded even
    with point atoms at Y=0 and Y=1.
    """
    y_a = np.asarray(y, dtype=np.float64)
    v_a = np.asarray(v, dtype=np.float64)
    c_a = np.asarray(c, dtype=np.float64)

    pinball = np.where(y_a <= v_a, (1.0 - alpha) * (v_a - y_a), alpha * (y_a - v_a))
    ru_surrogate = v_a + (1.0 / (1.0 - alpha)) * np.maximum(y_a - v_a, 0.0)

    exp_neg_c = np.exp(-np.clip(c_a, -20.0, 20.0))
    psi_c = 1.0 - exp_neg_c
    score_i = gamma1 * pinball + psi_c + exp_neg_c * (ru_surrogate - c_a)

    if not reduce:
        return score_i
    if weights is None:
        return float(np.mean(score_i))
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return float("nan")
    return float(np.sum(w * score_i) / w_sum)


def out_of_sample_fissler_ziegel_score(
    v_hat: float,
    c_hat: float,
    y_eval: np.ndarray,
    weights_eval: np.ndarray | None = None,
    alpha: float = 0.99,
    gamma1: float = 0.25,
) -> float:
    """Out-of-sample Fissler-Ziegel (2016) joint score on an independent held-out sample (audit L4 F9).

    Strict consistency of the Fissler-Ziegel score (Invariant I3) holds for ``E_F[S(v_hat, c_hat; Y)]``
    where ``Y ~ F`` is independent of the sample used to estimate ``(v_hat, c_hat)``. Scoring on the
    estimation sample itself is optimistically biased and proposal-dependent.
    """
    return float(
        fissler_ziegel_score(
            v_hat, c_hat, np.asarray(y_eval, dtype=np.float64),
            alpha=alpha, weights=weights_eval, gamma1=gamma1, reduce=True,
        )
    )


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    """Exact self-normalized importance-weighted empirical quantile."""
    y = np.asarray(values, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    total_w = float(w.sum())
    if y.size == 0 or total_w <= 0.0:
        return float("nan")
    order = np.argsort(y, kind="mergesort")
    y_s = y[order]
    cdf = np.cumsum(w[order]) / total_w
    idx = int(np.searchsorted(cdf, quantile, side="left"))
    idx = min(max(idx, 0), y_s.size - 1)
    return float(y_s[idx])


def _exact_mfis_var_and_mono_violation(
    y_lf: np.ndarray,
    y_hf: np.ndarray,
    xi: np.ndarray,
    p_hf: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> tuple[float, float]:
    """Exact O(n log n) step-CDF VaR_alpha for Hansen-Hurwitz MFIS + monotonization violation (A26).

    The MFIS empirical CDF is piecewise constant with jumps at ``y_lf`` (mass ``w_i * (1 - xi_i/p_i)``)
    and at ``y_hf[xi]`` (mass ``w_i * (xi_i/p_i)``), summing identically to ``sum(w)``.
    """
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0 or y_lf.size == 0:
        return float("nan"), 0.0

    hh = xi / p_hf
    hf_mask = xi > 0.5
    pts_lf = y_lf
    mass_lf = weights * (1.0 - hh)
    if np.any(hf_mask):
        pts = np.concatenate([pts_lf, y_hf[hf_mask]])
        masses = np.concatenate([mass_lf, weights[hf_mask] * hh[hf_mask]])
    else:
        pts = pts_lf
        masses = mass_lf

    order = np.argsort(pts, kind="mergesort")
    pts_s = pts[order]
    masses_s = masses[order]

    # Collapse identical coordinates so step jumps are evaluated at unique atoms
    uniq_pts, first_idx = np.unique(pts_s, return_index=True)
    if uniq_pts.size == pts_s.size:
        uniq_masses = masses_s
    else:
        uniq_masses = np.add.reduceat(masses_s, first_idx)

    cdf_raw = np.cumsum(uniq_masses) / w_sum
    # Monotonization violation diagnostic: sum_j max(0, F_raw(v_j) - F_raw(v_{j+1})) (A26)
    if cdf_raw.size > 1:
        mono_viol = float(np.sum(np.maximum(0.0, cdf_raw[:-1] - cdf_raw[1:])))
    else:
        mono_viol = 0.0

    cdf_mono = np.clip(np.maximum.accumulate(cdf_raw), 0.0, 1.0)
    idx = int(np.searchsorted(cdf_mono, alpha, side="left"))
    idx = min(max(idx, 0), uniq_pts.size - 1)
    return float(uniq_pts[idx]), mono_viol


@dataclass(frozen=True)
class ElicitableRiskEstimate:
    """Complete Invariant-I3 / I5 risk report for an importance-sampled or MFIS run."""

    alpha: float
    var_alpha: float
    cvar_alpha: float
    prob_collapse: float
    mean_loss: float
    fz_score: float
    ess_total: float
    ess_tail: float
    psis_k_hat: float
    psis_reliable: bool
    cvar_se: float
    ci95_low: float
    ci95_high: float
    collapse_pinned: bool
    compute_cost_units: float = 0.0
    # Batch I (A24, A26, G11') diagnostics — canonical cvar_alpha stays raw unbiased
    cvar_alpha_raw: float = float("nan")
    cvar_alpha_proj: float = float("nan")
    n_negative_excess_cv: int = 0
    min_excess_cv: float = 0.0
    mono_violation: float = 0.0
    var_hh_term: float = 0.0
    p_hf_min: float = 1.0
    psis_k_hat_mle: float = float("nan")
    max_over_mean_w: float = float("nan")
    analytic_w_max: float = float("nan")
    cvar_env_low: float = float("nan")
    cvar_env_high: float = float("nan")


def estimate_elicitable_tail_risk(
    y: np.ndarray,
    weights: np.ndarray,
    collapsed: np.ndarray | None = None,
    alpha: float = 0.99,
    apply_psis: bool = False,
    n_bootstrap: int = 200,
    compute_cost_units: float = 0.0,
    seed: int = 0,
    analytic_w_max: float | None = None,
    eval_y: np.ndarray | None = None,
    eval_weights: np.ndarray | None = None,
) -> ElicitableRiskEstimate:
    """Estimate ``(VaR_alpha, CVaR_alpha)`` via Rockafellar-Uryasev SNIS + diagnostics.

    Pass an independent held-out sample ``(eval_y, eval_weights)`` to compute an unbiased
    out-of-sample Fissler-Ziegel score (audit L4 F9 / Invariant I3); omitting it falls back
    to the in-sample diagnostic score.
    """
    y_a = np.asarray(y, dtype=np.float64)
    w_raw = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    psis_res = psis_smooth(w_raw, analytic_w_max=analytic_w_max)
    w = psis_res.weights if apply_psis else w_raw

    w_sum = float(w.sum())
    if y_a.size == 0 or w_sum <= 0.0:
        return ElicitableRiskEstimate(
            alpha=alpha, var_alpha=float("nan"), cvar_alpha=float("nan"),
            prob_collapse=float("nan"), mean_loss=float("nan"), fz_score=float("nan"),
            ess_total=0.0, ess_tail=0.0, psis_k_hat=psis_res.k_hat,
            psis_reliable=False, cvar_se=float("nan"), ci95_low=float("nan"),
            ci95_high=float("nan"), collapse_pinned=False, compute_cost_units=compute_cost_units,
            psis_k_hat_mle=psis_res.k_hat_mle, max_over_mean_w=psis_res.max_over_mean_w,
            analytic_w_max=float("nan") if analytic_w_max is None else float(analytic_w_max),
        )

    v_hat = weighted_quantile(y_a, w, alpha)
    excess = np.maximum(y_a - v_hat, 0.0)
    c_hat = float(v_hat + (1.0 / (1.0 - alpha)) * (np.sum(w * excess) / w_sum))
    c_proj = float(np.clip(c_hat, v_hat, 1.0))

    coll_mask = (y_a >= 0.999) if collapsed is None else np.asarray(collapsed, dtype=bool)
    p_coll = float(np.sum(w * coll_mask.astype(np.float64)) / w_sum)
    mean_loss = float(np.sum(w * y_a) / w_sum)
    if eval_y is not None:
        fz = out_of_sample_fissler_ziegel_score(v_hat, c_hat, eval_y, eval_weights, alpha=alpha)
    else:
        fz = float(fissler_ziegel_score(v_hat, c_hat, y_a, alpha=alpha, weights=w))

    ess_tot = ess(w)
    tail_mask = y_a > v_hat
    ess_tl = ess(w[tail_mask]) if np.any(tail_mask) else 0.0

    # Nonparametric Poisson bootstrap re-estimating v_b inside every replicate
    rng = np.random.default_rng(seed)
    n = y_a.size
    boot_cvars = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        mult = rng.poisson(1.0, size=n).astype(np.float64)
        wb = w * mult
        wb_sum = float(wb.sum())
        if wb_sum <= 0.0:
            boot_cvars[b] = c_hat
            continue
        vb = weighted_quantile(y_a, wb, alpha)
        boot_cvars[b] = vb + (1.0 / (1.0 - alpha)) * float(np.sum(wb * np.maximum(y_a - vb, 0.0)) / wb_sum)

    se = float(np.std(boot_cvars, ddof=1)) if n_bootstrap > 1 else 0.0
    ci_lo, ci_hi = np.percentile(boot_cvars, [2.5, 97.5])

    return ElicitableRiskEstimate(
        alpha=alpha,
        var_alpha=v_hat,
        cvar_alpha=c_hat,
        prob_collapse=p_coll,
        mean_loss=mean_loss,
        fz_score=fz,
        ess_total=ess_tot,
        ess_tail=ess_tl,
        psis_k_hat=psis_res.k_hat,
        psis_reliable=psis_res.reliable,
        cvar_se=se,
        ci95_low=float(ci_lo),
        ci95_high=float(ci_hi),
        collapse_pinned=bool((1.0 - alpha) < p_coll),
        compute_cost_units=compute_cost_units,
        cvar_alpha_raw=c_hat,
        cvar_alpha_proj=c_proj,
        n_negative_excess_cv=0,
        min_excess_cv=0.0,
        mono_violation=0.0,
        var_hh_term=0.0,
        p_hf_min=1.0,
        psis_k_hat_mle=psis_res.k_hat_mle,
        max_over_mean_w=psis_res.max_over_mean_w,
        analytic_w_max=float("nan") if analytic_w_max is None else float(analytic_w_max),
    )


def estimate_mfis_tail_risk(
    y_lf: np.ndarray,
    y_hf: np.ndarray,
    hf_queried: np.ndarray,
    p_hf: np.ndarray,
    weights: np.ndarray,
    collapsed_hf: np.ndarray | None = None,
    p_collapse_lf: np.ndarray | None = None,
    alpha: float = 0.99,
    apply_psis: bool = False,
    n_bootstrap: int = 200,
    compute_cost_units: float = 0.0,
    seed: int = 0,
    analytic_w_max: float | None = None,
    q_err_bound: np.ndarray | None = None,
    loss_err_bound: np.ndarray | None = None,
    eval_y: np.ndarray | None = None,
    eval_weights: np.ndarray | None = None,
) -> ElicitableRiskEstimate:
    """Two-phase randomized-fidelity Horvitz-Thompson difference CVaR estimator (audit L3 F15 / L4 F7).

    Uses the two-phase Poisson-sampling difference control variate:
      ``g_hat_i = g(y_LF_i) + (xi_i / p_HF_i) * (g(y_HF_i) - g(y_LF_i))``
    Conditioning on ``F = sigma(all omega, all y_LF, prior xi)`` with fixed threshold ``v``
    and unnormalized weights, ``E[xi_i / p_HF_i | F] == 1`` identically (zero surrogate bias).
    Because ``v_hat`` is estimated from the monotonized signed-mass empirical CDF and the
    estimator is self-normalized by ``sum(w)``, the resulting ``(v_hat, c_hat)`` is consistent
    with ``O(1/n)`` finite-sample SNIS/plug-in bias (not exact finite-sample unbiasedness).
    When Tier-A deterministic fallback sets ``p_HF_i = 1.0`` and ``xi_i = 1``, that draw
    contributes exact ``g(y_HF_i)`` with zero randomization variance.

    Conformal envelopes (audit L3 F14): prefer ``loss_err_bound`` (additive bound directly in
    loss space ``[clip(y_lf - q_loss, 0, 1), clip(y_lf + q_loss, 0, 1)]``). ``q_err_bound`` is
    retained only for backward-compatible response-scale sensitivity diagnostics.
    """
    yl = np.asarray(y_lf, dtype=np.float64)
    yh = np.asarray(y_hf, dtype=np.float64)
    xi = np.asarray(hf_queried, dtype=bool).astype(np.float64)
    ph = np.clip(np.asarray(p_hf, dtype=np.float64), 1e-4, 1.0)
    w_raw = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    psis_res = psis_smooth(w_raw, analytic_w_max=analytic_w_max)
    w = psis_res.weights if apply_psis else w_raw
    w_sum = float(w.sum())

    if yl.size == 0 or w_sum <= 0.0:
        return ElicitableRiskEstimate(
            alpha=alpha, var_alpha=float("nan"), cvar_alpha=float("nan"),
            prob_collapse=float("nan"), mean_loss=float("nan"), fz_score=float("nan"),
            ess_total=0.0, ess_tail=0.0, psis_k_hat=psis_res.k_hat,
            psis_reliable=False, cvar_se=float("nan"), ci95_low=float("nan"),
            ci95_high=float("nan"), collapse_pinned=False, compute_cost_units=compute_cost_units,
        )

    # Step 1: Exact O(n log n) MFIS step-CDF for VaR_alpha + monotonization diagnostic (A26)
    v_hat, mono_viol = _exact_mfis_var_and_mono_violation(yl, yh, xi, ph, w, alpha)

    # Step 2: Unbiased Rockafellar-Uryasev excess control variate at v_hat (A24)
    ex_lf = np.maximum(yl - v_hat, 0.0)
    ex_hf = np.maximum(yh - v_hat, 0.0)
    hh = xi / ph
    ex_cv = ex_lf + hh * (ex_hf - ex_lf)
    c_raw = float(v_hat + (1.0 / (1.0 - alpha)) * (np.sum(w * ex_cv) / w_sum))
    # Convex-set projection onto [v_hat, 1.0] (cannot increase MSE; reported alongside raw!)
    c_proj = float(np.clip(c_raw, v_hat, 1.0))

    n_neg_ex = int(np.sum(ex_cv < -1e-12))
    min_ex = float(np.min(ex_cv))
    # Unbiased estimate of the inner Hansen-Hurwitz variance term (restricted to randomized draws p_i < 1):
    # E[xi_i * (1 - p_i) / p_i^2 * Delta_i^2 | F] = (1 - p_i) / p_i * Delta_i^2
    delta_ex = ex_hf - ex_lf
    var_hh = float(
        np.sum((w ** 2) * xi * ((1.0 - ph) / (ph ** 2)) * (delta_ex ** 2))
        / ((w_sum ** 2) * ((1.0 - alpha) ** 2))
    )

    # Mean loss & collapse probability via the same unbiased difference estimator
    mean_cv = yl + hh * (yh - yl)
    mean_loss = float(np.sum(w * mean_cv) / w_sum)

    coll_l = (yl >= 0.95).astype(np.float64) if p_collapse_lf is None else np.asarray(p_collapse_lf, dtype=np.float64)
    coll_h = (yh >= 0.999).astype(np.float64) if collapsed_hf is None else np.asarray(collapsed_hf, dtype=np.float64)
    coll_cv = coll_l + hh * (coll_h - coll_l)
    p_coll = float(np.clip(np.sum(w * coll_cv) / w_sum, 0.0, 1.0))

    # Fissler-Ziegel score: out-of-sample when held-out (eval_y, eval_weights) supplied (L4 F9)
    hf_mask = xi > 0.5
    if eval_y is not None:
        fz = out_of_sample_fissler_ziegel_score(v_hat, c_raw, eval_y, eval_weights, alpha=alpha)
    else:
        s_lf = np.asarray(fissler_ziegel_score(v_hat, c_raw, yl, alpha=alpha, reduce=False), dtype=np.float64)
        s_hf = np.zeros_like(s_lf)
        if np.any(hf_mask):
            s_hf[hf_mask] = np.asarray(
                fissler_ziegel_score(v_hat, c_raw, yh[hf_mask], alpha=alpha, reduce=False),
                dtype=np.float64,
            )
        s_cv = s_lf + hh * (s_hf - s_lf)
        fz = float(np.sum(w * s_cv) / w_sum)

    # Optional Tier-C calibrated error envelope [CVaR^-, CVaR^+]
    # Audit L3 F14: prefer additive loss-space bound ``loss_err_bound`` directly on Y in [0, 1].
    c_env_lo, c_env_hi = float("nan"), float("nan")
    if loss_err_bound is not None:
        lb = np.clip(np.asarray(loss_err_bound, dtype=np.float64), 0.0, 1.0)
        y_lo = np.where(hf_mask, yh, np.clip(yl - lb, 0.0, 1.0))
        y_hi = np.where(hf_mask, yh, np.clip(yl + lb, 0.0, 1.0))
        v_lo = weighted_quantile(y_lo, w, alpha)
        v_hi = weighted_quantile(y_hi, w, alpha)
        c_env_lo = float(v_lo + (1.0 / (1.0 - alpha)) * (np.sum(w * np.maximum(y_lo - v_lo, 0.0)) / w_sum))
        c_env_hi = float(v_hi + (1.0 / (1.0 - alpha)) * (np.sum(w * np.maximum(y_hi - v_hi, 0.0)) / w_sum))
    elif q_err_bound is not None:
        qb = np.clip(np.asarray(q_err_bound, dtype=np.float64), 0.0, 1.0)
        y_lo = np.where(hf_mask, yh, np.clip(yl * (1.0 - qb), 0.0, 1.0))
        y_hi = np.where(hf_mask, yh, np.clip(yl * (1.0 + qb), 0.0, 1.0))
        v_lo = weighted_quantile(y_lo, w, alpha)
        v_hi = weighted_quantile(y_hi, w, alpha)
        c_env_lo = float(v_lo + (1.0 / (1.0 - alpha)) * (np.sum(w * np.maximum(y_lo - v_lo, 0.0)) / w_sum))
        c_env_hi = float(v_hi + (1.0 / (1.0 - alpha)) * (np.sum(w * np.maximum(y_hi - v_hi, 0.0)) / w_sum))

    eff_w = w * np.where(hf_mask, 1.0 / ph, 1.0)
    ess_tot = ess(w)
    tail_mask = (yh > v_hat) if np.all(hf_mask) else ((yl > v_hat) | (hf_mask & (yh > v_hat)))
    ess_tl = ess(eff_w[tail_mask]) if np.any(tail_mask) else 0.0

    # Bootstrap re-estimating v_b inside every replicate so VaR uncertainty is included (A25!)
    rng = np.random.default_rng(seed)
    n = yl.size
    boot_cvars = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        mult = rng.poisson(1.0, size=n).astype(np.float64)
        wb = w * mult
        wb_sum = float(wb.sum())
        if wb_sum <= 0.0:
            boot_cvars[b] = c_raw
            continue
        vb, _ = _exact_mfis_var_and_mono_violation(yl, yh, xi, ph, wb, alpha)
        ex_b = np.maximum(yl - vb, 0.0) + hh * (np.maximum(yh - vb, 0.0) - np.maximum(yl - vb, 0.0))
        boot_cvars[b] = vb + (1.0 / (1.0 - alpha)) * float(np.sum(wb * ex_b) / wb_sum)

    se = float(np.std(boot_cvars, ddof=1)) if n_bootstrap > 1 else 0.0
    ci_lo, ci_hi = np.percentile(boot_cvars, [2.5, 97.5])

    return ElicitableRiskEstimate(
        alpha=alpha,
        var_alpha=v_hat,
        cvar_alpha=c_raw,
        prob_collapse=p_coll,
        mean_loss=mean_loss,
        fz_score=fz,
        ess_total=ess_tot,
        ess_tail=ess_tl,
        psis_k_hat=psis_res.k_hat,
        psis_reliable=psis_res.reliable,
        cvar_se=se,
        ci95_low=float(ci_lo),
        ci95_high=float(ci_hi),
        collapse_pinned=bool((1.0 - alpha) < p_coll),
        compute_cost_units=compute_cost_units,
        cvar_alpha_raw=c_raw,
        cvar_alpha_proj=c_proj,
        n_negative_excess_cv=n_neg_ex,
        min_excess_cv=min_ex,
        mono_violation=mono_viol,
        var_hh_term=var_hh,
        p_hf_min=float(np.min(ph)),
        psis_k_hat_mle=psis_res.k_hat_mle,
        max_over_mean_w=psis_res.max_over_mean_w,
        analytic_w_max=float("nan") if analytic_w_max is None else float(analytic_w_max),
        cvar_env_low=c_env_lo,
        cvar_env_high=c_env_hi,
    )
