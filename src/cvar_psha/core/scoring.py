"""Phase 3: Elicitable (VaR, CVaR) Scoring, Diagnostics, and Multi-Fidelity IS (L4).

Enforces Invariant I3 (risk is scored only through jointly elicitable pairs via
Fissler & Ziegel 2016) and Invariant I5 (self-normalized and multi-fidelity IS
proposals are pure variance-reduction devices accompanied by ESS, tail-ESS,
Zhang-Stephens Pareto-k, Pr(collapse), and bootstrap confidence intervals).

Unifies:
  - Vectorized ``fissler_ziegel_score(..., reduce=False)`` with explicit Nolde-Ziegel
    concavity sign-convention proof.
  - Exact ``O(N log N)`` MFIS step-CDF on ``unique(y_lf U y_hf[xi])`` with monotonization
    diagnostic ``mono_violation = sum max(0, F(v) - F(v+))`` (A26).
  - 2-fold cross-fitted regression control variate ``beta_(-f)`` on BOTH ``CVaR`` excess
    and ``mean_loss`` (D9 fix), re-estimated jointly with ``v_b`` inside every bootstrap
    replicate (A25 + D9 fix).
  - Tier-C additive loss-space conformal envelope ``[CVaR^-, CVaR^+]`` from calibrated
    SeisGNO ``Q_hat^loss_{1-alpha}(eta)`` (F10 fix).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cvar_psha.core.estimators import ess, estimate_weighted_var_cvar, weighted_quantile_fast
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
    increasing ``G2(c) = G2_cal'(c) = exp(-c) > 0`` and strictly concave ``G2_cal''(c) = -exp(-c) < 0``).
    Negatively oriented:
        ``S(v, c; y) = gamma1 * L_alpha(v; y) + G2_cal(c) + G2(c) * (RU(v, y) - c)``,
    uniquely minimized in expectation at ``(v*, c*) = (VaR_alpha, CVaR_alpha)``.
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
    use_hajek_ht: bool = False,
) -> tuple[float, float]:
    """Exact ``O(N log N)`` step-CDF ``VaR_alpha`` for MFIS + monotonization violation (A26)."""
    w_sum = float(np.sum(weights))
    if w_sum <= 0.0 or y_lf.size == 0:
        return float("nan"), 0.0

    hh_raw = xi / p_hf
    if use_hajek_ht:
        w_ht_sum = float(np.sum(weights * hh_raw))
        scale_ht = (w_sum / w_ht_sum) if w_ht_sum > 1e-12 else 1.0
        hh = hh_raw * scale_ht
    else:
        hh = hh_raw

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

    uniq_pts, first_idx = np.unique(pts_s, return_index=True)
    if uniq_pts.size == pts_s.size:
        uniq_masses = masses_s
    else:
        uniq_masses = np.add.reduceat(masses_s, first_idx)

    cdf_raw = np.cumsum(uniq_masses) / w_sum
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
    # Extended diagnostics (A24, A26, G11', Tier-C)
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
) -> ElicitableRiskEstimate:
    """Estimate ``(VaR_alpha, CVaR_alpha)`` via Rockafellar-Uryasev SNIS + diagnostics."""
    y_a = np.asarray(y, dtype=np.float64)
    w_raw = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    psis_res = psis_smooth(w_raw, analytic_w_max=analytic_w_max)
    w = psis_res.weights if apply_psis else w_raw

    w_sum = float(w.sum())
    if y_a.size == 0 or w_sum <= 0.0:
        return ElicitableRiskEstimate(
            alpha=alpha,
            var_alpha=float("nan"),
            cvar_alpha=float("nan"),
            prob_collapse=float("nan"),
            mean_loss=float("nan"),
            fz_score=float("nan"),
            ess_total=0.0,
            ess_tail=0.0,
            psis_k_hat=psis_res.k_hat,
            psis_reliable=False,
            cvar_se=float("nan"),
            ci95_low=float("nan"),
            ci95_high=float("nan"),
            collapse_pinned=False,
            compute_cost_units=compute_cost_units,
        )

    is_unit_loss = bool(np.nanmax(y_a) <= 1.0 + 1e-5 and np.nanmin(y_a) >= -1e-5)
    if is_unit_loss:
        y_a = np.clip(y_a, 0.0, 1.0)
    v_hat = weighted_quantile(y_a, w, alpha)
    excess = np.maximum(y_a - v_hat, 0.0)
    c_raw = float(v_hat + (1.0 / (1.0 - alpha)) * (np.sum(w * excess) / w_sum))
    c_hat = float(np.clip(c_raw, v_hat, 1.0)) if is_unit_loss else max(v_hat, c_raw)

    coll_mask = (y_a >= 0.999) if collapsed is None else np.asarray(collapsed, dtype=bool)
    p_coll = float(np.sum(w * coll_mask.astype(np.float64)) / w_sum)
    mean_loss = float(np.sum(w * y_a) / w_sum)
    fz = float(fissler_ziegel_score(v_hat, c_hat, y_a, alpha=alpha, weights=w))

    ess_tot = ess(w)
    tail_mask = y_a > v_hat
    ess_tl = ess(w[tail_mask]) if np.any(tail_mask) else 0.0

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
        cb = vb + (1.0 / (1.0 - alpha)) * float(np.sum(wb * np.maximum(y_a - vb, 0.0)) / wb_sum)
        boot_cvars[b] = float(np.clip(cb, vb, 1.0)) if is_unit_loss else max(vb, cb)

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
        cvar_alpha_raw=c_raw,
        cvar_alpha_proj=c_hat,
        psis_k_hat_mle=psis_res.k_hat_mle,
        max_over_mean_w=psis_res.max_over_mean_w,
        analytic_w_max=float("nan") if analytic_w_max is None else float(analytic_w_max),
    )


def _fit_twofold_cv_beta_vec(
    x_lf: np.ndarray,
    x_hf: np.ndarray,
    q_mask: np.ndarray,
    ph: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """Fit 2-fold out-of-fold regression control-variate coefficient vector ``beta_(-f)``."""
    n = x_lf.size
    if int(np.sum(q_mask)) < 16:
        return np.ones(n, dtype=np.float64)

    fold0 = (np.arange(n) % 2) == 0

    def _fit_fold(train_mask: np.ndarray) -> float:
        idx = np.flatnonzero(train_mask & q_mask)
        if idx.size < 6:
            return 1.0
        xl = x_lf[idx]
        xh = x_hf[idx]
        vw = (w[idx] ** 2) * np.maximum(1.0 - ph[idx], 0.02) / np.maximum(ph[idx] ** 2, 1e-6)
        vw_cap = float(np.quantile(vw, 0.95))
        if vw_cap > 0.0:
            vw = np.minimum(vw, vw_cap)
        denom = float(np.sum(vw * (xl ** 2)))
        if denom <= 1e-12:
            return 1.0
        reg = 0.05 * denom
        num = float(np.sum(vw * xl * xh)) + reg * 1.0
        return float(np.clip(num / (denom + reg), 0.25, 2.25))

    b_for_1 = _fit_fold(fold0)
    b_for_0 = _fit_fold(~fold0)
    return np.where(fold0, b_for_0, b_for_1)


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
    crossfit_cv_beta: bool = False,
    analytic_w_max: float | None = None,
    q_err_bound: np.ndarray | None = None,
    q_err_is_additive: bool = True,
) -> ElicitableRiskEstimate:
    """Multi-Fidelity Importance Sampling (MFIS) CVaR estimator (A24-A26 + 2-fold CV + Tier-C).

    Combines exact ``O(N log N)`` step-CDF ``VaR_alpha`` (A26), Horvitz-Thompson / Hájek
    difference or 2-fold cross-fitted regression control variates (D9), joint bootstrap
    re-estimation of ``(v_b, beta_{b,(-f)})`` (A25 + D9), and additive loss-space Tier-C
    conformal envelopes (F10).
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
            alpha=alpha,
            var_alpha=float("nan"),
            cvar_alpha=float("nan"),
            prob_collapse=float("nan"),
            mean_loss=float("nan"),
            fz_score=float("nan"),
            ess_total=0.0,
            ess_tail=0.0,
            psis_k_hat=psis_res.k_hat,
            psis_reliable=False,
            cvar_se=float("nan"),
            ci95_low=float("nan"),
            ci95_high=float("nan"),
            collapse_pinned=False,
            compute_cost_units=compute_cost_units,
        )

    is_unit_loss = bool(
        np.nanmax(yl) <= 1.0 + 1e-5
        and np.nanmax(yh) <= 1.0 + 1e-5
        and np.nanmin(yl) >= -1e-5
        and np.nanmin(yh) >= -1e-5
    )
    if is_unit_loss:
        yl = np.clip(yl, 0.0, 1.0)
        yh = np.clip(yh, 0.0, 1.0)
    y_upper = 1.0 if is_unit_loss else float(max(np.nanmax(yl), np.nanmax(yh)))

    hh = xi / ph
    q_mask = xi > 0.5

    # Step 1: Exact O(N log N) MFIS step-CDF for VaR_alpha + monotonization diagnostic (A26)
    v_hat, mono_viol = _exact_mfis_var_and_mono_violation(yl, yh, xi, ph, w, alpha)

    # Step 2: Unbiased difference or 2-fold cross-fitted regression control variate at v_hat
    ex_lf = np.maximum(yl - v_hat, 0.0)
    ex_hf = np.maximum(yh - v_hat, 0.0)
    if crossfit_cv_beta and int(np.sum(q_mask)) >= 16:
        v_lf_hat = weighted_quantile(yl, w, alpha)
        z_lf_tail = np.maximum(yl - v_lf_hat, 0.0)
        beta_ex = _fit_twofold_cv_beta_vec(z_lf_tail, ex_hf, q_mask, ph, w)
        g_base = beta_ex * z_lf_tail
        ex_cv = g_base + hh * (ex_hf - g_base)
    else:
        ex_cv = ex_lf + hh * (ex_hf - ex_lf)

    c_raw = float(v_hat + (1.0 / (1.0 - alpha)) * (np.sum(w * ex_cv) / w_sum))
    c_proj = float(np.clip(c_raw, v_hat, y_upper)) if is_unit_loss else max(v_hat, c_raw)

    n_neg_ex = int(np.sum(ex_cv < -1e-12))
    min_ex = float(np.min(ex_cv))
    delta_ex = ex_hf - ex_lf
    var_hh = float(
        np.sum((w ** 2) * xi * ((1.0 - ph) / (ph ** 2)) * (delta_ex ** 2))
        / ((w_sum ** 2) * ((1.0 - alpha) ** 2))
    )

    # Mean loss & collapse probability — D9 fix: actually use 2-fold cross-fitted mean_cv when enabled!
    if crossfit_cv_beta and int(np.sum(q_mask)) >= 16:
        beta_m = _fit_twofold_cv_beta_vec(yl, yh, q_mask, ph, w)
        mean_cv = beta_m * yl + hh * (yh - beta_m * yl)
    else:
        mean_cv = yl + hh * (yh - yl)
    mean_loss_raw = float(np.sum(w * mean_cv) / w_sum)
    mean_loss = float(np.clip(mean_loss_raw, 0.0, y_upper)) if is_unit_loss else mean_loss_raw

    coll_l = (yl >= 0.95).astype(np.float64) if p_collapse_lf is None else np.asarray(p_collapse_lf, dtype=np.float64)
    coll_h = (yh >= 0.999).astype(np.float64) if collapsed_hf is None else np.asarray(collapsed_hf, dtype=np.float64)
    coll_cv = coll_l + hh * (coll_h - coll_l)
    p_coll = float(np.clip(np.sum(w * coll_cv) / w_sum, 0.0, 1.0))

    # Vectorized unbiased MFIS Fissler-Ziegel score estimate
    s_lf = np.asarray(fissler_ziegel_score(v_hat, c_proj, yl, alpha=alpha, reduce=False), dtype=np.float64)
    s_hf = np.zeros_like(s_lf)
    if np.any(q_mask):
        s_hf[q_mask] = np.asarray(
            fissler_ziegel_score(v_hat, c_proj, yh[q_mask], alpha=alpha, reduce=False),
            dtype=np.float64,
        )
    s_cv = s_lf + hh * (s_hf - s_lf)
    fz = float(np.sum(w * s_cv) / w_sum)

    # Tier-C deterministic calibrated error envelope [CVaR^-, CVaR^+] (F10 fix: additive loss bounds by default!)
    c_env_lo, c_env_hi = float("nan"), float("nan")
    if q_err_bound is not None:
        qb = np.clip(np.asarray(q_err_bound, dtype=np.float64), 0.0, 1.0)
        if q_err_is_additive:
            y_lo = np.where(q_mask, yh, np.clip(yl - qb, 0.0, 1.0))
            y_hi = np.where(q_mask, yh, np.clip(yl + qb, 0.0, 1.0))
        else:
            y_lo = np.where(q_mask, yh, np.clip(yl * (1.0 - qb), 0.0, 1.0))
            y_hi = np.where(q_mask, yh, np.clip(yl * (1.0 + qb), 0.0, 1.0))
        v_lo = weighted_quantile(y_lo, w, alpha)
        v_hi = weighted_quantile(y_hi, w, alpha)
        c_env_lo = float(np.clip(v_lo + (1.0 / (1.0 - alpha)) * (np.sum(w * np.maximum(y_lo - v_lo, 0.0)) / w_sum), 0.0, 1.0))
        c_env_hi = float(np.clip(v_hi + (1.0 / (1.0 - alpha)) * (np.sum(w * np.maximum(y_hi - v_hi, 0.0)) / w_sum), 0.0, 1.0))

    eff_w = w * np.where(q_mask, 1.0 / ph, 1.0)
    ess_tot = ess(w)
    tail_mask = (yh > v_hat) if np.all(q_mask) else ((yl > v_hat) | (q_mask & (yh > v_hat)))
    ess_tl = ess(eff_w[tail_mask]) if np.any(tail_mask) else 0.0

    # A25 + D9 fix: Bootstrap re-estimating (v_b, beta_{b,(-f)}) inside every replicate!
    rng = np.random.default_rng(seed)
    n = yl.size
    boot_cvars = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        mult = rng.poisson(1.0, size=n).astype(np.float64)
        wb = w * mult
        wb_sum = float(wb.sum())
        if wb_sum <= 0.0:
            boot_cvars[b] = c_proj
            continue
        vb, _ = _exact_mfis_var_and_mono_violation(yl, yh, xi, ph, wb, alpha)
        ex_hf_b = np.maximum(yh - vb, 0.0)
        if crossfit_cv_beta and int(np.sum(q_mask & (wb > 0.0))) >= 16:
            vlf_b = weighted_quantile(yl, wb, alpha)
            zlf_b = np.maximum(yl - vlf_b, 0.0)
            beta_b = _fit_twofold_cv_beta_vec(zlf_b, ex_hf_b, q_mask, ph, wb)
            g_b = beta_b * zlf_b
            ex_b = g_b + hh * (ex_hf_b - g_b)
        else:
            ex_lf_b = np.maximum(yl - vb, 0.0)
            ex_b = ex_lf_b + hh * (ex_hf_b - ex_lf_b)
        cb_raw = vb + (1.0 / (1.0 - alpha)) * float(np.sum(wb * ex_b) / wb_sum)
        boot_cvars[b] = float(np.clip(cb_raw, vb, y_upper)) if is_unit_loss else max(vb, cb_raw)

    se = float(np.std(boot_cvars, ddof=1)) if n_bootstrap > 1 else 0.0
    ci_lo, ci_hi = np.percentile(boot_cvars, [2.5, 97.5])

    return ElicitableRiskEstimate(
        alpha=alpha,
        var_alpha=v_hat,
        cvar_alpha=c_proj,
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
