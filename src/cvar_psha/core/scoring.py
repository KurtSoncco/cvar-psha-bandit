"""Phase 3: Elicitable (VaR, CVaR) Scoring, Diagnostics, and Multi-Fidelity IS (L4).

Enforces Invariant I3 (risk is scored only through jointly elicitable pairs via
Fissler & Ziegel 2016) and Invariant I5 (self-normalized and multi-fidelity IS
proposals are pure variance-reduction devices accompanied by ESS, tail-ESS,
Pareto-k, Pr(collapse), and bootstrap confidence intervals).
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
) -> float:
    """Strictly consistent Fissler-Ziegel (2016) joint score for ``(VaR_alpha, CVaR_alpha)``.

    Uses ``Psi(c) = 1 - exp(-c)`` (strictly increasing ``Psi'(c) = exp(-c) > 0`` and
    strictly concave ``Psi''(c) = -exp(-c) < 0`` on all of ``R``) paired with a
    non-negative pinball quantile anchor ``gamma1 * L_alpha(v; y)``. Unlike ``log(c)``
    0-homogeneous scores, this specification is smooth, bounded, and strictly proper
    on ``Y in [0, 1]`` even when ``Y`` has point atoms at ``0`` (no damage) and ``1``
    (structural collapse).

    Negatively oriented: uniquely minimized in expectation at ``(v*, c*) = (VaR_alpha, CVaR_alpha)``.
    """
    y_a = np.asarray(y, dtype=np.float64)
    v_a = np.asarray(v, dtype=np.float64)
    c_a = np.asarray(c, dtype=np.float64)

    pinball = np.where(y_a <= v_a, (1.0 - alpha) * (v_a - y_a), alpha * (y_a - v_a))
    ru_surrogate = v_a + (1.0 / (1.0 - alpha)) * np.maximum(y_a - v_a, 0.0)

    exp_neg_c = np.exp(-np.clip(c_a, -20.0, 20.0))
    psi_c = 1.0 - exp_neg_c
    score_i = gamma1 * pinball + psi_c + exp_neg_c * (ru_surrogate - c_a)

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


def estimate_elicitable_tail_risk(
    y: np.ndarray,
    weights: np.ndarray,
    collapsed: np.ndarray | None = None,
    alpha: float = 0.99,
    apply_psis: bool = False,
    n_bootstrap: int = 200,
    compute_cost_units: float = 0.0,
    seed: int = 0,
) -> ElicitableRiskEstimate:
    """Estimate ``(VaR_alpha, CVaR_alpha)`` via Rockafellar-Uryasev SNIS + diagnostics."""
    y_a = np.asarray(y, dtype=np.float64)
    w_raw = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    psis_res = psis_smooth(w_raw)
    w = psis_res.weights if apply_psis else w_raw

    w_sum = float(w.sum())
    if y_a.size == 0 or w_sum <= 0.0:
        return ElicitableRiskEstimate(
            alpha=alpha, var_alpha=float("nan"), cvar_alpha=float("nan"),
            prob_collapse=float("nan"), mean_loss=float("nan"), fz_score=float("nan"),
            ess_total=0.0, ess_tail=0.0, psis_k_hat=psis_res.k_hat,
            psis_reliable=False, cvar_se=float("nan"), ci95_low=float("nan"),
            ci95_high=float("nan"), collapse_pinned=False, compute_cost_units=compute_cost_units,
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
    fz = fissler_ziegel_score(v_hat, c_hat, y_a, alpha=alpha, weights=w)

    ess_tot = ess(w)
    tail_mask = y_a > v_hat
    ess_tl = ess(w[tail_mask]) if np.any(tail_mask) else 0.0

    # Nonparametric multinomial / Poisson bootstrap on importance-weighted draws (Invariant I5)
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
    )


def _crossfit_horvitz_thompson_cv(
    g_lf: np.ndarray,
    g_hf: np.ndarray,
    xi: np.ndarray,
    ph: np.ndarray,
    w: np.ndarray,
    enable_crossfit: bool,
) -> np.ndarray:
    """Exact unbiased Horvitz-Thompson difference or 2-fold cross-fitted regression CV.

    For any out-of-fold coefficient ``beta_(-f)`` independent of ``xi_i`` given ``omega_i``:
      ``E[ beta_(-f) * g_LF_i + (xi_i / p_i) * (g_HF_i - beta_(-f) * g_LF_i) | omega_i ] == g_HF_i``.
    """
    if not enable_crossfit:
        return g_lf + (xi / ph) * (g_hf - g_lf)

    n = g_lf.size
    q_mask = xi > 0.5
    if int(np.sum(q_mask)) < 16:
        return g_lf + (xi / ph) * (g_hf - g_lf)

    fold0 = (np.arange(n) % 2) == 0
    fold1 = ~fold0

    def _fit_fold_beta(train_mask: np.ndarray) -> float:
        idx = np.flatnonzero(train_mask & q_mask)
        if idx.size < 6:
            return 1.0
        xl = g_lf[idx]
        xh = g_hf[idx]
        # Conditional HT variance weight w_i^2 * (1 - p_i) / p_i^2 with 95th-pct winsorization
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

    b_for_1 = _fit_fold_beta(fold0)
    b_for_0 = _fit_fold_beta(fold1)
    beta_vec = np.where(fold0, b_for_0, b_for_1)
    return beta_vec * g_lf + (xi / ph) * (g_hf - beta_vec * g_lf)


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
) -> ElicitableRiskEstimate:
    """Self-normalized (Hájek) Multi-Fidelity Importance Sampling (MFIS) CVaR estimator.

    Combines the Peherstorfer-Willcox difference / 2-fold cross-fitted regression
    control variate with Hájek propensity normalization ``sum(w_i * xi_i / p_HF_i)``
    so heavy-tailed importance weights never push bounded loss estimates above 1.0,
    while preserving exact consistency and variance reduction (Invariant I5).
    """
    yl = np.asarray(y_lf, dtype=np.float64)
    yh = np.asarray(y_hf, dtype=np.float64)
    xi = np.asarray(hf_queried, dtype=bool).astype(np.float64)
    ph = np.clip(np.asarray(p_hf, dtype=np.float64), 1e-4, 1.0)
    w_raw = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    psis_res = psis_smooth(w_raw)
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

    w_ht = w * (xi / ph)
    w_ht_sum = float(w_ht.sum())
    ht_norm = w_ht_sum if w_ht_sum > 1e-12 else w_sum

    # Step 1: Estimate VaR_alpha by minimizing the smooth Rockafellar-Uryasev MFIS objective
    # R(v) = v + (1 / (1 - alpha)) * E_MFIS[(Y - v)_+] on [0, y_upper]
    cand_v = np.linspace(0.0, max(y_upper, 1e-6), 251)
    ex_lf_grid = np.maximum(yl[:, None] - cand_v[None, :], 0.0)
    ex_hf_grid = np.maximum(yh[:, None] - cand_v[None, :], 0.0)
    mean_ex_grid = (
        np.sum(w[:, None] * ex_lf_grid, axis=0) / w_sum
        + np.sum(w_ht[:, None] * (ex_hf_grid - ex_lf_grid), axis=0) / ht_norm
    )
    ru_grid = cand_v + (1.0 / (1.0 - alpha)) * np.maximum(mean_ex_grid, 0.0)
    idx_v = int(np.argmin(ru_grid))
    v_hat = float(cand_v[idx_v])

    # Step 2: Hájek difference or 2-fold cross-fitted regression control variate at v_hat
    ex_hf = np.maximum(yh - v_hat, 0.0)
    ex_lf = np.maximum(yl - v_hat, 0.0)
    q_mask = xi > 0.5
    if crossfit_cv_beta and int(np.sum(q_mask)) >= 16:
        v_lf_hat = weighted_quantile(yl, w, alpha)
        z_lf_tail = np.maximum(yl - v_lf_hat, 0.0)
        n = yl.size
        fold0 = (np.arange(n) % 2) == 0

        def _fit_fold_beta(train_mask: np.ndarray) -> float:
            idx = np.flatnonzero(train_mask & q_mask)
            if idx.size < 6:
                return 1.0
            xl = z_lf_tail[idx]
            xh = ex_hf[idx]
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

        b_for_1 = _fit_fold_beta(fold0)
        b_for_0 = _fit_fold_beta(~fold0)
        beta_vec = np.where(fold0, b_for_0, b_for_1)
        g_base = beta_vec * z_lf_tail
        mean_ex = float(np.sum(w * g_base) / w_sum + np.sum(w_ht * (ex_hf - g_base)) / ht_norm)
        ex_pseudo = g_base + (w_sum / ht_norm) * (xi / ph) * (ex_hf - g_base)
    else:
        mean_ex = float(np.sum(w * ex_lf) / w_sum + np.sum(w_ht * (ex_hf - ex_lf)) / ht_norm)
        ex_pseudo = ex_lf + (w_sum / ht_norm) * (xi / ph) * (ex_hf - ex_lf)

    c_raw = float(v_hat + (1.0 / (1.0 - alpha)) * max(mean_ex, 0.0))
    c_hat = float(np.clip(c_raw, v_hat, y_upper)) if is_unit_loss else max(v_hat, c_raw)

    # Mean loss & collapse probability via Hájek-normalized control variate
    if crossfit_cv_beta and int(np.sum(q_mask)) >= 16:
        mean_cv = _crossfit_horvitz_thompson_cv(yl, yh, xi, ph, w, enable_crossfit=True)
        mean_loss_raw = float(np.sum(w * yl) / w_sum + np.sum(w_ht * (yh - yl)) / ht_norm)
        _ = mean_cv
    else:
        mean_loss_raw = float(np.sum(w * yl) / w_sum + np.sum(w_ht * (yh - yl)) / ht_norm)
    mean_loss = float(np.clip(mean_loss_raw, 0.0, y_upper)) if is_unit_loss else mean_loss_raw

    coll_l = (yl >= 0.95).astype(np.float64) if p_collapse_lf is None else np.asarray(p_collapse_lf, dtype=np.float64)
    coll_h = (yh >= 0.999).astype(np.float64) if collapsed_hf is None else np.asarray(collapsed_hf, dtype=np.float64)
    p_coll = float(np.clip(np.sum(w * coll_l) / w_sum + np.sum(w_ht * (coll_h - coll_l)) / ht_norm, 0.0, 1.0))

    # Hájek-normalized MFIS Fissler-Ziegel score estimate
    s_lf = np.array([fissler_ziegel_score(v_hat, c_hat, yl[i : i + 1], alpha=alpha) for i in range(len(yl))])
    s_hf = np.zeros_like(s_lf)
    hf_idx = np.flatnonzero(q_mask)
    for i in hf_idx:
        s_hf[i] = fissler_ziegel_score(v_hat, c_hat, yh[i : i + 1], alpha=alpha)
    fz = float(np.sum(w * s_lf) / w_sum + np.sum(w_ht * (s_hf - s_lf)) / ht_norm)

    eff_w = w * np.where(q_mask, 1.0 / ph, 1.0)
    ess_tot = ess(w)
    tail_mask = (yh > v_hat) if np.all(q_mask) else ((yl > v_hat) | (q_mask & (yh > v_hat)))
    ess_tl = ess(eff_w[tail_mask]) if np.any(tail_mask) else 0.0

    rng = np.random.default_rng(seed)
    n = yl.size
    boot_cvars = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        mult = rng.poisson(1.0, size=n).astype(np.float64)
        wb = w * mult
        wb_sum = float(wb.sum())
        if wb_sum <= 0.0:
            boot_cvars[b] = c_hat
            continue
        cb = v_hat + (1.0 / (1.0 - alpha)) * max(float(np.sum(wb * ex_pseudo) / wb_sum), 0.0)
        boot_cvars[b] = float(np.clip(cb, v_hat, y_upper)) if is_unit_loss else max(v_hat, cb)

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
    )
