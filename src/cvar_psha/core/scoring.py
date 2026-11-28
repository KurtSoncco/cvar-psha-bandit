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

    v_hat = weighted_quantile(y_a, w, alpha)
    excess = np.maximum(y_a - v_hat, 0.0)
    c_hat = float(v_hat + (1.0 / (1.0 - alpha)) * (np.sum(w * excess) / w_sum))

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
) -> ElicitableRiskEstimate:
    """Exact unbiased Multi-Fidelity Importance Sampling (MFIS) CVaR estimator.

    Uses the Peherstorfer-Willcox / Hansen-Hurwitz difference control variate:
      ``g_hat_i = g(y_LF_i) + (xi_i / p_HF_i) * (g(y_HF_i) - g(y_LF_i))``
    where ``xi_i = 1{HF queried on sample i} ~ Bernoulli(p_HF_i)``. Because
    ``E[xi_i / p_HF_i | omega_i] == 1``, surrogate error never biases the risk!
    """
    yl = np.asarray(y_lf, dtype=np.float64)
    yh = np.asarray(y_hf, dtype=np.float64)
    xi = np.asarray(hf_queried, dtype=bool).astype(np.float64)
    ph = np.clip(np.asarray(p_hf, dtype=np.float64), 1e-4, 1.0)
    w_raw = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    psis_res = psis_smooth(w_raw)
    w = psis_res.weights if apply_psis else w_raw
    w_sum = float(w.sum())

    # Step 1: Estimate VaR_alpha using MFIS-corrected empirical CDF on [0, 1]
    # (Never use unweighted quantiles of tilted draws, whose bulk already sits in the tail!)
    cand_v = np.linspace(0.0, 1.0, 251)
    ind_lf = (yl[:, None] <= cand_v[None, :]).astype(np.float64)
    ind_hf = (yh[:, None] <= cand_v[None, :]).astype(np.float64)
    cdf_mfis = np.clip(
        np.sum(w[:, None] * (ind_lf + (xi / ph)[:, None] * (ind_hf - ind_lf)), axis=0) / w_sum,
        0.0,
        1.0,
    )
    idx_v = int(np.clip(np.searchsorted(np.maximum.accumulate(cdf_mfis), alpha), 0, len(cand_v) - 1))
    v_hat = float(cand_v[idx_v])

    # Step 2: Unbiased Rockafellar-Uryasev excess control variate at v_hat
    ex_lf = np.maximum(yl - v_hat, 0.0)
    ex_hf = np.maximum(yh - v_hat, 0.0)
    ex_cv = ex_lf + (xi / ph) * (ex_hf - ex_lf)
    c_hat = float(v_hat + (1.0 / (1.0 - alpha)) * (np.sum(w * ex_cv) / w_sum))

    # Mean loss & collapse probability via the same unbiased difference estimator
    mean_cv = yl + (xi / ph) * (yh - yl)
    mean_loss = float(np.sum(w * mean_cv) / w_sum)

    coll_l = (yl >= 0.95).astype(np.float64) if p_collapse_lf is None else np.asarray(p_collapse_lf, dtype=np.float64)
    coll_h = (yh >= 0.999).astype(np.float64) if collapsed_hf is None else np.asarray(collapsed_hf, dtype=np.float64)
    coll_cv = coll_l + (xi / ph) * (coll_h - coll_l)
    p_coll = float(np.clip(np.sum(w * coll_cv) / w_sum, 0.0, 1.0))

    # Unbiased MFIS Fissler-Ziegel score estimate
    s_lf = np.array([fissler_ziegel_score(v_hat, c_hat, yl[i:i + 1], alpha=alpha) for i in range(len(yl))])
    s_hf = np.zeros_like(s_lf)
    hf_idx = np.flatnonzero(xi > 0.5)
    for i in hf_idx:
        s_hf[i] = fissler_ziegel_score(v_hat, c_hat, yh[i:i + 1], alpha=alpha)
    s_cv = s_lf + (xi / ph) * (s_hf - s_lf)
    fz = float(np.sum(w * s_cv) / w_sum)

    # Effective weights including inverse-probability query ratio in the tail
    eff_w = w * np.where(xi > 0.5, 1.0 / ph, 1.0)
    ess_tot = ess(w)
    tail_mask = (yh > v_hat) if np.all(xi > 0.5) else ((yl > v_hat) | ((xi > 0.5) & (yh > v_hat)))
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
        boot_cvars[b] = v_hat + (1.0 / (1.0 - alpha)) * float(np.sum(wb * ex_cv) / wb_sum)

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
