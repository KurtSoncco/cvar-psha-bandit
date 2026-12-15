"""Pareto-Smoothed Importance Sampling (PSIS) with Zhang & Stephens (2009) GPD fit.

Vehtari, A., Gelman, A., & Gabry, J. (2024). Pareto smoothed importance
sampling. Journal of Machine Learning Research, 25(72), 1-58.
Zhang, J., & Stephens, M. A. (2009). A new and efficient estimation method for
the generalized Pareto distribution. Technometrics, 51(3), 316-325.

Upgraded per Claude xhigh audit (Batch I / G11'):
  - Implements the Zhang & Stephens (2009) empirical-Bayes GPD shape estimator
    ``k_hat_zs`` (matching Stan/ArviZ/loo) alongside plain scipy MLE ``k_hat_mle``.
  - ``k_hat`` reports the Zhang-Stephens estimate by default (lower small-sample
    bias, especially on bounded-support importance weights where true k < 0).
  - Supports an explicit analytic weight-bound certificate ``max(w)/mean(w) <= W_max``
    when ``analytic_w_max`` is supplied (Gate G11').
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PSISResult:
    weights: np.ndarray
    k_hat: float
    n_tail: int
    reliable: bool
    k_hat_mle: float = float("nan")
    max_over_mean_w: float = float("nan")
    analytic_bound_ok: bool = True


def _gpd_fit_zhang_stephens(exceedances: np.ndarray, min_grid_pts: int = 30) -> tuple[float, float]:
    """Zhang & Stephens (2009) empirical-Bayes GPD fit (k_hat, sigma_hat) on positive exceedances.

    Matches the algorithm in Vehtari et al. (2024) Appendix H (used in ArviZ / loo):
    integrates the profile log-likelihood over theta = -k / sigma on a quantile-anchored
    grid with data-driven prior, then recovers k_hat and sigma_hat analytically.
    """
    x = np.sort(np.asarray(exceedances, dtype=np.float64))
    n = x.size
    if n < 5 or x[-1] <= 1e-15:
        return 0.0, max(float(np.mean(x)), 1e-12)

    m_grid = int(min_grid_pts + math.floor(math.sqrt(n)))
    q25 = max(float(x[int(math.floor(n / 4.0 + 0.5)) - 1]), 1e-12)
    x_max = float(x[-1])

    j = np.arange(1, m_grid + 1, dtype=np.float64)
    # Zhang-Stephens prior grid for theta = -k / sigma
    theta = (1.0 / x_max) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * q25)
    # Guard against 1 - theta * x <= 0
    valid = (1.0 - theta[:, None] * x[None, :]).min(axis=1) > 1e-12
    if not np.any(valid):
        return 0.0, max(float(np.mean(x)), 1e-12)
    theta = theta[valid]

    # GPD in Vehtari's convention (k > 0 = heavy tail), Vehtari et al. PSIS Eq. 4
    # (".../2015 - Vehtari - Pareto Smoothed Importance Sampling.md#L47"):
    # with theta = -k/sigma, 1 + k*x/sigma = 1 - theta*x, and the profile MLE is
    #   k(theta) = +mean(log(1 - theta*x)),  sigma(theta) = -k(theta)/theta > 0,
    #   l(theta) = -n * (log sigma(theta) + k(theta) + 1)
    # (same signs as ArviZ/loo `gpdfit`). The previous code negated k, which made
    # sigma < 0 (clamped to 1e-12) and k_hat <= 0.34 for every input.
    log1m = np.log(1.0 - theta[:, None] * x[None, :])          # (G, n)
    k_grid = np.mean(log1m, axis=1)                            # (G,)
    # Handle theta -> 0 smoothly: -k/theta -> mean(x)
    sigma_grid = np.where(np.abs(theta) > 1e-12, -k_grid / theta, float(np.mean(x)))
    sigma_grid = np.maximum(sigma_grid, 1e-300)
    prof_ll = -n * (np.log(sigma_grid) + k_grid + 1.0)
    # Posterior weights over grid
    w_post = np.exp(prof_ll - np.max(prof_ll))
    w_post /= np.sum(w_post)
    theta_hat = float(np.sum(w_post * theta))

    k_raw = float(np.mean(np.log(np.maximum(1.0 - theta_hat * x, 1e-300))))
    sigma_hat = float(-k_raw / theta_hat) if abs(theta_hat) > 1e-12 else float(np.mean(x))
    # Vehtari et al. (2024) small-sample shrinkage toward 0.5 with prior weight 10
    k_hat = (n * k_raw + 10.0 * 0.5) / (n + 10.0)
    return float(k_hat), max(float(sigma_hat), 1e-12)


def psis_smooth(
    raw_weights: np.ndarray,
    min_tail: int = 5,
    analytic_w_max: float | None = None,
) -> PSISResult:
    """Pareto-smooth the upper tail of nonnegative importance weights using Zhang-Stephens GPD."""
    w = np.asarray(raw_weights, dtype=float).copy()
    s = w.size
    mean_w = float(np.mean(w)) if s > 0 else 0.0
    max_over_mean = float(np.max(w) / mean_w) if mean_w > 0.0 else float("nan")
    bound_ok = True if (analytic_w_max is None or not np.isfinite(max_over_mean)) else bool(max_over_mean <= analytic_w_max * (1.0 + 1e-6))

    if s < 20 or not np.any(w > 0):
        return PSISResult(
            weights=w, k_hat=float("nan"), n_tail=0, reliable=True,
            k_hat_mle=float("nan"), max_over_mean_w=max_over_mean, analytic_bound_ok=bound_ok,
        )

    m = int(min(np.ceil(0.2 * s), np.ceil(3 * np.sqrt(s))))
    if m < min_tail:
        return PSISResult(
            weights=w, k_hat=float("nan"), n_tail=0, reliable=True,
            k_hat_mle=float("nan"), max_over_mean_w=max_over_mean, analytic_bound_ok=bound_ok,
        )

    order = np.argsort(w)
    tail_idx = order[-m:]
    sorted_tail = w[tail_idx]
    u = w[order[-m - 1]] if s - m - 1 >= 0 else 0.0
    exceedances = np.clip(sorted_tail - u, 1e-12, None)

    if np.all(exceedances <= 1e-12) or np.allclose(exceedances, exceedances[0]):
        return PSISResult(
            weights=w, k_hat=0.0, n_tail=0, reliable=True,
            k_hat_mle=0.0, max_over_mean_w=max_over_mean, analytic_bound_ok=bound_ok,
        )

    # Zhang-Stephens empirical-Bayes estimator (primary) + scipy MLE (comparison)
    k_zs, sigma_zs = _gpd_fit_zhang_stephens(exceedances)
    try:
        k_mle, _loc, _sig_mle = stats.genpareto.fit(exceedances, floc=0.0)
        k_mle = float(k_mle)
    except Exception:
        k_mle = float("nan")

    probs = (np.arange(1, m + 1) - 0.5) / m
    smoothed_exceedances = stats.genpareto.ppf(
        probs, k_zs, loc=0.0, scale=max(sigma_zs, 1e-12)
    )
    smoothed_tail = np.minimum(u + smoothed_exceedances, w.max())
    w[tail_idx] = smoothed_tail
    # Vehtari et al. PSIS: warn if k_hat > min(1 - 1/log10(S), 0.7) (Vehtari...md#L61).
    k_threshold = min(1.0 - 1.0 / math.log10(s), 0.7)
    return PSISResult(
        weights=w,
        k_hat=float(k_zs),
        n_tail=m,
        reliable=bool(k_zs < k_threshold and bound_ok),
        k_hat_mle=k_mle,
        max_over_mean_w=max_over_mean,
        analytic_bound_ok=bound_ok,
    )
