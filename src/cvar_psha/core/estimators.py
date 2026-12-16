"""Importance-weighted CVaR estimators, rolling variance, and ESS."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def importance_weight(prior_w: float, q_i: float, eps: float = 1e-12) -> float:
    return prior_w / max(q_i, eps)


def tail_reward(y: float, weight: float, v95: float) -> float:
    """Scalar bandit reward: IW tail contribution (0 below VaR)."""
    if y > v95:
        return weight * y
    return 0.0


def path_tail_reward(y: float, path_iw: float, v95: float) -> float:
    """Leaf reward for delayed-reward tree MDPs: (prod w/q) * y * 1{y>v95}."""
    return tail_reward(y, path_iw, v95)


def ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return 0.0
    s = w.sum()
    if s == 0:
        return 0.0
    return float((s * s) / np.square(w).sum())


def weighted_quantile_fast(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    """Fast self-normalized (Hájek) importance-weighted empirical quantile."""
    y = np.asarray(values, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if y.size == 0:
        return float("nan")
    total_w = float(w.sum())
    if not np.isfinite(total_w) or total_w <= 0.0:
        return float("nan")
    order = np.argsort(y)
    y_s = y[order]
    cdf = np.cumsum(w[order]) / total_w
    idx = int(np.searchsorted(cdf, float(quantile), side="left"))
    idx = min(max(idx, 0), y_s.size - 1)
    return float(y_s[idx])


def estimate_weighted_var_cvar(
    values: np.ndarray,
    weights: np.ndarray,
    alpha: float = 0.95,
) -> tuple[float, float, float, float]:
    """Estimate ``(var_hat, cvar_hat, ess_val, mean_iw)`` via Hájek VaR + Rockafellar-Uryasev."""
    alpha_f = float(alpha)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    y = np.asarray(values, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    if y.size == 0:
        return float("nan"), float("nan"), 0.0, 0.0
    w_sum = float(w.sum())
    mean_iw = float(w_sum / w.size)
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return float("nan"), float("nan"), 0.0, mean_iw
    var_hat = weighted_quantile_fast(y, w, alpha_f)
    excess = np.maximum(y - var_hat, 0.0)
    cvar_hat = float(var_hat + np.sum(w * excess) / ((1.0 - alpha_f) * w_sum))
    if np.isfinite(var_hat) and np.isfinite(cvar_hat):
        cvar_hat = max(var_hat, cvar_hat)
    ess_val = ess(w)
    return float(var_hat), float(cvar_hat), float(ess_val), float(mean_iw)


@dataclass
class OnlineCVaRTracker:
    """Track IS-weighted CVaR using estimated VaR (Hájek + Rockafellar-Uryasev).

    Reports ``"cvar"`` evaluated at the sample-estimated ``var_hat`` at level
    ``alpha`` (default ``0.95``), alongside ``"var_hat"`` and the diagnostic
    ``"true_var_cvar"`` (conditional mean above caller-supplied ``v95``).
    Uses bounded/geometric recomputation in ``current_cvar()`` and checkpoint
    evaluation in ``update()`` so 20k-step callers remain ``O(N log N)``.
    """

    v95: float
    eval_every: int = 200
    alpha: float | None = None
    budgets: list[int] = field(default_factory=list)
    cvar_estimates: list[float] = field(default_factory=list)
    var_estimates: list[float] = field(default_factory=list)
    true_var_cvar_estimates: list[float] = field(default_factory=list)
    rolling_vars: list[float] = field(default_factory=list)
    ess_values: list[float] = field(default_factory=list)

    _sum_wy: float = 0.0
    _sum_w: float = 0.0
    _all_y: list[float] = field(default_factory=list)
    _all_iw: list[float] = field(default_factory=list)
    _recompute_history: list[float] = field(default_factory=list)
    _dirty: bool = False
    _last_recompute_n: int = 0
    _cached_var_hat: float = float("nan")
    _cached_cvar_hat: float = float("nan")
    _cached_ess: float = 0.0
    _n: int = 0

    def __post_init__(self) -> None:
        self.eval_every = max(1, int(self.eval_every))
        self.alpha = 0.95 if self.alpha is None else float(self.alpha)

    def _recompute(self) -> tuple[float, float, float]:
        n = len(self._all_y)
        if n == 0:
            self._cached_var_hat = float("nan")
            self._cached_cvar_hat = float("nan")
            self._cached_ess = 0.0
            self._dirty = False
            self._last_recompute_n = 0
            return self._cached_var_hat, self._cached_cvar_hat, self._cached_ess
        y_arr = np.asarray(self._all_y, dtype=np.float64)
        iw_arr = np.asarray(self._all_iw, dtype=np.float64)
        var_hat, cvar_hat, ess_val, _ = estimate_weighted_var_cvar(
            y_arr, iw_arr, alpha=self.alpha
        )
        self._cached_var_hat = var_hat
        self._cached_cvar_hat = cvar_hat
        self._cached_ess = ess_val
        self._dirty = False
        self._last_recompute_n = n
        if np.isfinite(cvar_hat):
            self._recompute_history.append(cvar_hat)
        return var_hat, cvar_hat, ess_val

    def _current_true_var_cvar(self) -> float:
        if self._sum_w <= 0.0:
            return float("nan")
        return float(self._sum_wy / self._sum_w)

    def update(self, y: float, w: float) -> None:
        self._n += 1
        y_f = float(y)
        w_f = float(w)
        self._all_y.append(y_f)
        self._all_iw.append(w_f)
        self._dirty = True
        if y_f > self.v95:
            self._sum_wy += w_f * y_f
            self._sum_w += w_f

        if self._n % self.eval_every == 0:
            if self._dirty:
                self._recompute()
            self.budgets.append(self._n)
            self.cvar_estimates.append(self._cached_cvar_hat)
            self.var_estimates.append(self._cached_var_hat)
            self.true_var_cvar_estimates.append(self._current_true_var_cvar())
            self.rolling_vars.append(self._rolling_variance())
            self.ess_values.append(self._cached_ess)

    def current_cvar(self) -> float:
        n = len(self._all_y)
        if n == 0:
            return float("nan")
        if self._dirty:
            stride = max(1, min(self.eval_every, max(32, n // 32)))
            if self._last_recompute_n == 0 or (n - self._last_recompute_n) >= stride:
                self._recompute()
        return self._cached_cvar_hat

    def _rolling_variance(self) -> float:
        hist = np.asarray(self._recompute_history, dtype=float)
        hist = hist[np.isfinite(hist)]
        if hist.size < 2:
            return float("nan")
        window = hist[-min(len(hist), 50) :]
        return float(np.var(window, ddof=1)) if window.size >= 2 else float("nan")

    def finalize(self) -> dict[str, np.ndarray]:
        if self._n > 0:
            if not self.budgets or self.budgets[-1] != self._n:
                if self._dirty:
                    self._recompute()
                self.budgets.append(self._n)
                self.cvar_estimates.append(self._cached_cvar_hat)
                self.var_estimates.append(self._cached_var_hat)
                self.true_var_cvar_estimates.append(self._current_true_var_cvar())
                self.rolling_vars.append(self._rolling_variance())
                self.ess_values.append(self._cached_ess)
            elif self._dirty:
                self._recompute()
                self.cvar_estimates[-1] = self._cached_cvar_hat
                self.var_estimates[-1] = self._cached_var_hat
                self.true_var_cvar_estimates[-1] = self._current_true_var_cvar()
                self.rolling_vars[-1] = self._rolling_variance()
                self.ess_values[-1] = self._cached_ess
        return {
            "budget": np.asarray(self.budgets, dtype=int),
            "cvar": np.asarray(self.cvar_estimates, dtype=float),
            "var_hat": np.asarray(self.var_estimates, dtype=float),
            "true_var_cvar": np.asarray(self.true_var_cvar_estimates, dtype=float),
            "variance": np.asarray(self.rolling_vars, dtype=float),
            "ess": np.asarray(self.ess_values, dtype=float),
        }
