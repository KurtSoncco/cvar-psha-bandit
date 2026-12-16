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


def weighted_var_cvar(
    y: np.ndarray, w: np.ndarray, alpha: float
) -> tuple[float, float, float]:
    """IS estimate of (VaR_alpha, CVaR_alpha) from a weighted sample, plus its MCSE^2.

    Hong 2014 IS estimators (".../2014 - Hong - Monte Carlo Methods for
    Value-at-Risk and Conditional Value-at-Risk A Review.md#L153-L159"), with
    self-normalisation (1/n -> 1/sum w, as in core/scoring.py):
        v = inf{x : sum_{y_i <= x} w_i / sum w >= alpha}
        c = v + sum w_i (y_i - v)^+ / ((1 - alpha) sum w)
    MCSE^2: Vehtari et al. PSIS Eq. 5 (".../2015 - Vehtari - Pareto Smoothed
    Importance Sampling.md#L63") applied to the CVaR influence function
    h_i = v + (y_i - v)^+ / (1 - alpha) (Hong 2014 Thm 2.2, #L173).
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    w_sum = float(w.sum())
    if y.size == 0 or not np.isfinite(w_sum) or w_sum <= 0.0:
        return float("nan"), float("nan"), float("nan")
    order = np.argsort(y, kind="stable")
    cum = np.cumsum(w[order]) / w_sum
    j = int(min(np.searchsorted(cum, alpha * (1.0 - 1e-12), side="left"), y.size - 1))
    v = float(y[order][j])
    excess = np.maximum(y - v, 0.0)
    c = v + float(np.sum(w * excess)) / ((1.0 - alpha) * w_sum)
    h = v + excess / (1.0 - alpha)
    w_n = w / w_sum
    mcse2 = float(np.sum(w_n**2 * (h - c) ** 2))
    return v, c, mcse2


def reestimate_at_level(metrics: dict[str, np.ndarray], alpha: float) -> dict[str, np.ndarray]:
    """Recompute a tracker's checkpoint metrics with VaR estimated from the
    weighted sample at level `alpha` (no oracle threshold); see weighted_var_cvar.

    Returns a new dict: "cvar" (RU/Hong CVaR at estimated VaR), "var" (VaR
    estimate), "variance" (MCSE^2 of the CVaR estimate); the tracker's
    fixed-threshold tail mean and its MCSE^2 are kept as "tail_mean_at_v" and
    "variance_tail_mean_at_v".
    """
    y = np.asarray(metrics["samples_y"], dtype=float)
    w = np.asarray(metrics["samples_w"], dtype=float)
    budgets = np.asarray(metrics["budget"], dtype=int)
    v_out, c_out, s_out = [], [], []
    for b in budgets:
        v, c, s = weighted_var_cvar(y[:b], w[:b], alpha)
        v_out.append(v)
        c_out.append(c)
        s_out.append(s)
    out = dict(metrics)
    out["tail_mean_at_v"] = np.asarray(metrics["cvar"], dtype=float)
    out["variance_tail_mean_at_v"] = np.asarray(metrics["variance"], dtype=float)
    out["cvar"] = np.asarray(c_out, dtype=float)
    out["var"] = np.asarray(v_out, dtype=float)
    out["variance"] = np.asarray(s_out, dtype=float)
    out["alpha"] = np.asarray(alpha, dtype=float)
    return out


def replication_error(final_estimates: np.ndarray | list[float], truth: float) -> dict[str, float]:
    """Across-replication error of final estimates against a known truth:
    mean, bias, relative bias, replication variance, RMSE."""
    x = np.asarray(final_estimates, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        nan = float("nan")
        return {"mean": nan, "bias": nan, "rel_bias": nan, "rep_var": nan, "rmse": nan, "n": 0}
    return {
        "mean": float(x.mean()),
        "bias": float(x.mean() - truth),
        "rel_bias": float((x.mean() - truth) / truth),
        "rep_var": float(x.var(ddof=1)) if x.size > 1 else float("nan"),
        "rmse": float(np.sqrt(np.mean((x - truth) ** 2))),
        "n": int(x.size),
    }


@dataclass
class OnlineCVaRTracker:
    """Track an IS-weighted CVaR/tail-mean estimate, either at a fixed threshold ``v95``
    or using an online SNIS VaR estimate at level ``alpha`` (when ``v95 is None``).

    When ``v95`` is provided (fixed threshold):
        running estimate = sum(W_t * Y_t * 1{Y_t > v95}) / sum(W_t * 1{Y_t > v95}).
        Use ``reestimate_at_level(tracker.finalize(), alpha)`` to obtain VaR-estimated CVaR.
    When ``v95 is None`` (audit §6.6 — no oracle VaR during adaptation):
        online VaR ``v_hat`` is refreshed every ``var_update_every`` steps after ``var_warmup``
        samples from the method's own weighted sample via ``weighted_var_cvar(y, w, alpha)``,
        and ``current_threshold()`` / ``current_cvar()`` use that purely self-estimated level.

    "variance" is the SNIS Monte Carlo variance (MCSE^2, Vehtari et al. PSIS
    Eq. 5) of the reported estimate.
    """

    v95: float | None = None
    eval_every: int = 200
    alpha: float = 0.95
    var_update_every: int = 50
    var_warmup: int = 100
    budgets: list[int] = field(default_factory=list)
    cvar_estimates: list[float] = field(default_factory=list)
    rolling_vars: list[float] = field(default_factory=list)
    ess_values: list[float] = field(default_factory=list)

    _sum_wy: float = 0.0
    _sum_w: float = 0.0
    _all_w: list[float] = field(default_factory=list)
    _all_y: list[float] = field(default_factory=list)
    _n: int = 0
    _online_var: float = float("nan")
    _online_cvar: float = float("nan")
    _online_mcse2: float = float("nan")

    def _refresh_online_var(self) -> None:
        if self._n == 0:
            return
        y = np.asarray(self._all_y, dtype=float)
        w = np.asarray(self._all_w, dtype=float)
        v, c, s2 = weighted_var_cvar(y, w, self.alpha)
        self._online_var = v
        self._online_cvar = c
        self._online_mcse2 = s2

    def current_threshold(self) -> float:
        """Threshold ``v`` currently used for tail-reward adaptation (never oracle when ``v95 is None``)."""
        if self.v95 is not None:
            return float(self.v95)
        if np.isfinite(self._online_var):
            return float(self._online_var)
        if self._n > 0:
            y = np.asarray(self._all_y, dtype=float)
            w = np.asarray(self._all_w, dtype=float)
            v, _, _ = weighted_var_cvar(y, w, self.alpha)
            return float(v)
        return float("nan")

    def update(self, y: float, w: float) -> None:
        self._n += 1
        self._all_w.append(w)
        self._all_y.append(y)
        if self.v95 is not None:
            if y > self.v95:
                self._sum_wy += w * y
                self._sum_w += w
        else:
            if self._n >= self.var_warmup and (
                self._n == self.var_warmup or self._n % self.var_update_every == 0
            ):
                self._refresh_online_var()

        if self._n % self.eval_every == 0:
            if self.v95 is None:
                self._refresh_online_var()
            estimate = self.current_cvar()
            self.budgets.append(self._n)
            self.cvar_estimates.append(estimate)
            self.rolling_vars.append(self._rolling_variance())
            self.ess_values.append(ess(np.asarray(self._all_w, dtype=float)))

    def current_cvar(self) -> float:
        if self.v95 is None:
            return float(self._online_cvar)
        if self._sum_w <= 0:
            return float("nan")
        return self._sum_wy / self._sum_w

    def _rolling_variance(self) -> float:
        """MCSE^2 of the reported SNIS estimate (Vehtari Eq. 5)."""
        if self.v95 is None:
            return float(self._online_mcse2)
        y = np.asarray(self._all_y, dtype=float)
        w = np.asarray(self._all_w, dtype=float)
        tail = y > self.v95
        w_t = w[tail]
        s = float(w_t.sum())
        if w_t.size < 2 or s <= 0.0:
            return float("nan")
        c = float(np.sum(w_t * y[tail]) / s)
        return float(np.sum((w_t / s) ** 2 * (y[tail] - c) ** 2))

    def finalize(self) -> dict[str, np.ndarray]:
        if self._n > 0 and (not self.budgets or self.budgets[-1] != self._n):
            if self.v95 is None:
                self._refresh_online_var()
            self.budgets.append(self._n)
            self.cvar_estimates.append(self.current_cvar())
            self.rolling_vars.append(self._rolling_variance())
            self.ess_values.append(ess(np.asarray(self._all_w, dtype=float)))
        return {
            "budget": np.asarray(self.budgets, dtype=int),
            "cvar": np.asarray(self.cvar_estimates, dtype=float),
            "variance": np.asarray(self.rolling_vars, dtype=float),
            "ess": np.asarray(self.ess_values, dtype=float),
            # Raw weighted sample, so VaR/CVaR can be re-estimated at a level
            # alpha without an oracle threshold (reestimate_at_level).
            "samples_y": np.asarray(self._all_y, dtype=float),
            "samples_w": np.asarray(self._all_w, dtype=float),
        }
