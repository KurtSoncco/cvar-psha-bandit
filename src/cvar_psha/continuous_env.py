"""Continuous-epistemic PSHA environment (Houng, Ceferino & Abrahamson 2025).

Mirrors the four-parameter epistemic model from Houng, Ceferino &
Abrahamson (2025), BSSA 116(4):1709, https://doi.org/10.1785/0120250205:

    theta = (b, m_max, Delta_mu, Delta_sigma)

with truncated-normal priors on b and m_max and Gaussian priors on the GMM
offsets. Aleatory uncertainty integrates magnitude (truncated Gutenberg-
Richter / exponential recurrence) and a Sadigh et al. (1997) strike-slip
rock GMPE at fixed distance R = 35 km (their Fig. 1 geometry).

Conditional hazard at intensity a:

    lambda(a | theta) = nu * P(PGA > a | theta)

where nu is the annual occurrence rate for M > m_min (fixed at 0.01 /yr).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy import stats

from cvar_psha.core.disaggregation import (
    lognormal_exceedance_prob,
    lognormal_tail_mean_unnormalized,
)

THETA_NAMES = ("b", "m_max", "dmu", "dsigma")


NEAR_FIELD_MAG = 6.5

# Sadigh et al. (1997) rock PGA coefficients (OpenQuake table 2).
_SADIGH_ROCK_LOW = (-0.624, 1.0, -2.100, 1.29649, 0.250)
_SADIGH_ROCK_HI = (-1.274, 1.1, -2.100, -0.48451, 0.524)


def sadigh_ln_pga_median(m: np.ndarray | float, r_km: float) -> np.ndarray:
    """Sadigh et al. (1997) strike-slip rock median ln(PGA) [g], vectorized."""
    m = np.clip(np.asarray(m, dtype=float), None, 8.5)
    out = np.empty_like(m)
    low = m <= NEAR_FIELD_MAG
    hi = ~low
    if np.any(low):
        ml = m[low]
        c1, c2, c4, c5, c6 = _SADIGH_ROCK_LOW
        out[low] = c1 + c2 * ml + c4 * np.log(r_km + np.exp(c5 + c6 * ml))
    if np.any(hi):
        mh = m[hi]
        c1, c2, c4, c5, c6 = _SADIGH_ROCK_HI
        out[hi] = c1 + c2 * mh + c4 * np.log(r_km + np.exp(c5 + c6 * mh))
    return out


def sadigh_ln_pga_sigma(m: np.ndarray | float, sigma0: float = 1.39, mag_factor: float = -0.14) -> np.ndarray:
    """Sadigh et al. (1997) total sigma for rock PGA (table 3), capped at M=7.21."""
    m = np.asarray(m, dtype=float)
    raw = sigma0 + mag_factor * m
    return np.clip(raw, 0.38, None)


def truncated_normal_pdf(
    x: np.ndarray,
    mean: float,
    std: float,
    lo: float,
    hi: float,
) -> np.ndarray:
    """PDF of N(mean, std^2) truncated to [lo, hi]."""
    x = np.asarray(x, dtype=float)
    a, b = (lo - mean) / std, (hi - mean) / std
    return stats.truncnorm.pdf(x, a, b, loc=mean, scale=std)


def truncated_normal_sample(
    rng: np.random.Generator,
    n: int,
    mean: float,
    std: float,
    lo: float,
    hi: float,
) -> np.ndarray:
    a, b = (lo - mean) / std, (hi - mean) / std
    return stats.truncnorm.rvs(a, b, loc=mean, scale=std, size=n, random_state=rng)


@dataclass(frozen=True)
class ContinuousEpistemicSpec:
    """Houng et al. (2025) four-parameter epistemic specification."""

    nu: float = 0.01
    m_min: float = 5.0
    m_step: float = 0.1

    b_mean: float = 1.0
    b_std: float = 0.1
    b_lo: float = 0.7
    b_hi: float = 1.1

    mmax_mean: float = 7.0
    mmax_std: float = 0.3
    mmax_lo: float = 5.9
    mmax_hi: float = 7.1

    dmu_std: float = 0.1
    dsigma_std: float = 0.05

    sigma0: float = 1.39
    sigma_mag_factor: float = -0.14
    distance_km: float = 35.0

    @property
    def theta_dim(self) -> int:
        return 4

    @property
    def prior_means(self) -> np.ndarray:
        return np.array([self.b_mean, self.mmax_mean, 0.0, 0.0], dtype=float)

    @property
    def prior_scales(self) -> np.ndarray:
        return np.array([self.b_std, self.mmax_std, self.dmu_std, self.dsigma_std], dtype=float)

    @property
    def prior_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([self.b_lo, self.mmax_lo, -np.inf, -np.inf], dtype=float)
        hi = np.array([self.b_hi, self.mmax_hi, np.inf, np.inf], dtype=float)
        return lo, hi


class EpistemicPrior:
    """Product prior: truncated normal (b, m_max) x normal (dmu, dsigma)."""

    def __init__(self, spec: ContinuousEpistemicSpec):
        self.spec = spec
        self.dim = spec.theta_dim

    def pdf(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        s = self.spec
        p = (
            truncated_normal_pdf(theta[:, 0], s.b_mean, s.b_std, s.b_lo, s.b_hi)
            * truncated_normal_pdf(theta[:, 1], s.mmax_mean, s.mmax_std, s.mmax_lo, s.mmax_hi)
            * stats.norm.pdf(theta[:, 2], loc=0.0, scale=s.dmu_std)
            * stats.norm.pdf(theta[:, 3], loc=0.0, scale=s.dsigma_std)
        )
        return p

    def logpdf(self, theta: np.ndarray) -> np.ndarray:
        return np.log(np.clip(self.pdf(theta), 1e-300, None))

    def sample(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        s = self.spec
        out = np.empty((n, self.dim))
        out[:, 0] = truncated_normal_sample(rng, n, s.b_mean, s.b_std, s.b_lo, s.b_hi)
        out[:, 1] = truncated_normal_sample(rng, n, s.mmax_mean, s.mmax_std, s.mmax_lo, s.mmax_hi)
        out[:, 2] = rng.normal(0.0, s.dmu_std, size=n)
        out[:, 3] = rng.normal(0.0, s.dsigma_std, size=n)
        return out

    @property
    def mean(self) -> np.ndarray:
        return self.spec.prior_means.copy()

    @property
    def cov(self) -> np.ndarray:
        return np.diag(self.spec.prior_scales ** 2)


class GaussianProposal:
    """n-D Gaussian IS proposal over epistemic theta."""

    def __init__(self, mean: np.ndarray, cov: np.ndarray):
        self.mean = np.asarray(mean, dtype=float).reshape(-1)
        self.dim = self.mean.size
        self.cov = np.asarray(cov, dtype=float).reshape(self.dim, self.dim)
        reg_cov = 0.5 * (self.cov + self.cov.T) + 1e-12 * np.eye(self.dim)
        self._chol = np.linalg.cholesky(reg_cov)
        self._prec = np.linalg.inv(reg_cov)
        self._logdet = float(np.linalg.slogdet(reg_cov)[1])
        self._support_cache: dict[tuple[bytes, bytes, bytes, bytes], float] = {}

    @classmethod
    def from_spec(cls, spec: ContinuousEpistemicSpec) -> "GaussianProposal":
        scales = spec.prior_scales
        return cls(mean=spec.prior_means.copy(), cov=np.diag(scales**2))

    def sample(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        z = rng.standard_normal((n, self.dim))
        return self.mean[None, :] + z @ self._chol.T

    def logpdf(self, theta: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        d = theta - self.mean[None, :]
        quad = np.einsum("ni,ij,nj->n", d, self._prec, d)
        return -0.5 * (self.dim * np.log(2 * np.pi) + self._logdet + quad)

    def pdf(self, theta: np.ndarray) -> np.ndarray:
        return np.exp(self.logpdf(theta))

    def support_mass(
        self,
        support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
    ) -> float:
        return gaussian_support_mass(self, support)

    def truncated_pdf(
        self,
        theta: np.ndarray,
        support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
        fallback_z_min: float = 1e-3,
    ) -> np.ndarray:
        return truncated_pdf(self, theta, support, fallback_z_min=fallback_z_min)

    def sample_truncated(
        self,
        rng: np.random.Generator,
        support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
        n: int = 1,
        fallback_z_min: float = 1e-3,
    ) -> tuple[np.ndarray, np.ndarray]:
        return sample_truncated(self, rng, support, n=n, fallback_z_min=fallback_z_min)


def _parse_support(
    support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(support, ContinuousEpistemicSpec):
        return support.prior_bounds
    if hasattr(support, "spec") and isinstance(getattr(support, "spec"), ContinuousEpistemicSpec):
        return support.spec.prior_bounds
    lo, hi = support
    return np.asarray(lo, dtype=float).reshape(-1), np.asarray(hi, dtype=float).reshape(-1)


def in_support(
    theta: np.ndarray,
    support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
    strict: bool = False,
) -> np.ndarray:
    """Boolean mask checking whether rows of ``theta`` lie inside bounded support ``S``."""
    arr = np.atleast_2d(np.asarray(theta, dtype=float))
    lo, hi = _parse_support(support)
    mask = np.ones(arr.shape[0], dtype=bool)
    for j in range(min(arr.shape[1], lo.size)):
        if np.isfinite(lo[j]):
            mask &= (arr[:, j] > lo[j]) if strict else (arr[:, j] >= lo[j])
        if np.isfinite(hi[j]):
            mask &= (arr[:, j] < hi[j]) if strict else (arr[:, j] <= hi[j])
    return mask


def gaussian_support_mass(
    proposal: GaussianProposal,
    support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
) -> float:
    """Normalizing mass ``Z_q = P_{N(mu, Sigma)}(theta in S)`` via cancellation-safe MVN CDF."""
    lo, hi = _parse_support(support)
    cache_key = (
        proposal.mean.tobytes(),
        proposal.cov.tobytes(),
        lo.tobytes(),
        hi.tobytes(),
    )
    cached = proposal._support_cache.get(cache_key)
    if cached is not None:
        return cached

    bounded_idx = np.flatnonzero(np.isfinite(lo) | np.isfinite(hi))
    if bounded_idx.size == 0:
        z_q = 1.0
    elif bounded_idx.size == 1:
        j = int(bounded_idx[0])
        mu_j = float(proposal.mean[j])
        std_j = math.sqrt(max(float(proposal.cov[j, j]), 1e-12))
        cdf_hi = float(stats.norm.cdf((hi[j] - mu_j) / std_j)) if np.isfinite(hi[j]) else 1.0
        cdf_lo = float(stats.norm.cdf((lo[j] - mu_j) / std_j)) if np.isfinite(lo[j]) else 0.0
        z_q = max(0.0, min(1.0, cdf_hi - cdf_lo))
    else:
        mu_b = proposal.mean[bounded_idx]
        cov_b = proposal.cov[np.ix_(bounded_idx, bounded_idx)]
        cov_b = 0.5 * (cov_b + cov_b.T) + 1e-12 * np.eye(bounded_idx.size)
        lower_b = lo[bounded_idx]
        upper_b = hi[bounded_idx]
        z_raw = float(
            stats.multivariate_normal.cdf(
                upper_b,
                mean=mu_b,
                cov=cov_b,
                lower_limit=lower_b,
            )
        )
        z_q = float(np.clip(z_raw, 0.0, 1.0)) if math.isfinite(z_raw) else 0.0

    proposal._support_cache[cache_key] = z_q
    return z_q


def _cholesky_truncated_logpdf(
    proposal: GaussianProposal,
    theta: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Exact closed-form log-density of sequential Cholesky conditional truncated normal."""
    arr = np.atleast_2d(np.asarray(theta, dtype=float))
    n, dim = arr.shape
    out = np.full(n, -np.inf, dtype=float)
    mask = in_support(arr, (lo, hi), strict=False)
    if not np.any(mask):
        return out

    arr_in = arr[mask]
    mu = proposal.mean
    L = proposal._chol
    z = np.linalg.solve(L, (arr_in - mu[None, :]).T).T
    log_p = np.full(arr_in.shape[0], -float(np.sum(np.log(np.diag(L)))), dtype=float)

    for i in range(dim):
        has_lo = bool(np.isfinite(lo[i]))
        has_hi = bool(np.isfinite(hi[i]))
        if not has_lo and not has_hi:
            log_p += stats.norm.logpdf(z[:, i])
        else:
            cond_shift = (z[:, :i] @ L[i, :i]) if i > 0 else 0.0
            a_i = (lo[i] - mu[i] - cond_shift) / L[i, i] if has_lo else -np.inf
            b_i = (hi[i] - mu[i] - cond_shift) / L[i, i] if has_hi else np.inf
            log_p += stats.truncnorm.logpdf(z[:, i], a_i, b_i)

    out[mask] = log_p
    return out


def _cholesky_truncated_sample(
    proposal: GaussianProposal,
    rng: np.random.Generator,
    lo: np.ndarray,
    hi: np.ndarray,
    n: int,
) -> np.ndarray:
    """Exact O(n) draw from sequential Cholesky conditional truncated normal."""
    dim = proposal.dim
    if n <= 0:
        return np.empty((0, dim), dtype=float)
    mu = proposal.mean
    L = proposal._chol
    z = np.empty((n, dim), dtype=float)

    for i in range(dim):
        has_lo = bool(np.isfinite(lo[i]))
        has_hi = bool(np.isfinite(hi[i]))
        if not has_lo and not has_hi:
            z[:, i] = rng.standard_normal(n)
        else:
            cond_shift = (z[:, :i] @ L[i, :i]) if i > 0 else 0.0
            a_i = (lo[i] - mu[i] - cond_shift) / L[i, i] if has_lo else np.full(n, -np.inf)
            b_i = (hi[i] - mu[i] - cond_shift) / L[i, i] if has_hi else np.full(n, np.inf)
            z[:, i] = stats.truncnorm.rvs(a_i, b_i, size=n, random_state=rng)

    samples = mu[None, :] + z @ L.T
    for i in range(dim):
        if np.isfinite(lo[i]) or np.isfinite(hi[i]):
            lo_i = lo[i] if np.isfinite(lo[i]) else None
            hi_i = hi[i] if np.isfinite(hi[i]) else None
            samples[:, i] = np.clip(samples[:, i], lo_i, hi_i)
    return samples


class TruncatedGaussianProposal:
    """Support-constrained Gaussian proposal with exact normalization & fallback density parity."""

    def __init__(
        self,
        base: GaussianProposal,
        support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
        fallback_z_min: float = 1e-3,
        max_rejection_draws: int = 2_000_000,
    ):
        self.base = base
        self.mean = base.mean
        self.cov = base.cov
        self.dim = base.dim
        self.lo, self.hi = _parse_support(support)
        self.fallback_z_min = float(fallback_z_min)
        self.max_rejection_draws = int(max_rejection_draws)
        self.z_q = gaussian_support_mass(base, (self.lo, self.hi))
        self.uses_fallback = self.z_q < self.fallback_z_min

    def in_support(self, theta: np.ndarray, strict: bool = False) -> np.ndarray:
        return in_support(theta, (self.lo, self.hi), strict=strict)

    def logpdf(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=float))
        if self.uses_fallback:
            return _cholesky_truncated_logpdf(self.base, arr, self.lo, self.hi)
        mask = self.in_support(arr, strict=False)
        out = np.full(arr.shape[0], -np.inf, dtype=float)
        if np.any(mask):
            log_z = math.log(max(self.z_q, 1e-12))
            out[mask] = self.base.logpdf(arr[mask]) - log_z
        return out

    def pdf(self, theta: np.ndarray) -> np.ndarray:
        lp = self.logpdf(theta)
        out = np.zeros_like(lp)
        finite = np.isfinite(lp)
        if np.any(finite):
            out[finite] = np.exp(lp[finite])
        return out

    def sample_with_pdf(
        self, rng: np.random.Generator, n: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        if n <= 0:
            return np.empty((0, self.dim), dtype=float), np.empty(0, dtype=float)
        if not self.uses_fallback:
            collected: list[np.ndarray] = []
            n_acc = 0
            draws_used = 0
            z_est = max(self.z_q, self.fallback_z_min, 1e-6)
            while n_acc < n and draws_used < self.max_rejection_draws:
                need = n - n_acc
                batch = max(16, int(math.ceil((need / z_est) * 1.4)))
                batch = min(batch, 200_000, self.max_rejection_draws - draws_used)
                cand = self.base.sample(rng, n=batch)
                draws_used += batch
                acc = cand[self.in_support(cand, strict=False)]
                if acc.shape[0] > 0:
                    collected.append(acc)
                    n_acc += acc.shape[0]
            if n_acc >= n:
                samples = np.concatenate(collected, axis=0)[:n]
                return samples, self.pdf(samples)
            # Deterministic fallback switch if rejection fails to fill n
            self.uses_fallback = True

        samples = _cholesky_truncated_sample(self.base, rng, self.lo, self.hi, n)
        return samples, self.pdf(samples)

    def sample(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        return self.sample_with_pdf(rng, n=n)[0]


def truncated_pdf(
    proposal: GaussianProposal,
    theta: np.ndarray,
    support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
    fallback_z_min: float = 1e-3,
) -> np.ndarray:
    """Exact truncated (or deterministic fallback) density matching ``sample_truncated``."""
    return TruncatedGaussianProposal(
        proposal, support, fallback_z_min=fallback_z_min
    ).pdf(theta)


def sample_truncated(
    proposal: GaussianProposal,
    rng: np.random.Generator,
    support: "ContinuousEpistemicSpec | ContinuousEpistemicEnv | tuple[np.ndarray, np.ndarray]",
    n: int = 1,
    fallback_z_min: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n`` draws from ``proposal`` conditioned on ``support``, returning ``(samples, actual_q_pdf)``."""
    return TruncatedGaussianProposal(
        proposal, support, fallback_z_min=fallback_z_min
    ).sample_with_pdf(rng, n=n)


def clipped_importance_weight(
    prior_pdf: np.ndarray | float,
    unclipped_q_pdf: np.ndarray | float,
    is_clipped: np.ndarray | bool,
) -> np.ndarray | float:
    """Exact Radon-Nikodym weight ``dP / dQ_clip`` for hard-clipped continuous IS draws.

    Continuous priors assign Lebesgue measure 0 to boundary faces ``dS``, so clipped
    draws carry weight ``0.0`` while interior unclipped draws carry ``p(theta) / q_unc(theta)``.
    """
    scalar = (
        np.ndim(prior_pdf) == 0
        and np.ndim(unclipped_q_pdf) == 0
        and np.ndim(is_clipped) == 0
    )
    p = np.asarray(prior_pdf, dtype=float)
    q = np.clip(np.asarray(unclipped_q_pdf, dtype=float), 1e-300, None)
    clipped = np.asarray(is_clipped, dtype=bool)
    w = np.where(clipped, 0.0, p / q)
    return float(w) if scalar else w


@dataclass
class ContinuousEpistemicEnv:
    """Single-site PGA under Houng-style continuous epistemic uncertainty."""

    spec: ContinuousEpistemicSpec = field(default_factory=ContinuousEpistemicSpec)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def __post_init__(self) -> None:
        self.prior = EpistemicPrior(self.spec)
        self.theta_dim = self.spec.theta_dim
        self.theta_names = THETA_NAMES
        self.prior_scales = self.spec.prior_scales.copy()
        self.rng = self.rng

    def _effective_sigma(self, m: np.ndarray, dsigma: np.ndarray) -> np.ndarray:
        """Aleatory sigma with epistemic offset, floored for positivity."""
        m = np.asarray(m, dtype=float)
        base = sadigh_ln_pga_sigma(m, self.spec.sigma0, self.spec.sigma_mag_factor)
        ds = np.asarray(dsigma, dtype=float).reshape(-1)
        if ds.size == 1:
            ds = np.full(np.shape(m), ds[0])
        else:
            ds = np.broadcast_to(ds, np.shape(m))
        return np.maximum(base + ds, 0.08)

    def _clip_theta(self, theta: np.ndarray) -> np.ndarray:
        """Clip truncated dimensions to prior support."""
        theta = np.atleast_2d(theta).copy()
        s = self.spec
        theta[:, 0] = np.clip(theta[:, 0], s.b_lo, s.b_hi)
        theta[:, 1] = np.clip(theta[:, 1], s.mmax_lo, s.mmax_hi)
        return theta

    def mag_grid(self, m_max: np.ndarray | float) -> np.ndarray:
        """Magnitude bin centers up to m_max (vectorized over m_max rows)."""
        m_max = np.atleast_1d(m_max)
        n = m_max.size
        base = np.arange(self.spec.m_min, self.spec.mmax_hi + 1e-9, self.spec.m_step)
        grids = []
        for mm in m_max:
            grids.append(base[base <= mm + 1e-9])
        max_len = max(len(g) for g in grids)
        out = np.full((n, max_len), np.nan)
        for i, g in enumerate(grids):
            out[i, : len(g)] = g
        return out

    def gr_weights(self, b: np.ndarray, m_max: np.ndarray, mags: np.ndarray) -> np.ndarray:
        """Truncated GR mass on magnitude bins, shape (n_theta, n_mag).

        mags may contain NaN padding for variable-length grids; masked out.
        """
        b = np.asarray(b, dtype=float).reshape(-1, 1)
        m_max = np.asarray(m_max, dtype=float).reshape(-1, 1)
        mags = np.asarray(mags, dtype=float)
        beta = b * np.log(10.0)
        valid = np.isfinite(mags) & (mags <= m_max + 1e-9)
        w = np.exp(-beta * (mags - self.spec.m_min))
        w = np.where(valid, w, 0.0)
        w_sum = w.sum(axis=1, keepdims=True)
        w_sum = np.where(w_sum > 0, w_sum, 1.0)
        return w / w_sum

    def _gmm_params(
        self, theta: np.ndarray, mags: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-(theta, mag) lognormal params: mu, sigma arrays (n_theta, n_mag)."""
        theta = np.atleast_2d(theta)
        n = theta.shape[0]
        n_mag = mags.shape[1]
        mu = np.zeros((n, n_mag))
        sigma = np.zeros((n, n_mag))
        r = self.spec.distance_km
        for i in range(n):
            valid = np.isfinite(mags[i])
            mu[i, valid] = sadigh_ln_pga_median(mags[i, valid], r) + theta[i, 2]
            sigma[i, valid] = self._effective_sigma(mags[i, valid], theta[i, 3])
        return mu, sigma

    def exceedance_prob(self, theta: np.ndarray, a: float) -> np.ndarray:
        """P(PGA > a | theta) via magnitude Riemann sum."""
        theta = self._clip_theta(theta)
        m_max = theta[:, 1]
        mags = self.mag_grid(m_max)
        w_mag = self.gr_weights(theta[:, 0], m_max, mags)
        mu, sigma = self._gmm_params(theta, mags)
        p_bin = lognormal_exceedance_prob(mu, sigma, a)
        p_bin = np.where(np.isfinite(mags), p_bin, 0.0)
        return (w_mag * p_bin).sum(axis=1)

    def tail_mean(self, theta: np.ndarray, a: float) -> np.ndarray:
        """E[PGA * 1{PGA > a} | theta]."""
        theta = self._clip_theta(theta)
        m_max = theta[:, 1]
        mags = self.mag_grid(m_max)
        w_mag = self.gr_weights(theta[:, 0], m_max, mags)
        mu, sigma = self._gmm_params(theta, mags)
        tail = lognormal_tail_mean_unnormalized(mu, sigma, a)
        tail = np.where(np.isfinite(mags), tail, 0.0)
        return (w_mag * tail).sum(axis=1)

    def conditional_hazard(self, theta: np.ndarray, a: float) -> np.ndarray:
        """lambda(a | theta) = nu * P(PGA > a | theta)."""
        return self.spec.nu * self.exceedance_prob(theta, a)

    def leaf_params(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """GR-weighted mixture mean of (ln PGA mu, sigma) given theta."""
        theta = self._clip_theta(theta)
        m_max = theta[:, 1]
        mags = self.mag_grid(m_max)
        w = self.gr_weights(theta[:, 0], m_max, mags)
        mu, sigma = self._gmm_params(theta, mags)
        mu = np.where(np.isfinite(mags), mu, 0.0)
        sigma = np.where(np.isfinite(mags), sigma, 0.0)
        mu_eff = (w * mu).sum(axis=1)
        sig_eff = np.maximum((w * sigma).sum(axis=1), 0.08)
        return mu_eff, sig_eff

    def sample_magnitude(self, theta: np.ndarray) -> np.ndarray:
        """Draw one M ~ truncated GR per theta row."""
        theta = self._clip_theta(theta)
        n = theta.shape[0]
        m_out = np.empty(n)
        for i in range(n):
            mm = theta[i, 1]
            mags = np.arange(self.spec.m_min, mm + 1e-9, self.spec.m_step)
            w = self.gr_weights(theta[i:i + 1, 0], theta[i:i + 1, 1], mags[None, :])[0]
            m_out[i] = self.rng.choice(mags, p=w)
        return m_out

    def sample_y(self, theta: np.ndarray) -> np.ndarray:
        """Draw PGA given theta (integrates aleatory M and epsilon)."""
        theta = self._clip_theta(theta)
        m = self.sample_magnitude(theta)
        mu = sadigh_ln_pga_median(m, self.spec.distance_km) + theta[:, 2]
        sigma = self._effective_sigma(m, theta[:, 3])
        ln_y = self.rng.normal(mu, sigma)
        return np.exp(ln_y)

    def in_support(self, theta: np.ndarray, strict: bool = False) -> np.ndarray:
        """Check whether ``theta`` lies inside ``spec.prior_bounds``."""
        return in_support(theta, self.spec, strict=strict)

    def truncated_pdf(
        self,
        proposal: GaussianProposal,
        theta: np.ndarray,
        fallback_z_min: float = 1e-3,
    ) -> np.ndarray:
        """Evaluate exact support-constrained proposal density on ``self.spec``."""
        return truncated_pdf(proposal, theta, self.spec, fallback_z_min=fallback_z_min)

    def sample_truncated(
        self,
        proposal: GaussianProposal,
        n: int = 1,
        fallback_z_min: float = 1e-3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``n`` samples from ``proposal`` restricted to ``self.spec``."""
        return sample_truncated(
            proposal, self.rng, self.spec, n=n, fallback_z_min=fallback_z_min
        )

    def rollout_nominal(self) -> tuple[np.ndarray, float, float]:
        """Draw theta ~ prior, y | theta; importance weight is 1."""
        theta = self.prior.sample(self.rng, n=1)
        y = float(self.sample_y(theta)[0])
        return theta[0], y, 1.0

    def rollout_with_proposal(
        self, proposal: GaussianProposal | TruncatedGaussianProposal | EpistemicPrior
    ) -> tuple[np.ndarray, float, float]:
        """Draw theta ~ proposal, y | theta, return exact IS weight p(theta)/q(theta)."""
        if isinstance(proposal, EpistemicPrior):
            theta = proposal.sample(self.rng, n=1)
            y = float(self.sample_y(theta)[0])
            return theta[0], y, 1.0
        if isinstance(proposal, TruncatedGaussianProposal):
            theta, q_pdf = proposal.sample_with_pdf(self.rng, n=1)
            y = float(self.sample_y(theta)[0])
            p = float(self.prior.pdf(theta)[0])
            return theta[0], y, p / max(float(q_pdf[0]), 1e-300)
        if isinstance(proposal, GaussianProposal):
            theta, q_pdf = self.sample_truncated(proposal, n=1)
            y = float(self.sample_y(theta)[0])
            p = float(self.prior.pdf(theta)[0])
            return theta[0], y, p / max(float(q_pdf[0]), 1e-300)
        raw = np.atleast_2d(proposal.sample(self.rng, n=1))
        is_clipped = not bool(self.in_support(raw, strict=True)[0])
        theta = self._clip_theta(raw)
        y = float(self.sample_y(theta)[0])
        q_unc = float(proposal.pdf(raw)[0])
        p = float(self.prior.pdf(theta)[0])
        iw = float(clipped_importance_weight(p, q_unc, is_clipped))
        return theta[0], y, iw
