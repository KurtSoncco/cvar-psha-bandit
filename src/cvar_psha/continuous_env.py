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
        self._chol = np.linalg.cholesky(self.cov + 1e-12 * np.eye(self.dim))
        self._prec = np.linalg.inv(self.cov + 1e-12 * np.eye(self.dim))
        self._logdet = float(np.linalg.slogdet(self.cov + 1e-12 * np.eye(self.dim))[1])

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

    # --- restriction to a box support -------------------------------------
    # Importance sampling needs the exact density of the law the draws come
    # from (Hong 2014 ".../2014 - Hong - Monte Carlo Methods for VaR and CVaR
    # A Review.md#L147-L149": l = dF/dG). Clipping a Gaussian draw onto the
    # prior box creates boundary atoms that the Gaussian pdf does not describe,
    # so proposals are instead *restricted* to the box: q_B(x) = q(x) 1{x in B} / Z,
    # Z = P_q(B).

    def _bounded_dims(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        return np.where(np.isfinite(lo) | np.isfinite(hi))[0]

    def _is_diag(self, idx: np.ndarray | None = None) -> bool:
        c = self.cov if idx is None else self.cov[np.ix_(idx, idx)]
        off = c - np.diag(np.diag(c))
        return bool(np.all(np.abs(off) <= 1e-14 * np.sqrt(np.outer(np.diag(c), np.diag(c))) + 1e-300))

    def log_support_mass(self, lo: np.ndarray, hi: np.ndarray) -> float:
        """log P_q(lo <= theta <= hi) (deterministic; cached per box)."""
        key = (tuple(np.asarray(lo, dtype=float)), tuple(np.asarray(hi, dtype=float)))
        cache = self.__dict__.setdefault("_logZ_cache", {})
        if key in cache:
            return cache[key]
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        idx = self._bounded_dims(lo, hi)
        if idx.size == 0:
            out = 0.0
        elif idx.size == 1 or self._is_diag(idx):
            sd = np.sqrt(np.diag(self.cov)[idx])
            a = (lo[idx] - self.mean[idx]) / sd
            b = (hi[idx] - self.mean[idx]) / sd
            out = float(np.sum(_log_normal_interval(a, b)))
        elif idx.size == 2:
            out = float(np.log(max(self._box_mass_2d(lo[idx], hi[idx], idx), 1e-300)))
        else:  # pragma: no cover - not used by the 4-D Houng model (2 bounded dims)
            sub = stats.multivariate_normal(self.mean[idx], self.cov[np.ix_(idx, idx)])
            out = float(np.log(max(sub.cdf(hi[idx], lower_limit=lo[idx]), 1e-300)))
        cache[key] = out
        return out

    def _box_mass_2d(self, lo: np.ndarray, hi: np.ndarray, idx: np.ndarray) -> float:
        """P(lo <= (x0,x1) <= hi) for a correlated bivariate normal by 1-D quadrature
        over x0 of phi(x0) * P(x1 in [lo1,hi1] | x0)."""
        from scipy import integrate

        m0, m1 = self.mean[idx]
        c = self.cov[np.ix_(idx, idx)]
        s0, s1 = np.sqrt(c[0, 0]), np.sqrt(c[1, 1])
        rho = c[0, 1] / (s0 * s1)
        s1c = s1 * np.sqrt(max(1.0 - rho**2, 1e-300))

        def integrand(x0: float) -> float:
            m1c = m1 + rho * s1 / s0 * (x0 - m0)
            p1 = stats.norm.cdf((hi[1] - m1c) / s1c) - stats.norm.cdf((lo[1] - m1c) / s1c)
            return stats.norm.pdf(x0, m0, s0) * p1

        a0 = max(lo[0], m0 - 12 * s0)
        b0 = min(hi[0], m0 + 12 * s0)
        if b0 <= a0:
            return 0.0
        val, _err = integrate.quad(integrand, a0, b0, epsabs=1e-13, epsrel=1e-10, limit=200)
        return float(val)

    def sample_truncated(
        self, rng: np.random.Generator, n: int, lo: np.ndarray, hi: np.ndarray
    ) -> np.ndarray:
        """Exact draws from q restricted to the box [lo, hi]."""
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        if self._is_diag():
            sd = np.sqrt(np.diag(self.cov))
            out = np.empty((n, self.dim))
            for d in range(self.dim):
                if np.isfinite(lo[d]) or np.isfinite(hi[d]):
                    a = (lo[d] - self.mean[d]) / sd[d]
                    b = (hi[d] - self.mean[d]) / sd[d]
                    out[:, d] = stats.truncnorm.rvs(
                        a, b, loc=self.mean[d], scale=sd[d], size=n, random_state=rng
                    )
                else:
                    out[:, d] = rng.normal(self.mean[d], sd[d], size=n)
            return out
        # Correlated: rejection from the Gaussian (exact; acceptance rate Z).
        z = float(np.exp(self.log_support_mass(lo, hi)))
        if z < 1e-4:
            raise RuntimeError(
                f"Gaussian proposal puts only {z:.2e} of its mass on the prior support; "
                "rejection sampling of the restricted proposal is impractical."
            )
        out = np.empty((0, self.dim))
        while out.shape[0] < n:
            need = n - out.shape[0]
            draw = self.sample(rng, n=int(np.ceil(1.2 * need / z)) + 8)
            ok = np.all((draw >= lo[None, :]) & (draw <= hi[None, :]), axis=1)
            out = np.vstack([out, draw[ok]])
        return out[:n]

    def logpdf_truncated(self, theta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        theta = np.atleast_2d(theta)
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        inside = np.all((theta >= lo[None, :]) & (theta <= hi[None, :]), axis=1)
        lp = self.logpdf(theta) - self.log_support_mass(lo, hi)
        return np.where(inside, lp, -np.inf)

    def pdf_truncated(self, theta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        return np.exp(self.logpdf_truncated(theta, lo, hi))

    def mean_score_truncated(
        self, theta: np.ndarray, lo: np.ndarray, hi: np.ndarray
    ) -> np.ndarray:
        """d/d(mean) log q_B(theta) for a *diagonal* q restricted to the box:
        (theta - m)/s^2 - (phi(a) - phi(b)) / (s * (Phi(b) - Phi(a))),
        a = (lo - m)/s, b = (hi - m)/s (the second term is d log Z / d m)."""
        if not self._is_diag():
            raise NotImplementedError("mean_score_truncated assumes a diagonal covariance")
        theta = np.atleast_2d(theta)
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        sd = np.sqrt(np.diag(self.cov))
        score = (theta - self.mean[None, :]) / sd[None, :] ** 2
        a = (lo - self.mean) / sd
        b = (hi - self.mean) / sd
        log_z = _log_normal_interval(a, b)
        corr = (np.exp(stats.norm.logpdf(a) - log_z) - np.exp(stats.norm.logpdf(b) - log_z)) / sd
        corr = np.where(np.isfinite(lo) | np.isfinite(hi), corr, 0.0)
        return score - corr[None, :]


def _log_normal_interval(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """log(Phi(b) - Phi(a)) for a < b, stable in both tails (a or b may be +-inf)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    from scipy.special import log_ndtr

    # Use the upper tail when the interval lies right of 0 (mirror symmetry).
    flip = a > 0
    lo_ = np.where(flip, -b, a)
    hi_ = np.where(flip, -a, b)
    l_hi = log_ndtr(hi_)
    l_lo = log_ndtr(lo_)
    with np.errstate(divide="ignore"):
        return l_hi + np.log1p(-np.exp(np.minimum(l_lo - l_hi, 0.0)))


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

    def rollout_nominal(self) -> tuple[np.ndarray, float, float]:
        """Draw theta ~ prior, y | theta; importance weight is 1."""
        theta = self.prior.sample(self.rng, n=1)
        y = float(self.sample_y(theta)[0])
        return theta[0], y, 1.0

    def rollout_with_proposal(
        self, proposal: GaussianProposal
    ) -> tuple[np.ndarray, float, float]:
        """Draw theta ~ proposal, y | theta, return IS weight p(theta)/q(theta).

        A Gaussian proposal is restricted to the prior support (exact truncated
        draws, truncated density); it is *not* clipped, because clipping puts
        atoms on the bounds that the Gaussian pdf does not describe (audit V2).
        Any other proposal object (e.g. the prior itself) is used as given; a
        draw outside the prior support then correctly gets weight 0.
        """
        if isinstance(proposal, GaussianProposal):
            lo, hi = self.spec.prior_bounds
            theta = proposal.sample_truncated(self.rng, 1, lo, hi)
            q = float(proposal.pdf_truncated(theta, lo, hi)[0])
        else:
            theta = np.atleast_2d(proposal.sample(self.rng, n=1))
            q = float(proposal.pdf(theta)[0])
        y = float(self.sample_y(theta)[0])
        p = float(self.prior.pdf(theta)[0])
        return theta[0], y, p / max(q, 1e-300)
