
"""Simplified, auditable PSHA for the L2 layer.

Sources are either a point/fault source at fixed Rjb or an areal source with
events uniform on a disc. Magnitudes follow a truncated Gutenberg-Richter law
or a characteristic (truncated-normal) distribution. Ground motion is BSSA14
with a lognormal residual truncated at n_sigma.

Three evaluation paths that must agree:
  hazard_quadrature : deterministic double integral over (m, r)
  hazard_mc         : Monte Carlo over events and epsilon
  closed-form       : single m, single r -> lambda * Phi(-(ln x - mu)/sigma)
"""
import numpy as np
from scipy.stats import norm
import gmm

class Source:
    def __init__(self, name, rate, mmin, mmax, b=1.0, kind="gr",
                 r_fixed=None, r_max=None, mchar=None, msig=0.12, rake=0.0, depth=8.0):
        self.name, self.rate, self.mmin, self.mmax, self.b = name, rate, mmin, mmax, b
        self.kind, self.r_fixed, self.r_max = kind, r_fixed, r_max
        self.mchar, self.msig, self.rake, self.depth = mchar, msig, rake, depth

    def mag_grid(self, dm=0.05):
        m = np.arange(self.mmin + dm / 2, self.mmax, dm)
        if m.size == 0:                       # narrower than one grid step
            m = np.array([0.5 * (self.mmin + self.mmax)])
        if self.kind == "gr":
            beta = self.b * np.log(10.0)
            pdf = beta * np.exp(-beta * (m - self.mmin)) / (1 - np.exp(-beta * (self.mmax - self.mmin)))
        elif self.kind == "char":
            pdf = norm.pdf(m, self.mchar, self.msig)
        else:
            raise ValueError(self.kind)
        w = pdf * dm
        return m, w / w.sum()

    def dist_grid(self, nr=60):
        if self.r_fixed is not None:
            return np.array([self.r_fixed]), np.array([1.0])
        edges = np.linspace(0.0, self.r_max, nr + 1)
        r = 0.5 * (edges[:-1] + edges[1:])
        w = (edges[1:] ** 2 - edges[:-1] ** 2) / self.r_max ** 2   # uniform on the disc
        return r, w

    def sample(self, n, rng):
        if self.kind == "gr":
            beta = self.b * np.log(10.0)
            u = rng.random(n)
            m = self.mmin - np.log(1 - u * (1 - np.exp(-beta * (self.mmax - self.mmin)))) / beta
        else:
            m = rng.normal(self.mchar, self.msig, n)
            m = np.clip(m, self.mmin, self.mmax)
        if self.r_fixed is not None:
            r = np.full(n, self.r_fixed)
        else:
            r = self.r_max * np.sqrt(rng.random(n))
        return m, r


def _p_exceed(x, mu, sig, n_sigma):
    """P(Sa > x) for a lognormal truncated at +/- n_sigma, vectorised."""
    z = (np.log(x) - mu) / sig
    if n_sigma is None:
        return norm.sf(z)
    lo, hi = -n_sigma, n_sigma
    denom = norm.cdf(hi) - norm.cdf(lo)
    zc = np.clip(z, lo, hi)
    return (norm.cdf(hi) - norm.cdf(zc)) / denom


def hazard_quadrature(sources, T, x, vs30=760.0, n_sigma=3.0, dm=0.05, nr=60, med_scale=1.0):
    """Annual rate of exceedance of Sa(T) > x (x may be an array), by quadrature."""
    x = np.atleast_1d(np.asarray(x, float))
    total = np.zeros_like(x)
    for s in sources:
        m, wm = s.mag_grid(dm)
        r, wr = s.dist_grid(nr)
        MM, RR = np.meshgrid(m, r, indexing="ij")
        W = np.outer(wm, wr).ravel()
        mu, sig, _, _ = gmm.bssa14(MM.ravel(), RR.ravel(), vs30, s.rake, [T])
        mu, sig = mu[0] + np.log(med_scale), sig[0]
        pe = _p_exceed(x[:, None], mu[None, :], sig[None, :], n_sigma)   # (nx, ncell)
        total += s.rate * (pe * W[None, :]).sum(axis=1)
    return total


def hazard_mc(sources, T, x, vs30=760.0, n_sigma=3.0, n=200_000, seed=0, return_samples=False, med_scale=1.0):
    """Same rate by Monte Carlo over (m, r, epsilon). Returns rates (and samples)."""
    rng = np.random.default_rng(seed)
    x = np.atleast_1d(np.asarray(x, float))
    total = np.zeros_like(x)
    var = np.zeros_like(x)
    samples = []
    for s in sources:
        m, r = s.sample(n, rng)
        mu, sig, _, _ = gmm.bssa14(m, r, vs30, s.rake, [T])
        mu, sig = mu[0] + np.log(med_scale), sig[0]
        if n_sigma is None:
            eps = rng.standard_normal(n)
        else:
            u = rng.uniform(norm.cdf(-n_sigma), norm.cdf(n_sigma), n)
            eps = norm.ppf(u)
        sa = np.exp(mu + sig * eps)
        ind = (sa[None, :] > x[:, None]).astype(float)
        p = ind.mean(axis=1)
        total += s.rate * p
        var += (s.rate ** 2) * p * (1 - p) / n
        if return_samples:
            samples.append(dict(name=s.name, rate=s.rate, mag=m, rjb=r, eps=eps, sa=sa, mu=mu, sig=sig))
    return (total, np.sqrt(var), samples) if return_samples else (total, np.sqrt(var))


def closed_form(rate, mag, rjb, T, x, vs30=760.0, rake=0.0, n_sigma=None):
    mu, sig, _, _ = gmm.bssa14(mag, rjb, vs30, rake, [T])
    return rate * _p_exceed(np.atleast_1d(x), mu[0, 0], sig[0, 0], n_sigma)
