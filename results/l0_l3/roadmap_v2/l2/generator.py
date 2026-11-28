
"""Hazard-consistent ground-motion generator (L2) with optional CVaR tail tilt.

Each generated event carries (source, m, rjb, eps, Sa*(T*), record_id, scale, weight).
The record supplies the spectral SHAPE; the sampled (m, r, eps) supplies the LEVEL at the
conditioning period, so hazard consistency at T* holds by construction and consistency at
other periods is a property of the selected shapes - which is what the gate tests.
"""
import numpy as np
from scipy.stats import norm
import gmm

NS = 3.0   # GMM residual truncation, matching the hazard model

def _trunc_norm_sample(rng, n, shift=0.0):
    """epsilon ~ N(shift,1) truncated to [-NS, NS]; returns (eps, log_density_ratio_terms)."""
    lo, hi = norm.cdf(-NS - shift), norm.cdf(NS - shift)
    u = rng.uniform(lo, hi, n)
    return norm.ppf(u) + shift

def _eps_logpdf(eps, shift=0.0):
    """log density of the truncated-normal proposal with the given mean shift."""
    z = eps - shift
    denom = norm.cdf(NS - shift) - norm.cdf(-NS - shift)
    return norm.logpdf(z) - np.log(denom)

def sample_events(sources, t_star, n_per_source=200_000, seed=0, med_scale=1.0,
                  vs30=760.0, eps_shift=0.0, mag_tilt=0.0):
    """Sample events. eps_shift and mag_tilt define the importance-sampling proposal.

    mag_tilt > 0 exponentially tilts the magnitude density toward large M:
        g(m) propto f(m) * exp(mag_tilt * m).
    Importance weights are exact: w = (rate/n) * f(m)/g(m) * f(eps)/g(eps).
    """
    rng = np.random.default_rng(seed)
    out = []
    for si, s in enumerate(sources):
        n = n_per_source
        # --- magnitude: sample from the tilted density by inverse-cdf on a fine grid
        m_grid, w_grid = s.mag_grid(0.002)
        f = w_grid / w_grid.sum()
        g = f * np.exp(mag_tilt * (m_grid - m_grid[0]))
        g = g / g.sum()
        idx = rng.choice(len(m_grid), size=n, p=g)
        m = m_grid[idx] + rng.uniform(-0.001, 0.001, n)
        lr_mag = np.log(f[idx]) - np.log(g[idx])
        # --- distance: proposal = target (no tilt on r)
        if s.r_fixed is not None:
            r = np.full(n, s.r_fixed)
        else:
            r = s.r_max * np.sqrt(rng.random(n))
        # --- epsilon
        eps = _trunc_norm_sample(rng, n, shift=eps_shift)
        lr_eps = _eps_logpdf(eps, 0.0) - _eps_logpdf(eps, eps_shift)
        mu, sig, _, _ = gmm.bssa14(m, r, vs30, s.rake, [t_star])
        mu = mu[0] + np.log(med_scale); sig = sig[0]
        sa = np.exp(mu + sig * eps)
        w = (s.rate / n) * np.exp(lr_mag + lr_eps)
        out.append(dict(source=si, name=s.name, mag=m, rjb=r, eps=eps, sa_star=sa,
                        weight=w, mu=mu, sig=sig))
    return out


def assign_records(events, suite_anchors, suite_records, rng_seed=0):
    """Attach a record shape to every event: nearest-in-ln-Sa* suite, uniform within it."""
    rng = np.random.default_rng(rng_seed)
    anchors = np.log(np.asarray(suite_anchors, float))
    for e in events:
        k = np.argmin(np.abs(np.log(e["sa_star"])[:, None] - anchors[None, :]), axis=1)
        pick = np.array([suite_records[kk][rng.integers(len(suite_records[kk]))] for kk in k])
        e["suite"] = k
        e["record_row"] = pick
    return events


def exceedance(events, sa_values, levels):
    """Rate-weighted annual exceedance rate of a per-event intensity array."""
    levels = np.atleast_1d(levels)
    rate = np.zeros(len(levels)); var = np.zeros(len(levels))
    for e, sa in zip(events, sa_values):
        w = e["weight"]
        ind = (sa[None, :] > levels[:, None])
        rate += (ind * w[None, :]).sum(axis=1)
        var += (ind * w[None, :] ** 2).sum(axis=1)
    return rate, np.sqrt(var)


def ess(events):
    w = np.concatenate([e["weight"] for e in events])
    return float(w.sum() ** 2 / (w ** 2).sum())
