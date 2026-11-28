
"""L4 risk layer: two-part L3 surrogate -> annual-maximum loss -> VaR/CVaR.

Loss is the archetype's own drift demand-to-capacity ratio, capped at 1, with an
atom at 1 for collapse - no invented loss parameters:
    collapse (prob Phi(ln(Sa/theta)/beta))      -> Y = 1
    otherwise ln IDR = a + b lnSa + c (lnSa)^2 + sigma z,  Y = min(1, IDR/d_ult)
"""
import numpy as np
from scipy.stats import norm

class Archetype:
    def __init__(self, T1, a, b, c, sigma, theta, beta, d_ult):
        self.T1, self.a, self.b, self.c, self.sigma = T1, a, b, c, sigma
        self.theta, self.beta, self.d_ult = theta, beta, d_ult

    def p_collapse(self, sa):
        return norm.cdf(np.log(np.asarray(sa, float) / self.theta) / self.beta)

    def p_loss_exceed(self, sa, y):
        """P(Y > y | Sa), analytic. y in [0, 1]; y >= 1 returns the collapse probability."""
        sa = np.asarray(sa, float); y = float(y)
        pc = self.p_collapse(sa)
        if y >= 1.0:
            return pc
        ls = np.log(sa)
        mu = self.a + self.b * ls + self.c * ls ** 2
        thr = np.log(max(y, 1e-12) * self.d_ult)
        p_body = norm.sf((thr - mu) / self.sigma)
        return pc + (1.0 - pc) * p_body


def loss_exceedance_from_events(events, sa_of_event, arch, ys):
    """Rate-weighted annual exceedance rate of the loss, and its Monte Carlo sigma."""
    ys = np.atleast_1d(ys)
    rate = np.zeros(len(ys)); var = np.zeros(len(ys))
    for e, sa in zip(events, sa_of_event):
        w = e["weight"]
        for i, y in enumerate(ys):
            p = arch.p_loss_exceed(sa, y)
            rate[i] += np.sum(w * p)
            var[i] += np.sum((w * p) ** 2)
    return rate, np.sqrt(var)


def loss_exceedance_quadrature(sa_grid, hazard_rate, arch, ys):
    """Oracle: integrate P(Y>y|Sa) against the rate density -dlambda/dSa."""
    ys = np.atleast_1d(ys)
    lam = np.asarray(hazard_rate, float); sa = np.asarray(sa_grid, float)
    dens = -np.gradient(lam, sa)                      # rate density in Sa
    out = np.empty(len(ys))
    for i, y in enumerate(ys):
        out[i] = np.trapezoid(arch.p_loss_exceed(sa, y) * dens, sa)
    return out


def var_cvar_annual_max(ys, lam_y, alpha):
    """VaR and CVaR of the ANNUAL MAXIMUM loss from its exceedance-rate curve.

    For a Poisson process, P(Y_annmax > y) = 1 - exp(-lambda(y)), so
    VaR_alpha solves lambda(y) = -ln(alpha), and
    CVaR_alpha = VaR + 1/(1-alpha) * integral_{VaR}^{1} P(Y>y) dy  + atom term at y=1.
    """
    ys = np.asarray(ys, float); lam = np.asarray(lam_y, float)
    p = 1.0 - np.exp(-lam)                                  # P(annual max > y)
    target = 1.0 - alpha
    if p[0] <= target:                                      # even the smallest loss is rarer
        return 0.0, float(np.trapezoid(p, ys) / target)
    i = int(np.searchsorted(-p, -target))                   # p is decreasing
    i = min(max(i, 1), len(ys) - 1)
    v = np.interp(np.log(target), np.log(p[::-1]), ys[::-1])
    mask = ys >= v
    tail = np.trapezoid(np.clip(p[mask], 0, None), ys[mask]) if mask.sum() > 1 else 0.0
    atom = p[-1] * (1.0 - ys[-1])
    return float(v), float(v + (tail + atom) / target)
