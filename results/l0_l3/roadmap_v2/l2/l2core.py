"""Rebuilt L2 generator core: sources, AvgSa/GCIM conditioning, suite selection,
hazard-consistency evaluation. Imports the project's saved gmm.py / psha.py / cs.py
unchanged, so this file adds conditioning variants only."""
import json, numpy as np, pandas as pd
from scipy.stats import norm
import gmm, psha, cs

VS30, RAKE, NS = 760.0, 0.0, 3.0
EVAL_T = np.array([0.3, 0.5, 1.0, 2.0])

def load_fit(path="l2/hazard_model_fit.json"):
    return json.load(open(path))

def build_sources(fit, msig=0.12, r_max=160.0):
    p = fit["params"]
    bg = psha.Source("background", 10 ** p["log10_rate_bg"], 5.0, p["Mmax_bg"],
                     b=p["b"], kind="gr", r_max=r_max)
    fl = psha.Source("fault", 10 ** p["log10_rate_fault"], p["Mchar"] - 0.5, p["Mchar"] + 0.5,
                     kind="char", mchar=p["Mchar"], msig=msig, r_fixed=p["Rjb_fault"])
    return [bg, fl]

# ---------------------------------------------------------------- AvgSa / GCIM algebra
def avgsa_stats(mag, rjb, avg_periods, vs30=VS30, rake=RAKE, med_scale=1.0):
    """mu, sigma of ln AvgSa (geometric mean of Sa over avg_periods) under BSSA14+BJ2008."""
    mu, sig, _, _ = gmm.bssa14(mag, rjb, vs30, rake, avg_periods)
    mu = mu + np.log(med_scale)
    n = len(avg_periods)
    R = np.array([[cs.rho(a, b) for b in avg_periods] for a in avg_periods])
    mu_a = mu.mean(axis=0)
    var_a = np.einsum("ij,ik,jk->k", R, sig, sig) / n ** 2
    return mu_a, np.sqrt(var_a), R

def rho_to_avgsa(T, avg_periods, sig_j, sig_a):
    """rho(ln Sa(T), ln AvgSa) for one site column of sigmas."""
    n = len(avg_periods)
    r = np.array([cs.rho(T, tj) for tj in avg_periods])
    return (r * sig_j).sum() / (n * sig_a)

def cms_given_anchor(periods, mag, rjb, mu_star, sig_star, eps_star, rho_vec,
                     vs30=VS30, rake=RAKE, med_scale=1.0):
    """Conditional mean/sigma of ln Sa(periods) given an anchor with eps_star."""
    mu, sig, _, _ = gmm.bssa14(mag, rjb, vs30, rake, periods)
    mu = mu[:, 0] + np.log(med_scale); sig = sig[:, 0]
    ln_mean = mu + rho_vec * eps_star * sig
    ln_sig = sig * np.sqrt(np.clip(1.0 - rho_vec ** 2, 0.0, None))
    return ln_mean, ln_sig

# ---------------------------------------------------------------- hazard with arbitrary IM
def hazard_quad_im(sources, x, im_stats, dm=0.05, nr=60, n_sigma=NS):
    """Annual exceedance rate for an IM whose (mu, sigma) is given by im_stats(m, r)."""
    x = np.atleast_1d(np.asarray(x, float)); total = np.zeros_like(x)
    for s in sources:
        m, wm = s.mag_grid(dm); r, wr = s.dist_grid(nr)
        MM, RR = np.meshgrid(m, r, indexing="ij")
        W = np.outer(wm, wr).ravel()
        mu, sig = im_stats(MM.ravel(), RR.ravel())
        pe = psha._p_exceed(x[:, None], mu[None, :], sig[None, :], n_sigma)
        total += s.rate * (pe * W[None, :]).sum(axis=1)
    return total

def invert_hazard(sources, im_stats, target_afe, lo=1e-3, hi=10.0):
    """Anchor level whose exceedance rate equals target_afe (bisection in ln x)."""
    f = lambda x: hazard_quad_im(sources, [x], im_stats)[0] - target_afe
    a, b = lo, hi
    for _ in range(80):
        m = np.sqrt(a * b)
        if f(m) > 0: a = m
        else: b = m
    return np.sqrt(a * b)
