
"""Conditional-spectrum target and hazard-consistent record selection (L2 generator)."""
import numpy as np
from openquake.hazardlib.cross_correlation import BakerJayaram2008
from openquake.hazardlib import imt as oqimt
import gmm

_BJ = BakerJayaram2008()

def rho(t1, t2):
    return _BJ.get_correlation(oqimt.SA(float(t1)), oqimt.SA(float(t2)))

def cs_target(periods, t_star, mag, rjb, sa_star, vs30=760.0, rake=0.0, med_scale=1.0):
    """Conditional mean spectrum and conditional dispersion (Baker 2011).

    eps_star is DERIVED from the anchor so that the target passes exactly through
    sa_star at t_star: eps* = (ln sa* - mu(t*)) / sigma(t*), using the same
    (calibrated) GMM median the generator samples from. Using a disaggregation's
    reported eps with a different median leaves the target inconsistent with its
    own anchor.

    Returns (ln_mean, ln_sigma_cond, rho_vec, eps_star).
    """
    periods = np.atleast_1d(np.asarray(periods, float))
    allp = np.concatenate([periods, [t_star]])
    mu, sig, _, _ = gmm.bssa14(mag, rjb, vs30, rake, allp)
    mu = mu[:, 0] + np.log(med_scale)
    sig = sig[:, 0]
    mu_star, sig_star = mu[-1], sig[-1]
    mu, sig = mu[:-1], sig[:-1]
    eps_star = (np.log(sa_star) - mu_star) / sig_star
    rv = np.array([rho(T, t_star) for T in periods])
    ln_mean = mu + rv * eps_star * sig
    ln_sig = sig * np.sqrt(np.clip(1.0 - rv ** 2, 0.0, None))
    return ln_mean, ln_sig, rv, float(eps_star)


def select_suite(sa_bank, periods, ln_mean, ln_sig, t_star, sa_star, n_sel=20,
                 period_range=(0.2, 2.5), w_sigma=1.0, max_scale=6.0, min_scale=1 / 6.0,
                 seed=0, allow_repeats=False):
    """Greedy selection (Jayaram, Lin & Baker 2011 scheme) from a bank of RotD50 spectra.

    Every candidate is first scaled so that Sa(t_star) equals sa_star exactly, which makes
    the suite hazard-consistent at the conditioning period by construction. The greedy step
    then matches the suite's mean AND standard deviation of ln Sa to the conditional target
    over `period_range`.

    Returns dict with selected indices, scale factors and the suite's ln-spectra.
    """
    sa_bank = np.asarray(sa_bank, float)
    periods = np.asarray(periods, float)
    i_star = int(np.argmin(np.abs(periods - t_star)))
    scale = sa_star / sa_bank[:, i_star]
    ok = (scale <= max_scale) & (scale >= min_scale) & np.all(sa_bank > 0, axis=1)
    cand = np.flatnonzero(ok)
    if cand.size == 0:
        raise RuntimeError("no candidate record within the scale-factor cap")
    lnS = np.log(sa_bank[cand] * scale[cand, None])
    band = (periods >= period_range[0]) & (periods <= period_range[1])
    tm, ts = ln_mean[band], ln_sig[band]

    sel = []
    for _ in range(n_sel):
        best, best_err = None, np.inf
        for j in range(len(cand)):
            if (not allow_repeats) and j in sel:
                continue
            trial = lnS[sel + [j]][:, band]
            m = trial.mean(axis=0)
            s = trial.std(axis=0, ddof=1) if trial.shape[0] > 1 else np.zeros_like(m)
            err = np.sum((m - tm) ** 2) + w_sigma * np.sum((s - ts) ** 2)
            if err < best_err:
                best, best_err = j, err
        sel.append(best)
    sel = np.array(sel)
    out_idx = cand[sel]
    return dict(idx=out_idx, scale=scale[out_idx], ln_suite=lnS[sel],
                n_candidates=int(cand.size), final_error=float(best_err), band=band)
