"""Rebuilt L2 hazard-consistent generator.

Conditioning variants: single-period Sa(T*), AvgSa(0.2-2.0 s), and GCIM (AvgSa anchor with
the full 40-period conditional vector matched in mean and variance).  Options: per-period
median recalibration against the official NSHM curve, and a dispersion top-up that restores
the per-period conditional variance the finite record bank cannot supply.

Driven entirely from saved artifacts: hazard_model_fit.json, hazard_curve_comparison.csv,
nshm_disagg_summary.csv, spectra.npz.
"""
import json, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import gmm, psha, cs

VS30, RAKE, NSIG = 760.0, 0.0, 3.0
EVAL_T = np.array([0.3, 0.5, 1.0, 2.0])
AVG_T = np.round(np.geomspace(0.2, 2.0, 10), 5)
RPS = np.array([224.0, 475.0, 975.0, 2475.0, 4975.0])

# ---------------------------------------------------------------- bank helpers
def load_bank(path="spectra.npz"):
    z = np.load(path, allow_pickle=True)
    return np.array([str(x) for x in z["record_id"]]), z["periods"], z["rotd50_g"]

def bank_at(periods, sa_bank, T):
    """log-log interpolation of an (n, nT) spectral bank to the exact period(s) T."""
    T = np.atleast_1d(np.asarray(T, float))
    lp, ls = np.log(periods), np.log(sa_bank)
    return np.exp(np.stack([np.interp(np.log(T), lp, row) for row in ls]))

def bank_avgsa(periods, sa_bank, avg_T=AVG_T):
    return np.exp(np.log(bank_at(periods, sa_bank, avg_T)).mean(axis=1))

# ---------------------------------------------------------------- calibration
def _rms_vs_nshm(sources, T, sa, afe, lnc):
    a = psha.hazard_quadrature(sources, T, sa, med_scale=np.exp(lnc), n_sigma=NSIG)
    return float(np.mean(np.log(a / afe) ** 2))

def fit_global_c(sources, hc, c0=2.2):
    def obj(lnc):
        return float(np.mean([_rms_vs_nshm(sources, T, g.sa_g.values, g.afe_nshm.values, lnc)
                              for T, g in hc.groupby("T")]))
    r = minimize_scalar(obj, bracket=(np.log(c0) - 0.25, np.log(c0) + 0.25))
    return float(np.exp(r.x))

def fit_per_period_c(sources, hc, c0):
    out = {}
    for T, g in hc.groupby("T"):
        r = minimize_scalar(lambda lnc: _rms_vs_nshm(sources, T, g.sa_g.values, g.afe_nshm.values, lnc),
                            bracket=(np.log(c0) - 0.25, np.log(c0) + 0.25))
        out[float(T)] = float(np.exp(r.x))
    return out

def make_cfun(c):
    """c may be a float (global) or {T: c} (per-period, log-log interpolated, flat outside)."""
    if np.isscalar(c):
        return lambda T: np.full_like(np.atleast_1d(np.asarray(T, float)), float(c))
    Ts = np.array(sorted(c)); cs_ = np.array([c[t] for t in Ts])
    return lambda T: np.exp(np.interp(np.log(np.atleast_1d(np.asarray(T, float))),
                                      np.log(Ts), np.log(cs_)))

# ---------------------------------------------------------------- GMM with cfun
def mu_sig(mag, rjb, periods, cfun):
    mu, sig, _, _ = gmm.bssa14(mag, rjb, VS30, RAKE, periods)
    return mu + np.log(cfun(periods))[:, None], sig

def anchor_stats(mag, rjb, kind, cfun, t_star=1.0, avg_T=AVG_T):
    """(mu, sigma) of the anchor IM in ln units, plus the period list and sigma vector used."""
    if kind == "single":
        mu, sig = mu_sig(mag, rjb, [t_star], cfun)
        return mu[0], sig[0], np.array([t_star]), sig
    mu, sig = mu_sig(mag, rjb, avg_T, cfun)
    n = len(avg_T)
    R = np.array([[cs.rho(a, b) for b in avg_T] for a in avg_T])
    var = np.einsum("ij,ik,jk->k", R, sig, sig) / n ** 2
    return mu.mean(axis=0), np.sqrt(var), avg_T, sig

def rho_anchor(T, kind, mag, rjb, cfun, t_star=1.0, avg_T=AVG_T):
    """rho(ln Sa(T), ln anchor) for scalar mag/rjb."""
    T = np.atleast_1d(np.asarray(T, float))
    if kind == "single":
        return np.array([cs.rho(t, t_star) for t in T])
    _, sig_a, _, sig_j = anchor_stats(np.atleast_1d(mag), np.atleast_1d(rjb), kind, cfun, t_star, avg_T)
    sig_j = sig_j[:, 0]
    n = len(avg_T)
    return np.array([(np.array([cs.rho(t, tj) for tj in avg_T]) * sig_j).sum() / (n * sig_a[0])
                     for t in T])

# ---------------------------------------------------------------- hazard for the anchor IM
def anchor_hazard(sources, x, kind, cfun, t_star=1.0, avg_T=AVG_T, dm=0.05, nr=60):
    x = np.atleast_1d(np.asarray(x, float)); total = np.zeros_like(x)
    for s in sources:
        m, wm = s.mag_grid(dm); r, wr = s.dist_grid(nr)
        MM, RR = np.meshgrid(m, r, indexing="ij")
        W = np.outer(wm, wr).ravel()
        mu, sg, _, _ = anchor_stats(MM.ravel(), RR.ravel(), kind, cfun, t_star, avg_T)
        pe = psha._p_exceed(x[:, None], mu[None, :], sg[None, :], NSIG)
        total += s.rate * (pe * W[None, :]).sum(axis=1)
    return total

def invert(sources, afe, kind, cfun, t_star=1.0, avg_T=AVG_T, lo=1e-3, hi=20.0):
    a, b = lo, hi
    for _ in range(70):
        m = np.sqrt(a * b)
        if anchor_hazard(sources, [m], kind, cfun, t_star, avg_T)[0] > afe: a = m
        else: b = m
    return float(np.sqrt(a * b))

# ---------------------------------------------------------------- suite selection
def select_suite(ln_bank_scaled, periods, tgt_mean, tgt_sig, band, n_sel=20, w_sigma=1.0):
    """Greedy mean+variance match (Jayaram, Lin & Baker 2011) with repeats allowed."""
    tm, ts = tgt_mean[band], tgt_sig[band]
    X = ln_bank_scaled[:, band]
    sel = []
    for _ in range(n_sel):
        best, be = None, np.inf
        for j in range(X.shape[0]):
            trial = X[sel + [j]]
            m = trial.mean(axis=0)
            s = trial.std(axis=0, ddof=1) if trial.shape[0] > 1 else np.zeros_like(m)
            e = np.sum((m - tm) ** 2) + w_sigma * np.sum((s - ts) ** 2)
            if e < be: best, be = j, e
        sel.append(best)
    return np.array(sel), float(be)

def build_suites(sources, bank, cfun, kind, t_star=1.0, avg_T=AVG_T, n_sel=20,
                 band=(0.2, 2.5), max_scale=6.0, min_scale=1/6.0, disagg=None, hc=None):
    """One suite per return period. Returns a list of dicts."""
    rid, per, sab = bank
    anchor_rec = (bank_at(per, sab, t_star)[:, 0] if kind == "single"
                  else bank_avgsa(per, sab, avg_T))
    lnP = np.log(per)
    lo, hi = (band[0] * t_star, band[1] * t_star) if kind == "single" else (0.1, 5.0)
    inband = (per >= lo) & (per <= hi)
    out = []
    for rp in RPS:
        afe = 1.0 / rp
        row = disagg.iloc[int(np.argmin(np.abs(disagg.return_period_yr.values - rp)))]
        M, R = float(row["M"]), float(row["R"])
        if kind == "single":
            g = hc[np.isclose(hc["T"], t_star)].sort_values("afe_nshm")
            a_star = float(np.exp(np.interp(np.log(afe), np.log(g.afe_nshm.values), np.log(g.sa_g.values))))
        else:
            a_star = invert(sources, afe, kind, cfun, t_star, avg_T)
        mu_a, sig_a, _, _ = anchor_stats(np.array([M]), np.array([R]), kind, cfun, t_star, avg_T)
        eps_star = float((np.log(a_star) - mu_a[0]) / sig_a[0])
        mu_p, sig_p = mu_sig(np.array([M]), np.array([R]), per, cfun)
        mu_p, sig_p = mu_p[:, 0], sig_p[:, 0]
        rv = rho_anchor(per, kind, M, R, cfun, t_star, avg_T)
        tgt_mean = mu_p + rv * eps_star * sig_p
        tgt_sig = sig_p * np.sqrt(np.clip(1 - rv ** 2, 0, None))
        scale = a_star / anchor_rec
        ok = (scale <= max_scale) & (scale >= min_scale)
        cand = np.flatnonzero(ok)
        lnS = np.log(sab[cand]) + np.log(scale[cand])[:, None]
        sel, err = select_suite(lnS, per, tgt_mean, tgt_sig, inband, n_sel=n_sel)
        out.append(dict(rp=rp, afe=afe, a_star=a_star, M=M, R=R, eps_star=eps_star,
                        tgt_mean=tgt_mean, tgt_sig=tgt_sig, rho=rv,
                        rows=cand[sel], scale=scale[cand][sel], ln_suite=lnS[sel],
                        n_cand=int(cand.size), n_distinct=int(len(set(cand[sel]))),
                        misfit=float(np.abs(lnS[sel][:, inband].mean(0) - tgt_mean[inband]).max())))
    return out

# ---------------------------------------------------------------- events
def sample_events(sources, kind, cfun, t_star=1.0, avg_T=AVG_T, n_per_source=200_000, seed=0):
    rng = np.random.default_rng(seed); ev = []
    for si, s in enumerate(sources):
        n = n_per_source
        mg, wg = s.mag_grid(0.002)
        f = wg / wg.sum()
        m = mg[rng.choice(len(mg), size=n, p=f)] + rng.uniform(-0.001, 0.001, n)
        r = np.full(n, s.r_fixed) if s.r_fixed is not None else s.r_max * np.sqrt(rng.random(n))
        u = rng.uniform(norm.cdf(-NSIG), norm.cdf(NSIG), n)
        eps = norm.ppf(u)
        mu_a, sig_a, _, _ = anchor_stats(m, r, kind, cfun, t_star, avg_T)
        ev.append(dict(name=s.name, mag=m, rjb=r, eps=eps,
                       a_star=np.exp(mu_a + sig_a * eps),
                       weight=np.full(n, s.rate / n)))
    return ev

def _topup_cov(per_eval, deficit, anchor_T, rho_mat):
    """Covariance of the shape top-up at per_eval, conditioned on zero change at the anchor."""
    d = np.sqrt(np.clip(deficit, 0, None))
    S = rho_mat * np.outer(d, d)
    a = np.zeros(len(per_eval))
    for t in anchor_T:
        a += np.array([1.0 if np.isclose(p, t) else 0.0 for p in per_eval])
    if a.sum() == 0:
        return S
    a = a / a.sum()
    Sa_ = S @ a; den = float(a @ Sa_)
    return S - np.outer(Sa_, Sa_) / den if den > 0 else S

def generate(sources, bank, suites, kind, cfun, t_star=1.0, avg_T=AVG_T, eval_T=EVAL_T,
             n_per_source=200_000, seed=0, infinite_bank=False, topup=False):
    """Returns (sa_eval list per source, weights list, diagnostics dict)."""
    rid, per, sab = bank
    ev = sample_events(sources, kind, cfun, t_star, avg_T, n_per_source, seed)
    anchors = np.log(np.array([s["a_star"] for s in suites]))
    rng = np.random.default_rng(seed + 7)
    rho_eval = np.array([[cs.rho(a, b) for b in eval_T] for a in eval_T])

    # per-suite shape matrix at the evaluation periods, normalised to the anchor
    shapes, realised_sd, target_sd = [], [], []
    for s in suites:
        rows, scale = s["rows"], s["scale"]
        sa_e = bank_at(per, sab[rows], eval_T) * scale[:, None]
        anc = (bank_at(per, sab[rows], [t_star])[:, 0] if kind == "single"
               else bank_avgsa(per, sab[rows], avg_T)) * scale
        shapes.append(np.log(sa_e) - np.log(anc)[:, None])          # ln Sa(T) - ln anchor
        realised_sd.append(np.log(sa_e).std(axis=0, ddof=1))
        j = [int(np.argmin(np.abs(per - t))) for t in eval_T]
        target_sd.append(s["tgt_sig"][j])
    realised_sd = np.array(realised_sd); target_sd = np.array(target_sd)

    out_sa, out_w = [], []
    for e in ev:
        k = np.argmin(np.abs(np.log(e["a_star"])[:, None] - anchors[None, :]), axis=1)
        if infinite_bank:
            # draw the conditional spectrum straight from the GMM
            sa = np.empty((len(k), len(eval_T)))
            for ki, s in enumerate(suites):
                m = k == ki
                if not m.any(): continue
                j = [int(np.argmin(np.abs(per - t))) for t in eval_T]
                mu_c = s["tgt_mean"][j] - np.log(s["a_star"])     # relative to the anchor
                sg_c = s["tgt_sig"][j]
                Lc = np.linalg.cholesky(rho_eval * np.outer(sg_c, sg_c) + 1e-12 * np.eye(len(eval_T)))
                z = rng.standard_normal((m.sum(), len(eval_T))) @ Lc.T
                sa[m] = np.exp(np.log(e["a_star"][m])[:, None] + mu_c + z)
        else:
            pick = np.array([shapes[kk][rng.integers(len(shapes[kk]))] for kk in k], dtype=float)
            sa = np.exp(np.log(e["a_star"])[:, None] + pick)
            if topup:
                for ki in range(len(suites)):
                    m = k == ki
                    if not m.any(): continue
                    defi = target_sd[ki] ** 2 - realised_sd[ki] ** 2
                    S = _topup_cov(eval_T, defi, avg_T if kind != "single" else [t_star], rho_eval)
                    w_, V = np.linalg.eigh(S)
                    Lc = V @ np.diag(np.sqrt(np.clip(w_, 0, None)))
                    sa[m] *= np.exp(rng.standard_normal((m.sum(), len(eval_T))) @ Lc.T)
        out_sa.append(sa); out_w.append(e["weight"])
    return out_sa, out_w, dict(realised_sd=realised_sd, target_sd=target_sd)

def consistency(out_sa, out_w, hc, eval_T=EVAL_T):
    rows = []
    for j, T in enumerate(eval_T):
        g = hc[np.isclose(hc["T"], T)]
        lev = g.sa_g.values
        rate = np.zeros(len(lev)); var = np.zeros(len(lev))
        for sa, w in zip(out_sa, out_w):
            ind = sa[:, j][None, :] > lev[:, None]
            rate += (ind * w[None, :]).sum(axis=1)
            var += (ind * w[None, :] ** 2).sum(axis=1)
        for l, a, s, an in zip(lev, rate, np.sqrt(var), g.afe_nshm.values):
            rows.append(dict(T=T, sa_g=l, afe_nshm=an, afe_gen=a, gen_sd=s, ratio=a / an))
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- residual-shape generator
def _event_conditional(ev_m, ev_r, ev_eps, kind, cfun, eval_T, t_star, avg_T):
    """Per-event conditional mean and sd of ln Sa(eval_T) given the event's own anchor level."""
    mu_e, sig_e = mu_sig(ev_m, ev_r, eval_T, cfun)                 # (nT, n)
    if kind == "single":
        mu_a, sig_a = mu_sig(ev_m, ev_r, [t_star], cfun)
        mu_a, sig_a = mu_a[0], sig_a[0]
        rho = np.array([cs.rho(t, t_star) for t in eval_T])[:, None] * np.ones((1, len(ev_m)))
    else:
        mu_j, sig_j = mu_sig(ev_m, ev_r, avg_T, cfun)              # (nA, n)
        n = len(avg_T)
        R = np.array([[cs.rho(a, b) for b in avg_T] for a in avg_T])
        mu_a = mu_j.mean(axis=0)
        sig_a = np.sqrt(np.einsum("ij,ik,jk->k", R, sig_j, sig_j) / n ** 2)
        rxj = np.array([[cs.rho(t, tj) for tj in avg_T] for t in eval_T])   # (nT, nA)
        rho = (rxj @ sig_j) / (n * sig_a[None, :])
    rho = np.clip(rho, -0.999, 0.999)
    m = mu_e + rho * ev_eps[None, :] * sig_e
    s = sig_e * np.sqrt(1.0 - rho ** 2)
    return m.T, s.T, (mu_a + sig_a * ev_eps)      # (n, nT), (n, nT), (n,)

def generate_residual(sources, bank, suites, kind, cfun, t_star=1.0, avg_T=AVG_T, eval_T=EVAL_T,
                      n_per_source=200_000, seed=0, renorm=True, infinite_bank=False):
    """LEVEL from the event's own GMM conditional; SHAPE RESIDUAL from the record bank.

    ln Sa_e(T) = m_e(T) + s_e(T) * u_r(T), with u_r the record's standardised residual about
    its suite's conditional target.  renorm=True rescales u within each suite to unit variance,
    which restores the dispersion the greedy selection shrinks without inventing a random field.
    """
    rid, per, sab = bank
    ev = sample_events(sources, kind, cfun, t_star, avg_T, n_per_source, seed)
    anchors = np.log(np.array([s["a_star"] for s in suites]))
    rng = np.random.default_rng(seed + 11)
    jE = [int(np.argmin(np.abs(per - t))) for t in eval_T]
    rho_eval = np.array([[cs.rho(a, b) for b in eval_T] for a in eval_T])

    U, sd_raw = [], []
    for s in suites:
        rows, scale = s["rows"], s["scale"]
        lnS = np.log(bank_at(per, sab[rows], eval_T) * scale[:, None])
        ts = s["tgt_sig"][jE]
        deg = ts < 1e-9                      # the anchor period itself: conditional sd is 0
        u = np.where(deg, 0.0, (lnS - s["tgt_mean"][jE]) / np.where(deg, 1.0, ts))
        sd = u.std(axis=0, ddof=1)
        sd_raw.append(np.where(deg, np.nan, sd))
        if renorm:
            u = np.where(deg, 0.0, (u - u.mean(axis=0)) / np.where(sd < 1e-9, 1.0, sd))
        U.append(u)

    out_sa, out_w = [], []
    for e in ev:
        m, s_, a_lv = _event_conditional(e["mag"], e["rjb"], e["eps"], kind, cfun, eval_T, t_star, avg_T)
        if infinite_bank:
            Lc = np.linalg.cholesky(rho_eval + 1e-12 * np.eye(len(eval_T)))
            u = rng.standard_normal((len(e["mag"]), len(eval_T))) @ Lc.T
        else:
            k = np.argmin(np.abs(np.log(e["a_star"])[:, None] - anchors[None, :]), axis=1)
            u = np.array([U[kk][rng.integers(len(U[kk]))] for kk in k], dtype=float)
        out_sa.append(np.exp(m + s_ * u)); out_w.append(e["weight"])
    return out_sa, out_w, dict(u_sd=np.array(sd_raw))
