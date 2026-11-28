"""Portfolio CVaR with the measured spatial correlation of the within-event field.

Defect this fixes: the Level E portfolio run applies the Jayaram-Baker 2009 kernel to the
SITE term only and draws the record term spatially independent.  JB2009 is fitted to TOTAL
within-event residuals, so that implementation realises only

    rho_W(h) = rho_JB(h) * phi_S2S^2 / (phi_S2S^2 + phi_SS^2)

of the intended correlation -- 33-44% at these variance components.

Arms (all carry the Level E measured rank-3 event covariance; only the spatial kernel of the
within-event field changes):
  I    sites independent within the event
  S    JB2009 on the site term only              <- as implemented
  JB   JB2009 on the whole within-event field    <- the correct deployment
  MEAS measured site-term correlation (exponential fitted to site_spatial_correlation.csv)
  FULL within-event field fully correlated       <- upper bound
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import curve_fit
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib import imt as oqimt
from openquake.hazardlib.correlation import jbcorrelation

CFG = json.load(open('cfg_level_e_cvar.json'))
P, C = CFG['hazard']['params'], CFG['hazard']['med_scale_c']
TAU, PHI_S2S, PHI_SS = (np.array(CFG[k]) for k in ('tau', 'phi_s2s', 'phi_ss'))
CB, CS, CW = (np.array(CFG[k]) for k in ('Cb', 'Cs', 'Cw'))
BSSA_SIG = np.array(CFG['bssa_sigma']); SIG_ATTR = np.array(CFG['sigma_attributed'])
ARCH = CFG['archetypes']; PERIODS = [0.15, 0.30, 1.00]
IMTS = [oqimt.PGA(), oqimt.SA(0.3), oqimt.SA(1.0)]
G = BooreEtAl2014()
NS, NEV, SEED = CFG['n_sites'], CFG['n_events'], CFG['seed']

# measured site-term correlation -> exponential kernel with a nugget-reduced sill
sc = pd.read_csv('site_spatial_correlation.csv')
kern = lambda h, r0, b: r0 * np.exp(-3.0 * h / b)
(p0, pb), _ = curve_fit(kern, sc.sep_km.values, sc["corr"].values, p0=[0.5, 30.0],
                        bounds=([0.0, 1.0], [1.0, 500.0]))
print('measured site correlation fit: rho0 = %.3f, range b = %.1f km' % (p0, pb), flush=True)

def geometry(foot, seed=5):
    r = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, NS, endpoint=False)
    XY = np.c_[(foot / 2) * np.cos(ang), (foot / 2) * np.sin(ang)] * r.uniform(0.35, 1.0, (NS, 1))
    return XY, np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))

def chol(M):
    w, V = np.linalg.eigh(M)
    return V @ np.diag(np.sqrt(np.clip(w, 0, None)))

def kernels(D, arm):
    """Return (K_site, K_record) spatial correlation matrices per IM."""
    I = np.eye(NS)
    jb = {k: jbcorrelation(D, im, vs30_clustering=False) for k, im in enumerate(IMTS)}
    me = p0 * np.exp(-3.0 * D / pb); np.fill_diagonal(me, 1.0)
    one = np.ones((NS, NS))
    if arm == 'I':    return {k: I for k in range(3)}, {k: I for k in range(3)}
    if arm == 'S':    return jb, {k: I for k in range(3)}
    if arm == 'JB':   return jb, jb
    if arm == 'MEAS': return {k: me for k in range(3)}, {k: me for k in range(3)}
    if arm == 'FULL': return {k: one for k in range(3)}, {k: one for k in range(3)}
    raise ValueError(arm)

def sample_events(n, seed, XY):
    r = np.random.default_rng(seed)
    beta = P['b'] * np.log(10.0); u = r.random(n)
    m_b = 5.0 - np.log(1 - u * (1 - np.exp(-beta * (P['Mmax_bg'] - 5.0)))) / beta
    rr = CFG['r_max'] * np.sqrt(r.random(n)); th = r.uniform(0, 2 * np.pi, n)
    xy_b = np.c_[rr * np.cos(th), rr * np.sin(th)]
    m_f = np.clip(r.normal(P['Mchar'], 0.3, n), P['Mchar'] - 0.5, P['Mchar'] + 0.5)
    xy_f = np.tile([P['Rjb_fault'] * np.cos(np.pi / 4), P['Rjb_fault'] * np.sin(np.pi / 4)], (n, 1))
    mag = np.concatenate([m_b, m_f]); xy = np.vstack([xy_b, xy_f])
    w = np.concatenate([np.full(n, 10 ** P['log10_rate_bg'] / n),
                        np.full(n, 10 ** P['log10_rate_fault'] / n)])
    rjb = np.maximum(np.sqrt(((xy[:, None, :] - XY[None, :, :]) ** 2).sum(-1)), 0.5)
    return mag, rjb, w, r

def medians(mag, rjb):
    n = len(mag); mu = np.empty((n, NS, 3))
    for s in range(NS):
        ctx = np.recarray(n, dtype=np.dtype([('mag', float), ('rjb', float), ('vs30', float),
                                             ('rake', float), ('z1pt0', float), ('sids', np.uint32)]))
        ctx.mag = mag; ctx.rjb = rjb[:, s]; ctx.vs30 = 760.0; ctx.rake = 0.0
        ctx.z1pt0 = np.nan; ctx.sids = np.arange(n, dtype=np.uint32)
        me = np.zeros((3, n)); sg = np.zeros((3, n)); tu = np.zeros((3, n)); ph = np.zeros((3, n))
        G.compute(ctx, IMTS, me, sg, tu, ph)
        mu[:, s, :] = me.T + np.log(C)
    return mu

def asset_loss(sa, a, r):
    pc = norm.cdf(np.log(np.clip(sa, 1e-12, None) / a['theta']) / a['beta'])
    col = r.random(sa.shape) < pc
    ls = np.log(np.clip(sa, 1e-12, None))
    idr = np.exp(a['a'] + a['b'] * ls + a['c'] * ls ** 2 + a['sigma'] * r.standard_normal(sa.shape))
    return np.where(col, 1.0, np.minimum(1.0, idr / a['d_ult']))

def run(arm, foot, sigma_target=None, seed=SEED):
    XY, D = geometry(foot)
    Ksite, Krec = kernels(D, arm)
    Ls = {k: chol(Ksite[k] + 1e-9 * np.eye(NS)) for k in range(3)}
    Lr = {k: chol(Krec[k] + 1e-9 * np.eye(NS)) for k in range(3)}
    mag, rjb, w, r = sample_events(NEV, seed, XY)
    mu = medians(mag, rjb); n = len(mag)
    sig_meas = np.sqrt(TAU ** 2 + PHI_S2S ** 2 + PHI_SS ** 2)
    f_ = (np.asarray(sigma_target, float) / sig_meas) if sigma_target is not None else BSSA_SIG / sig_meas
    tau, s2s, ss = TAU * f_, PHI_S2S * f_, PHI_SS * f_
    Lb, Lc, Lw = chol(CB), chol(CS), chol(CW)
    dB = ((r.standard_normal((n, 3)) @ Lb.T) * tau)[:, None, :]
    z = r.standard_normal((n, NS, 3)) @ Lc.T
    dS = np.stack([(z[:, :, k] @ Ls[k].T) * s2s[k] for k in range(3)], axis=-1)
    y = r.standard_normal((n, NS, 3)) @ Lw.T
    dW = np.stack([(y[:, :, k] @ Lr[k].T) * ss[k] for k in range(3)], axis=-1)
    sa = np.exp(mu + dB + dS + dW)
    Y = np.zeros((n, NS, 3))
    for k in range(3):
        Y[:, :, k] = asset_loss(sa[:, :, k], ARCH[str(PERIODS[k])], r)
    # realised within-event correlation at the closest and widest pairs, Sa(1.0 s)
    wres = (dS + dW)[:, :, 2]
    cc = np.corrcoef(wres.T)
    iu = np.triu_indices(NS, 1)
    return Y.reshape(n, -1).mean(axis=1), w, sa, D[iu], cc[iu]

YS = np.concatenate([np.linspace(2e-4, 0.02, 60), np.linspace(0.021, 1.0, 80)])
def var_cvar(loss, w, alpha):
    lam = np.array([(w * (loss > y)).sum() for y in YS])
    p = 1.0 - np.exp(-lam); t = 1.0 - alpha
    if p[0] <= t: return 0.0, float(np.trapezoid(p, YS) / t)
    v = float(np.interp(np.log(t), np.log(np.clip(p[::-1], 1e-300, None)), YS[::-1]))
    m = YS >= v
    tail = float(np.trapezoid(np.clip(p[m], 0, None), YS[m])) if m.sum() > 1 else 0.0
    return v, float(v + (tail + p[-1] * (1.0 - YS[-1])) / t)

LBL = {'I': 'sites independent', 'S': 'JB2009 on the site term only (as implemented)',
       'JB': 'JB2009 on the whole within-event field', 'MEAS': 'measured site-term correlation',
       'FULL': 'within-event field fully correlated'}
rows, corr_rows = [], []
for sig_lbl, sig in [('BSSA14 sigma', None), ('attributed sigma', SIG_ATTR)]:
    for arm in ['I', 'S', 'JB', 'MEAS', 'FULL']:
        loss, w, sa, dd, cc = run(arm, CFG['footprint_km'], sigma_target=sig)
        v99, c99 = var_cvar(loss, w, 0.99); _, c90 = var_cvar(loss, w, 0.90)
        rows.append(dict(sigma=sig_lbl, arm=arm, label=LBL[arm], footprint_km=CFG['footprint_km'],
                         VaR99=v99, CVaR99=c99, CVaR90=c90,
                         mean_loss=float((w * loss).sum()),
                         rate_site0_sa1_gt_0p4=float((w * (sa[:, 0, 2] > 0.4)).sum()),
                         rho_W_nearest=float(cc[np.argmin(dd)]), d_nearest_km=float(dd.min()),
                         rho_W_mean=float(cc.mean())))
        if sig_lbl == 'BSSA14 sigma':
            for d_, c_ in zip(dd, cc): corr_rows.append(dict(arm=arm, sep_km=d_, rho_W=c_))
        print('%-16s %-46s CVaR99 %.5f  CVaR90 %.5f  rho_W(nearest) %.3f'
              % (sig_lbl, LBL[arm], c99, c90, rows[-1]['rho_W_nearest']), flush=True)

out = pd.DataFrame(rows)
for s in out['sigma'].unique():
    m = out['sigma'] == s
    out.loc[m, 'CVaR99_vs_independent'] = out.loc[m, 'CVaR99'] / out.loc[m & (out.arm == 'I'), 'CVaR99'].values[0]
    out.loc[m, 'CVaR90_vs_independent'] = out.loc[m, 'CVaR90'] / out.loc[m & (out.arm == 'I'), 'CVaR90'].values[0]
out.to_csv('portfolio_spatial_cvar.csv', index=False)
pd.DataFrame(corr_rows).to_csv('portfolio_realised_correlation.csv', index=False)

# footprint sweep: independent vs the corrected JB arm
sw = []
for foot in [10.0, 20.0, 40.0, 80.0, 160.0, 320.0]:
    for arm in ['I', 'S', 'JB']:
        loss, w, sa, dd, cc = run(arm, foot)
        _, c99 = var_cvar(loss, w, 0.99); _, c90 = var_cvar(loss, w, 0.90)
        sw.append(dict(footprint_km=foot, arm=arm, CVaR99=c99, CVaR90=c90))
    print('footprint %.0f km done' % foot, flush=True)
SW = pd.DataFrame(sw).pivot(index='footprint_km', columns='arm', values='CVaR99')
SW['S_vs_I'] = SW['S'] / SW['I']; SW['JB_vs_I'] = SW['JB'] / SW['I']
SW.to_csv('portfolio_footprint_sweep.csv')
print(); print(out[['sigma', 'arm', 'CVaR99', 'CVaR99_vs_independent', 'CVaR90_vs_independent',
                    'rho_W_nearest', 'rate_site0_sa1_gt_0p4']].round(5).to_string(index=False))
print(); print(SW.round(4).to_string())
