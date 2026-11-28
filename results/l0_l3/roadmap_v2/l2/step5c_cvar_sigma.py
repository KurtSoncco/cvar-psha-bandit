"""Full cascade run with Level E: does a vector event latent change CVaR?

Portfolio: 12 sites over a ~80 km footprint (deliberately wider than one JB2009
correlation length, so the shared EVENT term is distinguishable from the spatially
correlated site/record terms), 3 building types per site (T1 = 0.15, 0.30, 1.00 s)
matched to the measured IMs PGA, Sa(0.3 s), Sa(1.0 s).  36 assets, equal weight.

Arms differ in EXACTLY one thing each:
  A  no event level      extra component with the measured covariance T drawn
                         INDEPENDENTLY PER SITE  (same marginals, same cross-IM
                         correlation, nothing shared across sites)
  B  scalar event level  dB_k = tau_k * xi, one standard normal per event  (rank 1
                         across periods -- the cascade's current interface)
  C  Level E             dB ~ N(0, T) with the MEASURED cross-IM correlation (rank 3)

Total variance per IM is identical in all three arms and is held at BSSA14's own
sigma, so the NSHM-calibrated hazard of hazard_model_fit.json is preserved; only the
measured PROPORTIONS (tau^2 share and the cross-IM correlations) are imported from
Level E.  A fourth arm repeats C at the measured absolute sigma.
"""
import json, numpy as np, pandas as pd, sys
from scipy.stats import norm
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib import imt as oqimt
from openquake.hazardlib.correlation import jbcorrelation

CFG = json.load(open('cfg_level_e_cvar.json'))
P, C = CFG['hazard']['params'], CFG['hazard']['med_scale_c']
TAU, PHI_S2S, PHI_SS = (np.array(CFG[k]) for k in ('tau','phi_s2s','phi_ss'))
CB, CS, CW = (np.array(CFG[k]) for k in ('Cb','Cs','Cw'))
BSSA_SIG = np.array(CFG['bssa_sigma'])
ARCH = CFG['archetypes']; PERIODS = [0.15, 0.30, 1.00]
IMTS = [oqimt.PGA(), oqimt.SA(0.3), oqimt.SA(1.0)]
G = BooreEtAl2014()
NS, FOOT, NEV, SEED = CFG['n_sites'], CFG['footprint_km'], CFG['n_events'], CFG['seed']

rng0 = np.random.default_rng(5)
ang = np.linspace(0, 2*np.pi, NS, endpoint=False)
XY = np.c_[(FOOT/2)*np.cos(ang), (FOOT/2)*np.sin(ang)] * rng0.uniform(0.35, 1.0, (NS,1))
D = np.sqrt(((XY[:,None,:]-XY[None,:,:])**2).sum(-1))
RHO = {k: jbcorrelation(D, im, vs30_clustering=False) for k, im in zip(range(3), IMTS)}
L_SITE = {k: np.linalg.cholesky(RHO[k] + 1e-9*np.eye(NS)) for k in range(3)}

def sample_events(n, seed):
    r = np.random.default_rng(seed)
    beta = P['b']*np.log(10.0)
    u = r.random(n)
    m_b = 5.0 - np.log(1-u*(1-np.exp(-beta*(P['Mmax_bg']-5.0))))/beta
    rr = CFG['r_max']*np.sqrt(r.random(n)); th = r.uniform(0, 2*np.pi, n)
    xy_b = np.c_[rr*np.cos(th), rr*np.sin(th)]
    m_f = np.clip(r.normal(P['Mchar'], 0.3, n), P['Mchar']-0.5, P['Mchar']+0.5)
    xy_f = np.tile([P['Rjb_fault']*np.cos(np.pi/4), P['Rjb_fault']*np.sin(np.pi/4)], (n,1))
    mag = np.concatenate([m_b, m_f]); xy = np.vstack([xy_b, xy_f])
    w = np.concatenate([np.full(n, 10**P['log10_rate_bg']/n), np.full(n, 10**P['log10_rate_fault']/n)])
    rjb = np.maximum(np.sqrt(((xy[:,None,:]-XY[None,:,:])**2).sum(-1)), 0.5)
    return mag, rjb, w, r

def medians(mag, rjb):
    n = len(mag); mu = np.empty((n, NS, 3))
    for s in range(NS):
        ctx = np.recarray(n, dtype=np.dtype([('mag',float),('rjb',float),('vs30',float),
                                             ('rake',float),('z1pt0',float),('sids',np.uint32)]))
        ctx.mag = mag; ctx.rjb = rjb[:,s]; ctx.vs30 = 760.0; ctx.rake = 0.0
        ctx.z1pt0 = np.nan; ctx.sids = np.arange(n, dtype=np.uint32)
        me = np.zeros((3,n)); sg=np.zeros((3,n)); tu=np.zeros((3,n)); ph=np.zeros((3,n))
        G.compute(ctx, IMTS, me, sg, tu, ph)
        mu[:,s,:] = me.T + np.log(C)
    return mu

def asset_loss(sa, a, r):
    pc = norm.cdf(np.log(np.clip(sa,1e-12,None)/a['theta'])/a['beta'])
    col = r.random(sa.shape) < pc
    ls = np.log(np.clip(sa,1e-12,None))
    mu_i = a['a'] + a['b']*ls + a['c']*ls**2
    idr = np.exp(mu_i + a['sigma']*r.standard_normal(sa.shape))
    return np.where(col, 1.0, np.minimum(1.0, idr/a['d_ult']))

SIG_ATTR = np.array(CFG.get('sigma_attributed', [np.nan]*3))

def run_arm(arm, scale_to_bssa=True, seed=SEED, sigma_target=None):
    mag, rjb, w, r = sample_events(NEV, seed)
    mu = medians(mag, rjb)
    n = len(mag)
    sig_meas = np.sqrt(TAU**2 + PHI_S2S**2 + PHI_SS**2)
    if sigma_target is not None:
        f = np.asarray(sigma_target, float)/sig_meas
    else:
        f = (BSSA_SIG/sig_meas) if scale_to_bssa else np.ones(3)
    tau, s2s, ss = TAU*f, PHI_S2S*f, PHI_SS*f
    Lb = np.linalg.cholesky(CB + 1e-9*np.eye(3))
    Lw = np.linalg.cholesky(CW + 1e-9*np.eye(3))
    Lc = np.linalg.cholesky(CS + 1e-9*np.eye(3))
    # event term
    if arm == 'B':
        dB = (r.standard_normal(n)[:,None] * tau)[:,None,:]
    elif arm in ('C','C_meas'):
        dB = ((r.standard_normal((n,3)) @ Lb.T) * tau)[:,None,:]
    else:
        dB = np.zeros((n,1,3))
    # site term: spatially correlated across sites, cross-IM correlated
    z = r.standard_normal((n, NS, 3)) @ Lc.T
    dS = np.stack([(z[:,:,k] @ L_SITE[k].T)*s2s[k] for k in range(3)], axis=-1)
    # record term
    dW = (r.standard_normal((n, NS, 3)) @ Lw.T) * ss
    extra = np.zeros((n, NS, 3))
    if arm == 'A':   # same covariance as C, but drawn independently per SITE
        extra = ((r.standard_normal((n, NS, 3)) @ Lb.T) * tau)
    ln_sa = mu + dB + dS + dW + extra
    sa = np.exp(ln_sa)
    Y = np.zeros((n, NS, 3))
    for k in range(3):
        Y[:,:,k] = asset_loss(sa[:,:,k], ARCH[str(PERIODS[k])], r)
    return Y.reshape(n,-1).mean(axis=1), w, sa

YS = np.concatenate([np.linspace(2e-4, 0.02, 60), np.linspace(0.021, 1.0, 80)])
def var_cvar(loss, w, alpha):
    lam = np.array([(w*(loss > y)).sum() for y in YS])
    p = 1.0 - np.exp(-lam); t = 1.0 - alpha
    if p[0] <= t: return 0.0, float(np.trapezoid(p, YS)/t), lam
    v = float(np.interp(np.log(t), np.log(p[::-1]), YS[::-1]))
    m = YS >= v
    tail = float(np.trapezoid(np.clip(p[m],0,None), YS[m])) if m.sum()>1 else 0.0
    return v, float(v + (tail + p[-1]*(1.0-YS[-1]))/t), lam

rows=[]
ARMS = [('A','A  no event level (same covariance, per-site)', True, None),
        ('B','B  scalar event level (rank 1)', True, None),
        ('C','C  Level E: measured event covariance (rank 3)', True, None),
        ('C_meas','D  Level E at the measured absolute sigma', False, None),
        ('C_attr','E  Level E at the ATTRIBUTED sigma', False, SIG_ATTR)]
for arm, lbl, sc, st in ARMS:
    loss, w, sa = run_arm('C' if arm in ('C_meas','C_attr') else arm, scale_to_bssa=sc, sigma_target=st)
    v99, c99, lam = var_cvar(loss, w, 0.99)
    v90, c90, _ = var_cvar(loss, w, 0.90)
    rows.append(dict(arm=arm, label=lbl, VaR99=v99, CVaR99=c99, CVaR90=c90,
                     mean_loss=float((w*loss).sum()),
                     rate_site0_sa1_gt_0p4=float((w*(sa[:,0,2] > 0.4)).sum())))
    print("%-46s CVaR99 %.5f  CVaR90 %.5f  mean %.3e  site0 rate(Sa1>0.4g) %.3e"
          % (lbl, c99, c90, rows[-1]['mean_loss'], rows[-1]['rate_site0_sa1_gt_0p4']), flush=True)
out = pd.DataFrame(rows)
base = out.loc[out.arm=='A','CVaR99'].values[0]
out['CVaR99_vs_noevent'] = out.CVaR99/base
out['CVaR90_vs_noevent'] = out.CVaR90/out.loc[out.arm=='A','CVaR90'].values[0]
out.to_csv('cvar_sigma_rerun.csv', index=False)
print(); print(out[['arm','CVaR99','CVaR99_vs_noevent','CVaR90_vs_noevent']].round(5).to_string(index=False))
