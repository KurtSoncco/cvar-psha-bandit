"""G17/G22 repair: ratio-shape vs residual-shape conditioning, with per-period recalibration.

Published generator (ratio-shape): the record is scaled so its anchor equals the event's
sampled anchor level, so the event's anchor residual is transmitted RIGIDLY to every period.
Off the anchor the realised dispersion is then sigma(T*) instead of sigma(T)*sqrt(1-rho^2)
plus rho*sigma(T) -- which is the mechanism of the measured off-period overprediction.

Residual-shape: the LEVEL at every period comes from the event's own BSSA14 conditional
mean given its (M, R, eps); the record supplies only the standardised residual about that
conditional mean.  Optional renormalisation restores the conditional variance the greedy
selection shrinks, using the real records rather than an invented random field.
"""
import sys, json, time; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import l2gen as G, l2core as L, psha

t0 = time.time()
fit = L.load_fit('hazard_model_fit.json')
src = L.build_sources(fit, msig=0.12, r_max=160.0)
hc = pd.read_csv('hazard_curve_comparison.csv')
dis = pd.read_csv('nshm_disagg_summary.csv')
bank = G.load_bank('spectra.npz')
NPS = 200_000

c_g = G.fit_global_c(src, hc)
c_T = G.fit_per_period_c(src, hc, c_g)
cf_g, cf_T = G.make_cfun(c_g), G.make_cfun(c_T)
print('global c = %.4f ; per-period c =' % c_g, {k: round(v, 4) for k, v in c_T.items()}, flush=True)

def model_err(cfun):
    e = {}
    for T, g in hc.groupby('T'):
        a = psha.hazard_quadrature(src, T, g.sa_g.values, med_scale=float(cfun([T])[0]), n_sigma=3.0)
        e[float(T)] = float(np.sqrt(np.mean(np.log(a / g.afe_nshm.values) ** 2)))
    return e
print('model-vs-NSHM rms ln AFE, global :', {k: round(v, 4) for k, v in model_err(cf_g).items()})
print('model-vs-NSHM rms ln AFE, per-T  :', {k: round(v, 4) for k, v in model_err(cf_T).items()}, flush=True)

suites = {}
for kind, cf, tag in [('single', cf_g, 'single_g'), ('avgsa', cf_g, 'avgsa_g'), ('avgsa', cf_T, 'avgsa_T')]:
    suites[tag] = G.build_suites(src, bank, cf, kind, t_star=1.0, disagg=dis, hc=hc)

CONFIGS = [
    ('single-period, ratio-shape',        'ratio',    'single', 'single_g', cf_g, {}),
    ('AvgSa, ratio-shape',                'ratio',    'avgsa',  'avgsa_g',  cf_g, {}),
    ('single-period, residual-shape',     'residual', 'single', 'single_g', cf_g, dict(renorm=True)),
    ('AvgSa, residual-shape, raw',        'residual', 'avgsa',  'avgsa_g',  cf_g, dict(renorm=False)),
    ('AvgSa, residual-shape, renormalised', 'residual','avgsa',  'avgsa_g',  cf_g, dict(renorm=True)),
    ('AvgSa, residual-shape, renorm + per-period c', 'residual', 'avgsa', 'avgsa_T', cf_T, dict(renorm=True)),
    ('AvgSa, residual-shape, infinite bank', 'residual','avgsa', 'avgsa_g',  cf_g, dict(infinite_bank=True)),
]

rows, curves = [], []
for lbl, mode, kind, tag, cf, kw in CONFIGS:
    su = suites[tag]
    if mode == 'ratio':
        sa, w, dg = G.generate(src, bank, su, kind, cf, n_per_source=NPS, seed=0)
    else:
        sa, w, dg = G.generate_residual(src, bank, su, kind, cf, n_per_source=NPS, seed=0, **kw)
    cc = G.consistency(sa, w, hc); cc['config'] = lbl; curves.append(cc)
    for T, g in cc.groupby('T'):
        rows.append(dict(config=lbl, mode=mode, conditioning=kind, T=float(T),
                         ratio_median=float(g.ratio.median()), ratio_min=float(g.ratio.min()),
                         ratio_max=float(g.ratio.max()),
                         max_abs_dev=float(np.abs(g.ratio - 1).max())))
    print('%-46s' % lbl, np.round(cc.groupby('T').ratio.median().values, 4), 't=%.0fs' % (time.time() - t0), flush=True)
    if 'u_sd' in dg: np.save('_u_sd.npy', dg['u_sd'])

# analytic calibration floor: the fitted model's own curve against the official NSHM curve
for cfun, tag in [(cf_g, 'calibration floor, global c'), (cf_T, 'calibration floor, per-period c')]:
    for T, g in hc.groupby('T'):
        a = psha.hazard_quadrature(src, T, g.sa_g.values, med_scale=float(cfun([T])[0]), n_sigma=3.0)
        r = a / g.afe_nshm.values
        rows.append(dict(config=tag, mode='analytic', conditioning='-', T=float(T),
                         ratio_median=float(np.median(r)), ratio_min=float(r.min()),
                         ratio_max=float(r.max()), max_abs_dev=float(np.abs(r - 1).max())))

out = pd.DataFrame(rows)
out.to_csv('hazard_consistency_repair.csv', index=False)
pd.concat(curves, ignore_index=True).to_csv('hazard_consistency_curves.csv', index=False)
json.dump(dict(c_global=c_g, c_per_period=c_T), open('recalibration_c.json', 'w'), indent=1)

piv = out.pivot(index='T', columns='config', values='ratio_median')
print(); print(piv.round(4).to_string())
print(); print('within +-10% at all four periods:')
for c in piv.columns:
    print('  %-46s %s  worst dev %.1f%%' % (c, bool((piv[c].sub(1).abs() <= 0.10).all()),
                                            100 * piv[c].sub(1).abs().max()))
print('total %.0fs' % (time.time() - t0))
