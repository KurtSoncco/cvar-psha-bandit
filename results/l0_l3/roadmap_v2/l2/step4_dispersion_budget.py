"""What the 94-record bank can and cannot supply: the conditional-dispersion budget.

For every hazard level and evaluation period, compare
  (a) the GMM conditional sd  s(T) = sigma(T) * sqrt(1 - rho(T, anchor)^2)   -- the target
  (b) the sd actually realised by the selected suite of 20 records
  (c) the total marginal sd of the generated ln Sa(T) against BSSA14's own sigma(T)
and convert the deficit into its hazard consequence.
"""
import sys, time; sys.path.insert(0, '.')
import numpy as np, pandas as pd
import l2gen as G, l2core as L

t0 = time.time()
fit = L.load_fit('hazard_model_fit.json')
src = L.build_sources(fit, msig=0.12, r_max=160.0)
hc = pd.read_csv('hazard_curve_comparison.csv'); dis = pd.read_csv('nshm_disagg_summary.csv')
bank = G.load_bank('spectra.npz'); rid, per, sab = bank
c_g = G.fit_global_c(src, hc); cf = G.make_cfun(c_g)
su = G.build_suites(src, bank, cf, 'avgsa', t_star=1.0, disagg=dis, hc=hc)
jE = [int(np.argmin(np.abs(per - t))) for t in G.EVAL_T]

rows = []
for s in su:
    lnS = np.log(G.bank_at(per, sab[s['rows']], G.EVAL_T) * s['scale'][:, None])
    tgt = s['tgt_sig'][jE]
    real = lnS.std(axis=0, ddof=1)
    for T, tg, rl in zip(G.EVAL_T, tgt, real):
        rows.append(dict(return_period_yr=s['rp'], T=float(T), n_candidates=s['n_cand'],
                         n_distinct=s['n_distinct'], target_cond_sd=float(tg),
                         realised_cond_sd=float(rl), sd_ratio=float(rl / tg)))
D = pd.DataFrame(rows)
D.to_csv('dispersion_budget.csv', index=False)

print('conditional sd ratio (suite / GMM target), by period:')
print(D.groupby('T').sd_ratio.agg(['mean', 'min', 'max']).round(3).to_string())
print()
print('by return period (mean over the four periods):')
print(D.groupby('return_period_yr').sd_ratio.mean().round(3).to_string(), flush=True)

# marginal check: total sd of generated ln Sa(T) vs BSSA14 sigma(T), raw and renormalised
import gmm
mu_ref, sig_ref, _, _ = gmm.bssa14(np.array([7.0]), np.array([15.0]), 760.0, 0.0, G.EVAL_T)
marg = {}
for tag, kw in [('raw', dict(renorm=False)), ('renormalised', dict(renorm=True))]:
    sa, w, _ = G.generate_residual(src, bank, su, 'avgsa', cf, n_per_source=200_000, seed=0, **kw)
    S = np.vstack(sa); W = np.concatenate(w); W = W / W.sum()
    m = (W[:, None] * np.log(S)).sum(0)
    v = (W[:, None] * (np.log(S) - m) ** 2).sum(0)
    marg[tag] = np.sqrt(v)
M = pd.DataFrame(dict(T=G.EVAL_T, sd_raw=marg['raw'], sd_renorm=marg['renormalised']))
M.to_csv('dispersion_marginal.csv', index=False)
print(); print('rate-weighted marginal sd of generated ln Sa(T):')
print(M.round(4).to_string(index=False))
print('total %.0fs' % (time.time() - t0))
