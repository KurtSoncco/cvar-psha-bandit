"""Seed replication for the spatial-correlation arms, at two portfolio footprints:
25 km (inside the JB2009 correlation length, matching the earlier L2 portfolio study)
and 80 km (the Level E portfolio footprint)."""
import numpy as np, pandas as pd, importlib.util, sys
spec = importlib.util.spec_from_file_location('s6', 'step6_portfolio_spatial.py')
sys.argv = ['x']
import io, contextlib
m = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(m)

rows = []
for foot in (25.0, 80.0):
    for arm in ['I', 'S', 'JB', 'MEAS', 'FULL']:
        for sd in range(5):
            loss, w, sa, dd, cc = m.run(arm, foot, seed=100 + sd)
            _, c99 = m.var_cvar(loss, w, 0.99); _, c90 = m.var_cvar(loss, w, 0.90)
            rows.append(dict(footprint_km=foot, arm=arm, seed=sd, CVaR99=c99, CVaR90=c90,
                             rho_W_nearest=float(cc[np.argmin(dd)]), d_min=float(dd.min()),
                             d_max=float(dd.max())))
        print(foot, arm, 'done', flush=True)
D = pd.DataFrame(rows); D.to_csv('portfolio_spatial_seeds.csv', index=False)
g = D.groupby(['footprint_km', 'arm']).agg(CVaR99_mean=('CVaR99', 'mean'), CVaR99_sd=('CVaR99', 'std'),
                                           CVaR90_mean=('CVaR90', 'mean'),
                                           rho=('rho_W_nearest', 'first')).reset_index()
for f in g.footprint_km.unique():
    b = g.loc[(g.footprint_km == f) & (g.arm == 'I'), 'CVaR99_mean'].values[0]
    b9 = g.loc[(g.footprint_km == f) & (g.arm == 'I'), 'CVaR90_mean'].values[0]
    g.loc[g.footprint_km == f, 'ratio99'] = g.loc[g.footprint_km == f, 'CVaR99_mean'] / b
    g.loc[g.footprint_km == f, 'ratio90'] = g.loc[g.footprint_km == f, 'CVaR90_mean'] / b9
    g.loc[g.footprint_km == f, 'ratio99_sd'] = g.loc[g.footprint_km == f, 'CVaR99_sd'] / b
g.to_csv('portfolio_spatial_summary.csv', index=False)
print(g.round(4).to_string(index=False))
