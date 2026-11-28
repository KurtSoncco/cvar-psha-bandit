"""Build the long-format residual table the sigma-attribution fits read.

res = ln(obs / BSSA14 prediction) per intensity measure, ShakeMap outlier flags honoured.
Reproduces n = 5,019 / 5,210 / 5,041 / 5,286 / 5,369 rows over 54 events and 2,307-2,375
stations, matching interevent_decomposition.csv.
"""
import numpy as np, pandas as pd

IMS = ['pga', 'pgv', 'sa(0.3)', 'sa(1.0)', 'sa(3.0)']
R = pd.read_csv('l2/records_expanded.csv')
R['sta_id'] = R['net'].astype(str) + '.' + R['sta'].astype(str)
rows = []
for im in IMS:
    g = R[R[f'{im}_flag'] == 'clean']
    rows.append(pd.DataFrame(dict(
        im=im, res=np.log(g[f'{im}_gm'] / g[f'pred_{im}']),
        eid=g.eid.values, sta_id=g.sta_id.values, magtype=g.magtype.values,
        lnvs30=np.log(g.vs30.values / 760.0),
        vs30def=g.vs30_default760.values.astype(int),
        repi=g.repi_km.values, mag=g.mag.values)))
pd.concat(rows, ignore_index=True).to_csv('sigma_long.csv', index=False)
print(pd.concat(rows).groupby('im').size().to_string())
