"""Production integration of the two validated L3 repairs, on the real 94-record set.

The band-factored encoder (C5) and the additive-elastic head (C6) were each validated
separately against a dense encoder with a free head.  Deployment requires them TOGETHER,
which has never been measured: the band-factored encoder restricts what the latent can
carry, and the additive-elastic head restricts how the latent may enter.  The combination
is the integration risk, so all four cells of the 2 x 2 are run on identical data, folds,
optimiser and budget sweep.

Gates re-measured on real records:
  C5  intervention selectivity >= 0.80 AND the band -> coordinate argmax is a permutation
  C6  elastic-limit slope d(ln IDR)/d(ln Sa) -> 1 at Sa = 1e-3 g
  sufficiency: held-out sigma(ln IDR) below the scalar-Sa interface bound 0.3420
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn
DT = torch.float64; torch.set_num_threads(8)
SEL_THRESHOLD, SA_BOUND = 0.80, 0.34197479631676475

gt = pd.read_csv('l2/l3_real_ground_truth.csv'); md = pd.read_csv('l2/accepted_records.csv')
z = np.load('l2/spectra.npz'); PER = z['periods']; SAB = z['rotd50_g']
RID = np.array([str(x) for x in z['record_id']])
j6 = int(np.argmin(np.abs(PER - 0.60))); SHAPE = np.log(SAB / SAB[:, [j6]])
rid2row = {r: i for i, r in enumerate(RID)}
d = gt[~gt.collapsed].copy(); d['row'] = [rid2row[r] for r in d.record_id]
d['lnsa'] = np.log(d.sa); d['y'] = np.log(d.max_idr)
X_shape = SHAPE[d.row.values]; lnsa = d.lnsa.values; y = d.y.values
recs = np.array(sorted(d.record_id.unique())); rng = np.random.default_rng(0); rng.shuffle(recs)
folds = np.array_split(recs, 5)
BANDS = {'0.04-0.15 s': (PER >= 0.04) & (PER < 0.15), '0.15-0.45 s': (PER >= 0.15) & (PER < 0.45),
         '0.45-1.5 s': (PER >= 0.45) & (PER < 1.5), '1.5-5.0 s': (PER >= 1.5) & (PER <= 5.0)}
BMASK = np.array(list(BANDS.values()))
print('runs %d  records %d' % (len(d), len(recs)), flush=True)

class Enc(nn.Module):
    def __init__(s, nin, k):
        super().__init__(); s.net = nn.Sequential(nn.Linear(nin, 64), nn.GELU(),
                                                  nn.Linear(64, 64), nn.GELU(), nn.Linear(64, k))
    def forward(s, x): return s.net(x)

class BandEnc(nn.Module):
    def __init__(s, masks):
        super().__init__(); s.masks = [torch.tensor(m) for m in masks]
        s.subs = nn.ModuleList([nn.Sequential(nn.Linear(int(m.sum()), 32), nn.GELU(),
                                              nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1)) for m in masks])
    def forward(s, x): return torch.cat([f(x[:, m]) for f, m in zip(s.subs, s.masks)], dim=1)

class Head(nn.Module):
    def __init__(s, k):
        super().__init__(); s.net = nn.Sequential(nn.Linear(k + 1, 64), nn.GELU(),
                                                  nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(s, zz, l): return s.net(torch.cat([zz, l[:, None]], dim=1))[:, 0]

class AddElHead(nn.Module):
    def __init__(s, k, a0=np.log(0.10), s0=0.5):
        super().__init__()
        s.c = nn.Sequential(nn.Linear(k, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        s.m = nn.Sequential(nn.Linear(k + 1, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
        s.a = nn.Parameter(torch.tensor(a0, dtype=DT))
        s.rho = nn.Parameter(torch.tensor(np.log(np.expm1(s0)), dtype=DT))
    def forward(s, zz, l):
        sc = torch.nn.functional.softplus(s.rho)
        u = sc * torch.nn.functional.softplus((l - s.a) / sc)
        mu = s.m(torch.cat([zz, u[:, None]], dim=1))[:, 0]
        m0 = s.m(torch.cat([zz, torch.zeros_like(u)[:, None]], dim=1))[:, 0]
        return l + s.c(zz)[:, 0] + (mu - m0)

def make(enc_kind, head_kind, k=4):
    enc = (BandEnc(BMASK) if enc_kind == 'band' else Enc(SHAPE.shape[1], k)).to(DT)
    head = (AddElHead(k) if head_kind == 'addel' else Head(k)).to(DT)
    return enc, head

def fit(enc_kind, head_kind, Xtr, Ltr, Ytr, epochs, seed):
    torch.manual_seed(seed)
    enc, head = make(enc_kind, head_kind)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        loss = ((head(enc(Xtr), Ltr) - Ytr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return enc, head

def cv(enc_kind, head_kind, epochs, seed=0):
    preds = np.full(len(d), np.nan)
    for f in range(5):
        te = np.isin(d.record_id.values, folds[f]); tr = ~te
        enc, head = fit(enc_kind, head_kind, torch.tensor(X_shape[tr], dtype=DT),
                        torch.tensor(lnsa[tr], dtype=DT), torch.tensor(y[tr], dtype=DT), epochs, seed + f)
        with torch.no_grad():
            preds[te] = head(enc(torch.tensor(X_shape[te], dtype=DT)),
                             torch.tensor(lnsa[te], dtype=DT)).numpy()
    return float(np.std(y - preds, ddof=1))

def selectivity(enc):
    base = torch.tensor(SHAPE, dtype=DT)
    with torch.no_grad(): z0 = enc(base).numpy()
    M = []
    for msk in BMASK:
        p = SHAPE.copy(); p[:, msk] += 0.25
        with torch.no_grad(): z1 = enc(torch.tensor(p, dtype=DT)).numpy()
        M.append(np.abs(z1 - z0).mean(axis=0))
    M = np.array(M); share = M / M.sum(axis=1, keepdims=True)
    argm = share.argmax(axis=1)
    R = np.corrcoef(z0, rowvar=False); iu = np.triu_indices(z0.shape[1], 1)
    ev = np.clip(np.linalg.eigvalsh(np.cov(z0, rowvar=False)), 0, None)
    return dict(selectivity=float(share.max(axis=1).mean()),
                permutation=bool(len(set(argm.tolist())) == len(argm)),
                mean_abs_corr=float(np.abs(R[iu]).mean()),
                eff_rank=float(ev.sum() ** 2 / (ev ** 2).sum()), share=share)

def slope_at(enc, head, sa, base, h=1e-5):
    with torch.no_grad():
        zz = enc(base)
        l = torch.tensor([np.log(sa), np.log(sa) + h], dtype=DT)
        p = head(zz.repeat(2, 1), l).numpy()
    return float((p[1] - p[0]) / h)

ARMS = [('dense', 'free',  'dense encoder + free head (unconstrained baseline)'),
        ('band',  'free',  'band-factored encoder only (C5 repair alone)'),
        ('dense', 'addel', 'additive-elastic head only (C6 repair alone)'),
        ('band',  'addel', 'band-factored encoder + additive-elastic head (integrated)')]
BUDGETS = [150, 300, 450, 600]
base1 = torch.tensor(SHAPE[[int(np.argsort(SHAPE.mean(axis=1))[len(SHAPE) // 2])]], dtype=DT)
SAGRID = np.geomspace(1e-3, 1.0, 160)

sweep, rows, curves, shares = [], [], {}, {}
for ek, hk, lab in ARMS:
    sgs = {b: cv(ek, hk, b) for b in BUDGETS}
    for b, s in sgs.items():
        sweep.append(dict(arm=lab, encoder=ek, head=hk, epochs=b, heldout_sigma=s))
    best = min(sgs, key=sgs.get)
    enc, head = fit(ek, hk, torch.tensor(X_shape, dtype=DT), torch.tensor(lnsa, dtype=DT),
                    torch.tensor(y, dtype=DT), best, seed=1)
    sel = selectivity(enc)
    with torch.no_grad():
        zz = enc(base1).repeat(len(SAGRID), 1)
        pred = head(zz, torch.tensor(np.log(SAGRID), dtype=DT)).numpy()
    curves[lab] = np.gradient(pred, np.log(SAGRID)); shares[lab] = sel.pop('share')
    r = dict(arm=lab, encoder=ek, head=hk, best_epochs=best, heldout_sigma=sgs[best],
             heldout_sigma_600=sgs[600],
             slope_Sa_1em3=slope_at(enc, head, 1e-3, base1),
             slope_Sa_0p05=slope_at(enc, head, 0.05, base1),
             slope_Sa_0p5=slope_at(enc, head, 0.5, base1), **sel)
    r['C5_verdict'] = 'PASS' if (r['permutation'] and r['selectivity'] >= SEL_THRESHOLD) else 'FAIL'
    r['C6_verdict'] = 'PASS' if abs(r['slope_Sa_1em3'] - 1.0) <= 1e-3 else 'FAIL'
    r['sufficiency_verdict'] = 'PASS' if r['heldout_sigma'] < SA_BOUND else 'FAIL'
    if hk == 'addel':
        r['yield_sa_learned'] = float(np.exp(head.a.item()))
    rows.append(r)
    print('%-58s sigma %.4f (@%d)  sel %.3f  slope(1e-3) %.6f  %s/%s/%s'
          % (lab, r['heldout_sigma'], best, r['selectivity'], r['slope_Sa_1em3'],
             r['C5_verdict'], r['C6_verdict'], r['sufficiency_verdict']), flush=True)

out = pd.DataFrame(rows); out.to_csv('l3_production_gates.csv', index=False)
pd.DataFrame(sweep).to_csv('l3_production_budget_sweep.csv', index=False)
np.savez('l3_production_curves.npz', sa=SAGRID, bands=np.array(list(BANDS.keys())),
         **{'slope__' + k: v for k, v in curves.items()},
         **{'share__' + k: v for k, v in shares.items()})
print(); print(out[['arm', 'best_epochs', 'heldout_sigma', 'selectivity', 'permutation',
                    'slope_Sa_1em3', 'C5_verdict', 'C6_verdict', 'sufficiency_verdict']].round(5).to_string(index=False))
