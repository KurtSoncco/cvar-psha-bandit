"""ETASLite as a complete ETES forecast (review 2026-12-18, audit/H9_REVIEW.md).

The expected counts with ``in_window_cascade`` are checked against an independent branching
simulation (written here, not taken from baselines.py or model_hjepa.py); the declustered
background is checked on simulated catalogues with a known background map.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from cvar_psha.eq_jepa.baselines import ETASLiteBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid

H9_GRID = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0, n_lat=20, n_lon=22,
               magnitude_edges=(2.8, 3.5, 4.5, 5.5, 8.5))
ALPHA, P, C, B, MD = 0.8, 1.18, 0.0035, 1.0, 2.8


def _gr(rng, n, mmax):
    beta = B * math.log(10)
    return MD - np.log1p(-rng.random(n) * (1 - math.exp(-beta * (mmax - MD)))) / beta


def _mc_window_counts(rng, n_rep, k, mmax, t_par, m_par, mu_bg, horizon, only_after_issue=False):
    """Events of every generation in [0, horizon) per replicate: one parent at time t_par < 0
    (magnitude m_par; None for no parent) plus background immigrants at rate mu_bg on
    [0, horizon). Returns (all-generation counts, first-generation counts of the parent)."""
    rep, t, m, gen = [], [], [], []
    if m_par is not None:
        rep.append(np.arange(n_rep)); t.append(np.full(n_rep, float(t_par))); m.append(np.full(n_rep, float(m_par)))
        gen.append(np.zeros(n_rep, int))
    if mu_bg > 0:
        nb = rng.poisson(mu_bg * horizon, n_rep)
        r = np.repeat(np.arange(n_rep), nb)
        rep.append(r); t.append(rng.uniform(0, horizon, r.size)); m.append(_gr(rng, r.size, mmax))
        gen.append(np.full(r.size, -1))  # background immigrants (counted, generation "-1")
    rep, t, m, gen = (np.concatenate(v) for v in (rep, t, m, gen))
    counts = np.zeros(n_rep)
    first = np.zeros(n_rep)
    inwin = (t >= 0) & (t < horizon)
    np.add.at(counts, rep[inwin], 1.0)
    while t.size:
        nk = rng.poisson(k * 10 ** (ALPHA * (m - MD)))
        par = np.repeat(np.arange(t.size), nk)
        if par.size == 0:
            break
        tk = t[par] + C * ((1 - rng.random(par.size)) ** (-1 / (P - 1)) - 1)
        ok = tk < horizon
        if only_after_issue:  # children born before the issue time would be observed parents: drop them
            ok &= tk >= 0
        rep, t, gen = rep[par][ok], tk[ok], gen[par][ok] + 1
        m = _gr(rng, t.size, mmax)
        inwin = t >= 0
        np.add.at(counts, rep[inwin], 1.0)
        np.add.at(first, rep[inwin & (gen == 1)], 1.0)
    return counts, first


@pytest.mark.parametrize("horizon,age", [(1.0, 1.0 / 86400.0), (7.0, 1.0 / 86400.0), (7.0, 2.0)])
def test_in_window_cascade_matches_branching_simulation(horizon, age):
    """One M5.0 parent ``age`` days before the issue time at the centre of the H9 box, n = 0.54:
    the forecast total equals the simulated mean count of all generations in the window, and
    the legacy forecast equals the simulated first generation only. (For age > 0 the simulation
    also counts offspring of children born before the issue time, which a forecast conditioned on
    the observed history would see as parents; with age = 2 d this is allowed for by keeping only
    the parent's lineage born after the issue time.)"""
    grid = RegionGrid(**H9_GRID)
    mmax, k, m_par = 6.0, 0.14, 5.0
    issue = datetime(2010, 6, 1, tzinfo=timezone.utc)
    parent = [EarthquakeEvent(issue - timedelta(days=age), 37.0, -119.5, 8.0, m_par)]
    et = ETASLiteBaseline(grid, k=k, alpha=ALPHA, c_days=C, p=P, b=B, m_max=mmax, mu_s=0.0)
    legacy = ETASLiteBaseline(grid, k=k, alpha=ALPHA, c_days=C, p=P, b=B, m_max=mmax, mu_s=0.0,
                              in_window_cascade=False, decluster_background=False)
    n_branch = k * et.mean_productivity()
    assert 0.45 < n_branch < 0.6
    tot = et.fit_predict(parent, horizon, issue_time=issue).sum()
    tot_1st = legacy.fit_predict(parent, horizon, issue_time=issue).sum()
    rng = np.random.default_rng(20261218)
    cnt, first = _mc_window_counts(rng, 60000, k, mmax, -age, m_par, 0.0, horizon, only_after_issue=True)
    se, se1 = cnt.std(ddof=1) / math.sqrt(cnt.size), first.std(ddof=1) / math.sqrt(first.size)
    # forecast totals are in-box only; the out-of-box kernel mass from the box centre is < 0.3%
    assert abs(tot - cnt.mean()) < 4 * se + 0.004 * cnt.mean(), (tot, cnt.mean(), se)
    assert abs(tot_1st - first.mean()) < 4 * se1 + 0.004 * first.mean(), (tot_1st, first.mean(), se1)
    assert tot > 1.3 * tot_1st  # the cascade is not a small correction at n ~ 0.5


@pytest.mark.parametrize("horizon", [1.0, 7.0])
def test_background_cascade_matches_branching_simulation(horizon):
    """No history, background rate 2/day: forecast total = mu_s int_0^H W, as simulated."""
    grid = RegionGrid(**H9_GRID)
    mmax, k, mu = 6.0, 0.14, 2.0
    et = ETASLiteBaseline(grid, k=k, alpha=ALPHA, c_days=C, p=P, b=B, m_max=mmax, mu_s=mu)
    tot = et.fit_predict([], horizon, issue_time=datetime(2010, 6, 1, tzinfo=timezone.utc)).sum()
    rng = np.random.default_rng(7)
    cnt, _ = _mc_window_counts(rng, 60000, k, mmax, 0.0, None, mu, horizon)
    se = cnt.std(ddof=1) / math.sqrt(cnt.size)
    assert abs(tot - cnt.mean()) < 4 * se, (tot, cnt.mean(), se)
    assert tot > mu * horizon * 1.1


def test_poisson_limit_equals_legacy():
    """k = 0 (no triggering): the complete and legacy forecasts are identical."""
    grid = RegionGrid(**H9_GRID)
    issue = datetime(2010, 6, 1, tzinfo=timezone.utc)
    hist = [EarthquakeEvent(issue - timedelta(days=d), 36.0 + 0.1 * d, -120.0, 8.0, 3.0 + 0.2 * d) for d in range(1, 6)]
    a = ETASLiteBaseline(grid, k=0.0, mu_s=1.3).fit_predict(hist, 7.0, issue_time=issue)
    b = ETASLiteBaseline(grid, k=0.0, mu_s=1.3, in_window_cascade=False,
                         decluster_background=False).fit_predict(hist, 7.0, issue_time=issue)
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-15)


def _simulate_catalogue(seed, T, mu, K, mu0, mmax=8.0):
    """Branching ETES simulation on the 4 x 4 test grid (34-36 N, 118-116 W)."""
    rng = np.random.default_rng(seed)
    n0 = rng.poisson(mu * T)
    cell = rng.choice(16, size=n0, p=mu0)
    ii, jj = np.divmod(cell, 4)
    t, la, lo, m = rng.uniform(0, T, n0), 34 + 0.5 * (ii + rng.random(n0)), -118 + 0.5 * (jj + rng.random(n0)), _gr(rng, n0, mmax)
    acc = [(t, la, lo, m)]
    while t.size:
        par = np.repeat(np.arange(t.size), rng.poisson(K * 10 ** (ALPHA * (m - MD))))
        if par.size == 0:
            break
        tk = t[par] + C * ((1 - rng.random(par.size)) ** (-1 / (P - 1)) - 1)
        d = 0.5 + 0.006 * 0.01 * 10 ** (0.5 * m[par])
        r = d * np.sqrt(1 / (1 - rng.random(par.size)) ** 2 - 1)
        ang = 2 * math.pi * rng.random(par.size)
        lak = la[par] + r * np.sin(ang) / 110.57
        lok = lo[par] + r * np.cos(ang) / (111.32 * np.cos(np.radians(la[par])))
        ok = tk < T
        t, la, lo, m = tk[ok], lak[ok], lok[ok], _gr(rng, int(ok.sum()), mmax)
        acc.append((t, la, lo, m))
    return [np.concatenate([a[i] for a in acc]) for i in range(4)]


def test_declustered_background_recovers_parameters_and_map():
    """Joint EM of (mu_s, k, mu_0) on simulated catalogues with a known background map: mu_s and k
    within 3 pooled standard errors, and the background map closer to the truth (mean L1 over
    seeds) than the histogram of all events."""
    grid = RegionGrid(min_lat=34.0, max_lat=36.0, min_lon=-118.0, max_lon=-116.0, n_lat=4, n_lon=4,
                      magnitude_edges=(2.8, 3.5, 4.5, 5.5, 8.5))
    T0 = datetime(2000, 1, 1, tzinfo=timezone.utc)
    MU, K, T = 1.0, 0.12, 1500.0
    mu0 = np.array([4, 1, 1, 1, 1, 6, 1, 1, 1, 1, 3, 1, 1, 1, 1, 2], float)
    mu0 /= mu0.sum()
    ks, mus, sek, semu, l1_dec, l1_all = [], [], [], [], [], []
    for seed in range(1, 7):
        t, la, lo, m = _simulate_catalogue(seed, T, MU, K, mu0)
        evs = [EarthquakeEvent(T0 + timedelta(days=float(a)), float(b_), float(c_), 8.0, float(d_))
               for a, b_, c_, d_ in zip(t, la, lo, m)]
        dec = ETASLiteBaseline(grid)
        fi = dec.fit(evs, T0, T0 + timedelta(days=T))
        assert fi["decluster_background"] is True
        allh = ETASLiteBaseline(grid, decluster_background=False)
        allh.fit(evs, T0, T0 + timedelta(days=T))
        ks.append(fi["k"]); mus.append(fi["mu_s"]); sek.append(fi["se_k"]); semu.append(fi["se_mu_s"])
        l1_dec.append(np.abs(dec.mu0 - mu0).sum()); l1_all.append(np.abs(allh.mu0 - mu0).sum())
    n = len(ks)
    assert abs(np.mean(ks) - K) < 3 * np.sqrt(np.mean(np.square(sek)) / n), (ks, sek)
    assert abs(np.mean(mus) - MU) < 3 * np.sqrt(np.mean(np.square(semu)) / n), (mus, semu)
    assert np.mean(l1_dec) < np.mean(l1_all), (l1_dec, l1_all)


def test_mean_child_d_continuous_at_b_half():
    """Guard against b == 0.5 singularity (beta == 0.5 * ln(10)) in mean_child_d()."""
    grid = RegionGrid(**H9_GRID)
    d_lo = ETASLiteBaseline(grid, b=0.5 - 1e-6, k=0.1, mu_s=1.0).mean_child_d()
    d_mid = ETASLiteBaseline(grid, b=0.5, k=0.1, mu_s=1.0).mean_child_d()
    d_hi = ETASLiteBaseline(grid, b=0.5 + 1e-6, k=0.1, mu_s=1.0).mean_child_d()
    assert math.isfinite(d_mid)
    assert abs(d_mid - 0.5 * (d_lo + d_hi)) < 1e-6


def test_m20_parent_cutoff_marginalized_to_m28_matches_branching_mc():
    """ETASLite with m_d=2.0 cascades through M >= 2.0 intermediate offspring and projects
    exact thinned Gutenberg-Richter counts onto M >= 2.8 CSEP target bins."""
    grid = RegionGrid(**H9_GRID)
    mmax, m_d_sub, k_sub, m_par, horizon = 6.0, 2.0, 0.12, 4.8, 7.0
    issue = datetime(2010, 6, 1, tzinfo=timezone.utc)
    age = 1.0 / 86400.0
    parents = [
        EarthquakeEvent(issue - timedelta(days=age), 37.0, -119.5, 8.0, m_par),
        EarthquakeEvent(issue - timedelta(days=0.02), 37.05, -119.45, 8.0, 2.45),
    ]
    et20 = ETASLiteBaseline(grid, k=k_sub, alpha=ALPHA, c_days=C, p=P, b=B, m_max=mmax, mu_s=0.5, m_d=m_d_sub)
    assert 0.35 < k_sub * et20.mean_productivity() < 0.70
    pred_m28 = float(et20.fit_predict(parents, horizon, issue_time=issue).sum())

    # Independent M >= 2.0 branching simulation counting ONLY M >= 2.8 target events in [0, horizon)
    rng = np.random.default_rng(20261219)
    n_rep = 50000
    beta = B * math.log(10.0)
    gr20 = lambda n: m_d_sub - np.log1p(-rng.random(n) * (1.0 - math.exp(-beta * (mmax - m_d_sub)))) / beta

    rep_l, t_l, m_l = [], [], []
    for t_p, m_p in ((-age, m_par), (-0.02, 2.45)):
        rep_l.append(np.arange(n_rep))
        t_l.append(np.full(n_rep, t_p))
        m_l.append(np.full(n_rep, m_p))
    nb = rng.poisson(0.5 * horizon, n_rep)
    r_bg = np.repeat(np.arange(n_rep), nb)
    rep_l.append(r_bg)
    t_l.append(rng.uniform(0.0, horizon, r_bg.size))
    m_l.append(gr20(r_bg.size))

    rep, t, m = np.concatenate(rep_l), np.concatenate(t_l), np.concatenate(m_l)
    cnt28 = np.zeros(n_rep)
    in_tgt = (t >= 0.0) & (t < horizon) & (m >= 2.8)
    np.add.at(cnt28, rep[in_tgt], 1.0)
    while t.size:
        nk = rng.poisson(k_sub * 10.0 ** (ALPHA * (m - m_d_sub)))
        par = np.repeat(np.arange(t.size), nk)
        if par.size == 0:
            break
        tk = t[par] + C * ((1.0 - rng.random(par.size)) ** (-1.0 / (P - 1.0)) - 1.0)
        ok = (tk >= 0.0) & (tk < horizon)
        rep, t = rep[par][ok], tk[ok]
        m = gr20(t.size)
        np.add.at(cnt28, rep[m >= 2.8], 1.0)

    se = cnt28.std(ddof=1) / math.sqrt(n_rep)
    assert abs(pred_m28 - cnt28.mean()) < 4.0 * se + 0.005 * cnt28.mean(), (pred_m28, cnt28.mean(), se)


def test_cauchy_bg_cascade_spread_diffuses_interior_source_without_mass_gain():
    """cauchy_convolved spreads higher-generation in-window background cascades into neighbouring cells."""
    grid = RegionGrid(**H9_GRID)
    issue = datetime(2010, 6, 1, tzinfo=timezone.utc)
    center_cell = 10 * 22 + 11
    mu0 = np.zeros(grid.n_cells)
    mu0[center_cell] = 1.0

    et_loc = ETASLiteBaseline(grid, k=0.14, alpha=ALPHA, c_days=C, p=P, b=B, m_max=6.0, mu_s=2.0, bg_cascade_spread="in_cell_local")
    et_loc.mu0 = mu0.copy()
    r_loc = et_loc.fit_predict([], 7.0, issue_time=issue)

    et_cau = ETASLiteBaseline(grid, k=0.14, alpha=ALPHA, c_days=C, p=P, b=B, m_max=6.0, mu_s=2.0, bg_cascade_spread="cauchy_convolved")
    et_cau.mu0 = mu0.copy()
    r_cau = et_cau.fit_predict([], 7.0, issue_time=issue)

    # Local keeps 100% of mass in center_cell; Cauchy spreads cascade excess to neighbors while conserving interior mass (<0.3% box leak)
    assert abs(r_loc.sum() - r_loc[center_cell].sum()) < 1e-12
    assert r_cau.sum() - r_cau[center_cell].sum() > 0.01
    assert 0.997 * r_loc.sum() <= r_cau.sum() <= r_loc.sum() + 1e-12


def test_predict_windows_exact_parity_with_fit_predict():
    """Batched predict_windows matches per-window fit_predict to machine precision."""
    grid = RegionGrid(**H9_GRID)
    t0 = datetime(2010, 1, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(42)
    evs = [
        EarthquakeEvent(t0 + timedelta(days=float(rng.uniform(0, 40))), float(rng.uniform(33, 41)), float(rng.uniform(-123, -115)), 8.0, float(rng.uniform(2.0, 5.5)))
        for _ in range(120)
    ]
    evs.sort(key=lambda e: e.time)
    windows = [t0 + timedelta(days=10 + 5 * k) for k in range(6)]
    for cas_flag, spread, md in ((True, "in_cell_local", 2.8), (True, "cauchy_convolved", 2.0), (False, "in_cell_local", 2.8)):
        et = ETASLiteBaseline(grid, k=0.11, mu_s=0.8, in_window_cascade=cas_flag, bg_cascade_spread=spread, m_d=md)
        ref = np.stack([et.fit_predict([e for e in evs if e.time < tw], 7.0, issue_time=tw) for tw in windows])
        bat = et.predict_windows(evs, windows, 7.0)
        np.testing.assert_allclose(bat, ref, rtol=1e-12, atol=1e-13)
