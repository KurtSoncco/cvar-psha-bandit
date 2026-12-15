"""Audit fixes for the L0 seismicity layer (V15/F05, V10/F02, V5, F04).

Every check compares the code with an independent truth: a closed form, a known
generating parameter, scipy's bivariate-normal CDF, or a brute-force uncapped sum.
"""
from __future__ import annotations

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal

from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import (
    REF_ETAS_ALPHA,
    REF_ETAS_C_DAYS,
    REF_ETAS_P,
    CatalogWindowDataset,
    RegionGrid,
    select_triggering_history,
)
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPointProcessHead,
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
)
from cvar_psha.eq_jepa.model_pp import PointProcessHead, PPConfig, kijko_sellevoll_mmax

CATALOG = Path(__file__).resolve().parents[1] / "experiments" / "iter3" / "california_m2_catalog.csv"
M0 = 2.8


def _catalog_mags() -> np.ndarray:
    out = []
    with CATALOG.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m, la, lo, de = float(row["mag"]), float(row["lat"]), float(row["lon"]), float(row["depth"])
            if m >= M0 and 32 <= la <= 42 and -125 <= lo <= -114 and -5 <= de <= 60:
                out.append(m)
    return np.asarray(out)


def _gr_sample(n: int, b: float, mmax: float, seed: int) -> np.ndarray:
    beta = b * math.log(10.0)
    u = np.random.default_rng(seed).random(n)
    return M0 - np.log1p(-u * (1.0 - math.exp(-beta * (mmax - M0)))) / beta   # Baker Eq. 3.20 inverse


def _fit_mmax(mags: np.ndarray, steps: int = 400, lr: float = 0.05) -> PointProcessHead:
    """Gradient MLE of (b, mmax) through PointProcessHead.log_likelihood in training mode."""
    torch.manual_seed(0)
    h = PointProcessHead(PPConfig(dim=8, n_components=1))   # only the magnitude factor matters here
    h.train()
    opt = torch.optim.Adam([h.bval.bias, h.mmax_raw], lr=lr)
    m = torch.tensor(mags, dtype=torch.float32)[None]
    lon, lat, dep = torch.full_like(m, -119.0), torch.full_like(m, 37.0), torch.full_like(m, 8.0)
    mask = torch.ones_like(m, dtype=torch.bool)
    z, hz = torch.zeros(1, h.cfg.dim), torch.tensor([1.0])
    for _ in range(steps):
        ll = h.log_likelihood(h(z, hz), lon, lat, dep, m, mask, hz)
        opt.zero_grad()
        (-ll.sum() / m.shape[1]).backward()
        opt.step()
    return h


# ---------------------------------------------------------------- V15 / F05
@pytest.mark.skipif(not CATALOG.exists(), reason="repo catalogue missing")
def test_v15_catalogue_likelihood_support_and_fit():
    mags = _catalog_mags()
    assert mags.size > 19000 and abs(mags.max() - 7.2) < 1e-9
    beta = 1.0 / float(np.mean(mags - M0))
    head = PointProcessHead(PPConfig())
    head.eval()
    t = torch.tensor(mags, dtype=torch.float32)[None]
    for mm in (6.5, 7.0, 7.19, 7.2, 7.5, 8.5):
        ll = float(head.log_magnitude({"beta": torch.tensor([beta]), "mmax": torch.tensor(mm)}, t).sum())
        if mm < mags.max():
            assert ll == -math.inf, mm
        else:   # closed-form truncated-GR log-likelihood (Baker Eq. 3.19)
            ref = mags.size * math.log(beta) - beta * float(np.sum(mags - M0)) \
                - mags.size * math.log(-math.expm1(-beta * (mm - M0)))
            assert ll == pytest.approx(ref, rel=2e-5)
    fitted = float(_fit_mmax(mags, steps=150).mmax().detach())
    assert fitted >= 7.2                         # baseline code: 6.502
    assert fitted < 7.25                         # the MLE is the observed maximum
    # Baker 2022 L6169: K-S diverges when m_obs > m_min + (gamma + ln n)/beta (= 7.16 here)
    assert M0 + (0.5772 + math.log(mags.size)) * float(np.mean(mags - M0)) < mags.max()
    with pytest.raises(ValueError):
        kijko_sellevoll_mmax(mags, M0)
    assert PointProcessHead(PPConfig(dim=8, n_components=1)).set_mmax_from_catalog(mags) == pytest.approx(7.2, abs=1e-4)


def test_v15_synthetic_recovery_mle_and_kijko_sellevoll():
    true_mmax, fits, ks, smax = 7.0, [], [], []
    for seed in range(5):
        x = _gr_sample(50_000, b=0.8, mmax=true_mmax, seed=seed)
        smax.append(x.max())
        ks.append(kijko_sellevoll_mmax(x, M0))
        if seed < 3:
            fits.append(float(_fit_mmax(x, steps=120, lr=0.08).mmax().detach()))
    fits, ks, smax = map(np.asarray, (fits, ks, smax))
    assert np.all(fits >= smax[:3] - 1e-6)                # never below the data
    assert np.all(np.abs(fits - true_mmax) < 0.05)
    assert abs(ks.mean() - true_mmax) < 0.03               # bias-corrected point estimate
    assert abs(ks.mean() - true_mmax) < abs(smax.mean() - true_mmax)
    head = PointProcessHead(PPConfig(dim=8, n_components=1))
    assert head.set_mmax_from_catalog(x) == pytest.approx(ks[-1], abs=1e-4)
    assert float(head.mmax_obs) == pytest.approx(smax[-1], abs=1e-5)


def test_v15_hjepa_head_floor_and_checkpoint_compat():
    cfg = AnisotropicPPConfig(n_components=4)
    head = AnisotropicPointProcessHead(cfg)
    old_state = {k: v for k, v in head.state_dict().items() if k != "mmax_obs"}
    zs, zf, h = torch.zeros(1, cfg.dim_slow), torch.zeros(1, cfg.dim_fast), torch.tensor([7.0])
    fut = torch.tensor([[[0.5, 37.0, -119.0, 8.0, 8.9]]])          # an M8.9 above the initial range
    mask = torch.ones(1, 1, dtype=torch.bool)
    head.eval()
    with torch.no_grad():
        par = head(zs, zf, h)
        ll = head.log_likelihood(par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], mask, h)
    assert float(ll) == -math.inf                                  # truncated law: zero density
    head.train()
    par = head(zs, zf, h)
    ll = head.log_likelihood(par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], mask, h)
    assert math.isfinite(float(ll.detach())) and float(head.mmax().detach()) >= 8.9
    # a checkpoint written before the floor existed reproduces its old mmax exactly
    fresh = AnisotropicPointProcessHead(cfg)
    fresh.load_state_dict(old_state)
    assert float(fresh.mmax().detach()) == pytest.approx(6.8 + 1.5 / (1.0 + math.exp(-0.25)), abs=1e-6)


# ---------------------------------------------------------------- V10 / F02
def _set_component(head, mx, my, smaj, smin, th):
    with torch.no_grad():
        head.mu_lon_param.fill_(mx)
        head.mu_lat_param.fill_(my)
        head.ls_maj_param.fill_(math.log(smaj))
        head.ls_min_param.fill_(math.log(smin))
        head.raw_theta_param.fill_(math.atanh(th / (0.5 * math.pi)))


def _mvn_cells(cfg, mx, my, smaj, smin, th):
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]])
    cov = rot @ np.diag([smaj ** 2, smin ** 2]) @ rot.T
    mvn = multivariate_normal([mx, my], cov, abseps=1e-12, releps=1e-10, maxpts=200_000)
    lon_e = np.linspace(cfg.min_lon, cfg.max_lon, cfg.n_grid_lon + 1)
    lat_e = np.linspace(cfg.min_lat, cfg.max_lat, cfg.n_grid_lat + 1)
    X, Y = np.meshgrid(lon_e, lat_e)
    F = mvn.cdf(np.stack([X.ravel(), Y.ravel()], -1)).reshape(X.shape)
    cells = np.clip(F[1:, 1:] - F[1:, :-1] - F[:-1, 1:] + F[:-1, :-1], 0.0, None).ravel()
    return cells, F[-1, -1] - F[-1, 0] - F[0, -1] + F[0, 0]


def test_v10_cell_masses_and_normaliser_vs_scipy_bvn():
    cfg = AnisotropicPPConfig(n_components=1)
    node = 0.25 * math.sqrt(0.6)          # old 3-point GL node offset in a 0.5 deg cell
    cases = []
    for smin in (0.025, 0.05, 0.1, 0.3):
        for smaj in (0.05, 0.4, 1.0):
            if smaj < smin:
                continue
            for th in (0.0, 0.35, math.pi / 4, 1.2):
                for off in (node, node / 2, 0.25):          # on a node, between nodes, on a cell edge
                    cases.append((-119.25 + off, 36.75 + off, smaj, smin, th))
    cases += [(-124.85, 41.9, 0.6, 0.05, 0.35), (-114.1, 32.1, 0.3, 0.025, 1.2), (-124.9, 37.3, 1.0, 0.025, 0.0)]
    worst_norm, worst_cell = 0.0, 0.0
    for mx, my, smaj, smin, th in cases:
        head = AnisotropicPointProcessHead(cfg)
        head.eval()
        _set_component(head, mx, my, smaj, smin, th)
        with torch.no_grad():
            par = head(torch.zeros(1, cfg.dim_slow), torch.zeros(1, cfg.dim_fast), torch.tensor([7.0]))
        ref_cells, ref_norm = _mvn_cells(cfg, mx, my, smaj, smin, th)
        norm = float(par["norm_k"][0, 0])
        cell = par["cell_k"][0, :, 0].numpy().astype(np.float64)
        p_ref = ref_cells / ref_cells.sum()
        big = p_ref > 1e-3
        worst_norm = max(worst_norm, abs(norm / ref_norm - 1.0))
        worst_cell = max(worst_cell, float(np.max(np.abs(cell[big] / p_ref[big] - 1.0))))
    assert worst_norm < 0.01, worst_norm       # baseline: 0.0014x - 2.65x
    assert worst_cell < 0.01, worst_cell       # baseline: up to 99.8% relative error


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v10_density_integrates_to_one_by_monte_carlo(seed):
    """The model density is g/Z on the domain A, g the rotated Gaussian. Brute-force MC of
    int_A g/Z = P_g(A)/Z must be 1; this component straddles the western boundary (P_g(A) ~ 0.5)."""
    cfg = AnisotropicPPConfig(n_components=1, bg_uniform_eps=0.0)
    head = AnisotropicPointProcessHead(cfg)
    head.eval()
    smaj, smin, th = 1.0, 0.025, 0.35
    _set_component(head, -124.9, 37.3, smaj, smin, th)
    with torch.no_grad():
        par = head(torch.zeros(1, cfg.dim_slow), torch.zeros(1, cfg.dim_fast), torch.tensor([7.0]))
    rng = np.random.default_rng(seed)
    n = 2_000_000
    u, v = rng.normal(0, smaj, n), rng.normal(0, smin, n)
    x = float(par["mu_lon"][0, 0]) + u * math.cos(th) - v * math.sin(th)
    y = float(par["mu_lat"][0, 0]) + u * math.sin(th) + v * math.cos(th)
    p_in = np.mean((x >= cfg.min_lon) & (x <= cfg.max_lon) & (y >= cfg.min_lat) & (y <= cfg.max_lat))
    assert 0.3 < p_in < 0.7
    assert p_in / float(par["norm_k"][0, 0]) == pytest.approx(1.0, abs=0.003)


def test_v10_gradients_finite():
    cfg = AnisotropicPPConfig(n_components=6)
    head = AnisotropicPointProcessHead(cfg)
    par = head(torch.zeros(2, cfg.dim_slow), torch.zeros(2, cfg.dim_fast), torch.tensor([7.0, 7.0]))
    (par["norm_k"].log().sum() + par["cell_k"].clamp_min(1e-12).log().sum()).backward()
    for p in (head.mu_lon_param, head.ls_min_param, head.raw_theta_param):
        assert p.grad is not None and torch.isfinite(p.grad).all()


# ---------------------------------------------------------------- V5
def test_v5_moment_channel_matches_iaspei():
    t0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
    grid = RegionGrid(min_lat=32, max_lat=42, min_lon=-125, max_lon=-114)
    for m in (5.0, 6.0, 7.1):
        ev = [EarthquakeEvent(time=t0 - timedelta(days=3), latitude=37.0, longitude=-119.0, depth_km=8.0, magnitude=m)]
        item = CatalogWindowDataset(ev, grid, [t0], long_months=2)[0]
        truth = 10.0 ** (1.5 * (m + 6.07)) / 1e18      # Havskov 2010 Eq. 6.20, in 1e18 N m
        assert float(item["long_history"][-1, 1]) == pytest.approx(truth, rel=0.02)
        # same units as the H-JEPA dataset's moment channel
        ds = MultiScaleCatalogDataset(ev, [t0], long_months=2)
        assert float(ds[0]["long_history"][-1, 1]) == pytest.approx(float(item["long_history"][-1, 1]), rel=1e-5)


# ---------------------------------------------------------------- F04
def _sequence(seed: int = 1):
    rng = np.random.default_rng(seed)
    t0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
    ev = [EarthquakeEvent(time=t0 - timedelta(days=float(a)), latitude=37 + rng.normal(0, .5),
                          longitude=-119 + rng.normal(0, .5), depth_km=8.0,
                          magnitude=M0 + rng.exponential(1 / math.log(10)), event_id=f"bg{i}")
          for i, a in enumerate(rng.uniform(0.1, 29.9, 40))]
    t_main = 5.0
    ev.append(EarthquakeEvent(time=t0 - timedelta(days=t_main), latitude=37.0, longitude=-119.0,
                              depth_km=8.0, magnitude=7.0, event_id="main"))
    c, q = 0.05, 0.1
    u = rng.random(3000)
    dt = c * ((1 - u * (1 - (1 + t_main / c) ** (-q))) ** (-1 / q) - 1)   # Omori aftershock delays
    for i, d in enumerate(dt):
        ev.append(EarthquakeEvent(time=t0 - timedelta(days=t_main - float(d)), latitude=37 + rng.normal(0, .1),
                                  longitude=-119 + rng.normal(0, .1), depth_km=8.0,
                                  magnitude=min(M0 + rng.exponential(1 / math.log(10)), 5.5), event_id=f"as{i}"))
    return ev, t0


def _offspring(ages, mags, horizon, alpha, c, p):
    q = p - 1.0
    A = np.asarray(ages, dtype=np.float64) + c
    return 10 ** (alpha * (np.asarray(mags) - M0)) * (c / A) ** q * (-np.expm1(-q * np.log1p(horizon / A)))


def test_f04_mainshock_kept_and_triggered_sum_vs_uncapped():
    ev, t0 = _sequence()
    cap = MultiScaleCatalogDataset(ev, [t0], horizons_days=7.0, max_events=96)[0]
    full = MultiScaleCatalogDataset(ev, [t0], horizons_days=7.0, max_events=5000)[0]
    mk_c, mk_f = cap["event_mask"].numpy(), full["event_mask"].numpy()
    assert mk_f.sum() > 3000 and mk_c.sum() == 96
    assert (cap["events"][:, 4].numpy()[mk_c] >= 7.0 - 1e-6).any()            # baseline: dropped
    # brute-force uncapped direct-offspring sum under the HKJ06 reference kernel
    kern = (REF_ETAS_ALPHA, REF_ETAS_C_DAYS, REF_ETAS_P)
    ec, ef = cap["events"].numpy()[mk_c], full["events"].numpy()[mk_f]
    frac_ref = _offspring(ec[:, 0], ec[:, 4], 7.0, *kern).sum() / _offspring(ef[:, 0], ef[:, 4], 7.0, *kern).sum()
    assert frac_ref > 0.40                                                    # baseline: 0.069 (now 0.423)
    # and under the head's own (different) initial kernel, through the model code path
    head = AnisotropicPointProcessHead(AnisotropicPPConfig())
    head.eval()
    with torch.no_grad():
        zs, zf, h = torch.zeros(1, 64), torch.zeros(1, 128), torch.tensor([7.0])
        pc = head(zs, zf, h, events=cap["events"][None], event_mask=cap["event_mask"][None])
        pf = head(zs, zf, h, events=full["events"][None], event_mask=full["event_mask"][None])
    assert float(pc["first_gen_trig"]) / float(pf["first_gen_trig"]) > 0.25  # baseline: 0.070 (now 0.287)


def test_f04_selection_unchanged_below_budget_and_legacy_dataset():
    ages = np.array([3.0, 1.0, 0.2]); mags = np.array([3.0, 4.0, 2.9])
    assert select_triggering_history(ages, mags, 7.0, 5).tolist() == [0, 1, 2]
    ev, t0 = _sequence()
    grid = RegionGrid(min_lat=32, max_lat=42, min_lon=-125, max_lon=-114)
    item = CatalogWindowDataset(ev, grid, [t0], long_months=1, horizon_days=7, max_events=96)[0]
    m = item["event_mask"].numpy()
    assert (item["events"][:, 4].numpy()[m] >= 7.0 - 1e-6).any()
    ages_kept = item["events"][:, 0].numpy()[m]
    assert np.all(np.diff(ages_kept) <= 1e-9)        # still oldest-to-newest
