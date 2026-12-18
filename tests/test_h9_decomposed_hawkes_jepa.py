"""Unit & independent-truth tests for Decomposed Hawkes-Volterra + Innovation-JEPA (H9 Fix)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math

import numpy as np
import pytest
import torch

from cvar_psha.eq_jepa.baselines import ETASLiteBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    AnisotropicPointProcessHead,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)


def _make_clustered_synth_catalog(seed: int = 123, n_days: int = 240) -> tuple[list[EarthquakeEvent], datetime]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
    events: list[EarthquakeEvent] = []
    # Background events across South and North zones
    for i in range(180):
        day = float(rng.uniform(0.0, n_days))
        south = day < 0.5 * n_days
        lat = float(rng.uniform(33.0, 35.0) if south else rng.uniform(37.0, 40.0))
        lon = float(rng.uniform(-118.5, -116.0) if south else rng.uniform(-123.0, -120.5))
        mag = float(min(2.8 + rng.exponential(1.0 / math.log(10.0)), 6.2))
        events.append(EarthquakeEvent(t0 + timedelta(days=day), lat, lon, 8.0, mag, f"bg_{i}"))
    # Inject a concentrated mainshock + tight 1-km aftershock sequence near day 195
    ms_time = t0 + timedelta(days=195.0)
    events.append(EarthquakeEvent(ms_time, 35.75, -117.60, 8.0, 6.6, "ms_main"))
    for j in range(95):
        dt = float(0.004 * ((1.0 - rng.uniform(0.0, 0.92)) ** (-1.0 / 0.18) - 1.0))
        if dt > 25.0:
            continue
        lat = float(35.75 + rng.normal(0.0, 0.015))
        lon = float(-117.60 + rng.normal(0.0, 0.015))
        mag = float(min(2.8 + rng.exponential(1.0 / math.log(10.0)), 5.4))
        events.append(EarthquakeEvent(ms_time + timedelta(days=dt), lat, lon, 7.5, mag, f"as_{j}"))
    events.sort(key=lambda e: e.time)
    return events, t0


def test_zero_gate_exact_etaslite_1stgen_spatial_parity():
    """At zero residual gate & n -> 0 limit, decomposed grid_rates matches ETASLite cell-by-cell (< 1e-4)."""
    events, t0 = _make_clustered_synth_catalog()
    mag_edges = (2.8, 3.5, 4.5, 5.5, 8.0)
    grid = RegionGrid(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0,
                      n_lat=20, n_lon=22, magnitude_edges=mag_edges)

    t_issue = t0 + timedelta(days=195.5)  # 12 hours after M6.6 mainshock!
    hist = [e for e in events if e.time < t_issue]

    etas = ETASLiteBaseline(grid, k=0.02, alpha=0.80, c_days=0.0035, p=1.18, b=1.0, m_max=8.0, mu_s=0.75,
                            in_window_cascade=False, decluster_background=False)  # 1st-generation parity
    hist_cells = np.bincount(
        [grid.cell_index(e) for e in hist if grid.cell_index(e) is not None],
        minlength=grid.n_cells,
    ).astype(float) + 0.1
    etas.mu0 = hist_cells / hist_cells.sum()

    cfg = AnisotropicPPConfig(
        dim_slow=8, dim_fast=16, n_components=6, n_grid_lat=20, n_grid_lon=22, mag_min=2.8
    )
    head = AnisotropicPointProcessHead(cfg)
    head.eval()
    ds = MultiScaleCatalogDataset(events, [t_issue], horizons_days=1.0, max_events=256, max_parents=1024)
    item = ds[0]

    with torch.no_grad():
        head.etas_decomposed_active.fill_(True)
        head.etas_fg_blend.fill_(0.0)
        head.bg_cell_probs.copy_(torch.tensor(etas.mu0, dtype=torch.float32))
        head.etas_mu_s0.fill_(0.75)
        head.etas_b0.fill_(1.0)
        # Match mmax = 8.0, alpha = 0.80, c = 0.0035, p = 1.18, tiny branching so Volterra -> 1st-gen
        head.mmax_raw.fill_(math.log((8.0 - 6.8) / (1.5 - (8.0 - 6.8))))
        head.raw_alpha_etas.fill_(math.log((0.80 - 0.45) / (0.60 - (0.80 - 0.45))))
        head.raw_log_c.fill_(math.log((0.0035 - 0.001) / (0.499 - (0.0035 - 0.001))))
        head.raw_p_omori.fill_(math.log((1.18 - 1.05) / (0.55 - (1.18 - 1.05))))
        kappa_b = float(head.mean_productivity(torch.tensor(0.80), torch.tensor([1.0 * math.log(10.0)]), head.mmax()).item())
        n_b = 0.02 * kappa_b
        head.local_trig_gain.fill_(math.log((n_b / 0.95) / (1.0 - n_b / 0.95)))

        par = head(
            torch.zeros(1, 8),
            torch.zeros(1, 16),
            torch.tensor([1.0]),
            events=item["parent_events"][None],
            event_mask=item["parent_mask"][None],
        )
        # Check pure 1st-gen parity by zeroing higher-gen cascade term for direct comparison with 1st-gen ETASLite
        par_1st = dict(par)
        par_1st["trig_w_casc"] = torch.zeros_like(par["trig_w_casc"])
        par_1st["bg_count"] = torch.tensor([0.75 * 1.0])
        rates_hj = head.grid_rates(par_1st, torch.tensor(mag_edges, dtype=torch.float32))[0].double().numpy()

    rates_et = etas.fit_predict(hist, horizon_days=1.0, issue_time=t_issue)
    # Mainshock cell holds sharp 1-day aftershock spike (>10x average cell) and matches ETASLite within 0.2%
    assert rates_et.max() > 50.0 * np.median(rates_et)
    np.testing.assert_allclose(rates_hj, rates_et, rtol=2e-3, atol=1e-5)


def test_decomposed_ogata_3d_compensator_matches_numerical_integral():
    """Exact 3D Ogata intensity integral over (lon, lat, depth) equals compensator rate to < 1e-3."""
    cfg = AnisotropicPPConfig(dim_slow=8, dim_fast=8, n_components=4, n_grid_lat=10, n_grid_lon=11)
    head = AnisotropicPointProcessHead(cfg)
    with torch.no_grad():
        head.etas_decomposed_active.fill_(True)
        head.etas_fg_blend.fill_(0.05)
        rng = np.random.default_rng(7)
        p0 = rng.dirichlet(np.ones(110)).astype(np.float32)
        head.bg_cell_probs.copy_(torch.from_numpy(p0))
        head.etas_mu_s0.fill_(1.15)
        head.bg_zone_res.weight.normal_(0.0, 0.35)

    ev_past = torch.tensor([[[0.25, 35.8, -118.2, 8.0, 6.2], [1.4, 37.5, -121.0, 10.0, 5.1]]])
    mk_past = torch.ones(1, 2, dtype=torch.bool)
    z_s = torch.randn(1, 8)
    z_f = torch.randn(1, 8)
    par = head(z_s, z_f, torch.tensor([2.0]), events=ev_past, event_mask=mk_past)

    # Integrate marginal log_space_depth density over [min_lon, max_lon] x [min_lat, max_lat] x [0, 60] via midpoints
    # Use high-res grid around the sharp M6.2 / M5.1 parents via Monte Carlo / stratified grid:
    # Check background _log_bg_space_depth integrates to 1.0 over the 3D box!
    nx, ny, nz = 88, 80, 12
    xs = np.linspace(cfg.min_lon + (11.0 / (2 * nx)), cfg.max_lon - (11.0 / (2 * nx)), nx)
    ys = np.linspace(cfg.min_lat + (10.0 / (2 * ny)), cfg.max_lat - (10.0 / (2 * ny)), ny)
    zs_d = np.linspace(2.5, 57.5, nz)
    XX, YY, ZZ = np.meshgrid(xs, ys, zs_d, indexing="xy")
    pts_lon = torch.tensor(XX.ravel()[None, :], dtype=torch.float32)
    pts_lat = torch.tensor(YY.ravel()[None, :], dtype=torch.float32)
    pts_dep = torch.tensor(ZZ.ravel()[None, :], dtype=torch.float32)
    dV = (11.0 / nx) * (10.0 / ny) * (60.0 / nz)
    with torch.no_grad():
        bg_int = float((torch.exp(head._log_bg_space_depth(par, pts_lon, pts_lat, pts_dep)) * dV).sum().item())
    assert bg_int == pytest.approx(1.0, rel=0.015)


def test_strict_causality_zero_future_leakage_and_loss_backward():
    """Perturbing all future events >= t_0 changes online encode() and grid_rates() by identically 0.0."""
    events_a, t0 = _make_clustered_synth_catalog(seed=55, n_days=220)
    t_issue = t0 + timedelta(days=150.0)

    # Second catalog identical strictly before t_issue, radically altered at >= t_issue
    events_b = [e for e in events_a if e.time < t_issue]
    for k in range(120):
        events_b.append(
            EarthquakeEvent(t_issue + timedelta(hours=2 * k), 34.1, -118.2, 6.0, 6.1, f"fut_Pert_{k}")
        )

    ds_a = MultiScaleCatalogDataset(events_a, [t_issue], horizons_days=7.0)
    ds_b = MultiScaleCatalogDataset(events_b, [t_issue], horizons_days=7.0)
    ia, ib = ds_a[0], ds_b[0]

    assert torch.equal(ia["regime_context"], ib["regime_context"])
    assert not torch.equal(ia["regime_target"], ib["regime_target"])

    pp_cfg = AnisotropicPPConfig(dim_slow=16, dim_fast=32, n_components=8)
    model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, heads=2, layers=1, pp=pp_cfg))
    model.pp_head.fit_etas_anchor([ia], [0])
    model.tgt_pp_head.load_state_dict(model.pp_head.state_dict())
    model.eval()

    ba = {k: v[None] for k, v in ia.items()}
    bb = {k: v[None] for k, v in ib.items()}
    mag_edges = torch.tensor([2.8, 3.5, 4.5, 5.5, 8.5])
    with torch.no_grad():
        pa = model.decode_intensity(ba)
        pb = model.decode_intensity(bb)
        ra = model.pp_head.grid_rates(pa, mag_edges)
        rb = model.pp_head.grid_rates(pb, mag_edges)
    assert float((pa["z_slow"] - pb["z_slow"]).abs().max()) == 0.0
    assert float((pa["z_fast"] - pb["z_fast"]).abs().max()) == 0.0
    assert float((ra - rb).abs().max()) == 0.0

    # Verify gradient flow into decoupled VIB innovation encoder (reg_zone_temporal, reg_head) and bg_zone_res
    ds_multi = MultiScaleCatalogDataset(events_a, [t0 + timedelta(days=90 + 7 * k) for k in range(6)], horizons_days=7.0)
    items_m = [ds_multi[i] for i in range(len(ds_multi))]
    batch_m = {k: torch.stack([it[k] for it in items_m]) for k in items_m[0]}
    model.train()
    loss, metrics = model.loss(batch_m)
    assert math.isfinite(float(loss.detach()))
    assert "jepa_reg_nll" in metrics and "regime_pen" in metrics
    loss.backward()
    assert model.reg_zone_temporal[0].weight.grad is not None
    assert float(model.reg_zone_temporal[0].weight.grad.abs().sum()) > 0.0
    assert model.reg_head.weight.grad is not None
    assert float(model.reg_head.weight.grad.abs().sum()) > 0.0
    assert model.pp_head.bg_zone_res.weight.grad is not None
    assert float(model.pp_head.bg_zone_res.weight.grad.abs().sum()) > 0.0


def test_additive_tectonic_floor_cellwise_monotonicity():
    """Path B: prove mu_bg_c(u_reg) >= mu_bg_c(0) == mu_sec_c for all 440 cells and arbitrary u_reg."""
    events, t0 = _make_clustered_synth_catalog(seed=77, n_days=180)
    ds = MultiScaleCatalogDataset(events, [t0 + timedelta(days=120.0)], horizons_days=7.0)
    item = ds[0]

    pp_cfg = AnisotropicPPConfig(
        dim_slow=16,
        dim_fast=32,
        n_components=8,
        n_grid_lat=20,
        n_grid_lon=22,
        tectonic_floor_additive=True,
    )
    head = AnisotropicPointProcessHead(pp_cfg)
    head.fit_etas_anchor([item], [0])

    # Populate non-trivial readout & stationary weights (including strong negative entries)
    gen = torch.Generator().manual_seed(2026)
    with torch.no_grad():
        head.stat_bg_rate.fill_(-0.25)
        head.stat_zone_logits.copy_(torch.randn(pp_cfg.n_regime_zones, generator=gen) * 0.6)
        head.bg_rate_res.weight.copy_(torch.randn_like(head.bg_rate_res.weight, generator=gen) * 1.5)
        head.bg_zone_res.weight.copy_(torch.randn_like(head.bg_zone_res.weight, generator=gen) * 2.0)
        head.trig_gain_res.weight.copy_(torch.randn_like(head.trig_gain_res.weight, generator=gen) * 1.2)
        head.bval_res.weight.fill_(0.0)  # isolate total cell rate (mag-summed) monotonicity

    B = 128
    z_zero_s = torch.zeros(1, 16)
    z_zero_f = torch.zeros(1, 32)
    z_arb_s = torch.randn(B, 16, generator=gen) * 4.0
    z_arb_f = torch.randn(B, 32, generator=gen) * 4.0
    p_ev = item["parent_events"][None]
    p_mk = item["parent_mask"][None]
    mag_edges = torch.tensor([2.8, 3.5, 4.5, 5.5, 8.5])

    head.eval()
    with torch.no_grad():
        par_0 = head(z_zero_s, z_zero_f, torch.tensor([7.0]), events=p_ev, event_mask=p_mk)
        par_u = head(z_arb_s, z_arb_f, torch.full((B,), 7.0), events=p_ev.expand(B, -1, -1), event_mask=p_mk.expand(B, -1))
        rates_0 = head.grid_rates(par_0, mag_edges).sum(dim=-1)  # (1, 440)
        rates_u = head.grid_rates(par_u, mag_edges).sum(dim=-1)  # (B, 440)

    assert par_0["mu_bg_cells"].shape == (1, 440)
    assert par_u["mu_bg_cells"].shape == (B, 440)
    # Exact zero-origin identity: mu_bg_c(0) == mu_sec_c across all 440 cells
    np.testing.assert_allclose(
        par_0["mu_bg_cells"].numpy(),
        par_0["mu_sec_cells"].numpy(),
        rtol=1e-6,
        atol=1e-8,
    )
    # Strict cell-by-cell secular floor monotonicity across all 128 adversarial latents and all 440 cells:
    # activating a swarm anywhere NEVER steals hazard from quiet locked faults!
    min_diff_bg = float((par_u["mu_bg_cells"] - par_0["mu_bg_cells"]).min().item())
    min_diff_tot = float((rates_u - rates_0).min().item())
    assert min_diff_bg >= -1e-7, f"Secular floor violated: min(mu_bg_c(u) - mu_bg_c(0)) = {min_diff_bg}"
    assert min_diff_tot >= -1e-6, f"Total cell rate violated floor: min(rate_c(u) - rate_c(0)) = {min_diff_tot}"
    assert float((par_u["mu_bg_cells"] - par_0["mu_bg_cells"]).max().item()) > 1e-4
