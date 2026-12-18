"""Unit tests for Stage 2 upgrades:
1. Full-strength jointly ML-fitted subcritical ETASLiteBaseline (B0/B1, ``fit_kernel_params=True``).
2. Genuine stop-gradient EMA-target H-JEPA (``true_ema_jepa_targets=True``):
   - Zero dependency on fixed future-count linear anchors (``reg_tgt_anchor``, ``cell_tgt_anchor``, ``seq_tgt_anchor``).
   - Strict ``train_end_time`` causal boundary (zero validation/test event leakage into Stage-1 SSL targets).
   - Active Stage-1 EMA schedule for ``total_steps >= 1250`` (fixing the legacy ``K >= 1250`` no-op).
   - VICReg anti-collapse across ``z_reg``, ``z_cell``, and ``z_seq``.
3. Matched-capacity / sub-threshold Omori constant-latent baseline ``(c_m20)`` (``stationary_sub_trig=True``, ``s_bg_cap_override=1.25``).
4. Rhoades et al. (2011) per-earthquake W-test & joint window+seed block bootstrap.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p_add in (ROOT / "src", ROOT / "scripts", ROOT / "audit" / "experiments"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

from cvar_psha.eq_jepa.baselines import ETASLiteBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from run_stage2_true_jepa_and_action_consequence import (
    CA_BOX,
    MAG_EDGES,
    joint_window_seed_block_bootstrap_ci,
    rhoades_per_earthquake_w_test,
    simulate_neg_m20_stationary,
)


def _make_synthetic_m20_catalog(n_days: float = 320.0, seed: int = 123) -> list[EarthquakeEvent]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2010, 1, 1, tzinfo=timezone.utc)
    evs: list[EarthquakeEvent] = []
    # Background + 2 localized sequences
    n_bg = 240
    ts = np.sort(rng.uniform(0.0, n_days, size=n_bg))
    for i, td in enumerate(ts):
        m = 2.0 - math.log10(1.0 - rng.random() * 0.999) / 1.05
        la = float(rng.uniform(33.0, 40.0))
        lo = float(rng.uniform(-122.0, -116.0))
        evs.append(EarthquakeEvent(t0 + timedelta(days=float(td)), la, lo, 8.0, min(m, 6.4), f"bg_{i}"))
    # Inject an energetic cluster at day 140
    for j in range(95):
        dt = 0.005 * ((1.0 - rng.random()) ** (-1.0 / 0.20) - 1.0)
        if 140.0 + dt >= n_days:
            continue
        m = 2.0 - math.log10(1.0 - rng.random() * 0.998) / 0.95
        evs.append(
            EarthquakeEvent(
                t0 + timedelta(days=140.0 + min(dt, 45.0)),
                35.5 + float(rng.normal(0.0, 0.08)),
                -117.6 + float(rng.normal(0.0, 0.08)),
                7.0,
                min(m, 6.2),
                f"cl_{j}",
            )
        )
    evs.sort(key=lambda e: e.time)
    return evs


def test_b0_b1_fit_kernel_params_subcritical_and_improves_train_ll():
    evs = _make_synthetic_m20_catalog(n_days=320.0, seed=42)
    grid = RegionGrid(**CA_BOX, n_lat=10, n_lon=11, magnitude_edges=MAG_EDGES)
    t_start = datetime(2010, 1, 15, tzinfo=timezone.utc)
    t_end = datetime(2010, 10, 1, tzinfo=timezone.utc)
    t_eval = [datetime(2010, 10, 2, tzinfo=timezone.utc), datetime(2010, 10, 10, tzinfo=timezone.utc)]

    b1_fixed = ETASLiteBaseline(grid, m_d=2.0, fit_kernel_params=False, in_window_cascade=True, decluster_background=True)
    info_fix = b1_fixed.fit(evs, t_start, t_end)

    b1_ml = ETASLiteBaseline(
        grid, m_d=2.0, fit_kernel_params=True, max_branching_ratio=0.95, in_window_cascade=True, decluster_background=True
    )
    info_ml = b1_ml.fit(evs, t_start, t_end)

    assert info_ml["fit_kernel_params"] is True
    assert 0.0 < info_ml["branching_ratio"] <= 0.95 + 1e-6
    assert 0.35 <= info_ml["b"] <= 2.20
    assert info_ml["loglik"] >= info_fix["loglik"] - 1e-4

    rates_win = b1_ml.predict_windows(evs, t_eval, horizon_days=7.0)
    assert rates_win.shape == (2, grid.n_cells, grid.n_mag)
    assert np.all(np.isfinite(rates_win)) and np.all(rates_win > 0.0)


def test_true_ema_jepa_zero_anchor_dependency_and_train_cutoff_anti_leakage():
    evs_base = _make_synthetic_m20_catalog(n_days=300.0, seed=7)
    train_cutoff = datetime(2010, 8, 1, tzinfo=timezone.utc)
    # Issue times spanning right up to train_cutoff (so t0 + 28d crosses train_cutoff!)
    tr_issues = [
        datetime(2010, 5, 1, tzinfo=timezone.utc) + timedelta(days=14 * k)
        for k in range(7)
    ]

    # Create a second catalog identical BEFORE train_cutoff, but with 200 massive M6.5 earthquakes AFTER train_cutoff!
    evs_poisoned = [e for e in evs_base if e.time < train_cutoff] + [
        EarthquakeEvent(
            train_cutoff + timedelta(days=0.5 + 0.1 * k),
            35.5,
            -117.5,
            6.0,
            6.5,
            f"poison_{k}",
        )
        for k in range(120)
    ]
    evs_clean = [e for e in evs_base if e.time < train_cutoff]

    ds_clean = MultiScaleCatalogDataset(
        evs_clean,
        tr_issues,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        enable_spatial_field_jepa=True,
        enable_sequence_jepa=True,
        true_ema_jepa_targets=True,
        train_end_time=train_cutoff,
        **CA_BOX,
    )
    ds_poison = MultiScaleCatalogDataset(
        evs_poisoned,
        tr_issues,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        enable_spatial_field_jepa=True,
        enable_sequence_jepa=True,
        true_ema_jepa_targets=True,
        train_end_time=train_cutoff,
        **CA_BOX,
    )

    # Anti-leakage proof: every SSL target tensor and validity mask on training windows must be BIT-IDENTICAL!
    ssl_keys = (
        "events",
        "regime_context",
        "cell_field_context",
        "parent_seq_context",
        "future_regime_context",
        "future_cell_field_context",
        "future_parent_seq_context",
        "target_events",
        "future_long_history",
        "ssl_valid_base",
        "ssl_valid_reg",
        "ssl_valid_fast",
    )
    for i in range(len(ds_clean)):
        it_c = ds_clean[i]
        it_p = ds_poison[i]
        assert "regime_target" not in it_c
        assert "cell_field_target" not in it_c
        assert "parent_seq_target" not in it_c
        for k in ssl_keys:
            assert torch.allclose(it_c[k], it_p[k], atol=0.0, rtol=0.0), f"Leakage detected at window {i} key {k}!"

    # Zero-anchor proof: corrupting reg_tgt_anchor, cell_tgt_anchor, seq_tgt_anchor with NaNs must NOT affect loss()!
    pp_cfg = AnisotropicPPConfig(
        dim_slow=16,
        dim_fast=32,
        n_components=8,
        enable_spatial_field_jepa=True,
        fast_sequence_jepa=True,
        **CA_BOX,
    )
    model = TwoScaleHJEPA(
        TwoScaleHJEPAConfig(
            dim_slow=16,
            dim_fast=32,
            true_ema_jepa_targets=True,
            ema_force_active_schedule=True,
            pp=pp_cfg,
        )
    )
    model._fc_w = 0.0
    model._jepa_w = 1.0
    batch = next(iter(DataLoader([ds_clean[i] for i in range(len(ds_clean))], batch_size=7)))

    model.eval()
    gen_a = torch.Generator().manual_seed(2026)
    loss_before, _ = model.loss(batch, generator=gen_a)
    with torch.no_grad():
        model.reg_tgt_anchor.fill_(float("nan"))
        model.cell_tgt_anchor.fill_(float("nan"))
        model.seq_tgt_anchor.fill_(float("nan"))
    gen_b = torch.Generator().manual_seed(2026)
    loss_after, metrics = model.loss(batch, generator=gen_b)
    assert torch.isfinite(loss_after)
    assert torch.allclose(loss_before, loss_after, atol=1e-7)
    loss_after.backward()
    assert model.cell_enc[0].weight.grad is not None and torch.isfinite(model.cell_enc[0].weight.grad).all()
    assert model.reg_head.weight.grad is not None and torch.isfinite(model.reg_head.weight.grad).all()


def test_active_ema_schedule_above_1250_steps_and_c_m20_stationary_sub_trig():
    pp_cfg = AnisotropicPPConfig(
        dim_slow=16,
        dim_fast=32,
        n_components=8,
        enable_spatial_field_jepa=False,
        fast_sequence_jepa=False,
        stationary_sub_trig=True,
        s_bg_cap_override=1.25,
        **CA_BOX,
    )
    model = TwoScaleHJEPA(
        TwoScaleHJEPAConfig(
            dim_slow=16,
            dim_fast=32,
            ema_tau=0.992,
            true_ema_jepa_targets=True,
            pp=pp_cfg,
        )
    )
    # Perturb online reg_head and verify EMA target tracks >98% over K=1600 steps (where legacy 1 - 10/1600 = 0.99375 > 0.992 was a no-op)
    with torch.no_grad():
        p_init = model.tgt_reg_head.weight.clone()
        model.reg_head.weight.add_(2.0)
        p_target = model.reg_head.weight.clone()
    for step in range(1, 1601):
        model.update_target_ema(step=step, total_steps=1600)
    err_rel = float((model.tgt_reg_head.weight - p_target).norm() / (p_target - p_init).norm())
    assert err_rel < 0.05

    # Verify (c_m20) uses sub_trig_mass via stat_sub_trig_gain even when cell_latents is None
    model.pp_head.etas_decomposed_active.fill_(True)
    with torch.no_grad():
        model.pp_head.stat_sub_trig_gain.fill_(1.0)
    zs = torch.zeros((2, 16))
    zf = torch.zeros((2, 32))
    h = torch.tensor([7.0, 7.0])
    sub_m = torch.full((2, 440), 0.02)
    par_no_sub = model.pp_head(zs, zf, h, sub_trig_mass=torch.zeros_like(sub_m))
    par_with_sub = model.pp_head(zs, zf, h, sub_trig_mass=sub_m)
    assert torch.all(par_with_sub["total"] > par_no_sub["total"] + 0.1)


def test_rhoades_per_earthquake_w_test_and_joint_bootstrap():
    rng = np.random.default_rng(99)
    rates_b = rng.uniform(0.001, 0.02, size=(20, 440, 4))
    rates_a = rates_b.copy()
    ev_bins = [(w % 20, (17 * w) % 440, 0) for w in range(30)]
    for w, c, m in ev_bins:
        rates_a[w, c, m] *= 2.2
    # Normalize total expected events so compensator difference is 0
    rates_a *= rates_b.sum() / rates_a.sum()

    w_res = rhoades_per_earthquake_w_test(rates_a, rates_b, ev_bins)
    assert w_res["n_events"] == 30
    assert w_res["mean_compensated_ig"] > 0.3
    assert w_res["w_p_greater"] < 0.001

    ll_a = rng.normal(1.2, 0.2, size=(4, 24))
    ll_b = ll_a - 0.35
    pt, lo, hi = joint_window_seed_block_bootstrap_ci(ll_a, ll_b, np.ones(24), block_len=4, n_boot=1000)
    assert pt > 0.30 and lo > 0.20 and hi < 0.50


def test_b1_completeness_drift_immunity_and_nested_stationary_sub_trig():
    from run_stage2_true_jepa_and_action_consequence import apply_subthreshold_completeness_drift

    evs_complete = _make_synthetic_m20_catalog(n_days=340.0, seed=77)
    evs_drifted = apply_subthreshold_completeness_drift(evs_complete, seed=77)
    grid = RegionGrid(**CA_BOX, n_lat=10, n_lon=11, magnitude_edges=MAG_EDGES)
    t_start = datetime(2010, 1, 10, tzinfo=timezone.utc)
    t_end = datetime(2010, 11, 1, tzinfo=timezone.utc)

    b1_drift = ETASLiteBaseline(grid, m_d=2.0, fit_kernel_params=True, in_window_cascade=True, decluster_background=True)
    info = b1_drift.fit(evs_drifted, t_start, t_end)
    # GR b must be fitted strictly on complete M >= 2.8 targets (~1.0), NOT pulled down by missing M 2.0-2.8 events!
    assert 0.80 <= info["b"] <= 1.35
    assert info["target_thin_ratio"] is not None and 0.05 < info["target_thin_ratio"] < 0.90

    # Verify exact nesting: (a_ssl) with z_cell == 0 and stationary_sub_trig=True equals z_cell=None identically!
    pp_cfg = AnisotropicPPConfig(
        dim_slow=16,
        dim_fast=32,
        n_components=8,
        enable_spatial_field_jepa=True,
        fast_sequence_jepa=True,
        stationary_sub_trig=True,
        s_bg_cap_override=1.25,
        **CA_BOX,
    )
    m = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, true_ema_jepa_targets=True, pp=pp_cfg))
    m.pp_head.etas_decomposed_active.fill_(True)
    with torch.no_grad():
        m.pp_head.stat_sub_trig_gain.fill_(0.9)
    zs = torch.zeros((2, 16))
    zf = torch.zeros((2, 32))
    zc_zero = torch.zeros((2, 440, pp_cfg.cell_jepa_dim))
    h = torch.tensor([7.0, 7.0])
    sub_m = torch.full((2, 440), 0.03)
    par_zc_zero = m.pp_head(zs, zf, h, cell_latents=zc_zero, sub_trig_mass=sub_m)
    par_zc_none = m.pp_head(zs, zf, h, cell_latents=None, sub_trig_mass=sub_m)
    assert torch.allclose(par_zc_zero["total"], par_zc_none["total"], atol=1e-6)

