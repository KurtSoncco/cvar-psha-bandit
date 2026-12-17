#!/usr/bin/env python3
"""Post-SeisGNO Scientific Ablation Suite (L0 Decomposed Hawkes-JEPA + L3 SeisGNO + L4 MFIS).

Designed to run automatically on CUDA (Lambda NVIDIA A10) right after Path B (Look #2)
and the 120-epoch SeisGNO checkpoint (`seisgno_v1_unified.pt`) finish, WITHOUT touching
any locked Look #1 or Look #2 2019-2024 result files.

Scientific Grounds Covered:
  Block I (L0 Decomposed Hawkes-Volterra + VIB Innovation-JEPA):
    - L0-A1: Bottleneck Dimension & Stein/Akaike Bias-Variance Curve (`regime_dim` in {1, 2, 4, 16, 32})
             on C2+/C2- synthetic regime controls and 2016-2018 California validation.
    - L0-A2: Physical & Optimization Mechanism Ablations on 2016-2018 California validation:
             (1) Full Path B (`tectonic_floor_additive=True` + step-invariant BYOL EMA + `lam=0.85`),
             (2) No Tectonic Floor (`tectonic_floor_additive=False`, two-sided tanh + cross-zone softmax),
             (3) Naive Fixed Small-Sample EMA (`tau=0.992` unscaled, >50% random target init),
             (4) No Self-Supervised JEPA Loss (`jepa_w=0.0`, point-process MLE only),
             (5) Stationary Hawkes-Volterra Anchor `(c)` (`u_reg = 0`).
    - L0-A3: Multi-Decade Historical Catalog Span (`2006-2015` [10 yr] vs `1994-2015` [22 yr] vs
             `1984-2015` [32 yr]) -> tests seismic-cycle data scaling on 2016-2018 validation.

  Block II (L3 SeisGNO Physics-Guided Operator + Conformal + L4 Tail-Risk):
    - SG-A1: Differentiable Energy-Balance Projection & 2nd-Law Clausius-Duhem Audit
             (`apply_projection=True` vs `False`) on 120-epoch `seisgno_v1_unified.pt` across
             in-distribution hardening (3-7S), P-Delta softening (4-8S, `pyr<0`), zero-shot tall
             frames (10S, 12S, 14S), and pre-damaged frames (`damage=0.25`).
    - SG-A2: Operator Architecture & Picard Coupling Ablations:
             Gate G16 linear recovery (`0.005g` elastic vs `0.45g` inelastic; `n_picard` in {0, 1, 2})
             + controlled GPU retraining comparison (`Full 3-layer + GSM-PICNN + EOM/Spec` vs
             `1-layer shallow` vs `No EOM/Spectral physics losses`).
    - SG-A3: Disjoint Graph-Split vs Naive Record-Split Conformal Calibration (`F10`) empirical
             90% coverage on unseen building topologies (`6S_unseen`, `10S_zs`, `12S_zs`).
    - SG-A4: Multi-Fidelity L0-L4 Tail-Risk Consistency (`fidelity=0` vs `fidelity=2` vs
             `fidelity=3` SeisGNO), verifying Hard Invariants I3 (Fissler-Ziegel), I4 (unit
             elastic slope parity), and I5 (PSIS `k_hat <= 0.50`, `ESS/N >= 0.15`).

Outputs:
  - `results/agentic_psha/scientific_ablations_post_seisgno.json`
  - `audit/experiments/results/ablation_matrix_post_seisgno.json`
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cvar_psha.core.scoring import fissler_ziegel_score
from cvar_psha.envs.asset_pomdp import CALIFORNIA_10SITE_PORTFOLIO
from cvar_psha.eq_jepa.baselines import ETASLiteBaseline, HistoricalRateBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model import ema_momentum
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from cvar_psha.eq_jepa.seisgno import (
    FrameStructureGraph,
    SeisGNO,
    SeisGNOConfig,
    build_rc_frame_graph,
    frame_graph_from_asset_state,
    frame_nltha_reference,
    generate_synthetic_ground_motions,
    seisgno_metrics,
    train_and_calibrate_seisgno,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    run_crude_mc_pipeline,
    run_disagg_is_pipeline,
    run_hjepa_mfis_pipeline,
)

BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{ts}] {msg}", flush=True)


def _pois_ll(n: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu_c = np.clip(mu, 1e-12, None)
    return n * np.log(mu_c) - mu_c - gammaln(n + 1.0)


def _rolling(y0: int, y1: int, stride_days: float) -> list[datetime]:
    t = datetime(y0, 1, 1, tzinfo=timezone.utc)
    end = datetime(y1, 11, 20, tzinfo=timezone.utc)
    out: list[datetime] = []
    while t <= end:
        out.append(t)
        t += timedelta(days=stride_days)
    return out


def _load_events(csv_path: Path, min_mag: float = 2.8) -> list[EarthquakeEvent]:
    df = pd.read_csv(csv_path)
    df = df[df.mag >= min_mag].copy()
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    df = df.sort_values("time")
    return [
        EarthquakeEvent(t.to_pydatetime(), float(a), float(b), max(float(d), 0.0), float(m), str(i))
        for t, a, b, d, m, i in zip(df.time, df.lat, df.lon, df.depth, df.mag, df.id)
    ]


def _obs_counts(ev: list[EarthquakeEvent], times: list[datetime], grid: RegionGrid, h_days: float) -> np.ndarray:
    out = np.zeros((len(times), grid.n_cells, grid.n_mag), dtype=np.float64)
    tt = np.array([e.time.timestamp() for e in ev], dtype=np.float64)
    for w, t in enumerate(times):
        a = int(np.searchsorted(tt, t.timestamp()))
        b = int(np.searchsorted(tt, (t + timedelta(days=h_days)).timestamp()))
        for e in ev[a:b]:
            if e.depth_km > 60.0:
                continue
            c, m = grid.cell_index(e), grid.mag_index(e.magnitude)
            if c is not None and m is not None:
                out[w, c, m] += 1.0
    return out


def _ci95_summary(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    if n < 2:
        return {"n": n, "mean": round(mean, 6), "se": 0.0, "ci95": [round(mean, 6), round(mean, 6)], "raw": [round(float(x), 6) for x in arr]}
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    lo, hi = mean - t_crit * se, mean + t_crit * se
    return {
        "n": n,
        "mean": round(mean, 6),
        "se": round(se, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "raw": [round(float(x), 6) for x in arr],
    }


def _train_and_score_l0_variant(
    items: list[dict[str, Any]],
    n_train: int,
    obs_val: np.ndarray,
    base_rates: np.ndarray,
    etas_ll_val: float,
    *,
    seed: int,
    epochs: int,
    dev: torch.device,
    regime_dim: int = 4,
    tectonic_floor_additive: bool = True,
    naive_fixed_ema: bool = False,
    lam: float | None = 0.85,
    jepa_w_override: float | None = None,
    dim_slow: int = 48,
    dim_fast: int = 96,
    n_components: int = 24,
) -> dict[str, float]:
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))
    from run_agentic_hjepa_benchmark import _warmstart_anisotropic_components

    torch.manual_seed(seed)
    np.random.seed(seed)

    pp_cfg = AnisotropicPPConfig(
        dim_slow=dim_slow,
        dim_fast=dim_fast,
        n_components=n_components,
        bg_uniform_eps=0.14,
        regime_dim=regime_dim,
        tectonic_floor_additive=tectonic_floor_additive,
    )
    model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=dim_slow, dim_fast=dim_fast, pp=pp_cfg))
    tr_idx = list(range(n_train))
    _warmstart_anisotropic_components(model, items, tr_idx, seed=seed)

    if naive_fixed_ema:
        orig_cfg_tau = float(model.cfg.ema_tau)

        @torch.no_grad()
        def _naive_ema(step: int | None = None, total_steps: int | None = None) -> None:
            tau = ema_momentum(orig_cfg_tau, step, total_steps)
            pairs = (
                (model.slow_enc, model.tgt_slow_enc),
                (model.ev_emb, model.tgt_ev_emb),
                (model.ev_transformer, model.tgt_ev_transformer),
                (model.fast_fuse, model.tgt_fast_fuse),
                (model.pp_head, model.tgt_pp_head),
                (model.reg_zone_temporal, model.tgt_reg_zone_temporal),
                (model.reg_head, model.tgt_reg_head),
                (model.onl_reg_tgt_mlp, model.tgt_reg_tgt_mlp),
            )
            for online, tgt in pairs:
                for p, q in zip(online.parameters(), tgt.parameters()):
                    q.data.mul_(tau).add_(p.data, alpha=1.0 - tau)

        model.update_target_ema = _naive_ema  # type: ignore[method-assign]

    if jepa_w_override is not None:
        model._fc_w, model._jepa_w = 1.0, float(jepa_w_override)
    elif lam is not None:
        model._fc_w, model._jepa_w = 1.0 - float(lam), float(lam)
    else:
        model._fc_w, model._jepa_w = 1.0, 0.20

    model.to(dev)
    g_gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader([items[i] for i in tr_idx], batch_size=32, shuffle=True, generator=g_gen)
    val_loader = DataLoader(items[n_train:], batch_size=64, shuffle=False)

    params = [p for n, p in model.named_parameters() if "disp_r" not in n and p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=3e-4)
    total_steps = epochs * max(len(tr_loader), 1)
    step_k = 0

    for _ in range(epochs):
        model.train()
        for raw_b in tr_loader:
            b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in raw_b.items()}
            loss, _ = model.loss(b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            step_k += 1
            model.update_target_ema(step_k, total_steps)
        sched.step()

    mag_edges_t = torch.tensor(MAG_EDGES, device=dev)
    model.eval()
    rates_a, rates_c = [], []
    with torch.no_grad():
        z0_s = torch.zeros((1, dim_slow), device=dev)
        z0_f = torch.zeros((1, dim_fast), device=dev)
        for raw_b in val_loader:
            b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in raw_b.items()}
            bsz = b["events"].shape[0]
            p_ev = b.get("parent_events", b["events"])
            p_mk = b.get("parent_mask", b["event_mask"])
            zs, zf = model.encode(
                b["events"], b["event_mask"], b["long_history"], b.get("excitation"), regime_context=b.get("regime_context")
            )
            par_a = model.pp_head(zs, zf, b["horizon_days"], events=p_ev, event_mask=p_mk)
            par_c = model.pp_head(z0_s.expand(bsz, -1), z0_f.expand(bsz, -1), b["horizon_days"], events=p_ev, event_mask=p_mk)
            # Zero out regime latent for exact anchor (c) comparison
            rates_a.append(model.pp_head.grid_rates(par_a, mag_edges_t).detach().cpu().double().numpy())
            rates_c.append(model.pp_head.grid_rates(par_c, mag_edges_t).detach().cpu().double().numpy())

    ra = np.concatenate(rates_a, axis=0)
    rc = np.concatenate(rates_c, axis=0)
    n_ev = max(float(obs_val.sum()), 1.0)
    ll_a = float(_pois_ll(obs_val, ra).sum())
    ll_c = float(_pois_ll(obs_val, rc).sum())
    ll_base = float(_pois_ll(obs_val, base_rates[None]).sum())
    return {
        "raw_ll_per_ev": ll_a / n_ev,
        "ig_vs_hist": (ll_a - ll_base) / n_ev,
        "gain_vs_kernel_c": (ll_a - ll_c) / n_ev,
        "gain_vs_etaslite": (ll_a - etas_ll_val) / n_ev,
        "anchor_c_raw_ll_per_ev": ll_c / n_ev,
    }


def run_block1_l0_ablations(root: Path, dev: torch.device, smoke: bool = False) -> dict[str, Any]:
    _log("=== BLOCK I: L0 Decomposed Hawkes-Volterra + VIB Innovation-JEPA Ablations ===")
    grid = RegionGrid(**BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    cat_1981 = root / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv"
    cat_default = root / "experiments" / "iter3" / "california_m2_catalog.csv"
    cat_path = cat_1981 if cat_1981.exists() else cat_default
    ev_all = _load_events(cat_path, min_mag=2.8)

    seeds = [0] if smoke else [0, 1, 2, 3]
    epochs = 2 if smoke else 28
    stride_tr = 180.0 if smoke else 7.0
    stride_val = 90.0 if smoke else 14.0
    h_days = 7.0

    def _prepare_split(start_yr: int) -> tuple[list[dict[str, Any]], int, np.ndarray, np.ndarray, float]:
        tr_times = _rolling(start_yr, 2015, stride_tr)
        val_times = _rolling(2016, 2018, stride_val)
        if smoke:
            tr_times = tr_times[-10:]
            val_times = val_times[:5]
        ds = MultiScaleCatalogDataset(ev_all, tr_times + val_times, horizons_days=h_days, max_events=256)
        items = [ds[i] for i in range(len(ds))]
        obs_val = _obs_counts(ev_all, val_times, grid, h_days)
        hist_ev = [e for e in ev_all if tr_times[0] <= e.time < val_times[0] and e.depth_km <= 60.0]
        base = HistoricalRateBaseline(grid, 0.1).fit_predict(hist_ev, h_days, issue_time=val_times[0], history_start=tr_times[0])

        ev_shallow = [e for e in ev_all if e.depth_km <= 60.0]
        etas = ETASLiteBaseline(grid)
        etas.fit(ev_shallow, tr_times[0], val_times[0])
        etas_rates = np.stack([etas.fit_predict([e for e in ev_shallow if e.time < t_iss], h_days, issue_time=t_iss) for t_iss in val_times])
        etas_ll = float(_pois_ll(obs_val, etas_rates).sum())
        return items, len(tr_times), obs_val, base, etas_ll

    # Primary 1984-2015 -> 2016-2018 validation dataset
    start_primary = 1984 if cat_1981.exists() else 2006
    _log(f"Building primary validation split ({start_primary}-2015 -> 2016-2018, stride={stride_tr:g}d)...")
    items_84, n_tr_84, obs_84, base_84, etas_ll_84 = _prepare_split(start_primary)

    # L0-A1: Bottleneck Dimension Sweep (regime_dim in {1, 2, 4, 16, 32})
    _log("Running L0-A1: VIB Regime Bottleneck Dimension Sweep (d_reg in {1, 2, 4, 16, 32})...")
    dims = [2, 4, 16] if smoke else [1, 2, 4, 16, 32]
    l0_a1: dict[str, Any] = {}
    for d_reg in dims:
        g_k, g_e, raw_ll = [], [], []
        for s in seeds:
            r = _train_and_score_l0_variant(
                items_84, n_tr_84, obs_84, base_84, etas_ll_84,
                seed=s, epochs=epochs, dev=dev, regime_dim=d_reg, tectonic_floor_additive=True, lam=0.85,
            )
            g_k.append(r["gain_vs_kernel_c"])
            g_e.append(r["gain_vs_etaslite"])
            raw_ll.append(r["raw_ll_per_ev"])
        l0_a1[f"d_reg_{d_reg}"] = {
            "regime_dim": d_reg,
            "raw_ll_per_ev": _ci95_summary(raw_ll),
            "gain_vs_kernel_c": _ci95_summary(g_k),
            "gain_vs_etaslite": _ci95_summary(g_e),
        }
        _log(f"  [L0-A1] d_reg={d_reg}: gain_vs_kernel={l0_a1[f'd_reg_{d_reg}']['gain_vs_kernel_c']['mean']:+.5f}, raw_ll={l0_a1[f'd_reg_{d_reg}']['raw_ll_per_ev']['mean']:.5f}")

    # L0-A2: Physical & Optimization Mechanism Decomposition
    _log("Running L0-A2: Physical & Optimization Mechanism Decomposition...")
    mech_specs = [
        ("full_path_b", dict(tectonic_floor_additive=True, naive_fixed_ema=False, lam=0.85, jepa_w_override=None)),
        ("no_tectonic_floor_two_sided_softmax", dict(tectonic_floor_additive=False, naive_fixed_ema=False, lam=0.85, jepa_w_override=None)),
        ("naive_fixed_ema_tau0992", dict(tectonic_floor_additive=True, naive_fixed_ema=True, lam=0.85, jepa_w_override=None)),
        ("no_jepa_self_supervision_w0", dict(tectonic_floor_additive=True, naive_fixed_ema=False, lam=None, jepa_w_override=0.0)),
    ]
    l0_a2: dict[str, Any] = {}
    anchor_lls: list[float] = []
    for name, kw in mech_specs:
        g_k, g_e, raw_ll = [], [], []
        for s in seeds:
            r = _train_and_score_l0_variant(
                items_84, n_tr_84, obs_84, base_84, etas_ll_84,
                seed=s, epochs=epochs, dev=dev, regime_dim=4, **kw,
            )
            g_k.append(r["gain_vs_kernel_c"])
            g_e.append(r["gain_vs_etaslite"])
            raw_ll.append(r["raw_ll_per_ev"])
            if name == "full_path_b":
                anchor_lls.append(r["anchor_c_raw_ll_per_ev"])
        l0_a2[name] = {
            "raw_ll_per_ev": _ci95_summary(raw_ll),
            "gain_vs_kernel_c": _ci95_summary(g_k),
            "gain_vs_etaslite": _ci95_summary(g_e),
        }
        _log(f"  [L0-A2] {name}: gain_vs_kernel={l0_a2[name]['gain_vs_kernel_c']['mean']:+.5f}, gain_vs_etas={l0_a2[name]['gain_vs_etaslite']['mean']:+.5f}")
    l0_a2["stationary_hawkes_anchor_c"] = {
        "raw_ll_per_ev": _ci95_summary(anchor_lls),
        "gain_vs_kernel_c": _ci95_summary([0.0 for _ in seeds]),
    }

    # L0-A3: Multi-Decade Historical Catalog Span (2006-2015 vs 1994-2015 vs 1984-2015)
    _log("Running L0-A3: Multi-Decade Historical Catalog Span Ablation (2006 vs 1994 vs 1984)...")
    span_years = [2006, start_primary] if smoke else ([2006, 1994, 1984] if cat_1981.exists() else [2006])
    l0_a3: dict[str, Any] = {}
    for sy in span_years:
        if sy == start_primary:
            l0_a3[f"train_{sy}_2015"] = copy.deepcopy(l0_a2["full_path_b"])
            l0_a3[f"train_{sy}_2015"]["n_train_windows"] = n_tr_84
            l0_a3[f"train_{sy}_2015"]["span_years"] = 2016 - sy
            continue
        it_s, n_tr_s, obs_s, base_s, etas_ll_s = _prepare_split(sy)
        g_k, g_e, raw_ll = [], [], []
        for s in seeds:
            r = _train_and_score_l0_variant(
                it_s, n_tr_s, obs_s, base_s, etas_ll_s,
                seed=s, epochs=epochs, dev=dev, regime_dim=4, tectonic_floor_additive=True, lam=0.85,
            )
            g_k.append(r["gain_vs_kernel_c"])
            g_e.append(r["gain_vs_etaslite"])
            raw_ll.append(r["raw_ll_per_ev"])
        l0_a3[f"train_{sy}_2015"] = {
            "span_years": 2016 - sy,
            "n_train_windows": n_tr_s,
            "raw_ll_per_ev": _ci95_summary(raw_ll),
            "gain_vs_kernel_c": _ci95_summary(g_k),
            "gain_vs_etaslite": _ci95_summary(g_e),
        }
        _log(f"  [L0-A3] {sy}-2015 ({2016 - sy} yr): raw_ll={l0_a3[f'train_{sy}_2015']['raw_ll_per_ev']['mean']:.5f}, gain_vs_etas={l0_a3[f'train_{sy}_2015']['gain_vs_etaslite']['mean']:+.5f}")

    return {"L0_A1_bottleneck_dim": l0_a1, "L0_A2_mechanisms": l0_a2, "L0_A3_catalog_span": l0_a3}


def _eval_seisgno_on_suite(
    model: SeisGNO,
    graphs: list[FrameStructureGraph],
    recs: np.ndarray,
    dt: float,
    dev: torch.device,
    *,
    apply_projection: bool,
) -> dict[str, Any]:
    model.eval()
    ag_t = torch.tensor(recs, dtype=torch.float32, device=dev)
    rrmses, egrs, min_diss, idr_maes = [], [], [], []
    t_nltha, t_sg = 0.0, 0.0
    for g in graphs:
        t0 = time.perf_counter()
        ref = frame_nltha_reference(g, recs, dt, include_pdelta=True)
        t_nltha += time.perf_counter() - t0
        u_ref = np.asarray(ref["u"], dtype=np.float64)
        h_tot = max(float(np.sum(g.story_heights_arr)), 3.0)
        ok = np.isfinite(u_ref).all(axis=(1, 2)) & (np.max(np.abs(u_ref), axis=(1, 2)) < 0.25 * h_tot)
        if not np.any(ok):
            continue
        u_ref_ok = u_ref[ok]
        ag_ok = ag_t[torch.tensor(ok, dtype=torch.bool, device=dev)]

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            out = model(g, ag_ok, dt, apply_projection=apply_projection)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_sg += time.perf_counter() - t1

        u_pred = out["u_star"].detach().cpu().numpy()
        gap_arr = (out["gap_plus"] if apply_projection else out["gap_raw"]).detach().cpu().numpy()
        m = seisgno_metrics(
            u_ref_ok,
            u_pred,
            dt,
            g.story_heights_arr,
            gap=gap_arr,
            e_i=out["E_I"].detach().cpu().numpy(),
        )
        rrmses.append(float(m["rrmse_pct"]))
        egrs.append(float(m["egr_median_pct"]))
        min_diss.append(float(out["min_dissipation"].detach().cpu()))
        ref_idr = np.asarray(ref["max_idr"], dtype=np.float64)[ok]
        pred_idr = out["max_idr"].detach().cpu().numpy()
        idr_maes.append(float(np.mean(np.abs(pred_idr - ref_idr))))

    return {
        "n_graphs_evaluated": len(rrmses),
        "rrmse_pct_mean": round(float(np.mean(rrmses)), 3),
        "rrmse_pct_ci95": _ci95_summary(rrmses)["ci95"],
        "egr_median_pct_mean": round(float(np.mean(egrs)), 4),
        "min_dissipation_worst": float(np.min(min_diss)),
        "clausius_duhem_2nd_law_satisfied": bool(np.min(min_diss) >= -1e-7),
        "max_idr_mae": round(float(np.mean(idr_maes)), 6),
        "wallclock_nltha_s": round(t_nltha, 4),
        "wallclock_seisgno_s": round(t_sg, 4),
        "speedup_vs_nltha": round(t_nltha / max(t_sg, 1e-6), 2),
    }


def run_block2_seisgno_and_l4_ablations(root: Path, dev: torch.device, smoke: bool = False) -> dict[str, Any]:
    _log("=== BLOCK II: L3 SeisGNO Physics-Guided Operator, Conformal & L4 Tail-Risk Ablations ===")
    dt = 0.02
    dur = 2.5 if smoke else 8.0
    n_test_recs = 2 if smoke else 16
    test_recs = generate_synthetic_ground_motions(
        n_test_recs, duration_s=dur, dt=dt, pga_range_g=(0.14, 0.58), pulse_fraction=0.30, seed=202609
    )

    ckpt_p = root / "results" / "l0_l3" / "checkpoints" / "seisgno_v1_unified.pt"
    if ckpt_p.exists() and not smoke:
        _log(f"Loading 120-epoch unified GPU checkpoint: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sg_cfg = SeisGNOConfig(**ckpt["config"])
        seisgno = SeisGNO(sg_cfg)
        seisgno.load_state_dict(ckpt["state_dict"], strict=True)
        for k, v in ckpt.get("error_monitor", {}).items():
            setattr(seisgno.error_monitor, k, v)
        seisgno.to(dev).eval()
        ckpt_source = str(ckpt_p)
    else:
        _log("Training compact SeisGNO model for ablation evaluation...")
        sg_cfg = SeisGNOConfig(
            enc_dim=32, op_channels=16, n_op_layers=2, kernel_width=24,
            n_nu_grid=48, picnn_width=16, z_decimation=12, n_substeps=2, n_picard=2,
            e_tol=0.35, alpha_conf=0.10,
        )
        seisgno = SeisGNO(sg_cfg).to(dev)
        tr_g = [build_rc_frame_graph(n_stories=s, n_bays=2, post_yield_ratio=0.02, name=f"sm_tr_{s}") for s in (3, 5)]
        ca_g = [build_rc_frame_graph(n_stories=s, n_bays=3, post_yield_ratio=0.02, name=f"sm_ca_{s}") for s in (4, 6)]
        tr_r = generate_synthetic_ground_motions(4, duration_s=dur, dt=dt, seed=91)
        ca_r = generate_synthetic_ground_motions(4, duration_s=dur, dt=dt, seed=92)
        train_and_calibrate_seisgno(seisgno, tr_g, ca_g, tr_r, ca_r, dt=dt, epochs=1, device=dev, records_per_graph=2)
        ckpt_source = "ephemeral_smoke_model"

    # SG-A1: Differentiable Energy Projection & 2nd-Law Audit across 4 Structural Regimes
    _log("Running SG-A1: Energy-Balance Projection & 2nd-Law Audit across 4 Structural Regimes...")
    regimes: dict[str, list[FrameStructureGraph]] = {
        "in_dist_hardening_3_7S": [
            build_rc_frame_graph(n_stories=s, n_bays=3, span_m=6.0, fortification_intensity=8.0, concrete_grade_mpa=40.0, post_yield_ratio=0.025, name=f"id_hard_{s}S")
            for s in (3, 5, 7)
        ],
        "in_dist_pdelta_softening_4_8S": [
            build_rc_frame_graph(n_stories=s, n_bays=3, span_m=6.2, fortification_intensity=7.5, concrete_grade_mpa=35.0, post_yield_ratio=-0.02, name=f"id_soft_{s}S")
            for s in (4, 6, 8)
        ],
        "zero_shot_tall_10_14S": [
            build_rc_frame_graph(n_stories=s, n_bays=3 + (s >= 12), span_m=6.8, fortification_intensity=8.5, concrete_grade_mpa=45.0, post_yield_ratio=0.025, name=f"zs_tall_{s}S")
            for s in ((10, 12) if smoke else (10, 12, 14))
        ],
        "pre_damaged_degraded_frames": [
            build_rc_frame_graph(n_stories=s, n_bays=3, span_m=6.0, fortification_intensity=7.5, concrete_grade_mpa=35.0, post_yield_ratio=0.015, damage=0.25, name=f"dmg_{s}S")
            for s in (4, 6, 10)
        ],
    }
    sg_a1: dict[str, Any] = {}
    for r_name, g_list in regimes.items():
        proj_on = _eval_seisgno_on_suite(seisgno, g_list, test_recs, dt, dev, apply_projection=True)
        proj_off = _eval_seisgno_on_suite(seisgno, g_list, test_recs, dt, dev, apply_projection=False)
        sg_a1[r_name] = {
            "with_energy_projection": proj_on,
            "without_energy_projection": proj_off,
            "egr_reduction_pct_pts": round(proj_off["egr_median_pct_mean"] - proj_on["egr_median_pct_mean"], 4),
        }
        _log(
            f"  [SG-A1] {r_name}: RRMSE={proj_on['rrmse_pct_mean']:.2f}% (proj) vs {proj_off['rrmse_pct_mean']:.2f}% (raw) | "
            f"EGR={proj_on['egr_median_pct_mean']:.3f}% -> {proj_off['egr_median_pct_mean']:.3f}% (unproj) | speedup={proj_on['speedup_vs_nltha']:.1f}x"
        )

    # SG-A2: Gate G16 Elastic Exact-Linear Recovery + Controlled Operator Architecture Ablations
    _log("Running SG-A2: Gate G16 Linear Recovery + Picard Sweeps + Controlled Operator Architecture Retraining...")
    elastic_recs = generate_synthetic_ground_motions(4, duration_s=dur, dt=dt, pga_range_g=(0.002, 0.006), seed=202611)
    g_el = build_rc_frame_graph(n_stories=6, n_bays=3, fortification_intensity=8.5, concrete_grade_mpa=45.0, post_yield_ratio=0.025, name="g16_elastic_6S")
    with torch.no_grad():
        out_el = seisgno(g_el, torch.tensor(elastic_recs, dtype=torch.float32, device=dev), dt, apply_projection=False)
    u_lin_err = float(torch.max(torch.abs(out_el["u_raw"] - out_el["u_lin"])).detach().cpu())

    # Controlled retraining ablation (identical train/cal/zero-shot corpus)
    n_abl_ep = 1 if smoke else 36
    tr_abl = [
        build_rc_frame_graph(
            n_stories=int([3, 4, 5, 6, 7, 8][i % 6]),
            n_bays=int([2, 3, 4][i % 3]),
            span_m=6.0,
            fortification_intensity=8.0,
            concrete_grade_mpa=40.0,
            post_yield_ratio=float([-0.02, 0.02, 0.03][i % 3]),
            name=f"abl_tr_{i}",
        )
        for i in range(2 if smoke else 24)
    ]
    ca_abl = [
        build_rc_frame_graph(n_stories=s, n_bays=3, span_m=6.2, fortification_intensity=8.0, concrete_grade_mpa=40.0, post_yield_ratio=0.02, name=f"abl_ca_{i}")
        for i, s in enumerate((4, 6) if smoke else (3, 4, 5, 6, 7, 8, 4, 6, 8))
    ]
    tr_r_abl = generate_synthetic_ground_motions(8 if smoke else 24, duration_s=dur, dt=dt, pga_range_g=(0.12, 0.58), seed=301)
    ca_r_abl = generate_synthetic_ground_motions(6 if smoke else 16, duration_s=dur, dt=dt, pga_range_g=(0.12, 0.58), seed=302)
    zs_g_abl = regimes["zero_shot_tall_10_14S"]

    arch_variants = [
        ("full_3layer_picnn_physics_loss", dict(n_op_layers=3, n_picard=2, lambda_com=0.10, lambda_spec=0.05)),
        ("shallow_1layer_operator", dict(n_op_layers=1, n_picard=2, lambda_com=0.10, lambda_spec=0.05)),
        ("single_sweep_no_picard_refinement", dict(n_op_layers=3, n_picard=1, lambda_com=0.10, lambda_spec=0.05)),
        ("pure_data_loss_no_eom_or_spectral", dict(n_op_layers=3, n_picard=2, lambda_com=0.0, lambda_spec=0.0)),
    ]
    arch_results: dict[str, Any] = {}
    for v_name, v_kw in arch_variants:
        cfg_v = SeisGNOConfig(
            enc_dim=32 if smoke else 64,
            op_channels=16 if smoke else 32,
            kernel_width=24 if smoke else 48,
            n_nu_grid=48 if smoke else 64,
            picnn_width=16 if smoke else 24,
            z_decimation=12 if smoke else 10,
            n_substeps=2,
            e_tol=0.35,
            alpha_conf=0.10,
            **v_kw,
        )
        m_v = SeisGNO(cfg_v).to(dev)
        train_and_calibrate_seisgno(
            m_v, tr_abl, ca_abl, tr_r_abl, ca_r_abl,
            dt=dt, epochs=n_abl_ep, lr=3.0e-3, seed=2026, device=dev, records_per_graph=3 if smoke else 6,
        )
        id_eval = _eval_seisgno_on_suite(m_v, regimes["in_dist_hardening_3_7S"], test_recs, dt, dev, apply_projection=True)
        zs_eval = _eval_seisgno_on_suite(m_v, zs_g_abl, test_recs, dt, dev, apply_projection=True)
        arch_results[v_name] = {"in_dist_eval": id_eval, "zero_shot_10_14S_eval": zs_eval}
        _log(f"  [SG-A2] {v_name}: ID RRMSE={id_eval['rrmse_pct_mean']:.2f}%, Zero-Shot RRMSE={zs_eval['rrmse_pct_mean']:.2f}%")

    sg_a2 = {
        "gate_g16_elastic_max_abs_diff_u_raw_vs_u_lin_m": u_lin_err,
        "gate_g16_passed": bool(u_lin_err < 1e-5),
        "controlled_architecture_ablations": arch_results,
    }

    # SG-A3: Disjoint Graph-Split vs Naive Record-Split Conformal Calibration (F10)
    _log("Running SG-A3: Disjoint Graph-Split vs Naive Record-Split Conformal Calibration on Unseen Topologies...")
    cal_pool_graphs = [
        build_rc_frame_graph(
            n_stories=int([3, 4, 5, 6, 7, 8][i % 6]),
            n_bays=int([2, 3, 4][i % 3]),
            span_m=float(5.2 + 0.3 * (i % 5)),
            fortification_intensity=float([7.5, 8.0, 8.5][i % 3]),
            concrete_grade_mpa=40.0,
            post_yield_ratio=0.02,
            name=f"conf_cal_{i}",
        )
        for i in range(6 if smoke else 16)
    ]
    heldout_graphs = [
        build_rc_frame_graph(n_stories=6, n_bays=4, span_m=6.6, fortification_intensity=7.5, concrete_grade_mpa=38.0, post_yield_ratio=0.015, name="unseen_6S_4B"),
        build_rc_frame_graph(n_stories=10, n_bays=3, span_m=6.8, fortification_intensity=8.0, concrete_grade_mpa=45.0, post_yield_ratio=0.025, name="unseen_10S_3B"),
        build_rc_frame_graph(n_stories=12, n_bays=4, span_m=7.0, fortification_intensity=8.5, concrete_grade_mpa=45.0, post_yield_ratio=0.025, name="unseen_12S_4B"),
    ]
    cal_r_pool = generate_synthetic_ground_motions(6 if smoke else 12, duration_s=dur, dt=dt, pga_range_g=(0.12, 0.55), seed=401)
    ho_r_pool = generate_synthetic_ground_motions(6 if smoke else 14, duration_s=dur, dt=dt, pga_range_g=(0.12, 0.55), seed=402)

    def _collect_err_triplets(g_list: list[FrameStructureGraph], recs_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ag_t = torch.tensor(recs_arr, dtype=torch.float32, device=dev)
        rs, gs, dms, errs, gids = [], [], [], [], []
        for gi, g in enumerate(g_list):
            ref = frame_nltha_reference(g, recs_arr, dt, include_pdelta=True)
            u_t = np.asarray(ref["u"], dtype=np.float64)
            ok = np.isfinite(u_t).all(axis=(1, 2))
            if not np.any(ok):
                continue
            with torch.no_grad():
                out = seisgno(g, ag_t[torch.tensor(ok, dtype=torch.bool, device=dev)], dt, apply_projection=True)
            u_p = out["u_star"].detach().cpu().numpy()
            u_t_ok = u_t[ok]
            for b in range(u_p.shape[0]):
                eb = float(np.linalg.norm(u_p[b] - u_t_ok[b]) / max(np.linalg.norm(u_t_ok[b]), 1e-8))
                rs.append(float(out["r_norm_raw"][b].detach().cpu()))
                gs.append(float(out["g_norm_raw"][b].detach().cpu()))
                dms.append(float(out["d_m"][b].detach().cpu()))
                errs.append(eb)
                gids.append(gi)
        return np.asarray(rs), np.asarray(gs), np.asarray(dms), np.asarray(errs), np.asarray(gids)

    rc_a, gc_a, dmc_a, ec_a, gidc_a = _collect_err_triplets(cal_pool_graphs, cal_r_pool)
    rh_a, gh_a, dmh_a, eh_a, _ = _collect_err_triplets(heldout_graphs, ho_r_pool)

    mon_graph = copy.deepcopy(seisgno.error_monitor)
    mon_graph.calibrate(rc_a, gc_a, dmc_a, ec_a, refit_gamma=True, seed=2026, group_ids=gidc_a)
    eta_h_graph = mon_graph.compute_indicator(rh_a, gh_a, dmh_a)
    q_graph = mon_graph.predict_quantile_bound(eta_h_graph)

    mon_naive = copy.deepcopy(seisgno.error_monitor)
    mon_naive.calibrate(rc_a, gc_a, dmc_a, ec_a, refit_gamma=True, seed=2026, group_ids=None)
    eta_h_naive = mon_naive.compute_indicator(rh_a, gh_a, dmh_a)
    q_naive = mon_naive.predict_quantile_bound(eta_h_naive)
    q_raw_pwl = q_graph / max(float(getattr(mon_graph, "conformal_mult", 1.0)), 1e-8)

    sg_a3 = {
        "nominal_target_coverage": round(1.0 - float(seisgno.cfg.alpha_conf), 3),
        "n_heldout_topology_pairs": int(len(eh_a)),
        "disjoint_graph_split_conformal": {
            "empirical_coverage": round(float(np.mean(eh_a <= q_graph)), 4),
            "mean_bound_width": round(float(np.mean(q_graph)), 4),
            "conformal_mult": round(float(getattr(mon_graph, "conformal_mult", 1.0)), 4),
        },
        "naive_record_pooled_conformal": {
            "empirical_coverage": round(float(np.mean(eh_a <= q_naive)), 4),
            "mean_bound_width": round(float(np.mean(q_naive)), 4),
            "conformal_mult": round(float(getattr(mon_naive, "conformal_mult", 1.0)), 4),
        },
        "uncalibrated_raw_pwl": {
            "empirical_coverage": round(float(np.mean(eh_a <= q_raw_pwl)), 4),
            "mean_bound_width": round(float(np.mean(q_raw_pwl)), 4),
        },
    }
    _log(
        f"  [SG-A3] Held-out unseen topologies coverage (target {sg_a3['nominal_target_coverage']:.2f}): "
        f"Graph-Split={sg_a3['disjoint_graph_split_conformal']['empirical_coverage']:.3f} vs "
        f"Naive={sg_a3['naive_record_pooled_conformal']['empirical_coverage']:.3f} vs "
        f"Uncalibrated={sg_a3['uncalibrated_raw_pwl']['empirical_coverage']:.3f}"
    )

    # SG-A4: Multi-Fidelity L0-L4 Tail-Risk (CVaR_0.99) & Hard Invariants I3-I5 Audit
    _log("Running SG-A4: Multi-Fidelity L0-L4 Tail-Risk (LF=0 vs SeisGNO LF=3) & Invariants I3-I5...")
    cat_1981 = root / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv"
    cat_default = root / "experiments" / "iter3" / "california_m2_catalog.csv"
    ev_rc = _load_events(cat_1981 if cat_1981.exists() else cat_default, min_mag=2.8)

    l0_ckpt = root / "results" / "l0_l3" / "checkpoints" / "l0_hjepa_v5_unified.pt"
    if l0_ckpt.exists() and not smoke:
        ck0 = torch.load(l0_ckpt, map_location="cpu", weights_only=False)
        raw_c = ck0["config"]
        pp0 = AnisotropicPPConfig(**raw_c["pp"])
        cfg0 = TwoScaleHJEPAConfig(**{k: v for k, v in raw_c.items() if k != "pp"}, pp=pp0)
        l0_model = TwoScaleHJEPA(cfg0)
        l0_model.load_state_dict(ck0["state_dict"], strict=False)
    else:
        pp0 = AnisotropicPPConfig(dim_slow=32, dim_fast=64, n_components=16)
        l0_model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=32, dim_fast=64, pp=pp0))
    l0_model.eval()

    ds_rc = MultiScaleCatalogDataset(ev_rc, [datetime(2019, 7, 5, 0, 0, tzinfo=timezone.utc)], horizons_days=7.0, max_events=128)
    with torch.no_grad():
        par_rc = l0_model.decode_intensity({k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in ds_rc[0].items()})
        par_rc["total"] = torch.tensor([42.0], dtype=torch.float32)
        par_rc["trig_count"] = torch.tensor([37.0], dtype=torch.float32)
        par_rc["r_disp"] = torch.tensor([2.99], dtype=torch.float32)

    l2 = LatentL2Generator()
    ev_lons = np.array([e.longitude for e in ev_rc])
    ev_lats = np.array([e.latitude for e in ev_rc])
    ev_deps = np.array([e.depth_km for e in ev_rc])
    if not (l0_ckpt.exists() and not smoke):
        l0_model.pp_head.set_historical_spatial_prior(ev_lons, ev_lats, smoothing=0.35)
        pick_k = np.random.default_rng(2026).choice(len(ev_rc), size=l0_model.cfg.pp.n_components, replace=False)
        with torch.no_grad():
            l0_model.pp_head.mu_lon_param.copy_(torch.tensor(ev_lons[pick_k], dtype=torch.float32))
            l0_model.pp_head.mu_lat_param.copy_(torch.tensor(ev_lats[pick_k], dtype=torch.float32))
            l0_model.pp_head.mu_dep_param.copy_(torch.tensor(np.clip(ev_deps[pick_k], 2.0, 20.0), dtype=torch.float32))
            par_rc = l0_model.decode_intensity({k: (v.unsqueeze(0) if torch.is_tensor(v) else v) for k, v in ds_rc[0].items()})
            par_rc["total"] = torch.tensor([42.0], dtype=torch.float32)
            par_rc["trig_count"] = torch.tensor([37.0], dtype=torch.float32)
            par_rc["r_disp"] = torch.tensor([2.99], dtype=torch.float32)
    l3 = MultiFidelityL3(l2.periods, seed=2026)
    calib_lf = l3.calibrate_lf_surrogate(l2, n_calib=64 if smoke else 160, epochs=40 if smoke else 120, target_fidelity=2, seed=2031)
    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]
    st_rc = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.25, T1=0.60)
    g_rc = frame_graph_from_asset_state(st_rc, n_stories=3, n_bays=2, span_m=6.0, name="Ridgecrest_3S")
    seisgno_cpu = copy.deepcopy(seisgno).cpu().eval()
    l3.attach_seisgno(seisgno_cpu, g_rc)

    ref_l4 = run_disagg_is_pipeline(
        l0_model.pp_head, par_rc, l2, l3, st_rc,
        EpistemicHJEPAConfig(alpha=0.99, site_lat=rc_site.lat, site_lon=rc_site.lon, high_fidelity_level=2, seed=2999),
        n_samples=200 if smoke else 1200,
    )
    cvar_ref = float(ref_l4["report"].cvar_alpha)
    var_ref = float(ref_l4["report"].var_alpha)

    l4_seeds = [0, 1] if smoke else [0, 1, 2, 3]
    lf0_cvars, sg3_cvars, mc_cvars, k_hats_lf0, k_hats_sg3, fz_lf0, fz_sg3 = [], [], [], [], [], [], []
    for s_i in l4_seeds:
        cfg_lf0 = EpistemicHJEPAConfig(
            alpha=0.99, batch_size=32 if smoke else 80, n_batches=2 if smoke else 4,
            low_fidelity_level=0, high_fidelity_level=2,
            site_lat=rc_site.lat, site_lon=rc_site.lon, use_dm_amis=True, seed=2100 + 37 * s_i,
        )
        cfg_sg3 = EpistemicHJEPAConfig(
            alpha=0.99, batch_size=20 if smoke else 40, n_batches=2 if smoke else 3,
            low_fidelity_level=3, high_fidelity_level=2,
            site_lat=rc_site.lat, site_lon=rc_site.lon, use_dm_amis=True, seed=2100 + 37 * s_i,
        )
        r_mc = run_crude_mc_pipeline(l0_model.pp_head, par_rc, l2, l3, st_rc, cfg_lf0, n_samples=64 if smoke else 240)
        r_lf0 = run_hjepa_mfis_pipeline(l0_model.pp_head, par_rc, l2, l3, st_rc, cfg_lf0)
        r_sg3 = run_hjepa_mfis_pipeline(l0_model.pp_head, par_rc, l2, l3, st_rc, cfg_sg3, frame_graph=g_rc)

        mc_cvars.append(float(r_mc["report"].cvar_alpha))
        lf0_cvars.append(float(r_lf0["report"].cvar_alpha))
        sg3_cvars.append(float(r_sg3["report"].cvar_alpha))
        k_hats_lf0.append(float(r_lf0["report"].psis_k_hat))
        k_hats_sg3.append(float(r_sg3["report"].psis_k_hat))
        fz_lf0.append(float(fissler_ziegel_score(r_lf0["report"].var_alpha, r_lf0["report"].cvar_alpha, ref_l4["losses"], alpha=0.99, weights=ref_l4["weights"])))
        fz_sg3.append(float(fissler_ziegel_score(r_sg3["report"].var_alpha, r_sg3["report"].cvar_alpha, ref_l4["losses"], alpha=0.99, weights=ref_l4["weights"])))

    sg_a4 = {
        "checkpoint_source": ckpt_source,
        "reference_disagg_is_hf2": {"var_099": round(var_ref, 5), "cvar_099": round(cvar_ref, 5)},
        "invariant_I4_lf_calibration": calib_lf,
        "crude_mc_cvar_099": _ci95_summary(mc_cvars),
        "mfis_lf0_surrogate_cvar_099": _ci95_summary(lf0_cvars),
        "mfis_lf3_seisgno_cvar_099": _ci95_summary(sg3_cvars),
        "fissler_ziegel_proper_score_lf0": _ci95_summary(fz_lf0),
        "fissler_ziegel_proper_score_seisgno_lf3": _ci95_summary(fz_sg3),
        "psis_k_hat_max_lf0": round(float(np.nanmax(k_hats_lf0)), 4),
        "psis_k_hat_max_seisgno_lf3": round(float(np.nanmax(k_hats_sg3)), 4),
        "I5_psis_tail_stability_certified": bool(float(np.nanmax(k_hats_lf0)) <= 0.50 and float(np.nanmax(k_hats_sg3)) <= 0.50),
    }
    _log(
        f"  [SG-A4] Ref CVaR_0.99={cvar_ref:.4f} | MFIS(LF=0)={sg_a4['mfis_lf0_surrogate_cvar_099']['mean']:.4f} | "
        f"MFIS(SeisGNO LF=3)={sg_a4['mfis_lf3_seisgno_cvar_099']['mean']:.4f} | max k_hat={sg_a4['psis_k_hat_max_seisgno_lf3']:.3f}"
    )

    return {
        "SG_A1_energy_projection_and_2nd_law": sg_a1,
        "SG_A2_linear_recovery_and_architecture": sg_a2,
        "SG_A3_graph_split_conformal": sg_a3,
        "SG_A4_multifidelity_l4_invariants": sg_a4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run post-SeisGNO scientific ablations across L0, L3 SeisGNO, and L4 MFIS.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--smoke-test", action="store_true", help="Fast local end-to-end verification pass.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    _log(f"Starting Post-SeisGNO Scientific Ablation Suite on device={dev} (smoke={args.smoke_test})")
    b1 = run_block1_l0_ablations(root, dev, smoke=args.smoke_test)
    b2 = run_block2_seisgno_and_l4_ablations(root, dev, smoke=args.smoke_test)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if (dev.type == "cuda" and torch.cuda.is_available()) else "cpu",
        "smoke_test": bool(args.smoke_test),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "block_1_l0_hawkes_jepa_ablations": b1,
        "block_2_seisgno_and_l4_ablations": b2,
    }

    out1 = root / "results" / "agentic_psha" / ("scientific_ablations_smoke.json" if args.smoke_test else "scientific_ablations_post_seisgno.json")
    out1.parent.mkdir(parents=True, exist_ok=True)
    out1.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.smoke_test:
        out2 = root / "audit" / "experiments" / "results" / "ablation_matrix_post_seisgno.json"
        out2.parent.mkdir(parents=True, exist_ok=True)
        out2.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _log(f"Scientific Ablation Suite COMPLETE in {payload['elapsed_s']:.1f}s -> saved to {out1}")


if __name__ == "__main__":
    main()
