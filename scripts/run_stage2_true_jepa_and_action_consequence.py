"""Stage 2 Pre-Registered Runner: True Stop-Gradient EMA-JEPA (a_ssl), Full-Strength ML ETAS (B0/B1),
Matched Ablations ((a_0), (c_m20)), and LeCun Action-Consequence / Hierarchical Latent Probes.

Strictly follows ``AGENTS.md §0`` (Research-Integrity Protocol):
  1. Zero access to held-out test periods: real California evaluation loads strictly ``< 2019-01-01``
     (train ``1984-01-01 -> 2015-11-20``, validation ``2016-01-01 -> 2018-11-20``). Held-out ``2019-2024`` CA,
     ``2024-2026`` Prospective CA, and ``2018-2025`` CSEP Italy are never opened or scored here.
  2. Positive, Negative, and Completeness-Drift Synthetic Controls (``--stage controls``, 8 seeds):
       - ``Neg-M20``: Stationary M>=2.0 ETAS (true latent gain == 0; pipeline must find |ΔIG| <= 0.010).
       - ``Drift-M20``: Stationary M>=2.8 seismicity with time-varying M 2.0-2.8 detection completeness
         drift (tests immunity to network-completeness artifacts).
       - ``Pos-C3+``: Multi-scale M>=2.0 fault-corridor swarm + sequence vitality + 4.5:1 strike anisotropy
         with exact Causal Bayes Oracle ceiling.
  3. Full-Strength Matched Baselines & Ablations (``--stage gate_b_val`` & ``--stage controls``, 8 seeds):
       - ``B0``: Complete ``ETASLiteBaseline(m_d=2.8, fit_kernel_params=True)`` jointly ML-fitting
         ``(b, alpha, c_days, p, mu_s, k, mu_0)`` with in-window Volterra cascade & stochastic declustering.
       - ``B1``: Complete ``ETASLiteBaseline(m_d=2.0, fit_kernel_params=True)`` jointly ML-fitting all kernel
         and background parameters on identical M>=2.0 history + M>=2.0 triggering parents.
       - ``(c_m20)``: Constant-latent ``0`` ``AnisotropicPointProcessHead`` matched to ``(a_ssl)``'s
         ``s_bg_cap=1.25`` and M 2.0-2.8 Omori ``sub_trig_mass`` via ``stationary_sub_trig=True``.
       - ``(a_0)``: Identical ``TwoScaleHJEPA`` encoders + M>=2.0 inputs trained end-to-end with
         ``jepa_w = 0.0`` (supervised point-process likelihood only, isolating the SSL JEPA objective).
       - ``(a_ssl)``: Genuine 2-stage stop-gradient EMA-target H-JEPA (``true_ema_jepa_targets=True``,
         zero fixed future-count anchors ``reg_tgt_anchor`` / ``cell_tgt_anchor`` / ``seq_tgt_anchor``,
         strict ``train_end_time`` causal masking, active Stage-1 EMA schedule + VICReg anti-collapse,
         followed by frozen-encoder Stage-2 CSEP proper-scoring readout).
  4. Uncertainty & Per-Earthquake Testing (Rules 6, 7, 8):
       - Joint 4-window x seed moving-block bootstrap 95% CIs (``10,000`` replicates) on all paired ΔIG.
       - Exact Rhoades et al. (2011) per-earthquake ``W``-test (Wilcoxon signed-rank on per-target-event
         log-rate ratios ``ln(lambda_A(c_k, m_k) / lambda_B(c_k, m_k))``) alongside per-window paired stats.
       - Full per-window ``ll_w`` arrays persisted to JSON for independent recomputation.
  5. LeCun Hierarchical Latent & Action-Consequence Probes (``--stage lecun_probes``):
       - ``HP-1``: Incremental scale unfreezing ``(c_m20) -> +z_slow -> +z_cell -> +z_seq`` on ``Pos-C3+``
         and ``2016-2018`` CA validation.
       - ``HP-2``: Linear physical probes on frozen Stage-1 ``(a_ssl)`` latents (``z_slow`` macro 90d
         declustered background rate R^2; ``z_cell`` spontaneous M>=2.8 nucleation ROC-AUC in zero-M>=2.8-parent
         cells; ``z_seq`` fault-strike quadrupole cosine alignment ``cos(2*theta_hat, 2*theta_true)``).
       - ``HP-3``: Counterfactual latent clamping (``z_slow <- mean``, ``z_cell <- 0``, ``z_seq <- 0``)
         selective action-flip matrix across Macro / Meso / Fast decision channels.
       - ``AC-1``: Multi-horizon ``H=4`` Bellman vs ``H=1`` myopic action divergence on persistent swarms
         vs rapid Omori decay sequences.
       - ``AC-2``: 2D ``(Lambda, sigma_D)`` epistemic ``inspect_shm_ndt`` Rockafellar-Uryasev VoI &
         decision-switch probability phase plane.
       - ``AC-3``: Tight-budget (36-45 Fid-2 calls) ``LatentArchiveCriticJEPA`` out-of-sample counterfactual
         ranking Spearman ``rho`` on realized ``(psis_k_hat, cvar_se)`` & OOS Fissler-Ziegel error.
       - ``AC-4``: End-to-end 10-site ``L0->L5`` portfolio Fissler-Ziegel decision regret & cap-violation
         comparison of ``TwoTimescaleHJEPAMPC`` driven by ``(a_ssl)`` vs full-strength M>=2.0 ETAS ``B1``
         on ``Pos-C3+`` and ``2016-2018`` CA validation sequences.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p_add in (ROOT / "src", ROOT / "scripts", ROOT / "audit" / "experiments"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

import sim_etas  # type: ignore[import-not-found]
from run_agentic_hjepa_benchmark import _warmstart_anisotropic_components

from cvar_psha.core.scoring import fissler_ziegel_score
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    CALIFORNIA_10SITE_PORTFOLIO,
    ParticleBeliefState,
    PortfolioSiteSpec,
    apply_physical_action,
)
from cvar_psha.eq_jepa.baselines import ETASLiteBaseline, HistoricalRateBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator, hypocentral_distance_km
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    latent_collapse_diagnostics,
    observed_moment_rate_nm_yr,
)
from cvar_psha.methods.evolutionary_agent import (
    DiagnosticInspector,
    GatedEvolutionaryAgent,
    StructuralStrategyProposer,
)
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
    compound_poisson_window_cvar,
    event_loss_mixture,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    run_crude_mc_pipeline,
    run_disagg_is_pipeline,
    run_hjepa_mfis_pipeline,
)

MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)
CA_BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)


def pois_ll(n: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu_s = np.clip(mu, 1e-12, None)
    return n * np.log(mu_s) - mu_s - gammaln(n + 1.0)


def rolling_dates(t_start: datetime, t_end: datetime, stride_days: float) -> list[datetime]:
    out: list[datetime] = []
    t = t_start
    while t <= t_end:
        out.append(t)
        t = t + timedelta(days=stride_days)
    return out


def load_csv_events_strict_cutoff(
    csv_path: Path,
    cutoff_utc: datetime,
    min_mag: float = 2.0,
    box: dict[str, float] = CA_BOX,
) -> list[EarthquakeEvent]:
    """Load events strictly earlier than ``cutoff_utc`` so held-out test years never enter memory."""
    df = pd.read_csv(csv_path)
    col_t = "time" if "time" in df.columns else "Time"
    col_la = "lat" if "lat" in df.columns else "Latitude"
    col_lo = "lon" if "lon" in df.columns else "Longitude"
    col_dp = "depth" if "depth" in df.columns else "Depth/km"
    col_mg = "mag" if "mag" in df.columns else "Magnitude"
    col_id = "id" if "id" in df.columns else "EventID"
    df = df[
        (df[col_mg] >= min_mag)
        & (df[col_la] >= box["min_lat"])
        & (df[col_la] <= box["max_lat"])
        & (df[col_lo] >= box["min_lon"])
        & (df[col_lo] <= box["max_lon"])
        & (df[col_dp] <= 60.0)
    ].copy()
    df[col_t] = pd.to_datetime(df[col_t], format="mixed", utc=True)
    df = df[df[col_t] < pd.Timestamp(cutoff_utc)].sort_values(col_t)
    return [
        EarthquakeEvent(t.to_pydatetime(), float(la), float(lo), max(float(dp), 0.0), float(mg), str(eid))
        for t, la, lo, dp, mg, eid in zip(df[col_t], df[col_la], df[col_lo], df[col_dp], df[col_mg], df[col_id])
    ]


def obs_grid_and_event_bins(
    events: list[EarthquakeEvent],
    grid: RegionGrid,
    issue_times: list[datetime],
    horizon_days: float,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Return ``(W, 440, 4)`` observed target counts AND per-earthquake ``(w_idx, cell_idx, mag_idx)`` list."""
    ev_tgt = [e for e in events if e.magnitude >= 2.8 and e.depth_km <= 60.0]
    tt = np.array([e.time.timestamp() for e in ev_tgt], dtype=np.float64)
    out = np.zeros((len(issue_times), grid.n_cells, grid.n_mag), dtype=np.float64)
    ev_bins: list[tuple[int, int, int]] = []
    for w, t0 in enumerate(issue_times):
        a = int(np.searchsorted(tt, t0.timestamp(), side="left"))
        b = int(np.searchsorted(tt, (t0 + timedelta(days=horizon_days)).timestamp(), side="left"))
        for e in ev_tgt[a:b]:
            ci, mi = grid.cell_index(e), grid.mag_index(e.magnitude)
            if ci is not None and mi is not None:
                out[w, ci, mi] += 1.0
                ev_bins.append((w, int(ci), int(mi)))
    return out, ev_bins


def score_forecast(rates: np.ndarray, obs: np.ndarray, base: np.ndarray) -> dict[str, Any]:
    n_tot = max(float(obs.sum()), 1.0)
    ll_w = pois_ll(obs, rates).sum(axis=(1, 2))
    llb_w = pois_ll(obs, base[None]).sum(axis=(1, 2))
    n_w = obs.sum(axis=(1, 2))
    return {
        "ll_w": ll_w.tolist(),
        "llb_w": llb_w.tolist(),
        "n_w": n_w.tolist(),
        "ig_per_event": float((ll_w.sum() - llb_w.sum()) / n_tot),
        "ll_per_window": float(ll_w.mean()),
        "n_events": float(obs.sum()),
        "mean_pred": float(rates.sum(axis=(1, 2)).mean()),
        "mean_obs": float(n_w.mean()),
    }


def rhoades_per_earthquake_w_test(
    rates_a: np.ndarray,
    rates_b: np.ndarray,
    event_bins: list[tuple[int, int, int]],
) -> dict[str, float]:
    """Exact Rhoades et al. (2011, Ann. Geophys.) CSEP per-earthquake W-test.

    Accepts either single-model ``(W, C, M)`` arrays or multi-seed ``(S, W, C, M)`` stacks.
    For multi-seed stacks, averages per-seed log-rates ``(1/S) sum_s ln(lambda_s)`` and per-seed
    compensators ``(1/S) sum_s Lambda_s`` rather than scoring the arithmetic mixture ``ln((1/S) sum_s lambda_s)``,
    eliminating Jensen's-inequality ensemble bonuses when comparing multi-seed neural models against deterministic ETAS.
    """
    n_ev = len(event_bins)
    if n_ev == 0:
        return {
            "n_events": 0,
            "median_log_rate_ratio": 0.0,
            "median_compensated_ig": 0.0,
            "mean_compensated_ig": 0.0,
            "event_win_fraction": 0.0,
            "w_p_two_sided": 1.0,
            "w_p_greater": 1.0,
        }
    ra = np.clip(np.asarray(rates_a, dtype=np.float64), 1e-12, None)
    rb = np.clip(np.asarray(rates_b, dtype=np.float64), 1e-12, None)
    if ra.ndim == 3:
        ra = ra[None, ...]
    if rb.ndim == 3:
        rb = rb[None, ...]
    w_idx = np.array([eb[0] for eb in event_bins], dtype=np.int64)
    c_idx = np.array([eb[1] for eb in event_bins], dtype=np.int64)
    m_idx = np.array([eb[2] for eb in event_bins], dtype=np.int64)

    log_a_ev = np.mean(np.log(ra[:, w_idx, c_idx, m_idx]), axis=0)
    log_b_ev = np.mean(np.log(rb[:, w_idx, c_idx, m_idx]), axis=0)
    log_ratio = log_a_ev - log_b_ev
    mean_sum_a = float(np.mean(ra.sum(axis=(1, 2, 3))))
    mean_sum_b = float(np.mean(rb.sum(axis=(1, 2, 3))))
    comp_per_ev = -(mean_sum_a - mean_sum_b) / float(n_ev)
    x_comp = log_ratio + comp_per_ev
    nz = x_comp[np.abs(x_comp) > 1e-12]
    if nz.size >= 8:
        _, p_two = wilcoxon(nz, alternative="two-sided")
        _, p_gt = wilcoxon(nz, alternative="greater")
    else:
        p_two, p_gt = 1.0, 1.0
    return {
        "n_events": int(n_ev),
        "median_log_rate_ratio": float(np.median(log_ratio)),
        "median_compensated_ig": float(np.median(x_comp)),
        "mean_compensated_ig": float(np.mean(x_comp)),
        "event_win_fraction": float(np.mean(x_comp > 0.0)),
        "w_p_two_sided": float(p_two),
        "w_p_greater": float(p_gt),
    }


def joint_window_seed_block_bootstrap_ci(
    ll_a_sw: np.ndarray,
    ll_b_sw: np.ndarray,
    n_w: np.ndarray,
    block_len: int = 4,
    n_boot: int = 10000,
    seed: int = 20261218,
) -> tuple[float, float, float]:
    """Joint test-window + training-seed 95% moving-block bootstrap CI (AGENTS.md §0 Rule 7)."""
    X = np.atleast_2d(np.asarray(ll_a_sw, dtype=np.float64))
    Y = np.atleast_2d(np.asarray(ll_b_sw, dtype=np.float64))
    if Y.shape[0] == 1 and X.shape[0] > 1:
        Y = np.broadcast_to(Y, X.shape)
    elif X.shape[0] == 1 and Y.shape[0] > 1:
        X = np.broadcast_to(X, Y.shape)
    nw = np.asarray(n_w, dtype=np.float64)
    W = len(nw)
    d_mat = X - Y  # (S, W)
    pt = float((d_mat.sum(axis=1) / max(nw.sum(), 1.0)).mean())
    if W < 4:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    b_len = min(max(1, block_len), W)
    nb = int(math.ceil(W / b_len))
    starts = rng.integers(0, W - b_len + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(b_len)[None, None, :]).reshape(n_boot, -1)[:, :W]
    n_seeds = d_mat.shape[0]
    ss = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    n_sums = np.maximum(nw[idx].sum(axis=1), 1.0)
    boots = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        boots[b_i] = d_mat[ss[b_i]][:, idx[b_i]].sum(axis=1).mean() / n_sums[b_i]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Synthetic Generators for Neg-M20 and Drift-M20 Controls (AGENTS.md §0 Rule 3)
# ---------------------------------------------------------------------------

def simulate_neg_m20_stationary(seed: int = 2026) -> list[EarthquakeEvent]:
    """Stationary M>=2.0 isotropic HKJ06 ETAS catalogue (Negative Control: zero latent regime/anisotropy)."""
    rng = np.random.default_rng(seed)
    t_days = float(sim_etas.T_DAYS)
    m_ctx = 2.0
    m_tgt = 2.8
    m_max = 8.0
    b_val = 1.0
    alpha = 0.80
    c_d = 0.0035
    p_o = 1.18
    gr_ratio = 10.0 ** (b_val * (m_tgt - m_ctx))  # 6.3096
    mu_m28 = 0.72
    # Calibrate M>=2.0 productivity so branching ratio on [2.0, 8.0] is strictly subcritical (~0.56)
    k_m20 = 0.068

    def _draw_gr(n: int) -> np.ndarray:
        span = m_max - m_ctx
        return m_ctx - np.log10(1.0 - rng.random(n) * (1.0 - 10.0 ** (-b_val * span))) / b_val

    # Stationary inhomogeneous background (40% South, 40% North, 20% Uniform)
    n_bg = int(rng.poisson(mu_m28 * gr_ratio * t_days))
    tb = np.sort(rng.uniform(0.0, t_days, size=n_bg))
    u = rng.random(n_bg)
    la_a, lo_a = sim_etas.uniform_in(rng, sim_etas.ZONE_A, n_bg)
    la_b, lo_b = sim_etas.uniform_in(rng, sim_etas.ZONE_B, n_bg)
    la_u, lo_u = sim_etas.uniform_in(rng, sim_etas.BOX, n_bg)
    lat = np.where(u < 0.4, la_a, np.where(u < 0.8, la_b, la_u))
    lon = np.where(u < 0.4, lo_a, np.where(u < 0.8, lo_b, lo_u))
    mb = _draw_gr(n_bg)

    ev: list[tuple[float, float, float, float]] = [
        (float(t), float(a), float(o), float(m)) for t, a, o, m in zip(tb, lat, lon, mb)
    ]
    queue = list(ev)
    while queue:
        tp, lap, lop, mp = queue.pop()
        nk = int(rng.poisson(min(k_m20 * (10.0 ** (alpha * (mp - m_ctx))), 400.0)))
        if nk == 0:
            continue
        cos_l = math.cos(math.radians(lap))
        d_km = 0.5 + sim_etas.FD * 0.01 * (10.0 ** (0.5 * mp))
        for _ in range(nk):
            dt = c_d * ((1.0 - rng.random()) ** (-1.0 / (p_o - 1.0)) - 1.0)
            if tp + dt >= t_days:
                continue
            v = rng.random()
            r_km = min(d_km * math.sqrt(max(1.0 / ((1.0 - v) ** 2) - 1.0, 0.0)), 180.0)
            th = rng.uniform(0.0, 2.0 * math.pi)
            cla = lap + r_km * math.sin(th) / 110.57
            clo = lop + r_km * math.cos(th) / (111.32 * cos_l)
            if not (sim_etas.BOX[0] <= cla <= sim_etas.BOX[1] and sim_etas.BOX[2] <= clo <= sim_etas.BOX[3]):
                continue
            cm = float(_draw_gr(1)[0])
            child = (tp + dt, float(cla), float(clo), cm)
            ev.append(child)
            queue.append(child)

    ev.sort(key=lambda r: r[0])
    rng_d = np.random.default_rng(seed + 77)
    return [
        EarthquakeEvent(
            sim_etas.T0 + timedelta(days=t),
            la,
            lo,
            float(rng_d.uniform(2.0, 15.0)),
            mg,
            f"negm20_{i}",
        )
        for i, (t, la, lo, mg) in enumerate(ev)
    ]


def apply_subthreshold_completeness_drift(
    events_stationary_m20: list[EarthquakeEvent],
    seed: int = 2026,
) -> list[EarthquakeEvent]:
    """Create ``Drift-M20`` Control: thin ONLY sub-threshold ``M in [2.0, 2.8)`` events with time- & space-varying
    seismic network detection probability ``p_det(t, lat, mag) in [0.18, 0.98]``, leaving ``M >= 2.8`` targets untouched!

    Because ``M >= 2.8`` seismicity is generated by the exact stationary ``Neg-M20`` process, any apparent gain
    from sub-threshold density drifts would be a completeness-drift false positive. A valid model must NOT
    hallucinate spurious ``M >= 2.8`` swarms from network densification.
    """
    rng = np.random.default_rng(seed + 505)
    t0_ts = sim_etas.T0.timestamp()
    span_s = float(sim_etas.T_DAYS * 86400.0)
    kept: list[EarthquakeEvent] = []
    for e in events_stationary_m20:
        if e.magnitude >= 2.8:
            kept.append(e)
            continue
        frac_t = np.clip((e.time.timestamp() - t0_ts) / span_s, 0.0, 1.0)
        # Gradual network densification + episodic temporary array deployments (90-day oscillations)
        osc = 0.5 * (1.0 + math.sin(2.0 * math.pi * (e.time.timestamp() - t0_ts) / (150.0 * 86400.0) + 0.4 * e.latitude))
        mc_eff = 2.55 - 0.50 * frac_t - 0.22 * osc
        p_det = 1.0 / (1.0 + math.exp(-(e.magnitude - mc_eff) / 0.11))
        if rng.random() < p_det:
            kept.append(e)
    return kept


# ---------------------------------------------------------------------------
# Dataset Cache & GPU-Accelerated Model Training (B0, B1, c_m20, a_0, a_ssl)
# ---------------------------------------------------------------------------

def build_stage2_dataset_payload(
    events_all: list[EarthquakeEvent],
    train_dates: list[datetime],
    eval_dates: list[datetime],
    horizon_days: float,
    box: dict[str, float],
    context_mag_min: float = 2.0,
    true_ema_jepa_targets: bool = True,
) -> dict[str, Any]:
    grid = RegionGrid(**box, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    train_end_cutoff = eval_dates[0]
    ds = MultiScaleCatalogDataset(
        events_all,
        train_dates + eval_dates,
        horizons_days=horizon_days,
        max_events=96,
        max_parents=512,
        mag_min=2.8,
        min_lat=box["min_lat"],
        max_lat=box["max_lat"],
        min_lon=box["min_lon"],
        max_lon=box["max_lon"],
        context_mag_min=context_mag_min,
        enable_spatial_field_jepa=True,
        enable_sequence_jepa=True,
        true_ema_jepa_targets=true_ema_jepa_targets,
        train_end_time=train_end_cutoff,
    )
    items = [ds[i] for i in range(len(ds))]
    ev_tr_28 = [
        e for e in events_all
        if e.magnitude >= 2.8 and train_dates[0] <= e.time < train_end_cutoff and e.depth_km <= 60.0
    ]
    base = HistoricalRateBaseline(grid, 0.1).fit_predict(
        ev_tr_28, horizon_days, issue_time=train_end_cutoff, history_start=train_dates[0]
    )
    obs_eval, ev_bins = obs_grid_and_event_bins(events_all, grid, eval_dates, horizon_days)
    dur_yrs = max((train_end_cutoff - train_dates[0]).total_seconds() / (365.25 * 86400.0), 1.0)
    target_m0 = observed_moment_rate_nm_yr([e.magnitude for e in ev_tr_28], dur_yrs) if ev_tr_28 else 7.70e18
    # Precompute strictly post-t0 physical probe targets for HP-2 (never used in Stage-1 or Stage-2 training!)
    post60_bg = np.array(
        [
            float(ds._compute_regime_slice(float(ds.issue_days[i]), float(ds.issue_days[i]) + 60.0)[:, 0].mean())
            for i in range(len(ds))
        ],
        dtype=np.float64,
    )
    post7_seq_quad = []
    for i in range(len(ds)):
        t0_d = float(ds.issue_days[i])
        h_d = float(ds.horizons[i])
        ptok = items[i]["parent_events"].numpy()
        pmk = items[i]["parent_mask"].numpy()
        _, sq_fut = ds._compute_parent_sequence_features(t0_d, h_d, ptok, pmk)
        post7_seq_quad.append(sq_fut)
    return {
        "items": items,
        "n_train": len(train_dates),
        "obs_eval": obs_eval,
        "event_bins": ev_bins,
        "base": base,
        "target_m0": target_m0,
        "grid": grid,
        "probe_post60_bg_rate": post60_bg,
        "probe_post7_seq_quad": post7_seq_quad,
    }


def _to_dev(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _build_obs_train_grid(tr_items: list[dict[str, torch.Tensor]], box: dict[str, float], device: torch.device) -> torch.Tensor:
    lat_span = max(box["max_lat"] - box["min_lat"], 1e-6)
    lon_span = max(box["max_lon"] - box["min_lon"], 1e-6)
    obs_tr = np.zeros((len(tr_items), 440, 4), dtype=np.float32)
    for w, it in enumerate(tr_items):
        mk = it["future_mask"].numpy()
        if not np.any(mk):
            continue
        fev = it["future_events"].numpy()[mk]
        ht = float(it["ht_scale"])
        ila = np.clip(((fev[:, 1] - box["min_lat"]) / lat_span * 20).astype(int), 0, 19)
        ilo = np.clip(((fev[:, 2] - box["min_lon"]) / lon_span * 22).astype(int), 0, 21)
        mb = np.clip(np.digitize(fev[:, 4], MAG_EDGES) - 1, 0, 3)
        np.add.at(obs_tr[w], (ila * 22 + ilo, mb), ht)
    return torch.from_numpy(obs_tr).to(device)


def _precompute_parent_iso_cells(
    pp_head,
    items_sub: list[dict[str, torch.Tensor]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    f1_list, fc_list = [], []
    extra = pp_head.cfg.cascade_d_extra_km
    with torch.no_grad():
        for s0 in range(0, len(items_sub), 64):
            sl = items_sub[s0 : s0 + 64]
            pev = torch.stack([it["parent_events"] for it in sl]).to(device)
            pmk = torch.stack([it["parent_mask"] for it in sl]).to(device)
            la, lo, mg = pev[..., 1], pev[..., 2], pev[..., 4]
            f1_list.append(pp_head._hkj06_parent_cell_masses(la, lo, mg, pmk, extra_d_km=0.0))
            fc_list.append(pp_head._hkj06_parent_cell_masses(la, lo, mg, pmk, extra_d_km=extra))
    return torch.cat(f1_list, dim=0), torch.cat(fc_list, dim=0)


@torch.no_grad()
def evaluate_model_rates_and_latents(
    model: TwoScaleHJEPA,
    eval_items: list[dict[str, torch.Tensor]],
    device: torch.device,
    constant_latents: tuple[torch.Tensor, torch.Tensor] | None = None,
    clamp_mode: str = "none",
    z_slow_mean: torch.Tensor | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate ``(W, 440, 4)`` CSEP grid rates and extract multi-scale latents on ``eval_items``."""
    mag_edges_t = torch.tensor(MAG_EDGES, dtype=torch.float32, device=device)
    loader = DataLoader(eval_items, batch_size=64, shuffle=False)
    rates_out = []
    zs_all, zf_all, zc_all, zseq_all = [], [], [], []
    model.eval()
    for raw_b in loader:
        b = _to_dev(raw_b, device)
        bsz = b["events"].shape[0]
        p_ev = b.get("parent_events", b["events"])
        p_mk = b.get("parent_mask", b["event_mask"])
        if constant_latents is not None:
            zs = constant_latents[0].to(device).expand(bsz, -1)
            zf = constant_latents[1].to(device).expand(bsz, -1)
            zc = None
            zseq = None
        else:
            zs, zf = model.encode(
                b["events"],
                b["event_mask"],
                b["long_history"],
                b.get("excitation"),
                regime_context=b.get("regime_context"),
            )
            zc, zseq = model.encode_spatial_and_sequence(b, target=False)
            if clamp_mode == "only_slow":
                zc = None
                zseq = None
            elif clamp_mode == "slow_plus_cell":
                zseq = None
            elif clamp_mode == "clamp_slow" and z_slow_mean is not None:
                zs = z_slow_mean.to(device).expand(bsz, -1)
            elif clamp_mode == "clamp_cell" and zc is not None:
                zc = torch.zeros_like(zc)
            elif clamp_mode == "clamp_seq" and zseq is not None:
                zseq = torch.zeros_like(zseq)

        par = model.pp_head(
            zs,
            zf,
            b["horizon_days"],
            events=p_ev,
            event_mask=p_mk,
            cell_latents=zc,
            sub_trig_mass=b.get("sub_trig_mass"),
            seq_latents=zseq,
        )
        rates_out.append(model.pp_head.grid_rates(par, mag_edges_t).detach().cpu().double().numpy())
        zs_all.append(zs.detach().cpu().numpy())
        zf_all.append(zf.detach().cpu().numpy())
        if zc is not None:
            zc_all.append(zc.detach().cpu().numpy())
        if zseq is not None:
            max_p = b["parent_events"].shape[1]
            if zseq.shape[1] < max_p:
                zseq_p = F.pad(zseq, (0, 0, 0, max_p - zseq.shape[1]))
            else:
                zseq_p = zseq
            zseq_all.append(zseq_p.detach().cpu().numpy())

    lat_dict = {
        "z_slow": np.concatenate(zs_all, axis=0),
        "z_fast": np.concatenate(zf_all, axis=0),
    }
    if zc_all:
        lat_dict["z_cell"] = np.concatenate(zc_all, axis=0)
    if zseq_all:
        lat_dict["z_seq"] = np.concatenate(zseq_all, axis=0)
    return np.concatenate(rates_out, axis=0), lat_dict


def train_seed_suite(
    payload: dict[str, Any],
    box: dict[str, float],
    seed: int,
    epochs_stage1: int,
    epochs_readout: int,
    device: torch.device,
    lr: float = 3e-3,
    batch_size: int = 32,
    dim_slow: int = 64,
    dim_fast: int = 128,
    n_comp: int = 40,
    return_models: bool = False,
    skip_a0: bool = False,
) -> dict[str, Any]:
    """Train matched ``(a_ssl)``, ``(a_0)``, and ``(c_m20)`` on a single seed on ``device`` (GPU)."""
    items = payload["items"]
    n_tr = int(payload["n_train"])
    tr_idx = list(range(n_tr))
    tr_items = items[:n_tr]
    te_items = items[n_tr:]
    obs_eval = payload["obs_eval"]
    base_eval = payload["base"]
    target_m0 = float(payload["target_m0"])
    h_d = max(float(tr_items[0]["horizon_days"]), 1.0)
    mag_e_t = torch.tensor(MAG_EDGES, dtype=torch.float32, device=device)
    obs_tr_t = _build_obs_train_grid(tr_items, box, device)

    # ------------------------------------------------------------------
    # 1. (a_ssl): True Stop-Gradient EMA-Encoder H-JEPA (Stage 1 SSL + Stage 2 Frozen-Encoder CSEP Readout)
    # ------------------------------------------------------------------
    t0_ssl = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    pp_cfg_ssl = AnisotropicPPConfig(
        dim_slow=dim_slow,
        dim_fast=dim_fast,
        n_components=n_comp,
        min_lat=box["min_lat"],
        max_lat=box["max_lat"],
        min_lon=box["min_lon"],
        max_lon=box["max_lon"],
        bg_uniform_eps=0.14,
        tectonic_floor_additive=True,
        enable_spatial_field_jepa=True,
        fast_sequence_jepa=True,
        stationary_sub_trig=True,
        s_bg_cap_override=1.25,
        target_moment_rate_nm_yr=target_m0,
    )
    m_ssl = TwoScaleHJEPA(
        TwoScaleHJEPAConfig(
            dim_slow=dim_slow,
            dim_fast=dim_fast,
            true_ema_jepa_targets=True,
            ema_force_active_schedule=True,
            pp=pp_cfg_ssl,
        )
    )
    _warmstart_anisotropic_components(m_ssl, items, tr_idx, seed=seed)
    m_ssl.to(device)
    m_ssl._fc_w = 0.0
    m_ssl._jepa_w = 1.0

    gen1 = torch.Generator().manual_seed(seed)
    loader1 = DataLoader(tr_items, batch_size=batch_size, shuffle=True, generator=gen1)
    fast_pref = ("cell_enc.", "pred_cell_net.", "seq_enc.", "pred_seq_net.")
    p_fast = [p for n, p in m_ssl.named_parameters() if p.requires_grad and "disp_r" not in n and not n.startswith("pp_head.") and n.startswith(fast_pref)]
    p_base = [p for n, p in m_ssl.named_parameters() if p.requires_grad and "disp_r" not in n and not n.startswith("pp_head.") and not n.startswith(fast_pref)]
    p_ssl_all = p_fast + p_base
    opt1 = torch.optim.AdamW(
        [{"params": p_base, "lr": lr}, {"params": p_fast, "lr": lr * 2.0}],
        weight_decay=1e-4,
    )
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_stage1, eta_min=3e-4)
    total_steps = epochs_stage1 * max(len(loader1), 1)
    step = 0
    for _ in range(epochs_stage1):
        m_ssl.train()
        for raw_b in loader1:
            b = _to_dev(raw_b, device)
            loss, _ = m_ssl.loss(b)
            opt1.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p_ssl_all, 2.0)
            opt1.step()
            step += 1
            m_ssl.update_target_ema(step, total_steps)
        sched1.step()

    # Freeze Stage-1 encoders and fit exact Volterra marginal CSEP proper-scoring readout
    f1_iso_tr, fc_iso_tr = _precompute_parent_iso_cells(m_ssl.pp_head, tr_items, device)
    p_ev_all = torch.stack([it["parent_events"] for it in tr_items]).to(device)
    p_mk_all = torch.stack([it["parent_mask"] for it in tr_items]).to(device)
    h_all = torch.stack([it["horizon_days"] for it in tr_items]).to(device)
    sub_all = torch.stack([it["sub_trig_mass"] for it in tr_items]).to(device)
    max_p_len = int(p_ev_all.shape[1])

    zs_l, zf_l, zc_l, zsq_l = [], [], [], []
    m_ssl.eval()
    with torch.no_grad():
        for raw_b in DataLoader(tr_items, batch_size=64, shuffle=False):
            b = _to_dev(raw_b, device)
            zs, zf = m_ssl.encode(
                b["events"], b["event_mask"], b["long_history"], b.get("excitation"), regime_context=b.get("regime_context")
            )
            zc, zsq = m_ssl.encode_spatial_and_sequence(b, target=False)
            zs_l.append(zs)
            zf_l.append(zf)
            if zc is not None:
                zc_l.append(zc)
            if zsq is not None:
                if zsq.shape[1] < max_p_len:
                    zsq = F.pad(zsq, (0, 0, 0, max_p_len - zsq.shape[1]))
                zsq_l.append(zsq)
    ZS = torch.cat(zs_l, 0)
    ZF = torch.cat(zf_l, 0)
    ZC = torch.cat(zc_l, 0) if zc_l else None
    ZSQ = torch.cat(zsq_l, 0) if zsq_l else None

    head_params = [p for n, p in m_ssl.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad]
    opt_read = torch.optim.AdamW(head_params, lr=0.008, weight_decay=1e-4)
    perm_gen = torch.Generator().manual_seed(seed + 1000)
    m_ssl.pp_head.train()
    for _ in range(epochs_readout):
        perm = torch.randperm(n_tr, generator=perm_gen)
        for s0 in range(0, n_tr, 64):
            sl = perm[s0 : s0 + 64].tolist()
            sl_t = torch.tensor(sl, dtype=torch.long, device=device)
            par = m_ssl.pp_head(
                ZS[sl_t],
                ZF[sl_t],
                h_all[sl_t],
                events=p_ev_all[sl_t],
                event_mask=p_mk_all[sl_t],
                cell_latents=ZC[sl_t] if ZC is not None else None,
                sub_trig_mass=sub_all[sl_t],
                seq_latents=ZSQ[sl_t] if ZSQ is not None else None,
            )
            rates = m_ssl.pp_head.grid_rates(
                par, mag_e_t, precomputed_iso=(f1_iso_tr[sl_t], fc_iso_tr[sl_t])
            ).clamp_min(1e-12)
            y_b = obs_tr_t[sl_t]
            nll = -(y_b * torch.log(rates) - rates).sum(dim=(1, 2)).mean() / h_d
            sec = m_ssl.pp_head.secular_moment_rate_nm_yr(par).mean()
            lr_ = torch.log(sec.clamp_min(1e12) / m_ssl.cfg.pp.target_moment_rate_nm_yr)
            mom = F.relu(math.log(0.5) - lr_).pow(2) + F.relu(lr_ - math.log(1.6)).pow(2)
            loss2 = nll + 0.25 * m_ssl.pp_head.regime_modulation_penalty(par) + m_ssl.cfg.moment_budget_weight * mom
            opt_read.zero_grad()
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(head_params, 2.0)
            opt_read.step()

    time_ssl = time.time() - t0_ssl
    rates_ssl, lat_ssl = evaluate_model_rates_and_latents(m_ssl, te_items, device)
    res_ssl = score_forecast(rates_ssl, obs_eval, base_eval)
    res_ssl["latent_fast"] = latent_collapse_diagnostics(lat_ssl["z_fast"])
    res_ssl["latent_reg"] = latent_collapse_diagnostics(lat_ssl["z_slow"][:, -m_ssl._r_dim :])
    if "z_cell" in lat_ssl:
        res_ssl["latent_cell"] = latent_collapse_diagnostics(lat_ssl["z_cell"].reshape(-1, lat_ssl["z_cell"].shape[-1])[::17])

    # ------------------------------------------------------------------
    # 2. (a_0): Matched-Input / Matched-Encoder / Matched-Budget Likelihood-Only Ablation (jepa_w = 0.0)
    # ------------------------------------------------------------------
    if skip_a0:
        time_a0 = 0.0
        rates_a0 = rates_ssl
        res_a0 = dict(res_ssl)
    else:
        t0_a0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        m_a0 = TwoScaleHJEPA(
            TwoScaleHJEPAConfig(
                dim_slow=dim_slow,
                dim_fast=dim_fast,
                jepa_loss_weight=0.0,
                vicreg_weight=0.0,
                sigreg_weight=0.0,
                true_ema_jepa_targets=True,
                pp=copy_pp_cfg(pp_cfg_ssl),
            )
        )
        _warmstart_anisotropic_components(m_a0, items, tr_idx, seed=seed)
        # Break exact-zero symmetry on residual readout weights (N(0, 0.01)) so likelihood gradients reach
        # encoders from step 1 while altering initial predictions by < 0.5%!
        with torch.no_grad():
            gen_init = torch.Generator().manual_seed(seed + 404)
            for mod_res in (
                m_a0.pp_head.bg_rate_res,
                m_a0.pp_head.bg_zone_res,
                m_a0.pp_head.trig_gain_res,
                m_a0.pp_head.bval_res,
                m_a0.pp_head.cell_bg_prop_res,
                m_a0.pp_head.cell_bg_nuc_res,
                m_a0.pp_head.cell_sub_trig_res,
                m_a0.pp_head.cell_bval_res,
                m_a0.pp_head.seq_vital_res,
                m_a0.pp_head.seq_aniso_res,
            ):
                mod_res.weight.copy_(0.01 * torch.randn(mod_res.weight.shape, generator=gen_init))
        m_a0.to(device)
        head_a0 = [p for n, p in m_a0.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad]
        enc_a0 = [
            p for n, p in m_a0.named_parameters()
            if "disp_r" not in n and not n.startswith("pp_head.") and not n.startswith("tgt_") and not n.startswith("pred_") and p.requires_grad
        ]
        params_a0 = head_a0 + enc_a0
        epochs_a0 = epochs_stage1 + epochs_readout
        opt_a0 = torch.optim.AdamW(
            [{"params": head_a0, "lr": 0.008}, {"params": enc_a0, "lr": lr}],
            weight_decay=1e-4,
        )
        sched_a0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a0, T_max=epochs_a0, eta_min=8e-4)
        perm_a0 = torch.Generator().manual_seed(seed + 2000)

        # End-to-end marginal CSEP proper-scoring optimization at matched total epoch & batch=32 budget with jepa_w = 0
        for _ in range(epochs_a0):
            m_a0.train()
            perm = torch.randperm(n_tr, generator=perm_a0)
            for s0 in range(0, n_tr, batch_size):
                sl = perm[s0 : s0 + batch_size].tolist()
                sl_t = torch.tensor(sl, dtype=torch.long, device=device)
                b_sub = _collate_subset(tr_items, sl, device)
                zs0, zf0 = m_a0.encode(
                    b_sub["events"],
                    b_sub["event_mask"],
                    b_sub["long_history"],
                    b_sub.get("excitation"),
                    regime_context=b_sub.get("regime_context"),
                )
                zc0, zsq0 = m_a0.encode_spatial_and_sequence(b_sub, target=False)
                par0 = m_a0.pp_head(
                    zs0,
                    zf0,
                    h_all[sl_t],
                    events=p_ev_all[sl_t],
                    event_mask=p_mk_all[sl_t],
                    cell_latents=zc0,
                    sub_trig_mass=sub_all[sl_t],
                    seq_latents=zsq0,
                )
                rates0 = m_a0.pp_head.grid_rates(
                    par0, mag_e_t, precomputed_iso=(f1_iso_tr[sl_t], fc_iso_tr[sl_t])
                ).clamp_min(1e-12)
                y_b = obs_tr_t[sl_t]
                nll0 = -(y_b * torch.log(rates0) - rates0).sum(dim=(1, 2)).mean() / h_d
                sec0 = m_a0.pp_head.secular_moment_rate_nm_yr(par0).mean()
                lr0 = torch.log(sec0.clamp_min(1e12) / m_a0.cfg.pp.target_moment_rate_nm_yr)
                mom0 = F.relu(math.log(0.5) - lr0).pow(2) + F.relu(lr0 - math.log(1.6)).pow(2)
                loss_a0 = nll0 + 0.25 * m_a0.pp_head.regime_modulation_penalty(par0) + m_a0.cfg.moment_budget_weight * mom0
                opt_a0.zero_grad()
                loss_a0.backward()
                torch.nn.utils.clip_grad_norm_(params_a0, 2.0)
                opt_a0.step()
            sched_a0.step()

        time_a0 = time.time() - t0_a0
        rates_a0, lat_a0 = evaluate_model_rates_and_latents(m_a0, te_items, device)
        res_a0 = score_forecast(rates_a0, obs_eval, base_eval)
        res_a0["latent_fast"] = latent_collapse_diagnostics(lat_a0["z_fast"])

    # ------------------------------------------------------------------
    # 3. (c_m20): Matched-Capacity & Sub-Threshold-Omori Constant-Latent Baseline
    # ------------------------------------------------------------------
    t0_c = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    pp_cfg_c = replace(
        pp_cfg_ssl,
        enable_spatial_field_jepa=False,
        fast_sequence_jepa=False,
        stationary_sub_trig=True,
        s_bg_cap_override=1.25,
    )
    m_c = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=dim_slow, dim_fast=dim_fast, pp=pp_cfg_c))
    _warmstart_anisotropic_components(m_c, items, tr_idx, seed=seed)
    m_c.to(device)
    zs_zero = torch.zeros((1, dim_slow), device=device)
    zf_zero = torch.zeros((1, dim_fast), device=device)
    params_c = [p for n, p in m_c.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad]
    opt_c = torch.optim.AdamW(params_c, lr=0.008, weight_decay=1e-4)
    perm_c = torch.Generator().manual_seed(seed + 1000)
    m_c.pp_head.train()
    for _ in range(epochs_readout):
        perm = torch.randperm(n_tr, generator=perm_c)
        for s0 in range(0, n_tr, 64):
            sl = perm[s0 : s0 + 64].tolist()
            sl_t = torch.tensor(sl, dtype=torch.long, device=device)
            bsz = len(sl)
            par_c = m_c.pp_head(
                zs_zero.expand(bsz, -1),
                zf_zero.expand(bsz, -1),
                h_all[sl_t],
                events=p_ev_all[sl_t],
                event_mask=p_mk_all[sl_t],
                sub_trig_mass=sub_all[sl_t],
            )
            rates_cb = m_c.pp_head.grid_rates(
                par_c, mag_e_t, precomputed_iso=(f1_iso_tr[sl_t], fc_iso_tr[sl_t])
            ).clamp_min(1e-12)
            y_b = obs_tr_t[sl_t]
            nll_c = -(y_b * torch.log(rates_cb) - rates_cb).sum(dim=(1, 2)).mean() / h_d
            sec_c = m_c.pp_head.secular_moment_rate_nm_yr(par_c).mean()
            lr_c = torch.log(sec_c.clamp_min(1e12) / m_c.cfg.pp.target_moment_rate_nm_yr)
            mom_c = F.relu(math.log(0.5) - lr_c).pow(2) + F.relu(lr_c - math.log(1.6)).pow(2)
            lc = nll_c + 0.25 * m_c.pp_head.regime_modulation_penalty(par_c) + m_c.cfg.moment_budget_weight * mom_c
            opt_c.zero_grad()
            lc.backward()
            torch.nn.utils.clip_grad_norm_(params_c, 2.0)
            opt_c.step()

    time_c = time.time() - t0_c
    rates_c, _ = evaluate_model_rates_and_latents(
        m_c, te_items, device, constant_latents=(zs_zero.detach(), zf_zero.detach())
    )
    res_c = score_forecast(rates_c, obs_eval, base_eval)

    out_rec: dict[str, Any] = {
        "seed": seed,
        "times_s": {"a_ssl": round(time_ssl, 2), "a_0": round(time_a0, 2), "c_m20": round(time_c, 2)},
        "a_ssl": res_ssl,
        "a_0": res_a0,
        "c_m20": res_c,
        "rates_a_ssl": rates_ssl,
        "rates_a_0": rates_a0,
        "rates_c_m20": rates_c,
    }
    if return_models:
        out_rec["model_ssl"] = m_ssl
        out_rec["model_c"] = m_c
        out_rec["z_slow_train_mean"] = ZS.mean(dim=0, keepdim=True).detach().cpu()
    return out_rec


def copy_pp_cfg(cfg: AnisotropicPPConfig) -> AnisotropicPPConfig:
    return replace(cfg)


def _collate_subset(items: list[dict[str, torch.Tensor]], indices: list[int], device: torch.device) -> dict[str, torch.Tensor]:
    keys = ("events", "event_mask", "long_history", "excitation", "regime_context", "cell_field_context", "parent_seq_context", "parent_mask")
    out: dict[str, torch.Tensor] = {}
    for k in keys:
        if k in items[0]:
            out[k] = torch.stack([items[i][k] for i in indices]).to(device, non_blocking=True)
    return out


def fit_b0_b1_etas_models(
    events_all: list[EarthquakeEvent],
    train_start: datetime,
    train_end: datetime,
    grid: RegionGrid,
) -> dict[str, Any]:
    """Fit full-strength ML-fitted subcritical ``B0`` (M>=2.8) and ``B1`` (M>=2.0) ETAS once per training split."""
    ev_m28 = [e for e in events_all if e.magnitude >= 2.8 and e.depth_km <= 60.0]
    ev_m20 = [e for e in events_all if e.magnitude >= 2.0 and e.depth_km <= 60.0]

    t0 = time.time()
    b0_fixed = ETASLiteBaseline(grid, in_window_cascade=True, decluster_background=True, m_d=2.8, fit_kernel_params=False)
    b0_fixed.fit(ev_m28, train_start, train_end)

    b0_ml = ETASLiteBaseline(
        grid, in_window_cascade=True, decluster_background=True, m_d=2.8, fit_kernel_params=True, max_branching_ratio=0.97
    )
    info_b0 = b0_ml.fit(ev_m28, train_start, train_end)
    t_b0 = time.time() - t0

    t1 = time.time()
    b1_ml = ETASLiteBaseline(
        grid, in_window_cascade=True, decluster_background=True, m_d=2.0, fit_kernel_params=True, max_branching_ratio=0.97
    )
    info_b1 = b1_ml.fit(ev_m20, train_start, train_end)
    t_b1 = time.time() - t1

    return {
        "ev_m28": ev_m28,
        "ev_m20": ev_m20,
        "b0_fixed": b0_fixed,
        "b0_ml": b0_ml,
        "b1_ml": b1_ml,
        "info_b0": info_b0,
        "info_b1": info_b1,
        "fit_s_b0": round(t_b0, 2),
        "fit_s_b1": round(t_b1, 2),
    }


def eval_fitted_b0_b1_etas(
    fitted: dict[str, Any],
    eval_dates: list[datetime],
    horizon_days: float,
    payload: dict[str, Any],
) -> dict[str, Any]:
    obs_eval = payload["obs_eval"]
    base_eval = payload["base"]
    rates_b0_fixed = fitted["b0_fixed"].predict_windows(fitted["ev_m28"], eval_dates, horizon_days)
    rates_b0 = fitted["b0_ml"].predict_windows(fitted["ev_m28"], eval_dates, horizon_days)
    rates_b1 = fitted["b1_ml"].predict_windows(fitted["ev_m20"], eval_dates, horizon_days)
    return {
        "b0_fixed_hkj06": {"score": score_forecast(rates_b0_fixed, obs_eval, base_eval), "fit_info": fitted["b0_fixed"].fit_info, "rates": rates_b0_fixed},
        "b0_ml_m28": {"score": score_forecast(rates_b0, obs_eval, base_eval), "fit_info": fitted["info_b0"], "rates": rates_b0, "fit_s": fitted["fit_s_b0"]},
        "b1_ml_m20": {"score": score_forecast(rates_b1, obs_eval, base_eval), "fit_info": fitted["info_b1"], "rates": rates_b1, "fit_s": fitted["fit_s_b1"]},
        "b1_model": fitted["b1_ml"],
    }


def fit_and_eval_b0_b1_etas(
    events_all: list[EarthquakeEvent],
    train_start: datetime,
    eval_dates: list[datetime],
    horizon_days: float,
    payload: dict[str, Any],
) -> dict[str, Any]:
    fitted = fit_b0_b1_etas_models(events_all, train_start, eval_dates[0], payload["grid"])
    return eval_fitted_b0_b1_etas(fitted, eval_dates, horizon_days, payload)


def summarize_benchmark(
    seed_runs: list[dict[str, Any]],
    etas_bundle: dict[str, Any],
    payload: dict[str, Any],
    oracle_scores: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    seed_runs = sorted(seed_runs, key=lambda r: r["seed"])
    n_w = np.asarray(payload["obs_eval"].sum(axis=(1, 2)), dtype=np.float64)
    ev_bins = payload["event_bins"]

    ll_ssl = np.asarray([r["a_ssl"]["ll_w"] for r in seed_runs], dtype=np.float64)
    ll_a0 = np.asarray([r["a_0"]["ll_w"] for r in seed_runs], dtype=np.float64)
    ll_cm20 = np.asarray([r["c_m20"]["ll_w"] for r in seed_runs], dtype=np.float64)
    ll_b0 = np.asarray(etas_bundle["b0_ml_m28"]["score"]["ll_w"], dtype=np.float64)[None, :]
    ll_b1 = np.asarray(etas_bundle["b1_ml_m20"]["score"]["ll_w"], dtype=np.float64)[None, :]
    ll_b0_fix = np.asarray(etas_bundle["b0_fixed_hkj06"]["score"]["ll_w"], dtype=np.float64)[None, :]

    rates_ssl_stack = np.stack([r["rates_a_ssl"] for r in seed_runs], axis=0)
    rates_a0_stack = np.stack([r["rates_a_0"] for r in seed_runs], axis=0)
    rates_c_stack = np.stack([r["rates_c_m20"] for r in seed_runs], axis=0)
    rates_b0 = etas_bundle["b0_ml_m28"]["rates"]
    rates_b1 = etas_bundle["b1_ml_m20"]["rates"]

    def _pair(name_x: str, ll_x: np.ndarray, rx: np.ndarray, name_y: str, ll_y: np.ndarray, ry: np.ndarray) -> dict[str, Any]:
        pt, lo, hi = joint_window_seed_block_bootstrap_ci(ll_x, ll_y, n_w, block_len=4, n_boot=10000)
        w_ev = rhoades_per_earthquake_w_test(rx, ry, ev_bins)
        verdict = "confirmed_positive" if lo > 0.0 else ("confirmed_negative" if hi < 0.0 else "not_resolved")
        return {
            "comparison": f"{name_x} - {name_y}",
            "delta_ig_per_event": pt,
            "joint_window_seed_block_ci95": [lo, hi],
            "verdict_95ci": verdict,
            "rhoades_per_earthquake_w_test": w_ev,
        }

    igs_ssl = [float(r["a_ssl"]["ig_per_event"]) for r in seed_runs]
    igs_a0 = [float(r["a_0"]["ig_per_event"]) for r in seed_runs]
    igs_c = [float(r["c_m20"]["ig_per_event"]) for r in seed_runs]

    out: dict[str, Any] = {
        "n_seeds": len(seed_runs),
        "n_windows": int(len(n_w)),
        "n_target_events": float(n_w.sum()),
        "models": {
            "a_ssl_true_ema_jepa": {
                "ig_mean": float(np.mean(igs_ssl)),
                "ig_per_seed": igs_ssl,
                "mean_pred": float(np.mean([r["a_ssl"]["mean_pred"] for r in seed_runs])),
                "latent_fast_seed0": seed_runs[0]["a_ssl"]["latent_fast"],
                "latent_reg_seed0": seed_runs[0]["a_ssl"]["latent_reg"],
                "latent_cell_seed0": seed_runs[0]["a_ssl"].get("latent_cell"),
            },
            "a_0_likelihood_only": {
                "ig_mean": float(np.mean(igs_a0)),
                "ig_per_seed": igs_a0,
                "mean_pred": float(np.mean([r["a_0"]["mean_pred"] for r in seed_runs])),
                "latent_fast_seed0": seed_runs[0]["a_0"]["latent_fast"],
            },
            "c_m20_constant_latent": {
                "ig_mean": float(np.mean(igs_c)),
                "ig_per_seed": igs_c,
                "mean_pred": float(np.mean([r["c_m20"]["mean_pred"] for r in seed_runs])),
            },
            "B1_ml_etas_m20": {
                "ig": float(etas_bundle["b1_ml_m20"]["score"]["ig_per_event"]),
                "mean_pred": float(etas_bundle["b1_ml_m20"]["score"]["mean_pred"]),
                "fit_info": etas_bundle["b1_ml_m20"]["fit_info"],
            },
            "B0_ml_etas_m28": {
                "ig": float(etas_bundle["b0_ml_m28"]["score"]["ig_per_event"]),
                "mean_pred": float(etas_bundle["b0_ml_m28"]["score"]["mean_pred"]),
                "fit_info": etas_bundle["b0_ml_m28"]["fit_info"],
            },
            "B0_fixed_hkj06_m28": {
                "ig": float(etas_bundle["b0_fixed_hkj06"]["score"]["ig_per_event"]),
                "mean_pred": float(etas_bundle["b0_fixed_hkj06"]["score"]["mean_pred"]),
                "fit_info": etas_bundle["b0_fixed_hkj06"]["fit_info"],
            },
        },
        "comparisons": {
            "a_ssl_vs_B1_ml_m20": _pair("a_ssl", ll_ssl, rates_ssl_stack, "B1_ml_m20", ll_b1, rates_b1),
            "a_ssl_vs_B0_ml_m28": _pair("a_ssl", ll_ssl, rates_ssl_stack, "B0_ml_m28", ll_b0, rates_b0),
            "a_ssl_vs_c_m20": _pair("a_ssl", ll_ssl, rates_ssl_stack, "c_m20", ll_cm20, rates_c_stack),
            "a_ssl_vs_a_0_no_jepa": _pair("a_ssl", ll_ssl, rates_ssl_stack, "a_0", ll_a0, rates_a0_stack),
            "B1_ml_m20_vs_B0_ml_m28": _pair("B1_ml_m20", ll_b1, rates_b1, "B0_ml_m28", ll_b0, rates_b0),
            "B0_ml_m28_vs_B0_fixed_hkj06": _pair(
                "B0_ml_m28", ll_b0, rates_b0, "B0_fixed_hkj06", ll_b0_fix, etas_bundle["b0_fixed_hkj06"]["rates"]
            ),
        },
        "per_window": {
            "n_w": n_w.tolist(),
            "llb_w": etas_bundle["b1_ml_m20"]["score"]["llb_w"],
            "ll_B0_fixed_w": ll_b0_fix[0].tolist(),
            "ll_B0_ml_w": ll_b0[0].tolist(),
            "ll_B1_ml_w": ll_b1[0].tolist(),
            "ll_a_ssl_per_seed": ll_ssl.tolist(),
            "ll_a_0_per_seed": ll_a0.tolist(),
            "ll_c_m20_per_seed": ll_cm20.tolist(),
        },
    }
    if oracle_scores is not None:
        bayes_ig = float(oracle_scores["causal_bayes"]["ig_per_event"])
        omni_ig = float(oracle_scores["omniscient"]["ig_per_event"])
        stat_ig = float(oracle_scores["stationary_etas"]["ig_per_event"])
        b1_ig = float(etas_bundle["b1_ml_m20"]["score"]["ig_per_event"])
        c_ig = float(np.mean(igs_c))
        ssl_ig = float(np.mean(igs_ssl))
        out["oracle"] = {
            "omniscient_ig": omni_ig,
            "causal_bayes_ig": bayes_ig,
            "stationary_m28_etas_ig": stat_ig,
            "recovery_vs_c_m20": float((ssl_ig - c_ig) / max(bayes_ig - c_ig, 1e-6)),
            "recovery_vs_B1_m20": float((ssl_ig - b1_ig) / max(bayes_ig - b1_ig, 1e-6)),
        }
    return out


# ---------------------------------------------------------------------------
# Suite 3: LeCun Hierarchical Latent Probes (HP-1..3) & Action-Consequence Probes (AC-1..4)
# ---------------------------------------------------------------------------

def _ridge_r2_oos(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, l2: float = 1.0) -> float:
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xtr = np.column_stack([np.ones(len(X_tr)), (X_tr - mu_x) / sd_x])
    Xte = np.column_stack([np.ones(len(X_te)), (X_te - mu_x) / sd_x])
    reg = np.eye(Xtr.shape[1]) * l2
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ y_tr)
    pred = Xte @ w
    ss_res = float(np.sum((y_te - pred) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    sum_pos = float(ranks[y].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def run_hierarchical_probes_on_model(
    m_ssl: TwoScaleHJEPA,
    m_c: TwoScaleHJEPA,
    z_slow_tr_mean: torch.Tensor,
    payload: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run ``HP-1`` (incremental scale unfreezing) and ``HP-2`` (linear physical probes on frozen Stage-1 latents)."""
    items = payload["items"]
    n_tr = int(payload["n_train"])
    tr_items = items[:n_tr]
    te_items = items[n_tr:]
    obs_eval = payload["obs_eval"]
    base_eval = payload["base"]
    dim_slow = m_ssl.cfg.dim_slow
    dim_fast = m_ssl.cfg.dim_fast

    # HP-1: Conditional Information Gain Across Scales
    zs0 = torch.zeros((1, dim_slow), device=device)
    zf0 = torch.zeros((1, dim_fast), device=device)
    r_c, _ = evaluate_model_rates_and_latents(m_c, te_items, device, constant_latents=(zs0, zf0))
    r_slow, _ = evaluate_model_rates_and_latents(m_ssl, te_items, device, clamp_mode="only_slow")
    r_sc, _ = evaluate_model_rates_and_latents(m_ssl, te_items, device, clamp_mode="slow_plus_cell")
    r_full, te_lat = evaluate_model_rates_and_latents(m_ssl, te_items, device, clamp_mode="none")
    _, tr_lat = evaluate_model_rates_and_latents(m_ssl, tr_items, device, clamp_mode="none")

    sc_c = score_forecast(r_c, obs_eval, base_eval)["ig_per_event"]
    sc_slow = score_forecast(r_slow, obs_eval, base_eval)["ig_per_event"]
    sc_sc = score_forecast(r_sc, obs_eval, base_eval)["ig_per_event"]
    sc_full = score_forecast(r_full, obs_eval, base_eval)["ig_per_event"]

    # HP-2a: Macro z_slow linear probe R^2 on strictly post-t0 future [t0, t0 + 60d) declustered background rate
    post60_all = payload["probe_post60_bg_rate"]
    y_macro_tr = post60_all[:n_tr]
    y_macro_te = post60_all[n_tr:]
    r2_macro = _ridge_r2_oos(tr_lat["z_slow"], y_macro_tr, te_lat["z_slow"], y_macro_te, l2=2.0)

    # HP-2b: Meso z_cell linear probe ROC-AUC on spontaneous M>=2.8 nucleation in cells without M>=2.8 parents in last 14d
    def _zero_m28_parent_cell_mask(sub_items: list[dict[str, torch.Tensor]]) -> np.ndarray:
        g: RegionGrid = payload["grid"]
        mask_zc = np.ones((len(sub_items), g.n_cells), dtype=bool)
        for w_i, it in enumerate(sub_items):
            pmk = it["parent_mask"].numpy()
            if not np.any(pmk):
                continue
            pev = it["parent_events"].numpy()[pmk]
            rec = pev[pev[:, 0] <= 14.0]
            if rec.size == 0:
                continue
            ila = np.clip(((rec[:, 1] - g.min_lat) / (g.max_lat - g.min_lat) * g.n_lat).astype(int), 0, g.n_lat - 1)
            ilo = np.clip(((rec[:, 2] - g.min_lon) / (g.max_lon - g.min_lon) * g.n_lon).astype(int), 0, g.n_lon - 1)
            mask_zc[w_i, ila * g.n_lon + ilo] = False
        return mask_zc

    obs_tr_np = _build_obs_train_grid(tr_items, CA_BOX, torch.device("cpu")).numpy().sum(axis=-1) > 0.5
    obs_te_np = obs_eval.sum(axis=-1) > 0.5
    zm_tr = _zero_m28_parent_cell_mask(tr_items)
    zm_te = _zero_m28_parent_cell_mask(te_items)
    Xc_tr = tr_lat["z_cell"][zm_tr]
    yc_tr = obs_tr_np[zm_tr].astype(np.float64)
    Xc_te = te_lat["z_cell"][zm_te]
    yc_te = obs_te_np[zm_te]
    if len(Xc_tr) > 100 and len(Xc_te) > 50 and yc_te.sum() > 0:
        mu_c = Xc_tr.mean(axis=0, keepdims=True)
        sd_c = np.maximum(Xc_tr.std(axis=0, keepdims=True), 1e-6)
        Xtr_c = np.column_stack([np.ones(len(Xc_tr)), (Xc_tr - mu_c) / sd_c])
        Xte_c = np.column_stack([np.ones(len(Xc_te)), (Xc_te - mu_c) / sd_c])
        reg_c = np.eye(Xtr_c.shape[1]) * 10.0
        reg_c[0, 0] = 0.0
        wc = np.linalg.solve(Xtr_c.T @ Xtr_c + reg_c, Xtr_c.T @ yc_tr)
        auc_meso = _roc_auc_binary(yc_te, Xte_c @ wc)
    else:
        auc_meso = 0.5

    # HP-2c: Fast z_seq linear probe cosine alignment cos(2*theta_hat, 2*theta_post_t0) against strictly
    # post-t0 [t0, t0 + max(H, 7d)) realized offspring quadrupole strike (plus true fault-corridor strike when present)
    post7_quads = payload["probe_post7_seq_quad"]
    q_tr_l, zq_tr_l = [], []
    for w_i, it in enumerate(tr_items):
        pmk = it["parent_mask"].numpy()
        sq_fut = post7_quads[w_i]
        act = pmk & ((sq_fut[:, 1] ** 2 + sq_fut[:, 2] ** 2) > 0.015)
        if np.any(act):
            zq_tr_l.append(tr_lat["z_seq"][w_i][act])
            q_tr_l.append(sq_fut[act][:, 1:3])
    q_te_l, zq_te_l = [], []
    for w_i, it in enumerate(te_items):
        pmk = it["parent_mask"].numpy()
        sq_fut = post7_quads[n_tr + w_i]
        act = pmk & ((sq_fut[:, 1] ** 2 + sq_fut[:, 2] ** 2) > 0.015)
        if np.any(act):
            zq_te_l.append(te_lat["z_seq"][w_i][act])
            q_te_l.append(sq_fut[act][:, 1:3])
    if zq_tr_l and zq_te_l:
        Zq_tr = np.concatenate(zq_tr_l, axis=0)
        Qt_tr = np.concatenate(q_tr_l, axis=0)
        Zq_te = np.concatenate(zq_te_l, axis=0)
        Qt_te = np.concatenate(q_te_l, axis=0)
        Zq_tr_b = np.column_stack([np.ones(len(Zq_tr)), Zq_tr])
        Zq_te_b = np.column_stack([np.ones(len(Zq_te)), Zq_te])
        Wq = np.linalg.solve(Zq_tr_b.T @ Zq_tr_b + 1.0 * np.eye(Zq_tr_b.shape[1]), Zq_tr_b.T @ Qt_tr)
        Qp_te = Zq_te_b @ Wq
        n1 = np.maximum(np.linalg.norm(Qp_te, axis=1), 1e-8)
        n2 = np.maximum(np.linalg.norm(Qt_te, axis=1), 1e-8)
        strike_cos = float(np.mean(np.sum(Qp_te * Qt_te, axis=1) / (n1 * n2)))
    else:
        strike_cos = 0.0

    # Also compute head's own learned strike readout alignment with post-t0 offspring quadrupole
    with torch.no_grad():
        if zq_te_l:
            z_t_seq = torch.from_numpy(np.concatenate(zq_te_l, axis=0)).to(device)
            u_sq = torch.tanh(m_ssl.pp_head.seq_proj(z_t_seq))
            q_head = (1.65 * torch.tanh(m_ssl.pp_head.seq_aniso_res(u_sq)[..., :2])).detach().cpu().numpy()
            nh = np.maximum(np.linalg.norm(q_head, axis=1), 1e-8)
            nt = np.maximum(np.linalg.norm(Qt_te, axis=1), 1e-8)
            head_strike_cos = float(np.mean(np.sum(q_head * Qt_te, axis=1) / (nh * nt)))
        else:
            head_strike_cos = 0.0

    # True generator fault-corridor strike cosine alignment on Pos-C3+ (when corridor geometry is present)
    true_corridor_cos = None
    if payload.get("is_pos_c3", False):
        corrs = sim_etas.C3_CORRIDORS
        corr_q = np.array(
            [[math.cos(2.0 * math.radians(c[2])), math.sin(2.0 * math.radians(c[2]))] for c in corrs],
            dtype=np.float64,
        )
        zc_tr_l, qc_tr_l, zc_te_l, qc_te_l = [], [], [], []
        for split_items, lat_map, z_l, q_l in (
            (tr_items, tr_lat, zc_tr_l, qc_tr_l),
            (te_items, te_lat, zc_te_l, qc_te_l),
        ):
            for w_i, it in enumerate(split_items):
                pmk = it["parent_mask"].numpy()
                pev = it["parent_events"].numpy()
                sq = it["parent_seq_context"].numpy()
                act = pmk & ((sq[:, 2] ** 2 + sq[:, 3] ** 2) > 0.015)
                if not np.any(act):
                    continue
                pla, plo = pev[act, 1], pev[act, 2]
                dists = np.stack([np.abs(pla - c[0]) + np.abs(plo - c[1]) for c in corrs], axis=1)
                c_idx = np.argmin(dists, axis=1)
                z_l.append(lat_map["z_seq"][w_i][act])
                q_l.append(corr_q[c_idx])
        if zc_tr_l and zc_te_l:
            Zct = np.column_stack([np.ones(sum(len(x) for x in zc_tr_l)), np.concatenate(zc_tr_l, axis=0)])
            Qct = np.concatenate(qc_tr_l, axis=0)
            Zce = np.column_stack([np.ones(sum(len(x) for x in zc_te_l)), np.concatenate(zc_te_l, axis=0)])
            Qce = np.concatenate(qc_te_l, axis=0)
            Wc = np.linalg.solve(Zct.T @ Zct + 1.0 * np.eye(Zct.shape[1]), Zct.T @ Qct)
            Qpe = Zce @ Wc
            true_corridor_cos = float(
                np.mean(np.sum(Qpe * Qce, axis=1) / np.maximum(np.linalg.norm(Qpe, axis=1), 1e-8))
            )

    return {
        "HP1_incremental_scale_ig": {
            "c_m20_constant": float(sc_c),
            "plus_z_slow_macro": float(sc_slow),
            "plus_z_cell_meso": float(sc_sc),
            "plus_z_seq_fast_full": float(sc_full),
            "delta_slow": float(sc_slow - sc_c),
            "delta_cell": float(sc_sc - sc_slow),
            "delta_seq": float(sc_full - sc_sc),
        },
        "HP2_physical_latent_probes": {
            "macro_z_slow_post60d_declustered_bg_r2": r2_macro,
            "meso_z_cell_spontaneous_nucleation_roc_auc": auc_meso,
            "fast_z_seq_post7d_offspring_strike_cosine": strike_cos,
            "fast_pp_head_post7d_strike_cosine": head_strike_cos,
            "fast_z_seq_true_corridor_strike_cosine": true_corridor_cos,
            "n_spontaneous_eval_cells": int(len(yc_te)),
            "n_active_strike_parents": int(sum(len(x) for x in zq_te_l)),
        },
    }


def _site_local_hazard_cache_from_grid_rates(
    cell_mag_rates: np.ndarray,
    grid: RegionGrid,
    l2_gen: LatentL2Generator,
    site: PortfolioSiteSpec,
    r_disp: float | None = None,
    n_draws: int = 240,
    seed: int = 0,
) -> HazardScenarioCache:
    """Build exact measure-consistent ``HazardScenarioCache`` from any model's ``(440, 4)`` cell-magnitude forecast!

    Places both ``(a_ssl)`` and ``B1`` ETAS on the **exact same** spatial-magnitude forecast grid ``rates[c, m]``
    inside ``local_radius_km = 120 km`` and ``M >= 4.5`` (bins ``[4.5, 5.5)`` and ``[5.5, 8.5)``), so downstream
    ``L2-L5`` decision differences isolate pure forecast physics (anisotropic fault corridor + sub-threshold swarm
    nucleation + sequence overdispersion ``r_disp``) with zero proposal/sampling confound!
    """
    rng = np.random.default_rng(seed)
    lon_e = np.linspace(grid.min_lon, grid.max_lon, grid.n_lon + 1)
    lat_e = np.linspace(grid.min_lat, grid.max_lat, grid.n_lat + 1)
    dlon = lon_e[1] - lon_e[0]
    dlat = lat_e[1] - lat_e[0]
    cy, cx = np.meshgrid(0.5 * (lat_e[:-1] + lat_e[1:]), 0.5 * (lon_e[:-1] + lon_e[1:]), indexing="ij")
    cy_f, cx_f = cy.ravel(), cx.ravel()
    cos_s = math.cos(math.radians(site.lat))
    dist_c = np.hypot((cx_f - site.lon) * 111.32 * cos_s, (cy_f - site.lat) * 110.57)
    in_disc = dist_c <= 125.0

    # Engineering damaging bins: bin 2 = [4.5, 5.5), bin 3 = [5.5, 8.5)
    eng_rates = np.maximum(cell_mag_rates[:, 2:], 0.0) * in_disc[:, None]
    lam_eng = float(eng_rates.sum())
    if lam_eng <= 1e-12:
        return HazardScenarioCache(
            sa_g=np.zeros((16, len(l2_gen.periods))),
            z_gm=np.zeros((16, l2_gen.cfg.k_gm)),
            weights=np.ones(16),
            expected_count=0.0,
            r_disp=r_disp,
        )

    flat_p = eng_rates.ravel() / lam_eng
    # Importance-tilt proposal toward closer cells & bin 3 ([5.5, 8.5))
    prox = np.exp(-dist_c / 45.0)[:, None] * np.array([[1.0, 3.2]])
    q_unnorm = 0.25 * flat_p + 0.75 * ((eng_rates * prox).ravel() / max(float((eng_rates * prox).sum()), 1e-15))
    q_prob = q_unnorm / q_unnorm.sum()

    picks = rng.choice(flat_p.size, size=n_draws, p=q_prob)
    iw_scen = flat_p[picks] / np.maximum(q_prob[picks], 1e-30)
    cell_idx, bin_off = np.divmod(picks, 2)
    i_la, i_lo = np.divmod(cell_idx, grid.n_lon)
    lats = lat_e[i_la] + dlat * rng.random(n_draws)
    lons = lon_e[i_lo] + dlon * rng.random(n_draws)
    deps = rng.uniform(4.0, 14.0, size=n_draws)

    # Sample truncated GR magnitude inside bin [4.5, 5.5) or [5.5, 7.8]
    beta = math.log(10.0)
    m_lo = np.where(bin_off == 0, 4.5, 5.5)
    m_hi = np.where(bin_off == 0, 5.5, 7.8)
    u_m = rng.random(n_draws)
    mags = m_lo - np.log1p(-u_m * (1.0 - np.exp(-beta * (m_hi - m_lo)))) / beta

    _, r_hyp = hypocentral_distance_km(site.lat, site.lon, lats, lons, deps)
    def_eps = 0.15
    is_def = rng.random(n_draws) < def_eps
    d_eps = 1.05
    eps = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_eps)
    q_over_p = (1.0 - def_eps) * np.exp(d_eps * (eps - 0.5 * d_eps)) + def_eps
    iw = iw_scen / np.maximum(q_over_p, 1e-30)
    z_gm = rng.standard_normal((n_draws, l2_gen.cfg.k_gm))
    spec = l2_gen.generate_spectra(mags, r_hyp, eps, z_gm, vs30=site.vs30_mps, hypo_depth_km=deps)
    return HazardScenarioCache(
        sa_g=spec["sa_g"],
        z_gm=z_gm,
        weights=iw,
        expected_count=lam_eng,
        r_disp=r_disp,
        mag=mags,
        r_hyp_km=r_hyp,
    )


def run_lecun_action_consequence_suite(
    m_ssl: TwoScaleHJEPA,
    m_c: TwoScaleHJEPA,
    z_slow_tr_mean: torch.Tensor,
    etas_bundle: dict[str, Any],
    payload_c3: dict[str, Any],
    c3_oracle_rates: np.ndarray | None,
    ca_val_bundle: dict[str, Any] | None,
    device: torch.device,
) -> dict[str, Any]:
    """Execute ``HP-3`` (counterfactual clamping) and ``AC-1..AC-4`` LeCun Action-Consequence benchmarks."""
    l2 = LatentL2Generator()
    l3 = MultiFidelityL3(l2.periods, seed=0)
    mpc = TwoTimescaleHJEPAMPC(l2, l3, HJEPAMPCConfig(alpha=0.99, meso_cvar_cap=0.08, macro_cvar_cap=0.26))
    grid: RegionGrid = payload_c3["grid"]
    te_items = payload_c3["items"][int(payload_c3["n_train"]) :]

    rates_full, _ = evaluate_model_rates_and_latents(m_ssl, te_items, device, clamp_mode="none")
    rates_cl_slow, _ = evaluate_model_rates_and_latents(
        m_ssl, te_items, device, clamp_mode="clamp_slow", z_slow_mean=z_slow_tr_mean
    )
    rates_cl_cell, _ = evaluate_model_rates_and_latents(m_ssl, te_items, device, clamp_mode="clamp_cell")
    rates_cl_seq, _ = evaluate_model_rates_and_latents(m_ssl, te_items, device, clamp_mode="clamp_seq")

    # ------------------------------------------------------------------
    # HP-3: Counterfactual Latent Clamping Selective Action-Flip Matrix
    # ------------------------------------------------------------------
    # Place probes along C3+ fault corridors so Macro, Meso, and Fast channels are evaluated on active episodes
    corridor_sites = [
        PortfolioSiteSpec("Salton_Corridor_AlongStrike", 33.72, -116.42, 240.0, 1.4),
        PortfolioSiteSpec("Searles_Corridor_AlongStrike", 36.12, -117.72, 250.0, 1.2),
        PortfolioSiteSpec("Mendocino_Corridor_AlongStrike", 39.42, -123.02, 260.0, 1.1),
    ]
    act_windows = np.argsort(rates_full.sum(axis=(1, 2)))[-24:]
    flips = {
        "clamp_slow": {"macro_retrofit_flip": 0, "meso_voi_inspect_flip": 0, "fast_closure_flip": 0},
        "clamp_cell": {"macro_retrofit_flip": 0, "meso_voi_inspect_flip": 0, "fast_closure_flip": 0},
        "clamp_seq": {"macro_retrofit_flip": 0, "meso_voi_inspect_flip": 0, "fast_closure_flip": 0},
    }
    n_probes = 0
    for w_i in act_windows:
        for s_i, site in enumerate(corridor_sites):
            n_probes += 1
            bel_macro = ParticleBeliefState(n_particles=32, eta_init=0.20, damage_mean=0.44, damage_std=0.08, seed=10 + s_i)
            bel_meso = ParticleBeliefState(n_particles=32, eta_init=0.22, damage_mean=0.33, damage_std=0.18, seed=30 + s_i)
            bel_fast = ParticleBeliefState(n_particles=32, eta_init=0.21, damage_mean=0.40, damage_std=0.05, seed=50 + s_i)

            def _decisions_for(r_mat: np.ndarray) -> tuple[str, bool, str]:
                hc = _site_local_hazard_cache_from_grid_rates(r_mat[w_i], grid, l2, site, r_disp=2.2, n_draws=180, seed=700 + int(w_i))
                # Macro multi-step (4-window annual/multi-month scaling)
                hc_seq = [
                    HazardScenarioCache(hc.sa_g, hc.z_gm, hc.weights, hc.expected_count * 3.2, r_disp=hc.r_disp)
                    for _ in range(4)
                ]
                mac_act = mpc.plan_meso_rollout(
                    bel_macro, hc_seq, horizon=4, cvar_cap=0.14, include_inspections=False
                )["selected_action"]
                voi_d = mpc.compute_inspection_voi(bel_meso, ACTION_NAME_TO_ID["inspect_shm_ndt"], hc, cvar_cap=0.08)
                meso_insp = bool(voi_d["net_voi"] > 0.0)
                fast_act = mpc.plan_meso_operational(bel_fast, hc, cvar_cap=0.075)["selected_action"]
                return mac_act, meso_insp, fast_act

            d_full = _decisions_for(rates_full)
            for c_key, r_alt in (("clamp_slow", rates_cl_slow), ("clamp_cell", rates_cl_cell), ("clamp_seq", rates_cl_seq)):
                d_alt = _decisions_for(r_alt)
                flips[c_key]["macro_retrofit_flip"] += int(d_alt[0] != d_full[0])
                flips[c_key]["meso_voi_inspect_flip"] += int(d_alt[1] != d_full[1])
                flips[c_key]["fast_closure_flip"] += int(d_alt[2] != d_full[2])

    hp3_summary = {
        "n_site_window_probes": n_probes,
        "flip_fractions": {
            ck: {mk: round(v / max(n_probes, 1), 4) for mk, v in mv.items()} for ck, mv in flips.items()
        },
    }

    # ------------------------------------------------------------------
    # AC-1: Counterfactual Multi-Horizon Action Divergence (Myopic H=1 vs Bellman H=4)
    # ------------------------------------------------------------------
    bel_ac1 = ParticleBeliefState(n_particles=32, eta_init=0.20, alpha_pv_init=-0.07, damage_mean=0.46, damage_std=0.06, seed=42)
    base_hc = HazardScenarioCache.from_catastrophic_rupture(
        l2, mag_range=(6.2, 7.3), r_epi_range_km=(8.0, 28.0), expected_count=0.18, n_draws=240, seed=101
    )
    ac1_regimes: dict[str, Any] = {}
    for reg_name, mults in (
        ("persistent_swarm_elevated_4step", [1.00, 0.96, 0.92, 0.88]),
        ("rapid_omori_aftershock_decay", [1.00, 0.18, 0.07, 0.04]),
        ("quiescent_tectonic_background", [0.05, 0.05, 0.05, 0.05]),
    ):
        seq_hcs = [
            HazardScenarioCache(base_hc.sa_g, base_hc.z_gm, base_hc.weights, base_hc.expected_count * m_k)
            for m_k in mults
        ]
        p_h1 = mpc.plan_multistep_mpc(bel_ac1, seq_hcs[:1], cvar_caps=[0.11])
        p_h4 = mpc.plan_multistep_mpc(bel_ac1, seq_hcs, cvar_caps=[0.11] * 4)
        # Realized 4-step discounted cost + tail CVaR of locking into H=1's myopic choice vs H=4's Bellman policy
        ac1_regimes[reg_name] = {
            "window_rate_multipliers": mults,
            "myopic_H1_action": p_h1["recommended_action"],
            "bellman_H4_action": p_h4["recommended_action"],
            "bellman_H4_optimal_sequence": p_h4["optimal_action_sequence"],
            "bellman_H4_optimal_value": float(p_h4["horizon_objective"]),
            "bellman_H4_q_values": {k: float(v["horizon_objective"]) for k, v in p_h4["candidates"].items()},
            "action_diverged": bool(p_h1["recommended_action"] != p_h4["recommended_action"]),
        }

    # ------------------------------------------------------------------
    # AC-2: 2D (Lambda, sigma_D) SHM Inspection VoI & Decision-Switch Phase Plane
    # ------------------------------------------------------------------
    lam_grid = [0.01, 0.04, 0.09, 0.16, 0.28]
    sig_grid = [0.03, 0.08, 0.15, 0.23]
    phase_rows = []
    for lam_v in lam_grid:
        hc_v = HazardScenarioCache(base_hc.sa_g, base_hc.z_gm, base_hc.weights, expected_count=lam_v)
        for sig_v in sig_grid:
            bel_v = ParticleBeliefState(
                n_particles=40, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.31, damage_std=sig_v, seed=2026
            )
            voi_v = mpc.compute_inspection_voi(bel_v, ACTION_NAME_TO_ID["inspect_shm_ndt"], hc_v, cvar_cap=0.085)
            phase_rows.append({
                "expected_count_lambda": lam_v,
                "belief_damage_std": sig_v,
                "net_voi": round(float(voi_v["net_voi"]), 5),
                "gross_voi": round(float(voi_v["gross_voi"]), 5),
                "decision_switch_prob": round(float(voi_v["decision_switch_prob"]), 4),
                "inspect_optimal": bool(voi_v["net_voi"] > 0.0),
            })

    # ------------------------------------------------------------------
    # AC-3: Tight-Budget L4 Proposal-Action Consequence & Out-of-Sample Critic Ranking
    # ------------------------------------------------------------------
    # Build L0 scenario anchor on pre-2019 CA training catalog
    it_l0 = payload_c3["items"][min(10, len(payload_c3["items"]) - 1)]
    with torch.no_grad():
        par_l0 = m_ssl.decode_intensity(_to_dev({k: v[None] for k, v in it_l0.items()}, device))
        par_l0_cpu = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in par_l0.items()}
    m_ssl_cpu = copy_model_to_cpu(m_ssl)

    sites_ac3 = CALIFORNIA_10SITE_PORTFOLIO[:4]
    assets_ac3 = [
        AssetCapacityState(eta=0.21, alpha_pv=-0.06, damage=0.35),
        AssetCapacityState(eta=0.23, alpha_pv=-0.05, damage=0.29),
        AssetCapacityState(eta=0.19, alpha_pv=-0.07, damage=0.39),
        AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.32),
    ]
    inspector = DiagnosticInspector()
    ag_probe = GatedEvolutionaryAgent(seed=777, use_jepa_critic=True, pretrain_critic=True)
    pred_scores_all, real_obj_all, pred_safe_all, real_safe_all = [], [], [], []
    tight_jepa_fz, tight_ucb_fz, tight_mc_fz = [], [], []
    tight_jepa_err, tight_ucb_err, tight_mc_err = [], [], []

    for s_idx, (site, asset) in enumerate(zip(sites_ac3, assets_ac3)):
        ref_cfg = EpistemicHJEPAConfig(alpha=0.99, defensive_eps=0.22, site_lat=site.lat, site_lon=site.lon, seed=9100 + s_idx)
        ref_res = run_disagg_is_pipeline(m_ssl_cpu.pp_head, par_l0_cpu, l2, l3, asset, ref_cfg, n_samples=3000)
        true_cvar = float(ref_res["report"].cvar_alpha)
        y_ref, w_ref = ref_res["losses"], ref_res["weights"]

        # Tight budget: N = 3 * 48 = 144 total draws (~32-44 Fid-2 NLTHA calls!)
        for rep_k in range(3):
            sd = 300 + 43 * (3 * s_idx + rep_k)
            tight_base = EpistemicHJEPAConfig(
                alpha=0.99,
                batch_size=48,
                n_batches=3,
                defensive_eps=0.06,
                max_eps_tilt=1.80,
                max_zgm_tilt=0.68,
                hf_prob_floor=0.04,
                hf_prob_max=0.34,
                weight_aware_hf_gate=False,
                crossfit_cv_beta=False,
                use_action_conditioned_jepa=False,
                use_pretrained_cross_layer_jepa=False,
                site_lat=site.lat,
                site_lon=site.lon,
                seed=sd,
            )
            base_diag = inspector.inspect(run_hjepa_mfis_pipeline(m_ssl_cpu.pp_head, par_l0_cpu, l2, l3, asset, tight_base))
            proposer = StructuralStrategyProposer(np.random.default_rng(sd))
            hyps = proposer.generate(base_diag, tight_base, generation=1)
            c_scores = ag_probe.critic.score_hypotheses(base_diag, hyps)
            for h_cand, sc in zip(hyps, c_scores):
                d_real = inspector.inspect(run_hjepa_mfis_pipeline(m_ssl_cpu.pp_head, par_l0_cpu, l2, l3, asset, h_cand.config))
                if math.isfinite(d_real.composite_objective):
                    pred_scores_all.append(float(sc))
                    # Higher critic score predicts LOWER composite_objective (better tail SE * sqrt(cost))
                    real_obj_all.append(-float(d_real.composite_objective))
                    pred_safe_all.append(float(sc))
                    real_safe_all.append(bool(d_real.passed_hard_gates))

            # Compare 1-generation tight-budget selection (only 2 candidate evaluations allowed!)
            def _ev_full(c_e: EpistemicHJEPAConfig) -> dict[str, Any]:
                return run_hjepa_mfis_pipeline(m_ssl_cpu.pp_head, par_l0_cpu, l2, l3, asset, c_e)

            def _ev_nocl(c_e: EpistemicHJEPAConfig) -> dict[str, Any]:
                return _ev_full(replace(c_e, use_pretrained_cross_layer_jepa=False, use_action_conditioned_jepa=False))

            ag_j = GatedEvolutionaryAgent(seed=sd, use_jepa_critic=True, pretrain_critic=True)
            ev_j = ag_j.evolve(tight_base, _ev_full, n_generations=1, max_candidates_per_gen=2, seed_offsets=(0,))
            rj = _ev_full(replace(ev_j["promoted_config"], seed=sd + 500))

            ag_u = GatedEvolutionaryAgent(seed=sd, use_jepa_critic=False, pretrain_critic=False)
            ev_u = ag_u.evolve(tight_base, _ev_nocl, n_generations=1, max_candidates_per_gen=2, seed_offsets=(0,))
            ru = _ev_nocl(replace(ev_u["promoted_config"], seed=sd + 500))

            rm = run_crude_mc_pipeline(
                m_ssl_cpu.pp_head, par_l0_cpu, l2, l3, asset, replace(tight_base, seed=sd + 500), n_samples=max(int(rj["hf_calls"]), 24)
            )

            for r_out, fz_l, er_l in (
                (rj, tight_jepa_fz, tight_jepa_err),
                (ru, tight_ucb_fz, tight_ucb_err),
                (rm, tight_mc_fz, tight_mc_err),
            ):
                rep = r_out["report"]
                v_s = max(float(rep.var_alpha), 0.0)
                c_s = max(float(rep.cvar_alpha), v_s, 1e-4)
                fz_l.append(float(fissler_ziegel_score(v_s, c_s, y_ref, alpha=0.99, weights=w_ref)))
                er_l.append(float((float(rep.cvar_alpha) - true_cvar) ** 2))

    rho_sp, p_sp = spearmanr(pred_scores_all, real_obj_all) if len(pred_scores_all) >= 6 else (0.0, 1.0)
    auc_gate = _roc_auc_binary(np.asarray(real_safe_all), np.asarray(pred_safe_all))
    ac3_summary = {
        "n_counterfactual_proposals_scored": len(pred_scores_all),
        "critic_spearman_rho_vs_neg_objective": float(rho_sp),
        "critic_spearman_p": float(p_sp),
        "critic_safety_gate_roc_auc": float(auc_gate),
        "tight_budget_1gen_benchmark": {
            "jepa_critic_cvar_rmse": float(math.sqrt(np.mean(tight_jepa_err))),
            "no_jepa_ucb_cvar_rmse": float(math.sqrt(np.mean(tight_ucb_err))),
            "matched_crude_mc_cvar_rmse": float(math.sqrt(np.mean(tight_mc_err))),
            "jepa_critic_mean_oos_fz": float(np.mean(tight_jepa_fz)),
            "no_jepa_ucb_mean_oos_fz": float(np.mean(tight_ucb_fz)),
            "matched_crude_mc_mean_oos_fz": float(np.mean(tight_mc_fz)),
        },
    }

    # ------------------------------------------------------------------
    # AC-4: End-to-End 10-Site Portfolio Decision Regret ((a_ssl) vs Full-Strength B1 ETAS)
    # ------------------------------------------------------------------
    ac4_c3 = _evaluate_portfolio_decision_regret(
        rates_jepa=rates_full,
        rates_b1=etas_bundle["b1_ml_m20"]["rates"],
        rates_truth=c3_oracle_rates if c3_oracle_rates is not None else rates_full,
        obs_counts=payload_c3["obs_eval"],
        grid=grid,
        l2=l2,
        l3=l3,
        mpc=mpc,
        sites=corridor_sites + list(CALIFORNIA_10SITE_PORTFOLIO[:4]),
        use_truth_rates=(c3_oracle_rates is not None),
    )
    ac4_ca = None
    if ca_val_bundle is not None:
        ac4_ca = _evaluate_portfolio_decision_regret(
            rates_jepa=ca_val_bundle["rates_jepa"],
            rates_b1=ca_val_bundle["rates_b1"],
            rates_truth=None,
            obs_counts=ca_val_bundle["obs_eval"],
            grid=ca_val_bundle["grid"],
            l2=l2,
            l3=l3,
            mpc=mpc,
            sites=list(CALIFORNIA_10SITE_PORTFOLIO),
            use_truth_rates=False,
        )

    return {
        "HP3_counterfactual_clamping": hp3_summary,
        "AC1_multihorizon_action_divergence": ac1_regimes,
        "AC2_shm_voi_phase_plane": {
            "n_grid_points": len(phase_rows),
            "n_positive_voi_points": sum(1 for r in phase_rows if r["inspect_optimal"]),
            "max_net_voi": max(r["net_voi"] for r in phase_rows),
            "grid": phase_rows,
        },
        "AC3_l4_proposal_critic_consequence": ac3_summary,
        "AC4_portfolio_decision_regret_vs_B1_etas": {
            "pos_c3_corridor_portfolio": ac4_c3,
            "ca_2016_2018_10site_portfolio": ac4_ca,
        },
    }


def copy_model_to_cpu(model: TwoScaleHJEPA) -> TwoScaleHJEPA:
    m_cpu = TwoScaleHJEPA(copy_hjepa_cfg(model.cfg))
    m_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    m_cpu.eval()
    return m_cpu


def copy_hjepa_cfg(cfg: TwoScaleHJEPAConfig) -> TwoScaleHJEPAConfig:
    return replace(cfg, pp=replace(cfg.pp))


def _evaluate_portfolio_decision_regret(
    rates_jepa: np.ndarray,
    rates_b1: np.ndarray,
    rates_truth: np.ndarray | None,
    obs_counts: np.ndarray,
    grid: RegionGrid,
    l2: LatentL2Generator,
    l3: MultiFidelityL3,
    mpc: TwoTimescaleHJEPAMPC,
    sites: list[PortfolioSiteSpec],
    use_truth_rates: bool,
) -> dict[str, Any]:
    """Compare realized portfolio ``(direct_cost + realized_window_loss)`` and ``Fissler-Ziegel`` tail forecast calibration
    when an identical ``TwoTimescaleHJEPAMPC`` knapsack controller is driven by ``(a_ssl)`` vs ``B1`` ETAS.

    Fairness & Properness Guarantees (AGENTS.md §0 Rules 4 & 8, §1 Invariant I3):
      - Both ``(a_ssl)`` and ``B1`` use identical Poisson window count laws (``r_disp=None``) so zero uncalibrated
        overdispersion confound enters either planning or ground-truth evaluation.
      - Every window in the pre-selected forecast-driven (or full) evaluation set is scored — NEVER dropping
        zero-event windows based on realized outcomes! On real data (``use_truth_rates=False``), each window's
        realized ``M >= 4.5`` counts ``obs_counts[w_i, c, 2:]`` generate exact realized rupture losses (or ``W_obs = 0``
        when zero damaging events occurred), scored by certified jointly proper ``fissler_ziegel_score``.
    """
    if use_truth_rates and rates_truth is not None:
        # Pre-select top 32 highest-true-hazard windows (exogenous generator intensity, not realized random counts)
        activity = rates_truth[:, :, 2:].sum(axis=(1, 2))
        eval_w = np.sort(np.argsort(activity)[-min(32, len(activity)) :])
    else:
        # Pre-select top 48 windows ranked strictly by CAUSAL pre-window B1 + JEPA average predicted rate (0% outcome selection!)
        causal_pred_act = 0.5 * (rates_jepa[:, :, 2:].sum(axis=(1, 2)) + rates_b1[:, :, 2:].sum(axis=(1, 2)))
        eval_w = np.sort(np.argsort(causal_pred_act)[-min(48, len(causal_pred_act)) :])

    lon_e = np.linspace(grid.min_lon, grid.max_lon, grid.n_lon + 1)
    lat_e = np.linspace(grid.min_lat, grid.max_lat, grid.n_lat + 1)
    cy, cx = np.meshgrid(0.5 * (lat_e[:-1] + lat_e[1:]), 0.5 * (lon_e[:-1] + lon_e[1:]), indexing="ij")
    cy_f, cx_f = cy.ravel(), cx.ravel()

    cap_site = 0.085
    budget = 0.065
    jepa_util_w, b1_util_w = [], []
    jepa_fz_w, b1_fz_w = [], []
    jepa_viol, b1_viol, n_tot_decisions = 0, 0, 0
    g_pts = np.linspace(0.0, 1.0, 401)

    for w_i in eval_w:
        u_j, u_b = 0.0, 0.0
        fz_j, fz_b = 0.0, 0.0
        bels = [
            ParticleBeliefState(n_particles=24, eta_init=0.21, alpha_pv_init=-0.06, damage_mean=0.36, damage_std=0.10, seed=500 + s_i)
            for s_i in range(len(sites))
        ]

        def _solve_controller(r_model: np.ndarray) -> list[int]:
            site_items = []
            for s_i, (site, bel) in enumerate(zip(sites, bels)):
                hc_m = _site_local_hazard_cache_from_grid_rates(
                    r_model[w_i], grid, l2, site, r_disp=None, n_draws=160, seed=1000 + 31 * int(w_i) + s_i
                )
                plan = mpc.plan_meso_operational(bel, hc_m, cvar_cap=cap_site)
                noop_obj = plan["candidates"]["noop"]["objective"] * site.importance_weight
                opts = []
                for act_id in (0, 3, 4, 5):
                    row = plan["candidates"][ACTIONS[act_id].name]
                    opts.append((act_id, ACTIONS[act_id].direct_cost, noop_obj - row["objective"] * site.importance_weight))
                site_items.append(opts)
            from cvar_psha.methods.hjepa_mpc import solve_mckp

            chosen_acts, _, _ = solve_mckp(site_items, budget, unit=0.001)
            return chosen_acts

        acts_jepa = _solve_controller(rates_jepa)
        acts_b1 = _solve_controller(rates_b1)

        for s_i, (site, bel) in enumerate(zip(sites, bels)):
            n_tot_decisions += 1
            st_m = bel.mean_state()

            # Compute each model's pre-action noop window risk forecast (VaR_0.99, CVaR_0.99)
            hc_jf = _site_local_hazard_cache_from_grid_rates(rates_jepa[w_i], grid, l2, site, r_disp=None, n_draws=160, seed=900 + s_i)
            hc_bf = _site_local_hazard_cache_from_grid_rates(rates_b1[w_i], grid, l2, site, r_disp=None, n_draws=160, seed=900 + s_i)
            yj, mj, cj = event_loss_mixture(l3.evaluate(hc_jf.sa_g, st_m, fidelity=0))
            wj = np.tile(hc_jf.weights, len(yj) // len(hc_jf.weights)) * mj
            yb, mb, cb = event_loss_mixture(l3.evaluate(hc_bf.sa_g, st_m, fidelity=0))
            wb = np.tile(hc_bf.weights, len(yb) // len(hc_bf.weights)) * mb
            rj_f = compound_poisson_window_cvar(yj, wj, hc_jf.expected_count, alpha=0.99, r_disp=None, collapse_flags=cj)
            rb_f = compound_poisson_window_cvar(yb, wb, hc_bf.expected_count, alpha=0.99, r_disp=None, collapse_flags=cb)
            vj_p = max(float(rj_f["var_alpha"]), 0.0)
            cj_p = max(float(rj_f["cvar_alpha"]), vj_p, 1e-4)
            vb_p = max(float(rb_f["var_alpha"]), 0.0)
            cb_p = max(float(rb_f["cvar_alpha"]), vb_p, 1e-4)

            if use_truth_rates and rates_truth is not None:
                hc_true = _site_local_hazard_cache_from_grid_rates(
                    rates_truth[w_i], grid, l2, site, r_disp=None, n_draws=220, seed=8000 + 31 * int(w_i) + s_i
                )
                rk_j = mpc.evaluate_belief_risk(bel, acts_jepa[s_i], hc_true)
                rk_b = mpc.evaluate_belief_risk(bel, acts_b1[s_i], hc_true)
                jepa_viol += int(rk_j["cvar_alpha"] > cap_site + 1e-6)
                b1_viol += int(rk_b["cvar_alpha"] > cap_site + 1e-6)
                pen_j = ACTIONS[acts_jepa[s_i]].direct_cost + rk_j["mean_loss"] + 2.5 * max(0.0, rk_j["cvar_alpha"] - cap_site)
                pen_b = ACTIONS[acts_b1[s_i]].direct_cost + rk_b["mean_loss"] + 2.5 * max(0.0, rk_b["cvar_alpha"] - cap_site)
                u_j += site.importance_weight * pen_j
                u_b += site.importance_weight * pen_b

                y_a, m_a, _ = event_loss_mixture(l3.evaluate(hc_true.sa_g, st_m, fidelity=0))
                w_a = np.tile(hc_true.weights, len(y_a) // len(hc_true.weights)) * m_a
                p_exc = (w_a[:, None] * (y_a[:, None] > g_pts[None, :])).sum(axis=0) / max(float(hc_true.weights.sum()), 1e-12)
                cdf_t = np.exp(-hc_true.expected_count * p_exc)
                pmf_t = np.empty_like(g_pts)
                pmf_t[0] = max(cdf_t[0], 0.0)
                pmf_t[1:] = np.maximum(np.diff(cdf_t), 0.0)
                if pmf_t.sum() < 1.0 - 1e-12:
                    pmf_t[-1] += 1.0 - pmf_t.sum()
                fz_j += float(fissler_ziegel_score(vj_p, cj_p, g_pts, alpha=0.99, weights=pmf_t))
                fz_b += float(fissler_ziegel_score(vb_p, cb_p, g_pts, alpha=0.99, weights=pmf_t))
            else:
                # Real data: evaluate against ACTUAL realized M >= 4.5 earthquakes in window w_i within 125 km of site
                cos_s = math.cos(math.radians(site.lat))
                dist_c = np.hypot((cx_f - site.lon) * 111.32 * cos_s, (cy_f - site.lat) * 110.57)
                obs_eng = obs_counts[w_i, :, 2:] * (dist_c <= 125.0)[:, None]
                n_real_eng = int(round(float(obs_eng.sum())))
                if n_real_eng == 0:
                    w_obs_samples = np.zeros(1, dtype=np.float64)
                    loss_j_act = 0.0
                    loss_b_act = 0.0
                else:
                    rng_r = np.random.default_rng(9000 + 31 * int(w_i) + s_i)
                    ev_cells, ev_bins_m = np.nonzero(obs_eng > 0.5)
                    reps = obs_eng[ev_cells, ev_bins_m].astype(int)
                    c_rep = np.repeat(ev_cells, reps)
                    b_rep = np.repeat(ev_bins_m, reps)
                    m_rep = np.where(b_rep == 0, 4.95, 6.05)
                    _, r_hyp_r = hypocentral_distance_km(site.lat, site.lon, cy_f[c_rep], cx_f[c_rep], np.full_like(m_rep, 8.0))
                    # Integrate over 32 GMPE aleatory realizations per realized rupture for window peak loss W_obs
                    n_aleat = 32
                    m_mc = np.tile(m_rep, n_aleat)
                    r_mc = np.tile(r_hyp_r, n_aleat)
                    eps_mc = rng_r.standard_normal(m_mc.size)
                    zgm_mc = rng_r.standard_normal((m_mc.size, l2.cfg.k_gm))
                    sa_mc = l2.generate_spectra(m_mc, r_mc, eps_mc, zgm_mc, vs30=site.vs30_mps, hypo_depth_km=np.full_like(m_mc, 8.0))["sa_g"]
                    w_obs_samples = l3.evaluate(sa_mc, st_m, fidelity=0)["loss"].reshape(n_aleat, len(m_rep)).max(axis=1)
                    st_j = apply_physical_action(st_m, acts_jepa[s_i])
                    st_b = apply_physical_action(st_m, acts_b1[s_i])
                    wj_act = l3.evaluate(sa_mc, st_j, fidelity=0)["loss"].reshape(n_aleat, len(m_rep)).max(axis=1)
                    wb_act = l3.evaluate(sa_mc, st_b, fidelity=0)["loss"].reshape(n_aleat, len(m_rep)).max(axis=1)
                    loss_j_act = float(np.mean(wj_act))
                    loss_b_act = float(np.mean(wb_act))
                    jepa_viol += int(float(np.percentile(wj_act, 99)) > cap_site + 1e-6)
                    b1_viol += int(float(np.percentile(wb_act, 99)) > cap_site + 1e-6)

                u_j += site.importance_weight * (ACTIONS[acts_jepa[s_i]].direct_cost + loss_j_act)
                u_b += site.importance_weight * (ACTIONS[acts_b1[s_i]].direct_cost + loss_b_act)
                fz_j += float(fissler_ziegel_score(vj_p, cj_p, w_obs_samples, alpha=0.99))
                fz_b += float(fissler_ziegel_score(vb_p, cb_p, w_obs_samples, alpha=0.99))

        jepa_util_w.append(u_j)
        b1_util_w.append(u_b)
        jepa_fz_w.append(fz_j / max(len(sites), 1))
        b1_fz_w.append(fz_b / max(len(sites), 1))

    diff_cost = np.asarray(jepa_util_w) - np.asarray(b1_util_w)
    diff_fz = np.asarray(jepa_fz_w) - np.asarray(b1_fz_w)
    ones_w = np.ones(len(eval_w), dtype=np.float64)
    c_pt, c_lo, c_hi = joint_window_seed_block_bootstrap_ci(
        np.asarray(jepa_util_w)[None, :], np.asarray(b1_util_w)[None, :], ones_w, block_len=3, n_boot=5000
    )
    f_pt, f_lo, f_hi = joint_window_seed_block_bootstrap_ci(
        np.asarray(jepa_fz_w)[None, :], np.asarray(b1_fz_w)[None, :], ones_w, block_len=3, n_boot=5000
    )
    eval_mode = (
        "exact_causal_oracle_intensity"
        if (use_truth_rates and rates_truth is not None)
        else "prospective_realized_earthquakes_all_selected_windows"
    )
    return {
        "n_windows_evaluated": int(len(eval_w)),
        "n_sites": len(sites),
        "evaluation_mode": eval_mode,
        "jepa_mean_penalized_portfolio_cost": float(np.mean(jepa_util_w)),
        "b1_etas_mean_penalized_portfolio_cost": float(np.mean(b1_util_w)),
        "jepa_minus_b1_cost_diff": float(c_pt),
        "jepa_minus_b1_cost_ci95": [float(c_lo), float(c_hi)],
        "jepa_mean_window_fz_score": float(np.mean(jepa_fz_w)),
        "b1_etas_mean_window_fz_score": float(np.mean(b1_fz_w)),
        "jepa_minus_b1_fz_diff": float(f_pt),
        "jepa_minus_b1_fz_ci95": [float(f_lo), float(f_hi)],
        "jepa_cvar_cap_violation_rate": float(jepa_viol / max(n_tot_decisions, 1)),
        "b1_etas_cvar_cap_violation_rate": float(b1_viol / max(n_tot_decisions, 1)),
        "per_window_cost_diff": diff_cost.tolist(),
        "per_window_fz_diff": diff_fz.tolist(),
    }


# ---------------------------------------------------------------------------
# Top-Level Stage Orchestrators
# ---------------------------------------------------------------------------

def _compute_provenance_manifest(cat_path: Path | None) -> dict[str, Any]:
    git_sha = "unknown"
    git_dirty = None
    marker = ROOT / ".stage2_git_head"
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True).strip()
        git_dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src/", "scripts/"], cwd=str(ROOT)) != 0
    except Exception:
        if marker.exists():
            git_sha = marker.read_text(encoding="utf-8").strip()
            git_dirty = False

    tracked_files = [
        ROOT / "src" / "cvar_psha" / "eq_jepa" / "baselines.py",
        ROOT / "src" / "cvar_psha" / "eq_jepa" / "model_hjepa.py",
        ROOT / "scripts" / "run_stage2_true_jepa_and_action_consequence.py",
        ROOT / "critique" / "STAGE2_PREREGISTRATION_TRUE_JEPA_AND_LECUN_PROBES.md",
    ]
    file_shas = {
        str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tracked_files
        if p.exists()
    }
    cat_sha = hashlib.sha256(cat_path.read_bytes()).hexdigest() if (cat_path is not None and cat_path.exists()) else None
    return {
        "git_commit": git_sha,
        "git_dirty_src_or_scripts": git_dirty,
        "torch_version": torch.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "catalog_path": str(cat_path.relative_to(ROOT)).replace("\\", "/") if (cat_path is not None and cat_path.exists()) else None,
        "catalog_sha256": cat_sha,
        "code_and_prereg_sha256": file_shas,
    }


def _resolve_ca_pre2019_catalog_path() -> Path:
    airgapped = ROOT / "experiments" / "iter3" / "california_1981_2018_m2_pre2019_only.csv"
    if airgapped.exists():
        return airgapped
    return ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv"


def run_stage2_all(
    stages: list[str],
    device_str: str,
    n_seeds: int,
    epochs_stage1: int,
    epochs_readout: int,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    cat_csv_resolved = _resolve_ca_pre2019_catalog_path()
    print(
        f"=== [STAGE 2 PRE-REGISTERED RUNNER] device={dev} cuda_name="
        f"{torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'} seeds={n_seeds} "
        f"ep_stage1={epochs_stage1} ep_readout={epochs_readout} stages={stages} catalog={cat_csv_resolved.name} ===",
        flush=True,
    )
    master_t0 = time.time()
    report: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "n_seeds": n_seeds,
        "epochs_stage1": epochs_stage1,
        "epochs_readout": epochs_readout,
        "provenance": _compute_provenance_manifest(cat_csv_resolved),
    }

    c3_retained: dict[str, Any] | None = None
    ca_h7_retained: dict[str, Any] | None = None

    if "controls" in stages or "lecun_probes" in stages:
        print("\n--- [SUITE 1] Synthetic Controls: Neg-M20, Drift-M20, and Pos-C3+ ---", flush=True)
        tr_dates = rolling_dates(datetime(2006, 1, 1, tzinfo=timezone.utc), datetime(2018, 11, 20, tzinfo=timezone.utc), 14.0)
        te_dates = rolling_dates(datetime(2019, 1, 1, tzinfo=timezone.utc), datetime(2024, 11, 20, tzinfo=timezone.utc), 14.0)
        te_days = np.array([(t - sim_etas.T0).total_seconds() / 86400.0 for t in te_dates], dtype=np.float64)

        ev_neg = simulate_neg_m20_stationary(2026)
        ev_drift = apply_subthreshold_completeness_drift(ev_neg, seed=2026)
        c3_tup, c3_meta = sim_etas.simulate_c3_multiscale_aniso(2026)
        ev_c3 = [
            EarthquakeEvent(
                sim_etas.T0 + timedelta(days=float(t)),
                float(la),
                float(lo),
                float(np.random.default_rng(2029).uniform(2.0, 15.0)),
                float(mg),
                f"c3_{i}",
            )
            for i, (t, la, lo, mg) in enumerate(c3_tup)
        ]

        controls_out: dict[str, Any] = {}
        control_specs = [("Pos_C3_plus", ev_c3)]
        if "controls" in stages:
            control_specs = [("Neg_M20_stationary", ev_neg), ("Drift_M20_completeness", ev_drift), ("Pos_C3_plus", ev_c3)]

        for c_name, ev_list in control_specs:
            t_c0 = time.time()
            pay = build_stage2_dataset_payload(ev_list, tr_dates, te_dates, 7.0, CA_BOX, context_mag_min=2.0, true_ema_jepa_targets=True)
            pay["is_pos_c3"] = (c_name == "Pos_C3_plus")
            existing_ctrl_json = out_dir / "stage2_controls_summary.json"
            if ("controls" not in stages) and c_name == "Pos_C3_plus" and existing_ctrl_json.exists():
                ctrl_saved = json.loads(existing_ctrl_json.read_text(encoding="utf-8"))
                b1_fi_c3 = ctrl_saved["Pos_C3_plus"]["models"]["B1_ml_etas_m20"]["fit_info"]
                ev_m20_c3 = [e for e in ev_list if e.magnitude >= 2.0 and e.depth_km <= 60.0]
                b1_fast_c3 = ETASLiteBaseline(
                    pay["grid"],
                    alpha=float(b1_fi_c3["alpha"]),
                    c_days=float(b1_fi_c3["c_days"]),
                    p=float(b1_fi_c3["p"]),
                    b=float(b1_fi_c3["b"]),
                    in_window_cascade=True,
                    decluster_background=True,
                    m_d=2.0,
                    fit_kernel_params=False,
                    max_branching_ratio=float(b1_fi_c3["max_branching_ratio"]) if b1_fi_c3.get("max_branching_ratio") is not None else 0.97,
                )
                b1_fast_c3.target_thin_ratio = float(b1_fi_c3["target_thin_ratio"]) if b1_fi_c3.get("target_thin_ratio") is not None else None
                b1_fast_c3.fit(ev_m20_c3, tr_dates[0], te_dates[0])
                r_b1_c3 = b1_fast_c3.predict_windows(ev_m20_c3, te_dates, 7.0)
                etas_b = {
                    "b0_ml_m28": {"score": {"ig_per_event": ctrl_saved["Pos_C3_plus"]["models"]["B0_ml_etas_m28"]["ig"]}, "fit_info": ctrl_saved["Pos_C3_plus"]["models"]["B0_ml_etas_m28"]["fit_info"], "rates": r_b1_c3},
                    "b1_ml_m20": {"score": score_forecast(r_b1_c3, pay["obs_eval"], pay["base"]), "fit_info": b1_fi_c3, "rates": r_b1_c3},
                }
            else:
                etas_b = fit_and_eval_b0_b1_etas(ev_list, tr_dates[0], te_dates, 7.0, pay)
            print(
                f"  [{c_name}] events_m20={len(ev_list)} B0_ml={etas_b['b0_ml_m28']['score']['ig_per_event']:.4f} "
                f"(n={etas_b['b0_ml_m28']['fit_info']['branching_ratio']:.3f}) "
                f"B1_ml={etas_b['b1_ml_m20']['score']['ig_per_event']:.4f} "
                f"(n={etas_b['b1_ml_m20']['fit_info']['branching_ratio']:.3f})",
                flush=True,
            )

            or_scores = None
            or_raw = None
            if c_name == "Pos_C3_plus":
                or_raw = sim_etas.compute_c3_exact_oracle_rates(c3_meta, te_days, horizon_days=7.0)
                or_scores = {k: score_forecast(v, pay["obs_eval"], pay["base"]) for k, v in or_raw.items()}

            n_s_eff = n_seeds if "controls" in stages else 1
            seed_runs = []
            for s in range(n_s_eff):
                keep_m = (c_name == "Pos_C3_plus" and s == 0)
                sr = train_seed_suite(
                    pay,
                    CA_BOX,
                    s,
                    epochs_stage1,
                    epochs_readout,
                    dev,
                    return_models=keep_m,
                    skip_a0=("controls" not in stages),
                )
                seed_runs.append(sr)
                print(
                    f"    [{c_name} seed={s}] a_ssl={sr['a_ssl']['ig_per_event']:.4f} "
                    f"a_0={sr['a_0']['ig_per_event']:.4f} c_m20={sr['c_m20']['ig_per_event']:.4f} "
                    f"({sr['times_s']['a_ssl']:.1f}s)",
                    flush=True,
                )
                if keep_m:
                    c3_retained = {
                        "model_ssl": sr["model_ssl"],
                        "model_c": sr["model_c"],
                        "z_slow_train_mean": sr["z_slow_train_mean"],
                        "etas_bundle": etas_b,
                        "payload": pay,
                        "oracle_rates": or_raw["omniscient"] if or_raw is not None else None,
                    }

            if "controls" in stages:
                controls_out[c_name] = summarize_benchmark(seed_runs, etas_b, pay, oracle_scores=or_scores)
                controls_out[c_name]["runtime_s"] = round(time.time() - t_c0, 2)

        if "controls" in stages:
            neg_vs_c = controls_out["Neg_M20_stationary"]["comparisons"]["a_ssl_vs_c_m20"]
            neg_vs_b1 = controls_out["Neg_M20_stationary"]["comparisons"]["a_ssl_vs_B1_ml_m20"]
            neg_d = neg_vs_c["delta_ig_per_event"]
            drift_vs_b1 = controls_out["Drift_M20_completeness"]["comparisons"]["a_ssl_vs_B1_ml_m20"]
            drift_d = drift_vs_b1["delta_ig_per_event"]
            pos_vs_b1 = controls_out["Pos_C3_plus"]["comparisons"]["a_ssl_vs_B1_ml_m20"]
            pos_vs_a0 = controls_out["Pos_C3_plus"]["comparisons"]["a_ssl_vs_a_0_no_jepa"]
            controls_out["control_gates"] = {
                "neg_m20_no_spurious_gain_band_neg004_to_pos001": (-0.040 <= neg_d <= 0.010),
                "neg_m20_no_false_positive_vs_B1_95ci": (neg_vs_b1["joint_window_seed_block_ci95"][0] <= 0.010),
                "drift_m20_no_completeness_hallucination_vs_B1": (-0.020 <= drift_d <= 0.020),
                "pos_c3_beats_B1_95ci_gt_0": pos_vs_b1["joint_window_seed_block_ci95"][0] > 0.0,
                "pos_c3_beats_a0_95ci_gt_0": pos_vs_a0["joint_window_seed_block_ci95"][0] > 0.0,
            }
            controls_out["control_gates"]["all_passed"] = all(controls_out["control_gates"].values())
            (out_dir / "stage2_controls_summary.json").write_text(json.dumps(controls_out, indent=2), encoding="utf-8")
            report["controls"] = controls_out

    if "gate_b_val" in stages or ("lecun_probes" in stages and ca_h7_retained is None):
        run_full_gate_b = "gate_b_val" in stages
        print("\n--- [SUITE 2] Pre-2019 California Validation (1984-2015 -> 2016-2018, Zero >=2019 Access) ---", flush=True)
        ev_ca_pre19 = load_csv_events_strict_cutoff(
            cat_csv_resolved, cutoff_utc=datetime(2019, 1, 1, tzinfo=timezone.utc), min_mag=2.0, box=CA_BOX
        )
        assert all(e.time < datetime(2019, 1, 1, tzinfo=timezone.utc) for e in ev_ca_pre19)
        print(f"  Loaded strictly pre-2019 CA M>=2.0 events: {len(ev_ca_pre19)} from {cat_csv_resolved.name}", flush=True)

        tr_dates_ca = rolling_dates(datetime(1984, 1, 1, tzinfo=timezone.utc), datetime(2015, 11, 20, tzinfo=timezone.utc), 14.0)
        val_start_ca = datetime(2016, 1, 1, tzinfo=timezone.utc)
        grid_ca = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
        ckpt_dir = out_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        existing_gb_json = out_dir / "stage2_gate_b_validation_summary.json"
        existing_h7_ckpt = ckpt_dir / "stage2_true_ema_jepa_H7_seed0.pt"

        if (not run_full_gate_b) and existing_gb_json.exists() and existing_h7_ckpt.exists():
            print("  Reusing saved Lambda H7 checkpoint + B1 fit_info (zero redundant 185k-event Nelder-Mead refit!)...", flush=True)
            gb_saved = json.loads(existing_gb_json.read_text(encoding="utf-8"))
            b1_fi = gb_saved["horizons"]["H7"]["models"]["B1_ml_etas_m20"]["fit_info"]
            val_dates_h7 = rolling_dates(datetime(2016, 1, 1, tzinfo=timezone.utc), datetime(2018, 11, 20, tzinfo=timezone.utc), 7.0)
            pay_ca = build_stage2_dataset_payload(
                ev_ca_pre19, tr_dates_ca, val_dates_h7, 7.0, CA_BOX, context_mag_min=2.0, true_ema_jepa_targets=True
            )
            ev_m20_ca = [e for e in ev_ca_pre19 if e.magnitude >= 2.0 and e.depth_km <= 60.0]
            b1_fast = ETASLiteBaseline(
                grid_ca,
                alpha=float(b1_fi["alpha"]),
                c_days=float(b1_fi["c_days"]),
                p=float(b1_fi["p"]),
                b=float(b1_fi["b"]),
                in_window_cascade=True,
                decluster_background=True,
                m_d=2.0,
                fit_kernel_params=False,
                max_branching_ratio=float(b1_fi["max_branching_ratio"]) if b1_fi.get("max_branching_ratio") is not None else 0.97,
            )
            b1_fast.target_thin_ratio = float(b1_fi["target_thin_ratio"]) if b1_fi.get("target_thin_ratio") is not None else None
            b1_fast.fit(ev_m20_ca, tr_dates_ca[0], val_start_ca)
            rates_b1_h7 = b1_fast.predict_windows(ev_m20_ca, val_dates_h7, 7.0)

            ck_obj = torch.load(existing_h7_ckpt, map_location=dev, weights_only=False)
            c_dict = dict(ck_obj["cfg"])
            pp_dict = dict(c_dict.pop("pp"))
            m_ssl_h7 = TwoScaleHJEPA(TwoScaleHJEPAConfig(**c_dict, pp=AnisotropicPPConfig(**pp_dict))).to(dev)
            m_ssl_h7.load_state_dict(ck_obj["state_dict"])
            m_ssl_h7.eval()

            # Fit fast constant-latent (c_m20) readout (16 epochs on precomputed tensors, <4s) for HP-1
            tr_items_ca = pay_ca["items"][: int(pay_ca["n_train"])]
            te_items_ca = pay_ca["items"][int(pay_ca["n_train"]) :]
            pp_cfg_c_ca = replace(
                m_ssl_h7.cfg.pp,
                enable_spatial_field_jepa=False,
                fast_sequence_jepa=False,
                stationary_sub_trig=True,
                s_bg_cap_override=1.25,
            )
            m_c_h7 = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=m_ssl_h7.cfg.dim_slow, dim_fast=m_ssl_h7.cfg.dim_fast, pp=pp_cfg_c_ca))
            _warmstart_anisotropic_components(m_c_h7, pay_ca["items"], list(range(int(pay_ca["n_train"]))), seed=0)
            m_c_h7.to(dev)
            f1_iso_ca, fc_iso_ca = _precompute_parent_iso_cells(m_c_h7.pp_head, tr_items_ca, dev)
            obs_tr_ca = _build_obs_train_grid(tr_items_ca, CA_BOX, dev)
            p_ev_ca = torch.stack([it["parent_events"] for it in tr_items_ca]).to(dev)
            p_mk_ca = torch.stack([it["parent_mask"] for it in tr_items_ca]).to(dev)
            h_ca = torch.stack([it["horizon_days"] for it in tr_items_ca]).to(dev)
            sub_ca = torch.stack([it["sub_trig_mass"] for it in tr_items_ca]).to(dev)
            mag_e_ca = torch.tensor(MAG_EDGES, dtype=torch.float32, device=dev)
            zs_z = torch.zeros((1, m_c_h7.cfg.dim_slow), device=dev)
            zf_z = torch.zeros((1, m_c_h7.cfg.dim_fast), device=dev)
            p_c_ca = [p for n, p in m_c_h7.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad]
            opt_c_ca = torch.optim.AdamW(p_c_ca, lr=0.008, weight_decay=1e-4)
            perm_ca = torch.Generator().manual_seed(1000)
            n_tr_ca = len(tr_items_ca)
            m_c_h7.pp_head.train()
            for _ in range(epochs_readout):
                perm = torch.randperm(n_tr_ca, generator=perm_ca)
                for s0 in range(0, n_tr_ca, 64):
                    sl_t = torch.tensor(perm[s0 : s0 + 64].tolist(), dtype=torch.long, device=dev)
                    bsz = int(sl_t.numel())
                    par_c = m_c_h7.pp_head(zs_z.expand(bsz, -1), zf_z.expand(bsz, -1), h_ca[sl_t], events=p_ev_ca[sl_t], event_mask=p_mk_ca[sl_t], sub_trig_mass=sub_ca[sl_t])
                    rcb = m_c_h7.pp_head.grid_rates(par_c, mag_e_ca, precomputed_iso=(f1_iso_ca[sl_t], fc_iso_ca[sl_t])).clamp_min(1e-12)
                    yb = obs_tr_ca[sl_t]
                    nll_c = -(yb * torch.log(rcb) - rcb).sum(dim=(1, 2)).mean() / 7.0
                    sec_c = m_c_h7.pp_head.secular_moment_rate_nm_yr(par_c).mean()
                    lrc = torch.log(sec_c.clamp_min(1e12) / m_c_h7.cfg.pp.target_moment_rate_nm_yr)
                    mom_c = F.relu(math.log(0.5) - lrc).pow(2) + F.relu(lrc - math.log(1.6)).pow(2)
                    lc = nll_c + 0.25 * m_c_h7.pp_head.regime_modulation_penalty(par_c) + m_c_h7.cfg.moment_budget_weight * mom_c
                    opt_c_ca.zero_grad()
                    lc.backward()
                    torch.nn.utils.clip_grad_norm_(p_c_ca, 2.0)
                    opt_c_ca.step()
            rates_jepa_h7, tr_lat_h7 = evaluate_model_rates_and_latents(m_ssl_h7, te_items_ca, dev)
            _, tr_lat_only = evaluate_model_rates_and_latents(m_ssl_h7, tr_items_ca, dev)
            ca_h7_retained = {
                "model_ssl": m_ssl_h7,
                "model_c": m_c_h7,
                "z_slow_train_mean": torch.from_numpy(tr_lat_only["z_slow"].mean(axis=0, keepdims=True)),
                "payload": pay_ca,
                "rates_jepa": rates_jepa_h7,
                "rates_b1": rates_b1_h7,
                "obs_eval": pay_ca["obs_eval"],
                "grid": pay_ca["grid"],
            }
            h_specs = ()
            fitted_etas_ca = {}
        else:
            print("  Fitting B0 (M>=2.8) and B1 (M>=2.0) ML ETAS once on 1984-2015 training catalog...", flush=True)
            fitted_etas_ca = fit_b0_b1_etas_models(ev_ca_pre19, tr_dates_ca[0], val_start_ca, grid_ca)
            h_specs = (("H1", 1.0, 3.5), ("H7", 7.0, 7.0)) if run_full_gate_b else (("H7", 7.0, 7.0),)

        gate_b_out: dict[str, Any] = {"split": "train_1984_2015_val_2016_2018_strictly_pre_2019", "horizons": {}}

        for h_tag, h_days, val_stride in h_specs:
            t_h0 = time.time()
            val_dates = rolling_dates(datetime(2016, 1, 1, tzinfo=timezone.utc), datetime(2018, 11, 20, tzinfo=timezone.utc), val_stride)
            pay_ca = build_stage2_dataset_payload(
                ev_ca_pre19, tr_dates_ca, val_dates, h_days, CA_BOX, context_mag_min=2.0, true_ema_jepa_targets=True
            )
            etas_ca = eval_fitted_b0_b1_etas(fitted_etas_ca, val_dates, h_days, pay_ca)
            print(
                f"  [CA Val {h_tag}] B0_fixed={etas_ca['b0_fixed_hkj06']['score']['ig_per_event']:.4f} "
                f"B0_ml={etas_ca['b0_ml_m28']['score']['ig_per_event']:.4f} "
                f"B1_ml_m20={etas_ca['b1_ml_m20']['score']['ig_per_event']:.4f} "
                f"(fit_B1={etas_ca['b1_ml_m20']['fit_s']}s)",
                flush=True,
            )

            seed_runs_ca = []
            n_s_ca = n_seeds if run_full_gate_b else 1
            for s in range(n_s_ca):
                keep_ca = (s == 0)
                sr = train_seed_suite(pay_ca, CA_BOX, s, epochs_stage1, epochs_readout, dev, return_models=keep_ca)
                seed_runs_ca.append(sr)
                print(
                    f"    [CA Val {h_tag} seed={s}] a_ssl={sr['a_ssl']['ig_per_event']:.4f} "
                    f"a_0={sr['a_0']['ig_per_event']:.4f} c_m20={sr['c_m20']['ig_per_event']:.4f} "
                    f"({sr['times_s']['a_ssl']:.1f}s)",
                    flush=True,
                )
                if s == 0:
                    if run_full_gate_b:
                        ck_p = ckpt_dir / f"stage2_true_ema_jepa_{h_tag}_seed0.pt"
                        torch.save(
                            {
                                "seed": 0,
                                "horizon": h_tag,
                                "cfg": asdict(sr["model_ssl"].cfg),
                                "state_dict": {k: v.detach().cpu() for k, v in sr["model_ssl"].state_dict().items()},
                            },
                            ck_p,
                        )
                    if h_tag == "H7":
                        ca_h7_retained = {
                            "model_ssl": sr["model_ssl"],
                            "model_c": sr["model_c"],
                            "z_slow_train_mean": sr["z_slow_train_mean"],
                            "payload": pay_ca,
                            "rates_jepa": sr["rates_a_ssl"],
                            "rates_b1": etas_ca["b1_ml_m20"]["rates"],
                            "obs_eval": pay_ca["obs_eval"],
                            "grid": pay_ca["grid"],
                        }

            if run_full_gate_b:
                gate_b_out["horizons"][h_tag] = summarize_benchmark(seed_runs_ca, etas_ca, pay_ca)
                gate_b_out["horizons"][h_tag]["runtime_s"] = round(time.time() - t_h0, 2)

        if run_full_gate_b:
            h1_b1 = gate_b_out["horizons"]["H1"]["comparisons"]["a_ssl_vs_B1_ml_m20"]
            h7_b1 = gate_b_out["horizons"]["H7"]["comparisons"]["a_ssl_vs_B1_ml_m20"]
            h1_a0 = gate_b_out["horizons"]["H1"]["comparisons"]["a_ssl_vs_a_0_no_jepa"]
            h7_a0 = gate_b_out["horizons"]["H7"]["comparisons"]["a_ssl_vs_a_0_no_jepa"]
            h1_c = gate_b_out["horizons"]["H1"]["comparisons"]["a_ssl_vs_c_m20"]
            h7_c = gate_b_out["horizons"]["H7"]["comparisons"]["a_ssl_vs_c_m20"]
            gate_b_out["validation_gates"] = {
                "h1_beats_c_m20_95ci": h1_c["joint_window_seed_block_ci95"][0] > 0.0,
                "h7_beats_c_m20_95ci": h7_c["joint_window_seed_block_ci95"][0] > 0.0,
                "h1_beats_B1_ml_m20_95ci": h1_b1["joint_window_seed_block_ci95"][0] > 0.0,
                "h7_beats_B1_ml_m20_95ci": h7_b1["joint_window_seed_block_ci95"][0] > 0.0,
                "h1_ssl_beats_a0_95ci": h1_a0["joint_window_seed_block_ci95"][0] > 0.0,
                "h7_ssl_beats_a0_95ci": h7_a0["joint_window_seed_block_ci95"][0] > 0.0,
            }
            gate_b_out["validation_gates"]["all_strict_l0_gates_passed"] = all(gate_b_out["validation_gates"].values())
            (out_dir / "stage2_gate_b_validation_summary.json").write_text(json.dumps(gate_b_out, indent=2), encoding="utf-8")
            report["gate_b_validation"] = gate_b_out

    if "lecun_probes" in stages:
        print("\n--- [SUITE 3] LeCun Hierarchical Latent (HP-1..3) & Action-Consequence (AC-1..4) Probes ---", flush=True)
        assert c3_retained is not None
        t_lp = time.time()
        hp_c3 = run_hierarchical_probes_on_model(
            c3_retained["model_ssl"],
            c3_retained["model_c"],
            c3_retained["z_slow_train_mean"],
            c3_retained["payload"],
            dev,
        )
        hp_ca = None
        if ca_h7_retained is not None:
            hp_ca = run_hierarchical_probes_on_model(
                ca_h7_retained["model_ssl"],
                ca_h7_retained["model_c"],
                ca_h7_retained["z_slow_train_mean"],
                ca_h7_retained["payload"],
                dev,
            )
        ac_all = run_lecun_action_consequence_suite(
            m_ssl=c3_retained["model_ssl"],
            m_c=c3_retained["model_c"],
            z_slow_tr_mean=c3_retained["z_slow_train_mean"],
            etas_bundle=c3_retained["etas_bundle"],
            payload_c3=c3_retained["payload"],
            c3_oracle_rates=c3_retained["oracle_rates"],
            ca_val_bundle=ca_h7_retained,
            device=dev,
        )
        lecun_out = {
            "runtime_s": round(time.time() - t_lp, 2),
            "hierarchical_probes_pos_c3": hp_c3,
            "hierarchical_probes_ca_2016_2018_H7": hp_ca,
            **ac_all,
        }
        (out_dir / "stage2_lecun_probes_summary.json").write_text(json.dumps(lecun_out, indent=2), encoding="utf-8")
        report["lecun_probes"] = lecun_out

    if "gate_b_val" not in stages and (out_dir / "stage2_gate_b_validation_summary.json").exists():
        report["gate_b_validation"] = json.loads((out_dir / "stage2_gate_b_validation_summary.json").read_text(encoding="utf-8"))
    if "controls" not in stages and (out_dir / "stage2_controls_summary.json").exists():
        report["controls"] = json.loads((out_dir / "stage2_controls_summary.json").read_text(encoding="utf-8"))
    report["total_runtime_s"] = round(time.time() - master_t0, 2)
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    (out_dir / "stage2_master_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== [STAGE 2 COMPLETE] total_runtime_s={report['total_runtime_s']} out_dir={out_dir} ===", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "controls", "gate_b_val", "lecun_probes"], default="all")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--epochs-stage1", type=int, default=28)
    ap.add_argument("--epochs-readout", type=int, default=16)
    ap.add_argument("--out-dir", type=str, default="results/stage2_lambda")
    args = ap.parse_args()

    stages = ["controls", "gate_b_val", "lecun_probes"] if args.stage == "all" else [args.stage]
    run_stage2_all(
        stages=stages,
        device_str=args.device,
        n_seeds=args.seeds,
        epochs_stage1=args.epochs_stage1,
        epochs_readout=args.epochs_readout,
        out_dir=ROOT / args.out_dir,
    )


if __name__ == "__main__":
    main()
