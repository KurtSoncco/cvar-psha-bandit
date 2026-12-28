"""Stage 3 Exploratory & Rolling-Origin From-Scratch Benchmark Runner (PR #5 & AGENTS.md §0 Reconciled).

Governance & Research-Integrity Compliance (AGENTS.md §0 Rules 1-10, H9_REVIEW.md, PLAN_GATE_C_AMENDMENT.md):
  1. Honest Exploratory Labelling (Rules 1, 2, 9):
     When ``git push`` is held (no co-author-signed remote pre-registration commit), every output and
     summary record is explicitly labelled ``exploratory`` / ``rolling_origin_cv`` /
     ``exploratory_look2_from_scratch_disambiguation`` (zero unpushed ``locked`` or ``pre-registered`` claims).
  2. Symmetric Full-Strength B1_ml & Exact Float64 Nesting (Rule 4, PLAN_GATE_C_AMENDMENT.md §1, §3, §6):
     - Multi-stage Powell -> uncapped L-BFGS-B ML-fitted ``B1_ml`` (``m_d = 2.0``) with empirical ``[2.0, 2.8)``
       moments, symmetric causal rolling completeness calibration (``causal_rolling_thin_days = 365.0``),
       and ``1,024``-parent cap binding diagnostics on M6+/M7+ sequences (§2.4).
     - ``B1NestedAnisotropicHead`` starts identically as ``B1_ml`` (``max |(c_m20) - B1_ml| < 1e-12`` in float64)
       with bounded two-sided zero-initialized multipliers and ReLU/moment-floor inflation disabled.
  3. Disjoint-Block Causal Temporal JEPA (0.0% Overlap, Horizon-Independent Stage-1 Reuse):
     - Single-block encoders over disjoint past blocks (Macro 12x60d, Meso 13x28d, Fast 6x7d) predicting
       stop-gradient EMA target embeddings of strictly post-t0 ``[t0, t0 + Delta_l)`` blocks (0.0% pre-t0 overlap,
       strictly masked at ``t0 + Delta_l <= cutoff_utc``), shared across ``H = 1 d`` and ``H = 7 d`` readouts.
  4. Non-Cherry-Picked Folds & Full Score Retention (Rules 2, 3, 7, 8):
     - Synthetic controls (``Neg-M20``, ``Drift-M20``, ``Pos-C3+``) tested against PLAN_GATE_C_AMENDMENT.md §4 rules verbatim.
     - All 6 contiguous, non-overlapping 3-year expanding-window California folds across ``1998-2015`` pooled,
       plus ``1984-2015 -> 2016-2018`` dev gate (and optional ``--suite gatec_look2_exploratory``).
     - ``HP-2a`` retains standard test-mean-centered ``R^2`` alongside causal train-mean-centered ``R^2_OOS``
       and within-fold ``Spearman rho`` (Rule 8).
     - ``AC-4`` evaluates continuous parent-epicenter ``(a_ssl)`` vs continuous parent-epicenter ``B1_ml``
       against exact catalog ``(lat, lon, depth, mag)`` of realized ``M >= 4.5`` earthquakes (never 55 km centroids).
     - Local CPU ``l2l5_cpu`` suite executes feasible-cap ``AC-1``, quadrature-martingale ``AC-2``,
       real-MFIS-pretrained single-evaluator 2x2 ``TailJEPA x CriticJEPA`` ``AC-3`` at ``N in {256, 384}``,
       and zero-shot 752-row real-spectrum IDA transfer onto ``l3_real_ground_truth.csv``.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p_add in (ROOT / "src", ROOT / "scripts", ROOT / "audit" / "experiments"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

import sim_etas  # type: ignore[import-not-found]
from run_stage2_true_jepa_and_action_consequence import (
    CA_BOX,
    MAG_EDGES,
    _roc_auc_binary,
    apply_subthreshold_completeness_drift,
    joint_window_seed_block_bootstrap_ci,
    load_csv_events_strict_cutoff,
    obs_grid_and_event_bins,
    pois_ll,
    rhoades_per_earthquake_w_test,
    rolling_dates,
    score_forecast,
    simulate_neg_m20_stationary,
)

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
from cvar_psha.eq_jepa.l2_generator import (
    LatentL2Generator,
    ergodic_crustal_gmm,
    hypocentral_distance_km,
)
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    B1NestedAnisotropicHead,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    latent_collapse_diagnostics,
)
from cvar_psha.methods.evolutionary_agent import (
    DiagnosticInspector,
    GatedEvolutionaryAgent,
    LatentArchiveCriticJEPA,
    StructuralStrategyProposer,
)
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
    compound_poisson_window_cvar,
    event_loss_mixture,
    solve_mckp,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    get_pretrained_cross_layer_tail_jepa,
    run_crude_mc_pipeline,
    run_disagg_is_pipeline,
    run_hjepa_mfis_pipeline,
)

ITALY_BOX = dict(min_lat=36.0, max_lat=47.0, min_lon=6.0, max_lon=19.0)

# Deterministic pre-1984 USGS Quaternary fault-corridor infrastructure portfolio (zero post-1984 outcome selection)
FAULT_CORRIDOR_PORTFOLIO: tuple[PortfolioSiteSpec, ...] = (
    PortfolioSiteSpec("Parkfield_Cholame_SAF", 35.895, -120.433, 270.0, 1.3),
    PortfolioSiteSpec("Anza_Salton_SJF", 33.555, -116.575, 255.0, 1.4),
    PortfolioSiteSpec("Owens_Searles_ECSZ", 36.050, -117.750, 265.0, 1.2),
    PortfolioSiteSpec("Imperial_ElCentro_IF", 32.792, -115.563, 220.0, 1.4),
    PortfolioSiteSpec("Mendocino_Cape_MTJ", 40.440, -124.395, 285.0, 1.2),
)

CONTIGUOUS_CA_3YR_FOLDS: tuple[tuple[str, int, int], ...] = (
    ("fold_1998_2000", 1998, 2001),
    ("fold_2001_2003", 2001, 2004),
    ("fold_2004_2006", 2004, 2007),
    ("fold_2007_2009", 2007, 2010),
    ("fold_2010_2012", 2010, 2013),
    ("fold_2013_2015", 2013, 2016),
)


def compute_stage3_provenance() -> dict[str, Any]:
    git_sha = "unknown"
    git_dirty = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
        git_dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src/", "scripts/"], cwd=str(ROOT)) != 0
    except Exception:
        pass
    tracked = [
        ROOT / "src" / "cvar_psha" / "eq_jepa" / "baselines.py",
        ROOT / "src" / "cvar_psha" / "eq_jepa" / "model_hjepa.py",
        ROOT / "src" / "cvar_psha" / "methods" / "hjepa_mpc.py",
        ROOT / "src" / "cvar_psha" / "methods" / "evolutionary_agent.py",
        ROOT / "scripts" / "run_stage3_from_scratch_benchmark.py",
        ROOT / "astra.yaml",
    ]
    shas = {
        str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tracked
        if p.exists()
    }
    return {
        "governance_status": "exploratory_push_held_zero_new_data",
        "git_commit": git_sha,
        "git_dirty_src_or_scripts": git_dirty,
        "torch_version": torch.__version__,
        "file_sha256": shas,
        "protocol_disclosures": {
            "stage2_2016_2018_weight_leakage": False,
            "ng_gc1_74296e2_target_spillover_days": "12-13d (2024-03-24 + 28d -> 2024-04-21; eliminated here via hard cutoff_utc)",
            "l2_spectra_npz_training_records_used": 0,
            "gatec_look_number_if_run": "Exploratory Look #2 (from-scratch disambiguation, not 1st-look blind confirmation)",
        },
    }


def load_merged_prospective_ca_strict_cutoff(
    cutoff_utc: datetime,
    min_mag: float = 2.0,
    ca_catalog_path: Path | None = None,
    ca_blind_path: Path | None = None,
) -> list[EarthquakeEvent]:
    """Merge 1981-2024 and 2021-2026 CA catalogs deduplicated by EventID strictly ``< cutoff_utc``."""
    p1 = (ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv") if ca_catalog_path is None else ca_catalog_path
    p2 = (ROOT / "experiments" / "blind_2026" / "california_2021_2026_m18_prospective_blind.csv") if ca_blind_path is None else ca_blind_path
    ev1 = load_csv_events_strict_cutoff(p1, cutoff_utc=cutoff_utc, min_mag=min_mag, box=CA_BOX)
    ev2 = load_csv_events_strict_cutoff(p2, cutoff_utc=cutoff_utc, min_mag=min_mag, box=CA_BOX) if p2.exists() else []
    by_id: dict[str, EarthquakeEvent] = {}
    for e in ev1:
        key = e.event_id if e.event_id else f"{e.time.isoformat()}_{e.latitude:.4f}_{e.longitude:.4f}"
        by_id[key] = e
    for e in ev2:
        key = e.event_id if e.event_id else f"{e.time.isoformat()}_{e.latitude:.4f}_{e.longitude:.4f}"
        if key not in by_id:
            by_id[key] = e
    merged = sorted(by_id.values(), key=lambda x: x.time)
    assert all(e.time < cutoff_utc for e in merged)
    return merged


# ---------------------------------------------------------------------------
# Horizon-Independent Stage-1 Disjoint-Block SSL & B1-Nested Readout Training
# ---------------------------------------------------------------------------

def build_split_ssl_and_b1_bundle(
    events_all: list[EarthquakeEvent],
    train_dates: list[datetime],
    eval_dates_by_h: dict[str, tuple[float, list[datetime]]],
    box: dict[str, float],
    causal_rolling_thin_days: float = 365.0,
    max_active_parents: int = 1024,
    eval_cutoff_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fit ``B0_fixed``, ``B0_ml``, and completeness-symmetric ``B1_ml`` once per split, and cache
    horizon-independent Disjoint-Block SSL tensors + exact ``float64`` B1 parent decompositions.
    """
    train_start = train_dates[0]
    train_end = min(v[1][0] for v in eval_dates_by_h.values())
    assert all(t < train_end for t in train_dates), "Training issue times must be strictly < eval start!"

    grid = RegionGrid(**box, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    ev_m28 = [e for e in events_all if e.magnitude >= 2.8 and e.depth_km <= 60.0]
    ev_m20 = [e for e in events_all if e.magnitude >= 2.0 and e.depth_km <= 60.0]

    t0_fit = time.time()
    b0_fixed = ETASLiteBaseline(grid, in_window_cascade=True, decluster_background=True, m_d=2.8, fit_kernel_params=False)
    b0_fixed.fit(ev_m28, train_start, train_end)

    b0_ml = ETASLiteBaseline(
        grid, in_window_cascade=True, decluster_background=True, m_d=2.8, fit_kernel_params=True, max_branching_ratio=0.985
    )
    info_b0 = b0_ml.fit(ev_m28, train_start, train_end)
    t_b0 = time.time() - t0_fit

    t1_fit = time.time()
    b1_ml = ETASLiteBaseline(
        grid,
        in_window_cascade=True,
        decluster_background=True,
        m_d=2.0,
        fit_kernel_params=True,
        max_branching_ratio=0.985,
        causal_rolling_thin_days=causal_rolling_thin_days,
    )
    info_b1 = b1_ml.fit(ev_m20, train_start, train_end)
    t_b1 = time.time() - t1_fit

    # Build horizon-independent Disjoint-Block Causal Temporal JEPA tensors ONCE across unique timestamps
    ev_tr_only = [e for e in ev_m20 if e.time < train_end]
    ds_train = MultiScaleCatalogDataset(
        ev_tr_only,
        train_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        causal_rolling_thin_days=causal_rolling_thin_days,
        train_end_time=train_end,
        **box,
    )
    ssl_train_tensors = ds_train.build_disjoint_ssl_tensors()

    # Strictly post-t0 60d macro declustered background probe target for HP-2a (never used in Stage-1 or Stage-2 training!)
    post60_tr = np.array(
        [
            float(ds_train._extract_disjoint_block("macro", float(ds_train.issue_days[i]), float(ds_train.issue_days[i]) + 60.0)[:, 0].mean())
            if (float(ds_train.issue_days[i]) + 60.0 <= float(ds_train.train_end_days) + 1e-9)
            else np.nan
            for i in range(len(train_dates))
        ],
        dtype=np.float64,
    )

    ev_tr_28 = [e for e in ev_m28 if train_start <= e.time < train_end]
    horizons_data: dict[str, dict[str, Any]] = {}
    for h_tag, (h_days, eval_dates) in eval_dates_by_h.items():
        ds_eval = MultiScaleCatalogDataset(
            ev_m20,
            eval_dates,
            horizons_days=h_days,
            mag_min=2.8,
            context_mag_min=2.0,
            ssl_block_geometry="disjoint_block_stack",
            causal_rolling_thin_days=causal_rolling_thin_days,
            train_end_time=train_end,
            **box,
        )
        ssl_eval_tensors = ds_eval.build_disjoint_ssl_tensors()
        # Probe targets on eval split (masking windows whose [t0, t0 + Delta) exceeds eval_cutoff_utc so hard-cutoff truncation never injects end-of-fold zeros!)
        ds_probe_eval = MultiScaleCatalogDataset(
            ev_m20,
            eval_dates,
            horizons_days=h_days,
            mag_min=2.8,
            context_mag_min=2.0,
            ssl_block_geometry="disjoint_block_stack",
            causal_rolling_thin_days=causal_rolling_thin_days,
            train_end_time=eval_cutoff_utc,
            **box,
        )
        probe_end_days = ds_probe_eval.train_end_days
        post60_te = np.array(
            [
                float(ds_probe_eval._extract_disjoint_block("macro", float(ds_probe_eval.issue_days[i]), float(ds_probe_eval.issue_days[i]) + 60.0)[:, 0].mean())
                if (probe_end_days is None or (float(ds_probe_eval.issue_days[i]) + 60.0 <= float(probe_end_days) + 1e-9))
                else np.nan
                for i in range(len(eval_dates))
            ],
            dtype=np.float64,
        )
        post_fast_quad_te = np.stack(
            [
                ds_probe_eval._extract_disjoint_block("fast", float(ds_probe_eval.issue_days[i]), float(ds_probe_eval.issue_days[i]) + 7.0)[:, 2:4]
                if (probe_end_days is None or (float(ds_probe_eval.issue_days[i]) + 7.0 <= float(probe_end_days) + 1e-9))
                else np.zeros((grid.n_cells, 2), dtype=np.float32)
                for i in range(len(eval_dates))
            ],
            axis=0,
        )
        post_fast_quad_tr = np.stack(
            [
                ds_train._extract_disjoint_block("fast", float(ds_train.issue_days[i]), float(ds_train.issue_days[i]) + 7.0)[:, 2:4]
                if (float(ds_train.issue_days[i]) + 7.0 <= float(ds_train.train_end_days) + 1e-9)
                else np.zeros((grid.n_cells, 2), dtype=np.float32)
                for i in range(len(train_dates))
            ],
            axis=0,
        )

        obs_tr, _ = obs_grid_and_event_bins(ev_tr_28, grid, train_dates, h_days)
        obs_eval, ev_bins = obs_grid_and_event_bins(ev_m28, grid, eval_dates, h_days)
        base_eval = HistoricalRateBaseline(grid, 0.1).fit_predict(
            ev_tr_28, h_days, issue_time=train_end, history_start=train_start
        )

        decomp_tr = b1_ml.export_window_parent_decomposition(
            ev_tr_only, train_dates, h_days, max_active_parents=max_active_parents
        )
        decomp_te = b1_ml.export_window_parent_decomposition(
            ev_m20, eval_dates, h_days, max_active_parents=max_active_parents
        )
        assert decomp_tr["cap_diagnostics"]["max_abs_reconstruction_err_64"] < 1e-12
        assert decomp_te["cap_diagnostics"]["max_abs_reconstruction_err_64"] < 1e-12

        try:
            rates_b0_fix = b0_fixed.predict_windows(ev_m28, eval_dates, h_days)
            b0_fix_entry: dict[str, Any] = {
                "status": "subcritical_ok",
                "score": score_forecast(rates_b0_fix, obs_eval, base_eval),
                "fit_info": b0_fixed.fit_info,
                "rates": rates_b0_fix,
            }
        except ValueError as exc:
            # Known supercritical branching ratio n >= 1.0 under fixed SoCal HKJ06 constants on CSEP Italy
            b0_fix_entry = {
                "status": "supercritical_no_verdict",
                "error": str(exc),
                "score": None,
                "fit_info": b0_fixed.fit_info,
                "rates": None,
            }
        rates_b0_ml = b0_ml.predict_windows(ev_m28, eval_dates, h_days)
        rates_b1_ml = decomp_te["rates_b1_64"]

        # Extract exact continuous realized M >= 4.5 earthquakes per eval window (never 55 km cell centroids!)
        ev_m45 = [e for e in ev_m28 if e.magnitude >= 4.5 and e.depth_km <= 60.0]
        t_m45 = np.array([e.time.timestamp() for e in ev_m45], dtype=np.float64)
        realized_m45_by_win: list[list[EarthquakeEvent]] = []
        for tw in eval_dates:
            a = int(np.searchsorted(t_m45, tw.timestamp(), side="left"))
            b = int(np.searchsorted(t_m45, (tw + timedelta(days=h_days)).timestamp(), side="left"))
            realized_m45_by_win.append(ev_m45[a:b])

        horizons_data[h_tag] = {
            "horizon_days": h_days,
            "eval_dates": eval_dates,
            "ssl_eval_tensors": ssl_eval_tensors,
            "obs_train": obs_tr,
            "obs_eval": obs_eval,
            "event_bins": ev_bins,
            "base": base_eval,
            "decomp_train": decomp_tr,
            "decomp_eval": decomp_te,
            "realized_m45_by_window": realized_m45_by_win,
            "probe_post60_te": post60_te,
            "probe_post7_quad_tr": post_fast_quad_tr,
            "probe_post7_quad_te": post_fast_quad_te,
            "etas_eval": {
                "b0_fixed_hkj06": b0_fix_entry,
                "b0_ml_m28": {"score": score_forecast(rates_b0_ml, obs_eval, base_eval), "fit_info": info_b0, "rates": rates_b0_ml, "fit_s": round(t_b0, 2)},
                "b1_ml_m20": {"score": score_forecast(rates_b1_ml, obs_eval, base_eval), "fit_info": info_b1, "rates": rates_b1_ml, "fit_s": round(t_b1, 2)},
                "b1_model": b1_ml,
            },
        }

    return {
        "grid": grid,
        "box": box,
        "train_dates": train_dates,
        "train_end": train_end,
        "ssl_train_tensors": ssl_train_tensors,
        "probe_post60_tr": post60_tr,
        "b1_model": b1_ml,
        "info_b0": info_b0,
        "info_b1": info_b1,
        "horizons": horizons_data,
    }


def _slice_tensor_dict(td: dict[str, torch.Tensor], idx: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v[idx].to(device, non_blocking=True) for k, v in td.items()}


def _make_disjoint_hjepa_model(box: dict[str, float]) -> TwoScaleHJEPA:
    pp_cfg = AnisotropicPPConfig(
        dim_slow=32,
        dim_fast=64,
        n_components=16,
        min_lat=box["min_lat"],
        max_lat=box["max_lat"],
        min_lon=box["min_lon"],
        max_lon=box["max_lon"],
        tectonic_floor_additive=False,
        enable_spatial_field_jepa=True,
        fast_sequence_jepa=True,
        cell_jepa_dim=6,
        seq_jepa_dim=6,
    )
    cfg = TwoScaleHJEPAConfig(
        dim_slow=32,
        dim_fast=64,
        moment_budget_weight=0.0,
        true_ema_jepa_targets=True,
        ema_force_active_schedule=True,
        ssl_block_geometry="disjoint_block_stack",
        use_b1_nested_head=True,
        disjoint_macro_dim=12,
        disjoint_fast_dim=6,
        pp=pp_cfg,
    )
    return TwoScaleHJEPA(cfg)


@torch.no_grad()
def _encode_all_disjoint(
    model: TwoScaleHJEPA,
    ssl_tensors: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    n = int(ssl_tensors["disjoint_macro_past"].shape[0])
    zm_l, zc_l, zf_l = [], [], []
    for s0 in range(0, n, batch_size):
        idx = torch.arange(s0, min(n, s0 + batch_size), dtype=torch.long)
        b = _slice_tensor_dict(ssl_tensors, idx, device)
        zm, zc, zf, _ = model.encode_disjoint_scales(b)
        zm_l.append(zm)
        zc_l.append(zc)
        zf_l.append(zf)
    return torch.cat(zm_l, dim=0), torch.cat(zc_l, dim=0), torch.cat(zf_l, dim=0)


@torch.no_grad()
def evaluate_b1_nested_rates(
    head: B1NestedAnisotropicHead,
    z_mac: torch.Tensor,
    z_cel: torch.Tensor,
    z_fas: torch.Tensor,
    dev_decomp: dict[str, Any],
    constant_latent: bool = False,
    clamp_mode: str = "none",
    batch_size: int = 64,
) -> np.ndarray:
    head.eval()
    n = int(z_mac.shape[0])
    out = []
    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        w_idx = torch.arange(s0, s1, dtype=torch.long, device=z_mac.device)
        r64, _ = head.forward_rates_64(
            z_mac[s0:s1],
            z_cel[s0:s1],
            z_fas[s0:s1],
            dev_decomp,
            w_idx,
            constant_latent=constant_latent,
            clamp_mode=clamp_mode,
        )
        out.append(r64.detach().cpu().numpy())
    return np.concatenate(out, axis=0)


def train_seed_shared_ssl_and_readouts(
    bundle: dict[str, Any],
    seed: int,
    epochs_stage1: int,
    epochs_readout: int,
    device: torch.device,
    readout_mode: str = "frozen_linear_residual",
    lr_ssl: float = 3e-3,
    lr_readout: float = 6e-3,
    batch_size: int = 32,
    skip_a0: bool = False,
    return_artifacts: bool = False,
) -> dict[str, Any]:
    """Train Stage-1 Disjoint-Block SSL ONCE per ``(split, seed)`` and fit ``H1``/``H7`` B1-nested readouts."""
    t0_ssl = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    box = bundle["box"]
    ssl_tr = bundle["ssl_train_tensors"]
    n_tr = int(ssl_tr["disjoint_macro_past"].shape[0])

    m_ssl = _make_disjoint_hjepa_model(box).to(device)
    m_ssl._fc_w = 0.0
    m_ssl._jepa_w = 1.0

    ssl_prefixes = (
        "macro_block_enc.",
        "macro_temp_agg.",
        "pred_macro_block.",
        "meso_block_enc.",
        "meso_temp_agg.",
        "pred_meso_block.",
        "fast_block_enc.",
        "fast_temp_agg.",
        "pred_fast_block.",
    )
    p_ssl = [p for n, p in m_ssl.named_parameters() if p.requires_grad and n.startswith(ssl_prefixes)]
    opt1 = torch.optim.AdamW(p_ssl, lr=lr_ssl, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(epochs_stage1, 1), eta_min=3e-4)
    steps_per_ep = max(1, int(math.ceil(n_tr / batch_size)))
    total_steps = max(1, epochs_stage1 * steps_per_ep)
    perm_gen1 = torch.Generator().manual_seed(seed + 101)

    step = 0
    for _ in range(epochs_stage1):
        m_ssl.train()
        perm = torch.randperm(n_tr, generator=perm_gen1)
        for s0 in range(0, n_tr, batch_size):
            sl = perm[s0 : s0 + batch_size]
            b = _slice_tensor_dict(ssl_tr, sl, device)
            loss, _ = m_ssl.disjoint_ssl_loss(b)
            opt1.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p_ssl, 2.0)
            opt1.step()
            step += 1
            m_ssl.update_target_ema(step, total_steps)
        sched1.step()

    time_stage1 = time.time() - t0_ssl
    zm_tr, zc_tr, zf_tr = _encode_all_disjoint(m_ssl, ssl_tr, device)
    lat_diag = {
        "macro": latent_collapse_diagnostics(zm_tr.detach().cpu().numpy()),
        "meso_cell": latent_collapse_diagnostics(zc_tr.reshape(-1, zc_tr.shape[-1])[::19].detach().cpu().numpy()),
        "fast_seq": latent_collapse_diagnostics(zf_tr.reshape(-1, zf_tr.shape[-1])[::19].detach().cpu().numpy()),
    }

    per_horizon_out: dict[str, Any] = {}
    for h_tag, h_data in bundle["horizons"].items():
        t0_rd = time.time()
        h_days = float(h_data["horizon_days"])
        ssl_te = h_data["ssl_eval_tensors"]
        obs_tr_64 = torch.from_numpy(np.asarray(h_data["obs_train"], dtype=np.float64)).to(device)
        obs_eval = h_data["obs_eval"]
        base_eval = h_data["base"]

        dev_decomp_tr = B1NestedAnisotropicHead.prepare_device_decomposition(h_data["decomp_train"], MAG_EDGES, device)
        dev_decomp_te = B1NestedAnisotropicHead.prepare_device_decomposition(h_data["decomp_eval"], MAG_EDGES, device)

        # Fresh zero-initialized B1NestedAnisotropicHead per horizon
        head_h = B1NestedAnisotropicHead(
            m_ssl.cfg.pp,
            d_macro=m_ssl.cfg.disjoint_macro_dim,
            d_cell=m_ssl.cfg.pp.cell_jepa_dim,
            d_fast=m_ssl.cfg.disjoint_fast_dim,
        ).to(device)
        head_h.set_latent_centers(zm_tr, zc_tr, zf_tr)

        # Verify exact float64 nesting at step 0 / constant_latent=True (< 1e-12 vs B1_ml)
        zm_te, zc_te, zf_te = _encode_all_disjoint(m_ssl, ssl_te, device)
        rates_cm20 = evaluate_b1_nested_rates(head_h, zm_te, zc_te, zf_te, dev_decomp_te, constant_latent=True)
        max_nest_err = float(np.max(np.abs(rates_cm20 - h_data["decomp_eval"]["rates_b1_64"])))
        assert max_nest_err < 1e-12, f"B1 float64 nesting violated: max err = {max_nest_err}"

        if readout_mode == "ema_proximal_finetune":
            m_ft = copy.deepcopy(m_ssl).to(device)
            enc_ft_prefixes = (
                "macro_block_enc.",
                "macro_temp_agg.",
                "meso_block_enc.",
                "meso_temp_agg.",
                "fast_block_enc.",
                "fast_temp_agg.",
            )
            p_enc_ft = [p for n, p in m_ft.named_parameters() if p.requires_grad and n.startswith(enc_ft_prefixes)]
            anchor_weights = [p.detach().clone() for p in p_enc_ft]
            opt_rd = torch.optim.AdamW(
                [{"params": list(head_h.parameters()), "lr": lr_readout}, {"params": p_enc_ft, "lr": lr_ssl * 0.15}],
                weight_decay=1e-4,
            )
            perm_rd = torch.Generator().manual_seed(seed + 1000 + int(round(h_days)))
            for _ in range(epochs_readout):
                m_ft.train()
                head_h.train()
                perm = torch.randperm(n_tr, generator=perm_rd)
                for s0 in range(0, n_tr, batch_size):
                    sl = perm[s0 : s0 + batch_size]
                    sl_dev = sl.to(device)
                    b_sub = _slice_tensor_dict(ssl_tr, sl, device)
                    zm_b, zc_b, zf_b, _ = m_ft.encode_disjoint_scales(b_sub)
                    head_h.update_latent_centers_ema(zm_b, zc_b, zf_b, momentum=0.90)
                    r64, aux = head_h.forward_rates_64(zm_b, zc_b, zf_b, dev_decomp_tr, sl_dev)
                    r_safe = r64.clamp_min(1e-12)
                    yb = obs_tr_64[sl_dev]
                    nll = -(yb * torch.log(r_safe) - r_safe).sum(dim=(1, 2)).mean() / max(h_days, 1.0)
                    prox = sum((p - p0).pow(2).sum() for p, p0 in zip(p_enc_ft, anchor_weights))
                    loss_rd = nll + head_h.regularization_penalty(aux) + 0.05 * prox
                    opt_rd.zero_grad()
                    loss_rd.backward()
                    torch.nn.utils.clip_grad_norm_(list(head_h.parameters()) + p_enc_ft, 2.0)
                    opt_rd.step()
            zm_tr_eval, zc_tr_eval, zf_tr_eval = _encode_all_disjoint(m_ft, ssl_tr, device)
            zm_te_eval, zc_te_eval, zf_te_eval = _encode_all_disjoint(m_ft, ssl_te, device)
        else:
            # Default: strictly frozen Stage-1 SSL latents + zero-initialized B1-nested residual readout
            opt_rd = torch.optim.AdamW(head_h.parameters(), lr=lr_readout, weight_decay=1e-4)
            perm_rd = torch.Generator().manual_seed(seed + 1000 + int(round(h_days)))
            head_h.train()
            for _ in range(epochs_readout):
                perm = torch.randperm(n_tr, generator=perm_rd)
                for s0 in range(0, n_tr, 64):
                    sl_dev = perm[s0 : s0 + 64].to(device)
                    r64, aux = head_h.forward_rates_64(
                        zm_tr[sl_dev], zc_tr[sl_dev], zf_tr[sl_dev], dev_decomp_tr, sl_dev
                    )
                    r_safe = r64.clamp_min(1e-12)
                    yb = obs_tr_64[sl_dev]
                    nll = -(yb * torch.log(r_safe) - r_safe).sum(dim=(1, 2)).mean() / max(h_days, 1.0)
                    loss_rd = nll + head_h.regularization_penalty(aux)
                    opt_rd.zero_grad()
                    loss_rd.backward()
                    torch.nn.utils.clip_grad_norm_(head_h.parameters(), 2.0)
                    opt_rd.step()
            zm_tr_eval, zc_tr_eval, zf_tr_eval = zm_tr, zc_tr, zf_tr
            zm_te_eval, zc_te_eval, zf_te_eval = zm_te, zc_te, zf_te

        time_readout = time.time() - t0_rd
        rates_ssl = evaluate_b1_nested_rates(head_h, zm_te_eval, zc_te_eval, zf_te_eval, dev_decomp_te)
        # Re-verify constant_latent=True AFTER training head_h still equals B1_ml to < 1e-12!
        rates_cm20_post = evaluate_b1_nested_rates(
            head_h, zm_te_eval, zc_te_eval, zf_te_eval, dev_decomp_te, constant_latent=True
        )
        max_nest_err_post = float(np.max(np.abs(rates_cm20_post - h_data["decomp_eval"]["rates_b1_64"])))
        assert max_nest_err_post < 1e-12, f"Post-training (c_m20) B1 nesting violated: {max_nest_err_post}"

        res_ssl = score_forecast(rates_ssl, obs_eval, base_eval)
        res_ssl["latents"] = lat_diag
        res_cm20 = score_forecast(rates_cm20_post, obs_eval, base_eval)

        # Matched-capacity / matched-input likelihood-only ablation (a_0) (jepa_w = 0, zero Stage-1 SSL)
        if skip_a0:
            time_a0 = 0.0
            rates_a0 = rates_cm20_post
            res_a0 = dict(res_cm20)
        else:
            t0_a0 = time.time()
            torch.manual_seed(seed + 300)
            np.random.seed(seed + 300)
            m_a0 = _make_disjoint_hjepa_model(box).to(device)
            assert m_a0.b1_nested_head is not None
            head_a0 = m_a0.b1_nested_head
            head_a0.reset_to_zero()
            zm0_init, zc0_init, zf0_init = _encode_all_disjoint(m_a0, ssl_tr, device)
            head_a0.set_latent_centers(zm0_init, zc0_init, zf0_init)
            # Symmetric Rule-4 / PLAN_GATE_C_AMENDMENT.md §1 parity: (a_0) also starts at exact B1_ml (< 1e-12)
            zm0_te_init, zc0_te_init, zf0_te_init = _encode_all_disjoint(m_a0, ssl_te, device)
            rates_a0_init = evaluate_b1_nested_rates(head_a0, zm0_te_init, zc0_te_init, zf0_te_init, dev_decomp_te)
            assert float(np.max(np.abs(rates_a0_init - h_data["decomp_eval"]["rates_b1_64"]))) < 1e-12
            enc_a0_pref = (
                "macro_block_enc.",
                "macro_temp_agg.",
                "meso_block_enc.",
                "meso_temp_agg.",
                "fast_block_enc.",
                "fast_temp_agg.",
            )
            p_enc_a0 = [p for n, p in m_a0.named_parameters() if p.requires_grad and n.startswith(enc_a0_pref)]
            p_hd_a0 = list(head_a0.parameters())
            epochs_a0 = max(1, epochs_readout + max(epochs_stage1 // 2, 1))
            opt_a0 = torch.optim.AdamW(
                [{"params": p_hd_a0, "lr": lr_readout}, {"params": p_enc_a0, "lr": lr_ssl}],
                weight_decay=1e-4,
            )
            sched_a0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a0, T_max=epochs_a0, eta_min=5e-4)
            perm_a0 = torch.Generator().manual_seed(seed + 2000 + int(round(h_days)))
            for _ in range(epochs_a0):
                m_a0.train()
                head_a0.train()
                perm = torch.randperm(n_tr, generator=perm_a0)
                for s0 in range(0, n_tr, batch_size):
                    sl = perm[s0 : s0 + batch_size]
                    sl_dev = sl.to(device)
                    b_sub = _slice_tensor_dict(ssl_tr, sl, device)
                    zm0, zc0, zf0, _ = m_a0.encode_disjoint_scales(b_sub)
                    head_a0.update_latent_centers_ema(zm0, zc0, zf0, momentum=0.90)
                    r0, aux0 = head_a0.forward_rates_64(zm0, zc0, zf0, dev_decomp_tr, sl_dev)
                    r0_s = r0.clamp_min(1e-12)
                    yb = obs_tr_64[sl_dev]
                    nll0 = -(yb * torch.log(r0_s) - r0_s).sum(dim=(1, 2)).mean() / max(h_days, 1.0)
                    loss0 = nll0 + head_a0.regularization_penalty(aux0)
                    opt_a0.zero_grad()
                    loss0.backward()
                    torch.nn.utils.clip_grad_norm_(p_hd_a0 + p_enc_a0, 2.0)
                    opt_a0.step()
                sched_a0.step()
            zm_a0_te, zc_a0_te, zf_a0_te = _encode_all_disjoint(m_a0, ssl_te, device)
            rates_a0 = evaluate_b1_nested_rates(head_a0, zm_a0_te, zc_a0_te, zf_a0_te, dev_decomp_te)
            res_a0 = score_forecast(rates_a0, obs_eval, base_eval)
            time_a0 = time.time() - t0_a0

        rec_h: dict[str, Any] = {
            "seed": seed,
            "times_s": {
                "stage1_shared_ssl": round(time_stage1, 2),
                "readout": round(time_readout, 2),
                "a_0": round(time_a0, 2),
            },
            "max_b1_nesting_abs_err_64": max_nest_err_post,
            "a_ssl": res_ssl,
            "a_0": res_a0,
            "c_m20": res_cm20,
            "rates_a_ssl": rates_ssl,
            "rates_a_0": rates_a0,
            "rates_c_m20": rates_cm20_post,
        }
        if return_artifacts:
            rec_h["head"] = head_h
            rec_h["dev_decomp_te"] = dev_decomp_te
            rec_h["z_tr"] = (zm_tr_eval.detach(), zc_tr_eval.detach(), zf_tr_eval.detach())
            rec_h["z_te"] = (zm_te_eval.detach(), zc_te_eval.detach(), zf_te_eval.detach())
        per_horizon_out[h_tag] = rec_h

    return {"seed": seed, "stage1_s": round(time_stage1, 2), "horizons": per_horizon_out}


def summarize_stage3_horizon(
    seed_runs_h: list[dict[str, Any]],
    h_data: dict[str, Any],
    oracle_scores: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    seed_runs_h = sorted(seed_runs_h, key=lambda r: r["seed"])
    obs_eval = h_data["obs_eval"]
    n_w = np.asarray(obs_eval.sum(axis=(1, 2)), dtype=np.float64)
    ev_bins = h_data["event_bins"]
    etas_ev = h_data["etas_eval"]

    ll_ssl = np.asarray([r["a_ssl"]["ll_w"] for r in seed_runs_h], dtype=np.float64)
    ll_a0 = np.asarray([r["a_0"]["ll_w"] for r in seed_runs_h], dtype=np.float64)
    ll_cm20 = np.asarray([r["c_m20"]["ll_w"] for r in seed_runs_h], dtype=np.float64)
    ll_b0 = np.asarray(etas_ev["b0_ml_m28"]["score"]["ll_w"], dtype=np.float64)[None, :]
    ll_b1 = np.asarray(etas_ev["b1_ml_m20"]["score"]["ll_w"], dtype=np.float64)[None, :]
    b0_fix_ok = etas_ev["b0_fixed_hkj06"]["score"] is not None
    ll_b0_fix = (
        np.asarray(etas_ev["b0_fixed_hkj06"]["score"]["ll_w"], dtype=np.float64)[None, :]
        if b0_fix_ok
        else None
    )

    r_ssl = np.stack([r["rates_a_ssl"] for r in seed_runs_h], axis=0)
    r_a0 = np.stack([r["rates_a_0"] for r in seed_runs_h], axis=0)
    r_cm20 = np.stack([r["rates_c_m20"] for r in seed_runs_h], axis=0)
    r_b0 = etas_ev["b0_ml_m28"]["rates"]
    r_b1 = etas_ev["b1_ml_m20"]["rates"]

    def _pair(nx: str, llx: np.ndarray, rx: np.ndarray, ny: str, lly: np.ndarray, ry: np.ndarray) -> dict[str, Any]:
        pt, lo, hi = joint_window_seed_block_bootstrap_ci(llx, lly, n_w, block_len=4, n_boot=10000)
        w_ev = rhoades_per_earthquake_w_test(rx, ry, ev_bins)
        verd = "above_zero_95ci" if lo > 0.0 else ("below_zero_95ci" if hi < 0.0 else "includes_zero_95ci")
        return {
            "comparison": f"{nx} - {ny}",
            "delta_ig_per_event": pt,
            "joint_window_seed_block_ci95": [lo, hi],
            "ci95_status": verd,
            "rhoades_per_earthquake_w_test": w_ev,
        }

    # Causal B1_ml-predicted-rate stratification (0% outcome selection!)
    b1_pred_w = r_b1.sum(axis=(1, 2))
    q75 = float(np.quantile(b1_pred_w, 0.75)) if len(b1_pred_w) >= 4 else 0.0
    act_mk = b1_pred_w >= q75
    qui_mk = ~act_mk
    act_pt, act_lo, act_hi = (
        joint_window_seed_block_bootstrap_ci(ll_ssl[:, act_mk], ll_b1[:, act_mk], n_w[act_mk], block_len=3, n_boot=5000)
        if int(act_mk.sum()) >= 4
        else (0.0, 0.0, 0.0)
    )
    qui_pt, qui_lo, qui_hi = (
        joint_window_seed_block_bootstrap_ci(ll_ssl[:, qui_mk], ll_b1[:, qui_mk], n_w[qui_mk], block_len=3, n_boot=5000)
        if int(qui_mk.sum()) >= 4
        else (0.0, 0.0, 0.0)
    )

    igs_ssl = [float(r["a_ssl"]["ig_per_event"]) for r in seed_runs_h]
    igs_a0 = [float(r["a_0"]["ig_per_event"]) for r in seed_runs_h]
    igs_c = [float(r["c_m20"]["ig_per_event"]) for r in seed_runs_h]

    summary: dict[str, Any] = {
        "n_seeds": len(seed_runs_h),
        "n_windows": int(len(n_w)),
        "n_target_events": float(n_w.sum()),
        "n_realized_m45_events": int(sum(len(x) for x in h_data["realized_m45_by_window"])),
        "max_b1_nesting_abs_err_64": max(float(r["max_b1_nesting_abs_err_64"]) for r in seed_runs_h),
        "b1_parent_cap_diagnostics": {
            "train": h_data["decomp_train"]["cap_diagnostics"],
            "eval": h_data["decomp_eval"]["cap_diagnostics"],
        },
        "models": {
            "a_ssl_disjoint_b1_nested": {
                "ig_mean": float(np.mean(igs_ssl)),
                "ig_per_seed": igs_ssl,
                "mean_pred": float(np.mean([r["a_ssl"]["mean_pred"] for r in seed_runs_h])),
                "latents_seed0": seed_runs_h[0]["a_ssl"].get("latents"),
            },
            "a_0_likelihood_only": {
                "ig_mean": float(np.mean(igs_a0)),
                "ig_per_seed": igs_a0,
                "mean_pred": float(np.mean([r["a_0"]["mean_pred"] for r in seed_runs_h])),
            },
            "c_m20_constant_latent": {
                "ig_mean": float(np.mean(igs_c)),
                "ig_per_seed": igs_c,
                "mean_pred": float(np.mean([r["c_m20"]["mean_pred"] for r in seed_runs_h])),
            },
            "B1_ml_etas_m20": {
                "ig": float(etas_ev["b1_ml_m20"]["score"]["ig_per_event"]),
                "mean_pred": float(etas_ev["b1_ml_m20"]["score"]["mean_pred"]),
                "fit_info": etas_ev["b1_ml_m20"]["fit_info"],
            },
            "B0_ml_etas_m28": {
                "ig": float(etas_ev["b0_ml_m28"]["score"]["ig_per_event"]),
                "mean_pred": float(etas_ev["b0_ml_m28"]["score"]["mean_pred"]),
                "fit_info": etas_ev["b0_ml_m28"]["fit_info"],
            },
            "B0_fixed_hkj06_m28": (
                {
                    "status": "subcritical_ok",
                    "ig": float(etas_ev["b0_fixed_hkj06"]["score"]["ig_per_event"]),
                    "mean_pred": float(etas_ev["b0_fixed_hkj06"]["score"]["mean_pred"]),
                    "fit_info": etas_ev["b0_fixed_hkj06"]["fit_info"],
                }
                if b0_fix_ok
                else {
                    "status": "supercritical_no_verdict",
                    "error": etas_ev["b0_fixed_hkj06"].get("error"),
                    "ig": None,
                    "mean_pred": None,
                    "fit_info": etas_ev["b0_fixed_hkj06"]["fit_info"],
                }
            ),
        },
        "comparisons": {
            "a_ssl_vs_B1_ml_m20": _pair("a_ssl", ll_ssl, r_ssl, "B1_ml_m20", ll_b1, r_b1),
            "a_ssl_vs_a_0_no_jepa": _pair("a_ssl", ll_ssl, r_ssl, "a_0", ll_a0, r_a0),
            "a_0_vs_B1_ml_m20": _pair("a_0", ll_a0, r_a0, "B1_ml_m20", ll_b1, r_b1),
            "a_ssl_vs_c_m20": _pair("a_ssl", ll_ssl, r_ssl, "c_m20", ll_cm20, r_cm20),
            "a_ssl_vs_B0_ml_m28": _pair("a_ssl", ll_ssl, r_ssl, "B0_ml_m28", ll_b0, r_b0),
            "B1_ml_m20_vs_B0_ml_m28": _pair("B1_ml_m20", ll_b1, r_b1, "B0_ml_m28", ll_b0, r_b0),
            "B0_ml_m28_vs_B0_fixed_hkj06": (
                _pair("B0_ml_m28", ll_b0, r_b0, "B0_fixed_hkj06", ll_b0_fix, etas_ev["b0_fixed_hkj06"]["rates"])
                if (b0_fix_ok and ll_b0_fix is not None)
                else {"status": "supercritical_no_verdict"}
            ),
        },
        "causal_b1_rate_stratification": {
            "top_quartile_active_windows": {
                "n_windows": int(act_mk.sum()),
                "n_events": float(n_w[act_mk].sum()),
                "a_ssl_minus_B1_delta_ig": act_pt,
                "ci95": [act_lo, act_hi],
            },
            "lower_three_quartiles_quiet_windows": {
                "n_windows": int(qui_mk.sum()),
                "n_events": float(n_w[qui_mk].sum()),
                "a_ssl_minus_B1_delta_ig": qui_pt,
                "ci95": [qui_lo, qui_hi],
            },
        },
        "per_window": {
            "n_w": n_w.tolist(),
            "llb_w": etas_ev["b1_ml_m20"]["score"]["llb_w"],
            "b1_pred_total_w": b1_pred_w.tolist(),
            "ll_B0_fixed_w": ll_b0_fix[0].tolist() if ll_b0_fix is not None else None,
            "ll_B0_ml_w": ll_b0[0].tolist(),
            "ll_B1_ml_w": ll_b1[0].tolist(),
            "ll_a_ssl_per_seed": ll_ssl.tolist(),
            "ll_a_0_per_seed": ll_a0.tolist(),
            "ll_c_m20_per_seed": ll_cm20.tolist(),
        },
    }
    if oracle_scores is not None:
        bayes_ig = float(oracle_scores["causal_bayes"]["ig_per_event"])
        b1_ig = float(etas_ev["b1_ml_m20"]["score"]["ig_per_event"])
        ssl_ig = float(np.mean(igs_ssl))
        summary["oracle"] = {
            "omniscient_ig": float(oracle_scores["omniscient"]["ig_per_event"]),
            "causal_bayes_ig": bayes_ig,
            "recovery_vs_B1_m20": float((ssl_ig - b1_ig) / max(bayes_ig - b1_ig, 1e-6)),
        }
    return summary


# ---------------------------------------------------------------------------
# HP-1, HP-2 (Rule 8 Full Score Retention), HP-3, & Continuous Realized-Quake AC-4
# ---------------------------------------------------------------------------

def evaluate_hp1_hp2_probes(
    bundle: dict[str, Any],
    h_tag: str,
    seed0_art: dict[str, Any],
) -> dict[str, Any]:
    h_data = bundle["horizons"][h_tag]
    head: B1NestedAnisotropicHead = seed0_art["head"]
    dev_decomp_te = seed0_art["dev_decomp_te"]
    zm_tr, zc_tr, zf_tr = seed0_art["z_tr"]
    zm_te, zc_te, zf_te = seed0_art["z_te"]
    obs_eval = h_data["obs_eval"]
    base_eval = h_data["base"]

    # HP-1: Incremental scale unfreezing from exact B1_ml / (c_m20)
    r_c = evaluate_b1_nested_rates(head, zm_te, zc_te, zf_te, dev_decomp_te, constant_latent=True)
    r_mac = evaluate_b1_nested_rates(head, zm_te, zc_te, zf_te, dev_decomp_te, clamp_mode="only_macro")
    r_mm = evaluate_b1_nested_rates(head, zm_te, zc_te, zf_te, dev_decomp_te, clamp_mode="macro_plus_meso")
    r_full = evaluate_b1_nested_rates(head, zm_te, zc_te, zf_te, dev_decomp_te, clamp_mode="none")

    ig_c = score_forecast(r_c, obs_eval, base_eval)["ig_per_event"]
    ig_mac = score_forecast(r_mac, obs_eval, base_eval)["ig_per_event"]
    ig_mm = score_forecast(r_mm, obs_eval, base_eval)["ig_per_event"]
    ig_full = score_forecast(r_full, obs_eval, base_eval)["ig_per_event"]

    # HP-2a: Macro z_macro 60d declustered background probe (Rule 8: retain test-centered R^2 + OOS train-centered R^2 + Spearman)
    y_tr_all = bundle["probe_post60_tr"]
    valid_tr = np.isfinite(y_tr_all)
    X_tr = zm_tr.detach().cpu().numpy()[valid_tr]
    y_tr = y_tr_all[valid_tr]
    y_te_all = h_data["probe_post60_te"]
    valid_te = np.isfinite(y_te_all)
    X_te = zm_te.detach().cpu().numpy()[valid_te]
    y_te = y_te_all[valid_te]

    if len(X_tr) >= 12 and len(X_te) >= 6:
        mu_x = X_tr.mean(axis=0, keepdims=True)
        sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Xtr_d = np.column_stack([np.ones(len(X_tr)), (X_tr - mu_x) / sd_x])
        Xte_d = np.column_stack([np.ones(len(X_te)), (X_te - mu_x) / sd_x])
        reg = np.eye(Xtr_d.shape[1]) * 4.0
        reg[0, 0] = 0.0
        w_mac = np.linalg.solve(Xtr_d.T @ Xtr_d + reg, Xtr_d.T @ y_tr)
        y_hat = Xte_d @ w_mac
        ss_res = float(np.sum((y_te - y_hat) ** 2))
        ss_tot_test = float(np.sum((y_te - y_te.mean()) ** 2))
        ss_tot_train = float(np.sum((y_te - y_tr.mean()) ** 2))
        r2_test_centered = float(1.0 - ss_res / max(ss_tot_test, 1e-12))
        r2_oos_train_centered = float(1.0 - ss_res / max(ss_tot_train, 1e-12))
        sp_rho, sp_p = spearmanr(y_hat, y_te)
        sp_rho_f = 0.0 if not math.isfinite(float(sp_rho)) else float(sp_rho)
        # 4-window moving-block bootstrap 95% CI on within-fold Spearman rho
        rng_b = np.random.default_rng(202612)
        W_e = len(y_te)
        b_len = min(4, max(1, W_e))
        nb = int(math.ceil(W_e / b_len))
        rhos_b = []
        if W_e >= 6:
            starts = rng_b.integers(0, W_e - b_len + 1, size=(1000, nb))
            idxs = (starts[:, :, None] + np.arange(b_len)[None, None, :]).reshape(1000, -1)[:, :W_e]
            for bi in range(1000):
                rb, _ = spearmanr(y_hat[idxs[bi]], y_te[idxs[bi]])
                if math.isfinite(float(rb)):
                    rhos_b.append(float(rb))
        sp_ci = [float(np.percentile(rhos_b, 2.5)), float(np.percentile(rhos_b, 97.5))] if rhos_b else [sp_rho_f, sp_rho_f]
    else:
        r2_test_centered, r2_oos_train_centered, sp_rho_f, sp_p, sp_ci = 0.0, 0.0, 0.0, 1.0, [0.0, 0.0]

    # HP-2b: Meso z_cell spontaneous M>=2.8 nucleation ROC-AUC
    obs_tr_bin = h_data["obs_train"].sum(axis=-1) > 0.5
    obs_te_bin = obs_eval.sum(axis=-1) > 0.5
    Xc_tr = zc_tr.detach().cpu().numpy().reshape(-1, zc_tr.shape[-1])
    yc_tr = obs_tr_bin.reshape(-1).astype(np.float64)
    Xc_te = zc_te.detach().cpu().numpy().reshape(-1, zc_te.shape[-1])
    yc_te = obs_te_bin.reshape(-1)
    if len(Xc_tr) > 50 and yc_te.sum() > 0 and (~yc_te).sum() > 0:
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

    # HP-2c: Fast z_fast + z_cell post-t0 [t0, t0+7d) fault-strike quadrupole cosine alignment
    q_tr = h_data["probe_post7_quad_tr"]  # (W_tr, 440, 2)
    q_te = h_data["probe_post7_quad_te"]  # (W_te, 440, 2)
    zcf_tr = torch.cat([zc_tr, zf_tr], dim=-1).detach().cpu().numpy()
    zcf_te = torch.cat([zc_te, zf_te], dim=-1).detach().cpu().numpy()
    act_tr = (q_tr[..., 0] ** 2 + q_tr[..., 1] ** 2) > 0.015
    act_te = (q_te[..., 0] ** 2 + q_te[..., 1] ** 2) > 0.015
    if np.any(act_tr) and np.any(act_te):
        Zq_tr = np.column_stack([np.ones(int(act_tr.sum())), zcf_tr[act_tr]])
        Qt_tr = q_tr[act_tr]
        Zq_te = np.column_stack([np.ones(int(act_te.sum())), zcf_te[act_te]])
        Qt_te = q_te[act_te]
        Wq = np.linalg.solve(Zq_tr.T @ Zq_tr + 2.0 * np.eye(Zq_tr.shape[1]), Zq_tr.T @ Qt_tr)
        Qp_te = Zq_te @ Wq
        n1 = np.maximum(np.linalg.norm(Qp_te, axis=1), 1e-8)
        n2 = np.maximum(np.linalg.norm(Qt_te, axis=1), 1e-8)
        strike_cos = float(np.mean(np.sum(Qp_te * Qt_te, axis=1) / (n1 * n2)))
    else:
        strike_cos = 0.0

    return {
        "HP1_incremental_scale_ig": {
            "c_m20_exact_b1": float(ig_c),
            "plus_z_macro": float(ig_mac),
            "plus_z_cell_meso": float(ig_mm),
            "plus_z_fast_full": float(ig_full),
            "delta_macro": float(ig_mac - ig_c),
            "delta_meso": float(ig_mm - ig_mac),
            "delta_fast": float(ig_full - ig_mm),
        },
        "HP2_physical_latent_probes": {
            "macro_post60d_r2_test_mean_centered": r2_test_centered,
            "macro_post60d_r2_oos_train_mean_centered": r2_oos_train_centered,
            "macro_post60d_spearman_rho": sp_rho_f,
            "macro_post60d_spearman_p": float(sp_p) if math.isfinite(float(sp_p)) else 1.0,
            "macro_post60d_spearman_block_ci95": sp_ci,
            "meso_spontaneous_nucleation_roc_auc": auc_meso,
            "fast_post7d_quadrupole_strike_cosine": strike_cos,
            "n_active_strike_cells_eval": int(act_te.sum()),
        },
    }


def _continuous_hazard_cache_for_window(
    b1_model: ETASLiteBaseline,
    decomp_eval: dict[str, Any],
    window_idx: int,
    site: PortfolioSiteSpec,
    l2_gen: LatentL2Generator,
    r_disp: float | None,
    n_draws: int,
    seed: int,
    mult_overrides: dict[str, np.ndarray] | None = None,
) -> HazardScenarioCache:
    rng = np.random.default_rng(seed)
    kw = {} if mult_overrides is None else mult_overrides
    scen = b1_model.sample_continuous_parent_ruptures(
        decomp_eval,
        window_idx=window_idx,
        site_lat=site.lat,
        site_lon=site.lon,
        n_draws=n_draws,
        local_radius_km=125.0,
        min_engineering_mag=4.5,
        rng=rng,
        **kw,
    )
    lam_eng = float(scen["expected_count"])
    if lam_eng <= 1e-12:
        return HazardScenarioCache(
            sa_g=np.zeros((16, len(l2_gen.periods))),
            z_gm=np.zeros((16, l2_gen.cfg.k_gm)),
            weights=np.ones(16),
            expected_count=0.0,
            r_disp=r_disp,
        )
    lats = np.asarray(scen["lat"], dtype=np.float64)
    lons = np.asarray(scen["lon"], dtype=np.float64)
    deps = np.asarray(scen["depth_km"], dtype=np.float64)
    mags = np.asarray(scen["mag"], dtype=np.float64)
    iw_scen = np.asarray(scen["weights"], dtype=np.float64)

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


def _fit_causal_nb_dispersion_r(obs_tr: np.ndarray, pred_tr: np.ndarray) -> float:
    """Fit constant causal pre-fold Negative-Binomial dispersion ``r`` on training windows (Invariant I2)."""
    from scipy.optimize import minimize_scalar

    y = np.asarray(obs_tr.sum(axis=(1, 2)), dtype=np.float64)
    mu = np.maximum(np.asarray(pred_tr.sum(axis=(1, 2)), dtype=np.float64), 1e-6)
    if len(y) < 5:
        return 4.0

    def _neg_nb_ll(log_r: float) -> float:
        r = math.exp(log_r)
        ll = (
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1.0)
            + r * np.log(r / (r + mu))
            + y * np.log(mu / (r + mu))
        )
        return -float(np.sum(ll))

    res = minimize_scalar(_neg_nb_ll, bounds=(math.log(0.25), math.log(150.0)), method="bounded")
    return float(math.exp(res.x))


def evaluate_continuous_realized_ac4_and_hp3(
    bundle: dict[str, Any],
    h_tag: str,
    seed0_art: dict[str, Any],
    sites: list[PortfolioSiteSpec],
    evaluate_hp3: bool = False,
) -> dict[str, Any]:
    """Evaluate continuous parent-epicenter ``(a_ssl)`` vs continuous parent-epicenter ``B1_ml``
    against EXACT catalog ``(lat, lon, depth, mag)`` of realized ``M >= 4.5`` earthquakes across all windows.
    """
    l2 = LatentL2Generator(spectra_npz_path=None)
    assert len(l2.record_ids) == 0
    l3 = MultiFidelityL3(l2.periods, seed=0)
    mpc = TwoTimescaleHJEPAMPC(l2, l3, HJEPAMPCConfig(alpha=0.99, meso_cvar_cap=0.085, macro_cvar_cap=0.26))

    h_data = bundle["horizons"][h_tag]
    b1_model: ETASLiteBaseline = bundle["b1_model"]
    decomp_te = h_data["decomp_eval"]
    head: B1NestedAnisotropicHead = seed0_art["head"]
    dev_decomp_te = seed0_art["dev_decomp_te"]
    zm_te, zc_te, zf_te = seed0_art["z_te"]
    realized_m45 = h_data["realized_m45_by_window"]
    n_win = len(realized_m45)

    r_nb_causal = _fit_causal_nb_dispersion_r(h_data["obs_train"], h_data["decomp_train"]["rates_b1_64"])
    b1_m45_pred_w = decomp_te["rates_b1_64"][:, :, 2:].sum(axis=(1, 2))
    q75_b1 = float(np.quantile(b1_m45_pred_w, 0.75)) if n_win >= 4 else 0.0
    causal_active_mask = b1_m45_pred_w >= q75_b1

    cap_site = 0.085
    budget = 0.065
    jepa_cost_w = np.zeros(n_win, dtype=np.float64)
    b1_cost_w = np.zeros(n_win, dtype=np.float64)
    jepa_fz_pois_w = np.zeros(n_win, dtype=np.float64)
    b1_fz_pois_w = np.zeros(n_win, dtype=np.float64)
    jepa_fz_nb_w = np.zeros(n_win, dtype=np.float64)
    b1_fz_nb_w = np.zeros(n_win, dtype=np.float64)
    n_local_m45_hits = 0

    bels = [
        ParticleBeliefState(n_particles=20, eta_init=0.21, alpha_pv_init=-0.06, damage_mean=0.36, damage_std=0.10, seed=500 + s_i)
        for s_i in range(len(sites))
    ]
    mean_states = [b.mean_state() for b in bels]

    for w_i in range(n_win):
        mult_jepa = head.extract_window_multipliers_np(
            zm_te[w_i : w_i + 1], zc_te[w_i : w_i + 1], zf_te[w_i : w_i + 1], dev_decomp_te, w_i
        )
        site_opts_j, site_opts_b = [], []
        hcs_j, hcs_b = [], []
        for s_i, (site, bel) in enumerate(zip(sites, bels)):
            sd_w = 1000 + 37 * w_i + s_i
            hc_j = _continuous_hazard_cache_for_window(
                b1_model, decomp_te, w_i, site, l2, r_disp=None, n_draws=120, seed=sd_w, mult_overrides=mult_jepa
            )
            hc_b = _continuous_hazard_cache_for_window(
                b1_model, decomp_te, w_i, site, l2, r_disp=None, n_draws=120, seed=sd_w, mult_overrides=None
            )
            hcs_j.append(hc_j)
            hcs_b.append(hc_b)

            for hc_m, opts_out in ((hc_j, site_opts_j), (hc_b, site_opts_b)):
                phys_objs: dict[int, float] = {}
                for act_id in (0, 3, 4, 5):
                    r_act = mpc.evaluate_belief_risk(bel, act_id, hc_m)
                    phys_objs[act_id] = mpc._penalized_objective(r_act["expected_total_cost"], r_act["cvar_alpha"], cap_site)
                noop_obj = phys_objs[0] * site.importance_weight
                opts_out.append(
                    [
                        (
                            act_id,
                            ACTIONS[act_id].direct_cost,
                            noop_obj - phys_objs[act_id] * site.importance_weight,
                        )
                        for act_id in (0, 3, 4, 5)
                    ]
                )

        acts_j, _, _ = solve_mckp(site_opts_j, budget, unit=0.001)
        acts_b, _, _ = solve_mckp(site_opts_b, budget, unit=0.001)
        evs_w = realized_m45[w_i]

        for s_i, (site, st_m, hc_j, hc_b) in enumerate(zip(sites, mean_states, hcs_j, hcs_b)):
            yj, mj, cj = event_loss_mixture(l3.evaluate(hc_j.sa_g, st_m, fidelity=0))
            wj = np.tile(hc_j.weights, 2) * mj
            yb, mb, cb = event_loss_mixture(l3.evaluate(hc_b.sa_g, st_m, fidelity=0))
            wb = np.tile(hc_b.weights, 2) * mb

            rj_p = compound_poisson_window_cvar(yj, wj, hc_j.expected_count, alpha=0.99, r_disp=None, collapse_flags=cj)
            rb_p = compound_poisson_window_cvar(yb, wb, hc_b.expected_count, alpha=0.99, r_disp=None, collapse_flags=cb)
            rj_nb = compound_poisson_window_cvar(yj, wj, hc_j.expected_count, alpha=0.99, r_disp=r_nb_causal, collapse_flags=cj)
            rb_nb = compound_poisson_window_cvar(yb, wb, hc_b.expected_count, alpha=0.99, r_disp=r_nb_causal, collapse_flags=cb)

            # Score against EXACT catalog (lat, lon, depth, mag) of realized M >= 4.5 earthquakes within 125 km!
            local_evs = []
            for ev in evs_w:
                r_epi, r_hyp_ev = hypocentral_distance_km(site.lat, site.lon, ev.latitude, ev.longitude, ev.depth_km)
                if float(r_epi) <= 125.0:
                    local_evs.append((ev.magnitude, float(r_hyp_ev), max(float(ev.depth_km), 0.0)))

            if not local_evs:
                w_obs = np.zeros(1, dtype=np.float64)
                loss_j_act = 0.0
                loss_b_act = 0.0
            else:
                n_local_m45_hits += len(local_evs)
                rng_r = np.random.default_rng(9000 + 31 * w_i + s_i)
                m_arr = np.array([x[0] for x in local_evs], dtype=np.float64)
                rh_arr = np.array([x[1] for x in local_evs], dtype=np.float64)
                dp_arr = np.array([x[2] for x in local_evs], dtype=np.float64)
                n_aleat = 32
                m_mc = np.tile(m_arr, n_aleat)
                r_mc = np.tile(rh_arr, n_aleat)
                d_mc = np.tile(dp_arr, n_aleat)
                eps_mc = rng_r.standard_normal(m_mc.size)
                zgm_mc = rng_r.standard_normal((m_mc.size, l2.cfg.k_gm))
                u_coll = rng_r.random(m_mc.size)
                sa_mc = l2.generate_spectra(m_mc, r_mc, eps_mc, zgm_mc, vs30=site.vs30_mps, hypo_depth_km=d_mc)["sa_g"]

                def _sample_v7_window_peak(l3_res: dict[str, np.ndarray]) -> np.ndarray:
                    p_c = np.clip(
                        np.asarray(l3_res.get("p_collapse", np.zeros_like(l3_res["loss"])), dtype=np.float64),
                        0.0,
                        1.0,
                    )
                    y_nc = np.asarray(l3_res.get("loss_if_no_collapse", l3_res["loss"]), dtype=np.float64)
                    y_c = np.asarray(l3_res.get("loss_if_collapse", np.ones_like(y_nc)), dtype=np.float64)
                    return np.where(u_coll < p_c, y_c, y_nc).reshape(n_aleat, len(local_evs)).max(axis=1)

                w_obs = _sample_v7_window_peak(l3.evaluate(sa_mc, st_m, fidelity=0))
                loss_j_act = float(
                    np.mean(_sample_v7_window_peak(l3.evaluate(sa_mc, apply_physical_action(st_m, acts_j[s_i]), fidelity=0)))
                )
                loss_b_act = float(
                    np.mean(_sample_v7_window_peak(l3.evaluate(sa_mc, apply_physical_action(st_m, acts_b[s_i]), fidelity=0)))
                )

            jepa_cost_w[w_i] += site.importance_weight * (ACTIONS[acts_j[s_i]].direct_cost + loss_j_act)
            b1_cost_w[w_i] += site.importance_weight * (ACTIONS[acts_b[s_i]].direct_cost + loss_b_act)

            for r_dict_j, r_dict_b, arr_j, arr_b in (
                (rj_p, rb_p, jepa_fz_pois_w, b1_fz_pois_w),
                (rj_nb, rb_nb, jepa_fz_nb_w, b1_fz_nb_w),
            ):
                vj = max(float(r_dict_j["var_alpha"]), 0.0)
                cj_v = max(float(r_dict_j["cvar_alpha"]), vj, 1e-4)
                vb = max(float(r_dict_b["var_alpha"]), 0.0)
                cb_v = max(float(r_dict_b["cvar_alpha"]), vb, 1e-4)
                arr_j[w_i] += float(fissler_ziegel_score(vj, cj_v, w_obs, alpha=0.99)) / max(len(sites), 1)
                arr_b[w_i] += float(fissler_ziegel_score(vb, cb_v, w_obs, alpha=0.99)) / max(len(sites), 1)

    ones = np.ones(n_win, dtype=np.float64)
    c_pt, c_lo, c_hi = joint_window_seed_block_bootstrap_ci(jepa_cost_w[None, :], b1_cost_w[None, :], ones, block_len=3, n_boot=5000)
    fp_pt, fp_lo, fp_hi = joint_window_seed_block_bootstrap_ci(jepa_fz_pois_w[None, :], b1_fz_pois_w[None, :], ones, block_len=3, n_boot=5000)
    fn_pt, fn_lo, fn_hi = joint_window_seed_block_bootstrap_ci(jepa_fz_nb_w[None, :], b1_fz_nb_w[None, :], ones, block_len=3, n_boot=5000)

    n_act = int(causal_active_mask.sum())
    if n_act >= 4:
        ones_a = np.ones(n_act, dtype=np.float64)
        fpa_pt, fpa_lo, fpa_hi = joint_window_seed_block_bootstrap_ci(
            jepa_fz_pois_w[causal_active_mask][None, :], b1_fz_pois_w[causal_active_mask][None, :], ones_a, block_len=3, n_boot=5000
        )
    else:
        fpa_pt, fpa_lo, fpa_hi = 0.0, 0.0, 0.0

    out_ac4: dict[str, Any] = {
        "n_windows": n_win,
        "n_sites": len(sites),
        "n_realized_m45_catalog_events_in_split": int(sum(len(x) for x in realized_m45)),
        "n_site_local_125km_m45_exposures": int(n_local_m45_hits),
        "causal_oof_nb_r_disp": round(r_nb_causal, 4),
        "all_windows": {
            "jepa_mean_cost": float(jepa_cost_w.mean()),
            "b1_mean_cost": float(b1_cost_w.mean()),
            "jepa_minus_b1_cost_diff": c_pt,
            "jepa_minus_b1_cost_ci95": [c_lo, c_hi],
            "jepa_mean_fz_poisson": float(jepa_fz_pois_w.mean()),
            "b1_mean_fz_poisson": float(b1_fz_pois_w.mean()),
            "jepa_minus_b1_fz_poisson_diff": fp_pt,
            "jepa_minus_b1_fz_poisson_ci95": [fp_lo, fp_hi],
            "jepa_mean_fz_matched_nb": float(jepa_fz_nb_w.mean()),
            "b1_mean_fz_matched_nb": float(b1_fz_nb_w.mean()),
            "jepa_minus_b1_fz_matched_nb_diff": fn_pt,
            "jepa_minus_b1_fz_matched_nb_ci95": [fn_lo, fn_hi],
        },
        "causal_b1_active_quartile_windows": {
            "n_windows": n_act,
            "jepa_mean_fz_poisson": float(jepa_fz_pois_w[causal_active_mask].mean()) if n_act > 0 else 0.0,
            "b1_mean_fz_poisson": float(b1_fz_pois_w[causal_active_mask].mean()) if n_act > 0 else 0.0,
            "jepa_minus_b1_fz_poisson_diff": fpa_pt,
            "jepa_minus_b1_fz_poisson_ci95": [fpa_lo, fpa_hi],
        },
    }

    if evaluate_hp3:
        # Multi-cap operational action-flip sensitivity across active causal B1_ml windows
        top_w = np.argsort(b1_m45_pred_w)[-min(10, n_win) :]
        cap_grid = (0.045, 0.065, 0.085, 0.110)
        flips = {
            "clamp_macro": {"macro_plan_flips": 0, "meso_voi_flips": 0, "fast_op_flips": 0},
            "clamp_meso": {"macro_plan_flips": 0, "meso_voi_flips": 0, "fast_op_flips": 0},
            "clamp_fast": {"macro_plan_flips": 0, "meso_voi_flips": 0, "fast_op_flips": 0},
        }
        n_probes = 0
        for wi in top_w:
            m_full = head.extract_window_multipliers_np(zm_te[wi : wi + 1], zc_te[wi : wi + 1], zf_te[wi : wi + 1], dev_decomp_te, int(wi), clamp_mode="none")
            m_cl = {
                ck: head.extract_window_multipliers_np(zm_te[wi : wi + 1], zc_te[wi : wi + 1], zf_te[wi : wi + 1], dev_decomp_te, int(wi), clamp_mode=ck)
                for ck in ("clamp_macro", "clamp_meso", "clamp_fast")
            }
            for s_i, site in enumerate(sites[:3]):
                bel_p = ParticleBeliefState(n_particles=20, eta_init=0.21, damage_mean=0.35, damage_std=0.16, seed=70 + s_i)
                hc_seed = 4000 + int(wi) * 7 + s_i
                hc_f = _continuous_hazard_cache_for_window(b1_model, decomp_te, int(wi), site, l2, None, 96, hc_seed, m_full)
                hc_seq_f = [HazardScenarioCache(hc_f.sa_g, hc_f.z_gm, hc_f.weights, hc_f.expected_count * 3.0) for _ in range(2)]
                hc_alt_map = {
                    ck: _continuous_hazard_cache_for_window(b1_model, decomp_te, int(wi), site, l2, None, 96, hc_seed, m_alt)
                    for ck, m_alt in m_cl.items()
                }
                hc_seq_alt_map = {
                    ck: [HazardScenarioCache(ha.sa_g, ha.z_gm, ha.weights, ha.expected_count * 3.0) for _ in range(2)]
                    for ck, ha in hc_alt_map.items()
                }
                phys_f = {act_id: mpc.evaluate_belief_risk(bel_p, act_id, hc_f) for act_id in (0, 3, 4, 5)}
                phys_alt = {
                    ck: {act_id: mpc.evaluate_belief_risk(bel_p, act_id, ha) for act_id in (0, 3, 4, 5)}
                    for ck, ha in hc_alt_map.items()
                }
                for cap_v in cap_grid:
                    n_probes += 1
                    d_mac_f = mpc.plan_meso_rollout(bel_p, hc_seq_f, horizon=2, cvar_cap=min(cap_v * 1.6, 0.22), include_inspections=False)["selected_action"]
                    d_voi_f = bool(mpc.compute_inspection_voi(bel_p, ACTION_NAME_TO_ID["inspect_visual"], hc_f, cvar_cap=cap_v)["net_voi"] > 0.0)
                    d_op_f = min(
                        (0, 3, 4, 5),
                        key=lambda aid: mpc._penalized_objective(phys_f[aid]["expected_total_cost"], phys_f[aid]["cvar_alpha"], cap_v),
                    )
                    for ck in ("clamp_macro", "clamp_meso", "clamp_fast"):
                        ha = hc_alt_map[ck]
                        d_mac_a = mpc.plan_meso_rollout(bel_p, hc_seq_alt_map[ck], horizon=2, cvar_cap=min(cap_v * 1.6, 0.22), include_inspections=False)["selected_action"]
                        d_voi_a = bool(mpc.compute_inspection_voi(bel_p, ACTION_NAME_TO_ID["inspect_visual"], ha, cvar_cap=cap_v)["net_voi"] > 0.0)
                        d_op_a = min(
                            (0, 3, 4, 5),
                            key=lambda aid: mpc._penalized_objective(phys_alt[ck][aid]["expected_total_cost"], phys_alt[ck][aid]["cvar_alpha"], cap_v),
                        )
                        flips[ck]["macro_plan_flips"] += int(d_mac_a != d_mac_f)
                        flips[ck]["meso_voi_flips"] += int(d_voi_a != d_voi_f)
                        flips[ck]["fast_op_flips"] += int(d_op_a != d_op_f)
        out_ac4["HP3_multicap_counterfactual_clamping"] = {
            "n_site_window_cap_probes": n_probes,
            "flip_counts": flips,
            "flip_fractions": {
                ck: {mk: round(v / max(n_probes, 1), 4) for mk, v in mv.items()} for ck, mv in flips.items()
            },
        }
    return out_ac4


# ---------------------------------------------------------------------------
# Local CPU L2-L5 Physics & Probes Suite (AC-1, AC-2, AC-3 2x2, 752-Row IDA)
# ---------------------------------------------------------------------------

def run_stage3_l2l5_cpu_suite(n_reps_ac3: int = 3) -> dict[str, Any]:
    """Execute zero-GPU L2-L5 verification: feasible-cap AC-1, quadrature-martingale AC-2,
    real-MFIS-pretrained single-evaluator 2x2 AC-3 at N in {256, 384}, and 752-row zero-shot IDA check.
    """
    t0 = time.time()
    l2 = LatentL2Generator(spectra_npz_path=None)
    assert len(l2.record_ids) == 0, "Training/rollout L2 generator must use spectra_npz_path=None!"
    l3 = MultiFidelityL3(l2.periods, seed=0)
    mpc = TwoTimescaleHJEPAMPC(l2, l3, HJEPAMPCConfig(alpha=0.99, meso_cvar_cap=0.14, macro_cvar_cap=0.26))

    # ------------------------------------------------------------------
    # 1. AC-1: Counterfactual Multi-Horizon Action Divergence on Feasible Risk Cap
    # ------------------------------------------------------------------
    bel_ac1 = ParticleBeliefState(
        n_particles=32, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.35, damage_std=0.06, seed=42
    )
    base_hc_ac1 = HazardScenarioCache.from_catastrophic_rupture(
        l2, mag_range=(6.0, 7.0), r_epi_range_km=(12.0, 38.0), expected_count=0.025, n_draws=240, seed=101
    )
    base_hc = HazardScenarioCache.from_catastrophic_rupture(
        l2, mag_range=(6.1, 7.2), r_epi_range_km=(10.0, 32.0), expected_count=0.18, n_draws=240, seed=101
    )
    cap_ac1 = 0.14
    ac1_out: dict[str, Any] = {}
    for reg_name, mults in (
        ("quiescent_tectonic_background", [0.05, 0.05, 0.05, 0.05]),
        ("rapid_omori_aftershock_decay", [1.00, 0.14, 0.04, 0.02]),
        ("persistent_swarm_elevated_4step", [1.00, 0.96, 0.92, 0.88]),
    ):
        seq_hcs = [
            HazardScenarioCache(base_hc_ac1.sa_g, base_hc_ac1.z_gm, base_hc_ac1.weights, base_hc_ac1.expected_count * m_k)
            for m_k in mults
        ]
        p_h1 = mpc.plan_multistep_mpc(bel_ac1, seq_hcs[:1], cvar_caps=[cap_ac1])
        p_h4 = mpc.plan_multistep_mpc(bel_ac1, seq_hcs, cvar_caps=[cap_ac1] * 4)
        noop_r0 = mpc.evaluate_belief_risk(bel_ac1, ACTION_NAME_TO_ID["noop"], seq_hcs[0])
        ac1_out[reg_name] = {
            "window_rate_multipliers": mults,
            "cvar_cap": cap_ac1,
            "step0_noop_cvar": round(float(noop_r0["cvar_alpha"]), 5),
            "all_steps_feasible": bool(float(p_h4["horizon_objective"]) < 1.0),
            "myopic_H1_action": p_h1["recommended_action"],
            "bellman_H4_action": p_h4["recommended_action"],
            "bellman_H4_optimal_sequence": p_h4["optimal_action_sequence"],
            "bellman_H4_horizon_objective": round(float(p_h4["horizon_objective"]), 5),
            "myopic_H1_locked_4step_objective": round(
                float(p_h4["candidates"][p_h1["recommended_action"]]["horizon_objective"]), 5
            ),
            "action_diverged": bool(p_h1["recommended_action"] != p_h4["recommended_action"]),
        }

    # ------------------------------------------------------------------
    # 2. AC-2: Exact Quadrature-Differential Martingale VoI Phase Plane
    # ------------------------------------------------------------------
    lam_grid = [0.005, 0.03, 0.08, 0.14, 0.22]
    sig_grid = [0.02, 0.08, 0.16, 0.24]
    cap_ac2 = 0.125
    phase_rows = []
    zero_switch_abs_gvois = []
    for lam_v in lam_grid:
        hc_v = HazardScenarioCache(base_hc.sa_g, base_hc.z_gm, base_hc.weights, expected_count=lam_v)
        for sig_v in sig_grid:
            bel_v = ParticleBeliefState(
                n_particles=40, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.33, damage_std=sig_v, seed=2026
            )
            voi_pn = mpc.compute_inspection_voi(
                bel_v, ACTION_NAME_TO_ID["inspect_shm_ndt"], hc_v, cvar_cap=cap_ac2, policy_opt="per_node"
            )
            voi_ru = mpc.compute_inspection_voi(
                bel_v, ACTION_NAME_TO_ID["inspect_shm_ndt"], hc_v, cvar_cap=cap_ac2, policy_opt="ru_exact"
            )
            voi_vis_ru = mpc.compute_inspection_voi(
                bel_v, ACTION_NAME_TO_ID["inspect_visual"], hc_v, cvar_cap=cap_ac2, policy_opt="ru_exact"
            )
            if float(voi_pn["decision_switch_prob"]) == 0.0:
                zero_switch_abs_gvois.append(abs(float(voi_pn["gross_voi"])))
            if float(voi_ru["decision_switch_prob"]) == 0.0:
                zero_switch_abs_gvois.append(abs(float(voi_ru["gross_voi"])))
            if float(voi_vis_ru["decision_switch_prob"]) == 0.0:
                zero_switch_abs_gvois.append(abs(float(voi_vis_ru["gross_voi"])))
            phase_rows.append(
                {
                    "expected_count_lambda": lam_v,
                    "belief_damage_std": sig_v,
                    "per_node_net_voi": round(float(voi_pn["net_voi"]), 6),
                    "per_node_gross_voi": round(float(voi_pn["gross_voi"]), 6),
                    "per_node_switch_prob": round(float(voi_pn["decision_switch_prob"]), 4),
                    "ru_exact_shm_net_voi": round(float(voi_ru["net_voi"]), 6),
                    "ru_exact_shm_gross_voi": round(float(voi_ru["gross_voi"]), 6),
                    "ru_exact_shm_switch_prob": round(float(voi_ru["decision_switch_prob"]), 4),
                    "ru_exact_visual_net_voi": round(float(voi_vis_ru["net_voi"]), 6),
                    "ru_exact_visual_gross_voi": round(float(voi_vis_ru["gross_voi"]), 6),
                    "ru_exact_visual_switch_prob": round(float(voi_vis_ru["decision_switch_prob"]), 4),
                    "martingale_err_damage": float(voi_ru["martingale_err_damage"]),
                    "inspect_shm_optimal_ru": bool(voi_ru["net_voi"] > 0.0),
                    "inspect_visual_optimal_ru": bool(voi_vis_ru["net_voi"] > 0.0),
                }
            )
    max_zero_sw_gvoi = max(zero_switch_abs_gvois) if zero_switch_abs_gvois else 0.0
    assert max_zero_sw_gvoi < 1e-13, f"Zero-switch gross VoI exceeded 1e-13: {max_zero_sw_gvoi}"

    # ------------------------------------------------------------------
    # 3. AC-3: Real-MFIS-Pretrained Critic & Single-Evaluator 2x2 Factorial at N in {256, 384}
    # ------------------------------------------------------------------
    ev_synth_l0 = simulate_neg_m20_stationary(seed=2026)
    t_l0_issue = [datetime(2015, 6, 1, tzinfo=timezone.utc)]
    ds_l0 = MultiScaleCatalogDataset(ev_synth_l0, t_l0_issue, horizons_days=7.0, mag_min=2.8, **CA_BOX)
    m_l0_anchor = TwoScaleHJEPA(
        TwoScaleHJEPAConfig(dim_slow=32, dim_fast=64, pp=AnisotropicPPConfig(dim_slow=32, dim_fast=64, n_components=12, **CA_BOX))
    )
    m_l0_anchor.eval()
    with torch.no_grad():
        par_l0_cpu = m_l0_anchor.decode_intensity({k: v[None] for k, v in ds_l0[0].items()})

    inspector = DiagnosticInspector()
    critic_real = LatentArchiveCriticJEPA(seed=2026, pretrain=False)
    pretrain_stats = critic_real.pretrain_from_real_mfis_rollouts(
        m_l0_anchor.pp_head,
        par_l0_cpu,
        l2_gen=l2,
        l3_eval=l3,
        inspector=inspector,
        n_episodes=14,
        batch_size=64,
        n_batches=4,
        seed=202631,
    )

    sites_ac3 = CALIFORNIA_10SITE_PORTFOLIO[:4]
    assets_ac3 = [
        AssetCapacityState(eta=0.21, alpha_pv=-0.06, damage=0.35),
        AssetCapacityState(eta=0.23, alpha_pv=-0.05, damage=0.29),
        AssetCapacityState(eta=0.19, alpha_pv=-0.07, damage=0.39),
        AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.32),
    ]
    refs_ac3 = []
    for s_idx, (site, asset) in enumerate(zip(sites_ac3, assets_ac3)):
        ref_cfg = EpistemicHJEPAConfig(alpha=0.99, defensive_eps=0.22, site_lat=site.lat, site_lon=site.lon, seed=9100 + s_idx)
        refs_ac3.append(run_disagg_is_pipeline(m_l0_anchor.pp_head, par_l0_cpu, l2, l3, asset, ref_cfg, n_samples=2000))

    pred_scores_oos, real_neg_obj_raw_oos, real_neg_obj_gated_oos, real_safe_oos = [], [], [], []
    factorial_by_budget: dict[str, Any] = {}
    for n_tot, (b_sz, n_b) in (("N256", (64, 4)), ("N384", (96, 4))):
        cells: dict[str, dict[str, list[float]]] = {
            "tail0_critic0_ucb": {"sq_err": [], "fz": [], "i5_pass": [], "hf_calls": []},
            "tail1_critic0_ucb": {"sq_err": [], "fz": [], "i5_pass": [], "hf_calls": []},
            "tail0_critic1_real": {"sq_err": [], "fz": [], "i5_pass": [], "hf_calls": []},
            "tail1_critic1_real": {"sq_err": [], "fz": [], "i5_pass": [], "hf_calls": []},
            "matched_crude_mc": {"sq_err": [], "fz": [], "i5_pass": [], "hf_calls": []},
        }
        for s_idx, (site, asset, ref_res) in enumerate(zip(sites_ac3, assets_ac3, refs_ac3)):
            true_cvar = float(ref_res["report"].cvar_alpha)
            y_ref, w_ref = ref_res["losses"], ref_res["weights"]

            # Single shared evaluator function across all 4 factorial cells (Rule 4!)
            def _single_mfis_eval(c_eval: EpistemicHJEPAConfig) -> dict[str, Any]:
                return run_hjepa_mfis_pipeline(m_l0_anchor.pp_head, par_l0_cpu, l2, l3, asset, c_eval)

            for rep_k in range(n_reps_ac3):
                sd = 400 + 47 * (n_reps_ac3 * s_idx + rep_k) + (0 if n_tot == "N256" else 1000)
                base_cfg = EpistemicHJEPAConfig(
                    alpha=0.99,
                    batch_size=b_sz,
                    n_batches=n_b,
                    defensive_eps=0.06,
                    max_eps_tilt=1.80,
                    max_zgm_tilt=0.68,
                    hf_prob_floor=0.04,
                    hf_prob_max=0.36,
                    weight_aware_hf_gate=False,
                    crossfit_cv_beta=False,
                    use_action_conditioned_jepa=False,
                    use_pretrained_cross_layer_jepa=False,
                    site_lat=site.lat,
                    site_lon=site.lon,
                    seed=sd,
                )
                if n_tot == "N256":
                    b_diag = inspector.inspect(_single_mfis_eval(base_cfg))
                    hyps = StructuralStrategyProposer(np.random.default_rng(sd), allow_tail_jepa_proposals=True).generate(
                        b_diag, base_cfg, generation=1
                    )
                    sc_vec = critic_real.score_hypotheses(b_diag, hyps)
                    for hc_p, sc_p in zip(hyps, sc_vec):
                        d_r = inspector.inspect(_single_mfis_eval(hc_p.config))
                        if math.isfinite(d_r.composite_objective):
                            pred_scores_oos.append(float(sc_p))
                            real_neg_obj_raw_oos.append(-float(d_r.composite_objective))
                            gated_obj = float(d_r.composite_objective) if d_r.passed_hard_gates else (100.0 + float(d_r.composite_objective))
                            real_neg_obj_gated_oos.append(-gated_obj)
                            real_safe_oos.append(bool(d_r.passed_hard_gates))

                last_hf_calls = 48
                for cell_key, allow_tj, use_cr in (
                    ("tail0_critic0_ucb", False, False),
                    ("tail1_critic0_ucb", True, False),
                    ("tail0_critic1_real", False, True),
                    ("tail1_critic1_real", True, True),
                ):
                    ag = GatedEvolutionaryAgent(
                        inspector=inspector,
                        use_jepa_critic=use_cr,
                        pretrain_critic=False,
                        critic=critic_real if use_cr else None,
                        allow_tail_jepa_proposals=allow_tj,
                        seed=sd,
                    )
                    ev_res = ag.evolve(base_cfg, _single_mfis_eval, n_generations=1, max_candidates_per_gen=2, seed_offsets=(0,))
                    r_oos = _single_mfis_eval(replace(ev_res["promoted_config"], seed=sd + 500))
                    d_oos = inspector.inspect(r_oos)
                    rep_o = r_oos["report"]
                    vs = max(float(rep_o.var_alpha), 0.0)
                    cs = max(float(rep_o.cvar_alpha), vs, 1e-4)
                    cells[cell_key]["sq_err"].append(float((float(rep_o.cvar_alpha) - true_cvar) ** 2))
                    cells[cell_key]["fz"].append(float(fissler_ziegel_score(vs, cs, y_ref, alpha=0.99, weights=w_ref)))
                    cells[cell_key]["i5_pass"].append(1.0 if d_oos.passed_hard_gates else 0.0)
                    cells[cell_key]["hf_calls"].append(float(r_oos["hf_calls"]))
                    if cell_key == "tail1_critic1_real":
                        last_hf_calls = max(int(r_oos["hf_calls"]), 24)

                r_mc = run_crude_mc_pipeline(
                    m_l0_anchor.pp_head, par_l0_cpu, l2, l3, asset, replace(base_cfg, seed=sd + 500), n_samples=last_hf_calls
                )
                rep_m = r_mc["report"]
                vm = max(float(rep_m.var_alpha), 0.0)
                cm = max(float(rep_m.cvar_alpha), vm, 1e-4)
                cells["matched_crude_mc"]["sq_err"].append(float((float(rep_m.cvar_alpha) - true_cvar) ** 2))
                cells["matched_crude_mc"]["fz"].append(float(fissler_ziegel_score(vm, cm, y_ref, alpha=0.99, weights=w_ref)))
                cells["matched_crude_mc"]["i5_pass"].append(1.0)
                cells["matched_crude_mc"]["hf_calls"].append(float(last_hf_calls))

        factorial_by_budget[n_tot] = {
            ck: {
                "cvar_rmse": round(float(math.sqrt(np.mean(cv["sq_err"]))), 5),
                "mean_oos_fz": round(float(np.mean(cv["fz"])), 5),
                "invariant_i5_pass_rate": round(float(np.mean(cv["i5_pass"])), 4),
                "mean_hf_calls": round(float(np.mean(cv["hf_calls"])), 1),
            }
            for ck, cv in cells.items()
        }

    rho_cr_gated, p_cr_gated = spearmanr(pred_scores_oos, real_neg_obj_gated_oos) if len(pred_scores_oos) >= 6 else (0.0, 1.0)
    rho_cr_raw, p_cr_raw = spearmanr(pred_scores_oos, real_neg_obj_raw_oos) if len(pred_scores_oos) >= 6 else (0.0, 1.0)
    auc_cr = _roc_auc_binary(np.asarray(real_safe_oos), np.asarray(pred_scores_oos))

    # ------------------------------------------------------------------
    # 4. Zero-Shot 752-Row Real-Spectrum IDA Transfer Check (l3_real_ground_truth.csv)
    # ------------------------------------------------------------------
    # Train MultiFidelityL3 + CrossLayerTailJEPA 100% on synthetic BSSA14+BJ08 (0 spectra.npz records!)
    theta_ida = AssetCapacityState(eta=0.18, alpha_pv=-0.10, damage=0.15, T1=0.60)
    tail_jepa_synth = get_pretrained_cross_layer_tail_jepa(
        l2, l3, theta_ida, high_fidelity_level=2, sigma_epistemic=0.18, n_pretrain=260, seed=202655
    )
    gt_path = ROOT / "results" / "l0_l3" / "roadmap_v2" / "l2" / "l3_real_ground_truth.csv"
    md_path = ROOT / "results" / "l0_l3" / "roadmap_v2" / "l2" / "accepted_records.csv"
    npz_path = ROOT / "results" / "l0_l3" / "roadmap_v2" / "l2" / "spectra.npz"

    gt_df = pd.read_csv(gt_path)
    md_df = pd.read_csv(md_path)
    z_npz = np.load(npz_path, allow_pickle=True)
    per_real = np.asarray(z_npz["periods"], dtype=np.float64)
    sab_real = np.asarray(z_npz["rotd50_g"], dtype=np.float64)
    rids = [str(x) for x in z_npz["record_id"]]
    rid_to_idx = {r: i for i, r in enumerate(rids)}
    md_by_rid = {str(row["record_id"]): row for _, row in md_df.iterrows()}

    j_t1 = int(np.argmin(np.abs(per_real - 0.60)))
    n_rows = len(gt_df)
    assert n_rows == 752, f"Expected all 94 x 8 = 752 real IDA rows, got {n_rows}"

    sa_mat = np.empty((n_rows, len(per_real)), dtype=np.float64)
    mags_r = np.empty(n_rows, dtype=np.float64)
    rhyps_r = np.empty(n_rows, dtype=np.float64)
    deps_r = np.empty(n_rows, dtype=np.float64)
    for idx_r, row in gt_df.iterrows():
        rid = str(row["record_id"])
        i_sp = rid_to_idx[rid]
        sa_t1_target = float(row["sa"])
        sa_mat[idx_r] = sab_real[i_sp] * (sa_t1_target / max(float(sab_real[i_sp, j_t1]), 1e-8))
        mrow = md_by_rid[rid]
        mags_r[idx_r] = float(mrow["mag"])
        rhyps_r[idx_r] = float(mrow["rhyp_km"])
        deps_r[idx_r] = max(float(mrow["ev_depth_km"]), 0.0)

    # Project real spectra onto analytical BSSA14+BJ08 standardized coordinates (zero fitting on real records!)
    mu_ln, sig_ln, _, _ = ergodic_crustal_gmm(mags_r, rhyps_r, periods=per_real, vs30=760.0, hypo_depth_km=deps_r)
    u_std = ((np.log(np.maximum(sa_mat, 1e-8)).T - mu_ln) / np.maximum(sig_ln, 1e-6)).T  # (752, 40)
    var_avg = max(float(l2.avg_mask_weights @ l2.R_bj @ l2.avg_mask_weights), 1e-12)
    eps_proj = (u_std @ l2.avg_mask_weights) / math.sqrt(var_avg)
    sd_cond = np.sqrt(np.clip(1.0 - l2.rho_avgsa ** 2, 1e-6, None))
    resid_cond = (u_std - np.outer(eps_proj, l2.rho_avgsa)) / sd_cond[None, :]
    z_gm_proj, _, _, _ = np.linalg.lstsq(l2.shape_basis, resid_cond.T, rcond=None)
    z_gm_proj = z_gm_proj.T  # (752, k_gm)

    lf_out = l3.evaluate(sa_mat, theta_ida, fidelity=0)
    y_lf_real = lf_out["loss"]
    pc_lf_real = lf_out["p_collapse"]
    ctx_real = tail_jepa_synth.build_context(
        mags_r, rhyps_r, np.zeros(n_rows), 0.18, eps_proj, z_gm_proj, y_lf_real, pc_lf_real
    )
    y_jepa_real = tail_jepa_synth.predict_control_variate(ctx_real, y_lf_real, pc_lf_real)

    coll_true = gt_df["collapsed"].to_numpy(dtype=bool)
    idr_true = gt_df["max_idr"].to_numpy(dtype=np.float64)
    # Archetype drift-to-collapse loss from roadmap_v2/l2/risk.py (d_ult = 0.014, atom 1.0 at collapse)
    y_true_ida = np.where(coll_true, 1.0, np.minimum(1.0, idr_true / 0.014))

    sp_lf, _ = spearmanr(y_lf_real, y_true_ida)
    sp_jp, _ = spearmanr(y_jepa_real, y_true_ida)
    pr_lf, _ = pearsonr(y_lf_real, y_true_ida)
    pr_jp, _ = pearsonr(y_jepa_real, y_true_ida)
    auc_lf = _roc_auc_binary(coll_true, y_lf_real)
    auc_jp = _roc_auc_binary(coll_true, y_jepa_real)
    rmse_lf = float(math.sqrt(np.mean((y_lf_real - y_true_ida) ** 2)))
    rmse_jp = float(math.sqrt(np.mean((y_jepa_real - y_true_ida) ** 2)))

    ida_transfer_summary = {
        "n_real_records": 94,
        "n_ida_rows_evaluated": int(n_rows),
        "n_real_records_seen_in_training": 0,
        "collapse_fraction_ground_truth": round(float(coll_true.mean()), 4),
        "lf_surrogate_spearman_rho": round(float(sp_lf), 5),
        "cross_layer_tail_jepa_spearman_rho": round(float(sp_jp), 5),
        "lf_surrogate_pearson_r": round(float(pr_lf), 5),
        "cross_layer_tail_jepa_pearson_r": round(float(pr_jp), 5),
        "lf_surrogate_collapse_roc_auc": round(float(auc_lf), 5),
        "cross_layer_tail_jepa_collapse_roc_auc": round(float(auc_jp), 5),
        "lf_surrogate_loss_rmse": round(rmse_lf, 5),
        "cross_layer_tail_jepa_loss_rmse": round(rmse_jp, 5),
    }

    return {
        "provenance": compute_stage3_provenance(),
        "runtime_s": round(time.time() - t0, 2),
        "AC1_multihorizon_action_divergence_feasible_cap": ac1_out,
        "AC2_quadrature_martingale_voi_phase_plane": {
            "cvar_cap": cap_ac2,
            "n_grid_points": len(phase_rows),
            "n_positive_shm_net_voi_points_ru": sum(1 for r in phase_rows if r["inspect_shm_optimal_ru"]),
            "n_positive_visual_net_voi_points_ru": sum(1 for r in phase_rows if r["inspect_visual_optimal_ru"]),
            "max_shm_net_voi_ru": max(r["ru_exact_shm_net_voi"] for r in phase_rows),
            "max_visual_net_voi_ru": max(r["ru_exact_visual_net_voi"] for r in phase_rows),
            "max_shm_switch_prob_ru": max(r["ru_exact_shm_switch_prob"] for r in phase_rows),
            "max_abs_gross_voi_when_switch_prob_zero": max_zero_sw_gvoi,
            "max_martingale_err_damage": max(r["martingale_err_damage"] for r in phase_rows),
            "grid": phase_rows,
        },
        "AC3_real_mfis_critic_and_2x2_factorial": {
            "real_mfis_offline_pretrain": pretrain_stats,
            "n_oos_counterfactual_proposals": len(pred_scores_oos),
            "critic_spearman_rho_vs_gate_penalized_neg_objective": round(float(rho_cr_gated), 5),
            "critic_spearman_p_gate_penalized": float(p_cr_gated),
            "critic_spearman_rho_vs_raw_ungated_neg_objective": round(float(rho_cr_raw), 5),
            "critic_spearman_p_raw_ungated": float(p_cr_raw),
            "critic_safety_gate_roc_auc": round(float(auc_cr), 5),
            "single_evaluator_2x2_factorial": factorial_by_budget,
        },
        "zero_shot_752row_real_spectrum_ida_transfer": ida_transfer_summary,
    }


# ---------------------------------------------------------------------------
# L0 Benchmark Orchestrator (Controls, 2016-2018 Dev, 6 Contiguous 1998-2015 Folds, Exploratory Look #2)
# ---------------------------------------------------------------------------

def run_stage3_l0_benchmarks(
    suites: list[str],
    device_str: str,
    n_seeds: int,
    epochs_stage1: int,
    epochs_readout: int,
    out_path: Path,
    pre2019_only: bool = False,
    smoke_cpu: bool = False,
    ca_catalog_path: Path | None = None,
    ca_blind_path: Path | None = None,
    italy_blind_path: Path | None = None,
    gate_bc_baseline_path: Path | None = None,
) -> dict[str, Any]:
    if pre2019_only and "gatec_look2_exploratory" in suites:
        raise ValueError("--pre2019-only forbids running gatec_look2_exploratory (post-2018 splits blocked).")

    dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    master_t0 = time.time()
    prov = compute_stage3_provenance()
    if gate_bc_baseline_path is not None:
        prov["gate_bc_baseline_ref"] = str(gate_bc_baseline_path)
    out_report: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "governance_mode": "option_b_pre2019_only" if pre2019_only else "option_a_exploratory_push_held",
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "n_seeds": n_seeds,
        "epochs_stage1": epochs_stage1,
        "epochs_readout": epochs_readout,
        "smoke_cpu": smoke_cpu,
        "provenance": prov,
    }

    # 1. Synthetic Controls (PLAN_GATE_C_AMENDMENT.md §4 Verbatim Decision Rules)
    if "controls" in suites:
        print("\n--- [STAGE 3 CONTROLS] Neg-M20, Drift-M20, Pos-C3+ (PLAN_GATE_C_AMENDMENT.md §4) ---", flush=True)
        tr_d = rolling_dates(
            datetime(2014 if smoke_cpu else 2006, 1, 1, tzinfo=timezone.utc),
            datetime(2018, 11, 20, tzinfo=timezone.utc),
            28.0 if smoke_cpu else 14.0,
        )
        te_d = rolling_dates(
            datetime(2019, 1, 1, tzinfo=timezone.utc),
            datetime(2020 if smoke_cpu else 2024, 11, 20, tzinfo=timezone.utc),
            28.0 if smoke_cpu else 14.0,
        )
        te_days = np.array([(t - sim_etas.T0).total_seconds() / 86400.0 for t in te_d], dtype=np.float64)

        ev_neg = simulate_neg_m20_stationary(2026)
        ev_drift = apply_subthreshold_completeness_drift(ev_neg, seed=2026)
        c3_tup, c3_meta = sim_etas.simulate_c3_multiscale_aniso(2026)
        rng_d = np.random.default_rng(2029)
        ev_c3 = [
            EarthquakeEvent(sim_etas.T0 + timedelta(days=float(t)), float(la), float(lo), float(rng_d.uniform(2.0, 15.0)), float(mg), f"c3_{i}")
            for i, (t, la, lo, mg) in enumerate(c3_tup)
        ]
        if smoke_cpu:
            t_smoke_min = datetime(2015, 1, 1, tzinfo=timezone.utc)
            tr_d = rolling_dates(datetime(2017, 1, 1, tzinfo=timezone.utc), datetime(2018, 11, 20, tzinfo=timezone.utc), 56.0)
            te_d = rolling_dates(datetime(2019, 1, 1, tzinfo=timezone.utc), datetime(2019, 8, 20, tzinfo=timezone.utc), 56.0)
            te_days = np.array([(t - sim_etas.T0).total_seconds() / 86400.0 for t in te_d], dtype=np.float64)
            ev_neg = [e for e in ev_neg if e.time >= t_smoke_min]
            ev_drift = [e for e in ev_drift if e.time >= t_smoke_min]
            ev_c3 = [e for e in ev_c3 if e.time >= t_smoke_min]

        controls_out: dict[str, Any] = {}
        ctrl_cutoff = sim_etas.T0 + timedelta(days=float(sim_etas.T_DAYS))
        for c_name, ev_list in (
            ("Neg_M20_stationary", ev_neg),
            ("Drift_M20_completeness", ev_drift),
            ("Pos_C3_plus", ev_c3),
        ):
            t_c = time.time()
            bnd = build_split_ssl_and_b1_bundle(
                ev_list, tr_d, {"H7": (7.0, te_d)}, CA_BOX, eval_cutoff_utc=ctrl_cutoff
            )
            or_scores = None
            if c_name == "Pos_C3_plus":
                or_raw = sim_etas.compute_c3_exact_oracle_rates(c3_meta, te_days, horizon_days=7.0)
                or_scores = {k: score_forecast(v, bnd["horizons"]["H7"]["obs_eval"], bnd["horizons"]["H7"]["base"]) for k, v in or_raw.items()}
            s_runs = []
            for s in range(n_seeds):
                sr = train_seed_shared_ssl_and_readouts(
                    bnd, s, epochs_stage1, epochs_readout, dev, return_artifacts=(c_name == "Pos_C3_plus" and s == 0)
                )
                s_runs.append(sr["horizons"]["H7"])
                print(
                    f"  [{c_name} s={s}] a_ssl={s_runs[-1]['a_ssl']['ig_per_event']:.4f} "
                    f"a_0={s_runs[-1]['a_0']['ig_per_event']:.4f} B1_ml={bnd['horizons']['H7']['etas_eval']['b1_ml_m20']['score']['ig_per_event']:.4f}",
                    flush=True,
                )
            controls_out[c_name] = summarize_stage3_horizon(s_runs, bnd["horizons"]["H7"], oracle_scores=or_scores)
            controls_out[c_name]["runtime_s"] = round(time.time() - t_c, 2)
            if c_name == "Pos_C3_plus":
                controls_out[c_name]["probes_seed0"] = evaluate_hp1_hp2_probes(bnd, "H7", s_runs[0])

        neg_ci = controls_out["Neg_M20_stationary"]["comparisons"]["a_ssl_vs_B1_ml_m20"]["joint_window_seed_block_ci95"]
        drf_ci = controls_out["Drift_M20_completeness"]["comparisons"]["a_ssl_vs_B1_ml_m20"]["joint_window_seed_block_ci95"]
        pos_ci = controls_out["Pos_C3_plus"]["comparisons"]["a_ssl_vs_B1_ml_m20"]["joint_window_seed_block_ci95"]
        pos_a0_ci = controls_out["Pos_C3_plus"]["comparisons"]["a_ssl_vs_a_0_no_jepa"]["joint_window_seed_block_ci95"]
        controls_out["plan_gate_c_amendment_sec4_verdicts"] = {
            "neg_m20_a_ssl_minus_B1_95ci_includes_zero": bool(neg_ci[0] <= 0.0 <= neg_ci[1]),
            "drift_m20_a_ssl_minus_B1_95ci_includes_zero": bool(drf_ci[0] <= 0.0 <= drf_ci[1]),
            "pos_c3_a_ssl_minus_B1_95ci_above_zero": bool(pos_ci[0] > 0.0),
            "pos_c3_a_ssl_minus_a0_95ci_above_zero": bool(pos_a0_ci[0] > 0.0),
        }
        controls_out["plan_gate_c_amendment_sec4_verdicts"]["all_sec4_controls_passed"] = all(
            v for k, v in controls_out["plan_gate_c_amendment_sec4_verdicts"].items() if k != "pos_c3_a_ssl_minus_a0_95ci_above_zero"
        )
        out_report["controls"] = controls_out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")

    ca_csv = (ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv") if ca_catalog_path is None else ca_catalog_path
    selected_readout_mode = "frozen_linear_residual"

    # 2. Pre-2019 California Dev Split (1984-2015 -> 2016-2018, strictly < 2019-01-01)
    if "ca_dev_2016_2018" in suites:
        print("\n--- [STAGE 3 CA DEV] 1984-2015 Train -> 2016-2018 Validation (< 2019-01-01) ---", flush=True)
        dev_cutoff = datetime(2019, 1, 1, tzinfo=timezone.utc)
        ev_pre19 = load_csv_events_strict_cutoff(
            ca_csv, cutoff_utc=dev_cutoff, min_mag=2.0, box=CA_BOX
        )
        assert all(e.time < dev_cutoff for e in ev_pre19)
        tr_start_yr = 2015 if smoke_cpu else 1984
        if smoke_cpu:
            ev_pre19 = [e for e in ev_pre19 if e.time >= datetime(2014, 6, 1, tzinfo=timezone.utc)]
        tr_ca = rolling_dates(
            datetime(tr_start_yr, 1, 1, tzinfo=timezone.utc),
            datetime(2015, 11, 20, tzinfo=timezone.utc),
            56.0 if smoke_cpu else 14.0,
        )
        val_end = datetime(2016, 6, 20, tzinfo=timezone.utc) if smoke_cpu else datetime(2018, 11, 20, tzinfo=timezone.utc)
        val_h1 = rolling_dates(datetime(2016, 1, 1, tzinfo=timezone.utc), val_end, 14.0 if smoke_cpu else 3.5)
        val_h7 = rolling_dates(datetime(2016, 1, 1, tzinfo=timezone.utc), val_end, 14.0 if smoke_cpu else 7.0)

        bnd_dev = build_split_ssl_and_b1_bundle(
            ev_pre19, tr_ca, {"H1": (1.0, val_h1), "H7": (7.0, val_h7)}, CA_BOX, eval_cutoff_utc=dev_cutoff
        )

        # Dev-only readout comparison on seed 0 (settled strictly on <2019 validation per Rule 2!)
        sr_froz0 = train_seed_shared_ssl_and_readouts(
            bnd_dev, 0, epochs_stage1, epochs_readout, dev, readout_mode="frozen_linear_residual", return_artifacts=True
        )
        sr_prox0 = train_seed_shared_ssl_and_readouts(
            bnd_dev, 0, epochs_stage1, epochs_readout, dev, readout_mode="ema_proximal_finetune", skip_a0=True, return_artifacts=False
        )
        mean_froz = 0.5 * (
            sr_froz0["horizons"]["H1"]["a_ssl"]["ig_per_event"] + sr_froz0["horizons"]["H7"]["a_ssl"]["ig_per_event"]
        )
        mean_prox = 0.5 * (
            sr_prox0["horizons"]["H1"]["a_ssl"]["ig_per_event"] + sr_prox0["horizons"]["H7"]["a_ssl"]["ig_per_event"]
        )
        selected_readout_mode = "ema_proximal_finetune" if (mean_prox > mean_froz + 0.002) else "frozen_linear_residual"

        dev_runs: dict[str, list[dict[str, Any]]] = {"H1": [], "H7": []}
        seed0_art_h7 = sr_froz0["horizons"]["H7"]
        for s in range(n_seeds):
            if s == 0 and selected_readout_mode == "frozen_linear_residual":
                sr = sr_froz0
            else:
                sr = train_seed_shared_ssl_and_readouts(
                    bnd_dev, s, epochs_stage1, epochs_readout, dev, readout_mode=selected_readout_mode, return_artifacts=(s == 0)
                )
                if s == 0:
                    seed0_art_h7 = sr["horizons"]["H7"]
            for ht in ("H1", "H7"):
                dev_runs[ht].append(sr["horizons"][ht])

        out_report["ca_dev_2016_2018"] = {
            "split": "train_1984_2015_val_2016_2018_strictly_pre_2019",
            "dev_readout_ablation_seed0": {
                "frozen_linear_residual_mean_ig": round(mean_froz, 5),
                "ema_proximal_finetune_mean_ig": round(mean_prox, 5),
                "selected_readout_mode_for_cv": selected_readout_mode,
            },
            "horizons": {
                ht: summarize_stage3_horizon(dev_runs[ht], bnd_dev["horizons"][ht]) for ht in ("H1", "H7")
            },
            "probes_H7_seed0": evaluate_hp1_hp2_probes(bnd_dev, "H7", seed0_art_h7),
            "AC4_continuous_realized_portfolio_H7": {
                "ca_10site_portfolio": evaluate_continuous_realized_ac4_and_hp3(
                    bnd_dev, "H7", seed0_art_h7, list(CALIFORNIA_10SITE_PORTFOLIO), evaluate_hp3=False
                ),
                "fault_corridor_portfolio": evaluate_continuous_realized_ac4_and_hp3(
                    bnd_dev, "H7", seed0_art_h7, list(FAULT_CORRIDOR_PORTFOLIO), evaluate_hp3=True
                ),
            },
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")

    # 3. All 6 Contiguous, Non-Overlapping 3-Year California Rolling-Origin Folds (1998-2015)
    if "ca_rolling_1998_2015" in suites:
        print("\n--- [STAGE 3 CA ROLLING CV] All 6 Contiguous 3-Year Folds Across 1998-2015 ---", flush=True)
        fold_specs = CONTIGUOUS_CA_3YR_FOLDS[:2] if smoke_cpu else CONTIGUOUS_CA_3YR_FOLDS
        folds_out: dict[str, Any] = {}
        pooled_acc: dict[str, dict[str, list[Any]]] = {
            ht: {
                "n_w": [],
                "ll_ssl": [],
                "ll_a0": [],
                "ll_cm20": [],
                "ll_b1": [],
                "ll_b0": [],
                "b1_pred": [],
                "r_ssl": [],
                "r_a0": [],
                "r_b1": [],
                "r_b0": [],
                "ev_bins": [],
            }
            for ht in ("H1", "H7")
        }
        win_offset = {"H1": 0, "H7": 0}
        for f_name, y_start, y_end in fold_specs:
            t_f0 = time.time()
            fold_eval_cutoff = datetime(y_end, 1, 1, tzinfo=timezone.utc)
            ev_fold = load_csv_events_strict_cutoff(ca_csv, cutoff_utc=fold_eval_cutoff, min_mag=2.0, box=CA_BOX)
            assert all(e.time < fold_eval_cutoff for e in ev_fold)

            tr_start_f = max(1984, y_start - 2) if smoke_cpu else 1984
            if smoke_cpu:
                ev_fold = [e for e in ev_fold if e.time >= datetime(max(1982, tr_start_f - 2), 1, 1, tzinfo=timezone.utc)]
            tr_dates_f = rolling_dates(
                datetime(tr_start_f, 1, 1, tzinfo=timezone.utc),
                datetime(y_start - 1, 11, 20, tzinfo=timezone.utc),
                56.0 if smoke_cpu else 14.0,
            )
            ev_end_dt = datetime(y_start, 6, 20, tzinfo=timezone.utc) if smoke_cpu else datetime(y_end - 1, 12, 20, tzinfo=timezone.utc)
            ev_h1 = rolling_dates(datetime(y_start, 1, 1, tzinfo=timezone.utc), ev_end_dt, 14.0 if smoke_cpu else 3.5)
            ev_h7 = rolling_dates(datetime(y_start, 1, 1, tzinfo=timezone.utc), ev_end_dt, 14.0 if smoke_cpu else 7.0)

            bnd_f = build_split_ssl_and_b1_bundle(
                ev_fold, tr_dates_f, {"H1": (1.0, ev_h1), "H7": (7.0, ev_h7)}, CA_BOX, eval_cutoff_utc=fold_eval_cutoff
            )
            f_runs: dict[str, list[dict[str, Any]]] = {"H1": [], "H7": []}
            art0_h7 = None
            for s in range(n_seeds):
                sr = train_seed_shared_ssl_and_readouts(
                    bnd_f, s, epochs_stage1, epochs_readout, dev, readout_mode=selected_readout_mode, return_artifacts=(s == 0)
                )
                if s == 0:
                    art0_h7 = sr["horizons"]["H7"]
                for ht in ("H1", "H7"):
                    f_runs[ht].append(sr["horizons"][ht])

            fold_h_sum = {ht: summarize_stage3_horizon(f_runs[ht], bnd_f["horizons"][ht]) for ht in ("H1", "H7")}
            assert art0_h7 is not None
            folds_out[f_name] = {
                "train_period": f"1984-01-01 -> {y_start}-01-01",
                "eval_period": f"{y_start}-01-01 -> {y_end}-01-01",
                "runtime_s": round(time.time() - t_f0, 2),
                "horizons": fold_h_sum,
                "probes_H7_seed0": evaluate_hp1_hp2_probes(bnd_f, "H7", art0_h7),
                "AC4_fault_corridor_portfolio_H7": evaluate_continuous_realized_ac4_and_hp3(
                    bnd_f, "H7", art0_h7, list(FAULT_CORRIDOR_PORTFOLIO), evaluate_hp3=False
                ),
            }
            for ht in ("H1", "H7"):
                pw = fold_h_sum[ht]["per_window"]
                f_runs_sorted = sorted(f_runs[ht], key=lambda r: r["seed"])
                n_w_fold = len(pw["n_w"])
                w_off = win_offset[ht]
                pooled_acc[ht]["n_w"].append(np.asarray(pw["n_w"], dtype=np.float64))
                pooled_acc[ht]["b1_pred"].append(np.asarray(pw["b1_pred_total_w"], dtype=np.float64))
                pooled_acc[ht]["ll_ssl"].append(np.asarray(pw["ll_a_ssl_per_seed"], dtype=np.float64))
                pooled_acc[ht]["ll_a0"].append(np.asarray(pw["ll_a_0_per_seed"], dtype=np.float64))
                pooled_acc[ht]["ll_cm20"].append(np.asarray(pw["ll_c_m20_per_seed"], dtype=np.float64))
                pooled_acc[ht]["ll_b1"].append(np.asarray(pw["ll_B1_ml_w"], dtype=np.float64)[None, :])
                pooled_acc[ht]["ll_b0"].append(np.asarray(pw["ll_B0_ml_w"], dtype=np.float64)[None, :])
                pooled_acc[ht]["r_ssl"].append(np.stack([r["rates_a_ssl"] for r in f_runs_sorted], axis=0))
                pooled_acc[ht]["r_a0"].append(np.stack([r["rates_a_0"] for r in f_runs_sorted], axis=0))
                pooled_acc[ht]["r_b1"].append(bnd_f["horizons"][ht]["etas_eval"]["b1_ml_m20"]["rates"])
                pooled_acc[ht]["r_b0"].append(bnd_f["horizons"][ht]["etas_eval"]["b0_ml_m28"]["rates"])
                pooled_acc[ht]["ev_bins"].extend(
                    [(w_i + w_off, c_i, m_i) for (w_i, c_i, m_i) in bnd_f["horizons"][ht]["event_bins"]]
                )
                win_offset[ht] += n_w_fold
            print(
                f"  [{f_name}] H1 a_ssl-B1={fold_h_sum['H1']['comparisons']['a_ssl_vs_B1_ml_m20']['delta_ig_per_event']:+.4f} "
                f"H7 a_ssl-B1={fold_h_sum['H7']['comparisons']['a_ssl_vs_B1_ml_m20']['delta_ig_per_event']:+.4f} "
                f"(M>=4.5 obs={fold_h_sum['H7']['n_realized_m45_events']})",
                flush=True,
            )

        pooled_summary: dict[str, Any] = {}
        for ht in ("H1", "H7"):
            nw_cat = np.concatenate(pooled_acc[ht]["n_w"])
            b1p_cat = np.concatenate(pooled_acc[ht]["b1_pred"])
            l_ssl = np.concatenate(pooled_acc[ht]["ll_ssl"], axis=1)
            l_a0 = np.concatenate(pooled_acc[ht]["ll_a0"], axis=1)
            l_c = np.concatenate(pooled_acc[ht]["ll_cm20"], axis=1)
            l_b1 = np.concatenate(pooled_acc[ht]["ll_b1"], axis=1)
            l_b0 = np.concatenate(pooled_acc[ht]["ll_b0"], axis=1)
            r_ssl_cat = np.concatenate(pooled_acc[ht]["r_ssl"], axis=1)
            r_a0_cat = np.concatenate(pooled_acc[ht]["r_a0"], axis=1)
            r_b1_cat = np.concatenate(pooled_acc[ht]["r_b1"], axis=0)
            r_b0_cat = np.concatenate(pooled_acc[ht]["r_b0"], axis=0)
            ev_bins_cat = pooled_acc[ht]["ev_bins"]

            pt_b1, lo_b1, hi_b1 = joint_window_seed_block_bootstrap_ci(l_ssl, l_b1, nw_cat, block_len=4, n_boot=10000)
            pt_a0, lo_a0, hi_a0 = joint_window_seed_block_bootstrap_ci(l_ssl, l_a0, nw_cat, block_len=4, n_boot=10000)
            pt_a0_b1, lo_a0_b1, hi_a0_b1 = joint_window_seed_block_bootstrap_ci(l_a0, l_b1, nw_cat, block_len=4, n_boot=10000)
            pt_c, lo_c, hi_c = joint_window_seed_block_bootstrap_ci(l_ssl, l_c, nw_cat, block_len=4, n_boot=10000)
            pt_b0, lo_b0, hi_b0 = joint_window_seed_block_bootstrap_ci(l_ssl, l_b0, nw_cat, block_len=4, n_boot=10000)
            pt_b1_b0, lo_b1_b0, hi_b1_b0 = joint_window_seed_block_bootstrap_ci(l_b1, l_b0, nw_cat, block_len=4, n_boot=10000)

            q75_p = float(np.quantile(b1p_cat, 0.75))
            act_p = b1p_cat >= q75_p
            act_pt, act_lo, act_hi = joint_window_seed_block_bootstrap_ci(
                l_ssl[:, act_p], l_b1[:, act_p], nw_cat[act_p], block_len=4, n_boot=10000
            )
            qui_pt, qui_lo, qui_hi = joint_window_seed_block_bootstrap_ci(
                l_ssl[:, ~act_p], l_b1[:, ~act_p], nw_cat[~act_p], block_len=4, n_boot=10000
            )
            pooled_summary[ht] = {
                "n_pooled_windows": int(len(nw_cat)),
                "n_pooled_target_events": float(nw_cat.sum()),
                "a_ssl_minus_B1_ml_m20": {
                    "delta_ig": pt_b1,
                    "ci95": [lo_b1, hi_b1],
                    "rhoades_per_earthquake_w_test": rhoades_per_earthquake_w_test(r_ssl_cat, r_b1_cat, ev_bins_cat),
                },
                "a_ssl_minus_a_0_no_jepa": {
                    "delta_ig": pt_a0,
                    "ci95": [lo_a0, hi_a0],
                    "rhoades_per_earthquake_w_test": rhoades_per_earthquake_w_test(r_ssl_cat, r_a0_cat, ev_bins_cat),
                },
                "a_0_minus_B1_ml_m20": {
                    "delta_ig": pt_a0_b1,
                    "ci95": [lo_a0_b1, hi_a0_b1],
                    "rhoades_per_earthquake_w_test": rhoades_per_earthquake_w_test(r_a0_cat, r_b1_cat, ev_bins_cat),
                },
                "a_ssl_minus_c_m20": {"delta_ig": pt_c, "ci95": [lo_c, hi_c]},
                "a_ssl_minus_B0_ml_m28": {
                    "delta_ig": pt_b0,
                    "ci95": [lo_b0, hi_b0],
                    "rhoades_per_earthquake_w_test": rhoades_per_earthquake_w_test(r_ssl_cat, r_b0_cat, ev_bins_cat),
                },
                "B1_ml_m20_minus_B0_ml_m28": {
                    "delta_ig": pt_b1_b0,
                    "ci95": [lo_b1_b0, hi_b1_b0],
                    "rhoades_per_earthquake_w_test": rhoades_per_earthquake_w_test(r_b1_cat, r_b0_cat, ev_bins_cat),
                },
                "causal_b1_active_quartile": {"n_windows": int(act_p.sum()), "n_events": float(nw_cat[act_p].sum()), "delta_ig": act_pt, "ci95": [act_lo, act_hi]},
                "causal_b1_quiet_three_quartiles": {"n_windows": int((~act_p).sum()), "n_events": float(nw_cat[~act_p].sum()), "delta_ig": qui_pt, "ci95": [qui_lo, qui_hi]},
            }

        out_report["ca_rolling_origin_1998_2015"] = {
            "fold_selection_rule": "all_6_contiguous_non_overlapping_3yr_folds_zero_cherry_picking",
            "readout_mode": selected_readout_mode,
            "pooled_across_all_folds": pooled_summary,
            "folds": folds_out,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")

    # 4. Optional Single-Pass Exploratory Look #2 From-Scratch Disambiguation (CA 2024-2026 & Italy 2018-2025)
    if "gatec_look2_exploratory" in suites:
        print("\n--- [STAGE 3 EXPLORATORY LOOK #2] From-Scratch CA 2024-2026 & CSEP Italy 2018-2025 ---", flush=True)
        look2_out: dict[str, Any] = {
            "governance_label": "exploratory_look2_from_scratch_disambiguation_not_first_look_blind",
        }
        # Suite A: Prospective CA 2024-04-01 -> 2026-03-30 (hard cutoff 2024-04-01 during training -> 0d spillover!)
        ca26_cutoff = datetime(2026, 3, 31, tzinfo=timezone.utc)
        ev_ca_2026 = load_merged_prospective_ca_strict_cutoff(
            cutoff_utc=ca26_cutoff,
            min_mag=2.0,
            ca_catalog_path=ca_catalog_path,
            ca_blind_path=ca_blind_path,
        )
        if smoke_cpu:
            ev_ca_2026 = [e for e in ev_ca_2026 if e.time >= datetime(2022, 6, 1, tzinfo=timezone.utc)]
        tr_ca24 = rolling_dates(
            datetime(2023 if smoke_cpu else 1984, 1, 1, tzinfo=timezone.utc),
            datetime(2024, 3, 24, tzinfo=timezone.utc),
            56.0 if smoke_cpu else 14.0,
        )
        te_ca24_end = datetime(2024, 8, 30, tzinfo=timezone.utc) if smoke_cpu else datetime(2026, 3, 23, tzinfo=timezone.utc)
        te_ca24_h1 = rolling_dates(datetime(2024, 4, 1, tzinfo=timezone.utc), te_ca24_end, 14.0 if smoke_cpu else 3.5)
        te_ca24_h7 = rolling_dates(datetime(2024, 4, 1, tzinfo=timezone.utc), te_ca24_end, 14.0 if smoke_cpu else 7.0)
        bnd_ca24 = build_split_ssl_and_b1_bundle(
            ev_ca_2026, tr_ca24, {"H1": (1.0, te_ca24_h1), "H7": (7.0, te_ca24_h7)}, CA_BOX, eval_cutoff_utc=ca26_cutoff
        )
        runs_ca24: dict[str, list[dict[str, Any]]] = {"H1": [], "H7": []}
        for s in range(n_seeds):
            sr = train_seed_shared_ssl_and_readouts(bnd_ca24, s, epochs_stage1, epochs_readout, dev, readout_mode=selected_readout_mode)
            for ht in ("H1", "H7"):
                runs_ca24[ht].append(sr["horizons"][ht])
        look2_out["prospective_california_2024_2026_exploratory_look2"] = {
            ht: summarize_stage3_horizon(runs_ca24[ht], bnd_ca24["horizons"][ht]) for ht in ("H1", "H7")
        }

        # Suite B: Out-of-Region CSEP Italy 2018-01-01 -> 2025-12-20 (trained 100% from scratch on 2005-2017)
        it_csv = (ROOT / "experiments" / "blind_2026" / "italy_ingv_2005_2025_m18_blind.csv") if italy_blind_path is None else italy_blind_path
        if it_csv.exists():
            it_cutoff = datetime(2025, 12, 28, tzinfo=timezone.utc)
            ev_it = load_csv_events_strict_cutoff(
                it_csv, cutoff_utc=it_cutoff, min_mag=2.0, box=ITALY_BOX
            )
            if smoke_cpu:
                ev_it = [e for e in ev_it if e.time >= datetime(2014, 1, 1, tzinfo=timezone.utc)]
            tr_it = rolling_dates(
                datetime(2016 if smoke_cpu else 2005, 1, 1, tzinfo=timezone.utc),
                datetime(2017, 12, 20, tzinfo=timezone.utc),
                56.0 if smoke_cpu else 14.0,
            )
            te_it_end = datetime(2018, 6, 20, tzinfo=timezone.utc) if smoke_cpu else datetime(2025, 12, 13, tzinfo=timezone.utc)
            te_it_h1 = rolling_dates(datetime(2018, 1, 1, tzinfo=timezone.utc), te_it_end, 14.0 if smoke_cpu else 3.5)
            te_it_h7 = rolling_dates(datetime(2018, 1, 1, tzinfo=timezone.utc), te_it_end, 14.0 if smoke_cpu else 7.0)
            bnd_it = build_split_ssl_and_b1_bundle(
                ev_it, tr_it, {"H1": (1.0, te_it_h1), "H7": (7.0, te_it_h7)}, ITALY_BOX, eval_cutoff_utc=it_cutoff
            )
            runs_it: dict[str, list[dict[str, Any]]] = {"H1": [], "H7": []}
            for s in range(n_seeds):
                sr = train_seed_shared_ssl_and_readouts(bnd_it, s, epochs_stage1, epochs_readout, dev, readout_mode=selected_readout_mode)
                for ht in ("H1", "H7"):
                    runs_it[ht].append(sr["horizons"][ht])
            look2_out["csep_italy_2018_2025_exploratory_look2"] = {
                ht: summarize_stage3_horizon(runs_it[ht], bnd_it["horizons"][ht]) for ht in ("H1", "H7")
            }
        out_report["gatec_look2_exploratory"] = look2_out

    out_report["total_runtime_s"] = round(time.time() - master_t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(f"\n=== [STAGE 3 COMPLETE] wrote {out_path} ({out_report['total_runtime_s']}s) ===", flush=True)
    return out_report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 3 PR #5-Reconciled From-Scratch Benchmark Runner")
    ap.add_argument(
        "--suite",
        type=str,
        default="l2l5_cpu",
        help="Comma-separated suites: l2l5_cpu, controls, ca_dev_2016_2018, ca_rolling_1998_2015, gatec_look2_exploratory, full_exploratory_l0, pre2019_l0",
    )
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--epochs-stage1", type=int, default=18)
    ap.add_argument("--epochs-readout", type=int, default=16)
    ap.add_argument("--ac3-reps", type=int, default=3)
    ap.add_argument("--pre2019-only", action="store_true", help="Hard-block opening any >=2019 CA or Italy split (Option B)")
    ap.add_argument("--smoke-cpu", action="store_true", help="Fast local CPU smoke verification of L0 pipeline")
    ap.add_argument("--ca-catalog", type=str, default=None, help="Optional path to 1981-2024 CA M>=2.0 catalog CSV")
    ap.add_argument("--ca-blind", type=str, default=None, help="Optional path to 2021-2026 CA M>=1.8 prospective catalog CSV")
    ap.add_argument("--italy-blind", type=str, default=None, help="Optional path to 2005-2025 INGV Italy M>=1.8 catalog CSV")
    ap.add_argument("--gate-bc-baseline", type=str, default=None, help="Optional path to pinned gate_bc_etas_eval#baseline JSON")
    ap.add_argument("--out", type=str, default="results/stage3_l2l5_physics_and_probes.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    raw_suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    expanded: list[str] = []
    for s in raw_suites:
        if s == "full_exploratory_l0":
            expanded.extend(["controls", "ca_dev_2016_2018", "ca_rolling_1998_2015", "gatec_look2_exploratory"])
        elif s == "pre2019_l0":
            expanded.extend(["controls", "ca_dev_2016_2018", "ca_rolling_1998_2015"])
        else:
            expanded.append(s)

    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = ROOT / out_p

    if expanded == ["l2l5_cpu"]:
        res = run_stage3_l2l5_cpu_suite(n_reps_ac3=args.ac3_reps)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"=== [STAGE 3 L2-L5 CPU SUITE COMPLETE] wrote {out_p} ({res['runtime_s']}s) ===", flush=True)
        return

    l0_suites = [s for s in expanded if s != "l2l5_cpu"]
    n_seeds = 2 if args.smoke_cpu else args.seeds
    ep1 = 2 if args.smoke_cpu else args.epochs_stage1
    ep2 = 2 if args.smoke_cpu else args.epochs_readout
    dev_eff = "cpu" if args.smoke_cpu else args.device

    def _opt_path(s: str | None) -> Path | None:
        if not s:
            return None
        p = Path(s)
        return p if p.is_absolute() else (ROOT / p)

    rep = run_stage3_l0_benchmarks(
        suites=l0_suites,
        device_str=dev_eff,
        n_seeds=n_seeds,
        epochs_stage1=ep1,
        epochs_readout=ep2,
        out_path=out_p,
        pre2019_only=args.pre2019_only,
        smoke_cpu=args.smoke_cpu,
        ca_catalog_path=_opt_path(args.ca_catalog),
        ca_blind_path=_opt_path(args.ca_blind),
        italy_blind_path=_opt_path(args.italy_blind),
        gate_bc_baseline_path=_opt_path(args.gate_bc_baseline),
    )
    if "l2l5_cpu" in expanded:
        rep["l2l5_physics_and_probes"] = run_stage3_l2l5_cpu_suite(n_reps_ac3=1 if args.smoke_cpu else args.ac3_reps)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
