"""Stage 4, Track A Benchmark Runner: Residual-Target JEPA Nested in Repaired ETAS.

Implements ``critique/STAGE4_TRACK_A_PREREGISTRATION.md`` (§1-§11) verbatim:
  - ``--stage step_a1_gates``: Diagnostic A1.0 (5 STAI-censored ETAS simulations) + Gate 1
    (>= 4 dispersed multi-starts, ||grad_proj||_inf <= 1e-4, Delta_alpha <= 0.02, Delta_n <= 0.01,
    no box bound hit, n_max=0.99 non-binding n_hat < 0.985 on 1981-1991 and 1984-2009) + Gate 2
    (7d IG >= B_fixed on 1992-1997 and 2016-2018, plus 30d post-M>=6.5 LL >= B_fixed on 1992-1997)
    across Candidates 1A (primary (0.02, 25) + sensitivity (0.05, 10)), 1B (+ fitted (d0, fd)),
    and Fallback 1C (B_fixed).
  - ``--stage step_a2_a3_dev``: Backbone-residual Disjoint-Block JEPA scale nomination
    (``a_jepa_single`` vs ``a_jepa_multi``) + ``AnchoredProximalShrinkage`` (``> 1.0 SE`` OOF
    damping gate) strictly on development simulations (seeds 2026-2033), 1992-1997 CA, and
    2016-2018 CA (trained strictly on 1984-2009).
  - ``--stage step_a4_ca_1998_2009``: Locked post-Push-B_A single-pass retrospective validation
    across the four 3-year folds 1998-2009 for Y in {2, 4, 8, 16} (scale contrast at Y in {2, 4, 8},
    attribution arms at Y = 4, 8 seeds). Never labelled blind or confirmed.
  - ``--stage step_a5_external_sim``: Locked post-Push-B_A single-pass confirmation on the
    out-of-repository SHA-256-verified external simulator across 24 positive (10000-10023),
    10 negative (11000-11009), and 10 completeness-drift (12000-12009) catalogues at Y in {2, 4, 8},
    3 seeds/catalogue, judged by §6-§7 joint across-Y block + outer-catalogue bootstrap intervals.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p_add in (ROOT / "src", ROOT / "scripts", ROOT / "audit" / "experiments"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

from run_stage2_true_jepa_and_action_consequence import (  # type: ignore[import-not-found]
    CA_BOX,
    MAG_EDGES,
    apply_subthreshold_completeness_drift,
    load_csv_events_strict_cutoff,
    obs_grid_and_event_bins,
    pois_ll,
    rolling_dates,
    score_forecast,
)

from cvar_psha.eq_jepa.baselines import ETASLiteBaseline, HistoricalRateBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.model_hjepa import (
    AnchoredProximalShrinkage,
    AnisotropicPPConfig,
    B1NestedAnisotropicHead,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    latent_collapse_diagnostics,
)
from cvar_psha.eq_jepa.provenance_lock import (
    DataRoleViolationError,
    TRACK_A_PRE2019_CUTOFF_UTC,
    TRACK_A_RETROSPECTIVE_FOLDS,
    compute_track_a_provenance,
    enforce_track_a_catalog_cutoff,
    enforce_track_a_path_guard,
    enforce_track_a_training_label_guard,
    enforce_track_a_window_guard,
    verify_external_simulator_outside_repo,
)
from cvar_psha.eq_jepa.sim_non_etas_parametric import simulate_b1_calibrated_pretrain_catalogs


# ---------------------------------------------------------------------------
# §6 Joint Across-Y-and-Arms 4-Window Block & Outer-Catalogue Bootstrap
# ---------------------------------------------------------------------------

def joint_across_y_block_bootstrap_ci(
    arm_a_ll_by_unit_y: list[dict[int, np.ndarray]],
    arm_b_ll_by_unit_y: list[dict[int, np.ndarray]],
    obs_counts_by_unit: list[np.ndarray],
    y_values: tuple[int, ...] = (2, 4, 8),
    block_size: int = 4,
    n_boot: int = 10000,
    resample_outer_units: bool = False,
    seed: int = 20260401,
) -> dict[str, Any]:
    """Compute §6 event-pooled IG difference & 95% percentile CI jointly across ``y_values`` and arms.

    Parameters
    ----------
    arm_a_ll_by_unit_y, arm_b_ll_by_unit_y :
        List over units (4 folds in Step A4; C catalogues in Step A5) of dicts mapping
        ``Y -> ndarray(S, W_u)`` per-seed, per-window Poisson log-likelihoods. Deterministic
        baselines may have shape ``(1, W_u)`` or ``(W_u,)`` and are broadcast to ``(S, W_u)``.
    obs_counts_by_unit :
        List over units of ``ndarray(W_u,)`` realized target event counts per window (shared by all Y).
    resample_outer_units :
        ``False`` for Step A4 (fixed 4 California folds; resamples 4-window blocks within each fold
        plus seeds, shared across all Y); ``True`` for Step A5 (resamples outer simulated catalogues
        with replacement, then resamples 4-window blocks and seeds jointly across Y within each draw).
    """
    n_units = len(obs_counts_by_unit)
    if n_units == 0:
        raise ValueError("joint_across_y_block_bootstrap_ci requires at least 1 unit")
    y_tup = tuple(int(y) for y in y_values)
    b_sz = max(1, int(block_size))

    diff_units: list[np.ndarray] = []  # each: (n_Y, S_u, W_u)
    cnt_units: list[np.ndarray] = []   # each: (W_u,)
    point_num = 0.0
    point_den = 0.0

    for u in range(n_units):
        cnt_u = np.asarray(obs_counts_by_unit[u], dtype=np.float64).ravel()
        w_u = int(cnt_u.size)
        s_max = 1
        raw_a: dict[int, np.ndarray] = {}
        raw_b: dict[int, np.ndarray] = {}
        for y in y_tup:
            aa = np.asarray(arm_a_ll_by_unit_y[u][y], dtype=np.float64)
            bb = np.asarray(arm_b_ll_by_unit_y[u][y], dtype=np.float64)
            if aa.ndim == 1:
                aa = aa[None, :]
            if bb.ndim == 1:
                bb = bb[None, :]
            s_max = max(s_max, aa.shape[0], bb.shape[0])
            raw_a[y] = aa
            raw_b[y] = bb

        d_y_list = []
        for y in y_tup:
            aa = np.broadcast_to(raw_a[y], (s_max, w_u))
            bb = np.broadcast_to(raw_b[y], (s_max, w_u))
            d_yw = aa - bb
            d_y_list.append(d_yw)
            point_num += float(d_yw.mean(axis=0).sum())
            point_den += float(cnt_u.sum())
        diff_units.append(np.stack(d_y_list, axis=0))  # (n_Y, S, W_u)
        cnt_units.append(cnt_u)

    point_ig = point_num / max(point_den, 1.0)
    rng = np.random.default_rng(int(seed))
    n_y = len(y_tup)

    # Precompute moving-block index tables (n_starts, b_sz) per unit for vectorized resampling
    blk_tables: list[np.ndarray] = []
    for u in range(n_units):
        w_u = int(cnt_units[u].size)
        if w_u <= b_sz:
            blk_tables.append(np.arange(w_u, dtype=np.int64)[None, :])
        else:
            starts = np.arange(w_u - b_sz + 1, dtype=np.int64)
            blk_tables.append(starts[:, None] + np.arange(b_sz, dtype=np.int64)[None, :])

    reps = np.empty(int(n_boot), dtype=np.float64)
    for b_i in range(int(n_boot)):
        unit_draws = rng.integers(0, n_units, size=n_units) if resample_outer_units else range(n_units)
        num_b = 0.0
        den_b = 0.0
        for u_idx in unit_draws:
            d_u = diff_units[int(u_idx)]  # (n_Y, S, W_u)
            c_u = cnt_units[int(u_idx)]   # (W_u,)
            _, s_u, w_u = d_u.shape
            bt = blk_tables[int(u_idx)]
            n_blks = int(math.ceil(w_u / float(bt.shape[1])))
            pick_b = rng.integers(0, bt.shape[0], size=n_blks)
            w_idx = bt[pick_b].ravel()[:w_u]
            s_idx = rng.integers(0, s_u, size=s_u) if s_u > 1 else np.zeros(1, dtype=np.int64)
            # Same w_idx and s_idx applied jointly across every Y in y_tup!
            sub_d = d_u[:, s_idx, :][:, :, w_idx]  # (n_Y, S, W_u)
            num_b += float(sub_d.mean(axis=1).sum())
            den_b += float(n_y) * float(c_u[w_idx].sum())
        reps[b_i] = num_b / max(den_b, 1.0)

    lo, hi = np.percentile(reps, [2.5, 97.5])
    se_boot = float(np.std(reps, ddof=1))
    return {
        "point": float(point_ig),
        "ci95": [float(lo), float(hi)],
        "se": se_boot,
        "y_pooled": list(y_tup),
        "total_pooled_events": int(round(point_den)),
        "n_units": n_units,
        "resample_outer_units": bool(resample_outer_units),
        "block_size": b_sz,
        "n_boot": int(n_boot),
    }


def classify_retrospective_label(ci95: list[float]) -> str:
    """§7 permitted retrospective label for Step A4 (never 'blind' or 'confirmed')."""
    if float(ci95[0]) > 0.0:
        return "consistent in California"
    if float(ci95[1]) < 0.0:
        return "worse"
    return "not resolved"


# ---------------------------------------------------------------------------
# Helpers: Catalog Loading, Backbone Construction, SSL & Supervised Pretrain
# ---------------------------------------------------------------------------

def configure_torch_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_arg)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return dev


def resolve_ca_catalog_path(cli_path: str | None) -> Path:
    if cli_path is not None:
        p = Path(cli_path)
    else:
        airgap = ROOT / "experiments" / "iter3" / "california_1981_2018_m2_pre2019_only.csv"
        p = airgap if airgap.exists() else (ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv")
    enforce_track_a_path_guard(p)
    return p


def load_track_a_ca_events(catalog_path: Path) -> list[EarthquakeEvent]:
    """Load California M >= 2.0 events strictly clamped to ``t < 2019-01-01T00:00:00Z`` (§2, §11)."""
    enforce_track_a_path_guard(catalog_path)
    evs = load_csv_events_strict_cutoff(
        catalog_path,
        cutoff_utc=TRACK_A_PRE2019_CUTOFF_UTC,
        min_mag=2.0,
        box=CA_BOX,
    )
    evs = enforce_track_a_catalog_cutoff(evs, forbid_post2018=True)
    return [e for e in evs if e.depth_km <= 60.0]


def normalize_backbone_candidate(raw: str) -> str:
    mapping = {"auto_a1": "auto_a1", "1A": "1A", "1B": "1B", "1C": "1C", "cand_1a": "1A", "cand_1b": "1B", "cand_1c": "1C"}
    if raw not in mapping:
        raise ValueError(f"Unknown backbone candidate {raw!r}")
    return mapping[raw]


def make_backbone_etas(
    grid: RegionGrid,
    candidate: str,
    m_d: float = 2.0,
    stai_pi_min: float = 0.02,
    stai_kappa_max: float = 25.0,
    n_opt_starts: int = 4,
    causal_rolling_thin_days: float | None = None,
) -> ETASLiteBaseline:
    """Instantiate Track A ETAS candidate ``1A``, ``1B``, or ``1C`` (``B_fixed``) (§3)."""
    if candidate == "1C":
        return ETASLiteBaseline(
            grid,
            in_window_cascade=True,
            decluster_background=True,
            m_d=float(m_d),
            fit_kernel_params=False,
            max_branching_ratio=0.99,
            stai_mode="hkj06_dynamic",
            stai_pi_min=float(stai_pi_min),
            stai_kappa_max=float(stai_kappa_max),
            causal_rolling_thin_days=causal_rolling_thin_days,
        )
    if candidate in ("1A", "1B"):
        return ETASLiteBaseline(
            grid,
            in_window_cascade=True,
            decluster_background=True,
            m_d=float(m_d),
            fit_kernel_params=True,
            fit_spatial_scale=(candidate == "1B"),
            max_branching_ratio=0.99,
            stai_mode="hkj06_dynamic",
            stai_pi_min=float(stai_pi_min),
            stai_kappa_max=float(stai_kappa_max),
            n_opt_starts=int(n_opt_starts),
            use_analytic_grad=True,
            causal_rolling_thin_days=causal_rolling_thin_days,
        )
    raise ValueError(f"Unknown backbone candidate {candidate!r}; expected '1A', '1B', or '1C'")


def check_gate1_fit(fit_info: dict[str, Any]) -> dict[str, Any]:
    """Evaluate §3 Gate 1 convergence criteria on ``ETASLiteBaseline.fit()`` output."""
    g1 = fit_info.get("gate1_diagnostics") or {}
    n_starts = int(g1.get("n_starts", 1))
    all_conv = bool(g1.get("all_starts_converged", False))
    max_pg = float(g1.get("max_proj_grad_inf_norm", g1.get("max_proj_grad_inf", 1.0)))
    grad_ok = max_pg <= 1e-4
    alpha_ok = float(g1.get("alpha_spread", 1.0)) <= 0.02
    n_spread_ok = float(g1.get("n_spread", 1.0)) <= 0.01
    no_bound = bool(g1.get("no_box_bound_hit", not bool(g1.get("any_box_bound_hit", True))))
    cap_non_binding = bool(g1.get("cap_not_binding_lt_0985", not bool(g1.get("cap_binding_0985", True))))
    passed = bool(
        n_starts >= 4
        and all_conv
        and grad_ok
        and alpha_ok
        and n_spread_ok
        and no_bound
        and cap_non_binding
    )
    return {
        "gate1_passed": passed,
        "n_starts_ge_4": n_starts >= 4,
        "all_starts_converged": all_conv,
        "proj_grad_le_1e4": grad_ok,
        "alpha_spread_le_0p02": alpha_ok,
        "n_spread_le_0p01": n_spread_ok,
        "no_box_bound_hit": no_bound,
        "cap_non_binding_n_lt_0985": cap_non_binding,
        "reported_params": {
            "alpha": fit_info.get("alpha"),
            "c_days": fit_info.get("c_days"),
            "p": fit_info.get("p"),
            "branching_ratio": fit_info.get("branching_ratio"),
            "d_km": fit_info.get("d_km"),
            "f_d": fit_info.get("f_d"),
        },
        "raw_gate1": g1,
    }


def window_poisson_ll_1d(obs_wcm: np.ndarray, rates_wcm: np.ndarray) -> np.ndarray:
    """Exact per-window gridded Poisson log-likelihood ``(W,)`` with ``obs`` (counts) first and ``rates`` second."""
    obs_a = np.asarray(obs_wcm, dtype=np.float64)
    rat_a = np.asarray(rates_wcm, dtype=np.float64)
    if obs_a.shape != rat_a.shape or obs_a.ndim != 3:
        raise ValueError(f"window_poisson_ll_1d expected matching 3D (W, C, M) arrays, got {obs_a.shape} vs {rat_a.shape}")
    out = np.asarray(pois_ll(obs_a, rat_a), dtype=np.float64).sum(axis=(1, 2))
    assert out.ndim == 1 and out.shape[0] == obs_a.shape[0]
    return out


def build_post_m65_30d_daily_dates(
    events_in_eval: list[EarthquakeEvent],
    eval_end: datetime,
    min_mainshock_mag: float = 6.5,
    days_after: int = 30,
) -> tuple[list[datetime], list[datetime]]:
    """Build non-overlapping mainshock-anchored 1-day forecast windows over ``(t_eq, t_eq + 30d]`` (§3 Gate 2).

    Starts 1.44 minutes (``1e-3`` d) after each distinct ``M >= 6.5`` mainshock so the early post-mainshock
    STAI regime and full 30-day Omori decay are directly scored, skipping candidate 1-day windows that overlap
    an already-scheduled earlier post-mainshock 1-day window.
    """
    big_times = sorted(e.time for e in events_in_eval if e.magnitude >= float(min_mainshock_mag))
    scheduled: list[datetime] = []
    for tm in big_times:
        for k in range(int(days_after)):
            tw = tm + timedelta(days=1e-3 + float(k))
            if tw + timedelta(days=1.0) > eval_end:
                continue
            if any(abs((tw - prev).total_seconds()) < 86400.0 for prev in scheduled):
                continue
            scheduled.append(tw)
    scheduled.sort()
    return big_times, scheduled


def eval_post_m65_30d_daily_ll(
    etas_model: ETASLiteBaseline,
    events_src: list[EarthquakeEvent],
    events_m28: list[EarthquakeEvent],
    events_in_eval: list[EarthquakeEvent],
    eval_end: datetime,
    grid: RegionGrid,
    min_mainshock_mag: float = 6.5,
    days_after: int = 30,
) -> dict[str, Any]:
    """Evaluate summed 1-day Poisson log-likelihood over the 30 days after each ``M >= 6.5`` earthquake (§3 Gate 2)."""
    big_times, daily_dates = build_post_m65_30d_daily_dates(
        events_in_eval, eval_end=eval_end, min_mainshock_mag=min_mainshock_mag, days_after=days_after
    )
    if not daily_dates:
        return {"n_mainshocks": len(big_times), "mainshock_times": [t.isoformat() for t in big_times], "n_daily_windows": 0, "sum_ll": 0.0}
    obs_1d, _ = obs_grid_and_event_bins(events_m28, grid, daily_dates, 1.0)
    rates_1d = etas_model.predict_windows(events_src, daily_dates, 1.0)
    w_ll = window_poisson_ll_1d(obs_1d, rates_1d)
    return {
        "n_mainshocks": len(big_times),
        "mainshock_times": [t.isoformat() for t in big_times],
        "n_daily_windows": len(daily_dates),
        "n_realized_m28_events": int(round(float(obs_1d.sum()))),
        "sum_ll": float(w_ll.sum()),
    }


def make_track_a_hjepa_model(
    box: dict[str, float],
    active_scales: tuple[str, ...] = ("macro", "meso", "fast"),
) -> TwoScaleHJEPA:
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
        active_scales=tuple(active_scales),
        pp=pp_cfg,
    )
    return TwoScaleHJEPA(cfg)


def concat_ssl_tensor_dicts(dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    non_empty = [d for d in dicts if d]
    if not non_empty:
        return {}
    keys = list(non_empty[0].keys())
    return {k: torch.cat([d[k] for d in non_empty], dim=0) for k in keys}


def pretrain_jepa_ssl_encoder(
    ssl_tensors: dict[str, torch.Tensor],
    box: dict[str, float],
    active_scales: tuple[str, ...],
    seed: int,
    epochs: int,
    device: torch.device,
    lr_ssl: float = 2.5e-3,
    batch_size: int = 64,
) -> TwoScaleHJEPA:
    """Stage-1 Disjoint-Block JEPA self-supervised pretraining on backbone-residual tensors."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = make_track_a_hjepa_model(box, active_scales=active_scales).to(device)
    model._fc_w = 0.0
    model._jepa_w = 1.0

    n_all = int(ssl_tensors["disjoint_macro_past"].shape[0])
    if n_all == 0 or epochs <= 0:
        return model

    act = set(active_scales)
    prefs: list[str] = []
    if "macro" in act:
        prefs.extend(["macro_block_enc.", "macro_temp_agg.", "pred_macro_block."])
    if "meso" in act:
        prefs.extend(["meso_block_enc.", "meso_temp_agg.", "pred_meso_block."])
    if "fast" in act:
        prefs.extend(["fast_block_enc.", "fast_temp_agg.", "pred_fast_block."])
    p_ssl = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(tuple(prefs))]
    if not p_ssl:
        return model

    opt = torch.optim.AdamW(p_ssl, lr=float(lr_ssl), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1), eta_min=2.5e-4)
    steps_per_ep = max(1, int(math.ceil(n_all / float(batch_size))))
    total_steps = max(1, int(epochs) * steps_per_ep)
    gen = torch.Generator().manual_seed(int(seed) + 101)

    step = 0
    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_all, generator=gen)
        for s0 in range(0, n_all, batch_size):
            sl = perm[s0 : s0 + batch_size]
            b = {k: v[sl].to(device, non_blocking=True) for k, v in ssl_tensors.items()}
            loss, _ = model.disjoint_ssl_loss(b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p_ssl, 2.0)
            opt.step()
            step += 1
            model.update_target_ema(step, total_steps)
        sched.step()
    model.eval()
    return model


def pretrain_sim_supervised_encoder(
    sim_bundles: list[dict[str, Any]],
    box: dict[str, float],
    active_scales: tuple[str, ...],
    horizon_days: float,
    seed: int,
    epochs: int,
    device: torch.device,
    lr_head: float = 3e-3,
    lr_enc: float = 1.5e-3,
    batch_size: int = 64,
) -> TwoScaleHJEPA:
    """Supervised likelihood pretraining on the exact same simulated catalogues for control ``a0_sim_ft`` (§5)."""
    torch.manual_seed(int(seed) + 303)
    np.random.seed(int(seed) + 303)
    model = make_track_a_hjepa_model(box, active_scales=active_scales).to(device)
    if not sim_bundles or epochs <= 0:
        return model

    head_sim = B1NestedAnisotropicHead(
        model.cfg.pp,
        d_macro=model.cfg.disjoint_macro_dim,
        d_cell=model.cfg.pp.cell_jepa_dim,
        d_fast=model.cfg.disjoint_fast_dim,
        active_scales=active_scales,
    ).to(device)
    head_sim.reset_to_zero()

    act = set(active_scales)
    prefs: list[str] = []
    if "macro" in act:
        prefs.extend(["macro_block_enc.", "macro_temp_agg."])
    if "meso" in act:
        prefs.extend(["meso_block_enc.", "meso_temp_agg."])
    if "fast" in act:
        prefs.extend(["fast_block_enc.", "fast_temp_agg."])
    p_enc = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(tuple(prefs))]
    p_hd = list(head_sim.parameters())

    # Upload compact simulation decompositions & observations
    uploaded_sims = []
    for sb in sim_bundles:
        uploaded_sims.append(
            {
                "ssl": sb["ssl_tensors"],
                "decomp": B1NestedAnisotropicHead.prepare_device_decomposition(sb["decomp"], MAG_EDGES, device),
                "obs": torch.from_numpy(np.asarray(sb["obs"], dtype=np.float64)).to(device),
                "n_win": int(sb["ssl_tensors"]["disjoint_macro_past"].shape[0]),
            }
        )

    # Set initial latent centers from first simulation bundle
    zm0, zc0, zf0 = AnchoredProximalShrinkage.encode_all(model, uploaded_sims[0]["ssl"], device, batch_size=64)
    head_sim.set_latent_centers(zm0, zc0, zf0)

    opt = torch.optim.AdamW(
        [{"params": p_hd, "lr": float(lr_head)}, {"params": p_enc, "lr": float(lr_enc)}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1), eta_min=2.5e-4)
    gen = torch.Generator().manual_seed(int(seed) + 505)
    h_norm = max(float(horizon_days), 1.0)
    all_p = p_hd + p_enc

    for _ in range(int(epochs)):
        model.train()
        head_sim.train()
        cat_order = torch.randperm(len(uploaded_sims), generator=gen).tolist()
        for c_i in cat_order:
            us = uploaded_sims[c_i]
            n_w = us["n_win"]
            perm = torch.randperm(n_w, generator=gen)
            for s0 in range(0, n_w, batch_size):
                sl_cpu = perm[s0 : s0 + batch_size]
                sl_dev = sl_cpu.to(device)
                b = {k: v[sl_cpu].to(device, non_blocking=True) for k, v in us["ssl"].items()}
                zm, zc, zf, _ = model.encode_disjoint_scales(b)
                head_sim.update_latent_centers_ema(zm, zc, zf, momentum=0.90)
                r64, aux = head_sim.forward_rates_64(zm, zc, zf, us["decomp"], sl_dev, gamma_damping=1.0)
                r_s = r64.clamp_min(1e-12)
                yb = us["obs"][sl_dev]
                nll = -(yb * torch.log(r_s) - r_s).sum(dim=(1, 2)).mean() / h_norm
                loss = nll + head_sim.regularization_penalty(aux)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_p, 2.0)
                opt.step()
        sched.step()
    model.eval()
    return model


def build_sim_pretrain_bank(
    backbone_model: ETASLiteBaseline,
    grid: RegionGrid,
    box: dict[str, float],
    n_catalogs: int,
    duration_days: float,
    horizon_days: float,
    ssl_target_mode: str,
    base_seed: int,
    num_cpu_workers: int,
    ssl_stride_days: float = 7.0,
    sup_stride_days: float = 14.0,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Build matched simulation pretraining bank shared identically by ``a_jepa_arm_i`` and ``a0_sim_ft``."""
    if n_catalogs <= 0:
        return {}, []
    sim_start = datetime(1990, 1, 1, tzinfo=timezone.utc)
    sim_end = sim_start + timedelta(days=float(duration_days))
    catalogs = simulate_b1_calibrated_pretrain_catalogs(
        backbone_model,
        n_catalogs=int(n_catalogs),
        duration_days=float(duration_days),
        burnin_days=180.0,
        base_seed=int(base_seed),
        num_workers=int(num_cpu_workers),
        plant_non_etas=True,
        apply_stai=True,
        start_utc=sim_start,
    )
    ssl_dicts: list[dict[str, torch.Tensor]] = []
    sup_bundles: list[dict[str, Any]] = []
    warmup = timedelta(days=max(180.0, min(365.0, 0.2 * duration_days)))

    for ev_sim in catalogs:
        ssl_dates = rolling_dates(sim_start + warmup, sim_end - timedelta(days=60.0), ssl_stride_days)
        sup_dates = rolling_dates(sim_start + warmup, sim_end - timedelta(days=max(horizon_days, 14.0)), sup_stride_days)
        if not ssl_dates or not sup_dates:
            continue
        ds_ssl = MultiScaleCatalogDataset(
            ev_sim,
            ssl_dates,
            horizons_days=horizon_days,
            mag_min=2.8,
            context_mag_min=2.0,
            ssl_block_geometry="disjoint_block_stack",
            ssl_target_mode=ssl_target_mode,
            backbone_etas=backbone_model,
            train_end_time=sim_end,
            catalog_start_time=sim_start,
            **box,
        )
        ssl_dicts.append(ds_ssl.build_disjoint_ssl_tensors())

        ds_sup = MultiScaleCatalogDataset(
            ev_sim,
            sup_dates,
            horizons_days=horizon_days,
            mag_min=2.8,
            context_mag_min=2.0,
            ssl_block_geometry="disjoint_block_stack",
            ssl_target_mode=ssl_target_mode,
            backbone_etas=backbone_model,
            train_end_time=sim_end,
            catalog_start_time=sim_start,
            **box,
        )
        ev_sim_28 = [e for e in ev_sim if e.magnitude >= 2.8]
        obs_sim, _ = obs_grid_and_event_bins(ev_sim_28, grid, sup_dates, horizon_days)
        decomp_sim = backbone_model.export_window_parent_decomposition(
            ev_sim, sup_dates, horizon_days, max_active_parents=512
        )
        sup_bundles.append(
            {
                "ssl_tensors": ds_sup.build_disjoint_ssl_tensors(),
                "obs": obs_sim,
                "decomp": decomp_sim,
            }
        )
    return concat_ssl_tensor_dicts(ssl_dicts), sup_bundles


# ---------------------------------------------------------------------------
# Split Bundle & Arm Execution (Steps A2-A5)
# ---------------------------------------------------------------------------

def prepare_y_clipped_split(
    events_all_m20: list[EarthquakeEvent],
    eval_start: datetime,
    eval_end: datetime,
    y_years: float | None,
    backbone_candidate: str,
    stai_pi_min: float,
    stai_kappa_max: float,
    ssl_target_mode: str,
    horizons: tuple[tuple[str, float, float], ...],
    box: dict[str, float],
    n_opt_starts: int = 4,
    daily_ssl_stride_days: float = 1.0,
    ft_stride_days: float = 14.0,
    explicit_train_start: datetime | None = None,
    explicit_train_end: datetime | None = None,
    allow_history_gap: bool = False,
) -> dict[str, Any]:
    """Prepare a strictly causal split (with ``T_eval - Y`` hard event clipping when ``y_years`` is set)."""
    if y_years is not None:
        cat_start = eval_start - timedelta(days=round(float(y_years) * 365.25))
        tr_start = cat_start
        tr_end = eval_start
    else:
        assert explicit_train_start is not None and explicit_train_end is not None
        cat_start = explicit_train_start
        tr_start = explicit_train_start
        tr_end = explicit_train_end

    if not allow_history_gap:
        assert tr_end <= eval_start
    # Hard T_eval - Y clip: zero events prior to cat_start are visible to ANY baseline or neural arm (§5)
    ev_vis_m20 = [e for e in events_all_m20 if cat_start <= e.time < eval_end]
    ev_vis_m28 = [e for e in ev_vis_m20 if e.magnitude >= 2.8]
    ev_tr_m20 = [e for e in ev_vis_m20 if e.time < tr_end]
    ev_tr_m28 = [e for e in ev_vis_m28 if e.time < tr_end]

    grid = RegionGrid(**box, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)

    b1_fixed = make_backbone_etas(
        grid, "1C", m_d=2.0, stai_pi_min=stai_pi_min, stai_kappa_max=stai_kappa_max, n_opt_starts=1
    )
    info_b1_fixed = b1_fixed.fit(ev_tr_m20, tr_start, tr_end)

    b1_ml = make_backbone_etas(
        grid,
        "1A" if backbone_candidate == "1C" else backbone_candidate,
        m_d=2.0,
        stai_pi_min=stai_pi_min,
        stai_kappa_max=stai_kappa_max,
        n_opt_starts=n_opt_starts,
    )
    info_b1_ml = b1_ml.fit(ev_tr_m20, tr_start, tr_end)
    g1_b1_ml = check_gate1_fit(info_b1_ml)

    b0_ml = make_backbone_etas(
        grid,
        "1A" if backbone_candidate == "1C" else backbone_candidate,
        m_d=2.8,
        stai_pi_min=stai_pi_min,
        stai_kappa_max=stai_kappa_max,
        n_opt_starts=n_opt_starts,
    )
    info_b0_ml = b0_ml.fit(ev_tr_m28, tr_start, tr_end)
    g1_b0_ml = check_gate1_fit(info_b0_ml)

    backbone_model = b1_fixed if backbone_candidate == "1C" else b1_ml

    warmup_days = min(90.0, max(28.0, 0.12 * (tr_end - tr_start).total_seconds() / 86400.0))
    daily_dates = rolling_dates(
        tr_start + timedelta(days=warmup_days),
        tr_end - timedelta(days=7.0),
        daily_ssl_stride_days,
    )
    ft_dates = rolling_dates(
        tr_start + timedelta(days=warmup_days),
        tr_end - timedelta(days=7.0),
        ft_stride_days,
    )

    ds_daily = MultiScaleCatalogDataset(
        ev_tr_m20,
        daily_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        ssl_target_mode=ssl_target_mode,
        backbone_etas=backbone_model,
        train_end_time=tr_end,
        catalog_start_time=cat_start,
        **box,
    )
    real_daily_ssl = ds_daily.build_disjoint_ssl_tensors()

    ds_ft = MultiScaleCatalogDataset(
        ev_tr_m20,
        ft_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        ssl_target_mode=ssl_target_mode,
        backbone_etas=backbone_model,
        train_end_time=tr_end,
        catalog_start_time=cat_start,
        **box,
    )
    ft_ssl_tensors = ds_ft.build_disjoint_ssl_tensors()

    horizons_out: dict[str, Any] = {}
    for h_tag, h_days, eval_stride in horizons:
        eval_dates = rolling_dates(eval_start, eval_end - timedelta(days=h_days), eval_stride)
        ds_eval = MultiScaleCatalogDataset(
            ev_vis_m20,
            eval_dates,
            horizons_days=h_days,
            mag_min=2.8,
            context_mag_min=2.0,
            ssl_block_geometry="disjoint_block_stack",
            ssl_target_mode=ssl_target_mode,
            backbone_etas=backbone_model,
            train_end_time=tr_end,
            catalog_start_time=cat_start,
            **box,
        )
        obs_tr, _ = obs_grid_and_event_bins(ev_tr_m28, grid, ft_dates, h_days)
        obs_te, _ = obs_grid_and_event_bins(ev_vis_m28, grid, eval_dates, h_days)
        base_ref = HistoricalRateBaseline(grid, 0.1).fit_predict(
            ev_tr_m28, h_days, issue_time=tr_end, history_start=tr_start
        )

        decomp_tr = backbone_model.export_window_parent_decomposition(
            ev_tr_m20, ft_dates, h_days, max_active_parents=1024
        )
        decomp_te = backbone_model.export_window_parent_decomposition(
            ev_vis_m20, eval_dates, h_days, max_active_parents=1024
        )
        assert decomp_tr["cap_diagnostics"]["max_abs_reconstruction_err_64"] < 1e-12
        assert decomp_te["cap_diagnostics"]["max_abs_reconstruction_err_64"] < 1e-12

        rates_b1_ml = (
            decomp_te["rates_b1_64"]
            if backbone_model is b1_ml
            else b1_ml.predict_windows(ev_vis_m20, eval_dates, h_days)
        )
        rates_b1_fixed = (
            decomp_te["rates_b1_64"]
            if backbone_model is b1_fixed
            else b1_fixed.predict_windows(ev_vis_m20, eval_dates, h_days)
        )
        rates_b0_ml = b0_ml.predict_windows(ev_vis_m28, eval_dates, h_days)

        horizons_out[h_tag] = {
            "horizon_days": h_days,
            "eval_dates": eval_dates,
            "ssl_eval_tensors": ds_eval.build_disjoint_ssl_tensors(),
            "obs_tr": obs_tr,
            "obs_eval": obs_te,
            "obs_window_counts": obs_te.sum(axis=(1, 2)),
            "base_ref": base_ref,
            "decomp_tr": decomp_tr,
            "decomp_te": decomp_te,
            "baselines": {
                "backbone": {
                    "candidate": backbone_candidate,
                    "score": score_forecast(decomp_te["rates_b1_64"], obs_te, base_ref),
                    "window_ll": window_poisson_ll_1d(obs_te, decomp_te["rates_b1_64"]),
                },
                "B1_ml": {
                    "score": score_forecast(rates_b1_ml, obs_te, base_ref),
                    "window_ll": window_poisson_ll_1d(obs_te, rates_b1_ml),
                    "gate1": g1_b1_ml,
                },
                "B1_fixed": {
                    "score": score_forecast(rates_b1_fixed, obs_te, base_ref),
                    "window_ll": window_poisson_ll_1d(obs_te, rates_b1_fixed),
                    "fit_info": info_b1_fixed,
                },
                "B0_ml": {
                    "score": score_forecast(rates_b0_ml, obs_te, base_ref),
                    "window_ll": window_poisson_ll_1d(obs_te, rates_b0_ml),
                    "gate1": g1_b0_ml,
                },
            },
        }

    return {
        "grid": grid,
        "box": box,
        "catalog_start": cat_start,
        "train_start": tr_start,
        "train_end": tr_end,
        "eval_start": eval_start,
        "eval_end": eval_end,
        "y_years": y_years,
        "n_visible_m20": len(ev_vis_m20),
        "n_train_m20": len(ev_tr_m20),
        "n_daily_ssl_windows": len(daily_dates),
        "n_ft_windows": len(ft_dates),
        "backbone_candidate": backbone_candidate,
        "backbone_model": backbone_model,
        "b1_ml_model": b1_ml,
        "b1_fixed_model": b1_fixed,
        "b0_ml_model": b0_ml,
        "real_daily_ssl": real_daily_ssl,
        "ft_ssl_tensors": ft_ssl_tensors,
        "horizons": horizons_out,
    }


def finetune_and_score_arm(
    init_encoder: TwoScaleHJEPA,
    split_bundle: dict[str, Any],
    shrinkage: AnchoredProximalShrinkage,
    epochs_finetune: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run ``AnchoredProximalShrinkage`` per horizon on ``split_bundle`` and verify < 1e-12 nesting."""
    ft_ssl = split_bundle["ft_ssl_tensors"]
    out_h: dict[str, Any] = {}
    for h_tag, hd in split_bundle["horizons"].items():
        dev_tr = B1NestedAnisotropicHead.prepare_device_decomposition(hd["decomp_tr"], MAG_EDGES, device)
        dev_te = B1NestedAnisotropicHead.prepare_device_decomposition(hd["decomp_te"], MAG_EDGES, device)
        obs_tr_64 = torch.from_numpy(np.asarray(hd["obs_tr"], dtype=np.float64)).to(device)
        res_ft = shrinkage.fit_and_predict(
            init_model=init_encoder,
            ssl_train_tensors=ft_ssl,
            ssl_eval_tensors=hd["ssl_eval_tensors"],
            dev_decomp_tr=dev_tr,
            dev_decomp_te=dev_te,
            obs_tr_64=obs_tr_64,
            horizon_days=float(hd["horizon_days"]),
            epochs=int(epochs_finetune),
            batch_size=32,
            seed=int(seed) + int(round(float(hd["horizon_days"]) * 10)),
            device=device,
        )
        nest_err = float(np.max(np.abs(res_ft["rates_constant_latent_64"] - hd["decomp_te"]["rates_b1_64"])))
        assert nest_err < 1e-12, f"Float64 backbone nesting violated: {nest_err}"
        rates_eval = res_ft["rates_eval_64"]
        sc = score_forecast(rates_eval, hd["obs_eval"], hd["base_ref"])
        w_ll = window_poisson_ll_1d(hd["obs_eval"], rates_eval)
        out_h[h_tag] = {
            "score": sc,
            "window_ll": w_ll,
            "gamma_star": float(res_ft["gamma_star"]),
            "damping_diagnostics": res_ft["damping_diagnostics"],
            "max_nesting_err_64": nest_err,
        }
    return out_h


# ---------------------------------------------------------------------------
# Stage Runners: A1, A2-A3, A4, A5
# ---------------------------------------------------------------------------

def run_step_a1_gates(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Step A1 (§3): Diagnostic A1.0 + Gate 1 + Gate 2 across 1A, 1B, and 1C."""
    if args.phase != "pre_push_ba_dev":
        raise DataRoleViolationError("step_a1_gates must run under --phase pre_push_ba_dev")
    t_start = time.time()
    cat_path = resolve_ca_catalog_path(args.ca_catalog)
    events_ca = load_track_a_ca_events(cat_path)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    n_starts = 1 if args.smoke_cpu else 4
    pi_pri, kap_pri = (0.05, 10.0) if args.stai_guards == "sensitivity_005_10" else (0.02, 25.0)

    # Guard checks on both §2 development splits
    s1_tr0 = datetime(1981, 1, 1, tzinfo=timezone.utc)
    s1_tr1 = datetime(1992, 1, 1, tzinfo=timezone.utc)
    s1_te1 = datetime(1998, 1, 1, tzinfo=timezone.utc)
    s2_tr0 = datetime(1984, 1, 1, tzinfo=timezone.utc)
    s2_tr1 = datetime(2010, 1, 1, tzinfo=timezone.utc)  # Strictly 1984-2009 (§2, §3)!
    s2_te0 = datetime(2016, 1, 1, tzinfo=timezone.utc)
    s2_te1 = datetime(2019, 1, 1, tzinfo=timezone.utc)

    if args.smoke_cpu:
        s1_tr0 = datetime(1991, 9, 1, tzinfo=timezone.utc)
        s1_te1 = datetime(1992, 8, 1, tzinfo=timezone.utc)
        s2_tr0 = datetime(2009, 9, 1, tzinfo=timezone.utc)
        s2_te1 = datetime(2016, 4, 1, tzinfo=timezone.utc)

    enforce_track_a_training_label_guard(s1_tr0, s1_tr1, forbid_track_b_folds=True)
    enforce_track_a_training_label_guard(s2_tr0, s2_tr1, forbid_track_b_folds=True)

    # Contiguous non-overlapping 7-day evaluation windows (stride = 7.0 d) cover 100% of every test split (§6)
    stride_ev = 28.0 if args.smoke_cpu else 7.0
    s1_dates_7d = rolling_dates(s1_tr1, s1_te1 - timedelta(days=7.0), stride_ev)
    s2_dates_7d = rolling_dates(s2_te0, s2_te1 - timedelta(days=7.0), stride_ev)
    enforce_track_a_window_guard(s1_dates_7d, 7.0, phase="pre_push_ba_dev", forbid_track_b_folds=True, forbid_post2018=True)
    enforce_track_a_window_guard(s2_dates_7d, 7.0, phase="pre_push_ba_dev", forbid_track_b_folds=True, forbid_post2018=True)

    # 1. Diagnostic A1.0: 5 STAI-censored pure-ETAS simulations fitted with uncorrected ETAS
    b_ref_sim = make_backbone_etas(grid, "1C", m_d=2.0, stai_pi_min=pi_pri, stai_kappa_max=kap_pri)
    b_ref_sim.fit([e for e in events_ca if s1_tr0 <= e.time < s1_tr1], s1_tr0, s1_tr1)
    sim_dur = 180.0 if args.smoke_cpu else 2555.0
    n_diag_cats = 1 if args.smoke_cpu else 5
    diag_cats = simulate_b1_calibrated_pretrain_catalogs(
        b_ref_sim,
        n_catalogs=n_diag_cats,
        duration_days=sim_dur,
        burnin_days=30.0 if args.smoke_cpu else 90.0,
        base_seed=2026,
        num_workers=int(args.num_cpu_workers),
        plant_non_etas=False,
        apply_stai=True,
    )
    diag_runs = []
    n_reproduced = 0
    sim_t0 = datetime(1990, 1, 1, tzinfo=timezone.utc)
    sim_t1 = sim_t0 + timedelta(days=sim_dur)
    for idx_s, ev_s in enumerate(diag_cats):
        m_naive = ETASLiteBaseline(
            grid,
            in_window_cascade=True,
            decluster_background=True,
            m_d=2.0,
            fit_kernel_params=True,
            max_branching_ratio=0.99,
            stai_mode="none",
            n_opt_starts=1 if args.smoke_cpu else 4,
            use_analytic_grad=True,
        )
        fi_s = m_naive.fit(ev_s, sim_t0, sim_t1)
        rep = bool(float(fi_s["alpha"]) < 0.50 and float(fi_s["branching_ratio"]) >= 0.985)
        if rep:
            n_reproduced += 1
        diag_runs.append(
            {
                "sim_index": idx_s,
                "n_events": len(ev_s),
                "alpha_hat": float(fi_s["alpha"]),
                "n_hat": float(fi_s["branching_ratio"]),
                "reproduced_low_alpha_at_cap": rep,
            }
        )
    diagnostic_a1_0 = {
        "n_catalogs": n_diag_cats,
        "n_reproduced_alpha_lt_0p5_at_cap": n_reproduced,
        "stai_sufficient_cause_ge_4_of_5": bool(n_reproduced >= 4) if n_diag_cats >= 5 else False,
        "note": (
            "STAI censoring alone reproduces alpha < 0.5 at cap in >= 4/5 simulations."
            if (n_diag_cats >= 5 and n_reproduced >= 4)
            else "STAI censoring alone did NOT reproduce alpha < 0.5 at cap in >= 4/5; candidates 1A and 1B are still both evaluated per §3."
        ),
        "runs": diag_runs,
    }

    # 2. Evaluate B_fixed (1C), 1A (primary + sensitivity (0.05, 10)), and 1B on both dev splits
    ev_s1_vis = [e for e in events_ca if s1_tr0 <= e.time < s1_te1]
    ev_s2_vis = [e for e in events_ca if s2_tr0 <= e.time < s2_te1]
    ev_s1_28 = [e for e in ev_s1_vis if e.magnitude >= 2.8]
    ev_s2_28 = [e for e in ev_s2_vis if e.magnitude >= 2.8]

    obs_s1, _ = obs_grid_and_event_bins(ev_s1_28, grid, s1_dates_7d, 7.0)
    obs_s2, _ = obs_grid_and_event_bins(ev_s2_28, grid, s2_dates_7d, 7.0)
    base_s1 = HistoricalRateBaseline(grid, 0.1).fit_predict(
        [e for e in ev_s1_28 if e.time < s1_tr1], 7.0, issue_time=s1_tr1, history_start=s1_tr0
    )
    base_s2 = HistoricalRateBaseline(grid, 0.1).fit_predict(
        [e for e in ev_s2_28 if e.time < s2_tr1], 7.0, issue_time=s2_tr1, history_start=s2_tr0
    )
    ev_s1_eval_only = [e for e in ev_s1_vis if s1_tr1 <= e.time < s1_te1]

    def _eval_family(cand_code: str, m_d_val: float, pi_g: float, kap_g: float) -> dict[str, Any]:
        ev_1 = ev_s1_vis if m_d_val < 2.5 else ev_s1_28
        ev_2 = ev_s2_vis if m_d_val < 2.5 else ev_s2_28
        m1 = make_backbone_etas(grid, cand_code, m_d=m_d_val, stai_pi_min=pi_g, stai_kappa_max=kap_g, n_opt_starts=n_starts)
        fi1 = m1.fit([e for e in ev_1 if e.time < s1_tr1], s1_tr0, s1_tr1)
        r1 = m1.predict_windows(ev_1, s1_dates_7d, 7.0)
        sc1 = score_forecast(r1, obs_s1, base_s1)
        m65_1 = eval_post_m65_30d_daily_ll(
            m1, ev_1, ev_s1_28, ev_s1_eval_only, eval_end=s1_te1, grid=grid, days_after=5 if args.smoke_cpu else 30
        )

        m2 = make_backbone_etas(grid, cand_code, m_d=m_d_val, stai_pi_min=pi_g, stai_kappa_max=kap_g, n_opt_starts=n_starts)
        # Crucial §2/§3 invariant: fit strictly on 1984-2009 (s2_tr0..s2_tr1); 2010-2015 enters ONLY in predict_windows!
        fi2 = m2.fit([e for e in ev_2 if e.time < s2_tr1], s2_tr0, s2_tr1)
        r2 = m2.predict_windows(ev_2, s2_dates_7d, 7.0)
        sc2 = score_forecast(r2, obs_s2, base_s2)

        return {
            "split_1981_1991_to_1992_1997": {
                "gate1": check_gate1_fit(fi1) if cand_code != "1C" else {"gate1_passed": True, "fixed_params": True},
                "ig_7d": float(sc1["ig_per_event"]),
                "post_m65_30d": m65_1,
            },
            "split_1984_2009_to_2016_2018": {
                "gate1": check_gate1_fit(fi2) if cand_code != "1C" else {"gate1_passed": True, "fixed_params": True},
                "ig_7d": float(sc2["ig_per_event"]),
            },
        }

    fixed_b1 = _eval_family("1C", 2.0, pi_pri, kap_pri)
    fixed_b0 = _eval_family("1C", 2.8, pi_pri, kap_pri)

    candidates_report: dict[str, Any] = {}
    for cand in ("1A", "1B"):
        b1_res = _eval_family(cand, 2.0, pi_pri, kap_pri)
        b0_res = _eval_family(cand, 2.8, pi_pri, kap_pri)
        g1_b1 = (
            b1_res["split_1981_1991_to_1992_1997"]["gate1"]["gate1_passed"]
            and b1_res["split_1984_2009_to_2016_2018"]["gate1"]["gate1_passed"]
        )
        g1_b0 = (
            b0_res["split_1981_1991_to_1992_1997"]["gate1"]["gate1_passed"]
            and b0_res["split_1984_2009_to_2016_2018"]["gate1"]["gate1_passed"]
        )
        d_ig_92_b1 = b1_res["split_1981_1991_to_1992_1997"]["ig_7d"] - fixed_b1["split_1981_1991_to_1992_1997"]["ig_7d"]
        d_ig_16_b1 = b1_res["split_1984_2009_to_2016_2018"]["ig_7d"] - fixed_b1["split_1984_2009_to_2016_2018"]["ig_7d"]
        d_m65_b1 = (
            b1_res["split_1981_1991_to_1992_1997"]["post_m65_30d"]["sum_ll"]
            - fixed_b1["split_1981_1991_to_1992_1997"]["post_m65_30d"]["sum_ll"]
        )
        g2_b1 = bool(d_ig_92_b1 >= -1e-12 and d_ig_16_b1 >= -1e-12 and d_m65_b1 >= -1e-9)

        d_ig_92_b0 = b0_res["split_1981_1991_to_1992_1997"]["ig_7d"] - fixed_b0["split_1981_1991_to_1992_1997"]["ig_7d"]
        d_ig_16_b0 = b0_res["split_1984_2009_to_2016_2018"]["ig_7d"] - fixed_b0["split_1984_2009_to_2016_2018"]["ig_7d"]
        d_m65_b0 = (
            b0_res["split_1981_1991_to_1992_1997"]["post_m65_30d"]["sum_ll"]
            - fixed_b0["split_1981_1991_to_1992_1997"]["post_m65_30d"]["sum_ll"]
        )
        g2_b0 = bool(d_ig_92_b0 >= -1e-12 and d_ig_16_b0 >= -1e-12 and d_m65_b0 >= -1e-9)

        candidates_report[cand] = {
            "B1_ml_m20": b1_res,
            "B0_ml_m28": b0_res,
            "gate1_b1_passed": g1_b1,
            "gate1_b0_passed": g1_b0,
            "gate2_b1_passed": g2_b1,
            "gate2_b0_passed": g2_b0,
            "gate2_b1_margins_vs_fixed": {
                "delta_ig_7d_1992_1997": float(d_ig_92_b1),
                "delta_ig_7d_2016_2018": float(d_ig_16_b1),
                "delta_post_m65_30d_ll_1992_1997": float(d_m65_b1),
            },
            "both_gates_passed": bool(g1_b1 and g1_b0 and g2_b1 and g2_b0),
        }

    sens_1a_005_10 = _eval_family("1A", 2.0, 0.05, 10.0)

    if candidates_report["1A"]["both_gates_passed"]:
        selected = "1A"
    elif candidates_report["1B"]["both_gates_passed"]:
        selected = "1B"
    else:
        selected = "1C"

    return {
        "stage": "step_a1_gates",
        "governance_label": "exploratory_smoke_cpu" if args.smoke_cpu else "development_step_a1",
        "provenance": compute_track_a_provenance("pre_push_ba_dev", require_clean_tree=False),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "stai_guards_primary": {"pi_min": pi_pri, "kappa_max": kap_pri},
        "diagnostic_a1_0": diagnostic_a1_0,
        "fixed_reference_1C": {"B1_fixed_m20": fixed_b1, "B0_fixed_m28": fixed_b0},
        "candidates": candidates_report,
        "sensitivity_1A_pi005_kappa10_B1": sens_1a_005_10,
        "selected_backbone_candidate": selected,
    }


def run_step_a2_a3_dev(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Steps A2-A3 (§4): scale nomination + ``> 1.0 SE`` damping check strictly on dev data."""
    if args.phase != "pre_push_ba_dev":
        raise DataRoleViolationError("step_a2_a3_dev must run under --phase pre_push_ba_dev")
    t_start = time.time()
    device = configure_torch_device(args.device)
    cat_path = resolve_ca_catalog_path(args.ca_catalog)
    events_ca = load_track_a_ca_events(cat_path)

    cand_norm = normalize_backbone_candidate(args.backbone_candidate)
    if cand_norm == "auto_a1":
        if not args.a1_gates_json or not Path(args.a1_gates_json).exists():
            raise DataRoleViolationError(
                "--backbone-candidate auto_a1 requires --a1-gates-json pointing to Step A1 output so 1A->1B->1C selection is respected!"
            )
        a1_doc = json.loads(Path(args.a1_gates_json).read_text(encoding="utf-8"))
        backbone_cand = normalize_backbone_candidate(str(a1_doc["selected_backbone_candidate"]))
    else:
        backbone_cand = cand_norm
    pi_g, kap_g = (0.05, 10.0) if args.stai_guards == "sensitivity_005_10" else (0.02, 25.0)
    se_thresh = 1.5 if args.damping_se_rule == "se_1p5_conservative" else 1.0
    shrinkage = AnchoredProximalShrinkage(se_threshold=se_thresh)

    n_seeds_cfg = 8 if args.seeds is None else int(args.seeds)
    n_seeds = 1 if args.smoke_cpu else n_seeds_cfg
    ep_ssl = 1 if args.smoke_cpu else int(args.epochs_stage1)
    ep_ft = 1 if args.smoke_cpu else int(args.epochs_finetune)
    n_sim_pre = 1 if args.smoke_cpu else int(args.n_sim_pretrain)
    n_starts = 1 if args.smoke_cpu else 4
    daily_str = 28.0 if args.smoke_cpu else 1.0
    ev_str_7d = 28.0 if args.smoke_cpu else 7.0
    ev_str_1d = 28.0 if args.smoke_cpu else 7.0
    horizons = (("h1", 1.0, ev_str_1d), ("h7", 7.0, ev_str_7d))

    # Development California splits (§2): 1981-1991 -> 1992-1997 and 1984-2009 -> 2016-2018
    s1_tr0 = datetime(1991, 9, 1, tzinfo=timezone.utc) if args.smoke_cpu else datetime(1981, 1, 1, tzinfo=timezone.utc)
    s1_tr1 = datetime(1992, 1, 1, tzinfo=timezone.utc)
    s1_te1 = datetime(1992, 8, 1, tzinfo=timezone.utc) if args.smoke_cpu else datetime(1998, 1, 1, tzinfo=timezone.utc)

    s2_tr0 = datetime(2009, 9, 1, tzinfo=timezone.utc) if args.smoke_cpu else datetime(1984, 1, 1, tzinfo=timezone.utc)
    s2_tr1 = datetime(2010, 1, 1, tzinfo=timezone.utc)
    s2_te0 = datetime(2016, 1, 1, tzinfo=timezone.utc)
    s2_te1 = datetime(2016, 4, 1, tzinfo=timezone.utc) if args.smoke_cpu else datetime(2019, 1, 1, tzinfo=timezone.utc)

    enforce_track_a_training_label_guard(s1_tr0, s1_tr1, forbid_track_b_folds=True)
    enforce_track_a_training_label_guard(s2_tr0, s2_tr1, forbid_track_b_folds=True)

    dev_active = prepare_y_clipped_split(
        events_ca,
        eval_start=s1_tr1,
        eval_end=s1_te1,
        y_years=None,
        backbone_candidate=backbone_cand,
        stai_pi_min=pi_g,
        stai_kappa_max=kap_g,
        ssl_target_mode=args.ssl_target_mode,
        horizons=horizons,
        box=CA_BOX,
        n_opt_starts=n_starts,
        daily_ssl_stride_days=daily_str,
        explicit_train_start=s1_tr0,
        explicit_train_end=s1_tr1,
    )
    dev_quiet = prepare_y_clipped_split(
        events_ca,
        eval_start=s2_te0,
        eval_end=s2_te1,
        y_years=None,
        backbone_candidate=backbone_cand,
        stai_pi_min=pi_g,
        stai_kappa_max=kap_g,
        ssl_target_mode=args.ssl_target_mode,
        horizons=horizons,
        box=CA_BOX,
        n_opt_starts=n_starts,
        daily_ssl_stride_days=daily_str,
        explicit_train_start=s2_tr0,
        explicit_train_end=s2_tr1,
        allow_history_gap=True,  # 2010-2015 history only, zero training labels (§2)
    )

    # Positive & Negative development simulations (seeds 2026-2033)
    sim_dur = 270.0 if args.smoke_cpu else 2555.0
    pos_sim_cats = simulate_b1_calibrated_pretrain_catalogs(
        dev_active["backbone_model"],
        n_catalogs=1 if args.smoke_cpu else 4,
        duration_days=sim_dur,
        burnin_days=90.0,
        base_seed=2026,
        num_workers=int(args.num_cpu_workers),
        plant_non_etas=True,
        apply_stai=True,
    )
    neg_sim_cats = simulate_b1_calibrated_pretrain_catalogs(
        dev_active["backbone_model"],
        n_catalogs=1 if args.smoke_cpu else 2,
        duration_days=sim_dur,
        burnin_days=90.0,
        base_seed=2030,
        num_workers=int(args.num_cpu_workers),
        plant_non_etas=False,
        apply_stai=True,
    )
    sim_t0 = datetime(1990, 1, 1, tzinfo=timezone.utc)
    sim_split_eval0 = sim_t0 + timedelta(days=0.65 * sim_dur)
    sim_split_end = sim_t0 + timedelta(days=sim_dur)

    pos_sim_splits = [
        prepare_y_clipped_split(
            ev_c,
            eval_start=sim_split_eval0,
            eval_end=sim_split_end,
            y_years=None,
            backbone_candidate=backbone_cand,
            stai_pi_min=pi_g,
            stai_kappa_max=kap_g,
            ssl_target_mode=args.ssl_target_mode,
            horizons=(("h7", 7.0, ev_str_7d),),
            box=CA_BOX,
            n_opt_starts=n_starts,
            daily_ssl_stride_days=daily_str,
            explicit_train_start=sim_t0,
            explicit_train_end=sim_split_eval0,
        )
        for ev_c in pos_sim_cats
    ]
    neg_sim_splits = [
        prepare_y_clipped_split(
            ev_c,
            eval_start=sim_split_eval0,
            eval_end=sim_split_end,
            y_years=None,
            backbone_candidate=backbone_cand,
            stai_pi_min=pi_g,
            stai_kappa_max=kap_g,
            ssl_target_mode=args.ssl_target_mode,
            horizons=(("h7", 7.0, ev_str_7d),),
            box=CA_BOX,
            n_opt_starts=n_starts,
            daily_ssl_stride_days=daily_str,
            explicit_train_start=sim_t0,
            explicit_train_end=sim_split_eval0,
        )
        for ev_c in neg_sim_cats
    ]

    # Pretraining simulation banks for the two CA dev splits
    sim_ssl_act, _ = build_sim_pretrain_bank(
        dev_active["backbone_model"],
        dev_active["grid"],
        CA_BOX,
        n_catalogs=n_sim_pre,
        duration_days=730.0 if args.smoke_cpu else 2190.0,
        horizon_days=7.0,
        ssl_target_mode=args.ssl_target_mode,
        base_seed=202610,
        num_cpu_workers=int(args.num_cpu_workers),
        ssl_stride_days=14.0 if args.smoke_cpu else 3.0,
    )
    sim_ssl_qui, _ = build_sim_pretrain_bank(
        dev_quiet["backbone_model"],
        dev_quiet["grid"],
        CA_BOX,
        n_catalogs=n_sim_pre,
        duration_days=730.0 if args.smoke_cpu else 2190.0,
        horizon_days=7.0,
        ssl_target_mode=args.ssl_target_mode,
        base_seed=202620,
        num_cpu_workers=int(args.num_cpu_workers),
        ssl_stride_days=14.0 if args.smoke_cpu else 3.0,
    )

    ssl_bank_act = concat_ssl_tensor_dicts([sim_ssl_act, dev_active["real_daily_ssl"]])
    ssl_bank_qui = concat_ssl_tensor_dicts([sim_ssl_qui, dev_quiet["real_daily_ssl"]])

    def _score_scale_set(scale_set: tuple[str, ...]) -> dict[str, Any]:
        seed_ig7_ca: list[float] = []
        seed_ig1_ca: list[float] = []
        seed_ig7_pos: list[float] = []
        ev_tot_7 = float(
            dev_active["horizons"]["h7"]["obs_window_counts"].sum()
            + dev_quiet["horizons"]["h7"]["obs_window_counts"].sum()
        )
        ev_tot_1 = float(
            dev_active["horizons"]["h1"]["obs_window_counts"].sum()
            + dev_quiet["horizons"]["h1"]["obs_window_counts"].sum()
        )
        bb_ll7 = float(
            dev_active["horizons"]["h7"]["baselines"]["backbone"]["window_ll"].sum()
            + dev_quiet["horizons"]["h7"]["baselines"]["backbone"]["window_ll"].sum()
        )
        bb_ll1 = float(
            dev_active["horizons"]["h1"]["baselines"]["backbone"]["window_ll"].sum()
            + dev_quiet["horizons"]["h1"]["baselines"]["backbone"]["window_ll"].sum()
        )

        for s in range(n_seeds):
            enc_a = pretrain_jepa_ssl_encoder(ssl_bank_act, CA_BOX, scale_set, seed=s, epochs=ep_ssl, device=device)
            ft_a = finetune_and_score_arm(enc_a, dev_active, shrinkage, ep_ft, seed=s, device=device)

            enc_q = pretrain_jepa_ssl_encoder(ssl_bank_qui, CA_BOX, scale_set, seed=s + 50, epochs=ep_ssl, device=device)
            ft_q = finetune_and_score_arm(enc_q, dev_quiet, shrinkage, ep_ft, seed=s + 50, device=device)

            ll7 = float(ft_a["h7"]["window_ll"].sum() + ft_q["h7"]["window_ll"].sum())
            ll1 = float(ft_a["h1"]["window_ll"].sum() + ft_q["h1"]["window_ll"].sum())
            seed_ig7_ca.append((ll7 - bb_ll7) / max(ev_tot_7, 1.0))
            seed_ig1_ca.append((ll1 - bb_ll1) / max(ev_tot_1, 1.0))

            pos_num, pos_den = 0.0, 0.0
            for idx_p, ps in enumerate(pos_sim_splits):
                pos_ssl_bank = concat_ssl_tensor_dicts([sim_ssl_act, ps["real_daily_ssl"]])
                enc_p = pretrain_jepa_ssl_encoder(
                    pos_ssl_bank, CA_BOX, scale_set, seed=s + 200 + idx_p, epochs=ep_ssl, device=device
                )
                ft_p = finetune_and_score_arm(enc_p, ps, shrinkage, ep_ft, seed=s + 200 + idx_p, device=device)
                pos_num += float(
                    ft_p["h7"]["window_ll"].sum() - ps["horizons"]["h7"]["baselines"]["backbone"]["window_ll"].sum()
                )
                pos_den += float(ps["horizons"]["h7"]["obs_window_counts"].sum())
            seed_ig7_pos.append(pos_num / max(pos_den, 1.0))

        return {
            "scales": list(scale_set),
            "mean_delta_ig7_vs_backbone_ca_dev": float(np.mean(seed_ig7_ca)),
            "mean_delta_ig1_vs_backbone_ca_dev": float(np.mean(seed_ig1_ca)),
            "mean_delta_ig7_vs_backbone_pos_sim": float(np.mean(seed_ig7_pos)),
            "per_seed_delta_ig7_ca_dev": [float(x) for x in seed_ig7_ca],
            "per_seed_delta_ig1_ca_dev": [float(x) for x in seed_ig1_ca],
            "per_seed_delta_ig7_pos_sim": [float(x) for x in seed_ig7_pos],
        }

    single_candidates = {sc: _score_scale_set((sc,)) for sc in ("macro", "meso", "fast")}
    best_single = max(
        ("macro", "meso", "fast"),
        key=lambda sc: (
            round(single_candidates[sc]["mean_delta_ig7_vs_backbone_ca_dev"], 12),
            round(single_candidates[sc]["mean_delta_ig7_vs_backbone_pos_sim"], 12),
        ),
    )
    cur_scales: tuple[str, ...] = (best_single,)
    cur_eval = single_candidates[best_single]

    min_pos_seeds = max(1, int(math.ceil(0.75 * n_seeds)))  # 6 of 8 in full run (§4)
    remaining = [sc for sc in ("macro", "meso", "fast") if sc != best_single]
    addition_log = []
    for _step in range(len(remaining)):
        best_next = None
        best_next_eval = None
        best_gain = -1e9
        for cand_sc in remaining:
            trial_set = tuple(s for s in ("macro", "meso", "fast") if s in (*cur_scales, cand_sc))
            tr_ev = _score_scale_set(trial_set)
            diffs_7 = np.asarray(tr_ev["per_seed_delta_ig7_ca_dev"]) - np.asarray(cur_eval["per_seed_delta_ig7_ca_dev"])
            gain_7 = float(np.mean(diffs_7))
            gain_1 = float(tr_ev["mean_delta_ig1_vs_backbone_ca_dev"] - cur_eval["mean_delta_ig1_vs_backbone_ca_dev"])
            gain_pos = float(tr_ev["mean_delta_ig7_vs_backbone_pos_sim"] - cur_eval["mean_delta_ig7_vs_backbone_pos_sim"])
            n_pos_s = int(np.sum(diffs_7 > 0.0))
            passes_rule = bool(
                gain_7 >= 0.002
                and n_pos_s >= min_pos_seeds
                and gain_1 >= -0.003
                and gain_pos >= 0.0
            )
            addition_log.append(
                {
                    "trial_scales": list(trial_set),
                    "added_scale": cand_sc,
                    "gain_7d_ca_dev": gain_7,
                    "n_seeds_positive": n_pos_s,
                    "required_seeds_positive": min_pos_seeds,
                    "gain_1d_ca_dev": gain_1,
                    "gain_7d_pos_sim": gain_pos,
                    "passes_sec4_nomination": passes_rule,
                }
            )
            if passes_rule and gain_7 > best_gain:
                best_gain = gain_7
                best_next = trial_set
                best_next_eval = tr_ev
        if best_next is None or best_next_eval is None:
            break
        cur_scales = best_next
        cur_eval = best_next_eval
        remaining = [sc for sc in remaining if sc not in cur_scales]

    # Verify negative dev simulations under nominated scales + 1-SE damping gate
    neg_sim_checks = []
    for idx_n, ns in enumerate(neg_sim_splits):
        enc_n = pretrain_jepa_ssl_encoder(
            ns["real_daily_ssl"], CA_BOX, cur_scales, seed=700 + idx_n, epochs=ep_ssl, device=device
        )
        ft_n = finetune_and_score_arm(enc_n, ns, shrinkage, ep_ft, seed=700 + idx_n, device=device)
        d_neg = float(
            (ft_n["h7"]["window_ll"].sum() - ns["horizons"]["h7"]["baselines"]["backbone"]["window_ll"].sum())
            / max(ns["horizons"]["h7"]["obs_window_counts"].sum(), 1.0)
        )
        neg_sim_checks.append(
            {
                "neg_sim_index": idx_n,
                "gamma_star": ft_n["h7"]["gamma_star"],
                "delta_ig7_vs_backbone": d_neg,
            }
        )

    return {
        "stage": "step_a2_a3_dev",
        "governance_label": "exploratory_smoke_cpu" if args.smoke_cpu else "development_steps_a2_a3",
        "provenance": compute_track_a_provenance("pre_push_ba_dev", require_clean_tree=False),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "backbone_candidate": backbone_cand,
        "ssl_target_mode": args.ssl_target_mode,
        "damping_se_threshold": se_thresh,
        "single_scale_evaluations": single_candidates,
        "nominated_a_jepa_single": [best_single],
        "nominated_a_jepa_multi": list(cur_scales),
        "scale_addition_log": addition_log,
        "negative_dev_sim_damping_checks": neg_sim_checks,
    }


def _run_arms_on_unit_across_y(
    events_unit_m20: list[EarthquakeEvent],
    eval_start: datetime,
    eval_end: datetime,
    y_list: tuple[int, ...],
    scale_contrast_y: tuple[int, ...],
    include_y4_attribution: bool,
    backbone_cand: str,
    stai_pi_min: float,
    stai_kappa_max: float,
    ssl_target_mode: str,
    primary_scales: tuple[str, ...],
    single_scales: tuple[str, ...],
    multi_scales: tuple[str, ...],
    shrinkage: AnchoredProximalShrinkage,
    n_seeds: int,
    ep_ssl: int,
    ep_ft: int,
    n_sim_pre: int,
    num_cpu_workers: int,
    horizons: tuple[tuple[str, float, float], ...],
    device: torch.device,
    unit_tag: str,
    per_window_sink: list[dict[str, Any]],
) -> dict[str, Any]:
    """Execute §5 arms across ``y_list`` for a single fold (Step A4) or simulated catalogue (Step A5)."""
    by_y: dict[int, Any] = {}
    for y_val in y_list:
        sp = prepare_y_clipped_split(
            events_unit_m20,
            eval_start=eval_start,
            eval_end=eval_end,
            y_years=float(y_val),
            backbone_candidate=backbone_cand,
            stai_pi_min=stai_pi_min,
            stai_kappa_max=stai_kappa_max,
            ssl_target_mode=ssl_target_mode,
            horizons=horizons,
            box=CA_BOX,
            n_opt_starts=4,
            daily_ssl_stride_days=1.0,
        )
        sim_ssl_y, sim_sup_y = build_sim_pretrain_bank(
            sp["b1_ml_model"] if backbone_cand != "1C" else sp["b1_fixed_model"],
            sp["grid"],
            CA_BOX,
            n_catalogs=n_sim_pre,
            duration_days=max(730.0, min(float(y_val) * 365.25, 2920.0)),
            horizon_days=7.0,
            ssl_target_mode=ssl_target_mode,
            base_seed=40000 + 97 * int(y_val) + (abs(hash(unit_tag)) % 1000),
            num_cpu_workers=num_cpu_workers,
        )
        combined_ssl = concat_ssl_tensor_dicts([sim_ssl_y, sp["real_daily_ssl"]])

        # Optional Y=4 full-history attribution dataset (mechanism only, §5)
        full_hist_ssl: dict[str, torch.Tensor] | None = None
        if include_y4_attribution and int(y_val) == 4:
            ev_full_pre = [e for e in events_unit_m20 if e.time < eval_start]
            if ev_full_pre:
                fh_start = ev_full_pre[0].time
                fh_dates = rolling_dates(fh_start + timedelta(days=90.0), eval_start - timedelta(days=7.0), 1.0)
                ds_fh = MultiScaleCatalogDataset(
                    ev_full_pre,
                    fh_dates,
                    horizons_days=7.0,
                    mag_min=2.8,
                    context_mag_min=2.0,
                    ssl_block_geometry="disjoint_block_stack",
                    ssl_target_mode=ssl_target_mode,
                    backbone_etas=sp["backbone_model"],
                    train_end_time=eval_start,
                    catalog_start_time=fh_start,
                    **CA_BOX,
                )
                full_hist_ssl = concat_ssl_tensor_dicts([sim_ssl_y, ds_fh.build_disjoint_ssl_tensors()])

        arm_names = ["a_jepa_arm_i", "a0_sim_ft", "a0_real_ft"]
        if int(y_val) in scale_contrast_y:
            arm_names.extend(["a_jepa_single", "a_jepa_multi"])
        if include_y4_attribution and int(y_val) == 4:
            arm_names.extend(["attr_real_only_jepa", "attr_sim_only_jepa", "attr_full_history_jepa"])

        arm_ll: dict[str, dict[str, list[np.ndarray]]] = {
            a: {h_tag: [] for h_tag, _, _ in horizons} for a in arm_names
        }
        arm_gammas: dict[str, dict[str, list[float]]] = {
            a: {h_tag: [] for h_tag, _, _ in horizons} for a in arm_names
        }

        for s in range(n_seeds):
            enc_i = pretrain_jepa_ssl_encoder(
                combined_ssl, CA_BOX, primary_scales, seed=s + 100 * y_val, epochs=ep_ssl, device=device
            )
            res_i = finetune_and_score_arm(enc_i, sp, shrinkage, ep_ft, seed=s + 100 * y_val, device=device)

            enc_sim = pretrain_sim_supervised_encoder(
                sim_sup_y, CA_BOX, primary_scales, 7.0, seed=s + 100 * y_val, epochs=ep_ssl, device=device
            )
            res_sim = finetune_and_score_arm(enc_sim, sp, shrinkage, ep_ft, seed=s + 100 * y_val, device=device)

            torch.manual_seed(s + 900 + 100 * y_val)
            enc_real0 = make_track_a_hjepa_model(CA_BOX, active_scales=primary_scales).to(device)
            res_real0 = finetune_and_score_arm(enc_real0, sp, shrinkage, ep_ft, seed=s + 100 * y_val, device=device)

            seed_map: dict[str, dict[str, Any]] = {
                "a_jepa_arm_i": res_i,
                "a0_sim_ft": res_sim,
                "a0_real_ft": res_real0,
            }
            if int(y_val) in scale_contrast_y:
                if single_scales == primary_scales:
                    seed_map["a_jepa_single"] = res_i
                else:
                    enc_sg = pretrain_jepa_ssl_encoder(
                        combined_ssl, CA_BOX, single_scales, seed=s + 300 + 100 * y_val, epochs=ep_ssl, device=device
                    )
                    seed_map["a_jepa_single"] = finetune_and_score_arm(
                        enc_sg, sp, shrinkage, ep_ft, seed=s + 300 + 100 * y_val, device=device
                    )
                if multi_scales == primary_scales:
                    seed_map["a_jepa_multi"] = res_i
                elif multi_scales == single_scales:
                    seed_map["a_jepa_multi"] = seed_map["a_jepa_single"]
                else:
                    enc_ml = pretrain_jepa_ssl_encoder(
                        combined_ssl, CA_BOX, multi_scales, seed=s + 500 + 100 * y_val, epochs=ep_ssl, device=device
                    )
                    seed_map["a_jepa_multi"] = finetune_and_score_arm(
                        enc_ml, sp, shrinkage, ep_ft, seed=s + 500 + 100 * y_val, device=device
                    )

            if include_y4_attribution and int(y_val) == 4:
                enc_ro = pretrain_jepa_ssl_encoder(
                    sp["real_daily_ssl"], CA_BOX, primary_scales, seed=s + 1400, epochs=ep_ssl, device=device
                )
                seed_map["attr_real_only_jepa"] = finetune_and_score_arm(
                    enc_ro, sp, shrinkage, ep_ft, seed=s + 1400, device=device
                )
                enc_so = pretrain_jepa_ssl_encoder(
                    sim_ssl_y, CA_BOX, primary_scales, seed=s + 1500, epochs=ep_ssl, device=device
                )
                seed_map["attr_sim_only_jepa"] = finetune_and_score_arm(
                    enc_so, sp, shrinkage, ep_ft, seed=s + 1500, device=device
                )
                enc_fh = pretrain_jepa_ssl_encoder(
                    full_hist_ssl if full_hist_ssl is not None else combined_ssl,
                    CA_BOX,
                    primary_scales,
                    seed=s + 1600,
                    epochs=ep_ssl,
                    device=device,
                )
                seed_map["attr_full_history_jepa"] = finetune_and_score_arm(
                    enc_fh, sp, shrinkage, ep_ft, seed=s + 1600, device=device
                )

            for a_name, h_res in seed_map.items():
                for h_tag, _, _ in horizons:
                    arm_ll[a_name][h_tag].append(h_res[h_tag]["window_ll"])
                    arm_gammas[a_name][h_tag].append(float(h_res[h_tag]["gamma_star"]))
                    per_window_sink.append(
                        {
                            "unit": unit_tag,
                            "y_years": int(y_val),
                            "horizon": h_tag,
                            "arm": a_name,
                            "seed": int(s),
                            "gamma_star": float(h_res[h_tag]["gamma_star"]),
                            "window_ll": [float(v) for v in h_res[h_tag]["window_ll"]],
                        }
                    )

        for h_tag, _, _ in horizons:
            hd = sp["horizons"][h_tag]
            per_window_sink.append(
                {
                    "unit": unit_tag,
                    "y_years": int(y_val),
                    "horizon": h_tag,
                    "arm": "obs_counts_and_baselines",
                    "obs_window_counts": [int(round(v)) for v in hd["obs_window_counts"]],
                    "B1_ml_window_ll": [float(v) for v in hd["baselines"]["B1_ml"]["window_ll"]],
                    "B1_fixed_window_ll": [float(v) for v in hd["baselines"]["B1_fixed"]["window_ll"]],
                    "B0_ml_window_ll": [float(v) for v in hd["baselines"]["B0_ml"]["window_ll"]],
                    "backbone_window_ll": [float(v) for v in hd["baselines"]["backbone"]["window_ll"]],
                }
            )

        by_y[int(y_val)] = {
            "split": sp,
            "arm_ll": {
                a: {h_tag: np.stack(arm_ll[a][h_tag], axis=0) for h_tag, _, _ in horizons}
                for a in arm_names
            },
            "arm_gammas": arm_gammas,
        }
    return by_y


def _load_push_ba_lock_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.smoke_cpu:
        raise DataRoleViolationError("--smoke-cpu is forbidden on post-Push-B_A stages (step_a4 / step_a5)")
    if args.phase != "post_push_ba_locked" or not args.confirm_push_ba_lock:
        raise DataRoleViolationError(
            "Steps A4 and A5 require --phase post_push_ba_locked and --confirm-push-ba-lock after Push B_A"
        )
    if args.push_ba_manifest is None and not args.allow_unmanifested_lock_for_test:
        raise DataRoleViolationError(
            "Steps A4 and A5 require --push-ba-manifest pointing to the committed Push B_A lock JSON (§8)!"
        )
    if args.push_ba_manifest is not None:
        manifest = json.loads(Path(args.push_ba_manifest).read_text(encoding="utf-8"))
    else:
        manifest = {}

    req_clean = bool(manifest.get("require_clean_tree", not args.allow_unmanifested_lock_for_test))
    prov = compute_track_a_provenance(
        "post_push_ba_locked",
        expected_blob_sha256=manifest.get("expected_blob_sha256"),
        require_clean_tree=req_clean,
    )
    backbone = normalize_backbone_candidate(str(manifest.get("backbone_candidate", args.backbone_candidate)))
    if backbone == "auto_a1":
        raise DataRoleViolationError(
            "post_push_ba_locked forbids backbone_candidate='auto_a1'; Push B_A must lock '1A', '1B', or '1C' explicitly!"
        )
    default_pi, default_kap = (0.05, 10.0) if args.stai_guards == "sensitivity_005_10" else (0.02, 25.0)
    default_se = 1.5 if args.damping_se_rule == "se_1p5_conservative" else 1.0
    single_sc = tuple(manifest.get("single_scales", ("meso",)))
    multi_sc = tuple(manifest.get("multi_scales", ("macro", "meso", "fast")))
    primary_sc = tuple(manifest.get("primary_scales", multi_sc))
    return {
        "provenance": prov,
        "backbone_candidate": backbone,
        "stai_pi_min": float(manifest.get("stai_pi_min", default_pi)),
        "stai_kappa_max": float(manifest.get("stai_kappa_max", default_kap)),
        "damping_se_threshold": float(manifest.get("damping_se_threshold", default_se)),
        "single_scales": single_sc,
        "multi_scales": multi_sc,
        "primary_scales": primary_sc,
        "expected_sim_sha256": manifest.get("expected_sim_sha256", args.expected_sim_sha256),
    }


def run_step_a4_ca_1998_2009(args: argparse.Namespace, per_window_sink: list[dict[str, Any]]) -> dict[str, Any]:
    """Execute Step A4 (§5-§7): retrospective validation on the 4 folds 1998-2009."""
    lock_cfg = _load_push_ba_lock_config(args)
    t_start = time.time()
    device = configure_torch_device(args.device)
    cat_path = resolve_ca_catalog_path(args.ca_catalog)
    events_ca = load_track_a_ca_events(cat_path)
    shrinkage = AnchoredProximalShrinkage(se_threshold=float(lock_cfg["damping_se_threshold"]))
    horizons = (("h1", 1.0, 7.0), ("h7", 7.0, 7.0))
    n_seeds = 8 if args.seeds is None else int(args.seeds)

    fold_units = []
    for fold_name, y0, y1 in TRACK_A_RETROSPECTIVE_FOLDS:
        ev_start = datetime(y0, 1, 1, tzinfo=timezone.utc)
        ev_end = datetime(y1, 1, 1, tzinfo=timezone.utc)
        enforce_track_a_window_guard(
            rolling_dates(ev_start, ev_end - timedelta(days=7.0), 7.0),
            7.0,
            phase="post_push_ba_locked",
            forbid_track_b_folds=True,
            forbid_post2018=True,
        )
        res_fold = _run_arms_on_unit_across_y(
            events_ca,
            eval_start=ev_start,
            eval_end=ev_end,
            y_list=(2, 4, 8, 16),
            scale_contrast_y=(2, 4, 8),
            include_y4_attribution=True,
            backbone_cand=lock_cfg["backbone_candidate"],
            stai_pi_min=lock_cfg["stai_pi_min"],
            stai_kappa_max=lock_cfg["stai_kappa_max"],
            ssl_target_mode=args.ssl_target_mode,
            primary_scales=lock_cfg["primary_scales"],
            single_scales=lock_cfg["single_scales"],
            multi_scales=lock_cfg["multi_scales"],
            shrinkage=shrinkage,
            n_seeds=n_seeds,
            ep_ssl=int(args.epochs_stage1),
            ep_ft=int(args.epochs_finetune),
            n_sim_pre=int(args.n_sim_pretrain),
            num_cpu_workers=int(args.num_cpu_workers),
            horizons=horizons,
            device=device,
            unit_tag=fold_name,
            per_window_sink=per_window_sink,
        )
        fold_units.append((fold_name, res_fold))

    def _collect(arm_key: str, h_tag: str, y_set: tuple[int, ...], baseline: bool = False) -> list[dict[int, np.ndarray]]:
        out = []
        for _, rf in fold_units:
            d_u = {}
            for y in y_set:
                if baseline:
                    d_u[y] = rf[y]["split"]["horizons"][h_tag]["baselines"][arm_key]["window_ll"]
                else:
                    d_u[y] = rf[y]["arm_ll"][arm_key][h_tag]
            out.append(d_u)
        return out

    obs_7d = [rf[2]["split"]["horizons"]["h7"]["obs_window_counts"] for _, rf in fold_units]
    obs_1d = [rf[2]["split"]["horizons"]["h1"]["obs_window_counts"] for _, rf in fold_units]

    c_a1_7d = joint_across_y_block_bootstrap_ci(
        _collect("a_jepa_arm_i", "h7", (2, 4, 8)), _collect("a0_sim_ft", "h7", (2, 4, 8)), obs_7d, y_values=(2, 4, 8)
    )
    c_a2_ml_7d = joint_across_y_block_bootstrap_ci(
        _collect("a_jepa_arm_i", "h7", (2, 4, 8)),
        _collect("B1_ml", "h7", (2, 4, 8), baseline=True),
        obs_7d,
        y_values=(2, 4, 8),
    )
    c_a2_fix_7d = joint_across_y_block_bootstrap_ci(
        _collect("a_jepa_arm_i", "h7", (2, 4, 8)),
        _collect("B1_fixed", "h7", (2, 4, 8), baseline=True),
        obs_7d,
        y_values=(2, 4, 8),
    )
    c_a3_7d = joint_across_y_block_bootstrap_ci(
        _collect("a_jepa_multi", "h7", (2, 4, 8)), _collect("a_jepa_single", "h7", (2, 4, 8)), obs_7d, y_values=(2, 4, 8)
    )

    # Secondary endpoints: 1d pooled Y in {2,4,8} and 7d at Y = 16
    c_a1_1d = joint_across_y_block_bootstrap_ci(
        _collect("a_jepa_arm_i", "h1", (2, 4, 8)), _collect("a0_sim_ft", "h1", (2, 4, 8)), obs_1d, y_values=(2, 4, 8)
    )
    c_a1_y16_7d = joint_across_y_block_bootstrap_ci(
        _collect("a_jepa_arm_i", "h7", (16,)), _collect("a0_sim_ft", "h7", (16,)), obs_7d, y_values=(16,)
    )

    return {
        "stage": "step_a4_ca_1998_2009",
        "governance_label": "retrospective_validation",  # NEVER 'blind' or 'confirmed' (§2, §7)!
        "disclosure": "1998-2009 folds were previously scored in Stage 3; real-data results are retrospective validation only.",
        "provenance": lock_cfg["provenance"],
        "elapsed_seconds": round(time.time() - t_start, 2),
        "primary_7d_pooled_y_2_4_8": {
            "claim_A1_jepa_vs_a0_sim_ft": {**c_a1_7d, "retrospective_label": classify_retrospective_label(c_a1_7d["ci95"])},
            "claim_A2_vs_B1_ml": {**c_a2_ml_7d, "retrospective_label": classify_retrospective_label(c_a2_ml_7d["ci95"])},
            "claim_A2_vs_B1_fixed": {**c_a2_fix_7d, "retrospective_label": classify_retrospective_label(c_a2_fix_7d["ci95"])},
            "claim_A3_multi_vs_single": {**c_a3_7d, "point_ge_zero_for_A3": bool(c_a3_7d["point"] >= 0.0)},
        },
        "secondary": {
            "h1_pooled_y_2_4_8_jepa_vs_a0_sim_ft": c_a1_1d,
            "h7_y16_jepa_vs_a0_sim_ft": c_a1_y16_7d,
        },
    }


def invoke_external_simulator_cli(
    sim_cmd: str,
    mode: str,
    seed: int,
    out_csv: Path,
    reuse_existing: bool = False,
) -> list[EarthquakeEvent]:
    """Invoke §9 external simulator CLI ``simulate --mode ... --seed INT --out PATH``."""
    tokens = shlex.split(sim_cmd)
    for tok in tokens:
        cand_p = Path(tok).expanduser()
        if cand_p.suffix.lower() in (".py", ".sh", ".exe", ".bin") or cand_p.exists():
            res_p = cand_p.resolve()
            if res_p.is_relative_to(ROOT.resolve()) and "python" not in res_p.name.lower():
                raise DataRoleViolationError(
                    f"External simulator script/executable {res_p} must reside OUTSIDE repository {ROOT} (§9)!"
                )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not (reuse_existing and out_csv.exists()):
        cmd = [*tokens, "--mode", str(mode), "--seed", str(int(seed)), "--out", str(out_csv)]
        subprocess.run(cmd, check=True)
    evs = load_csv_events_strict_cutoff(
        out_csv,
        cutoff_utc=datetime(2200, 1, 1, tzinfo=timezone.utc),
        min_mag=2.0,
        box=CA_BOX,
    )
    if not evs:
        raise RuntimeError(f"External simulator produced 0 events for mode={mode!r}, seed={seed}")
    span_yr = (evs[-1].time - evs[0].time).total_seconds() / (86400.0 * 365.25)
    if span_yr < 11.5:
        raise RuntimeError(f"External simulator catalogue span {span_yr:.2f} yr < required 12 yr (§9)")
    return [e for e in evs if e.depth_km <= 60.0]


def run_step_a5_external_sim(args: argparse.Namespace, per_window_sink: list[dict[str, Any]]) -> dict[str, Any]:
    """Execute Step A5 (§5-§9): single-pass confirmation on out-of-repo SHA-256-verified simulator."""
    lock_cfg = _load_push_ba_lock_config(args)
    if not args.external_sim_cmd or not args.external_sim_archive or not lock_cfg["expected_sim_sha256"]:
        raise DataRoleViolationError(
            "step_a5_external_sim requires --external-sim-cmd, --external-sim-archive, and --expected-sim-sha256"
        )
    sim_verify = verify_external_simulator_outside_repo(
        Path(args.external_sim_archive), str(lock_cfg["expected_sim_sha256"])
    )
    t_start = time.time()
    device = configure_torch_device(args.device)
    shrinkage = AnchoredProximalShrinkage(se_threshold=float(lock_cfg["damping_se_threshold"]))
    horizons = (("h1", 1.0, 7.0), ("h7", 7.0, 7.0))
    cache_dir = Path(args.external_sim_cache_dir or (ROOT.parent / "stage4_external_sim_runs"))
    if cache_dir.resolve().is_relative_to(ROOT.resolve()):
        raise DataRoleViolationError(f"External simulator output directory {cache_dir} must reside OUTSIDE repository {ROOT}!")
    # §5 specifies 3 seeds per catalogue in Step A5 (vs 8 seeds in Step A4)
    n_seeds = 3 if args.seeds is None else int(args.seeds)

    suites = {
        "positive": [10000 + i for i in range(24)],
        "negative_etas": [11000 + i for i in range(10)],
        "completeness_drift": [12000 + i for i in range(10)],
    }
    suite_units: dict[str, list[dict[int, Any]]] = {k: [] for k in suites}

    for mode, seed_list in suites.items():
        for cat_seed in seed_list:
            csv_p = cache_dir / f"{mode}_seed_{cat_seed}.csv"
            evs = invoke_external_simulator_cli(
                args.external_sim_cmd, mode, cat_seed, csv_p, reuse_existing=bool(args.reuse_external_sim_cache)
            )
            ev_end = evs[-1].time + timedelta(seconds=1)
            ev_start = ev_end - timedelta(days=round(4.0 * 365.25))  # Last 4 years = test period (§9)
            unit_res = _run_arms_on_unit_across_y(
                evs,
                eval_start=ev_start,
                eval_end=ev_end,
                y_list=(2, 4, 8),
                scale_contrast_y=(2, 4, 8),
                include_y4_attribution=False,
                backbone_cand=lock_cfg["backbone_candidate"],
                stai_pi_min=lock_cfg["stai_pi_min"],
                stai_kappa_max=lock_cfg["stai_kappa_max"],
                ssl_target_mode=args.ssl_target_mode,
                primary_scales=lock_cfg["primary_scales"],
                single_scales=lock_cfg["single_scales"],
                multi_scales=lock_cfg["multi_scales"],
                shrinkage=shrinkage,
                n_seeds=n_seeds,
                ep_ssl=int(args.epochs_stage1),
                ep_ft=int(args.epochs_finetune),
                n_sim_pre=int(args.n_sim_pretrain),
                num_cpu_workers=int(args.num_cpu_workers),
                horizons=horizons,
                device=device,
                unit_tag=f"{mode}_{cat_seed}",
                per_window_sink=per_window_sink,
            )
            suite_units[mode].append(unit_res)

    def _suite_ci(mode: str, arm_a: str, arm_b: str, b_is_base: bool = False) -> dict[str, Any]:
        units = suite_units[mode]
        a_l = [{y: u[y]["arm_ll"][arm_a]["h7"] for y in (2, 4, 8)} for u in units]
        if b_is_base:
            b_l = [{y: u[y]["split"]["horizons"]["h7"]["baselines"][arm_b]["window_ll"] for y in (2, 4, 8)} for u in units]
        else:
            b_l = [{y: u[y]["arm_ll"][arm_b]["h7"] for y in (2, 4, 8)} for u in units]
        obs_l = [u[2]["split"]["horizons"]["h7"]["obs_window_counts"] for u in units]
        return joint_across_y_block_bootstrap_ci(
            a_l, b_l, obs_l, y_values=(2, 4, 8), resample_outer_units=True
        )

    pos_a1 = _suite_ci("positive", "a_jepa_arm_i", "a0_sim_ft")
    pos_a2_ml = _suite_ci("positive", "a_jepa_arm_i", "B1_ml", b_is_base=True)
    pos_a2_fix = _suite_ci("positive", "a_jepa_arm_i", "B1_fixed", b_is_base=True)
    pos_a3 = _suite_ci("positive", "a_jepa_multi", "a_jepa_single")
    neg_eq = _suite_ci("negative_etas", "a_jepa_arm_i", "backbone", b_is_base=True)
    drf_eq = _suite_ci("completeness_drift", "a_jepa_arm_i", "backbone", b_is_base=True)

    a4_a3_nonneg = False
    if args.a4_summary and Path(args.a4_summary).exists():
        a4_doc = json.loads(Path(args.a4_summary).read_text(encoding="utf-8"))
        a4_a3_nonneg = bool(
            a4_doc.get("primary_7d_pooled_y_2_4_8", {})
            .get("claim_A3_multi_vs_single", {})
            .get("point_ge_zero_for_A3", False)
        )

    # §7 Strict Confirmation Rules (entire negative/drift CI inside [-0.005, +0.005]!)
    neg_inside = bool(neg_eq["ci95"][0] >= -0.005 and neg_eq["ci95"][1] <= 0.005)
    drf_inside = bool(drf_eq["ci95"][0] >= -0.005 and drf_eq["ci95"][1] <= 0.005)
    a1_confirmed = bool(pos_a1["ci95"][0] > 0.0)
    a2_confirmed = bool(pos_a2_ml["ci95"][0] > 0.0 and pos_a2_fix["ci95"][0] > 0.0 and neg_inside and drf_inside)
    a3_confirmed = bool(pos_a3["ci95"][0] > 0.0 and a4_a3_nonneg)

    if a1_confirmed and a3_confirmed:
        permitted_name = "ETAS-nested H-JEPA"
    elif a1_confirmed and not a3_confirmed:
        permitted_name = "ETAS-JEPA"
    elif a2_confirmed and not a1_confirmed:
        permitted_name = "ETAS-nested neural readout (self-supervision gave no measurable benefit)"
    else:
        permitted_name = "negative result"

    return {
        "stage": "step_a5_external_sim",
        "governance_label": "confirmed_in_simulation_evaluation",
        "scope_limitation": (
            "Simulation confirmation shows the model finds planted non-ETAS structure of this kind; "
            "it does not show that such structure exists in California (§9)."
        ),
        "external_simulator_verification": sim_verify,
        "provenance": lock_cfg["provenance"],
        "elapsed_seconds": round(time.time() - t_start, 2),
        "primary_7d_pooled_y_2_4_8": {
            "positive_A1_jepa_vs_a0_sim_ft": pos_a1,
            "positive_A2_vs_B1_ml": pos_a2_ml,
            "positive_A2_vs_B1_fixed": pos_a2_fix,
            "positive_A3_multi_vs_single": pos_a3,
            "negative_etas_vs_backbone": {**neg_eq, "whole_ci_inside_pm_0p005": neg_inside},
            "completeness_drift_vs_backbone": {**drf_eq, "whole_ci_inside_pm_0p005": drf_inside},
        },
        "verdicts": {
            "claim_A1_confirmed_in_simulation": a1_confirmed,
            "claim_A2_confirmed_in_simulation": a2_confirmed,
            "claim_A3_confirmed_in_simulation": a3_confirmed,
            "a4_multi_vs_single_point_ge_zero": a4_a3_nonneg,
            "binding_rule9_method_name": permitted_name,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 4 Track A Benchmark Runner")
    p.add_argument(
        "--stage",
        required=True,
        choices=["step_a1_gates", "step_a2_a3_dev", "step_a4_ca_1998_2009", "step_a5_external_sim"],
    )
    p.add_argument("--phase", default="pre_push_ba_dev", choices=["pre_push_ba_dev", "post_push_ba_locked"])
    p.add_argument("--forbid-track-b-folds", action="store_true", default=True)
    p.add_argument("--forbid-post2018", action="store_true", default=True)
    p.add_argument("--confirm-push-ba-lock", action="store_true", default=False)
    p.add_argument("--push-ba-manifest", type=str, default=None)
    p.add_argument(
        "--backbone-candidate",
        default="auto_a1",
        choices=["auto_a1", "1A", "1B", "1C", "cand_1a", "cand_1b", "cand_1c"],
    )
    p.add_argument("--stai-guards", default="primary_002_25", choices=["primary_002_25", "sensitivity_005_10"])
    p.add_argument("--damping-se-rule", default="se_1p0", choices=["se_1p0", "se_1p5_conservative"])
    p.add_argument("--ssl-target-mode", default="backbone_residual", choices=["backbone_residual", "raw_counts"])
    p.add_argument("--a1-gates-json", type=str, default=None)
    p.add_argument("--ca-catalog", type=str, default=None)
    p.add_argument("--external-sim-cmd", type=str, default=None)
    p.add_argument("--external-sim-archive", type=str, default=None)
    p.add_argument("--expected-sim-sha256", type=str, default=None)
    p.add_argument("--external-sim-cache-dir", type=str, default=None)
    p.add_argument("--reuse-external-sim-cache", action="store_true", default=False)
    p.add_argument("--allow-unmanifested-lock-for-test", action="store_true", default=False)
    p.add_argument("--a4-summary", type=str, default=None)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    p.add_argument("--num-cpu-workers", type=int, default=1)
    p.add_argument("--seeds", type=int, default=None)
    p.add_argument("--epochs-stage1", type=int, default=28)
    p.add_argument("--epochs-finetune", type=int, default=16)
    p.add_argument("--n-sim-pretrain", type=int, default=6)
    p.add_argument("--smoke-cpu", action="store_true", default=False)
    p.add_argument("--out", required=True, type=str)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_window_sink: list[dict[str, Any]] = []

    if args.stage == "step_a1_gates":
        summary = run_step_a1_gates(args)
    elif args.stage == "step_a2_a3_dev":
        summary = run_step_a2_a3_dev(args)
    elif args.stage == "step_a4_ca_1998_2009":
        summary = run_step_a4_ca_1998_2009(args, per_window_sink)
    elif args.stage == "step_a5_external_sim":
        summary = run_step_a5_external_sim(args, per_window_sink)
    else:
        raise ValueError(f"Unsupported stage {args.stage!r}")

    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if per_window_sink:
        pw_path = out_path.with_name(f"{out_path.stem}_per_window.jsonl")
        with pw_path.open("w", encoding="utf-8") as fh:
            for row in per_window_sink:
                fh.write(json.dumps(row) + "\n")
    print(f"[Stage 4 Track A] Completed {args.stage} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
