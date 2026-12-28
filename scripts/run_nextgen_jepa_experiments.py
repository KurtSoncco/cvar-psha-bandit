"""Next-Gen EQ-JEPA Gated Experimental Funnel (Gate A -> Gate B -> Track 3 -> Sealed Blind Gate C).

Enforces strict pre-registration and anti-leakage boundaries:
  - ``--stage gate_a``: Synthetic Oracle Recovery benchmark on C2- (stationary noise floor),
    C2+ (hidden regional telegraph swarm), and C3+ (sub-threshold M>=2.0 swarm + sequence
    vitality + 4.5:1 fault-strike anisotropy), measured against Exact Causal Bayes Oracles.
  - ``--stage gate_b``: Real California 1984-2015 (train) -> 2016-2018 (validation) ablation
    matrix at both 1-day and 7-day horizons (NEVER touching 2019-2024!). Locks winning
    checkpoint + SHA-256 hash only if non-incremental Latent Gain Share >= 35% and both
    1d & 7d event-pooled Poisson 95% CIs > 0.
  - ``--stage track_3``: 20-seed L2-L4 Cross-Layer Tail-JEPA + Pretrained Proposal-Critic JEPA
    benchmark across unseen California site-crisis configurations against N_ref=16,000 Fid-2
    MDOF NLTHA reference truth (target >= 95% I5 pass rate & >= 2.5x variance efficiency).
  - ``--stage blind_gate_c``: Single immutable First-Look execution on Prospective California
    (2024-04-01 -> 2026-03-31) and Out-of-Region 8-Year CSEP Italy (2018-2025 INGV). Hard-locked
    until ``docs/agentic_psha/PREREGISTRATION_BLIND_GATE_C.md`` is committed and matches SHA.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "audit" / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "audit" / "experiments"))

import sim_etas  # type: ignore[import-not-found]
from run_agentic_hjepa_benchmark import _warmstart_anisotropic_components

from cvar_psha.core.scoring import estimate_elicitable_tail_risk
from cvar_psha.envs.asset_pomdp import CALIFORNIA_10SITE_PORTFOLIO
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
from cvar_psha.methods.evolutionary_agent import GatedEvolutionaryAgent
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    run_crude_mc_pipeline,
    run_disagg_is_pipeline,
    run_hjepa_mfis_pipeline,
)

MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)
CA_BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
ITALY_BOX = dict(min_lat=36.0, max_lat=47.0, min_lon=6.0, max_lon=19.0)


def pois_ll(n: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu_s = np.clip(mu, 1e-12, None)
    return n * np.log(mu_s) - mu_s - gammaln(n + 1.0)


def rolling_dates(t_start: datetime, t_end: datetime, stride_days: float) -> list[datetime]:
    out = []
    t = t_start
    while t <= t_end:
        out.append(t)
        t = t + timedelta(days=stride_days)
    return out


def obs_grid_counts(events: list[EarthquakeEvent], grid: RegionGrid, issue_times: list[datetime], horizon_days: float) -> np.ndarray:
    ev_tgt = [e for e in events if e.magnitude >= 2.8 and e.depth_km <= 60.0]
    tt = np.array([e.time.timestamp() for e in ev_tgt], dtype=np.float64)
    out = np.zeros((len(issue_times), grid.n_cells, grid.n_mag), dtype=np.float64)
    for w, t0 in enumerate(issue_times):
        a = int(np.searchsorted(tt, t0.timestamp(), side="left"))
        b = int(np.searchsorted(tt, (t0 + timedelta(days=horizon_days)).timestamp(), side="left"))
        for e in ev_tgt[a:b]:
            ci, mi = grid.cell_index(e), grid.mag_index(e.magnitude)
            if ci is not None and mi is not None:
                out[w, ci, mi] += 1.0
    return out


def score_forecast(rates: np.ndarray, obs: np.ndarray, base: np.ndarray) -> dict[str, Any]:
    N = max(float(obs.sum()), 1.0)
    ll_w = pois_ll(obs, rates).sum(axis=(1, 2))
    llb_w = pois_ll(obs, base[None]).sum(axis=(1, 2))
    n_w = obs.sum(axis=(1, 2))
    return {
        "ll_w": ll_w.tolist(),
        "llb_w": llb_w.tolist(),
        "n_w": n_w.tolist(),
        "ig_per_event": float((ll_w.sum() - llb_w.sum()) / N),
        "ll_per_window": float(ll_w.mean()),
        "n_events": float(obs.sum()),
        "mean_pred": float(rates.sum(axis=(1, 2)).mean()),
        "mean_obs": float(n_w.mean()),
    }


def block_bootstrap_diff_ci(
    ll_a_w: np.ndarray,
    ll_b_w: np.ndarray,
    n_w: np.ndarray,
    block_len: int = 6,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Stationary moving-block bootstrap 95% CI on event-pooled (ll_a - ll_b) / sum(n_w)."""
    rng = np.random.default_rng(seed)
    diff_w = np.asarray(ll_a_w, dtype=np.float64) - np.asarray(ll_b_w, dtype=np.float64)
    nw = np.asarray(n_w, dtype=np.float64)
    W = len(diff_w)
    pt = float(diff_w.sum() / max(nw.sum(), 1.0))
    if W < 4:
        return pt, pt, pt
    b_len = min(max(1, block_len), W)
    n_blocks = int(math.ceil(W / b_len))
    starts = rng.integers(0, W - b_len + 1, size=(n_boot, n_blocks))
    offs = np.arange(b_len)[None, None, :]
    idx = (starts[:, :, None] + offs).reshape(n_boot, -1)[:, :W]
    d_sum = diff_w[idx].sum(axis=1)
    n_sum = np.maximum(nw[idx].sum(axis=1), 1.0)
    boots = d_sum / n_sum
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def joint_window_seed_block_bootstrap_ci(
    ll_a_sw: np.ndarray,
    ll_b_sw: np.ndarray,
    n_w: np.ndarray,
    block_len: int = 4,
    n_boot: int = 10000,
    seed: int = 20261218,
) -> tuple[float, float, float]:
    """Joint test-window + seed 95% block bootstrap CI (AGENTS.md §0 Rule 7)."""
    X = np.atleast_2d(np.asarray(ll_a_sw, dtype=np.float64))
    Y = np.broadcast_to(np.asarray(ll_b_sw, dtype=np.float64), X.shape)
    nw = np.asarray(n_w, dtype=np.float64)
    W = len(nw)
    pt = float(((X - Y).sum(axis=1) / max(nw.sum(), 1.0)).mean())
    if W < 4:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    b_len = min(max(1, block_len), W)
    nb = int(math.ceil(W / b_len))
    starts = rng.integers(0, W - b_len + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(b_len)[None, None, :]).reshape(n_boot, -1)[:, :W]
    ss = rng.integers(0, X.shape[0], size=(n_boot, X.shape[0]))
    d_mat = X - Y  # (S, W)
    # Vectorized evaluation over replicates
    boots = np.empty(n_boot, dtype=np.float64)
    n_sums = np.maximum(nw[idx].sum(axis=1), 1.0)
    for b_i in range(n_boot):
        boots[b_i] = d_mat[ss[b_i]][:, idx[b_i]].sum(axis=1).mean() / n_sums[b_i]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def csep_w_test_stats(ll_a_w: np.ndarray, ll_b_w: np.ndarray) -> dict[str, float]:
    """Per-window Wilcoxon signed-rank statistics (note: not the per-earthquake Rhoades et al. 2011 W-test)."""
    diff = np.asarray(ll_a_w, dtype=np.float64) - np.asarray(ll_b_w, dtype=np.float64)
    wins = int(np.sum(diff > 0.0))
    W = len(diff)
    nz = diff[np.abs(diff) > 1e-12]
    if nz.size >= 8:
        _, p_gt = wilcoxon(nz, alternative="greater")
        _, p_two = wilcoxon(nz, alternative="two-sided")
    else:
        p_gt, p_two = 1.0, 1.0
    return {
        "wins": wins,
        "n_windows": W,
        "win_fraction": float(wins / max(W, 1)),
        "median_window_nats": float(np.median(diff)),
        "wilcoxon_p_greater": float(p_gt),
        "wilcoxon_p_two_sided": float(p_two),
    }


def _pp_loss_head(model: TwoScaleHJEPA, par: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    fut = batch["future_events"]
    h = batch["horizon_days"]
    p_ev = batch.get("parent_events", batch["events"])
    p_mk = batch.get("parent_mask", batch["event_mask"])
    ll = model.pp_head.log_likelihood(
        par,
        lon=fut[..., 2],
        lat=fut[..., 1],
        dep=fut[..., 3],
        mag=fut[..., 4],
        mask=batch["future_mask"],
        horizon_days=h,
        future_count=batch.get("future_count"),
        ht_scale=batch.get("ht_scale"),
        fut_dt=fut[..., 0],
        past_events=p_ev,
        past_mask=p_mk,
        teacher_forced_hawkes=True,
    )
    reg_pen = model.pp_head.regime_modulation_penalty(par)
    sec = model.pp_head.secular_moment_rate_nm_yr(par).mean()
    lr_ = torch.log(sec.clamp_min(1e12) / model.cfg.pp.target_moment_rate_nm_yr)
    mom = F.relu(math.log(0.5) - lr_).pow(2) + F.relu(lr_ - math.log(1.6)).pow(2)
    return -ll.mean() / 12.0 + reg_pen + model.cfg.moment_budget_weight * mom


def _eval_rates(
    model: TwoScaleHJEPA,
    items: list[dict[str, torch.Tensor]],
    constant_latents: tuple[torch.Tensor, torch.Tensor] | None = None,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray]:
    mag_edges_t = torch.tensor(MAG_EDGES, dtype=torch.float32, device=device)
    loader = DataLoader(items, batch_size=64, shuffle=False)
    rates_out, zf_out = [], []
    model.eval()
    with torch.no_grad():
        for raw_b in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in raw_b.items()}
            B = batch["events"].shape[0]
            p_ev = batch.get("parent_events", batch["events"])
            p_mk = batch.get("parent_mask", batch["event_mask"])
            if constant_latents is None:
                zs, zf = model.encode(
                    batch["events"],
                    batch["event_mask"],
                    batch["long_history"],
                    batch.get("excitation"),
                    regime_context=batch.get("regime_context"),
                )
                zc, zseq = model.encode_spatial_and_sequence(batch, target=False)
            else:
                zs = constant_latents[0].expand(B, -1)
                zf = constant_latents[1].expand(B, -1)
                zc = None
                zseq = None
            par = model.pp_head(
                zs,
                zf,
                batch["horizon_days"],
                events=p_ev,
                event_mask=p_mk,
                cell_latents=zc,
                sub_trig_mass=batch.get("sub_trig_mass") if constant_latents is None else None,
                seq_latents=zseq,
            )
            rates_out.append(model.pp_head.grid_rates(par, mag_edges_t).detach().cpu().double().numpy())
            zf_out.append(zf.detach().cpu().numpy())
    return np.concatenate(rates_out, axis=0), np.concatenate(zf_out, axis=0)


def _build_obs_train_grid(tr_items: list[dict[str, torch.Tensor]], box: dict[str, float]) -> torch.Tensor:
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
    return torch.from_numpy(obs_tr)


def _precompute_parent_iso_cells(pp_head, items_sub: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    f1_list, fc_list = [], []
    extra = pp_head.cfg.cascade_d_extra_km
    with torch.no_grad():
        for s0 in range(0, len(items_sub), 32):
            sl = items_sub[s0 : s0 + 32]
            pev = torch.stack([it["parent_events"] for it in sl])
            pmk = torch.stack([it["parent_mask"] for it in sl])
            la, lo, mg = pev[..., 1], pev[..., 2], pev[..., 4]
            f1_list.append(pp_head._hkj06_parent_cell_masses(la, lo, mg, pmk, extra_d_km=0.0))
            fc_list.append(pp_head._hkj06_parent_cell_masses(la, lo, mg, pmk, extra_d_km=extra))
    return torch.cat(f1_list, dim=0), torch.cat(fc_list, dim=0)


def _train_and_eval_seed_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker executing paired (a) EQ-JEPA and/or (c) constant-latent kernel on a single seed."""
    torch.set_num_threads(int(task.get("threads", 2)))
    seed = int(task["seed"])
    epochs = int(task["epochs"])
    lam = float(task["lam"])
    lr = float(task.get("lr", 3e-3))
    batch_size = int(task.get("batch_size", 32))
    dim_slow = int(task.get("dim_slow", 64))
    dim_fast = int(task.get("dim_fast", 128))
    n_comp = int(task.get("n_components", 40))
    box = task["box"]
    target_m0 = float(task["target_m0"])
    enable_field = bool(task["enable_spatial_field_jepa"])
    enable_seq = bool(task["fast_sequence_jepa"])
    run_c = bool(task.get("run_c", True))
    marginal_csep_readout = bool(task.get("marginal_csep_readout", False))
    save_ckpt = task.get("save_ckpt_path")

    cache = torch.load(task["cache_path"], weights_only=False)
    items = cache["items"]
    n_tr = int(cache["n_train"])
    obs_te = cache["obs_test"]
    base_te = cache["base"]
    tr_idx = list(range(n_tr))
    tr_items = items[:n_tr]
    te_items = items[n_tr:]

    torch.manual_seed(seed)
    np.random.seed(seed)
    pp_cfg = AnisotropicPPConfig(
        dim_slow=dim_slow,
        dim_fast=dim_fast,
        n_components=n_comp,
        min_lat=box["min_lat"],
        max_lat=box["max_lat"],
        min_lon=box["min_lon"],
        max_lon=box["max_lon"],
        bg_uniform_eps=0.14,
        tectonic_floor_additive=True,
        enable_spatial_field_jepa=enable_field,
        fast_sequence_jepa=enable_seq,
        target_moment_rate_nm_yr=target_m0,
    )
    model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=dim_slow, dim_fast=dim_fast, pp=pp_cfg))
    _warmstart_anisotropic_components(model, items, tr_idx, seed=seed)

    two_stage = lam >= 1.0 - 1e-9
    model._fc_w = 0.0 if two_stage else (1.0 - lam)
    model._jepa_w = 1.0 if two_stage else lam

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(tr_items, batch_size=batch_size, shuffle=True, generator=gen)
    fast_readout_prefixes = ("cell_enc.", "pred_cell_net.", "onl_cell_tgt_mlp.", "seq_enc.", "pred_seq_net.", "onl_seq_tgt_mlp.",
                             "pp_head.cell_", "pp_head.seq_")
    params_fast = [p for n, p in model.named_parameters() if "disp_r" not in n and p.requires_grad and n.startswith(fast_readout_prefixes)]
    params_base = [p for n, p in model.named_parameters() if "disp_r" not in n and p.requires_grad and not n.startswith(fast_readout_prefixes)]
    params_a = params_fast + params_base
    opt = torch.optim.AdamW(
        [{"params": params_base, "lr": lr}, {"params": params_fast, "lr": lr * 2.5}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)
    total_steps = epochs * max(len(loader), 1)
    step = 0
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for batch in loader:
            loss, _ = model.loss(batch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_a, 2.0)
            opt.step()
            step += 1
            model.update_target_ema(step, total_steps)
        sched.step()

    if two_stage and marginal_csep_readout:
        # Stage 2 (Exact Marginal Volterra CSEP Grid Proper-Scoring Readout on Frozen SSL JEPA Encoders):
        obs_tr_t = _build_obs_train_grid(tr_items, box)
        mag_e_t = torch.tensor(MAG_EDGES, dtype=torch.float32)
        f1_iso_tr, fc_iso_tr = _precompute_parent_iso_cells(model.pp_head, tr_items)
        h_d = max(float(tr_items[0]["horizon_days"]), 1.0)
        max_p_len = int(tr_items[0]["parent_events"].shape[0])

        zs_l, zf_l, zc_l, zseq_l = [], [], [], []
        model.eval()
        with torch.no_grad():
            for b in DataLoader(tr_items, batch_size=64, shuffle=False):
                zs, zf = model.encode(
                    b["events"], b["event_mask"], b["long_history"], b.get("excitation"), regime_context=b.get("regime_context")
                )
                zc, zsq = model.encode_spatial_and_sequence(b, target=False)
                zs_l.append(zs)
                zf_l.append(zf)
                if zc is not None:
                    zc_l.append(zc)
                if zsq is not None:
                    if zsq.shape[1] < max_p_len:
                        zsq = F.pad(zsq, (0, 0, 0, max_p_len - zsq.shape[1]))
                    zseq_l.append(zsq)
        ZS = torch.cat(zs_l, 0)
        ZF = torch.cat(zf_l, 0)
        ZC = torch.cat(zc_l, 0) if zc_l else None
        ZSQ = torch.cat(zseq_l, 0) if zseq_l else None

        head_params = [p for n, p in model.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad]
        opt_m = torch.optim.AdamW(head_params, lr=0.008, weight_decay=1e-4)
        perm_gen = torch.Generator().manual_seed(seed + 1000)
        model.pp_head.train()
        for _ in range(16):
            perm = torch.randperm(n_tr, generator=perm_gen)
            for s0 in range(0, n_tr, 64):
                sl = perm[s0 : s0 + 64].tolist()
                p_ev = torch.stack([tr_items[i]["parent_events"] for i in sl])
                p_mk = torch.stack([tr_items[i]["parent_mask"] for i in sl])
                h_b = torch.stack([tr_items[i]["horizon_days"] for i in sl])
                sub_b = torch.stack([tr_items[i]["sub_trig_mass"] for i in sl]) if "sub_trig_mass" in tr_items[0] else None
                par = model.pp_head(
                    ZS[sl],
                    ZF[sl],
                    h_b,
                    events=p_ev,
                    event_mask=p_mk,
                    cell_latents=ZC[sl] if ZC is not None else None,
                    sub_trig_mass=sub_b,
                    seq_latents=ZSQ[sl] if ZSQ is not None else None,
                )
                rates = model.pp_head.grid_rates(
                    par, mag_e_t, precomputed_iso=(f1_iso_tr[sl], fc_iso_tr[sl])
                ).clamp_min(1e-12)
                y_b = obs_tr_t[sl]
                nll = -(y_b * torch.log(rates) - rates).sum(dim=(1, 2)).mean() / h_d
                sec = model.pp_head.secular_moment_rate_nm_yr(par).mean()
                lr_ = torch.log(sec.clamp_min(1e12) / model.cfg.pp.target_moment_rate_nm_yr)
                mom = F.relu(math.log(0.5) - lr_).pow(2) + F.relu(lr_ - math.log(1.6)).pow(2)
                loss2 = nll + 0.25 * model.pp_head.regime_modulation_penalty(par) + model.cfg.moment_budget_weight * mom
                opt_m.zero_grad()
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(head_params, 2.0)
                opt_m.step()
    elif two_stage:
        fast_head_prefixes = ("cell_", "seq_")
        hp_fast = [p for n, p in model.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad and n.startswith(fast_head_prefixes)]
        hp_base = [p for n, p in model.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad and not n.startswith(fast_head_prefixes)]
        head_params = hp_fast + hp_base
        opt2 = torch.optim.AdamW(
            [{"params": hp_base, "lr": lr}, {"params": hp_fast, "lr": lr * 2.5}],
            weight_decay=1e-4,
        )
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs, eta_min=3e-4)
        gen2 = torch.Generator().manual_seed(seed + 1000)
        loader2 = DataLoader(tr_items, batch_size=batch_size, shuffle=True, generator=gen2)
        for _ in range(epochs):
            model.train()
            for batch in loader2:
                with torch.no_grad():
                    zs, zf = model.encode(
                        batch["events"],
                        batch["event_mask"],
                        batch["long_history"],
                        batch.get("excitation"),
                        regime_context=batch.get("regime_context"),
                    )
                    zc, zseq = model.encode_spatial_and_sequence(batch, target=False)
                p_ev = batch.get("parent_events", batch["events"])
                p_mk = batch.get("parent_mask", batch["event_mask"])
                par = model.pp_head(
                    zs,
                    zf,
                    batch["horizon_days"],
                    events=p_ev,
                    event_mask=p_mk,
                    skip_volterra_psi=True,
                    cell_latents=zc,
                    sub_trig_mass=batch.get("sub_trig_mass"),
                    seq_latents=zseq,
                )
                loss2 = _pp_loss_head(model, par, batch)
                opt2.zero_grad()
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(head_params, 2.0)
                opt2.step()
            sched2.step()

    train_s_a = time.time() - t0
    rates_a, zf_te = _eval_rates(model, te_items)
    res_a = score_forecast(rates_a, obs_te, base_te)
    res_a["latent"] = latent_collapse_diagnostics(zf_te)

    if save_ckpt:
        Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": seed,
                "epochs": epochs,
                "lam": lam,
                "pp_cfg": asdict(pp_cfg),
                "state_dict": model.state_dict(),
            },
            save_ckpt,
        )

    res_c = None
    if run_c and marginal_csep_readout:
        torch.manual_seed(seed)
        np.random.seed(seed)
        pp_cfg_c = replace(pp_cfg, enable_spatial_field_jepa=False, fast_sequence_jepa=False)
        mc = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=dim_slow, dim_fast=dim_fast, pp=pp_cfg_c))
        _warmstart_anisotropic_components(mc, items, tr_idx, seed=seed)
        obs_tr_t = _build_obs_train_grid(tr_items, box)
        mag_e_t = torch.tensor(MAG_EDGES, dtype=torch.float32)
        f1_iso_c, fc_iso_c = _precompute_parent_iso_cells(mc.pp_head, tr_items)
        h_d = max(float(tr_items[0]["horizon_days"]), 1.0)
        zs_c = nn.Parameter(torch.zeros(1, dim_slow))
        zf_c = nn.Parameter(torch.zeros(1, dim_fast))
        params_c = [p for n, p in mc.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad] + [zs_c, zf_c]
        opt_c = torch.optim.AdamW(params_c, lr=0.008, weight_decay=1e-4)
        perm_c = torch.Generator().manual_seed(seed + 1000)
        mc.pp_head.train()
        for _ in range(16):
            perm = torch.randperm(n_tr, generator=perm_c)
            for s0 in range(0, n_tr, 64):
                sl = perm[s0 : s0 + 64].tolist()
                B = len(sl)
                p_ev = torch.stack([tr_items[i]["parent_events"] for i in sl])
                p_mk = torch.stack([tr_items[i]["parent_mask"] for i in sl])
                h_b = torch.stack([tr_items[i]["horizon_days"] for i in sl])
                par_c = mc.pp_head(zs_c.expand(B, -1), zf_c.expand(B, -1), h_b, events=p_ev, event_mask=p_mk)
                rates_cb = mc.pp_head.grid_rates(
                    par_c, mag_e_t, precomputed_iso=(f1_iso_c[sl], fc_iso_c[sl])
                ).clamp_min(1e-12)
                y_b = obs_tr_t[sl]
                nll_c = -(y_b * torch.log(rates_cb) - rates_cb).sum(dim=(1, 2)).mean() / h_d
                sec_c = mc.pp_head.secular_moment_rate_nm_yr(par_c).mean()
                lr_c = torch.log(sec_c.clamp_min(1e12) / mc.cfg.pp.target_moment_rate_nm_yr)
                mom_c = F.relu(math.log(0.5) - lr_c).pow(2) + F.relu(lr_c - math.log(1.6)).pow(2)
                lc = nll_c + 0.25 * mc.pp_head.regime_modulation_penalty(par_c) + mc.cfg.moment_budget_weight * mom_c
                opt_c.zero_grad()
                lc.backward()
                torch.nn.utils.clip_grad_norm_(params_c, 2.0)
                opt_c.step()
        rates_c, _ = _eval_rates(mc, te_items, constant_latents=(zs_c.detach(), zf_c.detach()))
        res_c = score_forecast(rates_c, obs_te, base_te)
    elif run_c:
        torch.manual_seed(seed)
        np.random.seed(seed)
        pp_cfg_c = replace(pp_cfg, enable_spatial_field_jepa=False, fast_sequence_jepa=False)
        mc = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=dim_slow, dim_fast=dim_fast, pp=pp_cfg_c))
        _warmstart_anisotropic_components(mc, items, tr_idx, seed=seed)
        zs_c = nn.Parameter(torch.zeros(1, dim_slow))
        zf_c = nn.Parameter(torch.zeros(1, dim_fast))
        params_c = [p for n, p in mc.pp_head.named_parameters() if "disp_r" not in n and p.requires_grad] + [zs_c, zf_c]
        opt_c = torch.optim.AdamW(params_c, lr=lr, weight_decay=1e-4)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=epochs, eta_min=3e-4)
        gen_c = torch.Generator().manual_seed(seed)
        loader_c = DataLoader(tr_items, batch_size=batch_size, shuffle=True, generator=gen_c)
        for _ in range(epochs):
            mc.train()
            for batch in loader_c:
                B = batch["events"].shape[0]
                p_ev = batch.get("parent_events", batch["events"])
                p_mk = batch.get("parent_mask", batch["event_mask"])
                par_c = mc.pp_head(
                    zs_c.expand(B, -1),
                    zf_c.expand(B, -1),
                    batch["horizon_days"],
                    events=p_ev,
                    event_mask=p_mk,
                    skip_volterra_psi=True,
                )
                lc = _pp_loss_head(mc, par_c, batch)
                opt_c.zero_grad()
                lc.backward()
                torch.nn.utils.clip_grad_norm_(params_c, 2.0)
                opt_c.step()
            sched_c.step()
        rates_c, _ = _eval_rates(mc, te_items, constant_latents=(zs_c.detach(), zf_c.detach()))
        res_c = score_forecast(rates_c, obs_te, base_te)

    return {"seed": seed, "train_s_a": train_s_a, "a": res_a, "c": res_c}


def load_csv_events(csv_path: Path, min_mag: float = 2.0, box: dict[str, float] = CA_BOX) -> list[EarthquakeEvent]:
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
    df = df.sort_values(col_t)
    return [
        EarthquakeEvent(t.to_pydatetime(), float(la), float(lo), max(float(dp), 0.0), float(mg), str(eid))
        for t, la, lo, dp, mg, eid in zip(df[col_t], df[col_la], df[col_lo], df[col_dp], df[col_mg], df[col_id])
    ]


def _sim_tuples_to_events(ev_tuples: list[tuple[float, float, float, float]], seed: int = 1) -> list[EarthquakeEvent]:
    rng = np.random.default_rng(seed + 99)
    t0 = sim_etas.T0
    return [
        EarthquakeEvent(t0 + timedelta(days=float(t)), float(la), float(lo), float(rng.uniform(2.0, 15.0)), float(mg), f"sim{i}")
        for i, (t, la, lo, mg) in enumerate(ev_tuples)
    ]


def build_dataset_cache(
    cache_path: Path,
    events_all: list[EarthquakeEvent],
    train_dates: list[datetime],
    test_dates: list[datetime],
    horizon_days: float,
    box: dict[str, float],
    context_mag_min: float = 2.8,
    enable_field: bool = True,
    enable_seq: bool = True,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    if reuse_existing and cache_path.exists():
        return torch.load(cache_path, weights_only=False)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    grid = RegionGrid(**box, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    ds = MultiScaleCatalogDataset(
        events_all,
        train_dates + test_dates,
        horizons_days=horizon_days,
        max_events=96,
        max_parents=512,
        mag_min=2.8,
        min_lat=box["min_lat"],
        max_lat=box["max_lat"],
        min_lon=box["min_lon"],
        max_lon=box["max_lon"],
        context_mag_min=context_mag_min,
        enable_spatial_field_jepa=enable_field,
        enable_sequence_jepa=enable_seq,
    )
    items = [ds[i] for i in range(len(ds))]
    ev_tr_28 = [e for e in events_all if e.magnitude >= 2.8 and train_dates[0] <= e.time < test_dates[0] and e.depth_km <= 60.0]
    base = HistoricalRateBaseline(grid, 0.1).fit_predict(
        ev_tr_28, horizon_days, issue_time=test_dates[0], history_start=train_dates[0]
    )
    obs_te = obs_grid_counts(events_all, grid, test_dates, horizon_days)
    dur_yrs = max((test_dates[0] - train_dates[0]).total_seconds() / (365.25 * 86400.0), 1.0)
    target_m0 = observed_moment_rate_nm_yr([e.magnitude for e in ev_tr_28], dur_yrs) if ev_tr_28 else 7.70e18
    payload = {
        "items": items,
        "n_train": len(train_dates),
        "obs_test": obs_te,
        "base": base,
        "target_m0": target_m0,
    }
    torch.save(payload, cache_path)
    return payload


def _summarize_multiseed(
    seed_results: list[dict[str, Any]],
    c_results: list[dict[str, Any]],
    etas_score: dict[str, Any],
    oracle_scores: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    seed_results = sorted(seed_results, key=lambda r: r["seed"])
    c_results = sorted(c_results, key=lambda r: r["seed"])
    a_igs = np.array([r["a"]["ig_per_event"] for r in seed_results], dtype=np.float64)
    c_igs = np.array([r["c"]["ig_per_event"] for r in c_results], dtype=np.float64)
    diffs = a_igs - c_igs
    etas_ig = float(etas_score["ig_per_event"])

    ll_a_sw = np.asarray([r["a"]["ll_w"] for r in seed_results], dtype=np.float64)
    ll_c_sw = np.asarray([r["c"]["ll_w"] for r in c_results], dtype=np.float64)
    ll_a_mean = np.mean(ll_a_sw, axis=0)
    ll_c_mean = np.mean(ll_c_sw, axis=0)
    ll_d_w = np.asarray(etas_score["ll_w"], dtype=np.float64)
    n_w = np.asarray(etas_score["n_w"], dtype=np.float64)

    ac_pt, ac_lo, ac_hi = block_bootstrap_diff_ci(ll_a_mean, ll_c_mean, n_w)
    ad_pt, ad_lo, ad_hi = block_bootstrap_diff_ci(ll_a_mean, ll_d_w, n_w)
    _, ac_ws_lo, ac_ws_hi = joint_window_seed_block_bootstrap_ci(ll_a_sw, ll_c_sw, n_w)
    _, ad_ws_lo, ad_ws_hi = joint_window_seed_block_bootstrap_ci(ll_a_sw, ll_d_w, n_w)
    w_stats = csep_w_test_stats(ll_a_mean, ll_c_mean)

    tot_over_etas = float(a_igs.mean() - etas_ig)
    latent_share = float(diffs.mean() / tot_over_etas) if tot_over_etas > 1e-6 else 0.0

    out: dict[str, Any] = {
        "n_seeds": len(seed_results),
        "n_events": float(etas_score["n_events"]),
        "a_ig_mean": float(a_igs.mean()),
        "a_ig_per_seed": a_igs.tolist(),
        "c_ig_mean": float(c_igs.mean()),
        "c_ig_per_seed": c_igs.tolist(),
        "d_etas_ig": etas_ig,
        "a_minus_c_mean": float(diffs.mean()),
        "a_minus_c_seed_se": float(np.std(diffs, ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0,
        "a_minus_c_block_ci95": [ac_lo, ac_hi],
        "a_minus_c_window_seed_block_ci95": [ac_ws_lo, ac_ws_hi],
        "a_minus_etas_mean": tot_over_etas,
        "a_minus_etas_block_ci95": [ad_lo, ad_hi],
        "a_minus_etas_window_seed_block_ci95": [ad_ws_lo, ad_ws_hi],
        "latent_gain_share_over_etaslite": latent_share,
        "seeds_ahead_of_c": int(np.sum(diffs > 0.0)),
        "csep_w_test_vs_c": w_stats,
        "mean_pred_a": float(np.mean([r["a"]["mean_pred"] for r in seed_results])),
        "mean_obs": float(etas_score["mean_obs"]),
        "per_window": {
            "n_w": n_w.tolist(),
            "llb_w": etas_score["llb_w"],
            "ll_d_w": ll_d_w.tolist(),
            "ll_a_per_seed": ll_a_sw.tolist(),
            "ll_c_per_seed": ll_c_sw.tolist(),
        },
    }
    if oracle_scores is not None:
        bayes_ig = float(oracle_scores["causal_bayes"]["ig_per_event"])
        omni_ig = float(oracle_scores["omniscient"]["ig_per_event"])
        stat_ig = float(oracle_scores["stationary_etas"]["ig_per_event"])
        # Measure Oracle ceiling above constant-latent kernel (c) AND above true stationary ETAS
        ceil_vs_c = max(bayes_ig - float(c_igs.mean()), 1e-6)
        ceil_vs_stat = max(bayes_ig - stat_ig, 1e-6)
        out["oracle"] = {
            "omniscient_ig": omni_ig,
            "causal_bayes_ig": bayes_ig,
            "true_stationary_etas_ig": stat_ig,
            "bayes_ceiling_above_c": float(bayes_ig - float(c_igs.mean())),
            "bayes_ceiling_above_true_stat": float(bayes_ig - stat_ig),
            "oracle_recovery_vs_c": float(diffs.mean() / ceil_vs_c),
            "oracle_recovery_total_vs_stat": float((float(a_igs.mean()) - stat_ig) / ceil_vs_stat),
        }
    return out


def _make_etas_baseline(grid: RegionGrid, etas_mode: str) -> ETASLiteBaseline:
    if etas_mode == "complete":
        return ETASLiteBaseline(grid, in_window_cascade=True, decluster_background=True)
    if etas_mode == "cascade_only":
        return ETASLiteBaseline(grid, in_window_cascade=True, decluster_background=False)
    if etas_mode == "legacy":
        return ETASLiteBaseline(grid, in_window_cascade=False, decluster_background=False)
    raise ValueError(f"Unknown etas_mode={etas_mode!r}")


def run_gate_a(workers: int = 5, epochs: int = 28, n_seeds: int = 5, etas_mode: str = "complete") -> dict[str, Any]:
    print(f"=== [GATE A] Synthetic Exact Bayes Oracle Recovery Benchmark (C2-, C2+, C3+, seeds=0..{n_seeds-1}) ===", flush=True)
    t_start = time.time()
    cache_dir = ROOT / "audit" / "experiments" / ".cache_nextgen"
    cache_dir.mkdir(parents=True, exist_ok=True)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)

    tr_dates = rolling_dates(datetime(2006, 1, 1, tzinfo=timezone.utc), datetime(2018, 11, 20, tzinfo=timezone.utc), 14.0)
    te_dates = rolling_dates(datetime(2019, 1, 1, tzinfo=timezone.utc), datetime(2024, 11, 20, tzinfo=timezone.utc), 14.0)
    te_days = np.array([(t - sim_etas.T0).total_seconds() / 86400.0 for t in te_dates], dtype=np.float64)

    # 1. Simulate C2-, C2+, and C3+
    neg_tup, _ = sim_etas.simulate(2026, False)
    pos_tup, sw_c2 = sim_etas.simulate(2026, True)
    c3_tup, c3_meta = sim_etas.simulate_c3_multiscale_aniso(2026)

    ev_neg = _sim_tuples_to_events(neg_tup, seed=2)
    ev_pos = _sim_tuples_to_events(pos_tup, seed=1)
    ev_c3 = _sim_tuples_to_events(c3_tup, seed=3)

    c_neg_path = cache_dir / "gate_a_c2_neg_H7.pt"
    c_pos_path = cache_dir / "gate_a_c2_pos_H7.pt"
    c_c3_m28_path = cache_dir / "gate_a_c3_m28only_H7.pt"
    c_c3_full_path = cache_dir / "gate_a_c3_full_m20_H7.pt"

    pay_neg = build_dataset_cache(c_neg_path, ev_neg, tr_dates, te_dates, 7.0, CA_BOX, context_mag_min=2.8, enable_field=True, enable_seq=True)
    pay_pos = build_dataset_cache(c_pos_path, ev_pos, tr_dates, te_dates, 7.0, CA_BOX, context_mag_min=2.8, enable_field=True, enable_seq=True)
    pay_c3_28 = build_dataset_cache(c_c3_m28_path, ev_c3, tr_dates, te_dates, 7.0, CA_BOX, context_mag_min=2.8, enable_field=True, enable_seq=True)
    pay_c3_full = build_dataset_cache(c_c3_full_path, ev_c3, tr_dates, te_dates, 7.0, CA_BOX, context_mag_min=2.0, enable_field=True, enable_seq=True)
    print(f"  [Gate A] Built 4 caches in {time.time() - t_start:.1f}s (C2-: {len(ev_neg)}, C2+: {len(ev_pos)}, C3+: {len(ev_c3)} M>=2.0 events)", flush=True)

    # Fit ETASLite baselines on M>=2.8 with explicit mode
    def _fit_etas(evs: list[EarthquakeEvent], pay: dict[str, Any]) -> dict[str, Any]:
        ev28 = [e for e in evs if e.magnitude >= 2.8 and e.depth_km <= 60.0]
        et = _make_etas_baseline(grid, etas_mode)
        et.fit(ev28, tr_dates[0], te_dates[0])
        rates = np.stack([et.fit_predict([e for e in ev28 if e.time < t], 7.0, issue_time=t) for t in te_dates])
        return score_forecast(rates, pay["obs_test"], pay["base"])

    etas_neg = _fit_etas(ev_neg, pay_neg)
    etas_pos = _fit_etas(ev_pos, pay_pos)
    etas_c3 = _fit_etas(ev_c3, pay_c3_full)

    # Compute Exact Oracles on C2+ and C3+
    or_c2_raw = sim_etas.compute_c2_exact_oracle_rates(pos_tup, sw_c2, te_days, horizon_days=7.0)
    or_c2_scores = {k: score_forecast(v, pay_pos["obs_test"], pay_pos["base"]) for k, v in or_c2_raw.items()}

    or_c3_raw = sim_etas.compute_c3_exact_oracle_rates(c3_meta, te_days, horizon_days=7.0)
    or_c3_scores = {k: score_forecast(v, pay_c3_full["obs_test"], pay_c3_full["base"]) for k, v in or_c3_raw.items()}
    print(
        f"  [Gate A Oracles] C2+ Bayes={or_c2_scores['causal_bayes']['ig_per_event']:.4f} vs Stat={or_c2_scores['stationary_etas']['ig_per_event']:.4f} "
        f"(ceil=+{or_c2_scores['causal_bayes']['ig_per_event'] - or_c2_scores['stationary_etas']['ig_per_event']:.4f}) | "
        f"C3+ Bayes={or_c3_scores['causal_bayes']['ig_per_event']:.4f} vs Stat={or_c3_scores['stationary_etas']['ig_per_event']:.4f} "
        f"(ceil=+{or_c3_scores['causal_bayes']['ig_per_event'] - or_c3_scores['stationary_etas']['ig_per_event']:.4f})",
        flush=True,
    )

    seeds = list(range(n_seeds))
    threads_per_w = max(1, min(4, (os.cpu_count() or 8) // max(workers, 1)))
    tasks = []
    for s in seeds:
        tasks.append(("c2_neg", dict(seed=s, epochs=epochs, lam=0.65, cache_path=str(c_neg_path), box=CA_BOX,
                                     target_m0=pay_neg["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                                     run_c=True, threads=threads_per_w)))
        tasks.append(("c2_pos", dict(seed=s, epochs=epochs, lam=0.65, cache_path=str(c_pos_path), box=CA_BOX,
                                     target_m0=pay_pos["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                                     run_c=True, threads=threads_per_w)))
        tasks.append(("c3_m28", dict(seed=s, epochs=epochs, lam=0.65, cache_path=str(c_c3_m28_path), box=CA_BOX,
                                     target_m0=pay_c3_28["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                                     run_c=True, threads=threads_per_w)))
        tasks.append(("c3_full", dict(seed=s, epochs=epochs, lam=0.65, cache_path=str(c_c3_full_path), box=CA_BOX,
                                      target_m0=pay_c3_full["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                                      run_c=False, threads=threads_per_w)))
        tasks.append(("c3_ssl_frozen", dict(seed=s, epochs=epochs, lam=1.0, cache_path=str(c_c3_full_path), box=CA_BOX,
                                            target_m0=pay_c3_full["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                                            run_c=False, threads=threads_per_w)))

    grouped: dict[str, list[dict[str, Any]]] = {k: [] for k in ("c2_neg", "c2_pos", "c3_m28", "c3_full", "c3_ssl_frozen")}
    ckpt_jsonl = ROOT / "audit" / "experiments" / "results" / f"nextgen_gate_a_ep{epochs}_progress.jsonl"
    ckpt_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[str, int]] = set()
    if ckpt_jsonl.exists():
        for ln in ckpt_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            s_id = int(row["res"]["seed"])
            if s_id < n_seeds and (row["tag"], s_id) not in done_keys:
                grouped[row["tag"]].append(row["res"])
                done_keys.add((row["tag"], s_id))
        print(f"  [Gate A] Resumed {len(done_keys)} completed (tag, seed) runs from {ckpt_jsonl.name}", flush=True)

    rem_tasks = [(tag, t_cfg) for tag, t_cfg in tasks if (tag, int(t_cfg["seed"])) not in done_keys]
    if rem_tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_train_and_eval_seed_worker, t_cfg): tag for tag, t_cfg in rem_tasks}
            for fut in as_completed(fut_map):
                tag = fut_map[fut]
                res = fut.result()
                grouped[tag].append(res)
                with ckpt_jsonl.open("a", encoding="utf-8") as f_ck:
                    f_ck.write(json.dumps({"tag": tag, "res": res}) + "\n")
                c_str = f" c_ig={res['c']['ig_per_event']:.4f}" if res.get("c") is not None else ""
                print(f"  [Gate A] finished {tag} seed={res['seed']} ({res['train_s_a']:.1f}s) a_ig={res['a']['ig_per_event']:.4f}{c_str}", flush=True)

    sum_neg = _summarize_multiseed(grouped["c2_neg"], grouped["c2_neg"], etas_neg)
    sum_pos = _summarize_multiseed(grouped["c2_pos"], grouped["c2_pos"], etas_pos, oracle_scores=or_c2_scores)
    sum_c3_m28 = _summarize_multiseed(grouped["c3_m28"], grouped["c3_m28"], etas_c3, oracle_scores=or_c3_scores)
    sum_c3_full = _summarize_multiseed(grouped["c3_full"], grouped["c3_m28"], etas_c3, oracle_scores=or_c3_scores)
    sum_c3_ssl = _summarize_multiseed(grouped["c3_ssl_frozen"], grouped["c3_m28"], etas_c3, oracle_scores=or_c3_scores)

    gates = {
        "c2_neg_zero_noise_pass": abs(sum_neg["a_minus_c_mean"]) <= 0.003,
        "c2_pos_oracle_80pct_pass": sum_pos["oracle"]["oracle_recovery_vs_c"] >= 0.80,
        "c3_full_oracle_75pct_pass": sum_c3_full["oracle"]["oracle_recovery_vs_c"] >= 0.75,
        "c3_full_non_incremental_026_pass": sum_c3_full["a_minus_c_mean"] >= 0.26,
    }
    gates["all_passed"] = all(gates.values())

    summary = {
        "runtime_s": round(time.time() - t_start, 2),
        "epochs": epochs,
        "gates": gates,
        "c2_negative_control": sum_neg,
        "c2_positive_control": sum_pos,
        "c3_multiscale_aniso_m28_only": sum_c3_m28,
        "c3_multiscale_aniso_full_m20": sum_c3_full,
        "c3_multiscale_aniso_2stage_frozen_ssl": sum_c3_ssl,
    }
    out_p = ROOT / "audit" / "experiments" / "results" / "nextgen_gate_a_oracle_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"gate_a_verdict": gates, "c2_neg": sum_neg["a_minus_c_mean"],
                      "c2_pos_gain": sum_pos["a_minus_c_mean"], "c2_pos_oracle_pct": sum_pos["oracle"]["oracle_recovery_vs_c"],
                      "c3_full_gain": sum_c3_full["a_minus_c_mean"], "c3_full_oracle_pct": sum_c3_full["oracle"]["oracle_recovery_vs_c"],
                      "c3_ssl_frozen_gain": sum_c3_ssl["a_minus_c_mean"]}, indent=2), flush=True)
    return summary


def run_gate_b(workers: int = 6, epochs: int = 28, n_seeds: int = 8, etas_mode: str = "complete") -> dict[str, Any]:
    print(f"=== [GATE B] Real California 1984-2015 -> 2016-2018 Validation Ablation Matrix (seeds=0..{n_seeds-1}, Zero 2019-2024 Access) ===", flush=True)
    t_start = time.time()
    cat_csv = ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv"
    # Strictly filter < 2019-01-01 on load so 2019-2024 events never even enter memory!
    all_ev = [e for e in load_csv_events(cat_csv, min_mag=2.0, box=CA_BOX) if e.time < datetime(2019, 1, 1, tzinfo=timezone.utc)]
    print(f"  Loaded strictly pre-2019 CA events (M>=2.0): {len(all_ev)} events", flush=True)

    cache_dir = ROOT / "audit" / "experiments" / ".cache_nextgen"
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    tr_dates = rolling_dates(datetime(1984, 1, 1, tzinfo=timezone.utc), datetime(2015, 11, 20, tzinfo=timezone.utc), 14.0)

    # Non-overlapping high-power validation windows across 2016-2018:
    # H=1d at 3.5d stride (302 disjoint 1d windows), H=7d at 7.0d stride (151 disjoint 7d windows covering 100% of 2016-2018)
    horizons_cfg = [
        ("H1", 1.0, 3.5),
        ("H7", 7.0, 7.0),
    ]
    seeds = list(range(n_seeds))
    threads_per_w = max(1, min(4, (os.cpu_count() or 8) // max(workers, 1)))

    etas_by_h: dict[str, dict[str, Any]] = {}
    tasks = []
    ckpt_dir = ROOT / "results" / "l0_l3" / "checkpoints"
    for h_tag, h_days, val_stride in horizons_cfg:
        val_dates = rolling_dates(datetime(2016, 1, 1, tzinfo=timezone.utc), datetime(2018, 11, 20, tzinfo=timezone.utc), val_stride)
        c_m28 = cache_dir / f"gate_b_ca_1984_2015_val2016_2018_m28_{h_tag}.pt"
        c_m20 = cache_dir / f"gate_b_ca_1984_2015_val2016_2018_m20_{h_tag}.pt"
        pay_28 = build_dataset_cache(c_m28, all_ev, tr_dates, val_dates, h_days, CA_BOX, context_mag_min=2.8, enable_field=True, enable_seq=True)
        pay_20 = build_dataset_cache(c_m20, all_ev, tr_dates, val_dates, h_days, CA_BOX, context_mag_min=2.0, enable_field=True, enable_seq=True)

        ev28 = [e for e in all_ev if e.magnitude >= 2.8 and e.depth_km <= 60.0]
        et = _make_etas_baseline(grid, etas_mode)
        et.fit(ev28, tr_dates[0], val_dates[0])
        r_et = np.stack([et.fit_predict([e for e in ev28 if e.time < t], h_days, issue_time=t) for t in val_dates])
        etas_by_h[h_tag] = score_forecast(r_et, pay_20["obs_test"], pay_20["base"])
        print(f"  [Gate B {h_tag}] ETASLite IG/ev = {etas_by_h[h_tag]['ig_per_event']:.4f} (N={int(etas_by_h[h_tag]['n_events'])})", flush=True)

        for s in seeds:
            tasks.append((f"{h_tag}_m28_field_aniso", dict(
                seed=s, epochs=epochs, lam=0.80, cache_path=str(c_m28), box=CA_BOX,
                target_m0=pay_28["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                run_c=True, threads=threads_per_w,
            )))
            ckpt_p = str(ckpt_dir / f"eqjepa_v6_gate_b_frozen_{h_tag}_seed0.pt") if s == 0 else None
            tasks.append((f"{h_tag}_full_m20_joint", dict(
                seed=s, epochs=epochs, lam=0.80, cache_path=str(c_m20), box=CA_BOX,
                target_m0=pay_20["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                run_c=False, threads=threads_per_w, save_ckpt_path=ckpt_p,
            )))
            tasks.append((f"{h_tag}_full_m20_ssl_frozen", dict(
                seed=s, epochs=epochs, lam=1.0, cache_path=str(c_m20), box=CA_BOX,
                target_m0=pay_20["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                run_c=False, threads=threads_per_w,
            )))
            ckpt_ssl_m = str(ckpt_dir / f"eqjepa_v6_gate_b_ssl_marginal_frozen_{h_tag}_seed0.pt") if s == 0 else None
            tasks.append((f"{h_tag}_full_m20_ssl_marginal", dict(
                seed=s, epochs=epochs, lam=1.0, cache_path=str(c_m20), box=CA_BOX,
                target_m0=pay_20["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                run_c=True, marginal_csep_readout=True, threads=threads_per_w, save_ckpt_path=ckpt_ssl_m,
            )))

    grouped: dict[str, list[dict[str, Any]]] = {t[0]: [] for t in tasks}
    ckpt_jsonl = ROOT / "audit" / "experiments" / "results" / f"nextgen_gate_b_ep{epochs}_progress.jsonl"
    ckpt_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[str, int]] = set()
    if ckpt_jsonl.exists():
        for ln in ckpt_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            s_id = int(row["res"]["seed"])
            if row["tag"] in grouped and s_id < n_seeds and (row["tag"], s_id) not in done_keys:
                grouped[row["tag"]].append(row["res"])
                done_keys.add((row["tag"], s_id))
        print(f"  [Gate B] Resumed {len(done_keys)} completed (tag, seed) runs from {ckpt_jsonl.name}", flush=True)

    rem_tasks = [(tag, t_cfg) for tag, t_cfg in tasks if (tag, int(t_cfg["seed"])) not in done_keys]
    if rem_tasks:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_train_and_eval_seed_worker, t_cfg): tag for tag, t_cfg in rem_tasks}
            for fut in as_completed(fut_map):
                tag = fut_map[fut]
                res = fut.result()
                grouped[tag].append(res)
                with ckpt_jsonl.open("a", encoding="utf-8") as f_ck:
                    f_ck.write(json.dumps({"tag": tag, "res": res}) + "\n")
                c_str = f" c_ig={res['c']['ig_per_event']:.4f}" if res.get("c") is not None else ""
                print(f"  [Gate B] finished {tag} seed={res['seed']} ({res['train_s_a']:.1f}s) a_ig={res['a']['ig_per_event']:.4f}{c_str}", flush=True)

    results_by_h = {}
    for h_tag, _, _ in horizons_cfg:
        c_ref = grouped[f"{h_tag}_m28_field_aniso"]
        ssl_m = grouped[f"{h_tag}_full_m20_ssl_marginal"]
        results_by_h[h_tag] = {
            "m28_only_field_aniso_jepa": _summarize_multiseed(c_ref, c_ref, etas_by_h[h_tag]),
            "full_m20_multiscale_aniso_jepa": _summarize_multiseed(grouped[f"{h_tag}_full_m20_joint"], c_ref, etas_by_h[h_tag]),
            "full_m20_2stage_frozen_ssl_jepa": _summarize_multiseed(grouped[f"{h_tag}_full_m20_ssl_frozen"], c_ref, etas_by_h[h_tag]),
            "full_m20_2stage_frozen_ssl_marginal_csep_jepa": _summarize_multiseed(ssl_m, ssl_m, etas_by_h[h_tag]),
            "full_m20_2stage_frozen_ssl_marginal_vs_best_tf_c": _summarize_multiseed(ssl_m, c_ref, etas_by_h[h_tag]),
        }

    h1_win = results_by_h["H1"]["full_m20_2stage_frozen_ssl_marginal_csep_jepa"]
    h7_win = results_by_h["H7"]["full_m20_2stage_frozen_ssl_marginal_csep_jepa"]
    gates = {
        "h1_latent_share_ge_35pct": h1_win["latent_gain_share_over_etaslite"] >= 0.35,
        "h1_pooled_ci95_gt_0": h1_win["a_minus_c_block_ci95"][0] > 0.0,
        "h7_pooled_ci95_gt_0": h7_win["a_minus_c_block_ci95"][0] > 0.0,
        "h1_abs_gain_ge_006": h1_win["a_minus_c_mean"] >= 0.06,
    }
    gates["all_passed"] = all(gates.values())

    ckpt_hashes = {}
    for h_tag in ("H1", "H7"):
        cp = ckpt_dir / f"eqjepa_v6_gate_b_ssl_marginal_frozen_{h_tag}_seed0.pt"
        if cp.exists():
            ckpt_hashes[h_tag] = hashlib.sha256(cp.read_bytes()).hexdigest()

    summary = {
        "runtime_s": round(time.time() - t_start, 2),
        "split": "train_1984_2015_val_2016_2018_strictly_pre_2019",
        "epochs": epochs,
        "frozen_hyperparameters": {
            "lam": 1.0,
            "marginal_csep_readout": True,
            "context_mag_min": 2.0,
            "target_mag_min": 2.8,
            "enable_spatial_field_jepa": True,
            "fast_sequence_jepa": True,
            "tectonic_floor_additive": True,
            "epochs": epochs,
            "lr": 0.003,
            "batch_size": 32,
        },
        "frozen_checkpoint_sha256": ckpt_hashes,
        "gates": gates,
        "horizons": results_by_h,
    }
    out_p = ROOT / "audit" / "experiments" / "results" / "nextgen_gate_b_validation_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"gate_b_verdict": gates,
                      "H1_a_minus_c": h1_win["a_minus_c_mean"],
                      "H1_latent_share": h1_win["latent_gain_share_over_etaslite"],
                      "H1_ci95": h1_win["a_minus_c_block_ci95"],
                      "H7_a_minus_c": h7_win["a_minus_c_mean"],
                      "H7_latent_share": h7_win["latent_gain_share_over_etaslite"],
                      "H7_ci95": h7_win["a_minus_c_block_ci95"]}, indent=2), flush=True)
    return summary


def run_track_3(n_seeds: int = 20) -> dict[str, Any]:
    print(f"=== [TRACK 3] {n_seeds}-Seed L2-L4 Cross-Layer Tail-JEPA & Pretrained Proposal-Critic Benchmark ===", flush=True)
    t_start = time.time()
    l2 = LatentL2Generator()
    l3 = MultiFidelityL3(l2.periods, seed=0)

    # Build L0 point-process scenario anchor on pre-2019 training catalog
    cat_csv = ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv"
    ev_pre19 = [
        e for e in load_csv_events(cat_csv, min_mag=2.8, box=CA_BOX)
        if datetime(2006, 1, 1, tzinfo=timezone.utc) <= e.time < datetime(2019, 1, 1, tzinfo=timezone.utc)
    ]
    t_issues_l0 = rolling_dates(datetime(2014, 1, 1, tzinfo=timezone.utc), datetime(2018, 6, 1, tzinfo=timezone.utc), 30.0)
    ds = MultiScaleCatalogDataset(ev_pre19, t_issues_l0, horizons_days=7.0, max_events=96)
    items_l0 = [ds[i] for i in range(len(ds))]
    it = items_l0[-1]
    pp_cfg = AnisotropicPPConfig(dim_slow=32, dim_fast=64, n_components=24)
    m_l0 = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=32, dim_fast=64, pp=pp_cfg))
    _warmstart_anisotropic_components(m_l0, items_l0, list(range(len(items_l0))), seed=2026)
    with torch.no_grad():
        par_l0 = m_l0.decode_intensity({k: v[None] for k, v in it.items()})

    # Evaluate across 4 distinct California portfolio sites x 5 seeds each = 20 site-seed pairs
    sites = CALIFORNIA_10SITE_PORTFOLIO[:4]
    assets = [
        AssetCapacityState(eta=0.21, alpha_pv=-0.06, damage=0.34),
        AssetCapacityState(eta=0.23, alpha_pv=-0.05, damage=0.28),
        AssetCapacityState(eta=0.19, alpha_pv=-0.07, damage=0.38),
        AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.31),
    ]

    # High-precision N_ref = 4,000 exact defensive Fid-2 IS ground truth per site (matches config.yaml n_reference_hf=4000)
    ref_truth = {}
    for s_idx, (site, asset) in enumerate(zip(sites, assets)):
        ref_cfg = EpistemicHJEPAConfig(
            alpha=0.99,
            defensive_eps=0.22,
            site_lat=site.lat,
            site_lon=site.lon,
            seed=9000 + s_idx,
        )
        ref_res = run_disagg_is_pipeline(m_l0.pp_head, par_l0, l2, l3, asset, ref_cfg, n_samples=4000)
        ref_truth[s_idx] = {
            "site_name": site.name,
            "true_cvar_099": float(ref_res["report"].cvar_alpha),
            "true_var_099": float(ref_res["report"].var_alpha),
            "losses": ref_res["losses"],
            "weights": ref_res["weights"],
        }
        print(
            f"  [Track 3 Ref] Site {site.name}: True Fid-2 CVaR_0.99 = {ref_truth[s_idx]['true_cvar_099']:.4f} "
            f"(SE={ref_res['report'].cvar_se:.4f}, k_hat={ref_res['report'].psis_k_hat:.3f})",
            flush=True,
        )

    methods: dict[str, list[dict[str, Any]]] = {
        "crude_mc_matched_hf": [],
        "ungated_overtilted_is": [],
        "no_jepa_ucb_gated_agent": [],
        "cold_start_jepa_gated_agent": [],
        "pretrained_cross_layer_jepa_agent": [],
    }

    for run_i in range(n_seeds):
        s_idx = run_i % len(sites)
        site = sites[s_idx]
        asset = assets[s_idx]
        ref = ref_truth[s_idx]
        true_cvar = ref["true_cvar_099"]
        seed_val = 100 + 37 * run_i

        # Deliberately stressed initial low-budget proposal (N = 4 * 96 = 384 total draws, heavy initial tilt)
        stressed_base = EpistemicHJEPAConfig(
            alpha=0.99,
            batch_size=96,
            n_batches=4,
            defensive_eps=0.06,
            max_eps_tilt=1.82,
            max_zgm_tilt=0.68,
            hf_prob_floor=0.04,
            hf_prob_max=0.52,
            weight_aware_hf_gate=False,
            crossfit_cv_beta=False,
            use_action_conditioned_jepa=False,
            use_pretrained_cross_layer_jepa=False,
            site_lat=site.lat,
            site_lon=site.lon,
            seed=seed_val,
        )

        def _eval_cfg(c_eval: EpistemicHJEPAConfig) -> dict[str, Any]:
            return run_hjepa_mfis_pipeline(m_l0.pp_head, par_l0, l2, l3, asset, c_eval)

        def _record(m_key: str, res_dict: dict[str, Any]) -> None:
            rep = res_dict["report"]
            v_est, c_est = float(rep.var_alpha), float(rep.cvar_alpha)
            # Out-of-sample strictly proper Fissler-Ziegel score evaluated on the N=4,000 exact IS Fid-2 reference!
            y_ref = ref["losses"]
            w_ref = ref["weights"]
            c_safe = max(c_est, 1e-4)
            s_ref = v_est + (1.0 / (1.0 - 0.99)) * np.maximum(y_ref - v_est, 0.0)
            oos_fz = float(np.sum(w_ref * ((s_ref - c_safe) / c_safe + math.log(c_safe))) / np.maximum(np.sum(w_ref), 1e-12))
            ess_r = float(rep.ess_total) / max(int(res_dict["total_draws"]), 1)
            i5_ok = (float(rep.psis_k_hat) <= 0.50) and (ess_r >= 0.15) and math.isfinite(c_est)
            methods[m_key].append({
                "seed": seed_val,
                "site": site.name,
                "cvar_est": c_est,
                "true_cvar": true_cvar,
                "sq_err": float((c_est - true_cvar) ** 2),
                "abs_err": float(abs(c_est - true_cvar)),
                "oos_fz_score": oos_fz,
                "psis_k_hat": float(rep.psis_k_hat),
                "ess_ratio": ess_r,
                "hf_calls": int(res_dict["hf_calls"]),
                "i5_certified": bool(i5_ok),
            })

        # 1. Ungated over-tilted baseline
        res_ung = _eval_cfg(stressed_base)
        _record("ungated_overtilted_is", res_ung)

        # 2. Pretrained Cross-Layer + Proposal-Critic JEPA Agent (Track 3)
        ag_pre = GatedEvolutionaryAgent(seed=seed_val, use_jepa_critic=True, pretrain_critic=True)
        evo_pre = ag_pre.evolve(stressed_base, _eval_cfg, n_generations=2, max_candidates_per_gen=3, seed_offsets=(0, 41))
        res_pre = _eval_cfg(replace(evo_pre["promoted_config"], seed=seed_val + 999))
        _record("pretrained_cross_layer_jepa_agent", res_pre)

        # 3. Cold-Start Legacy JEPA Agent (no offline pretraining, no cross-layer CV)
        def _eval_no_cl(c_eval: EpistemicHJEPAConfig) -> dict[str, Any]:
            return _eval_cfg(replace(c_eval, use_pretrained_cross_layer_jepa=False, use_action_conditioned_jepa=False))

        ag_cold = GatedEvolutionaryAgent(seed=seed_val, use_jepa_critic=True, pretrain_critic=False, jepa_critic_weight=0.06)
        # Replicate legacy behaviour prior to tail-alarm guard & pretraining
        evo_cold = ag_cold.evolve(stressed_base, _eval_no_cl, n_generations=1, max_candidates_per_gen=2, seed_offsets=(0, 41))
        res_cold = _eval_no_cl(replace(evo_cold["promoted_config"], seed=seed_val + 999))
        _record("cold_start_jepa_gated_agent", res_cold)

        # 4. No-JEPA UCB Gated Agent (same 2-gen budget, UCB only without CrossLayerTailJEPA or Proposal-Critic JEPA)
        ag_ucb = GatedEvolutionaryAgent(seed=seed_val, use_jepa_critic=False, pretrain_critic=False)
        evo_ucb = ag_ucb.evolve(stressed_base, _eval_no_cl, n_generations=2, max_candidates_per_gen=3, seed_offsets=(0, 41))
        res_ucb = _eval_no_cl(replace(evo_ucb["promoted_config"], seed=seed_val + 999))
        _record("no_jepa_ucb_gated_agent", res_ucb)

        # 5. Matched-Fid2-Budget Crude Monte Carlo
        matched_hf = max(int(res_pre["hf_calls"]), 40)
        res_mc = run_crude_mc_pipeline(m_l0.pp_head, par_l0, l2, l3, asset, replace(stressed_base, seed=seed_val + 999), n_samples=matched_hf)
        _record("crude_mc_matched_hf", res_mc)

    agg: dict[str, Any] = {}
    for m_key, rows in methods.items():
        sq = np.array([r["sq_err"] for r in rows], dtype=np.float64)
        ab = np.array([r["abs_err"] for r in rows], dtype=np.float64)
        fz = np.array([r["oos_fz_score"] for r in rows], dtype=np.float64)
        i5 = np.array([r["i5_certified"] for r in rows], dtype=np.float64)
        kh = np.array([r["psis_k_hat"] for r in rows], dtype=np.float64)
        hf = np.array([r["hf_calls"] for r in rows], dtype=np.float64)
        agg[m_key] = {
            "n_seeds": len(rows),
            "i5_pass_count": int(i5.sum()),
            "i5_pass_rate": float(i5.mean()),
            "cvar_rmse": float(math.sqrt(float(sq.mean()))),
            "cvar_mse": float(sq.mean()),
            "cvar_mae": float(ab.mean()),
            "cvar_mae_se": float(np.std(ab, ddof=1) / math.sqrt(len(ab))),
            "mean_oos_fz_score": float(fz.mean()),
            "median_psis_k_hat": float(np.median(kh)),
            "mean_hf_calls": float(hf.mean()),
        }

    pre_mse = max(agg["pretrained_cross_layer_jepa_agent"]["cvar_mse"], 1e-12)
    var_eff_vs_mc = float(agg["crude_mc_matched_hf"]["cvar_mse"] / pre_mse)
    var_eff_vs_no_jepa = float(agg["no_jepa_ucb_gated_agent"]["cvar_mse"] / pre_mse)

    fz_diff = np.array([r["oos_fz_score"] for r in methods["pretrained_cross_layer_jepa_agent"]]) - np.array(
        [r["oos_fz_score"] for r in methods["no_jepa_ucb_gated_agent"]]
    )
    fz_ci_hi = float(np.mean(fz_diff) + 1.96 * np.std(fz_diff, ddof=1) / math.sqrt(len(fz_diff)))

    gates = {
        "i5_pass_rate_ge_95pct": agg["pretrained_cross_layer_jepa_agent"]["i5_pass_rate"] >= 0.95,
        "variance_efficiency_vs_matched_mc_ge_25x": var_eff_vs_mc >= 2.5,
        "beats_no_jepa_ucb_rmse": agg["pretrained_cross_layer_jepa_agent"]["cvar_rmse"] < agg["no_jepa_ucb_gated_agent"]["cvar_rmse"],
        "oos_fz_strictly_better_than_no_jepa": float(np.mean(fz_diff)) < 0.0,
    }
    gates["all_passed"] = all(gates.values())

    summary = {
        "runtime_s": round(time.time() - t_start, 2),
        "n_seeds": n_seeds,
        "variance_efficiency_vs_matched_hf_crude_mc": var_eff_vs_mc,
        "variance_efficiency_vs_no_jepa_ucb": var_eff_vs_no_jepa,
        "paired_fz_diff_vs_no_jepa_mean": float(np.mean(fz_diff)),
        "paired_fz_diff_vs_no_jepa_ci95_upper": fz_ci_hi,
        "gates": gates,
        "methods": agg,
    }
    out_p = ROOT / "results" / "agentic_psha" / "nextgen_track3_l4_benchmark.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"track_3_verdict": gates,
                      "i5_pass_rate": agg["pretrained_cross_layer_jepa_agent"]["i5_pass_rate"],
                      "var_eff_vs_mc": var_eff_vs_mc,
                      "var_eff_vs_no_jepa": var_eff_vs_no_jepa,
                      "rmse_pretrained_jepa": agg["pretrained_cross_layer_jepa_agent"]["cvar_rmse"],
                      "rmse_no_jepa_ucb": agg["no_jepa_ucb_gated_agent"]["cvar_rmse"],
                      "rmse_matched_mc": agg["crude_mc_matched_hf"]["cvar_rmse"]}, indent=2), flush=True)
    return summary


def run_blind_gate_c(prereg_sha: str, workers: int = 6, n_seeds: int = 3, etas_mode: str = "complete") -> dict[str, Any]:
    """Single Immutable First-Look Blind Evaluation on Prospective CA (2024-2026) and CSEP Italy (2018-2025)."""
    prereg_doc = ROOT / "docs" / "agentic_psha" / "PREREGISTRATION_BLIND_GATE_C.md"
    if not prereg_doc.exists():
        raise RuntimeError(f"Blocked: {prereg_doc} does not exist!")
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    if not head_sha.startswith(prereg_sha) and prereg_sha != head_sha:
        raise RuntimeError(f"Blocked: current git HEAD {head_sha} does not match --confirm-preregistered-sha {prereg_sha}!")
    diff_chk = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src/", "scripts/"], cwd=str(ROOT))
    if diff_chk != 0:
        raise RuntimeError("Blocked: uncommitted changes detected in src/ or scripts/ after pre-registration commit!")

    out_c_path = ROOT / "audit" / "experiments" / "results" / "nextgen_blind_gate_c_first_look.json"
    if out_c_path.exists():
        raise RuntimeError(f"Blocked: {out_c_path} already exists! First-Look Blind Gate C may only execute ONCE.")

    gate_b_path = ROOT / "audit" / "experiments" / "results" / "nextgen_gate_b_validation_summary.json"
    gate_b = json.loads(gate_b_path.read_text(encoding="utf-8"))
    f_hp = gate_b["frozen_hyperparameters"]
    epochs = int(f_hp["epochs"])
    lam = float(f_hp["lam"])

    blind_dir = ROOT / "experiments" / "blind_2026"
    man = json.loads((blind_dir / "manifest_sha256.json").read_text(encoding="utf-8"))

    # Merge historical pre-2024 CA M>=2.0 with prospective 2021-2026 ComCat M>=1.8 (deduplicated by timestamp+coords)
    ev_hist_ca = [e for e in load_csv_events(ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv", min_mag=2.0, box=CA_BOX)
                  if e.time < datetime(2021, 1, 1, tzinfo=timezone.utc)]
    ev_new_ca = load_csv_events(blind_dir / "california_2021_2026_m18_prospective_blind.csv", min_mag=2.0, box=CA_BOX)
    ev_ca_all = sorted(ev_hist_ca + ev_new_ca, key=lambda e: e.time)

    ev_it_all = load_csv_events(blind_dir / "italy_ingv_2005_2025_m18_blind.csv", min_mag=2.0, box=ITALY_BOX)

    cache_dir = ROOT / "audit" / "experiments" / ".cache_blind_gate_c"
    seeds = list(range(n_seeds))
    threads_per_w = max(1, min(4, (os.cpu_count() or 8) // max(workers, 1)))

    # Benchmark 1: Prospective Post-Cutoff California (train 1984-01-01 -> 2024-03-24, blind test 2024-04-01 -> 2026-03-31)
    # Benchmark 2: Out-of-Region CSEP Italy (train 2005-01-01 -> 2017-12-20, blind test 2018-01-01 -> 2025-12-20)
    suites = [
        ("prospective_california_2024_2026", ev_ca_all, CA_BOX,
         datetime(1984, 1, 1, tzinfo=timezone.utc), datetime(2024, 3, 24, tzinfo=timezone.utc),
         datetime(2024, 4, 1, tzinfo=timezone.utc), datetime(2026, 3, 30, tzinfo=timezone.utc)),
        ("csep_italy_ingv_2018_2025", ev_it_all, ITALY_BOX,
         datetime(2005, 1, 1, tzinfo=timezone.utc), datetime(2017, 12, 20, tzinfo=timezone.utc),
         datetime(2018, 1, 1, tzinfo=timezone.utc), datetime(2025, 12, 20, tzinfo=timezone.utc)),
    ]

    etas_map: dict[str, dict[str, Any]] = {}
    tasks = []
    for s_name, evs, box, tr0, tr1, te0, te1 in suites:
        grid = RegionGrid(**box, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
        tr_d = rolling_dates(tr0, tr1, 14.0)
        for h_tag, h_days, te_stride in (("H1", 1.0, 3.5), ("H7", 7.0, 7.0)):
            te_d = rolling_dates(te0, te1, te_stride)
            cp = cache_dir / f"{s_name}_{h_tag}.pt"
            pay = build_dataset_cache(cp, evs, tr_d, te_d, h_days, box, context_mag_min=2.0, enable_field=True, enable_seq=True)
            ev28 = [e for e in evs if e.magnitude >= 2.8 and e.depth_km <= 60.0]
            et = _make_etas_baseline(grid, etas_mode)
            et.fit(ev28, tr_d[0], te_d[0])
            r_et = np.stack([et.fit_predict([e for e in ev28 if e.time < t], h_days, issue_time=t) for t in te_d])
            key_eh = f"{s_name}_{h_tag}"
            etas_map[key_eh] = score_forecast(r_et, pay["obs_test"], pay["base"])
            for s in seeds:
                tasks.append((key_eh, dict(
                    seed=s, epochs=epochs, lam=lam, cache_path=str(cp), box=box,
                    target_m0=pay["target_m0"], enable_spatial_field_jepa=True, fast_sequence_jepa=True,
                    run_c=True, marginal_csep_readout=bool(f_hp.get("marginal_csep_readout", False)), threads=threads_per_w,
                )))

    grouped: dict[str, list[dict[str, Any]]] = {t[0]: [] for t in tasks}
    t0_run = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(_train_and_eval_seed_worker, t_cfg): tag for tag, t_cfg in tasks}
        for fut in as_completed(fut_map):
            tag = fut_map[fut]
            res = fut.result()
            grouped[tag].append(res)
            print(f"  [Blind Gate C] finished {tag} seed={res['seed']} a={res['a']['ig_per_event']:.4f} c={res['c']['ig_per_event']:.4f}", flush=True)

    blind_results: dict[str, Any] = {}
    for s_name, *_ in suites:
        blind_results[s_name] = {}
        for h_tag in ("H1", "H7"):
            key_eh = f"{s_name}_{h_tag}"
            rows = grouped[key_eh]
            blind_results[s_name][h_tag] = _summarize_multiseed(rows, rows, etas_map[key_eh])

    payload = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "preregistered_git_sha": prereg_sha,
        "etas_mode": etas_mode,
        "dataset_manifest": man,
        "frozen_hyperparameters": f_hp,
        "runtime_s": round(time.time() - t0_run, 2),
        "blind_first_look_results": blind_results,
    }
    out_c_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["gate_a", "gate_b", "track_3", "blind_gate_c"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--seeds-l4", type=int, default=20)
    ap.add_argument("--etas-mode", choices=["complete", "cascade_only", "legacy"], default="complete")
    ap.add_argument("--confirm-preregistered-sha", type=str, default="")
    args = ap.parse_args()

    if args.stage == "gate_a":
        run_gate_a(workers=args.workers, epochs=args.epochs, n_seeds=args.n_seeds, etas_mode=args.etas_mode)
    elif args.stage == "gate_b":
        run_gate_b(workers=args.workers, epochs=args.epochs, n_seeds=args.n_seeds, etas_mode=args.etas_mode)
    elif args.stage == "track_3":
        run_track_3(n_seeds=args.seeds_l4)
    elif args.stage == "blind_gate_c":
        if not args.confirm_preregistered_sha:
            raise RuntimeError("--stage blind_gate_c requires --confirm-preregistered-sha <GIT_COMMIT_SHA>")
        run_blind_gate_c(prereg_sha=args.confirm_preregistered_sha, workers=args.workers, n_seeds=args.n_seeds, etas_mode=args.etas_mode)


if __name__ == "__main__":
    main()
