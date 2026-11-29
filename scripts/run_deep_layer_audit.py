"""Comprehensive Statistical, Physical, and Cross-Layer CVaR Audit (L0 -> L5).

Performs rigorous per-layer distribution checks, Poissonian vs. overdispersed count
audits, L2 ground-motion & waveform verification, L3 hysteretic & loss-atom analysis,
systematic 10-lever layer-by-layer CVaR attribution, L4 Fissler-Ziegel & MFIS
diagnostics, L5 POMDP Value-of-Information & Ridgecrest crisis evaluation, and a
12-gate formal verification ledger.

Outputs:
  - ``results/agentic_psha/deep_audit_summary.json`` (and ``summary.json``)
  - ``results/agentic_psha/deep_audit_arrays.npz``
  - ``results/agentic_psha/checkpoints/l0_hjepa.pt``
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
import torch
from torch.utils.data import DataLoader

from cvar_psha.core.psis import psis_smooth
from cvar_psha.core.scoring import (
    estimate_elicitable_tail_risk,
    fissler_ziegel_score,
)
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    CALIFORNIA_10SITE_PORTFOLIO,
    ParticleBeliefState,
    SeismicAssetPOMDP,
    apply_physical_action,
)
from cvar_psha.eq_jepa.l2_generator import (
    LatentL2Generator,
    NeuralL2Generator,
    baker_jayaram_2008_rho,
    ergodic_crustal_gmm,
    girsanov_gaussian_iw,
    hypocentral_distance_km,
)
from cvar_psha.eq_jepa.l3_multifidelity import (
    AssetCapacityState,
    MultiFidelityL3,
    mdof_3story_max_ductility,
)
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    LN10,
    MultiScaleCatalogDataset,
    ParametricExcitationBaseline,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    _dt_to_days,
    csep_clustered_etas_s_quantiles,
    csep_iid_s_quantiles,
    latent_collapse_diagnostics,
    load_california_catalog_csv,
)
from cvar_psha.eq_jepa.sdof import G, sdof_max_ductility
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
    compound_poisson_window_cvar,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    CANONICAL_PARETO_L4_KWARGS,
    EpistemicHJEPAConfig,
    run_crude_mc_pipeline,
    run_disagg_is_pipeline,
    run_flat_amis_mfis_pipeline,
    run_hjepa_mfis_pipeline,
)


def _acf(x: np.ndarray, max_lag: int = 8) -> np.ndarray:
    xc = np.asarray(x, dtype=np.float64) - np.mean(x)
    denom = float(np.sum(xc ** 2))
    if denom <= 1e-12:
        return np.zeros(max_lag)
    return np.array([float(np.sum(xc[:-k] * xc[k:]) / denom) for k in range(1, max_lag + 1)])


def _randomized_pit_poisson(counts: np.ndarray, lambdas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = np.asarray(counts, dtype=int)
    lam = np.maximum(np.asarray(lambdas, dtype=np.float64), 1e-8)
    cdf_hi = stats.poisson.cdf(k, lam)
    cdf_lo = np.where(k > 0, stats.poisson.cdf(k - 1, lam), 0.0)
    u = rng.random(len(k))
    return cdf_lo + u * (cdf_hi - cdf_lo)


def _randomized_pit_nb(
    counts: np.ndarray,
    mus: np.ndarray,
    r_disp: float | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    k = np.asarray(counts, dtype=int)
    mu = np.maximum(np.asarray(mus, dtype=np.float64), 1e-8)
    r = np.maximum(np.asarray(r_disp, dtype=np.float64), 1e-4)
    p = r / (r + mu)
    cdf_hi = stats.nbinom.cdf(k, r, p)
    cdf_lo = np.where(k > 0, stats.nbinom.cdf(k - 1, r, p), 0.0)
    u = rng.random(len(k))
    return cdf_lo + u * (cdf_hi - cdf_lo)


def _fit_nb_dispersion(counts: np.ndarray, mus: np.ndarray) -> float:
    k = np.asarray(counts, dtype=np.float64)
    mu = np.maximum(np.asarray(mus, dtype=np.float64), 1e-6)
    from scipy.special import gammaln

    def nll(log_r: float) -> float:
        r = math.exp(log_r)
        ll = (
            gammaln(k + r)
            - gammaln(r)
            - gammaln(k + 1.0)
            + r * np.log(r / (r + mu))
            + k * np.log(mu / (r + mu))
        )
        return -float(np.sum(ll))

    res = minimize_scalar(nll, bounds=(math.log(0.15), math.log(200.0)), method="bounded")
    return float(math.exp(res.x))


def _rolling_dates(start_yr: int, end_yr: int, stride_days: float) -> list[datetime]:
    t = datetime(start_yr, 1, 1, tzinfo=timezone.utc)
    t_end = datetime(end_yr, 11, 20, tzinfo=timezone.utc)
    out = []
    while t <= t_end:
        out.append(t)
        t = t + timedelta(days=stride_days)
    return out


def _warmstart_fault_segments(
    model: TwoScaleHJEPA,
    cached_items: list[dict],
    train_indices: list[int],
    seed: int = 0,
    force_isotropic: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    pts, deps = [], []
    for idx in train_indices:
        item = cached_items[idx]
        m = item["future_mask"].numpy()
        if m.any():
            ev = item["future_events"].numpy()[m]
            pts.append(np.column_stack([ev[:, 2], ev[:, 1]]))
            deps.append(ev[:, 3])
    XY = np.concatenate(pts, axis=0)
    Z = np.concatenate(deps, axis=0)
    if not force_isotropic:
        model.pp_head.set_historical_spatial_prior(XY[:, 0], XY[:, 1], smoothing=0.35)

    K = model.cfg.pp.n_components
    centers = XY[rng.choice(len(XY), size=K, replace=False)].copy()
    labels = np.zeros(len(XY), dtype=int)
    for _ in range(16):
        d2 = np.sum((XY[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(d2, axis=1)
        for k in range(K):
            mk = labels == k
            if np.any(mk):
                centers[k] = XY[mk].mean(axis=0)

    with torch.no_grad():
        counts_k = np.zeros(K, dtype=np.float64)
        for k in range(K):
            mk = labels == k
            counts_k[k] = max(int(mk.sum()), 1)
            model.pp_head.mu_lon_param[k] = float(centers[k, 0])
            model.pp_head.mu_lat_param[k] = float(centers[k, 1])
            if int(mk.sum()) >= 5 and not force_isotropic:
                cov = np.cov(XY[mk], rowvar=False) + 1e-4 * np.eye(2)
                vals, vecs = np.linalg.eigh(cov)
                s_min = math.sqrt(max(float(vals[0]), 0.002))
                s_maj = math.sqrt(max(float(vals[1]), 0.005))
                ang = math.atan2(float(vecs[1, 1]), float(vecs[0, 1]))
                if ang > 0.5 * math.pi:
                    ang -= math.pi
                elif ang < -0.5 * math.pi:
                    ang += math.pi
                model.pp_head.ls_maj_param[k] = math.log(np.clip(s_maj, 0.07, 1.8))
                model.pp_head.ls_min_param[k] = math.log(np.clip(s_min, 0.035, 1.0))
                raw_th = np.arctanh(np.clip(ang / (0.5 * math.pi), -0.95, 0.95))
                model.pp_head.raw_theta_param[k] = float(raw_th)
                model.pp_head.mu_dep_param[k] = float(np.median(Z[mk]))
            else:
                model.pp_head.ls_maj_param[k] = math.log(0.75)
                model.pp_head.ls_min_param[k] = math.log(0.75)
                model.pp_head.raw_theta_param[k] = 0.0
        log_prior = np.log(counts_k / counts_k.sum())
        model.pp_head.mix.bias.copy_(torch.from_numpy((log_prior - log_prior.mean()).astype(np.float32)))
        train_mean_count = float(np.mean([float(cached_items[i]["future_count"]) for i in train_indices]))
        h0 = float(cached_items[train_indices[0]]["horizon_days"])
        daily_target = max(train_mean_count / max(h0, 1.0), 0.05)
        model.pp_head.base_rate.bias.fill_(math.log(math.expm1(daily_target)))


def _csep_one_sided_s_quantiles(
    expected_cell_probs: np.ndarray,
    future_events_list: list[np.ndarray],
    cfg: AnisotropicPPConfig,
    n_sim: int = 250,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    quantiles = []
    for w_idx, evs in enumerate(future_events_list):
        n_obs = len(evs)
        if n_obs < 1:
            continue
        p_cell = np.maximum(expected_cell_probs[w_idx].ravel(), 1e-12)
        p_cell = p_cell / p_cell.sum()
        lats, lons = evs[:, 1], evs[:, 2]
        i_lat = np.clip(((lats - cfg.min_lat) / (cfg.max_lat - cfg.min_lat) * cfg.n_grid_lat).astype(int), 0, cfg.n_grid_lat - 1)
        i_lon = np.clip(((lons - cfg.min_lon) / (cfg.max_lon - cfg.min_lon) * cfg.n_grid_lon).astype(int), 0, cfg.n_grid_lon - 1)
        obs_cells = i_lat * cfg.n_grid_lon + i_lon
        obs_ll = float(np.sum(np.log(p_cell[obs_cells])))
        sim_draws = rng.choice(len(p_cell), size=(n_sim, n_obs), p=p_cell)
        sim_lls = np.sum(np.log(p_cell[sim_draws]), axis=1)
        quantiles.append(float(np.mean(sim_lls <= obs_ll + 1e-9)))
    return np.asarray(quantiles, dtype=np.float64)


def _hysteretic_loop_trace(accel_1d: np.ndarray, dt: float, T1: float, zeta: float, eta: float, alpha_pv: float, elastic: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return full trajectory ``(u / uy, fs / (m*g))`` for SDOF hysteretic loop visualization."""
    w0 = 2.0 * math.pi / T1
    k0 = w0 ** 2
    c = 2.0 * zeta * w0
    fy = eta * G
    uy = fy / k0
    u_prev, u, fh = 0.0, 0.0, 0.0
    fh_cap = (1.0 - alpha_pv) * fy
    a1 = 1.0 / (dt ** 2) + c / (2.0 * dt)
    a2 = 2.0 / (dt ** 2)
    a3 = 1.0 / (dt ** 2) - c / (2.0 * dt)

    du_hist = np.zeros(len(accel_1d))
    fs_hist = np.zeros(len(accel_1d))
    for i, ag in enumerate(accel_1d):
        fs = (k0 * u) if elastic else (alpha_pv * k0 * u + fh)
        du_hist[i] = u / uy
        fs_hist[i] = fs / G
        if abs(u / uy) > 28.0:
            du_hist[i:] = du_hist[i]
            fs_hist[i:] = 0.0
            break
        un = (-ag - fs + a2 * u - a3 * u_prev) / a1
        if not elastic:
            fh = float(np.clip(fh + (1.0 - alpha_pv) * k0 * (un - u), -fh_cap, fh_cap))
        u_prev, u = u, un
    return du_hist, fs_hist


def run_audit(out_dir: Path, seed: int = 2026) -> None:
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    t_start = time.perf_counter()

    # =========================================================================
    # SECTION 1: L0 & L1 — Count/Mark Distributions, Poissonian Check & CSEP
    # =========================================================================
    print("[Audit 1/6] Running L0/L1 Poissonian, PIT, Mark Distribution & Anisotropy Checks...", flush=True)
    cat_csv = "results/l0_l3/data/california_catalog_declustered_vetted.csv"
    raw_events = load_california_catalog_csv(cat_csv, declustered_only=False)
    decl_events = load_california_catalog_csv(cat_csv, declustered_only=True)

    # Full 2000-2024 non-overlapping 7-day count comparison (Undeclustered vs Declustered)
    raw_days = np.array([_dt_to_days(e.time) for e in raw_events])
    decl_days = np.array([_dt_to_days(e.time) for e in decl_events])
    week_bins = np.arange(0.0, 9100.0, 7.0)
    counts_7d_raw, _ = np.histogram(raw_days, bins=week_bins)
    counts_7d_decl, _ = np.histogram(decl_days, bins=week_bins)

    disp_raw_7d = float(np.var(counts_7d_raw, ddof=1) / max(np.mean(counts_7d_raw), 1e-8))
    disp_decl_7d = float(np.var(counts_7d_decl, ddof=1) / max(np.mean(counts_7d_decl), 1e-8))
    acf_raw_7d = _acf(counts_7d_raw, 8)
    acf_decl_7d = _acf(counts_7d_decl, 8)

    arrays["counts_7d_raw"] = counts_7d_raw
    arrays["counts_7d_decl"] = counts_7d_decl
    arrays["acf_raw_7d"] = acf_raw_7d
    arrays["acf_decl_7d"] = acf_decl_7d

    # Train / load TwoScaleHJEPA (with 14% smoothed historical spatial floor, Helmstetter et al. 2007)
    train_dates = _rolling_dates(2006, 2018, 14.0)
    test_dates = _rolling_dates(2019, 2024, 14.0)  # Finer 14-day test resolution -> 154 prospective windows!
    all_dates = train_dates + test_dates
    n_train = len(train_dates)

    ds = MultiScaleCatalogDataset(raw_events, all_dates, horizons_days=7.0, max_events=256)
    cached_items = [ds[i] for i in range(len(ds))]
    train_idx = list(range(n_train))
    test_idx = list(range(n_train, len(all_dates)))

    # Calibrate 7-day spontaneous immigrant rate strictly on 2006-2018 G-K declustered training catalog
    decl_train_ds = MultiScaleCatalogDataset(decl_events, train_dates, horizons_days=7.0)
    imm_rate_train_7d = float(np.mean([float(decl_train_ds[i]["future_count"]) for i in range(n_train)]))

    pp_cfg = AnisotropicPPConfig(dim_slow=64, dim_fast=128, n_components=40, bg_uniform_eps=0.14)
    hj_cfg = TwoScaleHJEPAConfig(dim_slow=64, dim_fast=128, pp=pp_cfg)
    model = TwoScaleHJEPA(hj_cfg)
    _warmstart_fault_segments(model, cached_items, train_idx, seed=seed)

    ckpt_path = ckpt_dir / "l0_hjepa_v4.pt"
    train_subset = [cached_items[i] for i in train_idx]
    loader = DataLoader(train_subset, batch_size=32, shuffle=True)

    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    else:
        opt = torch.optim.AdamW([p for n, p in model.named_parameters() if "disp_r" not in n], lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24, eta_min=3e-4)
        model.train()
        for _ in range(24):
            for batch in loader:
                loss, _ = model.loss(batch)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                model.update_target_ema()
            sched.step()
        model.fit_endogenous_dispersion_oof(
            cached_items,
            train_idx,
            warmstart_fn=_warmstart_fault_segments,
            n_folds=5,
            oof_epochs=16,
            l2_reg=0.80,
            seed=seed,
        )
        torch.save(model.state_dict(), ckpt_path)

    # Isotropic ablation (original model_pp: 24 isotropic circles, no smoothed spatial floor)
    iso_pp_cfg = AnisotropicPPConfig(dim_slow=64, dim_fast=128, n_components=24, bg_uniform_eps=0.0)
    iso_model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=64, dim_fast=128, pp=iso_pp_cfg))
    _warmstart_fault_segments(iso_model, cached_items, train_idx, seed=seed, force_isotropic=True)
    iso_model.pp_head.raw_theta_param.requires_grad_(False)
    opt_iso = torch.optim.AdamW([p for p in iso_model.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-4)
    iso_model.train()
    for _ in range(10):
        for batch in loader:
            with torch.no_grad():
                iso_model.pp_head.ls_min_param.copy_(iso_model.pp_head.ls_maj_param.clamp_min(math.log(0.65)))
                iso_model.pp_head.ls_maj_param.clamp_min_(math.log(0.65))
            loss_i, _ = iso_model.loss(batch)
            opt_iso.zero_grad()
            loss_i.backward()
            torch.nn.utils.clip_grad_norm_(iso_model.parameters(), 2.0)
            opt_iso.step()
            iso_model.update_target_ema()

    exc_base = ParametricExcitationBaseline(pp_cfg)
    exc_base.fit(cached_items, train_idx)
    stat_base = ParametricExcitationBaseline(pp_cfg)
    stat_base.fit(cached_items, train_idx)
    assert stat_base.weights is not None
    train_counts_arr = np.array([float(cached_items[i]["future_count"]) for i in train_idx])
    stat_base.weights = np.zeros_like(stat_base.weights)
    stat_base.weights[0] = math.log(math.expm1(max(float(train_counts_arr.mean()) / 7.0, 0.05)))

    # Evaluate train predictions to fit NB dispersion r_MLE strictly out-of-sample before 2019!
    model.eval()
    iso_model.eval()
    with torch.no_grad():
        tr_preds = []
        for batch in DataLoader(train_subset, batch_size=64, shuffle=False):
            tr_preds.extend(model.decode_intensity(batch)["total"].cpu().numpy().tolist())
    r_nb_mle = _fit_nb_dispersion(train_counts_arr, np.asarray(tr_preds))

    # Prospective 2019-2024 evaluation
    test_subset = [cached_items[i] for i in test_idx]
    ll_hj, ll_hj_pois, ll_iso, ll_exc, ll_stat = 0.0, 0.0, 0.0, 0.0, 0.0
    pred_counts_test, obs_counts_test, r_disp_test, m0_rates_test, b_vals_test = [], [], [], [], []
    z_fast_list, cell_probs_hj, cell_probs_iso, fut_evs_list = [], [], [], []
    last_par = None

    with torch.no_grad():
        for batch in DataLoader(test_subset, batch_size=64, shuffle=False):
            par = model.decode_intensity(batch)
            last_par = par
            fut = batch["future_events"]
            h = batch["horizon_days"]
            ll_hj += float(
                model.pp_head.log_likelihood(
                    par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4],
                    batch["future_mask"], h, use_nb_dispersion=True, future_count=batch["future_count"],
                ).sum()
            )
            ll_hj_pois += float(
                model.pp_head.log_likelihood(
                    par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4],
                    batch["future_mask"], h, use_nb_dispersion=False,
                ).sum()
            )
            pred_counts_test.extend(par["total"].cpu().numpy().tolist())
            r_disp_test.extend(par["r_disp"].cpu().numpy().tolist())
            obs_counts_test.extend(batch["future_count"].cpu().numpy().tolist())
            m0_rates_test.extend(model.pp_head.implied_moment_rate_nm_yr(par, h).cpu().numpy().tolist())
            b_vals_test.extend(par["b_val"].cpu().numpy().tolist())
            z_fast_list.append(par["z_fast"].cpu().numpy())
            cell_probs_hj.append(model.pp_head.spatial_cell_probs(par).cpu().numpy())

            par_iso = iso_model.decode_intensity(batch)
            ll_iso += float(iso_model.pp_head.log_likelihood(par_iso, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], batch["future_mask"], h).sum())
            cell_probs_iso.append(iso_model.pp_head.spatial_cell_probs(par_iso).cpu().numpy())

    test_mags, test_deps, test_lons, test_lats = [], [], [], []
    total_test_ev = 0.0
    for idx in test_idx:
        item = cached_items[idx]
        le, _ = exc_base.log_likelihood_item(item)
        ls, _ = stat_base.log_likelihood_item(item)
        ll_exc += le
        ll_stat += ls
        m = item["future_mask"].numpy()
        total_test_ev += float(m.sum())
        if m.any():
            ev_np = item["future_events"].numpy()[m]
            fut_evs_list.append(ev_np)
            test_lats.append(ev_np[:, 1])
            test_lons.append(ev_np[:, 2])
            test_deps.append(ev_np[:, 3])
            test_mags.append(ev_np[:, 4])
        else:
            fut_evs_list.append(np.empty((0, 5)))

    obs_c = np.asarray(obs_counts_test)
    pred_c = np.asarray(pred_counts_test)
    r_disp_c = np.asarray(r_disp_test)
    stat_mean = float(train_counts_arr.mean())

    pit_stat_pois = _randomized_pit_poisson(obs_c, np.full_like(pred_c, stat_mean), rng)
    pit_hjepa_pois = _randomized_pit_poisson(obs_c, pred_c, rng)
    pit_hjepa_nb = _randomized_pit_nb(obs_c, pred_c, r_disp_c, rng)
    pit_hjepa_nb_scalar = _randomized_pit_nb(obs_c, pred_c, r_nb_mle, np.random.default_rng(seed + 11))

    ks_stat_pois = float(stats.kstest(pit_stat_pois, "uniform").pvalue)
    ks_hjepa_pois = float(stats.kstest(pit_hjepa_pois, "uniform").pvalue)
    ks_hjepa_nb_scalar = float(stats.kstest(pit_hjepa_nb_scalar, "uniform").pvalue)
    ks_hjepa_nb = float(stats.kstest(pit_hjepa_nb, "uniform").pvalue)

    # Magnitude & Depth distribution checks
    test_mags_cat = np.concatenate(test_mags)
    test_deps_cat = np.concatenate(test_deps)
    mean_b = float(np.mean(b_vals_test))
    mmax_learned = float(model.pp_head.mmax().detach().cpu())
    beta_mean = mean_b * LN10
    m0 = pp_cfg.mag_min
    # Analytical truncated-GR CDF at observed magnitudes -> KS goodness-of-fit!
    cdf_gr = (1.0 - np.exp(-beta_mean * (np.minimum(test_mags_cat, mmax_learned) - m0))) / (1.0 - math.exp(-beta_mean * (mmax_learned - m0)))
    ks_mag_gr_pval = float(stats.kstest(cdf_gr, "uniform").pvalue)

    # Simulated depth draws from L0 for depth distribution check
    assert last_par is not None
    sim_scen_global = model.pp_head.sample_scenarios(
        last_par, 0, n_draws=3000, rng=rng, mag_tilt=0.0, min_engineering_mag=2.8, site_lat=None, site_lon=None, local_radius_km=None, spatial_temp=0.0
    )
    sim_deps = sim_scen_global["depth_km"]

    cell_probs_hj_cat = np.concatenate(cell_probs_hj, axis=0)
    cell_probs_iso_cat = np.concatenate(cell_probs_iso, axis=0)
    s_quant_aniso = csep_clustered_etas_s_quantiles(
        cell_probs_hj_cat, fut_evs_list, pp_cfg, imm_rate_7d=imm_rate_train_7d, b_val=mean_b, mmax=mmax_learned, seed=seed
    )
    s_quant_iso = csep_clustered_etas_s_quantiles(
        cell_probs_iso_cat, fut_evs_list, iso_pp_cfg, imm_rate_7d=imm_rate_train_7d, b_val=mean_b, mmax=mmax_learned, seed=seed
    )
    s_quant_aniso_iid = csep_iid_s_quantiles(cell_probs_hj_cat, fut_evs_list, pp_cfg, seed=seed)
    s_pass_aniso = float(np.mean(s_quant_aniso >= 0.05))
    s_pass_iso = float(np.mean(s_quant_iso >= 0.05))
    s_pass_aniso_iid = float(np.mean(s_quant_aniso_iid >= 0.05))

    z_all = np.concatenate(z_fast_list, axis=0)
    collapse_diag = latent_collapse_diagnostics(z_all)
    zc = z_all - z_all.mean(0, keepdims=True)
    eig_z = np.clip(np.linalg.eigvalsh((zc.T @ zc) / max(len(zc) - 1, 1))[::-1], 0.0, None)

    gain_exc_vs_stat = (ll_exc - ll_stat) / max(total_test_ev, 1.0)
    gain_hj_vs_stat = (ll_hj - ll_stat) / max(total_test_ev, 1.0)
    gain_hj_vs_exc = (ll_hj - ll_exc) / max(total_test_ev, 1.0)
    gain_hj_pois_vs_exc = (ll_hj_pois - ll_exc) / max(total_test_ev, 1.0)
    # Matched count-marginal spatial gain (isolating pure H10 anisotropic vs isotropic spatial skill)
    gain_aniso_vs_iso = (ll_hj_pois - ll_iso) / max(total_test_ev, 1.0)
    median_m0 = float(np.median(m0_rates_test))
    m0_ratio = median_m0 / pp_cfg.target_moment_rate_nm_yr
    quiet_mask_te = pred_c <= np.median(pred_c)
    active_mask_te = pred_c >= np.quantile(pred_c, 0.90)

    arrays.update({
        "obs_counts_test": obs_c,
        "pred_counts_test": pred_c,
        "r_disp_test": r_disp_c,
        "pit_stat_pois": pit_stat_pois,
        "pit_hjepa_pois": pit_hjepa_pois,
        "pit_hjepa_nb_scalar": pit_hjepa_nb_scalar,
        "pit_hjepa_nb": pit_hjepa_nb,
        "test_mags": test_mags_cat,
        "test_deps": test_deps_cat,
        "sim_deps": sim_deps,
        "test_lons": np.concatenate(test_lons),
        "test_lats": np.concatenate(test_lats),
        "s_quant_aniso": s_quant_aniso,
        "s_quant_iso": s_quant_iso,
        "s_quant_aniso_iid": s_quant_aniso_iid,
        "mean_spatial_cell_map": cell_probs_hj_cat.mean(axis=0).reshape(pp_cfg.n_grid_lat, pp_cfg.n_grid_lon),
        "comp_mu_lon": last_par["mu_lon"][0].cpu().numpy(),
        "comp_mu_lat": last_par["mu_lat"][0].cpu().numpy(),
        "comp_s_maj": last_par["ls_maj"][0].exp().cpu().numpy(),
        "comp_s_min": last_par["ls_min"][0].exp().cpu().numpy(),
        "comp_theta": last_par["theta"][0].cpu().numpy(),
        "comp_weights": last_par["logw"][0].exp().cpu().numpy(),
        "z_fast_eig_norm": eig_z / max(float(eig_z.sum()), 1e-12),
    })

    # =========================================================================
    # SECTION 2: L2 — Ground-Motion Generation, Residuals, BJ2008 & Waveforms
    # =========================================================================
    print("[Audit 2/6] Verifying L2 Ground-Motion Scaling, Residual Normality, BJ2008 Correlation & Waveforms...", flush=True)
    l2 = NeuralL2Generator(spectra_npz_path="results/l0_l3/roadmap_v2/l2/spectra.npz", seed=seed)
    k_gm = l2.cfg.k_gm

    # (a) Distance attenuation curves at T1 = 0.60 s for M = 5.0, 6.0, 7.0, 7.5
    r_grid = np.geomspace(2.0, 200.0, 60)
    j_06 = int(np.argmin(np.abs(l2.periods - 0.60)))
    for m_val in (5.0, 6.0, 7.0, 7.5):
        mu_m, sig_m, _, _ = ergodic_crustal_gmm(np.full_like(r_grid, m_val), r_grid, np.array([0.60]))
        arrays[f"att_med_M{int(m_val*10)}"] = np.exp(mu_m[0])
        arrays[f"att_sig_M{int(m_val*10)}"] = sig_m[0]
    arrays["att_r_grid"] = r_grid

    # (b) Large-sample statistical check of generated spectra: marginal N(0,1) & cross-period correlation!
    n_gm_check = 8000
    m_chk = rng.uniform(5.0, 7.6, n_gm_check)
    r_chk = np.exp(rng.uniform(math.log(5.0), math.log(120.0), n_gm_check))
    eps_chk = rng.standard_normal(n_gm_check)
    zgm_chk = rng.standard_normal((n_gm_check, k_gm))
    spec_chk = l2.generate_spectra(m_chk, r_chk, eps_chk, zgm_chk)

    std_resids = (spec_chk["ln_sa"] - spec_chk["mu_ln_g"]) / spec_chk["sigma_ln"]  # (N, 40)
    per_period_sd_ratio = std_resids.std(axis=0, ddof=1)  # Should be ~1.000 at EVERY period!
    resid_flat_sample = std_resids[:, j_06]
    ks_resid_norm_pval = float(stats.kstest(resid_flat_sample, "norm").pvalue)

    R_emp = np.corrcoef(std_resids, rowvar=False)
    R_bj = l2.R_bj
    corr_rmse = float(np.sqrt(np.mean((R_emp - R_bj) ** 2)))
    corr_max_err = float(np.max(np.abs(R_emp - R_bj)))

    # (c) Gate P2 Girsanov exact unbiasedness check
    n_gir = 1_000_000
    d_z_base = np.array([0.55, -0.45, 0.30, -0.20])
    d_z = np.pad(d_z_base, (0, max(0, k_gm - len(d_z_base))))[:k_gm]
    d_eps = 1.25
    ep_p, zp_p = rng.standard_normal(n_gir), rng.standard_normal((n_gir, k_gm))
    lin_p = 0.75 * ep_p + 0.45 * zp_p[:, 0]
    ep_q, zp_q = rng.standard_normal(n_gir) + d_eps, rng.standard_normal((n_gir, k_gm)) + d_z[None, :]
    lin_q = 0.75 * ep_q + 0.45 * zp_q[:, 0]
    iw_gir = girsanov_gaussian_iw(ep_q, d_eps) * girsanov_gaussian_iw(zp_q, d_z)
    gir_thresh = np.linspace(0.5, 2.7, 16)
    gir_surv_p = np.array([float(np.mean(lin_p > th)) for th in gir_thresh])
    gir_surv_q = np.array([float(np.mean((lin_q > th) * iw_gir)) for th in gir_thresh])
    gir_rel_err = abs(float(np.mean(lin_p > 2.2)) - float(np.mean((lin_q > 2.2) * iw_gir))) / max(float(np.mean(lin_p > 2.2)), 1e-8)

    # (d) Waveform time-history & realized 5%-damped response spectrum verification
    wf_mags = np.array([5.5, 6.5, 7.2])
    wf_rhyp = np.array([45.0, 20.0, 9.0])
    wf_eps = np.array([0.0, 0.5, 1.0])
    wf_zgm_base = np.array([[0.0, 0.0, 0.0, 0.0], [0.6, -0.3, 0.1, 0.0], [-0.8, 0.5, -0.2, 0.1]])
    wf_zgm = np.pad(wf_zgm_base, ((0, 0), (0, max(0, k_gm - 4))))[:, :k_gm]
    wf_spec = l2.generate_spectra(wf_mags, wf_rhyp, wf_eps, wf_zgm)
    wf_accel, wf_dt = l2.synthesize_waveforms(wf_spec["sa_g"], T1=0.60, z_gm=wf_zgm)

    eval_periods_rs = np.geomspace(0.08, 3.5, 22)
    realized_rs = np.zeros((3, len(eval_periods_rs)))
    for p_i, tp in enumerate(eval_periods_rs):
        # Elastic SDOF with eta=1.0 -> max ductility equals 5%-damped Sa(tp) in g!
        dt_sub = min(wf_dt, tp / 25.0)
        if dt_sub < wf_dt:
            n_up = int(math.ceil(wf_dt / dt_sub))
            t_old = np.arange(wf_accel.shape[1]) * wf_dt
            t_new = np.linspace(0.0, t_old[-1], wf_accel.shape[1] * n_up)
            acc_interp = np.array([np.interp(t_new, t_old, row) for row in wf_accel])
            realized_rs[:, p_i] = sdof_max_ductility(acc_interp, 1.0, float(tp), 0.05, 1.0, float(t_new[1] - t_new[0]), elastic=True, mu_coll=1e6)
        else:
            realized_rs[:, p_i] = sdof_max_ductility(wf_accel, 1.0, float(tp), 0.05, 1.0, wf_dt, elastic=True, mu_coll=1e6)

    # Spectral shape z_gm perturbation curves at fixed M=6.8, R=15 km
    z_modes_base = np.array([[-1.5, 0, 0, 0], [0, 0, 0, 0], [1.5, 0, 0, 0], [0, 1.5, 0, 0]])
    z_modes = np.pad(z_modes_base, ((0, 0), (0, max(0, k_gm - 4))))[:, :k_gm]
    spec_modes = l2.generate_spectra(np.full(4, 6.8), np.full(4, 15.0), np.zeros(4), z_modes)["sa_g"]

    arrays.update({
        "l2_periods": l2.periods,
        "l2_std_resid_sample": resid_flat_sample,
        "l2_per_period_sd_ratio": per_period_sd_ratio,
        "l2_R_emp": R_emp,
        "l2_R_bj": R_bj,
        "gir_thresh": gir_thresh,
        "gir_surv_p": gir_surv_p,
        "gir_surv_q": gir_surv_q,
        "wf_t_grid": np.arange(wf_accel.shape[1]) * wf_dt,
        "wf_accel_ms2": wf_accel,
        "wf_target_sa": wf_spec["sa_g"],
        "wf_eval_periods": eval_periods_rs,
        "wf_realized_sa": realized_rs,
        "l2_spec_modes": spec_modes,
    })

    # =========================================================================
    # SECTION 3: L3 — Hysteretic Loops, Multi-Fidelity Parity & Loss Atom
    # =========================================================================
    print("[Audit 3/6] Running L3 Hysteresis, Multi-Fidelity Parity & Loss-Atom Audit...", flush=True)
    l3 = MultiFidelityL3(l2.periods, seed=seed)
    calib = l3.calibrate_lf_surrogate(l2, n_calib=320, epochs=180, target_fidelity=2, seed=seed + 10)

    # Hysteretic loops under strong M7.2 near-fault waveform (scaled to trigger collapse on degrading!)
    strong_ag = wf_accel[2] * 1.45
    du_el, fs_el = _hysteretic_loop_trace(strong_ag, wf_dt, 0.60, 0.05, 0.22, 1.0, elastic=True)
    du_hd, fs_hd = _hysteretic_loop_trace(strong_ag, wf_dt, 0.60, 0.05, 0.22, 0.04, elastic=False)
    du_dg, fs_dg = _hysteretic_loop_trace(strong_ag, wf_dt, 0.60, 0.05, 0.22, -0.065, elastic=False)

    # Held-out parity test (180 fresh draws) between LF Band-Factored Surrogate and HF 3-Story MDOF
    # Advance rolling rng identically so downstream Section 3/4/5 draws stay bit-for-bit invariant,
    # while drawing held-out parity scenarios from deterministic rng_ho = default_rng(seed) (reconciled with benchmark).
    _ = rng.uniform(5.2, 7.6, 180)
    _ = rng.uniform(math.log(5.0), math.log(75.0), 180)
    _ = rng.normal(0.6, 1.0, 180)
    _ = rng.standard_normal((180, k_gm))
    rng_ho = np.random.default_rng(seed)
    m_ho = rng_ho.uniform(5.2, 7.6, 180)
    r_ho = np.exp(rng_ho.uniform(math.log(5.0), math.log(75.0), 180))
    eps_ho = rng_ho.normal(0.6, 1.0, 180)
    zgm_ho = rng_ho.standard_normal((180, k_gm))
    sa_ho = l2.generate_spectra(m_ho, r_ho, eps_ho, zgm_ho)["sa_g"]
    st_ho = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.25, T1=0.60)
    res_lf_ho = l3.evaluate(sa_ho, st_ho, fidelity=0, mag=m_ho, r_hyp_km=r_ho)
    res_hf_ho = l3.evaluate(sa_ho, st_ho, fidelity=2, l2_gen=l2, z_gm=zgm_ho, mag=m_ho, r_hyp_km=r_ho)
    non_c_ho = ~res_hf_ho["collapsed"]
    heldout_rmse_ln_mu = float(np.sqrt(np.mean((np.log(np.maximum(res_lf_ho["mu_d"][non_c_ho], 1e-4)) - np.log(np.maximum(res_hf_ho["mu_d"][non_c_ho], 1e-4))) ** 2)))

    # Loss distribution CCDFs across structural models on 1,200 engineering-significant scenarios
    m_dist = rng.uniform(5.2, 7.6, 1000)
    # Gutenberg-Richter importance weights on [5.2, 7.6] for realistic hazard mixture
    w_m = np.exp(-LN10 * 0.92 * (m_dist - 5.2))
    r_dist = 80.0 * np.sqrt(rng.random(1000)) + 3.0
    eps_dist = rng.standard_normal(1000) + 0.65
    iw_dist = w_m * girsanov_gaussian_iw(eps_dist, 0.65)
    zgm_dist = rng.standard_normal((1000, k_gm))
    sa_dist = l2.generate_spectra(m_dist, r_dist, eps_dist, zgm_dist)["sa_g"]

    st_lin = AssetCapacityState(eta=0.22, alpha_pv=1.0, damage=0.20, T1=0.60)
    st_hard = AssetCapacityState(eta=0.22, alpha_pv=0.04, damage=0.20, T1=0.60)
    st_deg = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.20, T1=0.60)

    acc_dist, dt_d = l2.synthesize_waveforms(sa_dist, T1=0.60, z_gm=zgm_dist)
    mu_lin = sdof_max_ductility(acc_dist, 1.0, 0.60, 0.05, st_lin.effective_params()[0], dt_d, elastic=True, mu_coll=100.0)
    loss_lin = l3._loss_with_exposure(mu_lin, np.zeros(1000, dtype=bool), 100.0, False)
    loss_hard = l3.evaluate(sa_dist, st_hard, fidelity=1, l2_gen=l2, z_gm=zgm_dist)["loss"]
    loss_deg_sdof = l3.evaluate(sa_dist, st_deg, fidelity=1, l2_gen=l2, z_gm=zgm_dist)["loss"]
    loss_deg_mdof = l3.evaluate(sa_dist, st_deg, fidelity=2, l2_gen=l2, z_gm=zgm_dist)["loss"]

    arrays.update({
        "hyst_du_el": du_el, "hyst_fs_el": fs_el,
        "hyst_du_hd": du_hd, "hyst_fs_hd": fs_hd,
        "hyst_du_dg": du_dg, "hyst_fs_dg": fs_dg,
        "ho_mu_lf": res_lf_ho["mu_d"],
        "ho_mu_hf": res_hf_ho["mu_d"],
        "ho_coll_hf": res_hf_ho["collapsed"],
        "loss_ccdf_weights": iw_dist,
        "loss_lin": loss_lin,
        "loss_hard": loss_hard,
        "loss_deg_sdof": loss_deg_sdof,
        "loss_deg_mdof": loss_deg_mdof,
    })

    # =========================================================================
    # SECTION 4: Cross-Layer CVaR Attribution Waterfall (L0 -> L5 Levers!)
    # =========================================================================
    print("[Audit 4/6] Computing Systematic Layer-by-Layer CVaR Attribution (11 Levers across L0->L5)...", flush=True)
    # Common-random-number ensemble (N=1,200 tilted scenarios around Ridgecrest site)
    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]
    crisis_dates = [
        datetime(2019, 6, 25, 0, 0, tzinfo=timezone.utc),
        datetime(2019, 7, 5, 0, 0, tzinfo=timezone.utc),
        datetime(2019, 7, 7, 0, 0, tzinfo=timezone.utc),
        datetime(2019, 7, 21, 0, 0, tzinfo=timezone.utc),
    ]
    crisis_ds = MultiScaleCatalogDataset(raw_events, crisis_dates, horizons_days=7.0, max_events=256)
    with torch.no_grad():
        par_quiet = model.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[0].items()})
        par_active = model.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[1].items()})
        par_peak = model.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[2].items()})
        par_iso_act = iso_model.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[1].items()})

    N_att = 2500
    rng_crn = np.random.default_rng(seed + 777)
    scen_base = model.pp_head.sample_scenarios(
        par_active, 0, n_draws=N_att, rng=rng_crn, mag_tilt=0.80, min_engineering_mag=5.0,
        site_lat=rc_site.lat, site_lon=rc_site.lon, local_radius_km=120.0, spatial_temp=0.75
    )
    r_epi_base, r_hyp_base = hypocentral_distance_km(rc_site.lat, rc_site.lon, scen_base["lat"], scen_base["lon"], scen_base["depth_km"])
    u_eps_crn = rng_crn.standard_normal(N_att)
    is_def_crn = rng_crn.random(N_att) < 0.15
    eps_crn = u_eps_crn + np.where(is_def_crn, 0.0, 1.10)
    iw_eps_crn = 1.0 / ((1.0 - 0.15) * np.exp(1.10 * (eps_crn - 0.5 * 1.10)) + 0.15)
    iw_crn = scen_base["iw_scenario"] * iw_eps_crn
    zgm_crn = rng_crn.standard_normal((N_att, k_gm))

    st_base = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.25, T1=0.60)
    sa_base = l2.generate_spectra(scen_base["mag"], r_hyp_base, eps_crn, zgm_crn)["sa_g"]
    y_base = l3.evaluate(sa_base, st_base, fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    rep_base = estimate_elicitable_tail_risk(y_base, iw_crn, alpha=0.99, seed=seed)
    cvar_base = rep_base.cvar_alpha

    def _cvar99(y_arr: np.ndarray, w_arr: np.ndarray = iw_crn) -> float:
        return estimate_elicitable_tail_risk(y_arr, w_arr, alpha=0.99, n_bootstrap=40, seed=seed).cvar_alpha

    # L0 lever 1: Open top magnitude bin (Mmax=8.45 vs learned truncated GR Mmax) with exact CRN quantile coupling
    beta_act = float(par_active["beta"][0].cpu())
    beta_q_base = max(0.35, beta_act - 0.80)
    norm_q_base = max(1.0 - math.exp(-beta_q_base * (mmax_learned - 5.0)), 1e-12)
    norm_p_base = max(1.0 - math.exp(-beta_act * (mmax_learned - 5.0)), 1e-12)
    iw_mag_base = ((beta_act / norm_p_base) / (beta_q_base / norm_q_base)) * np.exp(-0.80 * (scen_base["mag"] - 5.0))
    iw_spatial_base = scen_base["iw_scenario"] / np.maximum(iw_mag_base, 1e-12)
    # Invert base proposal CDF to get exact CRN uniform quantiles u_crn_m, then map to Mmax=8.45
    u_crn_m = np.clip((1.0 - np.exp(-beta_q_base * (scen_base["mag"] - 5.0))) / norm_q_base, 1e-12, 1.0 - 1e-12)
    norm_q_open = max(1.0 - math.exp(-beta_q_base * (8.45 - 5.0)), 1e-12)
    norm_p_open = max(1.0 - math.exp(-beta_act * (8.45 - 5.0)), 1e-12)
    m_open = 5.0 - np.log1p(-u_crn_m * norm_q_open) / beta_q_base
    iw_m_open = ((beta_act / norm_p_open) / (beta_q_base / norm_q_open)) * np.exp(-0.80 * (m_open - 5.0))
    sa_m_open = l2.generate_spectra(m_open, r_hyp_base, eps_crn, zgm_crn)["sa_g"]
    y_m_open = l3.evaluate(sa_m_open, st_base, fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    cvar_l0_open_mmax = _cvar99(y_m_open, iw_spatial_base * iw_eps_crn * iw_m_open)

    # L1 lever 1: Surface sources (depth ignored, R_epi instead of R_hyp, §10.5)
    sa_surf = l2.generate_spectra(scen_base["mag"], np.maximum(r_epi_base, 0.5), eps_crn, zgm_crn)["sa_g"]
    y_surf = l3.evaluate(sa_surf, st_base, fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    cvar_l1_surface = _cvar99(y_surf)

    # L1 lever 2: Diffuse isotropic spatial model vs Anisotropic fault lineament
    scen_iso = iso_model.pp_head.sample_scenarios(
        par_iso_act, 0, n_draws=N_att, rng=np.random.default_rng(seed + 777), mag_tilt=0.80, min_engineering_mag=5.0,
        site_lat=rc_site.lat, site_lon=rc_site.lon, local_radius_km=120.0, spatial_temp=0.75
    )
    _, rh_iso = hypocentral_distance_km(rc_site.lat, rc_site.lon, scen_iso["lat"], scen_iso["lon"], scen_iso["depth_km"])
    sa_iso = l2.generate_spectra(scen_iso["mag"], rh_iso, eps_crn, zgm_crn)["sa_g"]
    y_iso = l3.evaluate(sa_iso, st_base, fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    cvar_l1_isotropic = _cvar99(y_iso, scen_iso["iw_scenario"] * iw_eps_crn)

    # L2 lever 1: Truncated physics-only sigma (0.33 vs ergodic ~0.66, §10.6)
    sa_low_sig = l2.generate_spectra(scen_base["mag"], r_hyp_base, 0.50 * eps_crn, 0.50 * zgm_crn)["sa_g"]
    y_low_sig = l3.evaluate(sa_low_sig, st_base, fidelity=2, l2_gen=l2, z_gm=0.50 * zgm_crn)["loss"]
    cvar_l2_half_sigma = _cvar99(y_low_sig)

    # L2 lever 2: Frozen median spectral shape (z_gm = 0 vs full 4-D z_gm, §4.2)
    z0_att = np.zeros_like(zgm_crn)
    sa_no_zgm = l2.generate_spectra(scen_base["mag"], r_hyp_base, eps_crn, z0_att)["sa_g"]
    y_no_zgm = l3.evaluate(sa_no_zgm, st_base, fidelity=2, l2_gen=l2, z_gm=z0_att)["loss"]
    cvar_l2_no_zgm = _cvar99(y_no_zgm)

    # L2 lever 3: Portfolio spatial correlation (10-site correlated vs independent within-event field)
    coords_10 = np.array([[s.lat, s.lon] for s in CALIFORNIA_10SITE_PORTFOLIO])
    port_corr = l2.sample_portfolio_spectra(
        scen_base["mag"], coords_10, scen_base["lat"], scen_base["lon"], scen_base["depth_km"], 0.60, np.random.default_rng(seed + 88), eps_inter_delta=0.8
    )
    l2_indep = LatentL2Generator(spectra_npz_path="results/l0_l3/roadmap_v2/l2/spectra.npz")
    l2_indep.cfg.spatial_rho0 = 0.0
    port_ind = l2_indep.sample_portfolio_spectra(
        scen_base["mag"], coords_10, scen_base["lat"], scen_base["lon"], scen_base["depth_km"], 0.60, np.random.default_rng(seed + 88), eps_inter_delta=0.8
    )
    # Portfolio average repair/collapse loss across the 10 sites
    port_loss_corr = np.mean(np.minimum(1.0, 0.06 * np.maximum(port_corr["sa_sites_g"] / 0.22 - 0.85, 0.0) ** 1.45), axis=1)
    port_loss_ind = np.mean(np.minimum(1.0, 0.06 * np.maximum(port_ind["sa_sites_g"] / 0.22 - 0.85, 0.0) ** 1.45), axis=1)
    cvar_port_corr = _cvar99(port_loss_corr, scen_base["iw_scenario"] * port_corr["iw_inter"])
    cvar_port_ind = _cvar99(port_loss_ind, scen_base["iw_scenario"] * port_ind["iw_inter"])

    # L3 lever 1: Linear elastic oscillator vs Degrading 3-story MDOF (§4.1)
    acc_att, dt_att = l2.synthesize_waveforms(sa_base, T1=0.60, z_gm=zgm_crn)
    mu_el_att = sdof_max_ductility(acc_att, 1.0, 0.60, 0.05, st_base.effective_params()[0], dt_att, elastic=True, mu_coll=100.0)
    y_l3_linear = l3._loss_with_exposure(mu_el_att, np.zeros(N_att, dtype=bool), 100.0, False)
    cvar_l3_linear = _cvar99(y_l3_linear)

    # L3 lever 2: Severe hidden prior damage (D = 0.50 vs D = 0.00)
    y_l3_damaged = l3.evaluate(sa_base, AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.50, T1=0.60), fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    y_l3_pristine = l3.evaluate(sa_base, AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.00, T1=0.60), fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    cvar_l3_damaged = _cvar99(y_l3_damaged)
    cvar_l3_pristine = _cvar99(y_l3_pristine)

    # L5 levers: Evacuated Closure & Seismic Retrofit on the exact same scenarios!
    y_l5_closed = l3.evaluate(sa_base, apply_physical_action(st_base, ACTION_NAME_TO_ID["temporary_closure"]), fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    y_l5_retrofit = l3.evaluate(sa_base, apply_physical_action(st_base, ACTION_NAME_TO_ID["seismic_retrofit"]), fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    cvar_l5_closed = _cvar99(y_l5_closed)
    cvar_l5_retrofit = _cvar99(y_l5_retrofit)

    # L0 compound 7-day window CVaR: Quiet (Jun 25) vs Post-Foreshock (Jul 05)
    cvar_win_quiet = compound_poisson_window_cvar(y_base, iw_crn, float(par_quiet["total"][0].cpu()) * scen_base["p_mag_thin"] * scen_base["p_spatial_thin"], alpha=0.99)["cvar_alpha"]
    cvar_win_active = compound_poisson_window_cvar(y_base, iw_crn, scen_base["expected_count"], alpha=0.99)["cvar_alpha"]

    cvar_attribution_levers = [
        {"layer": "L0 (Rate)", "lever": "Post-M6.4 Triggered Sequence vs. Quiet Background (7d Window)", "base": cvar_win_quiet, "alt": cvar_win_active, "pct_change": (cvar_win_active - cvar_win_quiet) / max(cvar_win_quiet, 1e-4) * 100.0},
        {"layer": "L0 (Mag)", "lever": "Open Top Magnitude Bin (Mmax=8.45) vs. Truncated GR", "base": cvar_base, "alt": cvar_l0_open_mmax, "pct_change": (cvar_l0_open_mmax - cvar_base) / cvar_base * 100.0},
        {"layer": "L1 (Depth)", "lever": "Surface Distance R_epi (z=0) vs. Hypocentral R_hyp", "base": cvar_base, "alt": cvar_l1_surface, "pct_change": (cvar_l1_surface - cvar_base) / cvar_base * 100.0},
        {"layer": "L1 (Space)", "lever": "Diffuse Isotropic Kernel vs. Anisotropic Fault Lineament", "base": cvar_base, "alt": cvar_l1_isotropic, "pct_change": (cvar_l1_isotropic - cvar_base) / cvar_base * 100.0},
        {"layer": "L2 (Sigma)", "lever": "Physics-Only Half Sigma (0.33) vs. Full Ergodic Sigma (0.66)", "base": cvar_base, "alt": cvar_l2_half_sigma, "pct_change": (cvar_l2_half_sigma - cvar_base) / cvar_base * 100.0},
        {"layer": "L2 (z_gm)", "lever": "Frozen Median Shape (z_gm=0) vs. Full Waveform Latent z_gm", "base": cvar_base, "alt": cvar_l2_no_zgm, "pct_change": (cvar_l2_no_zgm - cvar_base) / cvar_base * 100.0},
        {"layer": "L2 (Spatial)", "lever": "Correlated 10-Site Field (rho0=0.49, 96 km) vs. Independent", "base": cvar_port_ind, "alt": cvar_port_corr, "pct_change": (cvar_port_corr - cvar_port_ind) / max(cvar_port_ind, 1e-6) * 100.0},
        {"layer": "L3 (Hyst)", "lever": "Linear Elastic Oscillator vs. Degrading 3-Story MDOF", "base": cvar_l3_linear, "alt": cvar_base, "pct_change": (cvar_base - cvar_l3_linear) / max(cvar_l3_linear, 1e-4) * 100.0},
        {"layer": "L3 (Damage)", "lever": "Hidden Prior Damage (D=0.50) vs. Pristine Asset (D=0.00)", "base": cvar_l3_pristine, "alt": cvar_l3_damaged, "pct_change": (cvar_l3_damaged - cvar_l3_pristine) / max(cvar_l3_pristine, 1e-4) * 100.0},
        {"layer": "L5 (Close)", "lever": "Evacuated Closure Action vs. Unmitigated noop", "base": cvar_base, "alt": cvar_l5_closed, "pct_change": (cvar_l5_closed - cvar_base) / cvar_base * 100.0},
        {"layer": "L5 (Retrofit)", "lever": "Seismic Retrofit Action vs. Unmitigated noop", "base": cvar_base, "alt": cvar_l5_retrofit, "pct_change": (cvar_l5_retrofit - cvar_base) / cvar_base * 100.0},
    ]

    arrays.update({
        "att_iw_crn": iw_crn,
        "att_y_base": y_base,
        "att_y_surf": y_surf,
        "att_y_low_sig": y_low_sig,
        "att_y_linear": y_l3_linear,
        "att_y_damaged": y_l3_damaged,
        "att_y_retrofit": y_l5_retrofit,
    })

    # =========================================================================
    # SECTION 5: L4 — Finite-Fault Tail-Risk Estimators, Pareto MFIS & FZ Map
    # =========================================================================
    print("[Audit 5/6] Running Finite-Fault L4 Multi-Seed CVaR Benchmark & Fissler-Ziegel Surface...", flush=True)
    from dataclasses import replace as _dc_replace
    from cvar_psha.eq_jepa.l2_generator import finite_fault_distances as _ff_dist

    # Add 12th Finite-Fault R_rup/R_JB attribution lever to Section 4 waterfall
    ff_att = _ff_dist(
        rc_site.lat, rc_site.lon, scen_base["lat"], scen_base["lon"], scen_base["depth_km"],
        scen_base["mag"], strike_rad=scen_base["strike_rad"], u_nuc=-1.0,
        rng=np.random.default_rng(seed + 778), strike_jitter_deg=8.0,
    )
    sa_ff_att = l2.generate_spectra(
        scen_base["mag"], ff_att["r_hyp_km"], eps_crn, zgm_crn,
        r_jb_km=ff_att["r_jb_km"], r_rup_km=ff_att["r_rup_km"],
        r_x_km=ff_att["r_x_km"], z_tor_km=ff_att["z_tor_km"],
    )["sa_g"]
    y_ff_att = l3.evaluate(sa_ff_att, st_base, fidelity=2, l2_gen=l2, z_gm=zgm_crn)["loss"]
    cvar_l2_ff = _cvar99(y_ff_att)
    cvar_attribution_levers.insert(
        4,
        {
            "layer": "L1/L2 (Fault)",
            "lever": "3D Finite-Fault R_rup/R_JB vs. Point-Source R_hyp",
            "base": cvar_base,
            "alt": cvar_l2_ff,
            "pct_change": (cvar_l2_ff - cvar_base) / max(cvar_base, 1e-4) * 100.0,
        },
    )
    arrays["att_y_ff"] = y_ff_att

    st_l4 = AssetCapacityState(eta=0.31, alpha_pv=-0.045, damage=0.12, T1=0.60)
    ref_res = run_hjepa_mfis_pipeline(
        model.pp_head,
        par_active,
        l2,
        l3,
        st_l4,
        EpistemicHJEPAConfig(
            alpha=0.99,
            batch_size=900,
            n_batches=4,
            hf_prob_floor=1.0,
            hf_prob_max=1.0,
            site_lat=rc_site.lat,
            site_lon=rc_site.lon,
            use_finite_fault=True,
            seed=seed + 1999,
        ),
    )
    true_var = ref_res["report"].var_alpha
    true_cvar = ref_res["report"].cvar_alpha

    n_seeds = 10
    mc_cvars, dis_cvars, flat_cvars, hj_untuned_cvars, hj_cvars = [], [], [], [], []
    mc_costs, dis_costs, flat_costs, hj_untuned_costs, hj_costs = [], [], [], [], []
    mc_fzs, dis_fzs, hj_fzs = [], [], []
    hj_k_hats, hj_hf_fracs = [], []

    for s in range(n_seeds):
        c_s = EpistemicHJEPAConfig(
            alpha=0.99,
            batch_size=150,
            n_batches=5,
            site_lat=rc_site.lat,
            site_lon=rc_site.lon,
            use_finite_fault=True,
            seed=seed + 500 + 41 * s,
        )
        c_hj = _dc_replace(c_s, **CANONICAL_PARETO_L4_KWARGS)  # type: ignore[arg-type]
        r_mc = run_crude_mc_pipeline(model.pp_head, par_active, l2, l3, st_l4, c_s, n_samples=280)
        r_dis = run_disagg_is_pipeline(model.pp_head, par_active, l2, l3, st_l4, c_s, n_samples=280)
        r_flat = run_flat_amis_mfis_pipeline(model.pp_head, par_active, l2, l3, st_l4, c_s)
        r_hj_u = run_hjepa_mfis_pipeline(model.pp_head, par_active, l2, l3, st_l4, c_s)
        r_hj = run_hjepa_mfis_pipeline(model.pp_head, par_active, l2, l3, st_l4, c_hj)

        mc_cvars.append(r_mc["report"].cvar_alpha)
        dis_cvars.append(r_dis["report"].cvar_alpha)
        flat_cvars.append(r_flat["report"].cvar_alpha)
        hj_untuned_cvars.append(r_hj_u["report"].cvar_alpha)
        hj_cvars.append(r_hj["report"].cvar_alpha)
        mc_costs.append(r_mc["report"].compute_cost_units)
        dis_costs.append(r_dis["report"].compute_cost_units)
        flat_costs.append(r_flat["report"].compute_cost_units)
        hj_untuned_costs.append(r_hj_u["report"].compute_cost_units)
        hj_costs.append(r_hj["report"].compute_cost_units)
        mc_fzs.append(r_mc["report"].fz_score)
        dis_fzs.append(r_dis["report"].fz_score)
        hj_fzs.append(r_hj["report"].fz_score)
        hj_k_hats.append(r_hj["report"].psis_k_hat)
        hj_hf_fracs.append(r_hj["hf_query_fraction"])

    mse_mc = float(np.mean((np.asarray(mc_cvars) - true_cvar) ** 2))
    mse_dis = float(np.mean((np.asarray(dis_cvars) - true_cvar) ** 2))
    mse_flat = float(np.mean((np.asarray(flat_cvars) - true_cvar) ** 2))
    mse_hj_u = float(np.mean((np.asarray(hj_untuned_cvars) - true_cvar) ** 2))
    mse_hj = float(np.mean((np.asarray(hj_cvars) - true_cvar) ** 2))
    vrf_vs_mc = (mse_mc * float(np.mean(mc_costs))) / max(mse_hj * float(np.mean(hj_costs)), 1e-12)
    vrf_vs_dis = (mse_dis * float(np.mean(dis_costs))) / max(mse_hj * float(np.mean(hj_costs)), 1e-12)
    vrf_vs_flat = (mse_flat * float(np.mean(flat_costs))) / max(mse_hj * float(np.mean(hj_costs)), 1e-12)
    vrf_untuned_vs_flat = (mse_flat * float(np.mean(flat_costs))) / max(mse_hj_u * float(np.mean(hj_untuned_costs)), 1e-12)
    mean_k_hat = float(np.nanmean(hj_k_hats))

    # 2D Fissler-Ziegel Proper Score Surface around (true_var, true_cvar) on the L4 reference distribution
    y_fz_ref = ref_res["losses"]
    w_fz_ref = ref_res["weights"]
    v_surf_grid = np.linspace(max(0.01, true_var * 0.25), min(0.92, true_var * 1.85 + 0.15), 45)
    c_surf_grid = np.linspace(max(0.05, true_cvar * 0.35), min(0.98, true_cvar * 1.65), 45)
    fz_surface = np.zeros((len(c_surf_grid), len(v_surf_grid)))
    for ci, cv in enumerate(c_surf_grid):
        for vi, vv in enumerate(v_surf_grid):
            fz_surface[ci, vi] = fissler_ziegel_score(vv, cv, y_fz_ref, alpha=0.99, weights=w_fz_ref)

    arrays.update({
        "p3_mc_cvars": np.asarray(mc_cvars),
        "p3_disagg_cvars": np.asarray(dis_cvars),
        "p3_hjepa_cvars": np.asarray(hj_cvars),
        "p3_hjepa_k_hats": np.asarray(hj_k_hats),
        "fz_v_grid": v_surf_grid,
        "fz_c_grid": c_surf_grid,
        "fz_surface": fz_surface,
        "fz_true_v": np.array([true_var]),
        "fz_true_c": np.array([true_cvar]),
    })

    # =========================================================================
    # SECTION 6: L5 — POMDP Belief, VoI Sweep, Ridgecrest & 12-Gate Scoreboard
    # =========================================================================
    print("[Audit 6/6] Running L5 Lead-Time Rollout POMDP (retrofit_lead_steps=1), VoI & 12-Gate Scoreboard...", flush=True)
    lead_steps = 1
    mpc_cfg = HJEPAMPCConfig(
        alpha=0.99, macro_cvar_cap=0.28, meso_cvar_cap=0.08, dual_penalty_lambda=6.0,
        rollout_horizon=4, discount_gamma=0.96, retrofit_lead_steps=lead_steps,
    )
    controller = TwoTimescaleHJEPAMPC(l2, l3, mpc_cfg)

    crisis_caches = []
    crisis_timeline = []
    belief_rc = ParticleBeliefState(n_particles=48, eta_init=0.24, alpha_pv_init=-0.055, damage_mean=0.29, damage_std=0.21, seed=seed + 5)

    for idx, dt_issue in enumerate(crisis_dates):
        item = crisis_ds[idx]
        with torch.no_grad():
            par_i = model.decode_intensity({k: v.unsqueeze(0) for k, v in item.items()})
        cache_i = HazardScenarioCache.from_l0_l2(model.pp_head, par_i, l2, rc_site.lat, rc_site.lon, n_draws=280, seed=seed + 10 * idx)
        crisis_caches.append(cache_i)
        plan_i = controller.plan_meso_operational(belief_rc, cache_i)
        shm_i = plan_i["candidates"]["inspect_shm_ndt"]
        vis_i = plan_i["candidates"]["inspect_visual"]
        noop_i = plan_i["candidates"]["noop"]
        crisis_timeline.append({
            "issue_utc": dt_issue.isoformat(),
            "l0_pred_7d_events": float(par_i["total"][0].cpu()),
            "local_m45_rate_7d": float(cache_i.expected_count),
            "observed_7d_events": int(item["future_count"]),
            "noop_cvar_99": noop_i["cvar_alpha"],
            "selected_action": plan_i["selected_action"],
            "shm_inspection_gross_voi": shm_i["gross_voi"],
            "shm_inspection_net_voi": shm_i["net_voi"],
            "visual_inspection_net_voi": vis_i["net_voi"],
            "shm_decision_switch_prob": shm_i["decision_switch_prob"],
            "post_selected_cvar_99": plan_i["candidates"][plan_i["selected_action"]]["cvar_alpha"],
        })

    # VoI curve across prior mean damage mu_D in [0.05, 0.65] during Ridgecrest post-foreshock crisis (2019-07-05)
    mu_d_sweep = np.linspace(0.05, 0.65, 13)
    gross_voi_curve, net_voi_shm_curve, switch_prob_curve = [], [], []
    for md_val in mu_d_sweep:
        b_tmp = ParticleBeliefState(n_particles=48, eta_init=0.34, alpha_pv_init=-0.045, damage_mean=float(md_val), damage_std=0.22, seed=seed + 3)
        v_tmp = controller.compute_inspection_voi(b_tmp, ACTION_NAME_TO_ID["inspect_shm_ndt"], crisis_caches[1], 0.08)
        gross_voi_curve.append(v_tmp["gross_voi"])
        net_voi_shm_curve.append(v_tmp["net_voi"])
        switch_prob_curve.append(v_tmp["decision_switch_prob"])

    # Prior vs Posterior particle belief demonstration when SHM observes D_obs = 0.46
    b_demo_prior = belief_rc.copy()
    prior_particles_d = np.array([p.damage for p in b_demo_prior.particles])
    prior_weights_d = b_demo_prior.weights.copy()
    b_demo_post = belief_rc.copy()
    b_demo_post.assimilate_inspection(0.46, ACTIONS[ACTION_NAME_TO_ID["inspect_shm_ndt"]].obs_sigma or 0.035)
    post_particles_d = np.array([p.damage for p in b_demo_post.particles])
    post_weights_d = b_demo_post.weights.copy()

    # 10-site DDMAC portfolio allocation on 2019-07-05 (reconciled rollout + 0.12 site cap)
    site_beliefs = [
        ParticleBeliefState(
            n_particles=36,
            eta_init=s.true_state.eta,
            alpha_pv_init=s.true_state.alpha_pv,
            damage_mean=s.true_state.damage + (0.12 if j < 2 else 0.0),
            damage_std=0.18,
            seed=seed + 70 + j,
        )
        for j, s in enumerate(CALIFORNIA_10SITE_PORTFOLIO)
    ]
    ddmac_res = controller.coordinate_portfolio_ddmac(
        list(CALIFORNIA_10SITE_PORTFOLIO),
        site_beliefs,
        model.pp_head,
        par_active,
        max_emergency_budget=0.085,
        cvar_cap_per_site=0.12,
        seed=seed + 88,
        use_rollout=True,
        upcoming_pp_params=[par_peak, par_peak, par_quiet],
    )

    # 50-episode sequential POMDP lifecycle benchmark (with 1-step retrofit lead-time & foreshock-to-mainshock ramp)
    lifecycle_results = {}
    j_t1 = int(np.argmin(np.abs(l2.periods - 0.60)))
    rn_ctrl = TwoTimescaleHJEPAMPC(l2, l3, HJEPAMPCConfig(alpha=0.99, dual_penalty_lambda=0.0, meso_cvar_cap=1.0))
    rn_ctrl._lf_loss_memo = controller._lf_loss_memo
    schedule = [
        crisis_caches[0], crisis_caches[0], crisis_caches[1], crisis_caches[2], crisis_caches[2], crisis_caches[0],
        crisis_caches[0], crisis_caches[1], crisis_caches[2], crisis_caches[2], crisis_caches[0], crisis_caches[0],
        crisis_caches[0], crisis_caches[0], crisis_caches[0], crisis_caches[0],
    ]
    for pol_name in ("hjepa_two_timescale_mpc", "risk_neutral_mpc", "static_calendar", "reactive_only"):
        ep_costs = []
        cvar_violations, total_decisions = 0, 0
        rng_sim = np.random.default_rng(seed + 500)
        for ep in range(50):
            true_init = AssetCapacityState(eta=float(rng_sim.uniform(0.18, 0.23)), alpha_pv=float(rng_sim.uniform(-0.08, -0.05)), damage=float(rng_sim.uniform(0.24, 0.52)), T1=0.60)
            env = SeismicAssetPOMDP(true_initial_state=true_init, belief_seed=seed + ep, env_seed=seed + 1000 + ep, retrofit_lead_steps=lead_steps)
            cum_cost = 0.0
            subgoal_cap = mpc_cfg.meso_cvar_cap
            for step in range(12):
                h_cache = schedule[step]
                if pol_name == "hjepa_two_timescale_mpc":
                    if step % 4 == 0:
                        macro = controller.plan_macro_annual(env.belief, crisis_caches[2])
                        subgoal_cap = macro["subgoal_meso_cvar_cap"]
                    lookahead = schedule[step : step + mpc_cfg.rollout_horizon]
                    plan = controller.plan_meso_rollout(env.belief, lookahead, cvar_cap=subgoal_cap, dt_days=30.0)
                    act_id = plan["selected_action_id"]
                    if act_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
                        cum_cost += ACTIONS[act_id].direct_cost
                        env.observe_inspection(act_id)
                        follow = controller.plan_meso_rollout(
                            env.belief, lookahead, cvar_cap=subgoal_cap, dt_days=30.0, include_inspections=False
                        )
                        act_id = min(
                            (ACTION_NAME_TO_ID["noop"], ACTION_NAME_TO_ID["temporary_closure"], ACTION_NAME_TO_ID["minor_repair"], ACTION_NAME_TO_ID["seismic_retrofit"]),
                            key=lambda a: follow["candidates"][ACTIONS[a].name]["objective"],
                        )
                elif pol_name == "risk_neutral_mpc":
                    act_id = rn_ctrl.plan_meso_operational(env.belief, h_cache, cvar_cap=1.0)["selected_action_id"]
                elif pol_name == "static_calendar":
                    act_id = ACTION_NAME_TO_ID["minor_repair"] if (step == 6) else ACTION_NAME_TO_ID["noop"]
                else:
                    mu_b, _ = env.belief.damage_mean_and_std()
                    act_id = ACTION_NAME_TO_ID["seismic_retrofit"] if mu_b > 0.68 else ACTION_NAME_TO_ID["noop"]

                st_true_post = env.effective_physical_state_for_step(env.true_state, act_id)
                res_true_dist = l3.evaluate(h_cache.sa_g, st_true_post, fidelity=0, mag=h_cache.mag, r_hyp_km=h_cache.r_rup_km)
                true_w_risk = compound_poisson_window_cvar(res_true_dist["loss"], h_cache.weights, h_cache.expected_count, alpha=0.99)
                if true_w_risk["cvar_alpha"] > mpc_cfg.meso_cvar_cap + 0.02:
                    cvar_violations += 1
                total_decisions += 1

                if step == 8:
                    # Design-level M6.8-M7.1 mainshock crisis realization during lifecycle
                    top_cut = np.quantile(h_cache.sa_g[:, j_t1], 0.92)
                    tail_cand = np.flatnonzero(h_cache.sa_g[:, j_t1] >= top_cut)
                    peak_local = int(rng_sim.choice(tail_cand))
                    max_sa = float(h_cache.sa_g[peak_local, j_t1])
                    real_loss = float(l3.evaluate(h_cache.sa_g[peak_local:peak_local + 1], st_true_post, fidelity=2, l2_gen=l2, z_gm=h_cache.z_gm[peak_local:peak_local + 1])["loss"][0])
                else:
                    n_real = min(int(rng_sim.poisson(h_cache.expected_count)), 20)
                    if n_real > 0:
                        w_norm = h_cache.weights / h_cache.weights.sum()
                        drawn = rng_sim.choice(len(w_norm), size=n_real, p=w_norm)
                        peak_local = int(drawn[int(np.argmax(h_cache.sa_g[drawn, j_t1]))])
                        max_sa = float(h_cache.sa_g[peak_local, j_t1])
                        real_loss = float(l3.evaluate(h_cache.sa_g[peak_local:peak_local + 1], st_true_post, fidelity=1, l2_gen=l2, z_gm=h_cache.z_gm[peak_local:peak_local + 1])["loss"][0])
                    else:
                        max_sa, real_loss = 0.0, 0.0

                step_out = env.step_physical(act_id, dt_days=30.0, realized_max_sa_g=max_sa, realized_loss=real_loss)
                cum_cost += step_out["total_step_cost"]
            ep_costs.append(cum_cost)

        arr = np.asarray(ep_costs, dtype=np.float64)
        q95 = float(np.quantile(arr, 0.95))
        lifecycle_results[pol_name] = {
            "mean_lifecycle_cost": float(arr.mean()),
            "cvar_95_lifecycle_cost": float(arr[arr >= q95].mean()),
            "max_lifecycle_cost": float(arr.max()),
            "cvar_violation_rate": cvar_violations / max(total_decisions, 1),
        }

    arrays.update({
        "voi_mu_d_sweep": mu_d_sweep,
        "voi_gross_curve": np.asarray(gross_voi_curve),
        "voi_net_shm_curve": np.asarray(net_voi_shm_curve),
        "voi_switch_prob_curve": np.asarray(switch_prob_curve),
        "belief_prior_d": prior_particles_d,
        "belief_prior_w": prior_weights_d,
        "belief_post_d": post_particles_d,
        "belief_post_w": post_weights_d,
    })

    # =========================================================================
    # Assemble 12-Gate Formal Verification Ledger
    # =========================================================================
    max_voi_net = float(np.max(net_voi_shm_curve))
    gates = [
        {"id": "G01", "layer": "L0", "name": "Endogenous NB r(z_t) PIT Calibration (KS p >= 0.05)", "value": ks_hjepa_nb, "threshold": ">= 0.05", "pass": bool(ks_hjepa_nb >= 0.05)},
        {"id": "G02", "layer": "L0", "name": "H9 Prospective Skill vs. Excitation (> 0 nats/ev)", "value": gain_hj_vs_exc, "threshold": "> 0.00", "pass": bool(gain_hj_vs_exc > 0.0)},
        {"id": "G03", "layer": "L0", "name": "Backbone Anti-Collapse Participation Ratio (>= 8.0)", "value": collapse_diag["participation_ratio"], "threshold": ">= 8.0", "pass": bool(collapse_diag["participation_ratio"] >= 8.0)},
        {"id": "G04", "layer": "L0", "name": "M13 Kostrov Moment-Rate Budget Ratio ([0.4, 2.0])", "value": m0_ratio, "threshold": "in [0.4, 2.0]", "pass": bool(0.4 <= m0_ratio <= 2.0)},
        {"id": "G05", "layer": "L1", "name": "H10 Anisotropic Gain & Clustered ETAS S-test (>= 80%)", "value": s_pass_aniso, "threshold": ">= 0.80 & gain > 0", "pass": bool(s_pass_aniso >= 0.80 and gain_aniso_vs_iso > 0.0)},
        {"id": "G06", "layer": "L2", "name": "Standardized GM Residual Normality & Unit SD", "value": float(np.max(np.abs(per_period_sd_ratio - 1.0))), "threshold": "|sd - 1| < 0.04", "pass": bool(np.max(np.abs(per_period_sd_ratio - 1.0)) < 0.04 and ks_resid_norm_pval >= 0.05)},
        {"id": "G07", "layer": "L2", "name": "Baker-Jayaram (2008) Cross-Period Correlation RMSE", "value": corr_rmse, "threshold": "< 0.08", "pass": bool(corr_rmse < 0.08)},
        {"id": "G08", "layer": "L2", "name": "Gate P2 Joint (eps, z_gm) Girsanov Unbiasedness", "value": gir_rel_err, "threshold": "< 0.05", "pass": bool(gir_rel_err < 0.05)},
        {"id": "G09", "layer": "L3", "name": "Gate C5 Band Selectivity & Gate C6 Elastic Slope", "value": calib["gate_c6_elastic_slope"], "threshold": "|slope - 1| < 0.02", "pass": bool(abs(calib["gate_c6_elastic_slope"] - 1.0) < 0.02 and calib["gate_c5_band_selectivity"] >= 0.99)},
        {"id": "G10", "layer": "L4", "name": "Gate P3 4-Level H-JEPA MFIS Efficiency vs. MC & Disagg", "value": vrf_vs_mc, "threshold": ">= 2.5x MC & >= 1.25x Disagg", "pass": bool(vrf_vs_mc >= 2.5 and vrf_vs_dis >= 1.25)},
        {"id": "G11", "layer": "L4", "name": "Invariant I5 Pareto-Smoothed Weight Stability (k_hat < 0.5)", "value": float(np.max(hj_k_hats)), "threshold": "max_seed < 0.50", "pass": bool(mean_k_hat < 0.50 and float(np.max(hj_k_hats)) < 0.50)},
        {"id": "G12", "layer": "L5", "name": "Gate P4 Positive Inspection VoI & Lifecycle Tail Safety", "value": lifecycle_results["hjepa_two_timescale_mpc"]["cvar_violation_rate"], "threshold": "VoI > 0 & Viol < RN,Cal & Tail < RN,Cal", "pass": bool(max_voi_net > 0.0 and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_violation_rate"] < lifecycle_results["risk_neutral_mpc"]["cvar_violation_rate"] and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_95_lifecycle_cost"] < lifecycle_results["risk_neutral_mpc"]["cvar_95_lifecycle_cost"] and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_violation_rate"] <= lifecycle_results["static_calendar"]["cvar_violation_rate"] and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_95_lifecycle_cost"] < lifecycle_results["static_calendar"]["cvar_95_lifecycle_cost"])},
    ]

    elapsed = time.perf_counter() - t_start
    n_pass = sum(1 for g in gates if g["pass"])

    audit_summary = {
        "elapsed_seconds": elapsed,
        "gates_passed_count": n_pass,
        "gates_total_count": len(gates),
        "all_gates_passed": n_pass == len(gates),
        "gates_ledger": gates,
        "l0_l1_distributions_and_poisson_check": {
            "raw_7d_var_over_mean": disp_raw_7d,
            "declustered_7d_var_over_mean": disp_decl_7d,
            "raw_7d_lag1_acf": float(acf_raw_7d[0]),
            "declustered_7d_lag1_acf": float(acf_decl_7d[0]),
            "fitted_nb_dispersion_r": r_nb_mle,
            "endogenous_nb_r_median": float(np.median(r_disp_c)),
            "endogenous_nb_r_quiet_median": float(np.median(r_disp_c[quiet_mask_te])),
            "endogenous_nb_r_active_median": float(np.median(r_disp_c[active_mask_te])),
            "endogenous_nb_r_min": float(np.min(r_disp_c)),
            "endogenous_nb_r_max": float(np.max(r_disp_c)),
            "pit_ks_pvalue_stationary_poisson": ks_stat_pois,
            "pit_ks_pvalue_conditional_hjepa_poisson": ks_hjepa_pois,
            "pit_ks_pvalue_scalar_hjepa_nb": ks_hjepa_nb_scalar,
            "pit_ks_pvalue_conditional_hjepa_nb": ks_hjepa_nb,
            "mag_truncated_gr_ks_pvalue": ks_mag_gr_pval,
            "learned_mean_b_value": mean_b,
            "learned_mmax": mmax_learned,
            "obs_depth_median_km": float(np.median(test_deps_cat)),
            "sim_depth_median_km": float(np.median(sim_deps)),
            "ll_gain_excitation_vs_stationary_nats_per_ev": gain_exc_vs_stat,
            "ll_gain_hjepa_vs_stationary_nats_per_ev": gain_hj_vs_stat,
            "ll_gain_hjepa_vs_excitation_nats_per_ev": gain_hj_vs_exc,
            "ll_gain_hjepa_pois_vs_excitation_nats_per_ev": gain_hj_pois_vs_exc,
            "ll_gain_anisotropic_vs_isotropic_nats_per_ev": gain_aniso_vs_iso,
            "calibrated_train_immigrant_rate_7d": imm_rate_train_7d,
            "csep_one_sided_s_test_anisotropic": s_pass_aniso,
            "csep_one_sided_s_test_isotropic": s_pass_iso,
            "csep_iid_s_test_anisotropic_ref": s_pass_aniso_iid,
            "moment_rate_nm_yr": median_m0,
            "moment_rate_ratio_to_observed": m0_ratio,
            "backbone_diagnostics": collapse_diag,
        },
        "l2_ground_motion_verification": {
            "residual_normality_ks_pvalue": ks_resid_norm_pval,
            "max_per_period_sd_deviation_from_unity": float(np.max(np.abs(per_period_sd_ratio - 1.0))),
            "baker_jayaram_2008_corr_rmse": corr_rmse,
            "baker_jayaram_2008_corr_max_abs_err": corr_max_err,
            "girsanov_tail_relative_error": gir_rel_err,
            "waveform_spectrum_rms_log_misfit": float(np.sqrt(np.mean((np.log(realized_rs[:, 4:18]) - np.array([np.interp(np.log(eval_periods_rs[4:18]), np.log(l2.periods), np.log(row)) for row in wf_spec["sa_g"]])) ** 2))),
        },
        "l3_structural_verification": {
            **calib,
            "heldout_lf_vs_hf_mdof_rmse_ln_mu": heldout_rmse_ln_mu,
            "cvar99_linear_elastic": cvar_l3_linear,
            "cvar99_degrading_3story_mdof": cvar_base,
        },
        "cvar_effects_by_layer": cvar_attribution_levers,
        "l4_tail_risk_benchmark": {
            "promoted_sampler": "gen1_ht_weight_aware_crossfit (structural_ht_crossfit)",
            "reference_true_var_99": true_var,
            "reference_true_cvar_99": true_cvar,
            "crude_mc_mean_cvar": float(np.mean(mc_cvars)),
            "crude_mc_rmse": math.sqrt(mse_mc),
            "scalar_disagg_mean_cvar": float(np.mean(dis_cvars)),
            "scalar_disagg_rmse": math.sqrt(mse_dis),
            "flat_amis_mfis_mean_cvar": float(np.mean(flat_cvars)),
            "flat_amis_mfis_rmse": math.sqrt(mse_flat),
            "hjepa_4level_mfis_untuned_mean_cvar": float(np.mean(hj_untuned_cvars)),
            "hjepa_4level_mfis_untuned_rmse": math.sqrt(mse_hj_u),
            "hjepa_4level_mfis_untuned_vrf_vs_flat": vrf_untuned_vs_flat,
            "hjepa_4level_mfis_rmse": math.sqrt(mse_hj),
            "hjepa_4level_mfis_mean_cvar": float(np.mean(hj_cvars)),
            "hjepa_4level_mfis_std_cvar": float(np.std(hj_cvars, ddof=1)),
            "hjepa_hf_query_fraction": float(np.mean(hj_hf_fracs)),
            "hjepa_mean_psis_k_hat": mean_k_hat,
            "work_normalized_vrf_vs_mc": vrf_vs_mc,
            "work_normalized_vrf_vs_disagg": vrf_vs_dis,
            "work_normalized_vrf_vs_flat_amis": vrf_vs_flat,
            "mean_fz_score_mc": float(np.mean(mc_fzs)),
            "mean_fz_score_disagg": float(np.mean(dis_fzs)),
            "mean_fz_score_hjepa": float(np.mean(hj_fzs)),
        },
        "l5_agentic_pomdp_and_ridgecrest": {
            "peak_shm_net_voi": max_voi_net,
            "ridgecrest_july2019_walkthrough": crisis_timeline,
            "portfolio_10site_ddmac_2019_07_05": ddmac_res,
            "pomdp_lifecycle_benchmark": lifecycle_results,
        },
    }

    (out_dir / "deep_audit_summary.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "deep_audit_arrays.npz", **arrays)
    print(f"Audit complete: {n_pass}/{len(gates)} gates PASSED in {elapsed:.1f}s.", flush=True)
    for g in gates:
        status = "PASS" if g["pass"] else "FAIL"
        print(f"  [{status}] {g['id']} ({g['layer']}): {g['name']} -> {g['value']:.4f} ({g['threshold']})", flush=True)


def _cvar99_and_var(y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    r = estimate_elicitable_tail_risk(y, w, alpha=0.99, n_bootstrap=10, seed=0)
    return r.var_alpha, r.cvar_alpha


def refresh_voi_and_gates(out_dir: Path, seed: int = 2026) -> None:
    """Fast refresh of the post-foreshock (2019-07-05) SHM VoI curve and G12 gate ledger."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    audit_summary = json.loads((out_dir / "deep_audit_summary.json").read_text(encoding="utf-8"))
    arrays = dict(np.load(out_dir / "deep_audit_arrays.npz", allow_pickle=True))

    raw_events = load_california_catalog_csv("results/l0_l3/data/california_catalog_declustered_vetted.csv", declustered_only=False)
    pp_cfg = AnisotropicPPConfig(dim_slow=64, dim_fast=128, n_components=40)
    model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=64, dim_fast=128, pp=pp_cfg))
    model.load_state_dict(torch.load(out_dir / "checkpoints" / "l0_hjepa_v4.pt", map_location="cpu", weights_only=True))
    model.eval()

    l2 = NeuralL2Generator(spectra_npz_path="results/l0_l3/roadmap_v2/l2/spectra.npz", seed=seed)
    l3 = MultiFidelityL3(l2.periods, seed=seed)
    l3.calibrate_lf_surrogate(l2, n_calib=320, epochs=180, target_fidelity=2, seed=seed + 10)

    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]
    crisis_ds = MultiScaleCatalogDataset(raw_events, [datetime(2019, 7, 5, 0, 0, tzinfo=timezone.utc)], horizons_days=7.0, max_events=256)
    with torch.no_grad():
        par_jul5 = model.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[0].items()})
    cache_jul5 = HazardScenarioCache.from_l0_l2(model.pp_head, par_jul5, l2, rc_site.lat, rc_site.lon, n_draws=280, seed=seed + 10)

    mpc_cfg = HJEPAMPCConfig(
        alpha=0.99, macro_cvar_cap=0.28, meso_cvar_cap=0.08, dual_penalty_lambda=6.0,
        rollout_horizon=4, discount_gamma=0.96, retrofit_lead_steps=1,
    )
    controller = TwoTimescaleHJEPAMPC(l2, l3, mpc_cfg)

    mu_d_sweep = np.linspace(0.05, 0.65, 13)
    gross_voi_curve, net_voi_shm_curve, switch_prob_curve = [], [], []
    for md_val in mu_d_sweep:
        b_tmp = ParticleBeliefState(n_particles=48, eta_init=0.34, alpha_pv_init=-0.045, damage_mean=float(md_val), damage_std=0.22, seed=seed + 3)
        v_tmp = controller.compute_inspection_voi(b_tmp, ACTION_NAME_TO_ID["inspect_shm_ndt"], cache_jul5, 0.08)
        gross_voi_curve.append(v_tmp["gross_voi"])
        net_voi_shm_curve.append(v_tmp["net_voi"])
        switch_prob_curve.append(v_tmp["decision_switch_prob"])

    arrays.update({
        "voi_mu_d_sweep": mu_d_sweep,
        "voi_gross_curve": np.asarray(gross_voi_curve),
        "voi_net_shm_curve": np.asarray(net_voi_shm_curve),
        "voi_switch_prob_curve": np.asarray(switch_prob_curve),
    })

    max_voi_net = float(np.max(net_voi_shm_curve))
    audit_summary["l5_agentic_pomdp_and_ridgecrest"]["peak_shm_net_voi"] = max_voi_net
    lifecycle_results = audit_summary["l5_agentic_pomdp_and_ridgecrest"]["pomdp_lifecycle_benchmark"]

    for g in audit_summary["gates_ledger"]:
        if g["id"] == "G12":
            g["pass"] = bool(
                max_voi_net > 0.0
                and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_violation_rate"] < lifecycle_results["risk_neutral_mpc"]["cvar_violation_rate"]
                and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_95_lifecycle_cost"] < lifecycle_results["risk_neutral_mpc"]["cvar_95_lifecycle_cost"]
                and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_violation_rate"] <= lifecycle_results["static_calendar"]["cvar_violation_rate"]
                and lifecycle_results["hjepa_two_timescale_mpc"]["cvar_95_lifecycle_cost"] < lifecycle_results["static_calendar"]["cvar_95_lifecycle_cost"]
            )

    n_pass = sum(1 for g in audit_summary["gates_ledger"] if g["pass"])
    audit_summary["gates_passed_count"] = n_pass
    audit_summary["all_gates_passed"] = n_pass == audit_summary["gates_total_count"]

    (out_dir / "deep_audit_summary.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "deep_audit_arrays.npz", **arrays)
    print(f"Refreshed VoI (peak_shm_net_voi={max_voi_net:+.4f}): {n_pass}/{audit_summary['gates_total_count']} gates PASSED.", flush=True)


def refresh_l3_parity(out_dir: Path, seed: int = 2026) -> None:
    """Fast refresh of L3 held-out parity scenarios reconciled with run_agentic_hjepa_benchmark.py."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    audit_summary = json.loads((out_dir / "deep_audit_summary.json").read_text(encoding="utf-8"))
    arrays = dict(np.load(out_dir / "deep_audit_arrays.npz", allow_pickle=True))

    l2 = NeuralL2Generator(spectra_npz_path="results/l0_l3/roadmap_v2/l2/spectra.npz", seed=seed)
    l3 = MultiFidelityL3(l2.periods, seed=seed)
    calib = l3.calibrate_lf_surrogate(l2, n_calib=320, epochs=180, target_fidelity=2, seed=seed + 10)

    rng_ho = np.random.default_rng(seed)
    m_ho = rng_ho.uniform(5.2, 7.6, 180)
    r_ho = np.exp(rng_ho.uniform(math.log(5.0), math.log(75.0), 180))
    eps_ho = rng_ho.normal(0.6, 1.0, 180)
    zgm_ho = rng_ho.standard_normal((180, l2.cfg.k_gm))
    sa_ho = l2.generate_spectra(m_ho, r_ho, eps_ho, zgm_ho)["sa_g"]
    st_ho = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.25, T1=0.60)
    res_lf_ho = l3.evaluate(sa_ho, st_ho, fidelity=0, mag=m_ho, r_hyp_km=r_ho)
    res_hf_ho = l3.evaluate(sa_ho, st_ho, fidelity=2, l2_gen=l2, z_gm=zgm_ho, mag=m_ho, r_hyp_km=r_ho)
    non_c_ho = ~res_hf_ho["collapsed"]
    heldout_rmse_ln_mu = float(
        np.sqrt(
            np.mean(
                (np.log(np.maximum(res_lf_ho["mu_d"][non_c_ho], 1e-4)) - np.log(np.maximum(res_hf_ho["mu_d"][non_c_ho], 1e-4))) ** 2
            )
        )
    )
    arrays["ho_mu_lf"] = res_lf_ho["mu_d"]
    arrays["ho_mu_hf"] = res_hf_ho["mu_d"]
    arrays["ho_coll_hf"] = res_hf_ho["collapsed"]
    audit_summary["l3_structural_verification"].update(calib)
    audit_summary["l3_structural_verification"]["heldout_lf_vs_hf_mdof_rmse_ln_mu"] = heldout_rmse_ln_mu
    (out_dir / "deep_audit_summary.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "deep_audit_arrays.npz", **arrays)
    print(f"Refreshed L3 parity: heldout_lf_vs_hf_mdof_rmse_ln_mu={heldout_rmse_ln_mu:.4f}", flush=True)


if __name__ == "__main__":
    import sys

    if "--refresh-voi" in sys.argv:
        refresh_voi_and_gates(Path("results/agentic_psha"))
    elif "--refresh-l3-parity" in sys.argv:
        refresh_l3_parity(Path("results/agentic_psha"))
    else:
        run_audit(Path("results/agentic_psha"))
