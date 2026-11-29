"""Phase 5: End-to-End Agentic H-JEPA PSHA Verification, Plots & Ridgecrest Benchmark.

Executes and gates all five phases of the Factorized Stochastic H-JEPA plan on
real California data (19,152 undeclustered ComCat M2.8+ events + 94-record
strong-motion spectral bank), saving ``summary.json``, ``plot_payload.npz``,
``SUMMARY.md``, and four multi-panel verification PNG figures in ``results/agentic_psha/``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_agentic_plots_and_report import generate_all_plots_and_markdown

from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    CALIFORNIA_10SITE_PORTFOLIO,
    ParticleBeliefState,
    SeismicAssetPOMDP,
    apply_physical_action,
)
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator, NeuralL2Generator, girsanov_gaussian_iw
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    ParametricExcitationBaseline,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    csep_clustered_etas_s_quantiles,
    latent_collapse_diagnostics,
    load_california_catalog_csv,
)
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


def _rolling_dates(start_yr: int, end_yr: int, stride_days: float) -> list[datetime]:
    t = datetime(start_yr, 1, 1, tzinfo=timezone.utc)
    t_end = datetime(end_yr, 11, 20, tzinfo=timezone.utc)
    out = []
    while t <= t_end:
        out.append(t)
        t = t + timedelta(days=stride_days)
    return out


def _spatial_s_test_pass_rate(
    expected_cell_probs: np.ndarray,
    future_events_list: list[np.ndarray],
    cfg: AnisotropicPPConfig,
    imm_rate_7d: float = 4.10,
    n_sim: int = 200,
    seed: int = 0,
) -> float:
    """Clustered Hawkes/ETAS simulate-and-rank spatial S-test pass rate across test windows."""
    valid_idx = [i for i, evs in enumerate(future_events_list) if len(evs) >= 2]
    if not valid_idx:
        return 1.0
    sub_probs = expected_cell_probs[valid_idx]
    sub_evs = [future_events_list[i] for i in valid_idx]
    qs = csep_clustered_etas_s_quantiles(
        sub_probs, sub_evs, cfg, imm_rate_7d=imm_rate_7d, n_sim=n_sim, seed=seed
    )
    return float(np.mean(qs >= 0.05))


def _warmstart_anisotropic_components(
    model: TwoScaleHJEPA,
    cached_items: list[dict],
    train_indices: list[int],
    seed: int = 0,
    force_isotropic: bool = False,
) -> None:
    """Fit K rotated fault clusters on training catalog coordinates via K-means + local PCA."""
    rng = np.random.default_rng(seed)
    pts = []
    deps = []
    for idx in train_indices:
        item = cached_items[idx]
        m = item["future_mask"].numpy()
        if m.any():
            ev = item["future_events"].numpy()[m]
            pts.append(np.column_stack([ev[:, 2], ev[:, 1]]))  # (lon, lat)
            deps.append(ev[:, 3])
    if not pts:
        return
    XY = np.concatenate(pts, axis=0)
    Z = np.concatenate(deps, axis=0)
    if not force_isotropic:
        model.pp_head.set_historical_spatial_prior(XY[:, 0], XY[:, 1], smoothing=0.35)
    K = model.cfg.pp.n_components
    centers = XY[rng.choice(len(XY), size=K, replace=False)].copy()
    labels = np.zeros(len(XY), dtype=int)
    for _ in range(15):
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
                s_min = math.sqrt(max(float(vals[0]), 0.0015))
                s_maj = math.sqrt(max(float(vals[1]), 0.004))
                ang = math.atan2(float(vecs[1, 1]), float(vecs[0, 1]))
                if ang > 0.5 * math.pi:
                    ang -= math.pi
                elif ang < -0.5 * math.pi:
                    ang += math.pi
                model.pp_head.ls_maj_param[k] = math.log(np.clip(s_maj, 0.06, 1.8))
                model.pp_head.ls_min_param[k] = math.log(np.clip(s_min, 0.03, 1.0))
                raw_th = np.arctanh(np.clip(ang / (0.5 * math.pi), -0.95, 0.95))
                model.pp_head.raw_theta_param[k] = float(raw_th)
                model.pp_head.mu_dep_param[k] = float(np.median(Z[mk]))
            else:
                model.pp_head.ls_maj_param[k] = math.log(0.70)
                model.pp_head.ls_min_param[k] = math.log(0.70)
                model.pp_head.raw_theta_param[k] = 0.0
        log_prior = np.log(counts_k / counts_k.sum())
        model.pp_head.mix.bias.copy_(torch.from_numpy((log_prior - log_prior.mean()).astype(np.float32)))
        train_mean_count = float(np.mean([float(cached_items[i]["future_count"]) for i in train_indices]))
        h0 = float(cached_items[train_indices[0]]["horizon_days"])
        daily_target = max(train_mean_count / max(h0, 1.0), 0.05)
        model.pp_head.base_rate.bias.fill_(math.log(math.expm1(daily_target)))


def run_phase1_l0_verification(
    cfg: dict, events: list, plot_store: dict
) -> tuple[TwoScaleHJEPA, list[dict], dict]:
    p1 = cfg["phase1_l0"]
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_dates = _rolling_dates(p1["train_start_year"], p1["train_end_year"], p1["train_stride_days"])
    test_dates = _rolling_dates(p1["test_start_year"], p1["test_end_year"], p1["test_stride_days"])
    all_dates = train_dates + test_dates
    n_train = len(train_dates)

    ds = MultiScaleCatalogDataset(
        events, all_dates, horizons_days=float(p1["horizon_days"]), max_events=256
    )
    cached_items = [ds[i] for i in range(len(ds))]
    train_idx = list(range(n_train))
    test_idx = list(range(n_train, len(all_dates)))

    exc_base = ParametricExcitationBaseline(AnisotropicPPConfig(n_components=p1["n_components"]))
    exc_base.fit(cached_items, train_idx)

    stat_base = ParametricExcitationBaseline(AnisotropicPPConfig(n_components=p1["n_components"]))
    stat_base.fit(cached_items, train_idx)
    assert stat_base.weights is not None
    train_counts = [float(cached_items[i]["future_count"]) for i in train_idx]
    stat_base.weights = np.zeros_like(stat_base.weights)
    stat_base.weights[0] = math.log(max(np.mean(train_counts) / float(p1["horizon_days"]), 1e-4))

    pp_cfg = AnisotropicPPConfig(
        dim_slow=p1["dim_slow"],
        dim_fast=p1["dim_fast"],
        n_components=p1["n_components"],
        bg_uniform_eps=0.14,
    )
    hj_cfg = TwoScaleHJEPAConfig(
        dim_slow=p1["dim_slow"],
        dim_fast=p1["dim_fast"],
        pp=pp_cfg,
    )
    model = TwoScaleHJEPA(hj_cfg)
    _warmstart_anisotropic_components(model, cached_items, train_idx, seed=seed)

    ckpt_path = Path(cfg["output_dir"]) / "checkpoints" / "l0_hjepa_v4.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    train_subset = [cached_items[i] for i in train_idx]
    loader = DataLoader(train_subset, batch_size=int(p1["batch_size"]), shuffle=True)

    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    else:
        opt = torch.optim.AdamW([p for n, p in model.named_parameters() if "disp_r" not in n], lr=float(p1["lr"]), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(p1["epochs"]), eta_min=3e-4)
        model.train()
        for _ in range(int(p1["epochs"])):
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
            warmstart_fn=_warmstart_anisotropic_components,
            n_folds=5,
            oof_epochs=16,
            l2_reg=0.80,
            seed=seed,
        )
        torch.save(model.state_dict(), ckpt_path)

    # Axis-aligned ablation control (original model_pp geometry: 24 broad isotropic circles, no bg floor)
    iso_pp_cfg = AnisotropicPPConfig(
        dim_slow=p1["dim_slow"],
        dim_fast=p1["dim_fast"],
        n_components=24,
        bg_uniform_eps=0.0,
    )
    iso_model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=p1["dim_slow"], dim_fast=p1["dim_fast"], pp=iso_pp_cfg))
    _warmstart_anisotropic_components(iso_model, cached_items, train_idx, seed=seed, force_isotropic=True)
    iso_model.pp_head.raw_theta_param.requires_grad_(False)
    opt_iso = torch.optim.AdamW([p for p in iso_model.parameters() if p.requires_grad], lr=float(p1["lr"]), weight_decay=1e-4)
    iso_model.train()
    for _ in range(max(8, int(p1["epochs"]) // 2)):
        for batch in loader:
            with torch.no_grad():
                iso_model.pp_head.ls_min_param.copy_(iso_model.pp_head.ls_maj_param.clamp_min(math.log(0.55)))
                iso_model.pp_head.ls_maj_param.clamp_min_(math.log(0.55))
            loss_i, _ = iso_model.loss(batch)
            opt_iso.zero_grad()
            loss_i.backward()
            torch.nn.utils.clip_grad_norm_(iso_model.parameters(), 2.0)
            opt_iso.step()
            iso_model.update_target_ema()

    model.eval()
    iso_model.eval()
    test_subset = [cached_items[i] for i in test_idx]
    test_loader = DataLoader(test_subset, batch_size=64, shuffle=False)

    ll_hjepa, ll_iso, ll_exc, ll_stat = 0.0, 0.0, 0.0, 0.0
    total_test_events = 0.0
    pred_counts_hj, obs_counts, m0_rates = [], [], []
    z_fast_list, cell_probs_hj, cell_probs_iso, fut_evs_list = [], [], [], []
    last_par = None

    with torch.no_grad():
        for batch in test_loader:
            par = model.decode_intensity(batch)
            last_par = par
            fut = batch["future_events"]
            h = batch["horizon_days"]
            ll_b = model.pp_head.log_likelihood(
                par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], batch["future_mask"], h
            )
            ll_hjepa += float(ll_b.sum())
            pred_counts_hj.extend(par["total"].cpu().numpy().tolist())
            obs_counts.extend(batch["future_count"].cpu().numpy().tolist())
            m0_rates.extend(model.pp_head.implied_moment_rate_nm_yr(par, h).cpu().numpy().tolist())
            z_fast_list.append(par["z_fast"].cpu().numpy())
            cell_probs_hj.append(model.pp_head.spatial_cell_probs(par).cpu().numpy())

            par_iso = iso_model.decode_intensity(batch)
            ll_ib = iso_model.pp_head.log_likelihood(
                par_iso, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], batch["future_mask"], h
            )
            ll_iso += float(ll_ib.sum())
            cell_probs_iso.append(iso_model.pp_head.spatial_cell_probs(par_iso).cpu().numpy())

    test_lons_plot, test_lats_plot = [], []
    for idx in test_idx:
        item = cached_items[idx]
        l_e, _ = exc_base.log_likelihood_item(item)
        l_s, _ = stat_base.log_likelihood_item(item)
        ll_exc += l_e
        ll_stat += l_s
        total_test_events += float(item["future_mask"].sum())
        m = item["future_mask"].numpy()
        if m.any():
            ev_np = item["future_events"].numpy()[m]
            fut_evs_list.append(ev_np)
            test_lats_plot.append(ev_np[:, 1])
            test_lons_plot.append(ev_np[:, 2])
        else:
            fut_evs_list.append(np.empty((0, 5)))

    z_all = np.concatenate(z_fast_list, axis=0)
    collapse_diag = latent_collapse_diagnostics(z_all)
    zc = z_all - z_all.mean(axis=0, keepdims=True)
    eigvals = np.clip(np.linalg.eigvalsh((zc.T @ zc) / max(len(zc) - 1, 1))[::-1], 0.0, None)
    eigvals_norm = eigvals / max(float(eigvals.sum()), 1e-12)

    assert last_par is not None
    plot_store["test_ev_lons"] = np.concatenate(test_lons_plot) if test_lons_plot else np.zeros(1)
    plot_store["test_ev_lats"] = np.concatenate(test_lats_plot) if test_lats_plot else np.zeros(1)
    plot_store["comp_mu_lon"] = last_par["mu_lon"][0].cpu().numpy()
    plot_store["comp_mu_lat"] = last_par["mu_lat"][0].cpu().numpy()
    plot_store["comp_s_maj"] = last_par["ls_maj"][0].exp().cpu().numpy()
    plot_store["comp_s_min"] = last_par["ls_min"][0].exp().cpu().numpy()
    plot_store["comp_theta"] = last_par["theta"][0].cpu().numpy()
    plot_store["comp_weights"] = last_par["logw"][0].exp().cpu().numpy()
    plot_store["z_fast_eigvals_norm"] = eigvals_norm

    s_pass_aniso = _spatial_s_test_pass_rate(np.concatenate(cell_probs_hj, axis=0), fut_evs_list, pp_cfg, seed=seed)
    s_pass_iso = _spatial_s_test_pass_rate(np.concatenate(cell_probs_iso, axis=0), fut_evs_list, iso_pp_cfg, seed=seed)

    gain_exc_vs_stat = (ll_exc - ll_stat) / max(total_test_events, 1.0)
    gain_hjepa_vs_stat = (ll_hjepa - ll_stat) / max(total_test_events, 1.0)
    gain_hjepa_vs_exc = (ll_hjepa - ll_exc) / max(total_test_events, 1.0)
    gain_aniso_vs_iso = (ll_hjepa - ll_iso) / max(total_test_events, 1.0)
    median_m0 = float(np.median(m0_rates))
    m0_ratio = median_m0 / pp_cfg.target_moment_rate_nm_yr
    corr_counts = float(np.corrcoef(obs_counts, pred_counts_hj)[0, 1]) if len(obs_counts) > 2 else 0.0

    gate_p1_pass = bool(
        (gain_hjepa_vs_exc > 0.0)
        and (collapse_diag["participation_ratio"] >= 4.0)
        and (0.35 <= m0_ratio <= 2.5)
        and (s_pass_aniso >= 0.80)
        and (gain_aniso_vs_iso > 0.0)
    )

    summary = {
        "n_train_windows": n_train,
        "n_test_windows": len(test_idx),
        "n_test_events_scored": int(total_test_events),
        "mean_obs_count_7d": float(np.mean(obs_counts)),
        "mean_pred_count_7d": float(np.mean(pred_counts_hj)),
        "out_of_sample_count_correlation": corr_counts,
        "ll_gain_excitation_vs_stationary_nats_per_ev": gain_exc_vs_stat,
        "ll_gain_hjepa_vs_stationary_nats_per_ev": gain_hjepa_vs_stat,
        "ll_gain_hjepa_vs_excitation_nats_per_ev": gain_hjepa_vs_exc,
        "ll_gain_anisotropic_vs_isotropic_nats_per_ev": gain_aniso_vs_iso,
        "s_test_pass_rate_anisotropic": s_pass_aniso,
        "s_test_pass_rate_isotropic_ablation": s_pass_iso,
        "median_implied_moment_rate_nm_yr": median_m0,
        "moment_rate_ratio_to_observed": m0_ratio,
        "backbone_collapse_diagnostics": collapse_diag,
        "gate_P1_pass": gate_p1_pass,
    }
    return model, cached_items, summary


def run_phase2_verification(cfg: dict, plot_store: dict) -> tuple[NeuralL2Generator, MultiFidelityL3, dict]:
    p2 = cfg["phase2_l2_l3"]
    seed = int(cfg["seed"])
    l2 = NeuralL2Generator(spectra_npz_path=cfg["spectra_npz"], seed=seed)
    l3 = MultiFidelityL3(l2.periods, seed=seed)
    calib = l3.calibrate_lf_surrogate(
        l2,
        n_calib=int(p2["n_calib"]),
        epochs=int(p2["calib_epochs"]),
        target_fidelity=int(p2["high_fidelity_level"]),
        seed=seed + 10,
    )

    rng = np.random.default_rng(seed + 22)
    n_test = 1_000_000
    k = l2.cfg.k_gm
    d_eps = 1.25
    d_z_base = np.array([0.55, -0.45, 0.30, -0.20])
    d_z = np.pad(d_z_base, (0, max(0, k - len(d_z_base))))[:k]
    eps_p = rng.standard_normal(n_test)
    z_p = rng.standard_normal((n_test, k))
    lin_p = 0.75 * eps_p + 0.45 * z_p[:, 0]

    eps_q = rng.standard_normal(n_test) + d_eps
    z_q = rng.standard_normal((n_test, k)) + d_z[None, :]
    lin_q = 0.75 * eps_q + 0.45 * z_q[:, 0]
    iw = girsanov_gaussian_iw(eps_q, d_eps) * girsanov_gaussian_iw(z_q, d_z)

    thresh_grid = np.linspace(0.5, 2.7, 16)
    surv_p = np.array([float(np.mean(lin_p > th)) for th in thresh_grid])
    surv_q = np.array([float(np.mean((lin_q > th) * iw)) for th in thresh_grid])
    val_p = float(np.mean(lin_p > 2.2))
    val_q = float(np.mean((lin_q > 2.2) * iw))
    rel_err = abs(val_p - val_q) / max(val_p, 1e-8)

    # Multi-fidelity IDA ladder + z_gm spectral-shape collapse sensitivity for Figure 2
    st_ref = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.20, T1=0.60)
    sa_ladder = np.geomspace(0.02, 1.4, 16)
    j_t1 = int(np.argmin(np.abs(l2.periods - 0.60)))
    spec_base = l2.generate_spectra(np.full(16, 6.7), np.full(16, 18.0), np.zeros(16), np.zeros((16, k)))
    sa_scaled = spec_base["sa_g"] * (sa_ladder / spec_base["sa_g"][:, j_t1])[:, None]
    z0 = np.zeros((16, k))
    plot_store["girsanov_thresh_grid"] = thresh_grid
    plot_store["girsanov_surv_prior"] = surv_p
    plot_store["girsanov_surv_is"] = surv_q
    plot_store["ida_sa_ladder"] = sa_ladder
    plot_store["ida_mu_lf"] = l3.evaluate(sa_scaled, st_ref, fidelity=0)["mu_d"]
    plot_store["ida_mu_mf"] = l3.evaluate(sa_scaled, st_ref, fidelity=1, l2_gen=l2, z_gm=z0)["mu_d"]
    plot_store["ida_mu_hf"] = l3.evaluate(sa_scaled, st_ref, fidelity=2, l2_gen=l2, z_gm=z0)["mu_d"]

    sa_sweep = np.linspace(0.15, 1.35, 18)
    for tag, z_val in (("minus", -1.5), ("zero", 0.0), ("plus", 1.5)):
        z_mat = np.zeros((len(sa_sweep), k))
        z_mat[:, 0] = z_val
        sp_z = l2.generate_spectra(np.full(len(sa_sweep), 6.8), np.full(len(sa_sweep), 16.0), np.zeros(len(sa_sweep)), z_mat)
        sa_z = sp_z["sa_g"] * (sa_sweep / sp_z["sa_g"][:, j_t1])[:, None]
        res_z = l3.evaluate(sa_z, st_ref, fidelity=2, l2_gen=l2, z_gm=z_mat)
        plot_store[f"zgm_loss_{tag}"] = res_z["loss"]
        if tag == "zero":
            plot_store["edp_story_idr"] = res_z["story_idr"]
            plot_store["edp_base_shear"] = res_z["base_shear_ratio"]
            plot_store["edp_pfa_g"] = res_z["peak_floor_accel_g"]
    plot_store["zgm_sa_sweep"] = sa_sweep

    # Full 40-period inelastic ductility spectra across M6.0, M7.0, M7.5 soft-soil scenarios
    sp_inel_in = l2.generate_spectra(np.array([6.0, 7.0, 7.5]), np.array([25.0, 14.0, 9.0]), np.array([0.0, 0.5, 1.0]), np.zeros((3, k)), vs30=240.0)["sa_g"]
    inel_out = l3.inelastic_spectrum(sp_inel_in, st_ref, fidelity=0)
    plot_store["inel_spec_periods"] = inel_out["periods"]
    plot_store["inel_spec_mu"] = inel_out["mu_spectrum"]

    # Held-out parity check (180 draws) matching run_deep_layer_audit.py
    rng_ho = np.random.default_rng(seed)
    m_ho = rng_ho.uniform(5.2, 7.6, 180)
    r_ho = np.exp(rng_ho.uniform(math.log(5.0), math.log(75.0), 180))
    eps_ho = rng_ho.normal(0.6, 1.0, 180)
    zgm_ho = rng_ho.standard_normal((180, k))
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

    gate_p2_pass = bool(
        (rel_err < 0.05)
        and (abs(calib["gate_c6_elastic_slope"] - 1.0) < 0.02)
        and (calib["gate_c5_band_selectivity"] >= 0.99)
        and (heldout_rmse_ln_mu < 0.30)
    )
    summary = {
        **calib,
        "heldout_lf_vs_hf_mdof_rmse_ln_mu": heldout_rmse_ln_mu,
        "girsanov_tail_prob_prior": val_p,
        "girsanov_tail_prob_tilted_is": val_q,
        "girsanov_relative_error": rel_err,
        "gate_P2_pass": gate_p2_pass,
    }
    return l2, l3, summary


def run_phase3_l4_verification(
    cfg: dict,
    events: list,
    model: TwoScaleHJEPA,
    l2: LatentL2Generator,
    l3: MultiFidelityL3,
    plot_store: dict,
) -> dict:
    p3 = cfg["phase3_l4_is"]
    seed = int(cfg["seed"])
    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]

    # Use the canonical 2019-07-05 post-foreshock Ridgecrest window (reconciled with run_deep_layer_audit.py)
    rc_ds = MultiScaleCatalogDataset(
        events, [datetime(2019, 7, 5, 0, 0, tzinfo=timezone.utc)], horizons_days=7.0, max_events=256
    )
    sample = rc_ds[0]
    batch = {k: v.unsqueeze(0) for k, v in sample.items()}
    model.eval()
    with torch.no_grad():
        par = model.decode_intensity(batch)

    from dataclasses import replace as _dc_replace

    asset = AssetCapacityState(eta=0.31, alpha_pv=-0.045, damage=0.12, T1=0.60)
    ref_res = run_hjepa_mfis_pipeline(
        model.pp_head,
        par,
        l2,
        l3,
        asset,
        EpistemicHJEPAConfig(
            alpha=float(p3["alpha"]),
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
    true_cvar = ref_res["report"].cvar_alpha
    true_var = ref_res["report"].var_alpha

    n_seeds = int(p3["n_seeds"])
    mc_cvars, dis_cvars, flat_cvars, hj_u_cvars, hj_cvars = [], [], [], [], []
    mc_costs, dis_costs, flat_costs, hj_u_costs, hj_costs = [], [], [], [], []
    mc_fzs, dis_fzs, hj_fzs = [], [], []
    hj_k_hats, hj_hf_fracs = [], []

    for s in range(n_seeds):
        c_s = EpistemicHJEPAConfig(
            alpha=float(p3["alpha"]),
            batch_size=int(p3["hjepa_batch_size"]),
            n_batches=int(p3["hjepa_n_batches"]),
            site_lat=rc_site.lat,
            site_lon=rc_site.lon,
            use_finite_fault=True,
            seed=seed + 500 + 41 * s,
        )
        c_hj = _dc_replace(c_s, **CANONICAL_PARETO_L4_KWARGS)  # type: ignore[arg-type]
        r_mc = run_crude_mc_pipeline(model.pp_head, par, l2, l3, asset, c_s, n_samples=280)
        r_dis = run_disagg_is_pipeline(model.pp_head, par, l2, l3, asset, c_s, n_samples=280)
        r_flat = run_flat_amis_mfis_pipeline(model.pp_head, par, l2, l3, asset, c_s)
        r_hj_u = run_hjepa_mfis_pipeline(model.pp_head, par, l2, l3, asset, c_s)
        r_hj = run_hjepa_mfis_pipeline(model.pp_head, par, l2, l3, asset, c_hj)

        mc_cvars.append(r_mc["report"].cvar_alpha)
        dis_cvars.append(r_dis["report"].cvar_alpha)
        flat_cvars.append(r_flat["report"].cvar_alpha)
        hj_u_cvars.append(r_hj_u["report"].cvar_alpha)
        hj_cvars.append(r_hj["report"].cvar_alpha)

        mc_costs.append(r_mc["report"].compute_cost_units)
        dis_costs.append(r_dis["report"].compute_cost_units)
        flat_costs.append(r_flat["report"].compute_cost_units)
        hj_u_costs.append(r_hj_u["report"].compute_cost_units)
        hj_costs.append(r_hj["report"].compute_cost_units)

        mc_fzs.append(r_mc["report"].fz_score)
        dis_fzs.append(r_dis["report"].fz_score)
        hj_fzs.append(r_hj["report"].fz_score)

        hj_k_hats.append(r_hj["report"].psis_k_hat)
        hj_hf_fracs.append(r_hj["hf_query_fraction"])

    plot_store["p3_mc_cvars"] = np.asarray(mc_cvars)
    plot_store["p3_disagg_cvars"] = np.asarray(dis_cvars)
    plot_store["p3_flat_cvars"] = np.asarray(flat_cvars)
    plot_store["p3_hjepa_cvars"] = np.asarray(hj_cvars)
    plot_store["p3_hjepa_k_hats"] = np.asarray(hj_k_hats)

    var_mc = float(np.nanvar(mc_cvars, ddof=1))
    var_dis = float(np.nanvar(dis_cvars, ddof=1))
    var_hj = float(np.nanvar(hj_cvars, ddof=1))

    mse_mc = float(np.nanmean((np.asarray(mc_cvars) - true_cvar) ** 2))
    mse_dis = float(np.nanmean((np.asarray(dis_cvars) - true_cvar) ** 2))
    mse_flat = float(np.nanmean((np.asarray(flat_cvars) - true_cvar) ** 2))
    mse_hj_u = float(np.nanmean((np.asarray(hj_u_cvars) - true_cvar) ** 2))
    mse_hj = float(np.nanmean((np.asarray(hj_cvars) - true_cvar) ** 2))

    work_norm_vrf_vs_mc = (mse_mc * float(np.mean(mc_costs))) / max(mse_hj * float(np.mean(hj_costs)), 1e-12)
    work_norm_vrf_vs_disagg = (mse_dis * float(np.mean(dis_costs))) / max(mse_hj * float(np.mean(hj_costs)), 1e-12)
    work_norm_vrf_vs_flat = (mse_flat * float(np.mean(flat_costs))) / max(mse_hj * float(np.mean(hj_costs)), 1e-12)
    work_norm_vrf_untuned_vs_flat = (mse_flat * float(np.mean(flat_costs))) / max(mse_hj_u * float(np.mean(hj_u_costs)), 1e-12)
    mean_k_hat = float(np.nanmean(hj_k_hats))

    gate_p3_pass = bool(
        (work_norm_vrf_vs_mc >= 2.5)
        and (work_norm_vrf_vs_disagg >= 1.25)
        and (work_norm_vrf_vs_flat >= 1.50)
        and (work_norm_vrf_untuned_vs_flat >= 1.15)
        and (mean_k_hat < 0.5)
        and (float(np.max(hj_k_hats)) < 0.5)
    )

    return {
        "promoted_sampler": "gen1_ht_weight_aware_crossfit (structural_ht_crossfit)",
        "distance_model": "3D finite-fault (R_rup / R_JB / R_x / Z_tor)",
        "reference_true_var_99": true_var,
        "reference_true_cvar_99": true_cvar,
        "reference_prob_collapse": ref_res["report"].prob_collapse,
        "crude_mc": {
            "mean_cvar": float(np.nanmean(mc_cvars)),
            "std_cvar": math.sqrt(var_mc),
            "rmse_cvar": math.sqrt(mse_mc),
            "mean_compute_cost": float(np.mean(mc_costs)),
            "mean_fz_score": float(np.nanmean(mc_fzs)),
        },
        "scalar_disagg_is": {
            "mean_cvar": float(np.nanmean(dis_cvars)),
            "std_cvar": math.sqrt(var_dis),
            "rmse_cvar": math.sqrt(mse_dis),
            "mean_compute_cost": float(np.mean(dis_costs)),
            "mean_fz_score": float(np.nanmean(dis_fzs)),
        },
        "flat_amis_mfis": {
            "mean_cvar": float(np.nanmean(flat_cvars)),
            "rmse_cvar": math.sqrt(mse_flat),
            "mean_compute_cost": float(np.mean(flat_costs)),
        },
        "hjepa_4level_mfis_untuned": {
            "mean_cvar": float(np.nanmean(hj_u_cvars)),
            "rmse_cvar": math.sqrt(mse_hj_u),
            "mean_compute_cost": float(np.mean(hj_u_costs)),
            "work_normalized_mse_reduction_vs_flat_amis": work_norm_vrf_untuned_vs_flat,
        },
        "hjepa_4level_mfis": {
            "mean_cvar": float(np.nanmean(hj_cvars)),
            "std_cvar": math.sqrt(var_hj),
            "rmse_cvar": math.sqrt(mse_hj),
            "mean_compute_cost": float(np.mean(hj_costs)),
            "mean_hf_query_fraction": float(np.mean(hj_hf_fracs)),
            "mean_psis_k_hat": mean_k_hat,
            "mean_fz_score": float(np.nanmean(hj_fzs)),
        },
        "work_normalized_mse_reduction_vs_mc": work_norm_vrf_vs_mc,
        "work_normalized_mse_reduction_vs_disagg": work_norm_vrf_vs_disagg,
        "work_normalized_mse_reduction_vs_flat_amis": work_norm_vrf_vs_flat,
        "gate_P3_pass": gate_p3_pass,
    }


def run_phase4_l5_verification(
    cfg: dict,
    events: list,
    model: TwoScaleHJEPA,
    l2: LatentL2Generator,
    l3: MultiFidelityL3,
) -> dict:
    p4 = cfg["phase4_l5_mpc"]
    seed = int(cfg["seed"])
    lead_steps = 1
    mpc_cfg = HJEPAMPCConfig(
        alpha=float(p4["alpha"]),
        macro_cvar_cap=float(p4["macro_cvar_cap"]),
        meso_cvar_cap=float(p4["meso_cvar_cap"]),
        dual_penalty_lambda=6.0,
        rollout_horizon=4,
        discount_gamma=0.96,
        retrofit_lead_steps=lead_steps,
    )
    controller = TwoTimescaleHJEPAMPC(l2, l3, mpc_cfg)

    crisis_dates = [
        datetime(2019, 6, 25, 0, 0, tzinfo=timezone.utc),  # Pre-sequence quiet baseline
        datetime(2019, 7, 5, 0, 0, tzinfo=timezone.utc),   # 6.5h AFTER M6.4 foreshock, 27.5h BEFORE M7.1 mainshock!
        datetime(2019, 7, 7, 0, 0, tzinfo=timezone.utc),   # 20h AFTER M7.1 mainshock (intense aftershock cloud)
        datetime(2019, 7, 21, 0, 0, tzinfo=timezone.utc),  # 2 weeks later (Omori decay)
    ]
    crisis_ds = MultiScaleCatalogDataset(events, crisis_dates, horizons_days=7.0, max_events=256)
    ridgecrest_site = CALIFORNIA_10SITE_PORTFOLIO[0]

    # Reconciled post-M6.4 foreshock belief
    belief_rc = ParticleBeliefState(
        n_particles=48, eta_init=0.24, alpha_pv_init=-0.055, damage_mean=0.29, damage_std=0.21, seed=seed + 5
    )

    crisis_timeline = []
    crisis_caches = []
    crisis_pars = []

    model.eval()
    for idx, dt_issue in enumerate(crisis_dates):
        item = crisis_ds[idx]
        batch = {k: v.unsqueeze(0) for k, v in item.items()}
        with torch.no_grad():
            par = model.decode_intensity(batch)
        crisis_pars.append(par)

        cache = HazardScenarioCache.from_l0_l2(
            model.pp_head,
            par,
            l2,
            site_lat=ridgecrest_site.lat,
            site_lon=ridgecrest_site.lon,
            n_draws=280,
            seed=seed + 10 * idx,
        )
        crisis_caches.append(cache)
        meso_plan = controller.plan_meso_operational(belief_rc, cache)
        shm_cand = meso_plan["candidates"]["inspect_shm_ndt"]
        noop_cand = meso_plan["candidates"]["noop"]

        crisis_timeline.append(
            {
                "issue_utc": dt_issue.isoformat(),
                "l0_pred_7d_events": float(par["total"][0].cpu()),
                "local_m45_rate_7d": float(cache.expected_count),
                "observed_7d_events": int(item["future_count"]),
                "noop_cvar_99": noop_cand["cvar_alpha"],
                "selected_action": meso_plan["selected_action"],
                "shm_inspection_gross_voi": shm_cand["gross_voi"],
                "shm_inspection_net_voi": shm_cand["net_voi"],
                "shm_decision_switch_prob": shm_cand["decision_switch_prob"],
                "post_selected_cvar_99": meso_plan["candidates"][meso_plan["selected_action"]]["cvar_alpha"],
            }
        )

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
    portfolio_ddmac_post_foreshock = controller.coordinate_portfolio_ddmac(
        list(CALIFORNIA_10SITE_PORTFOLIO),
        site_beliefs,
        model.pp_head,
        crisis_pars[1],
        max_emergency_budget=float(p4["portfolio_emergency_budget"]),
        cvar_cap_per_site=0.12,
        seed=seed + 88,
        use_rollout=True,
        upcoming_pp_params=[crisis_pars[2], crisis_pars[2], crisis_pars[0]],
    )

    # Multi-Episode Sequential POMDP Lifecycle Benchmark (exact reconciliation with run_deep_layer_audit.py)
    n_ep = 50
    n_steps = 12
    schedule = [
        crisis_caches[0], crisis_caches[0], crisis_caches[1], crisis_caches[2], crisis_caches[2], crisis_caches[0],
        crisis_caches[0], crisis_caches[1], crisis_caches[2], crisis_caches[2], crisis_caches[0], crisis_caches[0],
        crisis_caches[0], crisis_caches[0], crisis_caches[0], crisis_caches[0],
    ]

    policies = ("hjepa_two_timescale_mpc", "risk_neutral_mpc", "static_calendar", "reactive_only")
    lifecycle_results = {}
    j_t1 = int(np.argmin(np.abs(l2.periods - 0.60)))
    rn_ctrl = TwoTimescaleHJEPAMPC(l2, l3, HJEPAMPCConfig(alpha=0.99, dual_penalty_lambda=0.0, meso_cvar_cap=1.0))
    rn_ctrl._lf_loss_memo = controller._lf_loss_memo

    for pol_name in policies:
        ep_costs = []
        cvar_violations = 0
        total_decisions = 0
        rng_sim = np.random.default_rng(seed + 500)

        for ep in range(n_ep):
            true_init = AssetCapacityState(
                eta=float(rng_sim.uniform(0.18, 0.23)),
                alpha_pv=float(rng_sim.uniform(-0.08, -0.05)),
                damage=float(rng_sim.uniform(0.24, 0.52)),
                T1=0.60,
            )
            env = SeismicAssetPOMDP(
                true_initial_state=true_init,
                belief_seed=seed + ep,
                env_seed=seed + 1000 + ep,
                retrofit_lead_steps=lead_steps,
            )
            cum_cost = 0.0
            subgoal_cap = mpc_cfg.meso_cvar_cap

            for step in range(n_steps):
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
                            (ACTION_NAME_TO_ID["noop"], ACTION_NAME_TO_ID["temporary_closure"],
                             ACTION_NAME_TO_ID["minor_repair"], ACTION_NAME_TO_ID["seismic_retrofit"]),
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
                res_true_dist = l3.evaluate(
                    h_cache.sa_g, st_true_post, fidelity=0, mag=h_cache.mag, r_hyp_km=h_cache.r_rup_km
                )
                true_window_risk = compound_poisson_window_cvar(
                    res_true_dist["loss"], h_cache.weights, h_cache.expected_count, alpha=0.99
                )
                if true_window_risk["cvar_alpha"] > mpc_cfg.meso_cvar_cap + 0.02:
                    cvar_violations += 1
                total_decisions += 1

                if step == 8:
                    top_cut = np.quantile(h_cache.sa_g[:, j_t1], 0.92)
                    tail_cand = np.flatnonzero(h_cache.sa_g[:, j_t1] >= top_cut)
                    peak_local = int(rng_sim.choice(tail_cand))
                    max_sa = float(h_cache.sa_g[peak_local, j_t1])
                    real_loss = float(
                        l3.evaluate(
                            h_cache.sa_g[peak_local : peak_local + 1],
                            st_true_post,
                            fidelity=2,
                            l2_gen=l2,
                            z_gm=h_cache.z_gm[peak_local : peak_local + 1],
                        )["loss"][0]
                    )
                else:
                    n_real = min(int(rng_sim.poisson(h_cache.expected_count)), 20)
                    if n_real > 0:
                        w_norm = h_cache.weights / h_cache.weights.sum()
                        drawn = rng_sim.choice(len(w_norm), size=n_real, p=w_norm)
                        peak_local = int(drawn[int(np.argmax(h_cache.sa_g[drawn, j_t1]))])
                        max_sa = float(h_cache.sa_g[peak_local, j_t1])
                        real_loss = float(
                            l3.evaluate(
                                h_cache.sa_g[peak_local : peak_local + 1],
                                st_true_post,
                                fidelity=1,
                                l2_gen=l2,
                                z_gm=h_cache.z_gm[peak_local : peak_local + 1],
                            )["loss"][0]
                        )
                    else:
                        max_sa, real_loss = 0.0, 0.0

                step_out = env.step_physical(
                    act_id,
                    dt_days=30.0,
                    realized_max_sa_g=max_sa,
                    realized_loss=real_loss,
                )
                cum_cost += step_out["total_step_cost"]

            ep_costs.append(cum_cost)

        arr = np.asarray(ep_costs, dtype=np.float64)
        q95 = float(np.quantile(arr, 0.95))
        cvar95 = float(arr[arr >= q95].mean())
        lifecycle_results[pol_name] = {
            "mean_lifecycle_cost": float(arr.mean()),
            "cvar_95_lifecycle_cost": cvar95,
            "max_lifecycle_cost": float(arr.max()),
            "cvar_violation_rate": cvar_violations / max(total_decisions, 1),
        }

    hj_res = lifecycle_results["hjepa_two_timescale_mpc"]
    rn_res = lifecycle_results["risk_neutral_mpc"]
    cal_res = lifecycle_results["static_calendar"]
    gate_p4_pass = bool(
        (hj_res["cvar_violation_rate"] < rn_res["cvar_violation_rate"])
        and (hj_res["cvar_95_lifecycle_cost"] < rn_res["cvar_95_lifecycle_cost"])
        and (hj_res["cvar_violation_rate"] <= cal_res["cvar_violation_rate"])
        and (hj_res["cvar_95_lifecycle_cost"] < cal_res["cvar_95_lifecycle_cost"])
        and (crisis_timeline[1]["local_m45_rate_7d"] > 3.0 * crisis_timeline[0]["local_m45_rate_7d"])
    )

    # Catastrophic M7.5 near-fault soft-soil stress test to clearly reveal all 6 L5 action effects
    cat_cache = HazardScenarioCache.from_catastrophic_rupture(l2, seed=seed + 777)
    belief_cat = ParticleBeliefState(
        n_particles=48, eta_init=0.21, alpha_pv_init=-0.065, damage_mean=0.34, damage_std=0.22, seed=seed + 778
    )
    cat_comp = controller.compare_all_actions(belief_cat, cat_cache, cvar_cap=float(p4["meso_cvar_cap"]))

    return {
        "ridgecrest_july2019_walkthrough": crisis_timeline,
        "portfolio_10site_ddmac_2019_07_05": portfolio_ddmac_post_foreshock,
        "pomdp_lifecycle_benchmark": lifecycle_results,
        "catastrophic_action_comparison": cat_comp,
        "gate_P4_pass": gate_p4_pass,
    }


def main() -> None:
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description="Run end-to-end Agentic H-JEPA PSHA verification")
    parser.add_argument("--config", type=str, default="experiments/agentic_psha/config.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_store: dict[str, np.ndarray] = {}

    t0 = time.perf_counter()
    print("[1/4] Loading undeclustered California catalog & running Phase 1 (Two-Scale H-JEPA + Anisotropic PP)...", flush=True)
    events = load_california_catalog_csv(cfg["catalog_csv"], declustered_only=False)
    model, cached_items, res_p1 = run_phase1_l0_verification(cfg, events, plot_store)
    print(f"      Gate P1 PASS={res_p1['gate_P1_pass']} | H9 gain vs Excitation={res_p1['ll_gain_hjepa_vs_excitation_nats_per_ev']:+.4f} nats/ev | S-test={res_p1['s_test_pass_rate_anisotropic']:.1%} (vs iso {res_p1['s_test_pass_rate_isotropic_ablation']:.1%}) | PR={res_p1['backbone_collapse_diagnostics']['participation_ratio']:.2f}", flush=True)

    print("[2/4] Running Phase 2 (Latent L2 Generator & 3-Fidelity L3 Calibration)...", flush=True)
    l2, l3, res_p2 = run_phase2_verification(cfg, plot_store)
    print(f"      Gate P2 PASS={res_p2['gate_P2_pass']} | Girsanov rel_err={res_p2['girsanov_relative_error']:.4f} | C6 slope={res_p2['gate_c6_elastic_slope']:.5f}", flush=True)

    print("[3/4] Running Phase 3 (4-Level Epistemic H-JEPA + MFIS Tail Risk Benchmark)...", flush=True)
    res_p3 = run_phase3_l4_verification(cfg, events, model, l2, l3, plot_store)
    print(f"      Gate P3 PASS={res_p3['gate_P3_pass']} | Work-norm MSE VRF vs MC={res_p3['work_normalized_mse_reduction_vs_mc']:.2f}x | vs Disagg={res_p3['work_normalized_mse_reduction_vs_disagg']:.2f}x | PSIS k_hat={res_p3['hjepa_4level_mfis']['mean_psis_k_hat']:.3f}", flush=True)

    print("[4/4] Running Phase 4 (July 2019 Ridgecrest Crisis VoI/DDMAC + POMDP Lifecycle MPC)...", flush=True)
    res_p4 = run_phase4_l5_verification(cfg, events, model, l2, l3)
    print(f"      Gate P4 PASS={res_p4['gate_P4_pass']} | H-JEPA violation rate={res_p4['pomdp_lifecycle_benchmark']['hjepa_two_timescale_mpc']['cvar_violation_rate']:.1%} vs Risk-Neutral={res_p4['pomdp_lifecycle_benchmark']['risk_neutral_mpc']['cvar_violation_rate']:.1%}", flush=True)

    elapsed = time.perf_counter() - t0
    full_summary = {
        "elapsed_seconds": elapsed,
        "all_gates_passed": bool(
            res_p1["gate_P1_pass"] and res_p2["gate_P2_pass"] and res_p3["gate_P3_pass"] and res_p4["gate_P4_pass"]
        ),
        "phase1_l0_hjepa_anisotropic_pp": res_p1,
        "phase2_l2_l3_multifidelity": res_p2,
        "phase3_l4_epistemic_hjepa_mfis": res_p3,
        "phase4_l5_pomdp_mpc_ridgecrest": res_p4,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "plot_payload.npz", **plot_store)
    figs = generate_all_plots_and_markdown(out_dir)
    print(f"Saved summary.json, SUMMARY.md, and {len(figs)} figures to {out_dir} in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
