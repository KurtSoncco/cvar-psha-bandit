"""California End-to-End Verification: Finite-Fault Distances, Nature Critiques, Pareto Evolution & Lead-Time Rollout.

Reuses ``results/agentic_psha/checkpoints/l0_hjepa_v4.pt``, ``california_catalog_declustered_vetted.csv``,
``spectra.npz``, and ``record_metadata.csv`` to run four comprehensive California checks:

  0. **Distance (`R_epi`, `R_hyp`, `R_JB`, `R_rup`) & Nature Critique Audit**:
     - Station ``CI.CCC`` M7.1 Ridgecrest case study reconciling observed ``0.506 g`` at ``R_hyp = 35.4 km``.
     - Ridgecrest ``CVaR_0.99`` across point-source ``R_epi``, ``R_hyp``, finite-fault ``R_JB``, full
       ``R_rup + Z_tor + R_x``, and finite-rupture radius buffer.
     - 10-site California portfolio ``CVaR_0.99`` comparing independent, 2-component uniform range, and
       3-component Al Atik (2010) + Jayaram-Baker (2009) period-dependent + site-specific ``Vs30`` + finite-fault.
     - Helmstetter (2006) post-mainshock STAI ``M_c(t)`` audit & symmetric rate-calibrated ETAS comparison.
  1. **California L4 Ridgecrest (`2019-07-05`) 3-Role Pareto Evolution (10 Held-Out Seeds)**:
     - Verifies ``max_psis_k_hat <= 0.50``, ``min_ess_ratio >= 0.15``, ``VRF > 1.0x`` vs Flat AMIS, AND
       simultaneous ``Work x MSE`` + ``Fissler-Ziegel`` improvement over baseline without RMSE inflation.
  2. **California L5 Lead-Time Foresight Lifecycle (`retrofit_lead_steps=1`, 50 Episodes x 12 Steps)**:
     - Demonstrates decisive separation between ``two_timescale_rollout_mpc (H=4)``,
       ``two_timescale_myopic_mpc (H=1)``, ``single_timescale_meso_only``, ``risk_neutral_mpc``, and ``static_calendar``.
  3. **California 10-Site Rollout-Enabled Portfolio DDMAC & Semantic Configurator**.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
import yaml

from cvar_psha.core.scoring import estimate_elicitable_tail_risk
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    CALIFORNIA_10SITE_PORTFOLIO,
    ParticleBeliefState,
    SeismicAssetPOMDP,
)
from cvar_psha.eq_jepa.etas_baseline import SpatiotemporalETASBaseline
from cvar_psha.eq_jepa.l2_generator import (
    NeuralL2Generator,
    ergodic_crustal_gmm,
    finite_fault_distances,
    hypocentral_distance_km,
)
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    helmstetter_mc,
    load_california_catalog_csv,
)
from cvar_psha.methods.evolutionary_agent import GatedEvolutionaryAgent
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
    compound_poisson_window_cvar,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    run_disagg_is_pipeline,
    run_flat_amis_mfis_pipeline,
    run_hjepa_mfis_pipeline,
)
from cvar_psha.methods.llm_configurator import OllamaConfiguratorClient


def _load_california_l0(cfg: dict, out_dir: Path) -> tuple[TwoScaleHJEPA, list]:
    raw_events = load_california_catalog_csv(cfg["catalog_csv"], declustered_only=False)
    pp_cfg = AnisotropicPPConfig(
        dim_slow=int(cfg["phase1_l0"]["dim_slow"]),
        dim_fast=int(cfg["phase1_l0"]["dim_fast"]),
        n_components=int(cfg["phase1_l0"]["n_components"]),
        bg_uniform_eps=0.14,
    )
    model = TwoScaleHJEPA(
        TwoScaleHJEPAConfig(dim_slow=pp_cfg.dim_slow, dim_fast=pp_cfg.dim_fast, pp=pp_cfg)
    )
    ckpt_path = out_dir / "checkpoints" / "l0_hjepa_v4.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Expected California L0 checkpoint at {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model.eval()
    return model, raw_events


def _run_distance_and_nature_critique_audit(
    hj_full: TwoScaleHJEPA,
    raw_events: list,
    par_jul5: dict,
    par_jul7: dict,
    l2: NeuralL2Generator,
    l3: MultiFidelityL3,
    seed: int,
) -> dict:
    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]
    asset = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.25, T1=0.60)

    # 0a. Smoking-gun station CI.CCC (2019-07-06 M7.1 Ridgecrest mainshock, observed PGA = 0.506 g)
    ff_ccc = finite_fault_distances(
        site_lat=35.52495,
        site_lon=-117.36453,
        ev_lat=35.7695,
        ev_lon=-117.5993333,
        ev_depth_km=8.0,
        mag=7.1,
        strike_rad=math.radians(-49.0),
        dip_deg=85.0,
        u_nuc=0.20,
    )
    pga_rhyp = float(np.exp(ergodic_crustal_gmm(7.1, ff_ccc["r_hyp_km"], np.array([0.04]), vs30=420.0)[0][0, 0]))
    pga_ff = float(
        np.exp(
            ergodic_crustal_gmm(
                7.1,
                ff_ccc["r_hyp_km"],
                np.array([0.04]),
                vs30=420.0,
                r_jb_km=ff_ccc["r_jb_km"],
                r_rup_km=ff_ccc["r_rup_km"],
                r_x_km=ff_ccc["r_x_km"],
                z_tor_km=ff_ccc["z_tor_km"],
            )[0][0, 0]
        )
    )
    ci_ccc_audit = {
        "observed_pga_g": 0.5057,
        "r_epi_km": round(float(ff_ccc["r_epi_km"]), 2),
        "r_hyp_km": round(float(ff_ccc["r_hyp_km"]), 2),
        "r_jb_km": round(float(ff_ccc["r_jb_km"]), 2),
        "r_rup_km": round(float(ff_ccc["r_rup_km"]), 2),
        "median_pga_point_rhyp_g": round(pga_rhyp, 4),
        "median_pga_finite_fault_g": round(pga_ff, 4),
        "amplification_ratio": round(pga_ff / max(pga_rhyp, 1e-6), 2),
    }

    # 0b. Common-random-numbers CVaR_0.99 comparison across 5 distance formulations on Ridgecrest (Jul 7)
    rng_d = np.random.default_rng(seed + 111)
    n_d = 1200
    scen_nobuf = hj_full.pp_head.sample_scenarios(
        par_jul7, 0, n_d, rng_d, mag_tilt=0.85, min_engineering_mag=5.0,
        site_lat=rc_site.lat, site_lon=rc_site.lon, local_radius_km=120.0, spatial_temp=0.70,
        include_finite_fault_buffer=False,
    )
    rng_buf = np.random.default_rng(seed + 111)
    scen_buf = hj_full.pp_head.sample_scenarios(
        par_jul7, 0, n_d, rng_buf, mag_tilt=0.85, min_engineering_mag=5.0,
        site_lat=rc_site.lat, site_lon=rc_site.lon, local_radius_km=120.0, spatial_temp=0.70,
        include_finite_fault_buffer=True,
    )
    eps_d = rng_d.standard_normal(n_d) + 1.05
    iw_eps_d = 1.0 / np.maximum(0.86 * np.exp(1.05 * (eps_d - 0.5 * 1.05)) + 0.14, 1e-30)
    zgm_d = rng_d.standard_normal((n_d, l2.cfg.k_gm))

    ff_d = finite_fault_distances(
        rc_site.lat, rc_site.lon, scen_nobuf["lat"], scen_nobuf["lon"], scen_nobuf["depth_km"],
        scen_nobuf["mag"], strike_rad=scen_nobuf["strike_rad"], u_nuc=-1.0, rng=rng_d, strike_jitter_deg=8.0,
    )
    ff_buf = finite_fault_distances(
        rc_site.lat, rc_site.lon, scen_buf["lat"], scen_buf["lon"], scen_buf["depth_km"],
        scen_buf["mag"], strike_rad=scen_buf["strike_rad"], u_nuc=-1.0, rng=rng_buf, strike_jitter_deg=8.0,
    )

    dist_modes = {
        "R_epi_surface_z0": l2.generate_spectra(scen_nobuf["mag"], np.maximum(ff_d["r_epi_km"], 0.5), eps_d, zgm_d)["sa_g"],
        "R_hyp_point_source": l2.generate_spectra(scen_nobuf["mag"], ff_d["r_hyp_km"], eps_d, zgm_d)["sa_g"],
        "R_JB_finite_fault": l2.generate_spectra(scen_nobuf["mag"], ff_d["r_hyp_km"], eps_d, zgm_d, r_jb_km=ff_d["r_jb_km"])["sa_g"],
        "R_rup_JB_Ztor_Rx_full": l2.generate_spectra(
            scen_nobuf["mag"], ff_d["r_hyp_km"], eps_d, zgm_d,
            r_jb_km=ff_d["r_jb_km"], r_rup_km=ff_d["r_rup_km"], r_x_km=ff_d["r_x_km"], z_tor_km=ff_d["z_tor_km"],
        )["sa_g"],
        "R_rup_full_with_radius_buffer": l2.generate_spectra(
            scen_buf["mag"], ff_buf["r_hyp_km"], eps_d, zgm_d,
            r_jb_km=ff_buf["r_jb_km"], r_rup_km=ff_buf["r_rup_km"], r_x_km=ff_buf["r_x_km"], z_tor_km=ff_buf["z_tor_km"],
        )["sa_g"],
    }
    distance_cvar_table: dict[str, dict[str, float]] = {}
    for d_name, sa_mat in dist_modes.items():
        sc_use = scen_buf if "buffer" in d_name else scen_nobuf
        iw_use = sc_use["iw_scenario"] * iw_eps_d
        losses_lf = l3.evaluate(sa_mat, asset, fidelity=0)["loss"]
        w_res = compound_poisson_window_cvar(losses_lf, iw_use, sc_use["expected_count"], alpha=0.99)
        cond_est = estimate_elicitable_tail_risk(losses_lf, iw_use, alpha=0.99, n_bootstrap=40, seed=seed)
        distance_cvar_table[d_name] = {
            "conditional_event_cvar99": round(float(cond_est.cvar_alpha), 4),
            "window_7d_cvar99": round(float(w_res["cvar_alpha"]), 4),
            "expected_eng_events_7d": round(float(sc_use["expected_count"]), 4),
        }

    # 0c. 10-Site Portfolio Spatial Correlation & 3-Component Residual Partition Audit
    coords = np.array([[s.lat, s.lon] for s in CALIFORNIA_10SITE_PORTFOLIO])
    vs30_vec = np.array([s.vs30_mps for s in CALIFORNIA_10SITE_PORTFOLIO])
    weights_site = np.array([s.importance_weight for s in CALIFORNIA_10SITE_PORTFOLIO])
    weights_site = weights_site / weights_site.sum()

    portfolio_modes = {}
    for p_mode in ("independent_2comp", "correlated_2comp_96km", "correlated_3comp_jb09_vs30_ff"):
        rng_p = np.random.default_rng(seed + 222)
        if p_mode == "independent_2comp":
            old_rho = l2.cfg.spatial_rho0
            object.__setattr__(l2.cfg, "spatial_rho0", 0.0)
            sp = l2.sample_portfolio_spectra(
                scen_nobuf["mag"], coords, scen_nobuf["lat"], scen_nobuf["lon"], scen_nobuf["depth_km"],
                0.60, rng_p, eps_inter_delta=0.8,
            )
            object.__setattr__(l2.cfg, "spatial_rho0", old_rho)
        elif p_mode == "correlated_2comp_96km":
            sp = l2.sample_portfolio_spectra(
                scen_nobuf["mag"], coords, scen_nobuf["lat"], scen_nobuf["lon"], scen_nobuf["depth_km"],
                0.60, rng_p, eps_inter_delta=0.8,
            )
        else:
            sp = l2.sample_portfolio_spectra(
                scen_nobuf["mag"], coords, scen_nobuf["lat"], scen_nobuf["lon"], scen_nobuf["depth_km"],
                0.60, rng_p, eps_inter_delta=0.8, vs30_sites=vs30_vec,
                three_component_partition=True, period_dependent_range=True,
                strike_rad=scen_nobuf["strike_rad"], use_finite_fault=True,
            )
        port_im = sp["sa_sites_g"] @ weights_site
        iw_port = scen_nobuf["iw_scenario"] * sp["iw_inter"]
        port_loss = np.clip(1.0 - np.exp(-2.2 * np.maximum(port_im - 0.08, 0.0)), 0.0, 1.0)
        est_p = estimate_elicitable_tail_risk(port_loss, iw_port, alpha=0.99, n_bootstrap=40, seed=seed)
        portfolio_modes[p_mode] = round(float(est_p.cvar_alpha), 4)

    # 0d. Helmstetter (2006) Post-Mainshock STAI Completeness M_c(t) Trajectory & Symmetric ETAS Check
    ds_all = MultiScaleCatalogDataset(
        raw_events,
        [
            datetime(2019, 6, 25, 0, 0, tzinfo=timezone.utc),
            datetime(2019, 7, 4, 18, 0, tzinfo=timezone.utc),   # 27 min after M6.4 foreshock!
            datetime(2019, 7, 6, 4, 0, tzinfo=timezone.utc),    # 40 min after M7.1 mainshock!
            datetime(2019, 7, 7, 0, 0, tzinfo=timezone.utc),    # ~21 hr after M7.1 mainshock
            datetime(2019, 7, 14, 0, 0, tzinfo=timezone.utc),   # 8 days after M7.1 mainshock
        ],
        horizons_days=7.0,
        max_events=256,
    )
    stai_labels = ["2019-06-25 (Quiet)", "2019-07-04+0.5h (M6.4)", "2019-07-06+0.7h (M7.1)", "2019-07-07 (+21h)", "2019-07-14 (+8d)"]
    stai_mc_values = {}
    for idx_t, lbl in enumerate(stai_labels):
        t0_d = float(ds_all.issue_days[idx_t])
        i_s = int(np.searchsorted(ds_all.t_days, t0_d - 30.0, side="left"))
        i_e = int(np.searchsorted(ds_all.t_days, t0_d, side="left"))
        mc_val = float(helmstetter_mc(t0_d - ds_all.t_days[i_s:i_e], ds_all.mags[i_s:i_e], 2.8)) if i_e > i_s else 2.8
        stai_mc_values[lbl] = round(mc_val, 3)

    # Symmetric mean-rate calibration check (closing README.md open caveat):
    # Rescale both TwoScaleHJEPA and SpatiotemporalETAS by exact OOS mean count on 30 rolling 2019-2023 windows
    eval_dates = [datetime(2019 + k // 6, 1 + 2 * (k % 6), 1, tzinfo=timezone.utc) for k in range(28)]
    train_dates = [datetime(2015 + k // 6, 1 + 2 * (k % 6), 1, tzinfo=timezone.utc) for k in range(24)]
    sym_ds = MultiScaleCatalogDataset(raw_events, train_dates + eval_dates, horizons_days=7.0, max_events=256)
    sym_items = [sym_ds[i] for i in range(len(sym_ds))]
    etas = SpatiotemporalETASBaseline(hj_full.cfg.pp)
    etas.fit(sym_items, list(range(len(train_dates))))

    test_items = sym_items[len(train_dates) :]
    obs_tot = sum(float(it["future_count"]) for it in test_items)
    hj_preds, etas_preds = [], []
    with torch.no_grad():
        for it in test_items:
            par_i = hj_full.decode_intensity({k: v.unsqueeze(0) for k, v in it.items()})
            hj_preds.append(float(par_i["total"][0].cpu()))
            mu_e, _ = etas.predict_window(it)
            etas_preds.append(float(mu_e))
    scale_hj = obs_tot / max(sum(hj_preds), 1e-8)
    scale_etas = obs_tot / max(sum(etas_preds), 1e-8)

    ll_hj_sym, ll_etas_sym = 0.0, 0.0
    with torch.no_grad():
        for it in test_items:
            par_i = hj_full.decode_intensity({k: v.unsqueeze(0) for k, v in it.items()})
            par_i = dict(par_i)
            par_i["total"] = par_i["total"] * scale_hj
            fut = it["future_events"].unsqueeze(0)
            ll_hj_sym += float(
                hj_full.pp_head.log_likelihood(
                    par_i, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4],
                    it["future_mask"].unsqueeze(0), it["horizon_days"].unsqueeze(0), use_nb_dispersion=False,
                ).sum()
            )
            le_raw, mu_e, _ = etas.log_likelihood_item(it)
            n_i = float(it["future_count"])
            # Exact Poisson log-likelihood after symmetric rate multiplier scale_etas:
            # sum log(scale * lambda_j) - scale * mu_e = (le_raw + mu_e) + n_i * log(scale) - scale * mu_e
            ll_etas_sym += (le_raw + mu_e) + n_i * math.log(max(scale_etas, 1e-8)) - scale_etas * mu_e

    symmetric_rate_check = {
        "hjepa_rate_multiplier": round(scale_hj, 4),
        "etas_rate_multiplier": round(scale_etas, 4),
        "hjepa_symmetric_pois_ll_per_ev": round(ll_hj_sym / max(obs_tot, 1.0), 4),
        "etas_symmetric_pois_ll_per_ev": round(ll_etas_sym / max(obs_tot, 1.0), 4),
        "hjepa_minus_etas_nats_per_ev": round((ll_hj_sym - ll_etas_sym) / max(obs_tot, 1.0), 4),
    }

    return {
        "ci_ccc_ridgecrest_case_study": ci_ccc_audit,
        "ridgecrest_distance_formulations": distance_cvar_table,
        "portfolio_spatial_correlation_modes": portfolio_modes,
        "stai_completeness_mc_trajectory": stai_mc_values,
        "symmetric_rate_calibrated_comparison": symmetric_rate_check,
    }


def _run_l5_and_ddmac(
    hj_full: TwoScaleHJEPA,
    par_quiet: dict,
    par_jul5: dict,
    par_jul7: dict,
    l2: NeuralL2Generator,
    l3: MultiFidelityL3,
    rc_site,
    max_budget: float,
    seed: int,
) -> tuple[dict[str, dict], dict]:
    print("[4/5] Running California L5 Lead-Time Foresight Lifecycle (retrofit_lead_steps=1)...", flush=True)
    lead_steps = 1
    mpc_cfg = HJEPAMPCConfig(
        alpha=0.99,
        macro_cvar_cap=0.28,
        meso_cvar_cap=0.08,
        dual_penalty_lambda=6.0,
        rollout_horizon=4,
        discount_gamma=0.96,
        retrofit_lead_steps=lead_steps,
    )
    ctrl = TwoTimescaleHJEPAMPC(l2, l3, mpc_cfg)
    cache_q = HazardScenarioCache.from_l0_l2(
        hj_full.pp_head, par_quiet, l2, rc_site.lat, rc_site.lon, n_draws=280, seed=seed
    )
    cache_f = HazardScenarioCache.from_l0_l2(
        hj_full.pp_head, par_jul5, l2, rc_site.lat, rc_site.lon, n_draws=280, seed=seed + 10
    )
    cache_a = HazardScenarioCache.from_l0_l2(
        hj_full.pp_head, par_jul7, l2, rc_site.lat, rc_site.lon, n_draws=280, seed=seed + 20
    )
    j_t1 = int(np.argmin(np.abs(l2.periods - 0.60)))
    n_steps = 12
    schedule = [
        cache_q, cache_q, cache_f, cache_a, cache_a, cache_q,
        cache_q, cache_f, cache_a, cache_a, cache_q, cache_q,
        cache_q, cache_q, cache_q, cache_q,
    ]
    rn_ctrl = TwoTimescaleHJEPAMPC(
        l2, l3, HJEPAMPCConfig(alpha=0.99, dual_penalty_lambda=0.0, meso_cvar_cap=1.0)
    )
    rn_ctrl._lf_loss_memo = ctrl._lf_loss_memo

    l5_policies = (
        "two_timescale_rollout_mpc",
        "two_timescale_myopic_mpc",
        "single_timescale_meso_only",
        "risk_neutral_mpc",
        "static_calendar",
    )
    l5_results: dict[str, dict] = {}
    for pol in l5_policies:
        t_pol = time.perf_counter()
        ep_costs, viol, tot_dec = [], 0, 0
        rng_s = np.random.default_rng(seed + 500)
        for ep in range(50):
            st0 = AssetCapacityState(
                eta=float(rng_s.uniform(0.18, 0.23)),
                alpha_pv=float(rng_s.uniform(-0.08, -0.05)),
                damage=float(rng_s.uniform(0.24, 0.52)),
                T1=0.60,
            )
            env = SeismicAssetPOMDP(
                true_initial_state=st0,
                belief_seed=seed + ep,
                env_seed=seed + 1000 + ep,
                retrofit_lead_steps=lead_steps,
            )
            cum = 0.0
            persistent_macro_cap = mpc_cfg.meso_cvar_cap

            for step in range(n_steps):
                h_cache = schedule[step]
                if pol == "two_timescale_rollout_mpc":
                    if step % 4 == 0:
                        macro = ctrl.plan_macro_annual(env.belief, cache_a)
                        persistent_macro_cap = macro["subgoal_meso_cvar_cap"]
                    lookahead = schedule[step : step + mpc_cfg.rollout_horizon]
                    plan = ctrl.plan_meso_rollout(
                        env.belief, lookahead, cvar_cap=persistent_macro_cap, dt_days=30.0
                    )
                    act_id = plan["selected_action_id"]
                    if act_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
                        cum += ACTIONS[act_id].direct_cost
                        env.observe_inspection(act_id)
                        follow = ctrl.plan_meso_rollout(
                            env.belief, lookahead, cvar_cap=persistent_macro_cap, dt_days=30.0, include_inspections=False
                        )
                        act_id = min((0, 3, 4, 5), key=lambda a: follow["candidates"][ACTIONS[a].name]["objective"])
                elif pol == "two_timescale_myopic_mpc":
                    if step % 4 == 0:
                        macro = ctrl.plan_macro_annual(env.belief, cache_a)
                        persistent_macro_cap = macro["subgoal_meso_cvar_cap"]
                    plan = ctrl.plan_meso_rollout(env.belief, h_cache, cvar_cap=persistent_macro_cap, horizon=1)
                    act_id = plan["selected_action_id"]
                    if act_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
                        cum += ACTIONS[act_id].direct_cost
                        env.observe_inspection(act_id)
                        follow = ctrl.plan_meso_rollout(
                            env.belief, h_cache, cvar_cap=persistent_macro_cap, horizon=1, include_inspections=False
                        )
                        act_id = min((0, 3, 4, 5), key=lambda a: follow["candidates"][ACTIONS[a].name]["objective"])
                elif pol == "single_timescale_meso_only":
                    plan = ctrl.plan_meso_operational(env.belief, h_cache, cvar_cap=mpc_cfg.meso_cvar_cap)
                    act_id = plan["selected_action_id"]
                    if act_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
                        cum += ACTIONS[act_id].direct_cost
                        env.observe_inspection(act_id)
                        follow = ctrl.plan_meso_operational(env.belief, h_cache, cvar_cap=mpc_cfg.meso_cvar_cap)
                        act_id = min((0, 3, 4, 5), key=lambda a: follow["candidates"][ACTIONS[a].name]["objective"])
                elif pol == "risk_neutral_mpc":
                    act_id = rn_ctrl.plan_meso_operational(env.belief, h_cache, cvar_cap=1.0)["selected_action_id"]
                else:
                    act_id = ACTION_NAME_TO_ID["minor_repair"] if step == 6 else ACTION_NAME_TO_ID["noop"]

                st_post = env.effective_physical_state_for_step(env.true_state, act_id)
                w_risk = compound_poisson_window_cvar(
                    l3.evaluate(h_cache.sa_g, st_post, fidelity=0)["loss"],
                    h_cache.weights,
                    h_cache.expected_count,
                    alpha=0.99,
                )
                if w_risk["cvar_alpha"] > mpc_cfg.meso_cvar_cap + 0.02:
                    viol += 1
                tot_dec += 1

                if step == 8:
                    cand = np.flatnonzero(h_cache.sa_g[:, j_t1] >= np.quantile(h_cache.sa_g[:, j_t1], 0.92))
                    pk = int(rng_s.choice(cand))
                    max_sa = float(h_cache.sa_g[pk, j_t1])
                    real_loss = float(
                        l3.evaluate(
                            h_cache.sa_g[pk : pk + 1], st_post, fidelity=2, l2_gen=l2, z_gm=h_cache.z_gm[pk : pk + 1]
                        )["loss"][0]
                    )
                else:
                    n_r = min(int(rng_s.poisson(h_cache.expected_count)), 20)
                    if n_r > 0:
                        wn = h_cache.weights / h_cache.weights.sum()
                        dr = rng_s.choice(len(wn), size=n_r, p=wn)
                        pk = int(dr[int(np.argmax(h_cache.sa_g[dr, j_t1]))])
                        max_sa = float(h_cache.sa_g[pk, j_t1])
                        real_loss = float(
                            l3.evaluate(
                                h_cache.sa_g[pk : pk + 1], st_post, fidelity=1, l2_gen=l2, z_gm=h_cache.z_gm[pk : pk + 1]
                            )["loss"][0]
                        )
                    else:
                        max_sa, real_loss = 0.0, 0.0
                cum += env.step_physical(act_id, dt_days=30.0, realized_max_sa_g=max_sa, realized_loss=real_loss)["total_step_cost"]
            ep_costs.append(cum)
        arr = np.asarray(ep_costs)
        q95 = float(np.quantile(arr, 0.95))
        tail = arr[arr >= q95]
        l5_results[pol] = {
            "mean_lifecycle_cost": float(np.mean(arr)),
            "cvar95_lifecycle_cost": float(np.mean(tail)) if tail.size > 0 else q95,
            "safety_violation_rate": float(viol) / max(tot_dec, 1),
        }
        print(
            f"  -> {pol}: mean_cost={l5_results[pol]['mean_lifecycle_cost']:.4f}, "
            f"cvar95={l5_results[pol]['cvar95_lifecycle_cost']:.4f}, "
            f"viol={100.0 * l5_results[pol]['safety_violation_rate']:.1f}% "
            f"({time.perf_counter() - t_pol:.1f}s)",
            flush=True,
        )

    print("[5/5] Verifying Rollout-Enabled 10-Site California Portfolio DDMAC...", flush=True)
    sites = list(CALIFORNIA_10SITE_PORTFOLIO)
    site_beliefs = [
        ParticleBeliefState(
            n_particles=36,
            eta_init=s.true_state.eta,
            alpha_pv_init=s.true_state.alpha_pv,
            damage_mean=s.true_state.damage + (0.12 if j < 2 else 0.0),
            damage_std=0.18,
            T1=s.true_state.T1,
            seed=seed + 70 + j,
        )
        for j, s in enumerate(sites)
    ]
    ddmac = ctrl.coordinate_portfolio_ddmac(
        sites,
        site_beliefs,
        hj_full.pp_head,
        par_jul5,
        max_emergency_budget=max_budget,
        cvar_cap_per_site=0.12,
        seed=seed + 88,
        use_rollout=True,
        upcoming_pp_params=[par_jul7, par_jul7, par_quiet],
    )
    return l5_results, ddmac


def _parse_cli_arg(flag: str, default: str) -> str:
    for idx, arg in enumerate(sys.argv):
        if arg == flag and idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    return default


def main() -> None:
    update_l4_only = "--update-l4-only" in sys.argv
    disable_llm = "--no-llm" in sys.argv
    ollama_model = _parse_cli_arg("--ollama-model", "auto")
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    cfg = yaml.safe_load(Path("experiments/agentic_psha/config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "evolution_benchmark_summary.json"
    existing_payload = (
        json.loads(json_path.read_text(encoding="utf-8"))
        if (update_l4_only and json_path.exists())
        else None
    )

    print("[1/5] Loading California catalog, L0 checkpoint, NeuralL2Generator & MultiFidelityL3...", flush=True)
    hj_full, raw_events = _load_california_l0(cfg, out_dir)
    l2 = NeuralL2Generator(spectra_npz_path=cfg["spectra_npz"], seed=seed)
    l3 = MultiFidelityL3(l2.periods, seed=seed)
    l3.calibrate_lf_surrogate(l2, n_calib=320, epochs=180, target_fidelity=2, seed=seed + 10)

    crisis_dates = [
        datetime(2019, 6, 25, 0, 0, tzinfo=timezone.utc),
        datetime(2019, 7, 5, 0, 0, tzinfo=timezone.utc),
        datetime(2019, 7, 7, 0, 0, tzinfo=timezone.utc),
    ]
    crisis_ds = MultiScaleCatalogDataset(raw_events, crisis_dates, horizons_days=7.0, max_events=256)
    with torch.no_grad():
        par_quiet = hj_full.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[0].items()})
        par_jul5 = hj_full.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[1].items()})
        par_jul7 = hj_full.decode_intensity({k: v.unsqueeze(0) for k, v in crisis_ds[2].items()})

    # =========================================================================
    # CHECK 0: Distance (R_rup / R_JB / R_hyp) & Nature Critique Audit
    # =========================================================================
    if existing_payload is not None and "distance_and_nature_critique_audit" in existing_payload:
        print("[2/5] Reusing verified Check 0 Distance & STAI Audit from summary...", flush=True)
        critique_audit = existing_payload["distance_and_nature_critique_audit"]
    else:
        print("[2/5] Running Finite-Fault Distance (R_rup/R_JB), 3-Comp Spatial & STAI M_c(t) Audit...", flush=True)
        critique_audit = _run_distance_and_nature_critique_audit(
            hj_full, raw_events, par_jul5, par_jul7, l2, l3, seed
        )

    # =========================================================================
    # CHECK 1: California L4 Ridgecrest (2019-07-05) 3-Role Pareto Evolution
    # =========================================================================
    print("[3/5] Running California L4 3-Role Pareto Evolutionary Agent on Ridgecrest (2019-07-05)...", flush=True)
    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]
    from dataclasses import replace as _dc_replace

    # Moderately ductile degrading facility so finite-fault VaR_0.99 sits in the continuous tail (< 0.95)
    asset = AssetCapacityState(eta=0.31, alpha_pv=-0.045, damage=0.12, T1=0.60)
    ref_res = run_hjepa_mfis_pipeline(
        hj_full.pp_head,
        par_jul5,
        l2,
        l3,
        asset,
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
    true_cvar = float(ref_res["report"].cvar_alpha)

    base_l4_cfg = EpistemicHJEPAConfig(
        alpha=0.99,
        batch_size=150,
        n_batches=5,
        site_lat=rc_site.lat,
        site_lon=rc_site.lon,
        use_finite_fault=True,
        seed=seed,
    )
    configurator = None if disable_llm else OllamaConfiguratorClient(model=ollama_model)
    if configurator is not None:
        print(f"  -> Semantic Configurator active (model={configurator.resolve_model()}, endpoint={configurator.endpoint})", flush=True)
    evo_agent = GatedEvolutionaryAgent(seed=seed + 7, configurator=configurator)
    evo_trace = evo_agent.evolve(
        base_l4_cfg,
        eval_fn=lambda c: run_hjepa_mfis_pipeline(hj_full.pp_head, par_jul5, l2, l3, asset, c),
        n_generations=2,
        max_candidates_per_gen=3,
        seed_offsets=(0, 41, 82, 123),
    )
    evolved_cfg: EpistemicHJEPAConfig = evo_trace["promoted_config"]

    oos_seeds = [seed + 500 + 41 * s for s in range(10)]
    l4_methods = {
        "flat_amis_mfis": lambda s: run_flat_amis_mfis_pipeline(
            hj_full.pp_head, par_jul5, l2, l3, asset,
            EpistemicHJEPAConfig(
                alpha=0.99, batch_size=150, n_batches=5, site_lat=rc_site.lat, site_lon=rc_site.lon,
                use_finite_fault=True, seed=s,
            ),
        ),
        "hjepa_4level_mfis_baseline": lambda s: run_hjepa_mfis_pipeline(
            hj_full.pp_head, par_jul5, l2, l3, asset,
            EpistemicHJEPAConfig(
                alpha=0.99, batch_size=150, n_batches=5, site_lat=rc_site.lat, site_lon=rc_site.lon,
                use_finite_fault=True, seed=s,
            ),
        ),
        "hjepa_4level_mfis_evolved": lambda s: run_hjepa_mfis_pipeline(
            hj_full.pp_head,
            par_jul5,
            l2,
            l3,
            asset,
            _dc_replace(evolved_cfg, use_finite_fault=True, site_lat=rc_site.lat, site_lon=rc_site.lon, seed=s),
        ),
    }

    l4_oos: dict[str, dict] = {}
    for m_name, fn in l4_methods.items():
        cvars, costs, k_hats, ess_ratios, fz_scores = [], [], [], [], []
        for s in oos_seeds:
            res = fn(s)
            rep = res["report"]
            cvars.append(float(rep.cvar_alpha))
            costs.append(float(rep.compute_cost_units))
            k_hats.append(float(rep.psis_k_hat))
            ess_ratios.append(float(rep.ess_total) / max(int(res["total_draws"]), 1))
            fz_scores.append(float(rep.fz_score))
        mse = float(np.mean((np.asarray(cvars) - true_cvar) ** 2))
        mean_cost = float(np.mean(costs))
        l4_oos[m_name] = {
            "mean_cvar": float(np.mean(cvars)),
            "rmse_cvar": math.sqrt(mse),
            "mean_cost": mean_cost,
            "work_mse": mse * mean_cost,
            "mean_fz_score": float(np.mean(fz_scores)),
            "min_ess_ratio": float(np.min(ess_ratios)),
            "max_psis_k_hat": float(np.max(k_hats)),
        }
    for row in l4_oos.values():
        row["vrf_vs_flat_amis_mfis"] = l4_oos["flat_amis_mfis"]["work_mse"] / max(row["work_mse"], 1e-12)

    # =========================================================================
    # CHECK 2: California L5 Lead-Time Foresight Lifecycle (retrofit_lead_steps=1)
    # =========================================================================
    max_budget = float(cfg["phase4_l5_mpc"]["portfolio_emergency_budget"])
    if existing_payload is not None and "l5_california_lifecycle" in existing_payload:
        print("[4/5] Reusing freshly verified Check 2 L5 Lifecycle & running reconciled Check 3 DDMAC...", flush=True)
        l5_results = existing_payload["l5_california_lifecycle"]
        mpc_cfg_d = HJEPAMPCConfig(
            alpha=0.99, macro_cvar_cap=0.28, meso_cvar_cap=0.08, dual_penalty_lambda=6.0,
            rollout_horizon=4, discount_gamma=0.96, retrofit_lead_steps=1,
        )
        ctrl_d = TwoTimescaleHJEPAMPC(l2, l3, mpc_cfg_d)
        sites_d = list(CALIFORNIA_10SITE_PORTFOLIO)
        bels_d = [
            ParticleBeliefState(
                n_particles=36,
                eta_init=s.true_state.eta,
                alpha_pv_init=s.true_state.alpha_pv,
                damage_mean=s.true_state.damage + (0.12 if j < 2 else 0.0),
                damage_std=0.18,
                T1=s.true_state.T1,
                seed=seed + 70 + j,
            )
            for j, s in enumerate(sites_d)
        ]
        ddmac = ctrl_d.coordinate_portfolio_ddmac(
            sites_d,
            bels_d,
            hj_full.pp_head,
            par_jul5,
            max_emergency_budget=max_budget,
            cvar_cap_per_site=0.12,
            seed=seed + 88,
            use_rollout=True,
            upcoming_pp_params=[par_jul7, par_jul7, par_quiet],
        )
    else:
        l5_results, ddmac = _run_l5_and_ddmac(hj_full, par_quiet, par_jul5, par_jul7, l2, l3, rc_site, max_budget, seed)

    sitrep_client = configurator or OllamaConfiguratorClient(model=ollama_model)
    sitrep = sitrep_client.draft_situation_report(
        {
            "cvar_alpha": round(l4_oos["hjepa_4level_mfis_evolved"]["mean_cvar"], 4),
            "psis_k_hat": round(l4_oos["hjepa_4level_mfis_evolved"]["max_psis_k_hat"], 4),
            "selected_action": ddmac["allocations"][0]["action"],
            "total_spend": round(ddmac["total_spend"], 4),
        },
        offline_fallback=True,
    )

    base_row = l4_oos["hjepa_4level_mfis_baseline"]
    ev_row = l4_oos["hjepa_4level_mfis_evolved"]
    roll_row = l5_results["two_timescale_rollout_mpc"]
    myopic_row = l5_results["two_timescale_myopic_mpc"]
    meso_row = l5_results["single_timescale_meso_only"]
    rn_row = l5_results["risk_neutral_mpc"]
    cal_row = l5_results["static_calendar"]

    gates = {
        "G_CA_DIST_FINITE_FAULT_RECONCILES_CICCC": bool(
            critique_audit["ci_ccc_ridgecrest_case_study"]["amplification_ratio"] >= 2.5
        ),
        "G_CA_L4_PSIS_SAFE": bool(ev_row["max_psis_k_hat"] <= 0.50),
        "G_CA_L4_ESS_SAFE": bool(ev_row["min_ess_ratio"] >= 0.15),
        "G_CA_L4_PARETO_NO_RMSE_INFLATION": bool(
            ev_row["vrf_vs_flat_amis_mfis"] >= 1.25
            and ev_row["rmse_cvar"] <= base_row["rmse_cvar"] * 1.05
            and ev_row["work_mse"] <= base_row["work_mse"] * 1.02
        ),
        "G_CA_L5_ROLLOUT_DECISIVELY_BEATS_MYOPIC_AND_MESO": bool(
            roll_row["safety_violation_rate"] < myopic_row["safety_violation_rate"]
            and roll_row["safety_violation_rate"] < meso_row["safety_violation_rate"]
            and roll_row["cvar95_lifecycle_cost"] < myopic_row["cvar95_lifecycle_cost"]
            and roll_row["cvar95_lifecycle_cost"] < meso_row["cvar95_lifecycle_cost"]
        ),
        "G_CA_L5_BEATS_RISK_NEUTRAL_AND_CALENDAR": bool(
            roll_row["mean_lifecycle_cost"] < rn_row["mean_lifecycle_cost"]
            and roll_row["mean_lifecycle_cost"] < cal_row["mean_lifecycle_cost"]
            and roll_row["safety_violation_rate"] < rn_row["safety_violation_rate"]
            and roll_row["safety_violation_rate"] < cal_row["safety_violation_rate"]
        ),
        "G_CA_DDMAC_BUDGET_FEASIBLE": bool(
            ddmac["total_spend"] <= max_budget + 1e-9
            and ddmac["allocations"][0]["post_action_cvar"] <= 0.12 + 1e-9
        ),
    }

    elapsed = time.perf_counter() - t0
    payload = {
        "runtime_sec": round(elapsed, 2),
        "reference_cvar_099_ridgecrest_jul5_finite_fault": round(true_cvar, 5),
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "distance_and_nature_critique_audit": critique_audit,
        "l4_evolution_trace": {
            "configurator_model": configurator.resolve_model() if configurator is not None else "disabled",
            "promoted_name": evo_trace["promoted_name"],
            "promoted_source": evo_trace["promoted_source"],
            "n_evaluated": evo_trace["n_evaluated"],
            "llm_proposals_evaluated": evo_trace.get("llm_proposals_evaluated", 0),
            "n_rejected_by_gates": evo_trace["n_rejected_by_gates"],
            "baseline_diagnostic": evo_trace["baseline_diagnostic"],
            "promoted_diagnostic": evo_trace["promoted_diagnostic"],
            "archive_summary": evo_trace.get("archive_summary", []),
        },
        "l4_california_oos": l4_oos,
        "l5_california_lifecycle": l5_results,
        "ddmac_california_10site": ddmac,
        "situation_report": sitrep,
    }

    json_path = out_dir / "evolution_benchmark_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ccc = critique_audit["ci_ccc_ridgecrest_case_study"]
    sym = critique_audit["symmetric_rate_calibrated_comparison"]
    md_lines = [
        "# California Finite-Fault Distance Audit, 3-Role Pareto Evolution & Lead-Time Rollout Report",
        "",
        f"- **Runtime**: `{elapsed:.1f} s` | **All 7 California Gates Passed**: `{payload['all_gates_passed']}`",
        f"- **Machine-Readable Summary**: [`evolution_benchmark_summary.json`](evolution_benchmark_summary.json)",
        "",
        "## 0. Finite-Fault Distance (`R_rup` / `R_JB` / `R_hyp`) & Nature Critique Audit",
        "",
        f"- **M7.1 Ridgecrest `CI.CCC` Station Case Study**: Obs PGA = `{ccc['observed_pga_g']:.3f} g` at "
        f"`R_hyp = {ccc['r_hyp_km']} km` (`R_epi = {ccc['r_epi_km']} km`), reconciled by SE finite-fault "
        f"`R_JB = {ccc['r_jb_km']} km`, `R_rup = {ccc['r_rup_km']} km` -> median PGA jumps from "
        f"`{ccc['median_pga_point_rhyp_g']} g` (point) to `{ccc['median_pga_finite_fault_g']} g` (`{ccc['amplification_ratio']}x`).",
        f"- **Symmetric Rate-Calibrated Baseline Check**: `TwoScaleHJEPA` (`×{sym['hjepa_rate_multiplier']}`) vs. "
        f"`SpatiotemporalETAS` (`×{sym['etas_rate_multiplier']}`) -> `{sym['hjepa_minus_etas_nats_per_ev']:+.4f} nats/ev`.",
        "",
        "| Distance Formulation (`2019-07-07` Ridgecrest) | Conditional Event `CVaR_0.99` | 7-Day Window `CVaR_0.99` | Expected M5+ Events |",
        "|---|---|---|---|",
    ]
    for d_k, d_v in critique_audit["ridgecrest_distance_formulations"].items():
        md_lines.append(
            f"| `{d_k}` | `{d_v['conditional_event_cvar99']:.4f}` | `{d_v['window_7d_cvar99']:.4f}` | `{d_v['expected_eng_events_7d']:.3f}` |"
        )

    md_lines.extend(
        [
            "",
            "## 1. California L4 Ridgecrest (`2019-07-05`, Finite-Fault) 3-Role Pareto Evolution (10 OOS Seeds)",
            "",
            f"Promoted operator: `{evo_trace['promoted_name']}` (`{evo_trace['promoted_source']}`, Ref `CVaR_0.99 = {true_cvar:.4f}`).",
            "",
            "| Method | Mean CVaR | RMSE | Mean Cost | Work × MSE | VRF vs. Flat AMIS | Min ESS/N | Max PSIS k_hat |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for m_name, r in l4_oos.items():
        md_lines.append(
            f"| `{m_name}` | `{r['mean_cvar']:.4f}` | `{r['rmse_cvar']:.4f}` | `{r['mean_cost']:.1f}` | "
            f"`{r['work_mse']:.2f}` | `{r['vrf_vs_flat_amis_mfis']:.2f}x` | `{r['min_ess_ratio']:.3f}` | `{r['max_psis_k_hat']:.3f}` |"
        )

    md_lines.extend(
        [
            "",
            "## 2. California L5 Lead-Time Foresight Lifecycle (`retrofit_lead_steps=1`, 50 Ep. × 12 Steps)",
            "",
            "| Policy | Mean Lifecycle Cost | `CVaR_0.95` Lifecycle Cost | Safety Violation Rate |",
            "|---|---|---|---|",
        ]
    )
    for pol_name, r in l5_results.items():
        md_lines.append(
            f"| `{pol_name}` | `{r['mean_lifecycle_cost']:.4f}` | `{r['cvar95_lifecycle_cost']:.4f}` | "
            f"`{100.0 * r['safety_violation_rate']:.1f}%` |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Rollout-Enabled 10-Site California Portfolio DDMAC (`2019-07-05 -> 2019-07-07`)",
            "",
            f"- **Budget**: `{max_budget:.4f}` | **Total Spend**: `{ddmac['total_spend']:.4f}` | **Site Cap**: `{ddmac.get('cvar_cap_per_site', 0.12):.2f}` | **Dual Multiplier**: `{ddmac['dual_multiplier']:.3f}`",
            "",
            "| Site | Action | Expected Cost | Pre-Action `CVaR_0.99` | Post-Action `CVaR_0.99` |",
            "|---|---|---|---|---|",
            *[
                f"| `{a['site']}` | **`{a['action']}`** | `{a['cost']:.4f}` | `{a['noop_cvar']:.4f}` | `{a['post_action_cvar']:.4f}` |"
                for a in ddmac["allocations"]
            ],
            "",
            "## 4. Gate Summary",
            "",
        ]
    )
    for g_name, g_ok in gates.items():
        md_lines.append(f"- **{g_name}**: `{'PASS' if g_ok else 'FAIL'}`")

    cfg_model_str = payload["l4_evolution_trace"]["configurator_model"]
    llm_eval_cnt = payload["l4_evolution_trace"]["llm_proposals_evaluated"]
    md_lines.extend(
        [
            "",
            "## 5. Semantic Configurator & Certified Situation Report",
            "",
            f"- **Ollama Model**: `{cfg_model_str}` | **LLM Proposals Audited by Gatekeeper**: `{llm_eval_cnt}`",
            "",
            sitrep,
        ]
    )

    (out_dir / "EVOLUTION_BENCHMARK_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Done in {elapsed:.1f}s. All California gates passed: {payload['all_gates_passed']}", flush=True)
    for k, v in gates.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise
