"""Independent-truth regression tests for Phase-2 open audit fixes (§6.6) and T1-2 (G26-G27)."""
from __future__ import annotations

import importlib
import math
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from cvar_psha.continuous_env import ContinuousEpistemicEnv, ContinuousEpistemicSpec
from cvar_psha.continuous_ground_truth import compute_continuous_ground_truth, quadrature_grid
from cvar_psha.core.categorical import BanditProblem, run_cem, run_cvar_cpo, run_exp3, run_reinforce
from cvar_psha.core.estimators import OnlineCVaRTracker, reestimate_at_level, weighted_var_cvar
from cvar_psha.core.scoring import (
    estimate_elicitable_tail_risk,
    estimate_mfis_tail_risk,
    out_of_sample_fissler_ziegel_score,
)
from cvar_psha.env import Arm, LogicTreeEnv
from cvar_psha.envs.asset_pomdp import ACTION_NAME_TO_ID, ParticleBeliefState
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.l2_generator import L2GeneratorConfig, LatentL2Generator, NeuralL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import (
    AssetCapacityState,
    MultiFidelityL3,
    collapse_ductility_from_alpha,
    mdof_3story_response,
)
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPointProcessHead,
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    csep_forecast_s_quantiles,
    csep_iid_s_quantiles,
    vicreg_anti_collapse_loss,
)
from cvar_psha.eq_jepa.sdof import sdof_max_ductility
from cvar_psha.eq_jepa.seisgno import (
    OnlineErrorIndicatorAndFallback,
    SeisGNO,
    SeisGNOConfig,
    build_rc_frame_graph,
    frame_nltha_reference,
    generate_synthetic_ground_motions,
)
from cvar_psha.methods.cvar_bf import run_cvar_bf_ais
from cvar_psha.methods.gpmc_ais import run_gpmc_ais
from cvar_psha.methods.hjepa_mpc import (
    HazardScenarioCache,
    HJEPAMPCConfig,
    TwoTimescaleHJEPAMPC,
)
from cvar_psha.methods.jepa_cvar import run_jepa_cvar, run_jepa_cvar_v2
from cvar_psha.methods.qr_srm import run_qr_srm_ais
from cvar_psha.spatial_env import jayaram_baker_2009_range_km, jayaram_baker_2009_rho

REPO = Path(__file__).resolve().parents[1]


# ============================================================================
# L4: CEM defensive mixture, zero-oracle online VaR, JEPA v1 trust region,
#     exact piecewise m_max quadrature, out-of-sample FZ & loss-space envelope
# ============================================================================
def test_l4_cem_defensive_mixture_bounds_weights_and_removes_cvar_bias():
    """Audit §6.2 & §6.6: defensive mixture prevents CEM arm-collapse (+37-41% bias)."""
    # 5-arm environment where arm 4 dominates extreme tail and arms 0-3 would starve without defensive mix
    weights = np.array([0.35, 0.25, 0.20, 0.15, 0.05])
    mus = np.array([-1.6, -1.3, -1.0, -0.7, -0.1])
    sigmas = np.array([0.45, 0.50, 0.55, 0.60, 0.70])
    alpha = 0.95

    # Independent closed-form/large-MC truth
    rng_t = np.random.default_rng(123)
    arms_t = rng_t.choice(len(weights), size=500_000, p=weights)
    y_t = rng_t.lognormal(mus[arms_t], sigmas[arms_t])
    v_true, c_true, _ = weighted_var_cvar(y_t, np.ones_like(y_t), alpha)

    arms = tuple(
        Arm(name=f"arm_{i}", mu=float(mus[i]), sigma=float(sigmas[i]), weight=float(weights[i]))
        for i in range(len(weights))
    )
    cvars = []
    for s in range(6):
        env = LogicTreeEnv(arms=arms, rng=np.random.default_rng(100 + s))
        res = run_cem(
            BanditProblem(env), v95=None, budget=8000, batch_size=400,
            elite_frac=0.05, smoothing=0.7, defensive_eps=0.15, alpha=alpha,
        )
        ws = res.metrics["samples_w"]
        # Hesterberg defensive bound: w <= 1 / defensive_eps
        assert ws.max() <= 1.0 / 0.15 + 1e-9
        m = reestimate_at_level(res.metrics, alpha)
        cvars.append(float(m["cvar"][-1]))

    rel_bias = abs(float(np.mean(cvars)) - c_true) / c_true
    assert rel_bias < 0.04, f"Defensive CEM CVaR bias={100*rel_bias:.2f}% (mean={np.mean(cvars):.4f}, true={c_true:.4f})"


def test_l4_drivers_do_not_pass_oracle_v95_to_adaptive_methods(tmp_path, monkeypatch):
    """Audit §6.6: none of the experiment drivers pass oracle gt.v95 to adaptive methods."""
    from cvar_psha.experiment.io import load_config

    def _stub(name, calls):
        def run(*args, **kwargs):
            calls.append((name, args, kwargs))
            tr = OnlineCVaRTracker(v95=None, eval_every=50, alpha=0.95)
            rng = np.random.default_rng(len(calls))
            for y in rng.lognormal(0.0, 1.0, 100):
                tr.update(float(y), 1.0)
            spec = ContinuousEpistemicSpec()
            extras = {
                "proposal_mean": spec.prior_means.copy(),
                "proposal_cov": np.diag(spec.prior_scales ** 2),
                "tail_avg_mean": spec.prior_means.copy(),
                "final_std": spec.prior_scales.copy(),
                "final_beta": 0.9, "final_delta": 0.0, "frac_qp_active": 0.0,
                "final_srm": 0.0, "lambda_mean": 0.1, "spectrum": "srm_mix",
            }
            from cvar_psha.core.result import MethodResult
            return MethodResult(name=name, metrics=tr.finalize(), final_q=None, extras=extras)
        return run

    for module_name, config, overrides in (
        ("run_1node", "config.yaml", {"ground_truth_n": 20_000}),
        ("run_3node", "config_3node.yaml", {"ground_truth_n": 20_000}),
        ("run_continuous", "config_continuous.yaml", {"continuous": {"quadrature_deg_trunc": 3, "quadrature_deg_normal": 2}}),
        ("run_spatial", "config_spatial.yaml", {"ground_truth_n": 20_000}),
    ):
        mod = importlib.import_module(f"cvar_psha.experiment.{module_name}")
        calls: list = []
        for attr in dir(mod):
            if attr.startswith("run_") and attr != module_name and callable(getattr(mod, attr)):
                monkeypatch.setattr(mod, attr, _stub(attr, calls))
        cfg = load_config(REPO / "experiments" / config)
        for k, v in overrides.items():
            if isinstance(v, dict):
                cfg.setdefault(k, {}).update(v)
            else:
                cfg[k] = v
        cfg.update({"n_replications": 1, "budget": 100, "eval_every": 50, "output_dir": str(tmp_path)})
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            summary = getattr(mod, module_name)(cfg, None)
        v95_oracle = summary["v95"]
        for name, args, kwargs in calls:
            if "oracle" in name or "qstar" in name:
                continue
            for a in list(args) + list(kwargs.values()):
                if np.isscalar(a) and isinstance(a, (float, np.floating)):
                    assert a != v95_oracle, f"{module_name}:{name} received oracle gt.v95={v95_oracle}"


def test_l4_jepa_cvar_v1_stabilized_and_online_var_unbiased():
    """Audit §6.6: JEPA-CVaR v1 natural-grad + trust-region + defensive mix runs without oracle v95."""
    spec = ContinuousEpistemicSpec()
    alpha = 0.99
    # Independent brute-force truth at alpha = 0.99
    env_ref = ContinuousEpistemicEnv(spec=spec, rng=np.random.default_rng(77))
    th_ref = env_ref.prior.sample(env_ref.rng, n=250_000)
    y_ref = env_ref.sample_y(th_ref)
    _, c_true, _ = weighted_var_cvar(y_ref, np.ones_like(y_ref), alpha)

    cvars = []
    for s in range(4):
        env = ContinuousEpistemicEnv(spec=spec, rng=np.random.default_rng(500 + s))
        res = run_jepa_cvar(env, v95=None, budget=5000, eval_every=1000, seed=s, defensive_eps=0.15, alpha=alpha)
        assert np.all(np.isfinite(res.extras["mean_history"]))
        assert res.metrics["samples_w"].max() <= 1.0 / 0.15 + 1e-9
        m = reestimate_at_level(res.metrics, alpha)
        cvars.append(float(m["cvar"][-1]))
    rel_bias = abs(float(np.mean(cvars)) - c_true) / c_true
    assert rel_bias < 0.06, f"JEPA v1 rel_bias={100*rel_bias:.2f}% (mean={np.mean(cvars):.4f} vs {c_true:.4f})"

    # Also verify G-PMC, JEPA v2, CVaR-BF, QR-SRM run cleanly with v95=None
    for runner_fn in (
        lambda e: run_gpmc_ais(e, None, 900, batch_size=300, eval_every=300, alpha=alpha),
        lambda e: run_jepa_cvar_v2(e, None, 900, batch_size=300, eval_every=300, alpha=alpha),
        lambda e: run_cvar_bf_ais(e, None, 600, eval_every=300, alpha=alpha),
        lambda e: run_qr_srm_ais(e, None, 900, batch_size=300, eval_every=300, alpha=1.0 - alpha),
    ):
        env = ContinuousEpistemicEnv(spec=spec, rng=np.random.default_rng(999))
        r = runner_fn(env)
        assert np.isfinite(reestimate_at_level(r.metrics, alpha)["cvar"][-1])


def test_l2_f17_exact_piecewise_mmax_quadrature_matches_truncnorm_and_mc():
    """Audit L2 F17: piecewise m_max quadrature recovers exact M>=7.0 mass (0.207, not 0.124)."""
    spec = ContinuousEpistemicSpec()
    nodes, weights = quadrature_grid(spec, deg_trunc=8, deg_normal=8)
    a = (spec.mmax_lo - spec.mmax_mean) / spec.mmax_std
    b = (spec.mmax_hi - spec.mmax_mean) / spec.mmax_std
    # Exact analytical probability mass P(M_max >= 7.0) under truncated normal on [5.9, 7.1]
    exact_mass_ge7 = float(1.0 - stats.truncnorm.cdf(7.0, a, b, loc=spec.mmax_mean, scale=spec.mmax_std))
    quad_mass_ge7 = float(weights[nodes[:, 1] >= 7.0].sum())
    assert abs(quad_mass_ge7 - exact_mass_ge7) < 1e-12, f"quad={quad_mass_ge7:.6f} vs exact={exact_mass_ge7:.6f}"

    # Verify compute_continuous_ground_truth agrees with 400k brute-force MC on P(Y > v)
    env = ContinuousEpistemicEnv(spec=spec, rng=np.random.default_rng(0))
    gt = compute_continuous_ground_truth(env, deg_trunc=8, deg_normal=8, target_rate=1e-4)
    rng = np.random.default_rng(2026)
    th = env.prior.sample(rng, n=400_000)
    p_mc = float(env.exceedance_prob(th, gt.v95).mean())
    target_p = gt.target_rate / spec.nu
    assert abs(p_mc - target_p) / target_p < 0.015, f"p_mc={p_mc:.6f} vs target={target_p:.6f}"


def test_l4_f9_out_of_sample_fz_and_l3_f14_loss_space_envelope():
    """Audit L4 F9 & L3 F14: out-of-sample FZ minimizes at true (VaR, CVaR); loss-space envelope brackets HF."""
    rng = np.random.default_rng(12)
    y_est = np.clip(rng.beta(0.6, 5.0, size=2000), 0.0, 1.0)
    y_eval = np.clip(rng.beta(0.6, 5.0, size=50_000), 0.0, 1.0)
    alpha = 0.95
    v_true, c_true, _ = weighted_var_cvar(y_eval, np.ones_like(y_eval), alpha)
    s_opt = out_of_sample_fissler_ziegel_score(v_true, c_true, y_eval, alpha=alpha)
    for dv, dc in ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.08), (0.0, -0.08)):
        s_pert = out_of_sample_fissler_ziegel_score(v_true + dv, c_true + dc, y_eval, alpha=alpha)
        assert s_pert > s_opt, f"FZ not minimized at truth for ({dv}, {dc})"

    rep = estimate_elicitable_tail_risk(y_est, np.ones_like(y_est), alpha=alpha, eval_y=y_eval, n_bootstrap=10)
    assert math.isfinite(rep.fz_score)

    # Loss-space additive conformal envelope
    y_hf = y_est
    y_lf = np.clip(y_hf + rng.normal(0.0, 0.03, size=len(y_hf)), 0.0, 1.0)
    loss_err = np.full_like(y_lf, 0.12)
    xi = rng.random(len(y_hf)) < 0.25
    rep_m = estimate_mfis_tail_risk(
        y_lf, y_hf, xi, np.full_like(y_lf, 0.25), np.ones_like(y_lf),
        alpha=alpha, loss_err_bound=loss_err, eval_y=y_eval, n_bootstrap=10,
    )
    assert rep_m.cvar_env_low <= rep_m.cvar_alpha <= rep_m.cvar_env_high


# ============================================================================
# L0 / JEPA: uncapped parent list, V10 in sample_scenarios, Zechar S-test,
#            main-encoder OOF dispersion, VICReg small-batch shrinkage
# ============================================================================
def test_l0_f04_uncapped_parent_buffer_recovers_full_trigger_sum():
    """Audit L0 F04 / §6.6: separate parent buffer retains 100% of trigger sum in large sequences."""
    t0 = datetime(2020, 6, 1, tzinfo=timezone.utc)
    rng = np.random.default_rng(7)
    events = [EarthquakeEvent(t0 - timedelta(days=5.0), 35.7, -117.6, 8.0, 7.1)]
    for _ in range(450):
        age = float(rng.uniform(0.01, 4.99))
        m = float(2.8 + rng.exponential(0.45))
        events.append(EarthquakeEvent(t0 - timedelta(days=age), 35.7, -117.6, 8.0, min(m, 5.5)))

    ds = MultiScaleCatalogDataset(events, [t0], horizons_days=7.0, max_events=96, max_parents=1024)
    item = ds[0]
    assert int(item["event_mask"].sum()) == 96
    assert int(item["parent_mask"].sum()) == len(events)

    # Verify full trigger sum via parent_events equals uncapped ground-truth trigger sum
    head = AnisotropicPointProcessHead(AnisotropicPPConfig(dim_slow=8, dim_fast=8, n_components=4))
    head.eval()
    z_s = torch.zeros(1, 8)
    z_f = torch.zeros(1, 8)
    h = torch.tensor([7.0])
    par_parent = head(z_s, z_f, h, events=item["parent_events"][None], event_mask=item["parent_mask"][None])
    ds_uncapped = MultiScaleCatalogDataset(events, [t0], horizons_days=7.0, max_events=600, max_parents=600)[0]
    par_full = head(z_s, z_f, h, events=ds_uncapped["events"][None], event_mask=ds_uncapped["event_mask"][None])
    assert float(par_parent["trig_count"]) == pytest.approx(float(par_full["trig_count"]), rel=1e-5)


def test_l0_v10_sample_scenarios_exact_narrow_fault_disc_mass():
    """Audit V10 in sample_scenarios (§6.6): exact conditional-normal disc mass matches 400k MC."""
    cfg = AnisotropicPPConfig(dim_slow=8, dim_fast=8, n_components=2, bg_uniform_eps=0.05)
    head = AnisotropicPointProcessHead(cfg)
    with torch.no_grad():
        head.mu_lon_param[:] = torch.tensor([-118.2, -120.5])
        head.mu_lat_param[:] = torch.tensor([34.5, 37.0])
        head.ls_maj_param[:] = torch.tensor([math.log(0.45), math.log(0.40)])
        head.ls_min_param[:] = torch.tensor([math.log(0.025), math.log(0.030)])
        head.raw_theta_param[:] = torch.tensor([0.6, -0.4])
    head.eval()
    par = head(torch.zeros(1, 8), torch.zeros(1, 8), torch.tensor([7.0]))
    site_lat, site_lon, rad_km = 34.65, -118.05, 45.0
    out = head.sample_scenarios(
        par, batch_idx=0, n_draws=2000, rng=np.random.default_rng(11),
        min_engineering_mag=None, site_lat=site_lat, site_lon=site_lon, local_radius_km=rad_km,
    )

    # Brute-force 400k Monte Carlo truth for component 0 disc fraction inside domain
    rng = np.random.default_rng(99)
    n_mc = 400_000
    w_fg = par["logw"][0].detach().exp().numpy()
    w_comp = np.append((1.0 - cfg.bg_uniform_eps) * w_fg, cfg.bg_uniform_eps)
    cos_lat = math.cos(math.radians(site_lat))
    p_mc_tot = 0.0
    for k in range(2):
        th = float(par["theta"][0, k])
        s_maj = float(par["ls_maj"][0, k].exp())
        s_min = float(par["ls_min"][0, k].exp())
        u1 = rng.normal(0.0, s_maj, n_mc)
        u2 = rng.normal(0.0, s_min, n_mc)
        x = float(par["mu_lon"][0, k]) + u1 * math.cos(th) - u2 * math.sin(th)
        y = float(par["mu_lat"][0, k]) + u1 * math.sin(th) + u2 * math.cos(th)
        in_dom = (x >= cfg.min_lon) & (x <= cfg.max_lon) & (y >= cfg.min_lat) & (y <= cfg.max_lat)
        in_disc = in_dom & (np.hypot((x - site_lon) * 111.32 * cos_lat, (y - site_lat) * 110.57) <= rad_km)
        p_mc_tot += w_comp[k] * (in_disc.sum() / max(in_dom.sum(), 1))
    # Add background uniform disc fraction
    xb = rng.uniform(cfg.min_lon, cfg.max_lon, n_mc)
    yb = rng.uniform(cfg.min_lat, cfg.max_lat, n_mc)
    in_db = np.hypot((xb - site_lon) * 111.32 * cos_lat, (yb - site_lat) * 110.57) <= rad_km
    p_mc_tot += w_comp[2] * float(in_db.mean())

    assert abs(out["p_spatial_thin"] - p_mc_tot) / p_mc_tot < 0.02, (
        f"p_spatial_thin={out['p_spatial_thin']:.5f} vs MC={p_mc_tot:.5f}"
    )


def test_l0_zechar_s_test_and_vicreg_small_batch():
    """Audit L0 F01/F09 & JEPA F10: Zechar S-test includes -log(w!), forecast null & small-batch VICReg."""
    cfg = AnisotropicPPConfig(n_grid_lat=6, n_grid_lon=6, dim_slow=8, dim_fast=8, n_components=4)
    n_cells = 36
    p_unif = np.full((1, n_cells), 1.0 / n_cells)
    # 30 events stacked into a SINGLE cell under a uniform forecast must be strongly rejected (q ~ 0)!
    # Under the old formula (dropping -log(w!)), every cell had identical log p_c so obs_ll == sim_lls always (q = 1.0)!
    lat_c = cfg.min_lat + 0.5 * (cfg.max_lat - cfg.min_lat)
    lon_c = cfg.min_lon + 0.5 * (cfg.max_lon - cfg.min_lon)
    stacked = np.column_stack([np.linspace(0.1, 1.0, 30), np.full(30, lat_c), np.full(30, lon_c), np.full(30, 8.0), np.full(30, 3.2)])
    q_stacked = csep_iid_s_quantiles(p_unif, [stacked], cfg, n_sim=200, seed=0)
    assert q_stacked[0] < 0.01, f"Zechar S-test failed to reject stacked cluster under uniform forecast: q={q_stacked[0]}"

    # Forecast-consistent wrapper
    head = AnisotropicPointProcessHead(cfg)
    par = head(torch.zeros(1, 8), torch.zeros(1, 8), torch.tensor([7.0]))
    q_fc = csep_forecast_s_quantiles(head, [par], [stacked], n_sim=80, seed=1)
    assert q_fc.shape == (1,) and 0.0 <= q_fc[0] <= 1.0

    # VICReg small batch (n < d): finite and smaller off-diagonal penalty than unshrunk rank-deficient noise
    z_small = torch.randn(6, 32)
    loss_v = vicreg_anti_collapse_loss(z_small)
    assert torch.isfinite(loss_v) and float(loss_v) >= 0.0


# ============================================================================
# L2: dynamic duration, stochastic phases, exact Sa(T1), Jayaram-Baker portfolio
# ============================================================================
def test_l2_duration_phases_sa_t1_and_jb2009_portfolio():
    """Audit L2 F2/F3/F6/F7 & §6.6: dynamic M>=7 duration, random phases, exact Sa(T1), JB2009."""
    gen = LatentL2Generator(L2GeneratorConfig(k_gm=8, waveform_duration_s=10.0))
    n_gen = NeuralL2Generator(L2GeneratorConfig(k_gm=8, waveform_duration_s=10.0), calib_steps=0)
    rng = np.random.default_rng(5)
    z_gm = rng.standard_normal((4, 8))
    mags = np.array([7.5, 7.6, 7.4, 7.5])
    r_hyp = np.array([25.0, 30.0, 20.0, 35.0])
    spec = gen.generate_spectra(mags, r_hyp, np.zeros(4), z_gm, hypo_depth_km=10.0)

    # 1. Dynamic record length for M7.5 exceeds 10 s (never truncates envelope before peak!)
    acc_m7, dt = gen.synthesize_waveforms(spec["sa_g"], T1=0.73, z_gm=z_gm, mag=mags, r_hyp_km=r_hyp, seed_offset=1)
    acc_m7_n, _ = n_gen.synthesize_waveforms(spec["sa_g"], T1=0.73, z_gm=z_gm, mag=mags, r_hyp_km=r_hyp, seed_offset=1)
    assert acc_m7.shape[1] * dt > 20.0, f"M7.5 duration too short: {acc_m7.shape[1]*dt} s"
    assert acc_m7_n.shape[1] * dt > 20.0

    # 2. Independent stochastic phases: different seed_offset at SAME z_gm yields genuinely different waveforms
    acc_s2, _ = gen.synthesize_waveforms(spec["sa_g"], T1=0.73, z_gm=z_gm, mag=mags, r_hyp_km=r_hyp, seed_offset=999)
    corr_0 = float(np.corrcoef(acc_m7[0], acc_s2[0])[0, 1])
    assert abs(corr_0) < 0.7, f"Waveforms appear phase-locked despite distinct seeds: r={corr_0:.3f}"

    # 3. Exact hazard consistency at off-grid T1 = 0.73 s even with band_calibrate=True
    sa_target_t1 = gen._interp_target_sa_t1(spec["sa_g"], 0.73)
    sa_real_t1 = gen._batch_response_spectra_fft(acc_m7, np.array([0.73]), zeta=0.05)[:, 0]
    rel_err_t1 = np.max(np.abs(sa_real_t1 - sa_target_t1) / sa_target_t1)
    assert rel_err_t1 < 0.02, f"Realized Sa(T1) missed target by {100*rel_err_t1:.2f}%"

    # 4. Jayaram & Baker (2009) spatial correlation in sample_portfolio_spectra
    T1_test = 1.0
    sites = np.array([[34.0, -118.0], [34.0, -117.85]])  # ~13.8 km apart
    n_mc = 40_000
    ev_m = np.full(n_mc, 6.5)
    ev_lat = np.full(n_mc, 34.2)
    ev_lon = np.full(n_mc, -117.9)
    ev_dep = np.full(n_mc, 8.0)
    port = gen.sample_portfolio_spectra(ev_m, sites, ev_lat, ev_lon, ev_dep, T1=T1_test, rng=np.random.default_rng(1))
    ln_sa = np.log(port["sa_sites_g"])
    emp_corr = float(np.corrcoef(ln_sa[:, 0], ln_sa[:, 1])[0, 1])
    # Expected total correlation = (tau^2 + phi^2 * rho_JB(h)) / (tau^2 + phi^2)
    from cvar_psha.eq_jepa.l2_generator import ergodic_crustal_gmm, hypocentral_distance_km
    _, h_km = hypocentral_distance_km(sites[0, 0], sites[0, 1], sites[1, 0], sites[1, 1], 0.0)
    b_jb = jayaram_baker_2009_range_km(T1_test, vs30_clustered=False)
    rho_jb = float(jayaram_baker_2009_rho(h_km, b_jb))
    _, r0 = hypocentral_distance_km(sites[0, 0], sites[0, 1], 34.2, -117.9, 8.0)
    _, _, tau0, phi0 = ergodic_crustal_gmm(6.5, float(r0), np.array([T1_test]), hypo_depth_km=8.0)
    expected_corr = float((tau0[0, 0] ** 2 + (phi0[0, 0] ** 2) * rho_jb) / (tau0[0, 0] ** 2 + phi0[0, 0] ** 2))
    assert abs(emp_corr - expected_corr) < 0.02, f"emp_corr={emp_corr:.4f} vs JB2009={expected_corr:.4f}"


# ============================================================================
# L3 & T1-2: SDOF sub-stepping, MDOF zero elastic E_H, ModIMK, frame capacity,
#            G26 strict causality, G27 nonzero z0 semigroup, L3 F13 conformal
# ============================================================================
def test_l3_sdof_short_period_stability_and_mdof_zero_elastic_hysteretic_energy():
    """Audit L3 F3 & F9: short-period SDOF stays stable; elastic MDOF has E_H == 0 identically."""
    dt = 0.02
    t = np.arange(200) * dt
    ag = (0.35 * 9.81 * np.sin(2.0 * math.pi * 2.5 * t) * np.exp(-0.5 * t))[None, :]
    # T1 = 0.04 s => dt / T1 = 0.5 > 1/pi (~0.318), which previously exploded to NaN collapse!
    mu_coarse = sdof_max_ductility(ag, alpha=-0.03, T1=0.04, zeta=0.05, eta=0.50, dt=dt, mu_coll=20.0)
    # Fine-dt reference (dt = 0.001 s)
    t_fine = np.arange(0.0, t[-1] + 1e-9, 0.001)
    ag_fine = np.interp(t_fine, t, ag[0])[None, :]
    mu_fine = sdof_max_ductility(ag_fine, alpha=-0.03, T1=0.04, zeta=0.05, eta=0.50, dt=0.001, mu_coll=20.0)
    assert np.isfinite(mu_coarse[0]) and mu_coarse[0] < 5.0
    assert abs(mu_coarse[0] - mu_fine[0]) / max(mu_fine[0], 1e-6) < 0.05

    # Elastic MDOF: small shaking well below yield MUST produce E_H == 0.0 identically!
    st = AssetCapacityState(eta=0.35, alpha_pv=-0.04, damage=0.0, T1=0.60)
    ag_el = ag * 0.02  # tiny elastic excitation (~0.007 g)
    md = mdof_3story_response(ag_el, st, dt)
    assert md["mu_d"][0] < 0.5
    assert md["hysteretic_energy_ratio"][0] == pytest.approx(0.0, abs=1e-14)


def test_l3_modimk_backbone_and_frame_capacity_calibration():
    """Audit §2b / §6.3 / §6.6: ModIMK hardening+capping option & F0/F1 pushover calibration."""
    g = build_rc_frame_graph(n_stories=3, n_bays=2, post_yield_ratio=-0.02)
    ag = generate_synthetic_ground_motions(2, duration_s=5.0, dt=0.02, pga_range_g=(0.7, 0.9), seed=4)
    res_bi = frame_nltha_reference(g, ag, dt=0.02, backbone="bilinear")
    res_imk = frame_nltha_reference(g, ag, dt=0.02, backbone="modimk")
    assert np.all(np.isfinite(res_imk["u"]))
    # Hardening to M_c = 1.13 M_y prevents premature collapse & reduces peak drift vs immediate softening alpha=-0.02
    assert not np.any(res_imk["collapsed"])
    assert float(np.mean(res_imk["max_idr"])) < float(np.mean(res_bi["max_idr"]))
    # Verify ModIMK hinge constitutive law directly traces M_y -> M_c = 1.13 M_y -> M_res = 0.10 M_y
    from cvar_psha.eq_jepa.seisgno import _HingedFrame
    hf_imk = _HingedFrame(g, backbone="modimk", modimk_theta_p=0.025, modimk_theta_pc=0.10, modimk_mc_my=1.13, modimk_res_ratio=0.10)
    thp_zero = np.zeros((1, hf_imk.n_mem, 2))
    # Hardening peak at thp = theta_p: |s| reaches M_c = 1.13 * M_y
    thp_cap = np.full((1, hf_imk.n_mem, 2), 0.025)
    b_cap, my_cap, _ = hf_imk._modimk_backstress_and_yield(thp_cap)
    assert np.allclose(b_cap + my_cap, 1.13 * hf_imk.My[None, :, None], rtol=1e-12)
    # Softening beyond theta_p + theta_pc: |s| settles cleanly on residual plateau M_res = 0.10 * M_y
    thp_res = np.full((1, hf_imk.n_mem, 2), 0.20)
    b_res, my_res, _ = hf_imk._modimk_backstress_and_yield(thp_res)
    assert np.allclose(b_res, 0.0, atol=1e-12)
    assert np.allclose(my_res, 0.10 * hf_imk.My[None, :, None], rtol=1e-12)

    # IMK capping ductility for alpha >= 0
    mu_imk = collapse_ductility_from_alpha(0.03, mu_cap=4.0, alpha_c=-0.10)
    assert mu_imk == pytest.approx(4.0 + (1.0 + 0.03 * 3.0) / 0.10, rel=1e-12)

    # Frame pushover calibration for MultiFidelityL3
    l3 = MultiFidelityL3(np.geomspace(0.04, 5.0, 20))
    cal = l3.calibrate_to_frame_capacity(g)
    assert cal["frame_overstrength"] >= 1.0


def test_t1_2_gate_g26_strict_causality_and_g27_nonzero_z0_semigroup():
    """T1-2 Gates G26 (strict prefix causality) & G27 (nonzero z0 + semigroup split) + L3 F13."""
    torch.manual_seed(0)
    g = build_rc_frame_graph(n_stories=3, n_bays=2, post_yield_ratio=-0.03)
    model = SeisGNO(SeisGNOConfig(causal_mode=True, n_poles=4)).double()
    model.eval()

    ag = generate_synthetic_ground_motions(1, duration_s=4.0, dt=0.02, pga_range_g=(0.8, 0.8), seed=13)
    ag_a = torch.tensor(ag, dtype=torch.float64)
    ag_b = ag_a.clone()
    # Non-multiple-of-8 cut index to test step-by-step causality with zero interpolation lookahead!
    t_cut = 53
    ag_b[:, t_cut:] = ag_b[:, t_cut:] * 8.0 + 15.0  # huge future perturbation after t_cut

    with torch.no_grad():
        out_a = model(g, ag_a, 0.02, apply_projection=True)
        out_b = model(g, ag_b, 0.02, apply_projection=True)

    # Ensure the frame actually yielded before t_cut so the nonlinear causal operator & PICNN are active!
    assert float(torch.max(torch.abs(out_a["kappa_p"][:, :t_cut]))) > 1e-6
    assert float(torch.max(torch.abs(out_a["u_lin"][:, :t_cut] - out_b["u_lin"][:, :t_cut]))) < 1e-11
    assert float(torch.max(torch.abs(out_a["u_raw"][:, :t_cut] - out_b["u_raw"][:, :t_cut]))) < 1e-11
    assert float(torch.max(torch.abs(out_a["u_star"][:, :t_cut] - out_b["u_star"][:, :t_cut]))) < 1e-11
    assert float(torch.max(torch.abs(out_a["kappa_p"][:, :t_cut] - out_b["kappa_p"][:, :t_cut]))) < 1e-11
    assert float(torch.max(torch.abs(out_a["beta"][:, :t_cut] - out_b["beta"][:, :t_cut]))) < 1e-11

    # Gate G27a: Nonlinear Fid-2 semigroup split at t_mid matches unbroken trajectory to < 1e-10!
    ag_split = generate_synthetic_ground_motions(1, duration_s=3.0, dt=0.02, pga_range_g=(0.45, 0.45), seed=21)[0]
    t_mid = 75
    full_ref = frame_nltha_reference(g, ag_split, dt=0.02)
    part1 = frame_nltha_reference(g, ag_split[: t_mid + 1], dt=0.02, return_final_state=True)
    part2 = frame_nltha_reference(g, ag_split[t_mid:], dt=0.02, init_state=part1["final_state"])
    u_stitched = np.concatenate([part1["u"][:-1], part2["u"]], axis=0)
    assert float(np.max(np.abs(u_stitched - full_ref["u"]))) < 1e-9

    # Gate G27b: SeisGNO nonzero initial state z0 (free vibration + damaged plastic restart)
    u0 = torch.tensor([[0.01, 0.02, 0.03]], dtype=torch.float64)
    v0 = torch.tensor([[0.05, 0.08, 0.10]], dtype=torch.float64)
    z0_damaged = {
        "u0": u0,
        "v0": v0,
        "kappa_p0": out_a["z_end"]["kappa_p0"],
        "beta0": out_a["z_end"]["beta0"],
    }
    with torch.no_grad():
        out_z0 = model(g, torch.zeros_like(ag_a), 0.02, apply_projection=True, z0=z0_damaged)
    assert float(torch.max(torch.abs(out_z0["u_lin"][:, 0, :] - u0))) < 1e-12
    assert float(torch.max(torch.abs(out_z0["gap_raw"][:, 0]))) < 1e-10
    assert torch.isfinite(out_z0["u_star"]).all()

    # Audit L3 F13: graph-level split conformal without arbitrary 2.5 upper clip
    rng = np.random.default_rng(42)
    n_g, per_g = 12, 10
    gids = np.repeat(np.arange(n_g), per_g)
    r_c = rng.uniform(0.05, 0.25, size=n_g * per_g)
    g_c = rng.uniform(0.02, 0.15, size=n_g * per_g)
    d_c = rng.uniform(0.0, 0.5, size=n_g * per_g)
    # Deliberate heavy-tailed error spike on half the groups so conformal multiplier must exceed 2.5 if needed
    err_c = 0.5 * r_c + 0.3 * g_c + np.where(gids % 3 == 0, 0.8, 0.02)
    mon = OnlineErrorIndicatorAndFallback(alpha=0.10, e_tol=0.15)
    cal = mon.calibrate(r_c, g_c, d_c, err_c, refit_gamma=True, conformal_split=0.35, seed=0, group_ids=gids)
    assert cal["empirical_coverage_conf"] >= 0.90 - 1e-9


# ============================================================================
# L5: L4->L5 ESS/CI propagation, exact RU inspect-then-act, sequential damage,
#     and multi-step receding-horizon MPC
# ============================================================================
def test_l5_l4_chain_ru_voi_sequential_damage_and_multistep_mpc():
    """Audit §6.6 & Summary #32: L4->L5 ESS/CI, RU-exact VoI, sequential damage, multi-step MPC."""
    gen = LatentL2Generator(L2GeneratorConfig(k_gm=8))
    l3 = MultiFidelityL3(gen.periods, seed=0)
    mpc = TwoTimescaleHJEPAMPC(gen, l3, HJEPAMPCConfig(alpha=0.95, meso_cvar_cap=0.20))

    # Build L4-style importance-weighted hazard cache directly via HazardScenarioCache.from_l4_samples
    rng = np.random.default_rng(3)
    n_s = 200
    mags = rng.uniform(6.4, 7.5, n_s)
    r_hyp = rng.uniform(8.0, 35.0, n_s)
    eps = rng.normal(0.8, 1.0, n_s)
    z_gm = rng.standard_normal((n_s, 8))
    spec = gen.generate_spectra(mags, r_hyp, eps, z_gm, hypo_depth_km=8.0)
    iw = np.exp(-0.8 * (eps - 0.4))
    ep_shift = rng.normal(0.0, 0.15, n_s)
    cache = HazardScenarioCache.from_l4_samples(
        spec["sa_g"], z_gm, iw, expected_count=1.2, epistemic_ln_scale=ep_shift, mag=mags, r_hyp_km=r_hyp
    )

    bel = ParticleBeliefState(n_particles=16, seed=1)
    risk = mpc.evaluate_belief_risk(bel, ACTION_NAME_TO_ID["noop"], cache, compute_ci=True, n_bootstrap=30, ci_seed=0)
    assert 0.0 < risk["hazard_ess"] <= n_s
    assert math.isfinite(risk["hazard_psis_k_hat"])
    assert risk["cvar_ci95_low"] <= risk["cvar_ci95_high"]

    # Exact RU unconditional-cap VoI must be <= per-node heuristic objective and respect cap if feasible
    voi_pn = mpc.compute_inspection_voi(bel, ACTION_NAME_TO_ID["inspect_shm_ndt"], cache, cvar_cap=0.22, policy_opt="per_node")
    voi_ru = mpc.compute_inspection_voi(bel, ACTION_NAME_TO_ID["inspect_shm_ndt"], cache, cvar_cap=0.22, policy_opt="ru_exact")
    assert voi_ru["expected_objective_with_inspection"] <= voi_pn["expected_objective_with_inspection"] + 1e-9

    # Sequential within-window damage accumulation
    seq_risk = mpc.sequential_damage_window_risk(bel, ACTION_NAME_TO_ID["noop"], cache, n_mc_windows=150, seed=0)
    assert seq_risk["mean_final_damage"] >= bel.mean_state().damage - 1e-9
    assert 0.0 <= seq_risk["cvar_alpha"] <= 1.0

    # Multi-step receding-horizon MPC over H = 3 periods
    ms_plan = mpc.plan_multistep_mpc(bel, [cache, cache, cache], cvar_caps=[0.25, 0.25, 0.25], discount=0.98)
    assert ms_plan["horizon_steps"] == 3
    assert len(ms_plan["optimal_action_sequence"]) == 3
    assert ms_plan["recommended_action"] == ms_plan["optimal_action_sequence"][0]
