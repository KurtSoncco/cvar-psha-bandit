"""Unit tests for 3D finite-fault PSHA distances, cross-fitted MFIS beta*, Pareto evolution & lead-time MPC."""
from __future__ import annotations

import math
import unittest

import numpy as np

from cvar_psha.core.scoring import ElicitableRiskEstimate, estimate_mfis_tail_risk
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ParticleBeliefState,
    SeismicAssetPOMDP,
    apply_physical_action,
)
from cvar_psha.eq_jepa.l2_generator import (
    LatentL2Generator,
    ergodic_crustal_gmm,
    finite_fault_distances,
)
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.methods.evolutionary_agent import (
    DiagnosticInspector,
    GatedEvolutionaryAgent,
    ParetoCertificationGatekeeper,
)
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
)
from cvar_psha.methods.hjepa_pipeline_is import EpistemicHJEPAConfig


class TestFiniteFaultAndParetoAgent(unittest.TestCase):
    def test_finite_fault_geometric_invariants_and_ridgecrest_ciccc(self) -> None:
        rng = np.random.default_rng(2026)
        n = 250
        ev_lat = rng.uniform(33.0, 37.5, size=n)
        ev_lon = rng.uniform(-120.5, -115.5, size=n)
        ev_dep = rng.uniform(1.0, 22.0, size=n)
        mags = rng.uniform(3.0, 7.9, size=n)
        strikes = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, size=n)
        dips = rng.uniform(35.0, 90.0, size=n)

        ff = finite_fault_distances(
            site_lat=35.6225,
            site_lon=-117.6709,
            ev_lat=ev_lat,
            ev_lon=ev_lon,
            ev_depth_km=ev_dep,
            mag=mags,
            strike_rad=strikes,
            dip_deg=dips,
            u_nuc=-1.0,
            rng=rng,
            strike_jitter_deg=8.0,
        )
        # Universal 3D Euclidean & horizontal projection inequalities
        self.assertTrue(np.all(ff["r_jb_km"] >= -1e-9))
        self.assertTrue(np.all(ff["r_jb_km"] <= ff["r_epi_km"] + 1e-7))
        self.assertTrue(np.all(ff["r_rup_km"] <= ff["r_hyp_km"] + 1e-7))
        self.assertTrue(np.all(ff["r_rup_km"] >= np.hypot(ff["r_jb_km"], ff["z_tor_km"]) - 1e-7))

        # Point-source limit at small magnitude M=2.8 (equidimensional L = W ~ 0.16 km)
        ff_pt = finite_fault_distances(35.62, -117.67, 35.75, -117.55, 10.0, mag=2.8, strike_rad=-0.7)
        self.assertAlmostEqual(float(ff_pt["r_jb_km"]), float(ff_pt["r_epi_km"]), delta=0.12)
        self.assertAlmostEqual(float(ff_pt["r_rup_km"]), float(ff_pt["r_hyp_km"]), delta=0.12)

        # Smoking-gun 2019-07-06 M7.1 Ridgecrest station CI.CCC (R_hyp ~ 35.4 km, SE fault trace passes ~2 km away!)
        # Direction from hypocenter (35.7695, -117.59933) to CI.CCC (35.52495, -117.36453) is ~N142E (~ -52 deg CCW from East)
        ff_ccc = finite_fault_distances(
            site_lat=35.52495,
            site_lon=-117.36453,
            ev_lat=35.7695,
            ev_lon=-117.5993333,
            ev_depth_km=8.0,
            mag=7.1,
            strike_rad=math.radians(-49.0),
            dip_deg=85.0,
            u_nuc=0.20,  # Unilateral SE propagation from NW hypocenter
        )
        self.assertAlmostEqual(float(ff_ccc["r_hyp_km"]), 35.4, delta=0.5)
        self.assertLess(float(ff_ccc["r_jb_km"]), 3.5)
        self.assertLess(float(ff_ccc["r_rup_km"]), 4.0)

        pga_point = float(np.exp(ergodic_crustal_gmm(7.1, ff_ccc["r_hyp_km"], np.array([0.04]), vs30=450.0)[0][0, 0]))
        pga_finite = float(
            np.exp(
                ergodic_crustal_gmm(
                    7.1,
                    ff_ccc["r_hyp_km"],
                    np.array([0.04]),
                    vs30=450.0,
                    r_jb_km=ff_ccc["r_jb_km"],
                    r_rup_km=ff_ccc["r_rup_km"],
                    r_x_km=ff_ccc["r_x_km"],
                    z_tor_km=ff_ccc["z_tor_km"],
                )[0][0, 0]
            )
        )
        # Finite-fault median PGA at CI.CCC is >2.5x point-source PGA, reconciling the observed 0.506 g!
        self.assertGreater(pga_finite / pga_point, 2.5)

    def test_three_component_portfolio_spatial_spectra(self) -> None:
        l2 = LatentL2Generator()
        rng = np.random.default_rng(12)
        coords = np.array([[35.62, -117.67], [35.68, -117.68], [34.05, -118.24]])
        out = l2.sample_portfolio_spectra(
            mag=np.full(80, 6.8),
            site_coords_latlon=coords,
            ev_lat=np.full(80, 35.70),
            ev_lon=np.full(80, -117.55),
            ev_depth_km=np.full(80, 9.0),
            T1=0.60,
            rng=rng,
            vs30_sites=np.array([320.0, 480.0, 760.0]),
            three_component_partition=True,
            period_dependent_range=True,
            use_finite_fault=True,
        )
        self.assertEqual(out["sa_sites_g"].shape, (80, 3))
        self.assertEqual(out["delta_s2s"].shape, (3,))
        # Nearby soft-soil site 0 experiences higher mean Sa than distant rock site 2
        self.assertGreater(float(out["sa_sites_g"][:, 0].mean()), float(out["sa_sites_g"][:, 2].mean()))

    def test_crossfit_mfis_beta_is_unbiased_and_reduces_se(self) -> None:
        rng = np.random.default_rng(77)
        n = 1200
        # True HF loss is strongly correlated with LF loss, but LF under-scales tail amplitude by 0.65x
        u = rng.beta(1.2, 4.0, size=n)
        y_hf_true = np.clip(u ** 0.75, 0.0, 1.0)
        y_lf = np.clip(0.62 * y_hf_true + rng.normal(0.0, 0.015, size=n), 0.0, 1.0)
        p_hf = np.clip(0.06 + 0.55 * (y_lf > 0.35), 0.05, 0.70)
        w = np.exp(rng.normal(0.0, 0.35, size=n))

        # Exact full-HF reference CVaR_0.95
        ref_est = estimate_mfis_tail_risk(
            y_lf=y_hf_true, y_hf=y_hf_true, hf_queried=np.ones(n, dtype=bool),
            p_hf=np.ones(n), weights=w, alpha=0.95, n_bootstrap=20, seed=0,
        ).cvar_alpha

        fixed_cvars, cf_cvars = [], []
        for s in range(60):
            r_s = np.random.default_rng(1000 + s)
            xi = r_s.random(n) < p_hf
            yh_obs = np.where(xi, y_hf_true, 0.0)
            rep_fix = estimate_mfis_tail_risk(
                y_lf, yh_obs, xi, p_hf, w, alpha=0.95, n_bootstrap=10, seed=s, crossfit_cv_beta=False
            )
            rep_cf = estimate_mfis_tail_risk(
                y_lf, yh_obs, xi, p_hf, w, alpha=0.95, n_bootstrap=10, seed=s, crossfit_cv_beta=True
            )
            fixed_cvars.append(rep_fix.cvar_alpha)
            cf_cvars.append(rep_cf.cvar_alpha)

        # Unbiasedness check (< 0.008 Monte Carlo error) + strict RMSE reduction from cross-fitted beta*
        self.assertAlmostEqual(float(np.mean(cf_cvars)), ref_est, delta=0.01)
        rmse_fix = math.sqrt(float(np.mean((np.asarray(fixed_cvars) - ref_est) ** 2)))
        rmse_cf = math.sqrt(float(np.mean((np.asarray(cf_cvars) - ref_est) ** 2)))
        self.assertLess(rmse_cf, rmse_fix)

    def test_pareto_gatekeeper_blocks_se_inflation(self) -> None:
        inspector = DiagnosticInspector()

        def mock_eval(cfg: EpistemicHJEPAConfig) -> dict:
            # Cheap non-HT config slashes cost to 300 but inflates SE from 0.040 to 0.095;
            # structural HT+crossfit config lowers BOTH cost (520 vs 750) AND SE (0.034 vs 0.040).
            if cfg.weight_aware_hf_gate and cfg.crossfit_cv_beta:
                se, cost, hf_c = 0.034, 520.0, 95
            elif cfg.hf_prob_max < 0.45:
                se, cost, hf_c = 0.095, 290.0, 35
            else:
                se, cost, hf_c = 0.040, 750.0, 140
            rep = ElicitableRiskEstimate(
                alpha=0.99, var_alpha=0.30, cvar_alpha=0.52, prob_collapse=0.06, mean_loss=0.04,
                fz_score=0.33, ess_total=240.0, ess_tail=15.0, psis_k_hat=0.21, psis_reliable=True,
                cvar_se=se, ci95_low=0.44, ci95_high=0.60, collapse_pinned=False, compute_cost_units=cost,
            )
            return {"report": rep, "hf_calls": hf_c, "total_draws": 600}

        agent = GatedEvolutionaryAgent(
            inspector=inspector,
            gatekeeper=ParetoCertificationGatekeeper(max_se_inflation=1.02),
            seed=9,
        )
        res = agent.evolve(EpistemicHJEPAConfig(seed=1), mock_eval, n_generations=1, max_candidates_per_gen=4)
        self.assertLessEqual(res["promoted_diagnostic"]["cvar_se"], res["baseline_diagnostic"]["cvar_se"] * 1.02)
        self.assertLess(res["promoted_diagnostic"]["compute_cost_units"], res["baseline_diagnostic"]["compute_cost_units"])

    def test_retrofit_lead_time_separates_rollout_from_myopic(self) -> None:
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        quiet_cache = HazardScenarioCache.from_catastrophic_rupture(
            l2, mag_range=(5.0, 5.4), r_epi_range_km=(45.0, 80.0), expected_count=0.05, n_draws=100, seed=1
        )
        swarm_cache = HazardScenarioCache.from_catastrophic_rupture(
            l2, mag_range=(6.9, 7.4), r_epi_range_km=(8.0, 20.0), expected_count=1.2, n_draws=100, seed=2
        )
        cfg = HJEPAMPCConfig(
            alpha=0.99, meso_cvar_cap=0.08, dual_penalty_lambda=8.0, rollout_horizon=3, retrofit_lead_steps=1
        )
        ctrl = TwoTimescaleHJEPAMPC(l2, l3, cfg)
        belief = ParticleBeliefState(
            n_particles=24, eta_init=0.19, alpha_pv_init=-0.07, damage_mean=0.42, damage_std=0.04, seed=4
        )

        # At step 0 (quiet), step 1 & 2 are catastrophic swarms, and retrofit takes 1 step to complete!
        plan_myopic = ctrl.plan_meso_rollout(belief, quiet_cache, horizon=1)
        plan_rollout = ctrl.plan_meso_rollout(belief, [quiet_cache, swarm_cache, swarm_cache], include_inspections=False)

        # 1-step myopic sees only quiet_cache -> picks noop; 3-step rollout sees upcoming swarm & 1-step lead time!
        self.assertEqual(plan_myopic["selected_action"], "noop")
        self.assertIn(plan_rollout["selected_action"], ("minor_repair", "seismic_retrofit"))

        # Verify SeismicAssetPOMDP(retrofit_lead_steps=1) delays physical capacity upgrade by 1 step
        env = SeismicAssetPOMDP(
            true_initial_state=AssetCapacityState(eta=0.19, alpha_pv=-0.07, damage=0.40),
            retrofit_lead_steps=1,
        )
        st_during = env.effective_physical_state_for_step(env.true_state, ACTION_NAME_TO_ID["seismic_retrofit"])
        self.assertAlmostEqual(st_during.eta, 0.19)
        env.step_physical(ACTION_NAME_TO_ID["seismic_retrofit"], dt_days=30.0)
        self.assertGreaterEqual(env.true_state.eta, 0.38)
        self.assertAlmostEqual(env.true_state.damage, 0.02, places=3)

    def test_mfis_cvar_unit_bound_under_propensity_spikes(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        # Include float32 1.0 + 1.2e-7 rounding edge case & tiny p_hf = 0.025 propensity spikes
        y_lf = np.clip(rng.beta(2.0, 2.0, size=n), 0.0, 1.0).astype(np.float32).astype(np.float64)
        y_lf[0] = 1.0 + 1.2e-7
        y_hf = np.ones(n, dtype=np.float64)
        p_hf = np.full(n, 0.025, dtype=np.float64)
        xi = np.zeros(n, dtype=bool)
        xi[:25] = True  # Deliberate 2.5x oversampling of HF=1.0 tail spikes
        w = np.exp(rng.normal(0.0, 1.2, size=n))
        for cf in (False, True):
            rep = estimate_mfis_tail_risk(
                y_lf=y_lf, y_hf=y_hf, hf_queried=xi, p_hf=p_hf, weights=w,
                alpha=0.99, n_bootstrap=30, seed=7, crossfit_cv_beta=cf,
            )
            self.assertLessEqual(rep.cvar_alpha, 1.0)
            self.assertLessEqual(rep.ci95_high, 1.0)
            self.assertGreaterEqual(rep.cvar_alpha, rep.var_alpha)

    def test_recalibrated_l3_heldout_rmse_on_neural_l2(self) -> None:
        from cvar_psha.eq_jepa.l2_generator import NeuralL2Generator

        l2 = NeuralL2Generator(spectra_npz_path="results/l0_l3/roadmap_v2/l2/spectra.npz", seed=2026)
        l3 = MultiFidelityL3(l2.periods, seed=2026)
        cal = l3.calibrate_lf_surrogate(l2, n_calib=320, epochs=180, target_fidelity=2, seed=2036)
        self.assertAlmostEqual(cal["gate_c6_elastic_slope"], 1.0, delta=0.02)
        self.assertGreaterEqual(cal["gate_c5_band_selectivity"], 0.99)

        rng = np.random.default_rng(2026)
        m_ho = rng.uniform(5.2, 7.6, 180)
        r_ho = np.exp(rng.uniform(math.log(5.0), math.log(75.0), 180))
        eps_ho = rng.normal(0.6, 1.0, 180)
        zgm_ho = rng.standard_normal((180, l2.cfg.k_gm))
        sa_ho = l2.generate_spectra(m_ho, r_ho, eps_ho, zgm_ho)["sa_g"]
        st_ho = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.25, T1=0.60)
        res_lf = l3.evaluate(sa_ho, st_ho, fidelity=0, mag=m_ho, r_hyp_km=r_ho)
        res_hf = l3.evaluate(sa_ho, st_ho, fidelity=2, l2_gen=l2, z_gm=zgm_ho, mag=m_ho, r_hyp_km=r_ho)
        nc = ~res_hf["collapsed"]
        rmse = float(np.sqrt(np.mean((np.log(np.maximum(res_lf["mu_d"][nc], 1e-4)) - np.log(np.maximum(res_hf["mu_d"][nc], 1e-4))) ** 2)))
        self.assertLess(rmse, 0.28)

    def test_ddmac_ridgecrest_cap_and_blackwell_voi(self) -> None:
        from cvar_psha.envs.asset_pomdp import ACTIONS, CALIFORNIA_10SITE_PORTFOLIO
        from cvar_psha.eq_jepa.model_hjepa import AnisotropicPPConfig, TwoScaleHJEPA, TwoScaleHJEPAConfig
        import torch

        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        pp_cfg = AnisotropicPPConfig(dim_slow=16, dim_fast=32, n_components=8)
        hj = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg))
        with torch.no_grad():
            hj.pp_head.mu_lat_param.fill_(35.62)
            hj.pp_head.mu_lon_param.fill_(-117.67)
            par = hj.pp_head(torch.zeros((1, 16)), torch.zeros((1, 32)), torch.tensor([7.0]))

        ctrl = TwoTimescaleHJEPAMPC(
            l2, l3, HJEPAMPCConfig(alpha=0.99, meso_cvar_cap=0.08, rollout_horizon=3, retrofit_lead_steps=1)
        )
        sites = list(CALIFORNIA_10SITE_PORTFOLIO[:4])
        bels = [
            ParticleBeliefState(
                n_particles=24, eta_init=s.true_state.eta, alpha_pv_init=s.true_state.alpha_pv,
                damage_mean=s.true_state.damage + (0.12 if j < 2 else 0.0), damage_std=0.18, seed=10 + j,
            )
            for j, s in enumerate(sites)
        ]
        ddmac = ctrl.coordinate_portfolio_ddmac(
            sites, bels, hj.pp_head, par, max_emergency_budget=0.085, cvar_cap_per_site=0.12, seed=42, use_rollout=True
        )
        self.assertLessEqual(ddmac["total_spend"], 0.085 + 1e-9)
        self.assertLessEqual(ddmac["allocations"][0]["post_action_cvar"], 0.12 + 1e-9)
        # Blackwell non-negativity: net_voi >= -insp_cost
        cache0 = HazardScenarioCache.from_l0_l2(hj.pp_head, par, l2, sites[0].lat, sites[0].lon, n_draws=80, seed=3)
        voi = ctrl.compute_inspection_voi(bels[0], ACTION_NAME_TO_ID["inspect_shm_ndt"], cache0, 0.08)
        self.assertGreaterEqual(voi["gross_voi"], 0.0)
        self.assertGreaterEqual(voi["net_voi"], -ACTIONS[ACTION_NAME_TO_ID["inspect_shm_ndt"]].direct_cost - 1e-9)


if __name__ == "__main__":
    unittest.main()
