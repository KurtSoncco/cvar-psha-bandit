"""Comprehensive unit tests for Unified EQ-JEPA + SeisGNO + Audited Gates (G11', G13-G27, D1-D14, F1-F13)."""
from __future__ import annotations

import copy
import math
import unittest

import numpy as np
import torch

from cvar_psha.core.psis import psis_smooth
from cvar_psha.core.scoring import (
    estimate_elicitable_tail_risk,
    estimate_mfis_tail_risk,
    fissler_ziegel_score,
)
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    CALIFORNIA_10SITE_PORTFOLIO,
    ParticleBeliefState,
    park_ang_damage_increment,
)
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator, afshari_stewart_duration_s
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3, mdof_3story_response
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from cvar_psha.eq_jepa.sdof import sdof_max_ductility
from cvar_psha.eq_jepa.seisgno import (
    OnlineErrorIndicatorAndFallback,
    SeisGNO,
    SeisGNOConfig,
    build_rc_frame_graph,
    compute_member_retrofit_sensitivities,
    generate_synthetic_ground_motions,
    raised_cosine_band_windows,
)
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
    compound_poisson_window_cvar,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    query_probability,
    run_hjepa_mfis_pipeline,
)


class TestSeisGNOAndUnifiedGates(unittest.TestCase):
    def test_g25_partition_of_unity_and_yield_bounds(self) -> None:
        nu = torch.linspace(0.0, 6.0, 3001)
        chi_b, chi_id = raised_cosine_band_windows(nu)
        err = float(torch.max(torch.abs(chi_b.sum(dim=0) + chi_id - 1.0)))
        self.assertLess(err, 1e-6)

        model = SeisGNO(SeisGNOConfig())
        g = build_rc_frame_graph(n_stories=4, n_bays=2, span_m=6.0)
        ag = generate_synthetic_ground_motions(2, duration_s=4.0, dt=0.02, pga_range_g=(0.3, 0.5), seed=0)
        with torch.no_grad():
            out = model(g, torch.tensor(ag, dtype=torch.float32), 0.02)
        y0 = out["y0"].numpy()
        self.assertTrue(np.all(np.abs(y0 - 1.0) <= 0.2 + 1e-6))

    def test_g20_exact_elastic_slope_and_amplitude(self) -> None:
        torch.manual_seed(0)
        model = SeisGNO(SeisGNOConfig())
        model.eval()
        ag = generate_synthetic_ground_motions(1, duration_s=4.0, dt=0.02, pga_range_g=(0.5, 0.5), seed=7)
        ag_t = torch.tensor(ag, dtype=torch.float32)

        for ns in (3, 6, 10):
            g = build_rc_frame_graph(n_stories=ns, n_bays=2, span_m=6.0)
            with torch.no_grad():
                o1 = model(g, ag_t * 1e-6, 0.02, apply_projection=False)
                o2 = model(g, ag_t * 2e-6, 0.02, apply_projection=False)
            slope = float((torch.log(o2["mu_d"]) - torch.log(o1["mu_d"])) / math.log(2.0))
            el_err = float(torch.max(torch.abs(o1["u_raw"] - o1["u_lin"])))
            self.assertAlmostEqual(slope, 1.0, places=5)
            self.assertLess(el_err, 1e-10)

    def test_g21_g22_discrete_second_law_and_f5_post_projection_plastic_consistency(self) -> None:
        torch.manual_seed(1)
        model = SeisGNO(SeisGNOConfig())
        model.eval()
        ag = generate_synthetic_ground_motions(3, duration_s=5.0, dt=0.02, pga_range_g=(0.5, 0.9), seed=3)
        ag_t = torch.tensor(ag, dtype=torch.float32)
        for alpha_pv in (-0.06, 0.0, 0.05):
            g = build_rc_frame_graph(n_stories=4, n_bays=2, post_yield_ratio=alpha_pv)
            with torch.no_grad():
                out = model(g, ag_t, 0.02, apply_projection=True)
            self.assertGreaterEqual(float(out["min_dissipation"]), -1e-12)
            self.assertTrue(torch.all(torch.isfinite(out["residual_idr"])))
            self.assertTrue(torch.all(torch.isfinite(out["E_H"])))

    def test_g23_prop1_permutation_equivariance_sign_and_so2_invariance(self) -> None:
        torch.manual_seed(2)
        model = SeisGNO(SeisGNOConfig())
        model.eval()
        g = build_rc_frame_graph(n_stories=5, n_bays=2, span_m=5.5)
        ag = generate_synthetic_ground_motions(2, duration_s=4.0, dt=0.02, pga_range_g=(0.35, 0.65), seed=9)
        ag_t = torch.tensor(ag, dtype=torch.float32)
        perm = np.array([3, 0, 4, 1, 2])
        g_p = g.permute_nodes(perm)
        g_p.phi[:, 0] *= -1.0
        g_p.gamma_m[0] *= -1.0
        if g_p.n_modes > 1:
            g_p.phi[:, 1] *= -1.0
            g_p.gamma_m[1] *= -1.0
        with torch.no_grad():
            o = model(g, ag_t, 0.02, apply_projection=False)
            o_p = model(g_p, ag_t, 0.02, apply_projection=False)
        err = float(torch.max(torch.abs(o_p["u_raw"] - o["u_raw"][:, :, perm])))
        self.assertLess(err, 1e-6)

        g_deg = copy.deepcopy(g)
        g_deg.omega[1] = g_deg.omega[0]
        g_deg.xi_m[1] = g_deg.xi_m[0]
        g_deg.mode_clusters = [[0, 1]] + [[m] for m in range(2, g_deg.n_modes)]
        g_deg.modal_descriptors[1] = g_deg.modal_descriptors[0].copy()
        g_rot = copy.deepcopy(g_deg)
        ang = 0.73
        Q = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        g_rot.phi[:, :2] = g_deg.phi[:, :2] @ Q
        g_rot.gamma_m[:2] = Q.T @ g_deg.gamma_m[:2]
        with torch.no_grad():
            o_d = model(g_deg, ag_t, 0.02, apply_projection=False)
            o_r = model(g_rot, ag_t, 0.02, apply_projection=False)
        rot_err = float(torch.max(torch.abs(o_r["u_raw"] - o_d["u_raw"])))
        self.assertLess(rot_err, 1e-6)

    def test_g24_f10_graph_split_conformal_calibration_and_loss_space_bound(self) -> None:
        # F10: Even at n = 24 (6 cal graphs x 4 records), split-conformal must NOT collapse to n_conf = 0!
        rng = np.random.default_rng(2026)
        graph_ids = np.repeat(np.arange(6), 4)
        r_n = rng.uniform(0.05, 0.6, size=24)
        g_n = rng.uniform(0.02, 0.5, size=24)
        d_m = rng.uniform(0.5, 3.0, size=24)
        true_err = 0.35 * r_n + 0.25 * g_n + 0.05 * d_m + rng.uniform(0.0, 0.08, size=24)
        true_loss_err = np.clip(0.30 * true_err + rng.uniform(0.0, 0.04, size=24), 0.0, 1.0)

        mon = OnlineErrorIndicatorAndFallback(alpha=0.10, e_tol=0.35)
        stats = mon.calibrate(
            r_n, g_n, d_m, true_err, refit_gamma=True, seed=2026,
            graph_ids=graph_ids, true_loss_err_cal=true_loss_err,
        )
        self.assertTrue(stats["graph_level_split"])
        self.assertGreaterEqual(stats["n_conf"], 4)
        eta = mon.compute_indicator(r_n, g_n, d_m)
        q_loss = mon.predict_loss_error_bound(eta)
        self.assertEqual(q_loss.shape, (24,))
        self.assertTrue(np.all((q_loss >= 0.0) & (q_loss <= 1.0)))

    def test_g26_mfis_unbiasedness_three_arms_analytic_chain(self) -> None:
        alpha = 0.95
        rng_truth = np.random.default_rng(12345)
        z_t = rng_truth.standard_normal(200_000)
        im_t = np.exp(-0.9 + 0.65 * z_t)
        y_hf_t = np.clip(0.32 * (im_t ** 1.35), 0.0, 1.0)
        v_true = float(np.quantile(y_hf_t, alpha))
        c_true = float(v_true + np.mean(np.maximum(y_hf_t - v_true, 0.0)) / (1.0 - alpha))

        n_rep = 200
        n_samp = 400
        bias_det, bias_rand, bias_ab = [], [], []
        for r in range(n_rep):
            rng = np.random.default_rng(1000 + r)
            d = 1.0
            is_def = rng.random(n_samp) < 0.15
            z = rng.standard_normal(n_samp) + np.where(is_def, 0.0, d)
            q_over_p = 0.85 * np.exp(d * (z - 0.5 * d)) + 0.15
            w = 1.0 / q_over_p

            im = np.exp(-0.9 + 0.65 * z)
            y_hf = np.clip(0.32 * (im ** 1.35), 0.0, 1.0)
            y_lf = np.clip(0.25 * (im ** 1.25), 0.0, 1.0)
            eta = np.abs(y_hf - y_lf) + 0.02 * np.abs(rng.standard_normal(n_samp))
            tier_a = eta > 0.18

            y_det = np.where(tier_a, y_hf, y_lf)
            rep_det = estimate_elicitable_tail_risk(y_det, w, alpha=alpha, n_bootstrap=2)
            bias_det.append(rep_det.cvar_alpha - c_true)

            p_rand, _ = query_probability(y_lf, np.zeros(n_samp), v_true, hf_prob_floor=0.10, hf_prob_max=0.60)
            xi_rand = rng.random(n_samp) < p_rand
            rep_rand = estimate_mfis_tail_risk(y_lf, y_hf, xi_rand, p_rand, w, alpha=alpha, n_bootstrap=2)
            bias_rand.append(rep_rand.cvar_alpha - c_true)

            p_ab, ta = query_probability(
                y_lf, np.zeros(n_samp), v_true, hf_prob_floor=0.10, hf_prob_max=0.60,
                weights=w, seisgno_fallback=tier_a, seisgno_q_bound=eta,
            )
            xi_ab = ta | (rng.random(n_samp) < p_ab)
            rep_ab = estimate_mfis_tail_risk(y_lf, y_hf, xi_ab, p_ab, w, alpha=alpha, n_bootstrap=2)
            bias_ab.append(rep_ab.cvar_alpha - c_true)

        rel_bias_det = abs(float(np.mean(bias_det))) / c_true
        rel_bias_rand = abs(float(np.mean(bias_rand))) / c_true
        rel_bias_ab = abs(float(np.mean(bias_ab))) / c_true
        rmse_rand = math.sqrt(float(np.mean(np.square(bias_rand))))
        rmse_ab = math.sqrt(float(np.mean(np.square(bias_ab))))

        self.assertGreater(rel_bias_det, 0.02)
        self.assertLess(rel_bias_rand, 0.015)
        self.assertLess(rel_bias_ab, 0.015)
        self.assertLessEqual(rmse_ab, rmse_rand * 1.05)

    def test_g11_prime_16d_dm_amis_certificate_g19_additivity_and_f1_cell_bg_sampling(self) -> None:
        torch.manual_seed(0)
        pp_cfg = AnisotropicPPConfig(
            dim_slow=16, dim_fast=32, n_components=8, bg_uniform_eps=0.50, enforce_exact_bg_additivity=True
        )
        model = TwoScaleHJEPA(
            TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, heads=2, layers=1, pp=pp_cfg)
        )
        model.eval()
        # F1 fix: set historical spatial prior concentrated near Ridgecrest (35.62, -117.67)
        hist_lats = np.full(200, 35.62) + np.random.default_rng(0).normal(0.0, 0.04, 200)
        hist_lons = np.full(200, -117.67) + np.random.default_rng(1).normal(0.0, 0.04, 200)
        model.pp_head.set_historical_spatial_prior(hist_lons, hist_lats, smoothing=1e-4)

        # G19 (A5): exact background temporal additivity Lambda(1) + Lambda(6) == Lambda(7)
        z_s = torch.randn(2, 16)
        z_f = torch.randn(2, 32)
        with torch.no_grad():
            p1 = model.pp_head(z_s, z_f, torch.tensor([1.0, 3.0]))
            p2 = model.pp_head(z_s, z_f, torch.tensor([6.0, 4.0]))
            p7 = model.pp_head(z_s, z_f, torch.tensor([7.0, 7.0]))
        self.assertTrue(torch.allclose(p1["total"] + p2["total"], p7["total"], atol=1e-5))

        # Check F1 cell-weighted background sampling concentrates comp == K draws near Ridgecrest, not offshore!
        scen_bg = model.pp_head.sample_scenarios(
            p7, batch_idx=0, n_draws=300, rng=np.random.default_rng(7),
            site_lat=35.62, site_lon=-117.67, local_radius_km=0.0,
        )
        bg_mask = scen_bg["comp"] == pp_cfg.n_components
        self.assertTrue(np.any(bg_mask))
        med_dist_deg = float(np.median(np.hypot(scen_bg["lat"][bg_mask] - 35.62, scen_bg["lon"][bg_mask] - (-117.67))))
        self.assertLess(med_dist_deg, 1.0)

        # G11' + F13: 16-D finite-fault + z_dur Cornuet DM-AMIS analytic W_max certificate
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        st = AssetCapacityState(eta=0.22, alpha_pv=-0.05, damage=0.20, T1=0.60)
        cfg = EpistemicHJEPAConfig(
            batch_size=60, n_batches=3, high_fidelity_level=1,
            use_finite_fault=True, use_dm_amis=True, seed=4,
        )
        res = run_hjepa_mfis_pipeline(model.pp_head, p7, l2, l3, st, cfg)
        rep = res["report"]
        self.assertLessEqual(rep.max_over_mean_w, res["analytic_w_max"] * (1.0 + 1e-6))
        self.assertGreaterEqual(rep.ess_total / res["total_draws"], 1.0 / res["analytic_w_max"])

    def test_g17_g18_g27_f2_f7_f9_f12_and_d10_d12_d13_unified_invariants(self) -> None:
        # G18 (A12) duration scaling: M7.5 must have > 2.5x longer D5-95 than M5.0
        d_m5 = float(afshari_stewart_duration_s(5.0, 20.0)[0])
        d_m75 = float(afshari_stewart_duration_s(7.5, 20.0)[0])
        self.assertGreater(d_m75, 2.5 * d_m5)

        # G17 + F2: LatentL2Generator synthesize_waveforms matches broadband [0.2 T1, 2.0 T1] AND exact T1 parity!
        l2 = LatentL2Generator()
        rng = np.random.default_rng(42)
        mags = np.array([5.5, 6.5, 7.3])
        rhyp = np.array([15.0, 20.0, 25.0])
        sp = l2.generate_spectra(mags, rhyp, np.zeros(3), rng.standard_normal((3, l2.cfg.k_gm)))
        acc_w, dt_w = l2.synthesize_waveforms(
            sp["sa_g"], T1=0.60, z_gm=rng.standard_normal((3, l2.cfg.k_gm)),
            mag=mags, r_hyp_km=rhyp, z_dur=np.array([-1.0, 0.0, 1.5]),
        )
        j_t1 = int(np.argmin(np.abs(l2.periods - 0.60)))
        sa_t1_exact = sdof_max_ductility(acc_w, alpha=1.0, T1=0.60, zeta=0.05, eta=1.0, dt=dt_w, elastic=True, mu_coll=1e6)
        np.testing.assert_allclose(sa_t1_exact, sp["sa_g"][:, j_t1], rtol=1e-4)

        # A16 + A17: AdditiveElasticHead exact unit slope, zero initial intercept, zero p_coll at Sa->0
        l3 = MultiFidelityL3(l2.periods, seed=1)
        l3.head.eval()
        l3.encoder.eval()
        with torch.no_grad():
            zb = torch.zeros(2, 4)
            c_in = torch.tensor([[0.25, -0.5, 0.1], [0.25, -0.5, 0.1]])
            l_in = torch.tensor([-9.5, -9.0])
            ln_mu, p_c = l3.head(zb, l_in, c_in)
            slope = float((ln_mu[1] - ln_mu[0]) / 0.5)
            amp_err = float(abs(ln_mu[0] - l_in[0]))
        self.assertAlmostEqual(slope, 1.0, places=4)
        self.assertLess(amp_err, 1e-4)
        self.assertLess(float(p_c[0]), 1e-6)

        # A18 + A19: Rayleigh MDOF produces zero NaN collapses under severe shaking
        st = AssetCapacityState(eta=0.18, alpha_pv=-0.08, damage=0.30, T1=0.60)
        ag = generate_synthetic_ground_motions(4, duration_s=6.0, dt=0.02, pga_range_g=(0.9, 1.5), seed=5)
        md = mdof_3story_response(ag, st, 0.02)
        self.assertEqual(int(md["nan_collapse_count"][0]), 0)
        self.assertTrue(np.all(np.isfinite(md["hysteretic_energy_ratio"])))

        # A31 + F7: ParticleBeliefState.copy() is CRN-safe AND sub-yield elastic shaking causes zero upward filter bias!
        b1 = ParticleBeliefState(n_particles=16, damage_mean=0.25, damage_std=0.05, seed=77)
        b2 = ParticleBeliefState(n_particles=16, damage_mean=0.25, damage_std=0.05, seed=77)
        for _ in range(10):
            _ = b1.copy()
        self.assertEqual(float(b1.rng.standard_normal()), float(b2.rng.standard_normal()))
        mu_before, _ = b1.damage_mean_and_std()
        for _ in range(100):
            # Sa = 0.05g << 0.9 * eta_eff (~0.17g) => purely elastic shaking, must have 0.0 upward drift!
            b1.assimilate_post_event_shaking(0.05)
        mu_after, _ = b1.damage_mean_and_std()
        self.assertAlmostEqual(mu_before, mu_after, places=10)
        self.assertGreater(park_ang_damage_increment(im_sa_g=0.65, eta_eff=0.20), 0.0)

        # F9: CALIFORNIA_10SITE_PORTFOLIO spans heterogeneous 3-12 story FrameStructureGraphs
        story_set = {s.get_frame_graph().n_stories for s in CALIFORNIA_10SITE_PORTFOLIO}
        self.assertGreaterEqual(min(story_set), 3)
        self.assertGreaterEqual(max(story_set), 12)
        self.assertGreaterEqual(len(story_set), 5)

        # G27: A29/A30 comonotone window bracket <= iid window CVaR + D10 exact window-PMF FZ score
        y_ev = np.linspace(0.02, 0.85, 200)
        w_ev = np.ones(200)
        w_res = compound_poisson_window_cvar(y_ev, w_ev, expected_window_events=1.4, alpha=0.99, r_disp=2.0)
        self.assertLessEqual(w_res["cvar_comonotone"], w_res["cvar_alpha"] + 1e-9)
        self.assertTrue(math.isfinite(w_res["fz_score"]))

        # D12: Retrofit lead-time ordering in multi-step rollout (L=2 >= L=1 >= L=0 objective under active swarm)
        cache_sw = HazardScenarioCache.from_catastrophic_rupture(
            l2, mag_range=(6.6, 7.2), r_epi_range_km=(8.0, 22.0), expected_count=0.55, n_draws=120, seed=19
        )
        bel_d = ParticleBeliefState(n_particles=16, eta_init=0.20, alpha_pv_init=-0.06, damage_mean=0.45, damage_std=0.05, seed=9)
        objs_lead = []
        for lead_l in (0, 1, 2):
            ctrl_l = TwoTimescaleHJEPAMPC(
                l2, l3, HJEPAMPCConfig(alpha=0.99, meso_cvar_cap=0.08, rollout_horizon=3, retrofit_lead_steps=lead_l)
            )
            pl = ctrl_l.plan_meso_rollout(bel_d, [cache_sw] * 3, dt_days=30.0, include_inspections=False)
            objs_lead.append(pl["candidates"]["seismic_retrofit"]["objective"])
        self.assertLess(objs_lead[0], objs_lead[1])
        self.assertLessEqual(objs_lead[1], objs_lead[2] + 1e-9)

        # F12: Reverse-mode torch.autograd.grad through differentiable SeisGNO alongside analytic Danskin
        g = build_rc_frame_graph(n_stories=4, n_bays=2)
        sg_model = SeisGNO(SeisGNOConfig(n_op_layers=1, op_channels=16, enc_dim=32))
        sens = compute_member_retrofit_sensitivities(g, ag[:2], 0.02, seisgno_model=sg_model)
        self.assertEqual(len(sens["cvar_sensitivity_my"]), len(g.members))
        self.assertEqual(len(sens["cvar_sensitivity_ei"]), len(g.members))
        self.assertEqual(len(sens["elastic_proxy_my"]), len(g.members))
        self.assertTrue(np.all(np.isfinite(sens["cvar_sensitivity_my"])))
        self.assertTrue(np.all(np.isfinite(sens["cvar_smooth_value"])))
        self.assertAlmostEqual(float(np.sum(sens["d_ln_lambda_y_dlnMy"])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
