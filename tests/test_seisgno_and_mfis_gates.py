"""Comprehensive unit tests for SeisGNO + Claude xhigh-audited JEPA/CVaR gates (G11', G13-G23)."""
from __future__ import annotations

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
from cvar_psha.envs.asset_pomdp import ParticleBeliefState
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator, afshari_stewart_duration_s
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3, mdof_3story_response
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from cvar_psha.eq_jepa.seisgno import (
    SeisGNO,
    SeisGNOConfig,
    build_rc_frame_graph,
    compute_member_retrofit_sensitivities,
    frame_nltha_reference,
    generate_synthetic_ground_motions,
    raised_cosine_band_windows,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    compute_analytic_w_max,
    query_probability,
    run_hjepa_mfis_pipeline,
)


class TestSeisGNOAndAuditedGates(unittest.TestCase):
    def test_g21_partition_of_unity_and_yield_bounds(self) -> None:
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

    def test_g16_exact_elastic_slope_and_amplitude(self) -> None:
        torch.manual_seed(0)
        # Audit V11: evaluated in float64.  In float32 (eps 1.2e-7) the 200-step response at 1e-6 g
        # carries relative rounding ~1e-5, so the 10-story slope came out 1 - 2.3e-5 and
        # |u_raw - u_lin| = 5.1e-10, failing these tolerances for numerical, not model, reasons.
        # In float64 the slope is 1 to 2e-16 and u_raw == u_lin, so the original tolerances are kept.
        model = SeisGNO(SeisGNOConfig()).double()
        model.eval()
        ag = generate_synthetic_ground_motions(1, duration_s=4.0, dt=0.02, pga_range_g=(0.5, 0.5), seed=7)
        ag_t = torch.tensor(ag, dtype=torch.float64)

        for ns in (3, 6, 10):
            g = build_rc_frame_graph(n_stories=ns, n_bays=2, span_m=6.0)
            with torch.no_grad():
                o1 = model(g, ag_t * 1e-6, 0.02, apply_projection=False)
                o2 = model(g, ag_t * 2e-6, 0.02, apply_projection=False)
            slope = float((torch.log(o2["mu_d"]) - torch.log(o1["mu_d"])) / math.log(2.0))
            el_err = float(torch.max(torch.abs(o1["u_raw"] - o1["u_lin"])))
            self.assertAlmostEqual(slope, 1.0, places=5)
            self.assertLess(el_err, 1e-10)

    def test_g17_discrete_second_law_including_softening_and_hardening(self) -> None:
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

    def test_g19_prop1_permutation_equivariance_and_sign_invariance(self) -> None:
        torch.manual_seed(2)
        model = SeisGNO(SeisGNOConfig())
        model.eval()
        g = build_rc_frame_graph(n_stories=5, n_bays=2, span_m=5.5)
        ag = generate_synthetic_ground_motions(2, duration_s=4.0, dt=0.02, pga_range_g=(0.35, 0.65), seed=9)
        ag_t = torch.tensor(ag, dtype=torch.float32)
        perm = np.array([3, 0, 4, 1, 2])
        g_p = g.permute_nodes(perm)
        # Flip arbitrary eigenvector signs simultaneously!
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

        # Degenerate-mode rotational invariance test (Prop. 1 cluster spectral projector P_C):
        # True repeated eigenspace (omega_1 == omega_0, xi_1 == xi_0) rotated by arbitrary Q in SO(2)!
        import copy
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

    def test_g22_mfis_unbiasedness_three_arms_analytic_chain(self) -> None:
        """Gate G22 (Claude Round 1 §3.1 & Round 2): 200-replication unbiasedness certificate.

        Verifies on an analytic lognormal-IM x saturating-loss chain with correlated error
        indicator eta that:
          - Arm 1 (Deterministic fallback only) FAILS with measurable selection bias;
          - Arm 2 (Randomized-only HH) PASSES unbiased (< 1.5% rel bias);
          - Arm 3 (Tier A deterministic fallback + Tier B randomized unbiasing) PASSES
            unbiased (< 1.5% rel bias) with strictly lower variance than Arm 2!
        """
        alpha = 0.95
        rng_truth = np.random.default_rng(12345)
        z_t = rng_truth.standard_normal(200_000)
        # True HF loss: smooth nonlinear function + heteroscedastic surrogate bias correlated with eta
        im_t = np.exp(-0.9 + 0.65 * z_t)
        y_hf_t = np.clip(0.32 * (im_t ** 1.35), 0.0, 1.0)
        v_true = float(np.quantile(y_hf_t, alpha))
        c_true = float(v_true + np.mean(np.maximum(y_hf_t - v_true, 0.0)) / (1.0 - alpha))

        n_rep = 200
        n_samp = 400
        bias_det, bias_rand, bias_ab = [], [], []
        for r in range(n_rep):
            rng = np.random.default_rng(1000 + r)
            # Importance-tilted draws z ~ N(delta, 1) with defensive mixture
            d = 1.0
            is_def = rng.random(n_samp) < 0.15
            z = rng.standard_normal(n_samp) + np.where(is_def, 0.0, d)
            q_over_p = 0.85 * np.exp(d * (z - 0.5 * d)) + 0.15
            w = 1.0 / q_over_p

            im = np.exp(-0.9 + 0.65 * z)
            y_hf = np.clip(0.32 * (im ** 1.35), 0.0, 1.0)
            # Biased LF surrogate (systematically under-predicts high IM by 22%!)
            y_lf = np.clip(0.25 * (im ** 1.25), 0.0, 1.0)
            # Correlated error indicator eta (triggers deterministic fallback when z > 2.2)
            eta = np.abs(y_hf - y_lf) + 0.02 * np.abs(rng.standard_normal(n_samp))
            tier_a = eta > 0.18

            # Arm 1: Deterministic fallback ONLY (biassed selection!)
            y_det = np.where(tier_a, y_hf, y_lf)
            rep_det = estimate_elicitable_tail_risk(y_det, w, alpha=alpha, n_bootstrap=2)
            bias_det.append(rep_det.cvar_alpha - c_true)

            # Arm 2: Randomized-only HH (no Tier-A fallback)
            p_rand, _ = query_probability(y_lf, np.zeros(n_samp), v_true, hf_prob_floor=0.10, hf_prob_max=0.60)
            xi_rand = rng.random(n_samp) < p_rand
            rep_rand = estimate_mfis_tail_risk(y_lf, y_hf, xi_rand, p_rand, w, alpha=alpha, n_bootstrap=2)
            bias_rand.append(rep_rand.cvar_alpha - c_true)

            # Arm 3: Tier A + Tier B unbiased MFIS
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

        # Arm 1 MUST fail (> 2% bias), Arms 2 & 3 MUST be unbiased (< 1.5% rel bias), Arm 3 <= Arm 2 RMSE!
        self.assertGreater(rel_bias_det, 0.02)
        self.assertLess(rel_bias_rand, 0.015)
        self.assertLess(rel_bias_ab, 0.015)
        self.assertLessEqual(rmse_ab, rmse_rand * 1.05)

    def test_g11_prime_dm_amis_weight_certificate_and_a5_additivity(self) -> None:
        torch.manual_seed(0)
        pp_cfg = AnisotropicPPConfig(dim_slow=16, dim_fast=32, n_components=8)
        model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, heads=2, layers=1, pp=pp_cfg))
        model.eval()
        # A5 + T1-1 structural temporal interval additivity check (Invariant I2):
        # Lambda_t([0, d1]) + Lambda_t([d1, d1+d2]) == Lambda_t([0, d1+d2]) for BOTH quiet and active cascades!
        z_s = torch.randn(2, 16)
        z_f = torch.randn(2, 32)
        ev = torch.zeros(2, 2, 5)
        ev[0, 0] = torch.tensor([1.0, 35.7, -117.6, 8.0, 6.2])
        ev[0, 1] = torch.tensor([0.2, 35.7, -117.6, 8.0, 5.4])
        mk = torch.tensor([[True, True], [False, False]])
        with torch.no_grad():
            d0 = torch.zeros(2)
            d1 = torch.tensor([1.0, 3.0])
            d7 = torch.tensor([7.0, 7.0])
            c_01 = model.pp_head.interval_expected_count(z_s, z_f, d0, d1, ev, mk, t_max_override=10.0)
            c_17 = model.pp_head.interval_expected_count(z_s, z_f, d1, d7, ev, mk, t_max_override=10.0)
            c_07 = model.pp_head.interval_expected_count(z_s, z_f, d0, d7, ev, mk, t_max_override=10.0)
            p7 = model.pp_head(z_s, z_f, d7, ev, mk)
        self.assertTrue(torch.allclose(c_01 + c_17, c_07, atol=1e-5, rtol=1e-6))

        # G11' analytic W_max certificate on real 4-level Cornuet DM-AMIS pipeline
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        st = AssetCapacityState(eta=0.22, alpha_pv=-0.05, damage=0.20, T1=0.60)
        cfg = EpistemicHJEPAConfig(batch_size=60, n_batches=3, high_fidelity_level=1, use_dm_amis=True, seed=4)
        res = run_hjepa_mfis_pipeline(model.pp_head, p7, l2, l3, st, cfg)
        rep = res["report"]
        self.assertLessEqual(rep.max_over_mean_w, res["analytic_w_max"] * (1.0 + 1e-6))
        self.assertGreaterEqual(rep.ess_total / res["total_draws"], 1.0 / res["analytic_w_max"])

    def test_a16_a17_a18_a19_a31_l2_l3_l5_fixes(self) -> None:
        # A12 duration scaling: M7.5 must have longer D5-95 than M5.0
        d_m5 = float(afshari_stewart_duration_s(5.0, 20.0)[0])
        d_m75 = float(afshari_stewart_duration_s(7.5, 20.0)[0])
        self.assertGreater(d_m75, 2.5 * d_m5)

        # A16 + A17: AdditiveElasticHead has exact unit slope, zero elastic intercept, zero p_coll at Sa->0
        l2 = LatentL2Generator()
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

        # A18 + A19: Rayleigh MDOF produces zero NaN collapses even under severe shaking
        st = AssetCapacityState(eta=0.18, alpha_pv=-0.08, damage=0.30, T1=0.60)
        ag = generate_synthetic_ground_motions(4, duration_s=6.0, dt=0.02, pga_range_g=(0.9, 1.5), seed=5)
        md = mdof_3story_response(ag, st, 0.02)
        self.assertEqual(int(md["nan_collapse_count"][0]), 0)
        self.assertTrue(np.all(np.isfinite(md["hysteretic_energy_ratio"])))

        # A31: ParticleBeliefState.copy() must NOT advance caller's RNG!
        b1 = ParticleBeliefState(n_particles=16, seed=77)
        b2 = ParticleBeliefState(n_particles=16, seed=77)
        for _ in range(10):
            _ = b1.copy()
        draw1 = float(b1.rng.standard_normal())
        draw2 = float(b2.rng.standard_normal())
        self.assertEqual(draw1, draw2)

        # Retrofit analytic sensitivities O(|E|)
        g = build_rc_frame_graph(n_stories=4, n_bays=2)
        sens = compute_member_retrofit_sensitivities(g, ag, 0.02)
        self.assertEqual(len(sens["cvar_sensitivity_my"]), len(g.members))
        self.assertAlmostEqual(float(np.sum(sens["d_ln_lambda_y_dlnMy"])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
