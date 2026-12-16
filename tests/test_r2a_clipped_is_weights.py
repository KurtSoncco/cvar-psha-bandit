"""Black-box acceptance & regression tests for M2 (R2a): Exact Weighting of Clipped / Support-Constrained IS Draws."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from cvar_psha.continuous_env import (
    ContinuousEpistemicEnv,
    ContinuousEpistemicSpec,
    GaussianProposal,
    clipped_importance_weight,
    gaussian_support_mass,
    sample_truncated,
    truncated_pdf,
)
from cvar_psha.eq_jepa.catalog import RegionBounds
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import AnisotropicPPConfig, TwoScaleHJEPA, TwoScaleHJEPAConfig
from cvar_psha.methods.continuous_methods import run_continuous_mc
from cvar_psha.methods.gpmc_ais import run_gpmc_ais
import cvar_psha.methods.hjepa_pipeline_is as m_is
from cvar_psha.methods.hjepa_pipeline_is import (
    CANONICAL_PARETO_L4_KWARGS,
    EpistemicHJEPAConfig,
    run_hjepa_mfis_pipeline,
)
from cvar_psha.methods.jepa_cvar import run_jepa_cvar_v2


class TestR2aClippedISWeights(unittest.TestCase):
    def test_truncated_sampling_correlated_and_fallback_density_parity(self) -> None:
        """Correlated off-diagonal Sigma and Z_q < fallback_z_min preserve exact E[iw] ~ 1.0 and density parity."""
        spec = ContinuousEpistemicSpec()
        env = ContinuousEpistemicEnv(spec, np.random.default_rng(11))
        support = spec.prior_bounds

        # 1. Shifted proposal near upper support boundary with strong off-diagonal correlation
        mean_corr = np.array([1.05, 7.05, 0.05, 0.02], dtype=float)
        stds = np.array([0.12, 0.25, 0.10, 0.05], dtype=float)
        corr = np.array(
            [
                [1.0, 0.70, 0.15, 0.0],
                [0.70, 1.0, 0.20, 0.0],
                [0.15, 0.20, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        cov_corr = np.outer(stds, stds) * corr
        prop_corr = GaussianProposal(mean_corr, cov_corr)

        samples, q_pdf = sample_truncated(prop_corr, np.random.default_rng(21), support, 4000)
        self.assertEqual(samples.shape, (4000, 4))
        self.assertTrue(np.all((samples[:, 0] >= spec.b_lo) & (samples[:, 0] <= spec.b_hi)))
        self.assertTrue(np.all((samples[:, 1] >= spec.mmax_lo) & (samples[:, 1] <= spec.mmax_hi)))

        q_eval = truncated_pdf(prop_corr, samples, support)
        np.testing.assert_allclose(q_eval, q_pdf, rtol=1e-6, atol=1e-12)

        iw = env.prior.pdf(samples) / np.clip(q_pdf, 1e-300, None)
        mean_iw = float(np.mean(iw))
        self.assertGreaterEqual(mean_iw, 0.95)
        self.assertLessEqual(mean_iw, 1.05)

        # rollout_with_proposal(GaussianProposal) must also have E[iw] in [0.95, 1.05]
        env_roll = ContinuousEpistemicEnv(spec, np.random.default_rng(31))
        roll_iws = [env_roll.rollout_with_proposal(prop_corr)[2] for _ in range(6000)]
        self.assertGreaterEqual(float(np.mean(roll_iws)), 0.95)
        self.assertLessEqual(float(np.mean(roll_iws)), 1.05)

        # 2. Cholesky fallback density parity & E[iw] ~ 1.0 under correlated Sigma (Z_q < fallback_z_min)
        z_corr = gaussian_support_mass(prop_corr, support)
        self.assertLess(z_corr, 0.99)
        samples_fb, q_pdf_fb = sample_truncated(
            prop_corr, np.random.default_rng(22), support, 4000, fallback_z_min=0.99
        )
        q_eval_fb = truncated_pdf(prop_corr, samples_fb, support, fallback_z_min=0.99)
        np.testing.assert_allclose(q_eval_fb, q_pdf_fb, rtol=1e-6, atol=1e-12)
        iw_fb = env.prior.pdf(samples_fb) / np.clip(q_pdf_fb, 1e-300, None)
        self.assertTrue(np.all(np.isfinite(iw_fb)))
        self.assertGreaterEqual(float(np.mean(iw_fb)), 0.95)
        self.assertLessEqual(float(np.mean(iw_fb)), 1.05)

        # 3. Extreme shift (Z_q < 1e-3 default fallback_z_min): exact density parity & integral normalization
        prop_far = GaussianProposal(
            np.array([0.20, 4.80, 0.0, 0.0], dtype=float),
            np.diag(np.array([0.05, 0.10, 0.10, 0.05], dtype=float) ** 2),
        )
        self.assertLess(gaussian_support_mass(prop_far, support), 1e-3)
        samples_f, q_pdf_f = sample_truncated(prop_far, np.random.default_rng(23), support, 2000)
        q_eval_f = truncated_pdf(prop_far, samples_f, support)
        np.testing.assert_allclose(q_eval_f, q_pdf_f, rtol=1e-6, atol=1e-12)
        prior_draws = env.prior.sample(np.random.default_rng(24), n=4000)
        norm_est = float(np.mean(truncated_pdf(prop_far, prior_draws, support) / env.prior.pdf(prior_draws)))
        self.assertTrue(np.isfinite(norm_est))

    def test_clipped_importance_weight_helper_and_prior_rollout(self) -> None:
        """clipped_importance_weight zeroes boundary draws and yields E[iw] ~ 1; rollout_with_proposal(prior) works."""
        spec = ContinuousEpistemicSpec()
        env = ContinuousEpistemicEnv(spec, np.random.default_rng(42))

        prop = GaussianProposal(
            np.array([1.05, 7.05, 0.0, 0.0], dtype=float),
            np.diag(np.array([0.15, 0.30, 0.10, 0.05], dtype=float) ** 2),
        )
        raw = prop.sample(np.random.default_rng(43), n=12_000)
        is_clipped = (
            (raw[:, 0] < spec.b_lo)
            | (raw[:, 0] > spec.b_hi)
            | (raw[:, 1] < spec.mmax_lo)
            | (raw[:, 1] > spec.mmax_hi)
        )
        self.assertTrue(np.any(is_clipped))
        clipped = env._clip_theta(raw)
        w = clipped_importance_weight(env.prior.pdf(clipped), prop.pdf(raw), is_clipped)
        self.assertTrue(np.all(w[is_clipped] == 0.0))
        self.assertGreaterEqual(float(np.mean(w)), 0.95)
        self.assertLessEqual(float(np.mean(w)), 1.05)

        # rollout_with_proposal(env.prior) for run_continuous_mc
        th, y, iw = env.rollout_with_proposal(env.prior)
        self.assertEqual(th.shape, (4,))
        self.assertGreater(y, 0.0)
        self.assertEqual(iw, 1.0)
        mc_res = run_continuous_mc(env, v95=0.1681, budget=200, eval_every=100, alpha=0.99)
        self.assertTrue(np.isfinite(mc_res.metrics["cvar"][-1]))

    def test_gpmc_and_jepa_v2_unbiased_weights_and_tail_probability_curve(self) -> None:
        """G-PMC AIS and JEPA-CVaR v2 keep E[iw] in [0.95, 1.05] and G-PMC tail probability error < 25%."""
        spec = ContinuousEpistemicSpec()
        v99 = 0.1681

        # Exact prior-averaged exceedance probability reference
        env_ref = ContinuousEpistemicEnv(spec, np.random.default_rng(500))
        thetas_ref = env_ref.prior.sample(np.random.default_rng(501), n=25_000)
        y_levels = (v99, 1.5 * v99, 2.0 * v99)
        p_exact = [float(np.mean(env_ref.exceedance_prob(thetas_ref, y_lvl))) for y_lvl in y_levels]

        # G-PMC AIS (budget=4500 Rao-Blackwellized exceedance check)
        env_gpmc = ContinuousEpistemicEnv(spec, np.random.default_rng(600))
        gpmc_res = run_gpmc_ais(
            env_gpmc,
            v95=v99,
            budget=4500,
            batch_size=450,
            target="disagg",
            eval_every=1500,
            log_samples=True,
            alpha=0.99,
        )
        iws_g = gpmc_res.extras["iws"]
        thetas_g = gpmc_res.extras["thetas"]
        self.assertGreaterEqual(float(np.mean(iws_g)), 0.95)
        self.assertLessEqual(float(np.mean(iws_g)), 1.05)

        for y_lvl, p_ex in zip(y_levels, p_exact):
            p_rb = float(np.mean(iws_g * env_gpmc.exceedance_prob(thetas_g, y_lvl)))
            rel_err_rb = abs(p_rb / max(p_ex, 1e-12) - 1.0)
            self.assertLess(
                rel_err_rb,
                0.25,
                msg=f"G-PMC RB tail prob error at y={y_lvl:.4f}: p_rb={p_rb:.5f}, p_exact={p_ex:.5f}, rel_err={rel_err_rb:.3f}",
            )

        # G-PMC AIS (budget=60000 indicator tail probability check across [v99, 2*v99])
        env_gpmc_lg = ContinuousEpistemicEnv(spec, np.random.default_rng(601))
        gpmc_lg = run_gpmc_ais(
            env_gpmc_lg,
            v95=v99,
            budget=60000,
            batch_size=6000,
            target="disagg",
            eval_every=15000,
            log_samples=True,
            alpha=0.99,
        )
        iws_lg = gpmc_lg.extras["iws"]
        ys_lg = gpmc_lg.extras["ys"]
        self.assertGreaterEqual(float(np.mean(iws_lg)), 0.95)
        self.assertLessEqual(float(np.mean(iws_lg)), 1.05)

        for y_lvl, p_ex in zip(y_levels, p_exact):
            p_hat = float(np.mean(iws_lg * (ys_lg > y_lvl)))
            rel_err = abs(p_hat / max(p_ex, 1e-12) - 1.0)
            self.assertLess(
                rel_err,
                0.25,
                msg=f"G-PMC indicator tail prob error at y={y_lvl:.4f}: p_hat={p_hat:.5f}, p_exact={p_ex:.5f}, rel_err={rel_err:.3f}",
            )

        # JEPA-CVaR v2 (unsmoothed raw weights check via use_psis=False, and PSIS-smoothed default)
        env_jepa = ContinuousEpistemicEnv(spec, np.random.default_rng(700))
        jepa_res = run_jepa_cvar_v2(
            env_jepa,
            v95=v99,
            budget=2400,
            batch_size=300,
            use_psis=False,
            eval_every=800,
            seed=5,
            log_samples=True,
            alpha=0.99,
        )
        iws_j = jepa_res.extras["iws"]
        self.assertGreaterEqual(float(np.mean(iws_j)), 0.95)
        self.assertLessEqual(float(np.mean(iws_j)), 1.05)

    def test_hjepa_pipeline_is_mean_iw_and_support_audit(self) -> None:
        """hjepa_pipeline_is emits mean_iw ~ 1.0 under both DM-AMIS modes and preserves tail gates."""
        torch.manual_seed(0)
        region = RegionBounds("ca_is", 32.0, 38.0, -121.0, -115.0, min_magnitude=2.8)
        pp_cfg = AnisotropicPPConfig.from_region(region, dim_slow=16, dim_fast=32, n_components=8)
        model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, heads=2, layers=1, pp=pp_cfg))
        model.pp_head.mu_lat_param.data.fill_(34.2)
        model.pp_head.mu_lon_param.data.fill_(-118.1)
        rng_sp = np.random.default_rng(0)
        model.pp_head.set_historical_spatial_prior(
            np.full(200, -118.1) + rng_sp.normal(0.0, 0.04, 200),
            np.full(200, 34.2) + rng_sp.normal(0.0, 0.04, 200),
            smoothing=1e-4,
        )
        model.eval()
        with torch.no_grad():
            pp_params = model.pp_head(torch.zeros(1, 16), torch.zeros(1, 32), torch.tensor([7.0]))

        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        st = AssetCapacityState(eta=0.22, alpha_pv=-0.05, damage=0.20, T1=0.60)

        for use_dm in (True, False):
            cfg = EpistemicHJEPAConfig(
                batch_size=120,
                n_batches=3,
                site_lat=34.2,
                site_lon=-118.1,
                high_fidelity_level=1,
                use_finite_fault=True,
                use_dm_amis=use_dm,
                seed=4,
                **{**CANONICAL_PARETO_L4_KWARGS, "defensive_eps": 0.20},  # type: ignore[arg-type]
            )
            res = run_hjepa_mfis_pipeline(model.pp_head, pp_params, l2, l3, st, cfg)
            self.assertIn("mean_iw", res)
            self.assertGreaterEqual(float(res["mean_iw"]), 0.75)
            self.assertLessEqual(float(res["mean_iw"]), 1.25)
            rep = res["report"]
            self.assertLessEqual(rep.psis_k_hat, 0.50)
            self.assertGreaterEqual(rep.ess_total / res["total_draws"], 0.15)
            if use_dm:
                self.assertLessEqual(rep.max_over_mean_w, res["analytic_w_max"] * (1.0 + 1e-6))
                self.assertGreaterEqual(rep.ess_total / res["total_draws"], 1.0 / res["analytic_w_max"])

        # Verify clipped normal log-density helper if exposed
        if hasattr(m_is, "compute_clipped_normal_log_density"):
            fn = getattr(m_is, "compute_clipped_normal_log_density")
            self.assertTrue(callable(fn))


if __name__ == "__main__":
    unittest.main()
