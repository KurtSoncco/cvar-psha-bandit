"""Black-box acceptance & regression tests for M5 (R4a): Estimated-VaR CVaR Reporting & Alpha Propagation."""
from __future__ import annotations

import inspect
import tempfile
import time
import unittest

import numpy as np

from cvar_psha.continuous_env import ContinuousEpistemicEnv, ContinuousEpistemicSpec
from cvar_psha.core.estimators import OnlineCVaRTracker, estimate_weighted_var_cvar
from cvar_psha.core.scoring import estimate_weighted_var_cvar as scoring_estimate_weighted_var_cvar
from cvar_psha.experiment.run_continuous import run_continuous
from cvar_psha.methods.continuous_methods import grid_moment_match, run_continuous_mc, run_continuous_oracle
from cvar_psha.methods.cvar_bf import run_cvar_bf_ais
from cvar_psha.methods.gpmc_ais import run_gpmc_ais
from cvar_psha.methods.qr_srm import run_qr_srm_ais


class TestR4aEstimatedVarCVaR(unittest.TestCase):
    def test_estimate_weighted_var_cvar_and_no_circular_import(self) -> None:
        """core.estimators and core.scoring expose identical estimate_weighted_var_cvar without circular import."""
        self.assertIs(estimate_weighted_var_cvar, scoring_estimate_weighted_var_cvar)
        rng = np.random.default_rng(12)
        ys = rng.lognormal(mean=-1.0, sigma=0.7, size=2000)
        ws = rng.uniform(0.3, 2.0, size=2000)
        v_hat, c_hat, ess_v, mean_w = estimate_weighted_var_cvar(ys, ws, alpha=0.95)
        self.assertTrue(np.isfinite(v_hat) and np.isfinite(c_hat))
        self.assertGreaterEqual(c_hat, v_hat - 1e-12)
        self.assertGreater(ess_v, 0.0)
        self.assertAlmostEqual(mean_w, float(np.mean(ws)), places=10)

    def test_online_tracker_exposes_var_bias_and_preserves_true_var_cvar_diagnostic(self) -> None:
        """OnlineCVaRTracker reports CVaR from estimated var_hat rather than external v95."""
        rng = np.random.default_rng(42)
        n = 1000
        ys = rng.uniform(0.0, 1.0, size=n)
        ws = rng.uniform(0.5, 1.5, size=n)

        # Deliberately pass a biased external v95 = 0.40 (vs true ~0.95 quantile)
        biased_v95 = 0.40
        tracker = OnlineCVaRTracker(v95=biased_v95, eval_every=200, alpha=0.95)
        for y, w in zip(ys, ws):
            tracker.update(float(y), float(w))
        res = tracker.finalize()

        # Check 1D np.ndarray shapes match identically
        expected_keys = ("budget", "cvar", "var_hat", "true_var_cvar", "variance", "ess")
        n_pts = res["budget"].shape[0]
        for key in expected_keys:
            self.assertIn(key, res)
            self.assertIsInstance(res[key], np.ndarray)
            self.assertEqual(res[key].ndim, 1)
            self.assertEqual(res[key].shape[0], n_pts)

        v_hat_ref, cvar_hat_ref, _, _ = estimate_weighted_var_cvar(ys, ws, alpha=0.95)
        mask_true = ys > biased_v95
        true_var_cvar_ref = float(np.sum(ws[mask_true] * ys[mask_true]) / np.sum(ws[mask_true]))

        self.assertAlmostEqual(float(res["var_hat"][-1]), v_hat_ref, places=10)
        self.assertAlmostEqual(float(res["cvar"][-1]), cvar_hat_ref, places=10)
        self.assertAlmostEqual(float(res["true_var_cvar"][-1]), true_var_cvar_ref, places=10)
        # Bias between estimated-VaR CVaR (~0.975) and biased-v95 CVaR (~0.70) must be exposed!
        self.assertGreater(abs(float(res["cvar"][-1]) - float(res["true_var_cvar"][-1])), 0.15)

    def test_alpha_099_propagation_and_qr_srm_parameter_non_collision(self) -> None:
        """Verify alpha=0.99 propagation and QR-SRM alpha (tail mass) vs cvar_alpha non-collision."""
        # 1. Tracker alpha=0.99 vs alpha=0.95 on the same data
        ys = np.linspace(0.0, 1.0, 1001)[1:]  # 0.001..1.000
        t95 = OnlineCVaRTracker(v95=0.99, eval_every=500, alpha=0.95)
        t99 = OnlineCVaRTracker(v95=0.99, eval_every=500, alpha=0.99)
        for y in ys:
            t95.update(float(y), 1.0)
            t99.update(float(y), 1.0)
        r95 = t95.finalize()
        r99 = t99.finalize()
        self.assertAlmostEqual(float(r95["var_hat"][-1]), 0.95, places=2)
        self.assertAlmostEqual(float(r99["var_hat"][-1]), 0.99, places=2)
        self.assertGreater(float(r99["cvar"][-1]), float(r95["cvar"][-1]) + 0.015)

        # 2. Continuous methods propagate alpha=0.99
        spec = ContinuousEpistemicSpec()
        env_mc = ContinuousEpistemicEnv(spec, np.random.default_rng(101))
        mc_99 = run_continuous_mc(env_mc, v95=0.1681, budget=800, eval_every=400, alpha=0.99)
        self.assertGreater(float(mc_99.metrics["var_hat"][-1]), 0.05)

        # Oracle proposal
        nodes = env_mc.prior.sample(np.random.default_rng(1), n=200)
        prop = grid_moment_match(nodes, np.full(200, 1.0 / 200.0))
        env_or = ContinuousEpistemicEnv(spec, np.random.default_rng(102))
        or_99 = run_continuous_oracle(env_or, v95=0.1681, budget=600, proposal=prop, eval_every=300, alpha=0.99)
        self.assertIn("var_hat", or_99.metrics)

        # CVaR-BF AIS
        env_bf = ContinuousEpistemicEnv(spec, np.random.default_rng(103))
        bf_99 = run_cvar_bf_ais(env_bf, v95=0.1681, budget=600, eval_every=300, alpha=0.99)
        self.assertIn("var_hat", bf_99.metrics)

        # 3. QR-SRM AIS: alpha (SRM tail mass) must NOT collide with cvar_alpha
        env_qr_95 = ContinuousEpistemicEnv(spec, np.random.default_rng(777))
        env_qr_99 = ContinuousEpistemicEnv(spec, np.random.default_rng(777))
        qr_95 = run_qr_srm_ais(
            env_qr_95, v95=0.1681, budget=600, batch_size=200, eval_every=300, alpha=0.05, cvar_alpha=0.95
        )
        qr_99 = run_qr_srm_ais(
            env_qr_99, v95=0.1681, budget=600, batch_size=200, eval_every=300, alpha=0.05, cvar_alpha=0.99
        )
        # Same SRM alpha=0.05 and same RNG seed => identical proposal trajectory, distinct CVaR level!
        np.testing.assert_allclose(qr_95.extras["proposal_mean"], qr_99.extras["proposal_mean"], rtol=1e-12, atol=1e-12)
        self.assertGreater(float(qr_99.metrics["var_hat"][-1]), float(qr_95.metrics["var_hat"][-1]))
        self.assertGreater(float(qr_99.metrics["cvar"][-1]), float(qr_95.metrics["cvar"][-1]))

        # 4. run_continuous end-to-end alpha = 1 - target_rate / nu = 0.99 check (when M2 has wired gpmc_ais)
        if "alpha" in inspect.signature(run_gpmc_ais).parameters:
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg = {
                    "seed": 42,
                    "output_dir": tmpdir,
                    "target_rate": 1e-4,
                    "percentile": 0.95,
                    "budget": 400,
                    "eval_every": 200,
                    "n_replications": 1,
                    "continuous": {"nu": 0.01, "quadrature_deg_trunc": 4, "quadrature_deg_normal": 4},
                    "gpmc_ais": {"batch_size": 200},
                    "jepa_cvar": {"v2_batch_size": 200},
                    "qr_srm": {"batch_size": 200},
                }
                summary = run_continuous(cfg)
                self.assertIn("final_theta_mean", summary)

    def test_online_tracker_n20000_o_n_log_n_speed(self) -> None:
        """20,000 updates with per-sample current_cvar() must finish in O(N log N) time (< 2.0 s)."""
        rng = np.random.default_rng(99)
        n = 20_000
        ys = rng.lognormal(mean=-1.2, sigma=0.6, size=n)
        ws = rng.uniform(0.4, 2.2, size=n)

        tracker = OnlineCVaRTracker(v95=0.80, eval_every=500, alpha=0.99)
        t0 = time.perf_counter()
        for i in range(n):
            tracker.update(float(ys[i]), float(ws[i]))
            _ = tracker.current_cvar()
        res = tracker.finalize()
        elapsed = time.perf_counter() - t0

        self.assertLess(elapsed, 2.0, msg=f"OnlineCVaRTracker took {elapsed:.3f}s at N=20,000 (expected < 2.0s)")
        v_ref, c_ref, _, _ = estimate_weighted_var_cvar(ys, ws, alpha=0.99)
        self.assertAlmostEqual(float(res["var_hat"][-1]), v_ref, places=10)
        self.assertAlmostEqual(float(res["cvar"][-1]), c_ref, places=10)


if __name__ == "__main__":
    unittest.main()
