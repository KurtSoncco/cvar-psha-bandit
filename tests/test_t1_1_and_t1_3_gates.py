"""Unit tests for T1-1 (Hawkes Volterra L0: G24, G25) and T1-3 (Bayes-consistent L5: G28, G29)."""
from __future__ import annotations

from dataclasses import replace
import math
import unittest

import numpy as np
import torch

from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    ParticleBeliefState,
    SeismicAssetPOMDP,
    composite_im_for_state,
    modal_frequency_hz,
)
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3, mdof_3story_response
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    AnisotropicPointProcessHead,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from cvar_psha.methods.hjepa_mpc import HazardScenarioCache, TwoTimescaleHJEPAMPC


def _weighted_crps(vals: np.ndarray, weights: np.ndarray, y_true: float) -> float:
    w = weights / max(float(weights.sum()), 1e-30)
    t1 = float(np.sum(w * np.abs(vals - y_true)))
    t2 = 0.5 * float(np.sum(w[:, None] * w[None, :] * np.abs(vals[:, None] - vals[None, :])))
    return t1 - t2


class TestT11HawkesVolterraAndT13BayesL5(unittest.TestCase):
    def test_g24_exact_volterra_additivity_ftc_and_grid_convergence(self) -> None:
        """Gate G24 (T1-1): Exact I2 interval additivity, FTC against Gauss-Legendre, & 48-vs-192 convergence."""
        torch.manual_seed(0)
        head = AnisotropicPointProcessHead(AnisotropicPPConfig(dim_slow=8, dim_fast=16, n_components=6))
        with torch.no_grad():
            # High California branching ratio n ~ 0.80, short c ~ 0.01 d, slow Omori p ~ 1.10
            head.local_trig_gain.fill_(1.65)
            head.raw_log_c.fill_(-4.5)
            head.raw_p_omori.fill_(-2.3)
            # Also push alpha_etas high (> b_val) to verify truncated G-R productivity keeps n < 0.95!
            head.raw_alpha_etas.fill_(2.5)
            z_s = torch.randn(2, 8)
            z_f = torch.randn(2, 16)
            # Batch item 0: active Ridgecrest-like sequence; Batch item 1: quiet (no past events)
            ev = torch.zeros(2, 3, 5)
            ev[0, 0] = torch.tensor([1.5, 35.70, -117.50, 8.0, 6.4])
            ev[0, 1] = torch.tensor([0.2, 35.77, -117.60, 8.0, 7.1])
            ev[0, 2] = torch.tensor([0.05, 35.75, -117.60, 6.0, 4.8])
            mk = torch.tensor([[True, True, True], [False, False, False]])

            n_b, a_e, _, _ = head.hawkes_params()
            self.assertLess(float(n_b), 0.95)
            self.assertGreater(float(a_e), 0.90)

            # 1. Exact I2 interval additivity on active + quiet histories for small and large Delta
            for d1, d2 in ((0.01, 0.04), (0.05, 0.45), (1.0, 6.0)):
                t0 = torch.zeros(2)
                t1 = torch.full((2,), d1)
                t12 = torch.full((2,), d1 + d2)
                c_01 = head.interval_expected_count(z_s, z_f, t0, t1, ev, mk, t_max_override=10.0)
                c_12 = head.interval_expected_count(z_s, z_f, t1, t12, ev, mk, t_max_override=10.0)
                c_02 = head.interval_expected_count(z_s, z_f, t0, t12, ev, mk, t_max_override=10.0)
                rel_add = float(torch.max(torch.abs(c_01 + c_12 - c_02) / c_02.clamp_min(1e-12)))
                self.assertLess(rel_add, 1e-6)

            # 2. FTC check: F(d1+d2) - F(d1) vs independent composite Gauss-Legendre quadrature of m_t(s)
            gl_x, gl_w = np.polynomial.legendre.leggauss(16)
            for d1, d2 in ((0.0, 0.01), (0.01, 0.04), (0.05, 0.45), (1.0, 6.0)):
                p_end = head(z_s, z_f, torch.full((2,), d1 + d2), ev, mk, n_volterra_grid=48, t_max_override=10.0)
                diff_F = head.interval_expected_count(
                    z_s, z_f, torch.full((2,), d1), torch.full((2,), d1 + d2), ev, mk,
                    n_volterra_grid=48, t_max_override=10.0,
                ).numpy()
                tau_np = p_end["volterra_tau"].numpy()
                knots = np.concatenate([[d1], tau_np[(tau_np > d1) & (tau_np < d1 + d2)], [d1 + d2]])
                quad_I = np.zeros(2, dtype=np.float64)
                for a_k, b_k in zip(knots[:-1], knots[1:]):
                    s_nodes = torch.tensor(0.5 * (b_k - a_k) * gl_x + 0.5 * (a_k + b_k), dtype=torch.float64)
                    m_vals = head.conditional_mean_intensity(p_end, s_nodes, ev, mk).double().numpy()
                    quad_I += 0.5 * (b_k - a_k) * (m_vals @ gl_w)
                rel_ftc = float(np.max(np.abs(diff_F - quad_I) / np.maximum(quad_I, 1e-12)))
                self.assertLess(rel_ftc, 1e-5)

            # 3. Volterra grid convergence: 48-pt default vs 192-pt reference across 0.01 d .. 365 d
            for d in (0.01, 0.05, 0.5, 1.0, 6.0, 7.0, 365.0):
                h_t = torch.full((2,), d)
                p48 = head(z_s, z_f, h_t, ev, mk, n_volterra_grid=48, t_max_override=400.0)
                p192 = head(z_s, z_f, h_t, ev, mk, n_volterra_grid=192, t_max_override=400.0)
                rel_grid = float(torch.max(torch.abs(p48["total"] - p192["total"]) / p192["total"].clamp_min(1e-12)))
                self.assertLess(rel_grid, 1e-3)

            # 4. Age-awareness check (fixes old 0.25-d clock-reset defect!):
            # A 3-day-old sequence decays slower over [0, 7d] relative to its instantaneous rate than a 0.05-day-old sequence!
            ev_old = torch.tensor([[[3.0, 35.7, -117.6, 8.0, 6.5]]])
            ev_new = torch.tensor([[[0.05, 35.7, -117.6, 8.0, 6.5]]])
            mk_1 = torch.ones(1, 1, dtype=torch.bool)
            p_old_7 = head(z_s[:1], z_f[:1], torch.tensor([7.0]), ev_old, mk_1)
            p_old_1 = head(z_s[:1], z_f[:1], torch.tensor([1.0]), ev_old, mk_1)
            p_new_7 = head(z_s[:1], z_f[:1], torch.tensor([7.0]), ev_new, mk_1)
            p_new_1 = head(z_s[:1], z_f[:1], torch.tensor([1.0]), ev_new, mk_1)
            ratio_old = float(p_old_7["trig_count"] / p_old_1["trig_count"].clamp_min(1e-9))
            ratio_new = float(p_new_7["trig_count"] / p_new_1["trig_count"].clamp_min(1e-9))
            self.assertGreater(ratio_old, ratio_new * 1.4)

    def test_g25_hawkes_chapman_kolmogorov_tower_and_teacher_forced_ll(self) -> None:
        """Gate G25 (T1-1): Self-simulated Hawkes Chapman-Kolmogorov tower consistency & exact teacher-forced LL."""
        torch.manual_seed(1)
        head = AnisotropicPointProcessHead(AnisotropicPPConfig(dim_slow=8, dim_fast=16, n_components=6))
        with torch.no_grad():
            head.local_trig_gain.fill_(1.35)  # n ~ 0.75
            head.raw_log_c.fill_(-3.5)        # c ~ 0.02 d
            head.raw_p_omori.fill_(-1.8)      # p ~ 1.13
            z_s = torch.randn(1, 8)
            z_f = torch.randn(1, 16)
            ev = torch.tensor([[[1.5, 35.7, -117.5, 8.0, 5.8], [0.25, 35.77, -117.6, 8.0, 6.2]]])
            mk = torch.ones(1, 2, dtype=torch.bool)
            d1, d2 = 2.0, 5.0
            p1 = head(z_s, z_f, torch.tensor([d1]), ev, mk, t_max_override=10.0)
            p12 = head(z_s, z_f, torch.tensor([d1 + d2]), ev, mk, t_max_override=10.0)
            target_d1 = float(p1["total"].item())
            target_d2 = float((p12["total"] - p1["total"]).item())

            sims = head.simulate_hawkes_window(p1, horizon_days=d1, past_events=ev, past_mask=mk, n_sim=400, seed=42)
            counts_d1 = np.array([len(u) for u, _ in sims], dtype=np.float64)
            pe_np = ev[0].numpy()
            reissued = np.empty(len(sims), dtype=np.float64)
            for i, (u_sim, m_sim) in enumerate(sims):
                ages_all = np.concatenate([pe_np[:, 0] + d1, d1 - u_sim])
                mags_all = np.concatenate([pe_np[:, 4], m_sim])
                tok = np.zeros((1, len(ages_all), 5), dtype=np.float32)
                tok[0, :, 0] = ages_all
                tok[0, :, 1] = 35.7
                tok[0, :, 2] = -117.6
                tok[0, :, 3] = 8.0
                tok[0, :, 4] = mags_all
                p_re = head(
                    z_s, z_f, torch.tensor([d2]),
                    torch.from_numpy(tok), torch.ones(1, len(ages_all), dtype=torch.bool),
                    t_max_override=10.0,
                )
                reissued[i] = float(p_re["total"].item())

            se1 = float(counts_d1.std(ddof=1) / math.sqrt(len(counts_d1)))
            se2 = float(reissued.std(ddof=1) / math.sqrt(len(reissued)))
            self.assertLess(abs(float(counts_d1.mean()) - target_d1), 3.0 * se1 + 0.03 * target_d1)
            self.assertLess(abs(float(reissued.mean()) - target_d2), 3.0 * se2 + 0.05 * target_d2)

            # Secular Kostrov moment rate = (1 / (1 - n)) * background-only rate
            sec_m0 = float(head.secular_moment_rate_nm_yr(p1).item())
            bg_only_m0 = float((p1["mu_bg"] * 365.25 * head._mean_event_moment_nm(p1)).item())
            n_b = float(p1["branching_ratio"].item())
            self.assertAlmostEqual(sec_m0 / bg_only_m0, 1.0 / (1.0 - n_b), places=5)

        # Verify teacher-forced continuous-time Hawkes log-likelihood yields finite gradients for (n, alpha, c, p)
        head.zero_grad()
        z_s_g = torch.randn(2, 8)
        z_f_g = torch.randn(2, 16)
        ev_g = torch.tensor([
            [[1.0, 35.7, -117.6, 8.0, 5.5], [0.1, 35.7, -117.6, 8.0, 4.9]],
            [[0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]],
        ])
        mk_g = torch.tensor([[True, True], [False, False]])
        h_g = torch.tensor([7.0, 7.0])
        par_g = head(z_s_g, z_f_g, h_g, ev_g, mk_g)
        fut_dt = torch.tensor([[0.05, 0.40, 2.50], [1.20, 0.0, 0.0]])
        fut_lon = torch.full((2, 3), -117.6)
        fut_lat = torch.full((2, 3), 35.7)
        fut_dep = torch.full((2, 3), 8.0)
        fut_mag = torch.tensor([[4.6, 3.8, 3.4], [3.2, 2.8, 2.8]])
        fut_mk = torch.tensor([[True, True, True], [True, False, False]])
        ll_tf = head.log_likelihood(
            par_g, fut_lon, fut_lat, fut_dep, fut_mag, fut_mk, h_g,
            fut_dt=fut_dt, past_events=ev_g, past_mask=mk_g, teacher_forced_hawkes=True,
        )
        self.assertTrue(torch.isfinite(ll_tf).all())
        (-ll_tf.mean()).backward()
        for pname in ("local_trig_gain", "raw_alpha_etas", "raw_log_c", "raw_p_omori"):
            grad = getattr(head, pname).grad
            self.assertIsNotNone(grad)
            self.assertTrue(bool(torch.isfinite(grad).all()))
            self.assertGreater(float(grad.abs().item()), 0.0)

    def test_g28_l5_crn_permutation_invariance_martingale_and_zero_leak(self) -> None:
        """Gate G28 (T1-3): Bit-identical VoI under permutation/extra copies, Bayes martingale < 1e-3, zero true-state leak."""
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        mpc = TwoTimescaleHJEPAMPC(l2, l3)
        cache = HazardScenarioCache.from_catastrophic_rupture(l2, n_draws=96, seed=7)

        for act_name in ("inspect_visual", "inspect_shm_ndt"):
            aid = ACTION_NAME_TO_ID[act_name]
            for dm in (0.04, 0.28):
                b = ParticleBeliefState(n_particles=48, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=dm, damage_std=0.14, seed=19)
                r0 = mpc.compute_inspection_voi(b, aid, cache, cvar_cap=0.12)
                nodes, _, _, _ = mpc.build_preposterior_quadrature(b, aid)
                perm = np.random.default_rng(123).permutation(len(nodes))
                # Call extra b.copy() before re-evaluating to verify counter independence!
                for _ in range(7):
                    _ = b.copy()
                r_perm = mpc.compute_inspection_voi(b, aid, cache, cvar_cap=0.12, node_order=perm)
                self.assertEqual(r0["gross_voi"], r_perm["gross_voi"])
                self.assertEqual(r0["net_voi"], r_perm["net_voi"])
                self.assertEqual(r0["expected_post_cvar"], r_perm["expected_post_cvar"])
                self.assertEqual(r0["prior_best_action"], r_perm["prior_best_action"])
                # Exact Bayes martingale check on all 3 state coordinates
                self.assertLess(r0["martingale_err_damage"], 1e-3)
                self.assertLess(r0["martingale_err_eta"], 1e-3)
                self.assertLess(r0["martingale_err_alpha"], 1e-3)

        # Zero true-state leak check in SeismicAssetPOMDP.step_physical:
        # Two environments with IDENTICAL beliefs & seeds but DIFFERENT hidden true_state.damage
        # (and hence different true modal_periods!) must produce BIT-IDENTICAL belief updates under the same ShakeMap!
        sa_spec = l2.generate_spectra(np.array([6.5]), np.array([15.0]), np.array([0.5]), np.zeros((1, l2.cfg.k_gm)))["sa_g"][0]
        env_lo = SeismicAssetPOMDP(true_initial_state=AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.05, T1=0.60), belief_seed=77, env_seed=1)
        env_hi = SeismicAssetPOMDP(true_initial_state=AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.75, T1=0.60), belief_seed=77, env_seed=1)
        env_lo.step_physical(0, dt_days=7.0, realized_max_sa_g=0.0, realized_loss=0.1, realized_sa_spectrum=sa_spec, periods=l2.periods)
        env_hi.step_physical(0, dt_days=7.0, realized_max_sa_g=0.0, realized_loss=0.1, realized_sa_spectrum=sa_spec, periods=l2.periods)
        d_lo = np.array([p.damage for p in env_lo.belief.particles])
        d_hi = np.array([p.damage for p in env_hi.belief.particles])
        self.assertTrue(np.array_equal(d_lo, d_hi))

        # Verify ACTIONS[2] emits modal frequency in Hz near f_1(true_state)
        f_obs = env_lo.observe_inspection(ACTION_NAME_TO_ID["inspect_shm_ndt"])
        self.assertIsNotNone(f_obs)
        f_true = modal_frequency_hz(env_lo.true_state)
        self.assertGreater(f_obs, 0.8 * f_true)
        self.assertLess(f_obs, 1.2 * f_true)

    def test_g29_l5_empirical_park_ang_calibration_diversity_and_closed_loop(self) -> None:
        """Gate G29 (T1-3): Park-Ang mainshock-aftershock CI coverage, CRPS, (eta, alpha) diversity & paired-CRN MPC."""
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        mpc = TwoTimescaleHJEPAMPC(l2, l3)
        rng = np.random.default_rng(2026)

        n_bank = 48
        sa_ms = l2.generate_spectra(
            rng.uniform(5.8, 7.0, n_bank), rng.uniform(12.0, 40.0, n_bank),
            rng.standard_normal(n_bank), rng.standard_normal((n_bank, l2.cfg.k_gm)), vs30=360.0,
        )["sa_g"]
        zgm_ms = np.zeros((n_bank, l2.cfg.k_gm))
        acc_ms, dt_b = l2.synthesize_waveforms(sa_ms, T1=0.63, z_gm=zgm_ms)

        sa_as = l2.generate_spectra(
            rng.uniform(4.8, 6.2, n_bank), rng.uniform(14.0, 48.0, n_bank),
            rng.standard_normal(n_bank), rng.standard_normal((n_bank, l2.cfg.k_gm)), vs30=360.0,
        )["sa_g"]
        acc_as, _ = l2.synthesize_waveforms(sa_as, T1=0.63, z_gm=zgm_ms)

        def _legacy_step(b_leg: ParticleBeliefState, sa_ev: np.ndarray | None, obs_vis: float | None, rng_l: np.random.Generator) -> None:
            b_leg.transition_action_and_aging(0, 7.0)
            if sa_ev is not None:
                upd = []
                for p in b_leg.particles:
                    im = composite_im_for_state(p, 0.0, sa_ev, l2.periods)
                    eta_e, _, _ = p.effective_params()
                    d_inc = 0.045 * max(im / max(eta_e, 0.05) - 0.9, 0.0) ** 1.25 + float(rng_l.normal(0.0, 0.01))
                    upd.append(replace(p, damage=float(np.clip(p.damage + max(d_inc, 0.0), 0.0, 0.95))))
                b_leg.particles = upd
            if obs_vis is not None:
                d_arr = np.array([p.damage for p in b_leg.particles])
                ll = -0.5 * ((obs_vis - d_arr) / 0.12) ** 2
                ll -= ll.max()
                w = b_leg.weights * np.exp(ll)
                b_leg.weights = w / max(float(w.sum()), 1e-300)
                if 1.0 / float(np.sum(b_leg.weights ** 2)) < 0.5 * b_leg.n_particles:
                    n = b_leg.n_particles
                    pos = (rng_l.random() + np.arange(n)) / n
                    cdf = np.cumsum(b_leg.weights)
                    cdf[-1] = 1.0
                    idx = np.searchsorted(cdf, pos)
                    b_leg.particles = [
                        replace(b_leg.particles[int(k)], damage=float(np.clip(b_leg.particles[int(k)].damage + rng_l.normal(0.0, 0.008), 0.0, 0.94)))
                        for k in idx
                    ]
                    b_leg.weights = np.full(n, 1.0 / n)

        n_ep = 80
        cov_new, crps_new, crps_leg, uniq_new, uniq_leg = [], [], [], [], []
        cost_new, cost_leg, viol_new, viol_leg = [], [], [], []
        crisis_cache = HazardScenarioCache.from_catastrophic_rupture(l2, n_draws=80, expected_count=0.35, seed=17)
        cvar_cap = 0.18

        for ep in range(n_ep):
            d0 = float(np.clip(rng.normal(0.18, 0.12), 0.0, 0.75))
            eta0 = float(np.clip(rng.normal(0.22, 0.02), 0.12, 0.50))
            alp0 = float(np.clip(rng.normal(-0.06, 0.01), -0.12, 0.05))
            st_true = AssetCapacityState(eta=eta0, alpha_pv=alp0, damage=d0, T1=0.60)
            env = SeismicAssetPOMDP(true_initial_state=st_true, belief_seed=1000 + ep, env_seed=5000 + ep)
            env.belief = ParticleBeliefState(n_particles=48, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.18, damage_std=0.12, T1=0.60, seed=1000 + ep)
            b_leg = ParticleBeliefState(n_particles=48, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.18, damage_std=0.12, T1=0.60, seed=1000 + ep)
            rng_l = np.random.default_rng(7000 + ep)

            for t in range(20):
                sa_ev = None
                if t == 0:
                    idx = int(rng.integers(0, n_bank))
                    sa_ev = sa_ms[idx]
                    edp = mdof_3story_response(acc_ms[idx : idx + 1], env.true_state, dt_b)
                    env.step_physical(
                        0, dt_days=7.0, realized_sa_spectrum=sa_ev, periods=l2.periods,
                        realized_edps={"max_idr": float(edp["max_idr"][0]), "hysteretic_energy_ratio": float(edp["hysteretic_energy_ratio"][0])},
                    )
                elif rng.random() < (0.25 / (1.0 + 0.25 * t)):
                    idx = int(rng.integers(0, n_bank))
                    sa_ev = sa_as[idx]
                    edp = mdof_3story_response(acc_as[idx : idx + 1], env.true_state, dt_b)
                    env.step_physical(
                        0, dt_days=7.0, realized_sa_spectrum=sa_ev, periods=l2.periods,
                        realized_edps={"max_idr": float(edp["max_idr"][0]), "hysteretic_energy_ratio": float(edp["hysteretic_energy_ratio"][0])},
                    )
                else:
                    env.step_physical(0, dt_days=7.0)

                obs_vis = None
                if t % 3 == 0:
                    obs_vis = env.observe_inspection(ACTION_NAME_TO_ID["inspect_visual"])
                elif t % 3 == 1:
                    env.observe_inspection(ACTION_NAME_TO_ID["inspect_shm_ndt"])
                _legacy_step(b_leg, sa_ev, obs_vis, rng_l)

            d_true = env.true_state.damage
            lo90, hi90 = env.belief.damage_credible_interval(0.90)
            cov_new.append(float(lo90 - 1e-9 <= d_true <= hi90 + 1e-9))
            crps_new.append(_weighted_crps(np.array([p.damage for p in env.belief.particles]), env.belief.weights, d_true))
            crps_leg.append(_weighted_crps(np.array([p.damage for p in b_leg.particles]), b_leg.weights, d_true))
            uniq_new.append(env.belief.unique_parameter_fraction())
            uniq_leg.append(b_leg.unique_parameter_fraction())

            # Paired-CRN closed-loop decision evaluation on first 20 episodes (fast!)
            if ep < 20:
                true_b = ParticleBeliefState(n_particles=1, seed=0)
                true_b.particles = [env.true_state]
                true_b.weights = np.array([1.0])
                a_new = mpc.plan_meso_operational(env.belief, crisis_cache, cvar_cap=cvar_cap)["selected_action_id"]
                a_leg = mpc.plan_meso_operational(b_leg, crisis_cache, cvar_cap=cvar_cap)["selected_action_id"]
                # Evaluate both chosen physical actions on exact true state under paired crisis_cache
                a_new_phys = 0 if a_new in (1, 2) else a_new
                a_leg_phys = 0 if a_leg in (1, 2) else a_leg
                r_new_t = mpc.evaluate_belief_risk(true_b, a_new_phys, crisis_cache)
                r_leg_t = mpc.evaluate_belief_risk(true_b, a_leg_phys, crisis_cache)
                cost_new.append(ACTIONS[a_new].direct_cost + r_new_t["mean_loss"])
                cost_leg.append(ACTIONS[a_leg].direct_cost + r_leg_t["mean_loss"])
                viol_new.append(max(0.0, r_new_t["cvar_alpha"] - cvar_cap))
                viol_leg.append(max(0.0, r_leg_t["cvar_alpha"] - cvar_cap))

        mean_cov = float(np.mean(cov_new))
        self.assertGreaterEqual(mean_cov, 0.80)
        self.assertLessEqual(mean_cov, 0.96)
        self.assertLessEqual(float(np.mean(crps_new)), float(np.mean(crps_leg)))
        self.assertGreaterEqual(float(np.mean(uniq_new)), 0.50)
        self.assertGreater(float(np.mean(uniq_new)), float(np.mean(uniq_leg)))
        # Closed-loop CVaR-cap violation & cost non-inferior under paired CRN
        self.assertLessEqual(float(np.mean(viol_new)), float(np.mean(viol_leg)) + 0.02)
        self.assertLessEqual(float(np.mean(cost_new)), float(np.mean(cost_leg)) + 0.02)


if __name__ == "__main__":
    unittest.main()
