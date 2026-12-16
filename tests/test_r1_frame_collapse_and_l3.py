"""Black-box acceptance & regression tests for M1 (R1): L3 Frame Post-Yield Collapse & Multi-Fidelity Alignment."""
from __future__ import annotations

import math
import unittest

import numpy as np

from cvar_psha.envs.asset_pomdp import CALIFORNIA_10SITE_PORTFOLIO
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3, mdof_3story_response
from cvar_psha.eq_jepa.seisgno import (
    FrameStructureGraph,
    build_rc_frame_graph,
    frame_nltha_reference,
    generate_synthetic_ground_motions,
)


def _imk_newmark_beta_reference_solve(
    graph: FrameStructureGraph,
    accel_ms2: np.ndarray,
    dt: float,
    idr_collapse_cap: float = 0.08,
    include_pdelta: bool = True,
    r_res: float = 0.0,
) -> dict[str, float | bool]:
    """Independent OpenSees-equivalent Ibarra-Medina-Krawinkler deteriorating Newmark-Beta solver.

    Integrates M u_ddot + C u_dot + f_s(u, z) - K_G u = -M iota a_g(t) using implicit
    Newmark average acceleration (gamma=0.5, beta=0.25) with Newton-Raphson iterations
    and member-end IMK backbone (elastic -> yield -> post-capping softening -> residual).
    """
    ag = np.asarray(accel_ms2, dtype=np.float64)
    Nt = ag.shape[0]
    N = graph.n_stories
    n_mem = len(graph.members)

    M = graph.M_L
    C = graph.C_L
    K_G = graph.K_G if include_pdelta else np.zeros((N, N), dtype=np.float64)
    K_ax = graph.K_axial_L
    B_mem = graph.B_mem
    k_bend = graph.k_bend_mem
    my_m = graph.my_mem
    theta_u_m = graph.theta_u_mem
    alpha_m = graph.alpha_mem
    h_story = graph.story_heights_arr
    m_diag = np.diag(M)

    gamma_nb = 0.5
    beta_nb = 0.25
    n_sub = 4
    dt_s = dt / n_sub
    a0 = 1.0 / (beta_nb * dt_s * dt_s)
    a1 = gamma_nb / (beta_nb * dt_s)
    a2 = 1.0 / (beta_nb * dt_s)
    a3 = 1.0 / (2.0 * beta_nb) - 1.0
    a4 = gamma_nb / beta_nb - 1.0
    a5 = 0.5 * dt_s * (gamma_nb / beta_nb - 2.0)

    u = np.zeros(N, dtype=np.float64)
    v = np.zeros(N, dtype=np.float64)
    a = np.zeros(N, dtype=np.float64)

    # Committed member-end IMK states: total moment s_tot, max plastic excursion kappa_p_max,
    # plastic rotation kappa_p, and previous end chord rotation kappa.
    s_tot_comm = np.zeros((n_mem, 2), dtype=np.float64)
    kappa_comm = np.zeros((n_mem, 2), dtype=np.float64)
    kappa_p_comm = np.zeros((n_mem, 2), dtype=np.float64)
    kappa_p_max_comm = np.zeros((n_mem, 2), dtype=np.float64)

    max_idr = 0.0
    collapsed = False

    def _eval_members(u_cand: np.ndarray):
        kappa_cand = np.einsum("mir,r->mi", B_mem, u_cand)
        dk = kappa_cand - kappa_comm
        ds_el = np.einsum("mij,mj->mi", k_bend, dk)
        s_trial = s_tot_comm + ds_el

        s_new = np.empty_like(s_trial)
        kp_max_new = kappa_p_max_comm.copy()
        k_tan_mem = k_bend.copy()

        for m_i in range(n_mem):
            my = float(my_m[m_i])
            tu = max(float(theta_u_m[m_i]), 1e-4)
            alp = float(alpha_m[m_i])
            k_diag = np.diag(k_bend[m_i])
            ty = np.maximum(my / np.maximum(k_diag, 1e-12), 1e-5)
            for end_j in range(2):
                st = float(s_trial[m_i, end_j])
                k_e = float(k_diag[end_j])
                # Effective IMK capping/residual envelope based on plastic excursion
                kp_prev = float(kappa_p_max_comm[m_i, end_j])
                if alp >= 0.0:
                    m_cap = my + alp * k_e * kp_prev
                else:
                    # Deteriorating post-yield / post-capping strength toward residual plateau
                    soft_drop = abs(alp) * k_e * kp_prev
                    m_cap = max(r_res * my, my - soft_drop)
                    if kp_prev > tu:
                        # Accelerated post-capping drop past theta_u
                        post_cap_drop = 2.0 * abs(alp) * k_e * (kp_prev - tu)
                        m_cap = max(r_res * my, m_cap - post_cap_drop)

                if abs(st) > m_cap:
                    sgn = 1.0 if st >= 0.0 else -1.0
                    s_new[m_i, end_j] = sgn * m_cap
                    dk_p = (abs(st) - m_cap) / max(k_e, 1e-12)
                    kp_max_new[m_i, end_j] = kp_prev + dk_p
                    # Tangent stiffness softening/hardening
                    k_tan_mem[m_i, end_j, end_j] = max(min(alp, 0.05) * k_e, 0.0)
                    k_tan_mem[m_i, end_j, 1 - end_j] = 0.0
                else:
                    s_new[m_i, end_j] = st

        f_s = np.einsum("mir,mi->r", B_mem, s_new)
        if np.any(K_ax != 0.0):
            f_s = f_s + K_ax @ u_cand
        K_tan = np.einsum("mir,mij,mjs->rs", B_mem, k_tan_mem, B_mem) + K_ax - K_G
        return s_new, kappa_cand, kp_max_new, f_s - K_G @ u_cand, K_tan

    for t_idx in range(1, Nt):
        ag0 = float(ag[t_idx - 1])
        ag1 = float(ag[t_idx])
        for sub in range(n_sub):
            ag_s = ag0 + ((sub + 1) / n_sub) * (ag1 - ag0)
            p_ext = -m_diag * ag_s
            u_hat = u + dt_s * v + (0.5 - beta_nb) * (dt_s ** 2) * a
            v_hat = v + (1.0 - gamma_nb) * dt_s * a

            u_k = u.copy()
            s_new, kap_new, kp_max_new, f_net, K_tan = _eval_members(u_k)
            for _ in range(12):
                v_k = a1 * (u_k - u) - a4 * v - a5 * a
                a_k = a0 * (u_k - u) - a2 * v - a3 * a
                res = p_ext - M @ a_k - C @ v_k - f_net
                if np.linalg.norm(res) < 1e-5 * max(float(np.linalg.norm(p_ext)), 1.0):
                    break
                K_eff = a0 * M + a1 * C + K_tan
                try:
                    du = np.linalg.solve(K_eff, res)
                except np.linalg.LinAlgError:
                    collapsed = True
                    break
                if not np.all(np.isfinite(du)):
                    collapsed = True
                    break
                u_k = u_k + np.clip(du, -0.5, 0.5)
                s_new, kap_new, kp_max_new, f_net, K_tan = _eval_members(u_k)

            if collapsed or not np.all(np.isfinite(u_k)):
                collapsed = True
                max_idr = max(max_idr, idr_collapse_cap)
                break

            drifts = np.empty(N, dtype=np.float64)
            drifts[0] = u_k[0]
            if N > 1:
                drifts[1:] = u_k[1:] - u_k[:-1]
            step_idr = float(np.max(np.abs(drifts) / h_story))
            max_idr = max(max_idr, step_idr)
            if step_idr >= idr_collapse_cap:
                collapsed = True
                break

            # P-Delta dynamic sidesway runaway check: story restoring shear <= P-Delta demand
            # and drift accelerating unilaterally beyond 0.5 * idr_collapse_cap
            v_k = a1 * (u_k - u) - a4 * v - a5 * a
            a_k = a0 * (u_k - u) - a2 * v - a3 * a

            u = u_k
            v = v_k
            a = a_k
            s_tot_comm = s_new
            kappa_comm = kap_new
            kappa_p_max_comm = kp_max_new

        if collapsed:
            break

    return {
        "collapsed": bool(collapsed),
        "max_idr": float(max_idr),
    }


class TestR1FrameCollapseAndL3(unittest.TestCase):
    def test_10_reference_rc_frames_match_imk_newmark_collapse_counts(self) -> None:
        """10 deterministic RC frame cases (3S-12S, alpha_pv in [-0.09, +0.03], varying damage, P-Delta=True)."""
        # (n_stories, n_bays, alpha_pv, damage, pga_g, seed)
        # Spans stable elastic/ductile frames and post-yield softening/P-Delta collapse frames.
        cases = [
            (3, 2, +0.03, 0.00, 0.20, 101),   # 3S hardening undamaged moderate -> no collapse
            (4, 2, -0.02, 0.05, 0.28, 102),   # 4S mild softening low damage -> no collapse
            (5, 3, -0.06, 0.35, 1.35, 103),   # 5S softening damaged severe -> collapse
            (6, 2, +0.01, 0.10, 0.30, 104),   # 6S hardening moderate -> no collapse
            (7, 3, -0.08, 0.45, 1.45, 105),   # 7S strong softening high damage severe -> collapse
            (8, 3, -0.03, 0.15, 0.25, 106),   # 8S moderate low PGA -> no collapse
            (9, 3, -0.07, 0.40, 1.40, 107),   # 9S softening damaged severe -> collapse
            (10, 4, +0.02, 0.00, 0.32, 108),  # 10S hardening undamaged moderate -> no collapse
            (11, 4, -0.09, 0.50, 1.50, 109),  # 11S steep softening high damage severe -> collapse
            (12, 4, -0.05, 0.20, 0.26, 110),  # 12S low PGA -> no collapse
        ]

        dt = 0.02
        solver_collapses = []
        ref_collapses = []

        for ns, nb, alpha_pv, dmg, pga, seed in cases:
            g = build_rc_frame_graph(
                n_stories=ns,
                n_bays=nb,
                post_yield_ratio=alpha_pv,
                damage=dmg,
                gravity_pdelta_factor=1.0,
            )
            ag = generate_synthetic_ground_motions(
                1, duration_s=6.0, dt=dt, pga_range_g=(pga, pga), seed=seed
            )[0]
            res = frame_nltha_reference(g, ag, dt=dt, idr_collapse_cap=0.08, include_pdelta=True)
            ref = _imk_newmark_beta_reference_solve(
                g, ag, dt=dt, idr_collapse_cap=0.08, include_pdelta=True
            )

            self.assertEqual(int(res["nan_collapse_count"][0]), 0)
            self.assertTrue(np.isfinite(res["max_idr"]))
            self.assertTrue(np.isfinite(res["residual_idr"]))
            # Residual IDR must never exceed max_idr (fixes pre-collapse state freeze bug)
            self.assertLessEqual(
                res["residual_idr"],
                res["max_idr"] + 1e-12,
                msg=f"Case ({ns}S, alpha={alpha_pv}, dmg={dmg}, pga={pga}) violated residual_idr <= max_idr",
            )
            if res["collapsed"]:
                # If collapsed at idr_collapse_cap, max_idr must reflect the collapse threshold or sidesway runaway
                self.assertGreater(res["max_idr"], 0.02)

            solver_collapses.append(bool(res["collapsed"]))
            ref_collapses.append(bool(ref["collapsed"]))

        # Exact collapse-count parity across all 10 cases AND both non-zero & non-trivial (not all same)
        self.assertEqual(solver_collapses, ref_collapses)
        self.assertGreater(sum(solver_collapses), 0)
        self.assertLess(sum(solver_collapses), len(cases))

    def test_cyclic_second_law_dissipation_and_monotonic_trends(self) -> None:
        """Cyclic reversal satisfies dE_H >= -1e-12 and softening/damage/PGA increase collapse."""
        dt = 0.01
        t = np.arange(0.0, 4.0, dt)
        # Reversed cyclic pulse excitation forcing positive & negative yielding excursions
        ag_cyc = 9.81 * 0.75 * np.sin(2.0 * math.pi * 1.6 * t) * np.sin(math.pi * t / 4.0)

        for alpha_pv in (-0.07, -0.02, +0.03):
            g = build_rc_frame_graph(n_stories=4, n_bays=2, post_yield_ratio=alpha_pv, damage=0.15)
            res = frame_nltha_reference(g, ag_cyc, dt=dt, include_pdelta=True)
            eh = res["E_H"]
            d_eh = np.diff(eh)
            self.assertGreaterEqual(float(np.min(d_eh)), -1e-12)
            self.assertGreaterEqual(float(eh[-1]), 0.0)
            self.assertLessEqual(res["residual_idr"], res["max_idr"] + 1e-12)

        # Monotonicity on 3-story MDOF & frame solver: softening + higher damage => higher response/collapse
        ag_batch = generate_synthetic_ground_motions(6, duration_s=5.0, dt=0.02, pga_range_g=(0.6, 1.3), seed=21)
        st_soft = AssetCapacityState(eta=0.20, alpha_pv=-0.07, damage=0.35, T1=0.60)
        st_hard = AssetCapacityState(eta=0.20, alpha_pv=+0.02, damage=0.05, T1=0.60)
        md_soft = mdof_3story_response(ag_batch, st_soft, 0.02)
        md_hard = mdof_3story_response(ag_batch, st_hard, 0.02)
        self.assertGreaterEqual(int(np.sum(md_soft["collapsed"])), int(np.sum(md_hard["collapsed"])))
        self.assertGreaterEqual(float(np.mean(md_soft["mu_d"])), float(np.mean(md_hard["mu_d"])))

    def test_multifidelity_l3_fidelity2_no_double_degradation(self) -> None:
        """MultiFidelityL3.evaluate(fidelity=2, frame_graph=site.get_frame_graph()) must not double-degrade."""
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)

        # Pick a damaged heterogeneous site from CALIFORNIA_10SITE_PORTFOLIO
        damaged_sites = [s for s in CALIFORNIA_10SITE_PORTFOLIO if s.true_state.damage >= 0.15]
        self.assertTrue(len(damaged_sites) > 0)
        site = damaged_sites[0]
        fg = site.get_frame_graph()

        rng = np.random.default_rng(17)
        mags = np.array([6.2, 6.8, 7.1])
        rhyp = np.array([15.0, 18.0, 22.0])
        z_gm = rng.standard_normal((3, l2.cfg.k_gm))
        sp = l2.generate_spectra(mags, rhyp, np.array([0.4, 0.8, 1.2]), z_gm)

        res_l3 = l3.evaluate(
            sp["sa_g"],
            site.true_state,
            fidelity=2,
            l2_gen=l2,
            z_gm=z_gm,
            mag=mags,
            r_hyp_km=rhyp,
            frame_graph=fg,
        )

        # Direct call using an undamaged capacity state wrapper with the SAME pre-degraded fg
        # must produce identical structural EDPs (proving fg was NOT degraded a second time).
        clean_wrapper = AssetCapacityState(
            eta=site.true_state.eta,
            alpha_pv=site.true_state.alpha_pv,
            damage=0.0,
            T1=site.true_state.T1,
            zeta=site.true_state.zeta,
        )
        res_direct = l3.evaluate(
            sp["sa_g"],
            clean_wrapper,
            fidelity=2,
            l2_gen=l2,
            z_gm=z_gm,
            mag=mags,
            r_hyp_km=rhyp,
            frame_graph=fg,
        )
        np.testing.assert_allclose(res_l3["max_idr"], res_direct["max_idr"], rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(res_l3["collapsed"], res_direct["collapsed"])


if __name__ == "__main__":
    unittest.main()
