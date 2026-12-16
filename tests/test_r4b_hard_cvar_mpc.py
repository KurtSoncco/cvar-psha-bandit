"""Black-box acceptance & regression tests for M6 (R4b): Hard CVaR Risk-Cap Enforcement in hjepa_mpc.py."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    CALIFORNIA_10SITE_PORTFOLIO,
    ParticleBeliefState,
)
from cvar_psha.eq_jepa.catalog import RegionBounds
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
    _select_hard_constrained_candidate,
)


class TestR4bHardCVaRMPC(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.l2 = LatentL2Generator()
        cls.l3 = MultiFidelityL3(cls.l2.periods, seed=0)
        cls.swarm_cache = HazardScenarioCache.from_catastrophic_rupture(
            cls.l2,
            mag_range=(6.2, 7.0),
            r_epi_range_km=(10.0, 28.0),
            expected_count=0.50,
            n_draws=140,
            seed=19,
        )

    def test_select_hard_constrained_candidate_helper(self) -> None:
        """_select_hard_constrained_candidate enforces feasibility first, then cost, with budget filtering and fallback."""
        cands = {
            "noop": {"objective": 0.020, "cvar_alpha": 0.145, "direct_cost": 0.0},
            "minor_repair": {"objective": 0.085, "cvar_alpha": 0.099, "direct_cost": 0.03},
            "seismic_retrofit": {"objective": 0.120, "cvar_alpha": 0.055, "direct_cost": 0.10},
            "inspect_visual": {
                "objective": 0.060,
                "cvar_alpha": 0.105,
                "direct_cost": 0.004,
                "expected_direct_cost": 0.055,
            },
        }

        # 1. Feasible exists: must choose minor_repair (cvar=0.099 <= 0.10) over cheaper infeasible noop (0.145)
        name, aid, sel, feasible, viol = _select_hard_constrained_candidate(cands, cap=0.10, cost_key="objective")
        self.assertEqual(name, "minor_repair")
        self.assertEqual(aid, ACTION_NAME_TO_ID["minor_repair"])
        self.assertTrue(feasible)
        self.assertEqual(viol, 0.0)
        self.assertLessEqual(sel["cvar_alpha"], 0.10)

        # 2. Budget cap filters by expected_direct_cost / direct_cost: budget=0.04 excludes inspect_visual (0.055) & retrofit (0.10)
        name_b, _, _, feas_b, _ = _select_hard_constrained_candidate(
            cands, cap=0.12, cost_key="objective", budget_cap=0.04
        )
        self.assertEqual(name_b, "minor_repair")
        self.assertTrue(feas_b)

        # 3. All admissible infeasible: cap=0.04 -> picks minimum-CVaR seismic_retrofit (0.055) with cap_feasible=False
        name_inf, _, sel_inf, feas_inf, viol_inf = _select_hard_constrained_candidate(
            cands, cap=0.04, cost_key="objective"
        )
        self.assertEqual(name_inf, "seismic_retrofit")
        self.assertFalse(feas_inf)
        self.assertAlmostEqual(viol_inf, 0.055 - 0.04, places=10)
        self.assertEqual(sel_inf["cvar_alpha"], 0.055)

    def test_16_case_grid_zero_avoidable_cap_violations_operational_and_rollout(self) -> None:
        """0 / 16 avoidable CVaR cap violations across a 16-case (damage_mean x cvar_cap) grid."""
        damages = (0.10, 0.25, 0.45, 0.65)
        caps = (0.06, 0.08, 0.12, 0.18)

        avoidable_op = 0
        avoidable_roll = 0

        for d_mean in damages:
            belief = ParticleBeliefState(
                n_particles=24,
                eta_init=0.20,
                alpha_pv_init=-0.06,
                damage_mean=d_mean,
                damage_std=0.05,
                seed=int(round(d_mean * 100)) + 3,
            )
            for cap in caps:
                ctrl = TwoTimescaleHJEPAMPC(
                    self.l2,
                    self.l3,
                    HJEPAMPCConfig(
                        alpha=0.99,
                        macro_cvar_cap=max(cap, 0.10),
                        meso_cvar_cap=cap,
                        dual_penalty_lambda=6.0,
                        rollout_horizon=3,
                    ),
                )
                # (a) plan_meso_operational
                p_op = ctrl.plan_meso_operational(belief, self.swarm_cache, cvar_cap=cap)
                sel_op = p_op["candidates"][p_op["selected_action"]]
                any_feas_op = any(c["cvar_alpha"] <= cap + 1e-12 for c in p_op["candidates"].values())
                if any_feas_op and sel_op["cvar_alpha"] > cap + 1e-12:
                    avoidable_op += 1
                if any_feas_op:
                    self.assertTrue(p_op["cap_feasible"])
                    self.assertEqual(p_op["cap_violation"], 0.0)

                # (b) plan_meso_rollout (3-step)
                p_roll = ctrl.plan_meso_rollout(belief, [self.swarm_cache] * 3, cvar_cap=cap, dt_days=30.0)
                sel_roll = p_roll["candidates"][p_roll["selected_action"]]
                any_feas_roll = any(c["cvar_alpha"] <= cap + 1e-12 for c in p_roll["candidates"].values())
                if any_feas_roll and sel_roll["cvar_alpha"] > cap + 1e-12:
                    avoidable_roll += 1
                if any_feas_roll:
                    self.assertTrue(p_roll["cap_feasible"])
                    self.assertEqual(p_roll["cap_violation"], 0.0)

        self.assertEqual(avoidable_op, 0)
        self.assertEqual(avoidable_roll, 0)

    def test_macro_annual_voi_and_budget_filtering_of_inspections(self) -> None:
        """Verify plan_macro_annual, compute_inspection_voi, and inspection expected_direct_cost filtering."""
        belief = ParticleBeliefState(
            n_particles=24, eta_init=0.20, alpha_pv_init=-0.06, damage_mean=0.45, damage_std=0.06, seed=9
        )
        ctrl = TwoTimescaleHJEPAMPC(
            self.l2,
            self.l3,
            HJEPAMPCConfig(alpha=0.99, macro_cvar_cap=0.10, meso_cvar_cap=0.04, rollout_horizon=3),
        )

        # 1. plan_macro_annual enforces macro_cvar_cap and keeps subgoal_meso_cvar_cap <= meso_cvar_cap
        macro = ctrl.plan_macro_annual(belief, self.swarm_cache)
        sel_macro = macro["evaluations"][macro["recommended_macro_action"]]
        any_feas_macro = any(v["cvar_alpha"] <= 0.10 + 1e-12 for v in macro["evaluations"].values())
        if any_feas_macro:
            self.assertLessEqual(sel_macro["cvar_alpha"], 0.10 + 1e-12)
            self.assertTrue(macro["cap_feasible"])
        self.assertLessEqual(macro["subgoal_meso_cvar_cap"], ctrl.cfg.meso_cvar_cap + 1e-12)

        # 2. compute_inspection_voi filters post-inspection actions by max_total_cost and enforces cap
        voi = ctrl.compute_inspection_voi(
            belief,
            ACTION_NAME_TO_ID["inspect_visual"],
            self.swarm_cache,
            cvar_cap=0.08,
            max_total_cost=0.02,
        )
        self.assertLessEqual(voi["expected_direct_cost"], 0.02 + 1e-9)

        # 3. plan_meso_operational with tight max_total_cost excludes over-budget inspection expected_direct_cost
        plan_b = ctrl.plan_meso_operational(belief, self.swarm_cache, cvar_cap=0.08, max_total_cost=0.015)
        sel_b = plan_b["candidates"][plan_b["selected_action"]]
        self.assertLessEqual(sel_b.get("expected_direct_cost", sel_b["direct_cost"]), 0.015 + 1e-9)

    def test_california_10site_portfolio_ddmac_hard_cap_unpolluted_gain_and_infeasible_fallback(self) -> None:
        """Verify 0 avoidable per-site cap violations on CALIFORNIA_10SITE_PORTFOLIO, unpolluted gain, and tight-budget safety."""
        torch.manual_seed(0)
        region = RegionBounds("ca_port", 32.0, 41.0, -124.5, -114.5, min_magnitude=2.8)
        pp_cfg = AnisotropicPPConfig.from_region(region, dim_slow=16, dim_fast=32, n_components=8)
        model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, heads=2, layers=1, pp=pp_cfg))
        model.eval()
        with torch.no_grad():
            pp_params = model.pp_head(torch.zeros(1, 16), torch.zeros(1, 32), torch.tensor([7.0]))

        ctrl = TwoTimescaleHJEPAMPC(
            self.l2,
            self.l3,
            HJEPAMPCConfig(alpha=0.99, meso_cvar_cap=0.12, dual_penalty_lambda=6.0, rollout_horizon=2),
        )
        sites = list(CALIFORNIA_10SITE_PORTFOLIO)
        beliefs = [
            ParticleBeliefState(
                n_particles=12,
                eta_init=s.true_state.eta,
                alpha_pv_init=s.true_state.alpha_pv,
                damage_mean=max(s.true_state.damage, 0.25),
                damage_std=0.05,
                seed=50 + i,
            )
            for i, s in enumerate(sites)
        ]

        # 1. Generous budget + joint RU cap: 0 avoidable per-site violations & unpolluted optimal_total_gain
        res = ctrl.coordinate_portfolio_ddmac(
            sites=sites,
            site_beliefs=beliefs,
            pp_head=model.pp_head,
            pp_params=pp_params,
            max_emergency_budget=0.40,
            cvar_cap_per_site=0.12,
            seed=7,
            joint_portfolio_cvar_cap=0.06,
            evaluate_correlated_portfolio=True,
        )
        self.assertEqual(len(res["allocations"]), len(sites))
        self.assertLessEqual(res["total_spend"], 0.40 + 1e-6)
        # Unpolluted gain must not include 1e4 lexicographic feasibility offset
        self.assertLess(abs(res["optimal_total_gain"]), 50.0)

        # Verify zero avoidable per-site cap violations on CALIFORNIA_10SITE_PORTFOLIO
        for site, bel, alloc in zip(sites, beliefs, res["allocations"]):
            if alloc["post_action_cvar"] > 0.12 + 1e-12:
                fg = site.get_frame_graph()
                cache_s = HazardScenarioCache.from_l0_l2(
                    model.pp_head,
                    pp_params,
                    self.l2,
                    site_lat=site.lat,
                    site_lon=site.lon,
                    n_draws=200,
                    seed=7 + sites.index(site),
                    vs30=site.vs30_mps,
                    use_finite_fault=True,
                )
                p_check = ctrl.plan_meso_operational(
                    bel, cache_s, cvar_cap=0.12, max_total_cost=0.40, frame_graph=fg
                )
                any_feas_s = any(
                    c["cvar_alpha"] <= 0.12 + 1e-12
                    and c.get("expected_direct_cost", c["direct_cost"]) <= 0.40 + 1e-9
                    for c in p_check["candidates"].values()
                )
                self.assertFalse(
                    any_feas_s,
                    msg=f"Avoidable cap violation at {site.name}: selected {alloc['action']} with cvar={alloc['post_action_cvar']:.4f}",
                )

        # 2. Severely infeasible total budget: must fall back gracefully without StopIteration!
        res_tight = ctrl.coordinate_portfolio_ddmac(
            sites=sites,
            site_beliefs=beliefs,
            pp_head=model.pp_head,
            pp_params=pp_params,
            max_emergency_budget=0.005,
            cvar_cap_per_site=0.05,
            seed=7,
            joint_portfolio_cvar_cap=0.03,
            evaluate_correlated_portfolio=True,
        )
        self.assertEqual(len(res_tight["allocations"]), len(sites))
        self.assertLessEqual(res_tight["total_spend"], 0.005 + 1e-6)
        self.assertLess(abs(res_tight["optimal_total_gain"]), 50.0)


if __name__ == "__main__":
    unittest.main()
