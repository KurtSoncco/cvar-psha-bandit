"""Phase 4: Two-Timescale Physical H-JEPA Latent MPC & VoI Controller (L5).

Implements LeCun's hierarchical latent Model Predictive Control over the
factorized state ``(z_eq, b(theta_a))``:

1. **Compound-Poisson Window Risk Propagator**: Maps single-event importance-sampled
   loss realizations ``{(y_i, w_i)}`` and L0's predicted window event count
   ``Lambda(z_eq, Delta)`` to the exact window-maximum loss distribution
   ``F_W(y) = exp(-Lambda * P(Y_cond > y))``, integrating over particle belief
   uncertainty ``b(theta_a)``.
2. **Macro Strategic Planner (Annual / Multi-Year)**: Uses slow tectonic latent
   ``z_slow`` to decide capital ``seismic_retrofit`` vs. ``minor_repair`` vs. ``noop``
   and sets the operational tail-risk subgoal ``r_bar_op`` passed top-down to the
   Meso controller.
3. **Meso Operational Controller (1-7 Day Sequence Mode)**: Uses fast undeclustered
   sequence latent ``z_fast`` to compute the **two-stage Value of Information (VoI)**
   of ``inspect_shm_ndt`` / ``inspect_visual`` (inspect first, then conditionally
   close/repair if posterior belief reveals severe damage) vs. immediate
   ``temporary_closure``, ``minor_repair``, or ``noop`` under the hard constraint
   ``CVaR_alpha[W_{t:t+Delta} | b_t, a] <= r_bar_op``.
4. **Decentralized Multi-Site Portfolio Coordinator (``DDMAC`` Lagrangian Dual)**:
   Allocates a finite emergency inspection/closure budget across the 10-site
   California portfolio during mainshock-aftershock crises.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import itertools
import math

import numpy as np

_CACHE_UID_COUNTER = itertools.count(1)

from cvar_psha.core.scoring import fissler_ziegel_score
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    ParticleBeliefState,
    PortfolioSiteSpec,
    apply_physical_action,
)
from cvar_psha.eq_jepa.l2_generator import (
    LatentL2Generator,
    finite_fault_distances,
    hypocentral_distance_km,
)
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3


@dataclass
class HJEPAMPCConfig:
    alpha: float = 0.99
    macro_cvar_cap: float = 0.28       # Annual acceptable CVaR_0.99 cap
    meso_cvar_cap: float = 0.08        # 7-day operational acceptable CVaR_0.99 cap
    dual_penalty_lambda: float = 6.0   # Augmented-Lagrangian safety violation weight
    n_scenario_samples: int = 320
    n_belief_quad: int = 5             # Quantile particles from b(theta_a) for belief expectation
    n_voi_quad: int = 5                # Gauss-Hermite observation nodes for two-stage VoI
    rollout_horizon: int = 3           # Multi-step belief-space planning horizon H
    discount_gamma: float = 0.96       # Step discount factor for receding-horizon rollouts
    aging_rate_yr: float = 0.015       # Expected annual aging drift during belief rollouts
    retrofit_lead_steps: int = 0       # Capital retrofit construction lead-time (0=instant, 1=completes next step)


def compound_poisson_window_cvar(
    event_losses: np.ndarray,
    event_weights: np.ndarray,
    expected_window_events: float,
    alpha: float = 0.99,
    n_grid: int = 1001,
    r_disp: float | None = None,
) -> dict[str, float]:
    """Exact VaR & CVaR of window peak loss ``W = max_{j=1..N} Y_j``.

    Supports both Poisson ``N ~ Poisson(Lambda)`` (``r_disp=None`` or ``r -> inf``,
    ``F_W(y) = exp(-Lambda * P(Y > y))``) and endogenous Negative-Binomial /
    Gamma-Poisson cascades ``N ~ NB(Lambda, r(z_t))`` where marginalizing the
    latent Gamma intensity yields ``F_W(y) = (1 + Lambda * P(Y > y) / r)^(-r)``.
    """
    lam = max(float(expected_window_events), 0.0)
    if lam <= 1e-12 or event_losses.size == 0:
        return {"mean_loss": 0.0, "var_alpha": 0.0, "cvar_alpha": 0.0, "prob_collapse": 0.0}

    y = np.asarray(event_losses, dtype=np.float64)
    w = np.maximum(np.asarray(event_weights, dtype=np.float64), 0.0)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return {"mean_loss": 0.0, "var_alpha": 0.0, "cvar_alpha": 0.0, "prob_collapse": 0.0}

    grid = np.linspace(0.0, 1.0, n_grid)
    # P(Y_single > g) for each grid point g
    p_exc_single = np.sum(w[:, None] * (y[:, None] > grid[None, :]), axis=0) / w_sum
    if r_disp is not None and r_disp > 0.0:
        r_val = float(r_disp)
        surv_w = 1.0 - np.power(1.0 + (lam * p_exc_single) / r_val, -r_val)
    else:
        surv_w = 1.0 - np.exp(-lam * p_exc_single)  # P(W > g)
    cdf_w = 1.0 - surv_w

    # Mean of W in [0, 1] is int_0^1 P(W > g) dg
    dg = 1.0 / (n_grid - 1)
    mean_w = float(np.trapezoid(surv_w, grid))

    # VaR_alpha: inf { g : F_W(g) >= alpha } <=> P(W > g) <= 1 - alpha
    idx_var = int(np.searchsorted(cdf_w, alpha, side="left"))
    if idx_var >= n_grid:
        var_w = 1.0
        cvar_w = 1.0
    else:
        var_w = float(grid[idx_var])
        # Rockafellar-Uryasev identity: CVaR_alpha(W) = var_w + (1/(1-alpha)) * int_{var_w}^1 P(W > g) dg
        tail_integral = float(np.trapezoid(surv_w[idx_var:], grid[idx_var:]))
        cvar_w = float(min(1.0, var_w + tail_integral / (1.0 - alpha)))

    p_coll_single = float(np.sum(w * (y >= 0.999)) / w_sum)
    if r_disp is not None and r_disp > 0.0:
        p_coll_w = 1.0 - math.pow(1.0 + (lam * p_coll_single) / float(r_disp), -float(r_disp))
    else:
        p_coll_w = 1.0 - math.exp(-lam * p_coll_single)

    return {
        "mean_loss": mean_w,
        "var_alpha": var_w,
        "cvar_alpha": cvar_w,
        "prob_collapse": p_coll_w,
        "fz_score": fissler_ziegel_score(var_w, cvar_w, np.array([mean_w]), alpha=alpha),
    }


def _fast_window_cvar(
    event_losses: np.ndarray,
    event_weights: np.ndarray,
    expected_window_events: float,
    alpha: float = 0.99,
    n_grid: int = 201,
    r_disp: float | None = None,
) -> tuple[float, float]:
    """Fast O(N log N + G log N) inner-loop ``(mean_loss, cvar_alpha)`` for rollout lookahead."""
    lam = max(float(expected_window_events), 0.0)
    if lam <= 1e-12 or event_losses.size == 0:
        return 0.0, 0.0
    y = np.asarray(event_losses, dtype=np.float64)
    w = np.maximum(np.asarray(event_weights, dtype=np.float64), 0.0)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return 0.0, 0.0

    order = np.argsort(y, kind="mergesort")
    y_s = y[order]
    cum_w = np.empty(y_s.size + 1, dtype=np.float64)
    cum_w[0] = 0.0
    np.cumsum(w[order] / w_sum, out=cum_w[1:])

    grid = np.linspace(0.0, 1.0, n_grid)
    k_idx = np.searchsorted(y_s, grid, side="right")
    p_exc_single = np.maximum(0.0, 1.0 - cum_w[k_idx])

    if r_disp is not None and r_disp > 0.0:
        r_val = float(r_disp)
        surv_w = 1.0 - np.power(1.0 + (lam * p_exc_single) / r_val, -r_val)
    else:
        surv_w = 1.0 - np.exp(-lam * p_exc_single)
    cdf_w = 1.0 - surv_w
    mean_w = float(np.trapezoid(surv_w, grid))

    idx_var = int(np.searchsorted(cdf_w, alpha, side="left"))
    if idx_var >= n_grid:
        return mean_w, 1.0
    var_w = float(grid[idx_var])
    tail_integral = float(np.trapezoid(surv_w[idx_var:], grid[idx_var:]))
    cvar_w = float(min(1.0, var_w + tail_integral / (1.0 - alpha)))
    return mean_w, cvar_w


def _transition_class(action_id: int) -> int:
    """Map actions with identical next-step structural state (``noop`` and ``temporary_closure``) to one key."""
    if action_id == ACTION_NAME_TO_ID["temporary_closure"]:
        return ACTION_NAME_TO_ID["noop"]
    return action_id


class HazardScenarioCache:
    """Pre-sampled importance-tilted ground-motion ensemble for fast MPC belief evaluation."""

    def __init__(
        self,
        sa_g: np.ndarray,
        z_gm: np.ndarray,
        weights: np.ndarray,
        expected_count: float,
        r_disp: float | None = None,
        mag: np.ndarray | None = None,
        r_rup_km: np.ndarray | None = None,
    ):
        self.sa_g = sa_g
        self.z_gm = z_gm
        self.weights = weights
        self.expected_count = expected_count
        self.r_disp = r_disp
        self.mag = mag
        self.r_rup_km = r_rup_km
        self._cache_uid = next(_CACHE_UID_COUNTER)

    @classmethod
    def from_l0_l2(
        cls,
        pp_head,
        pp_params: dict,
        l2_gen: LatentL2Generator,
        site_lat: float,
        site_lon: float,
        n_draws: int = 320,
        seed: int = 0,
        use_nb_window: bool = False,
        vs30: float | None = None,
        use_finite_fault: bool = True,
    ) -> "HazardScenarioCache":
        rng = np.random.default_rng(seed)
        scen = pp_head.sample_scenarios(
            pp_params,
            batch_idx=0,
            n_draws=n_draws,
            rng=rng,
            mag_tilt=0.80,
            min_engineering_mag=4.5,
            site_lat=site_lat,
            site_lon=site_lon,
            local_radius_km=120.0,
            spatial_temp=0.85,
        )

        # Defensive-mixture epsilon + waveform shape tilt
        def_eps = 0.15
        is_def = rng.random(n_draws) < def_eps
        d_eps = 1.15
        eps = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_eps)
        q_over_p = (1.0 - def_eps) * np.exp(d_eps * (eps - 0.5 * d_eps)) + def_eps
        iw = scen["iw_scenario"] / np.maximum(q_over_p, 1e-30)

        z_gm = rng.standard_normal((n_draws, l2_gen.cfg.k_gm))
        if use_finite_fault:
            ff = finite_fault_distances(
                site_lat,
                site_lon,
                scen["lat"],
                scen["lon"],
                scen["depth_km"],
                scen["mag"],
                strike_rad=scen.get("strike_rad", 0.0),
                u_nuc=-1.0,
                rng=rng,
                strike_jitter_deg=8.0,
            )
            r_eff = ff["r_rup_km"]
            spec = l2_gen.generate_spectra(
                scen["mag"],
                ff["r_hyp_km"],
                eps,
                z_gm,
                vs30=vs30,
                r_jb_km=ff["r_jb_km"],
                r_rup_km=ff["r_rup_km"],
                r_x_km=ff["r_x_km"],
                z_tor_km=ff["z_tor_km"],
            )
        else:
            _, r_eff = hypocentral_distance_km(site_lat, site_lon, scen["lat"], scen["lon"], scen["depth_km"])
            spec = l2_gen.generate_spectra(scen["mag"], r_eff, eps, z_gm, vs30=vs30)
        r_val = float(pp_params["r_disp"][0].detach().cpu()) if (use_nb_window and "r_disp" in pp_params) else None
        return cls(
            sa_g=spec["sa_g"],
            z_gm=z_gm,
            weights=iw,
            expected_count=scen["expected_count"],
            r_disp=r_val,
            mag=scen["mag"],
            r_rup_km=r_eff,
        )

    @classmethod
    def from_catastrophic_rupture(
        cls,
        l2_gen: LatentL2Generator,
        mag_range: tuple[float, float] = (7.2, 7.8),
        r_epi_range_km: tuple[float, float] = (3.0, 18.0),
        depth_km: float = 8.0,
        vs30: float = 240.0,
        expected_count: float = 0.018,
        n_draws: int = 320,
        seed: int = 0,
        use_finite_fault: bool = True,
    ) -> "HazardScenarioCache":
        """Construct a near-fault soft-soil catastrophic rupture ensemble for action stress testing."""
        rng = np.random.default_rng(seed)
        mags = rng.uniform(mag_range[0], mag_range[1], size=n_draws)
        r_epi = rng.uniform(r_epi_range_km[0], r_epi_range_km[1], size=n_draws)
        r_hyp = np.hypot(r_epi, depth_km)

        def_eps = 0.15
        is_def = rng.random(n_draws) < def_eps
        d_eps = 0.85
        eps = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_eps)
        q_over_p = (1.0 - def_eps) * np.exp(d_eps * (eps - 0.5 * d_eps)) + def_eps
        iw = 1.0 / np.maximum(q_over_p, 1e-30)

        z_gm = rng.standard_normal((n_draws, l2_gen.cfg.k_gm))
        if use_finite_fault:
            # Wells & Coppersmith (1994) down-dip width -> finite-fault Z_tor, R_JB, and R_rup
            width_km = np.clip(10.0 ** (-1.01 + 0.32 * mags), 2.0, 22.0)
            z_tor_km = np.clip(depth_km - 0.5 * width_km * math.sin(math.radians(78.0)), 0.0, 14.0)
            r_jb_km = r_epi
            r_rup_km = np.hypot(r_jb_km, z_tor_km)
            spec = l2_gen.generate_spectra(
                mags,
                r_hyp,
                eps,
                z_gm,
                vs30=vs30,
                r_jb_km=r_jb_km,
                r_rup_km=r_rup_km,
                r_x_km=r_jb_km,
                z_tor_km=z_tor_km,
            )
            r_eff = r_rup_km
        else:
            spec = l2_gen.generate_spectra(mags, r_hyp, eps, z_gm, vs30=vs30)
            r_eff = r_hyp
        return cls(
            sa_g=spec["sa_g"],
            z_gm=z_gm,
            weights=iw,
            expected_count=float(expected_count),
            r_disp=None,
            mag=mags,
            r_rup_km=r_eff,
        )


class TwoTimescaleHJEPAMPC:
    """Hierarchical Constrained Latent MPC over ``(z_eq, b(theta_a))``."""

    def __init__(self, l2_gen: LatentL2Generator, l3_eval: MultiFidelityL3, cfg: HJEPAMPCConfig | None = None):
        self.l2_gen = l2_gen
        self.l3_eval = l3_eval
        self.cfg = cfg or HJEPAMPCConfig()
        self._lf_loss_memo: dict[tuple, np.ndarray] = {}

    def _cached_lf_loss(self, hazard_cache: HazardScenarioCache, st_post: AssetCapacityState) -> np.ndarray:
        memo_key = (
            hazard_cache._cache_uid,
            round(st_post.eta, 3),
            round(st_post.alpha_pv, 3),
            round(st_post.damage, 2),
            bool(st_post.closed),
        )
        cached_loss = self._lf_loss_memo.get(memo_key)
        if cached_loss is None:
            if len(self._lf_loss_memo) >= 32768:
                self._lf_loss_memo.clear()
            cached_loss = self.l3_eval.evaluate(
                hazard_cache.sa_g,
                st_post,
                fidelity=0,
                mag=hazard_cache.mag,
                r_hyp_km=hazard_cache.r_rup_km,
            )["loss"]
            self._lf_loss_memo[memo_key] = cached_loss
        return cached_loss

    def evaluate_belief_risk(
        self,
        belief: ParticleBeliefState,
        action_id: int,
        hazard_cache: HazardScenarioCache,
    ) -> dict[str, float]:
        """Integrate single-event losses across belief quantiles of ``b(theta_a)`` after ``action_id``."""
        w_p = belief.weights / belief.weights.sum()
        damages = np.array([p.damage for p in belief.particles])
        order = np.argsort(damages)

        # Stratified quantile representatives of the particle belief
        q_pts = np.linspace(0.1, 0.9, self.cfg.n_belief_quad)
        cdf = np.cumsum(w_p[order])
        rep_indices = [int(order[min(np.searchsorted(cdf, q), len(order) - 1)]) for q in q_pts]

        losses_all = []
        weights_all = []
        q_weight = 1.0 / len(rep_indices)
        for r_idx in rep_indices:
            st_post = apply_physical_action(belief.particles[r_idx], action_id)
            losses_all.append(self._cached_lf_loss(hazard_cache, st_post))
            weights_all.append(hazard_cache.weights * q_weight)

        y_comb = np.concatenate(losses_all)
        w_comb = np.concatenate(weights_all)
        risk = compound_poisson_window_cvar(
            y_comb, w_comb, hazard_cache.expected_count, alpha=self.cfg.alpha, r_disp=hazard_cache.r_disp
        )
        direct_cost = ACTIONS[action_id].direct_cost
        risk["direct_cost"] = direct_cost
        risk["expected_total_cost"] = direct_cost + risk["mean_loss"]
        return risk

    def _penalized_objective(self, expected_total_cost: float, cvar_val: float, cvar_cap: float) -> float:
        violation = max(0.0, cvar_val - cvar_cap)
        return expected_total_cost + self.cfg.dual_penalty_lambda * (violation + 2.0 * violation ** 2)

    def plan_macro_annual(
        self,
        belief: ParticleBeliefState,
        annual_hazard_cache: HazardScenarioCache,
    ) -> dict:
        """Upper-level H-JEPA Planner: annual capital maintenance + subgoal generation."""
        candidates = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]
        evals = {}
        best_a = candidates[0]
        best_obj = float("inf")
        for a in candidates:
            r = self.evaluate_belief_risk(belief, a, annual_hazard_cache)
            # Amortize capital action direct cost over 4-quarter annual planning horizon
            amortized_cost = 0.25 * r["direct_cost"] + r["mean_loss"]
            obj = self._penalized_objective(amortized_cost, r["cvar_alpha"], self.cfg.macro_cvar_cap)
            r["objective"] = obj
            evals[ACTIONS[a].name] = r
            if obj < best_obj:
                best_obj = obj
                best_a = a

        # Top-down H-JEPA subgoal: tighten 7-day operational cap if residual annual CVaR is elevated
        post_cvar = evals[ACTIONS[best_a].name]["cvar_alpha"]
        subgoal_meso_cap = float(
            np.clip(self.cfg.meso_cvar_cap * (1.0 - 0.35 * (post_cvar / max(self.cfg.macro_cvar_cap, 1e-4))), 0.05, 0.18)
        )
        return {
            "recommended_macro_action_id": best_a,
            "recommended_macro_action": ACTIONS[best_a].name,
            "subgoal_meso_cvar_cap": subgoal_meso_cap,
            "evaluations": evals,
        }

    def compute_inspection_voi(
        self,
        belief: ParticleBeliefState,
        inspect_action_id: int,
        hazard_cache: HazardScenarioCache,
        cvar_cap: float,
        max_total_cost: float | None = None,
        ignore_retrofit_lead: bool = True,
    ) -> dict[str, float]:
        """Compute exact preposterior two-stage Value of Information (VoI) of an inspection.

        Compares:
          - Prior best non-inspection action ``min_{a in {noop, close, repair, retrofit}} J(b, a)``
          - Preposterior expected objective ``c_insp + E_o[ min_{a'} J(b_post(o), a') ]``
            integrated over Gauss-Hermite quadrature of ``o ~ p(o | b)``.
        """
        insp_cost = ACTIONS[inspect_action_id].direct_cost
        all_follow = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]
        if max_total_cost is not None:
            follow_actions = [
                a for a in all_follow if insp_cost + ACTIONS[a].direct_cost <= float(max_total_cost) + 1e-9
            ] or [ACTION_NAME_TO_ID["noop"]]
        else:
            follow_actions = all_follow

        prior_objs = {}
        for a in follow_actions:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (not ignore_retrofit_lead and self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                else a
            )
            r = dict(self.evaluate_belief_risk(belief, eff_a, hazard_cache))
            if eff_a != a:
                r["direct_cost"] = ACTIONS[a].direct_cost
                r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
            prior_objs[a] = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cvar_cap)
        best_prior_obj = min(prior_objs.values())

        obs_sigma = ACTIONS[inspect_action_id].obs_sigma
        assert obs_sigma is not None
        mu_d, sd_d = belief.damage_mean_and_std()
        pred_obs_sd = math.hypot(sd_d, obs_sigma)

        gh_x, gh_w = np.polynomial.hermite.hermgauss(self.cfg.n_voi_quad)
        gh_w = gh_w / math.sqrt(math.pi)
        obs_nodes = np.clip(mu_d + math.sqrt(2.0) * pred_obs_sd * gh_x, 0.0, 0.96)

        exp_post_obj = 0.0
        exp_post_cvar = 0.0
        exp_followup_cost = 0.0
        switch_prob = 0.0
        prior_node_objs = {a: 0.0 for a in follow_actions}
        best_prior_a = min(prior_objs, key=prior_objs.get)

        for o_val, w_node in zip(obs_nodes, gh_w):
            b_post = belief.copy()
            b_post.assimilate_inspection(float(o_val), obs_sigma)
            node_best_obj = float("inf")
            node_best_cvar = 1.0
            node_best_a = best_prior_a
            for a in follow_actions:
                eff_a = (
                    ACTION_NAME_TO_ID["noop"]
                    if (not ignore_retrofit_lead and self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                    else a
                )
                r_post = dict(self.evaluate_belief_risk(b_post, eff_a, hazard_cache))
                if eff_a != a:
                    r_post["direct_cost"] = ACTIONS[a].direct_cost
                    r_post["expected_total_cost"] = ACTIONS[a].direct_cost + r_post["mean_loss"]
                obj_post = self._penalized_objective(r_post["expected_total_cost"], r_post["cvar_alpha"], cvar_cap)
                prior_node_objs[a] += float(w_node) * obj_post
                if obj_post < node_best_obj:
                    node_best_obj = obj_post
                    node_best_cvar = r_post["cvar_alpha"]
                    node_best_a = a
            exp_post_obj += float(w_node) * node_best_obj
            exp_post_cvar += float(w_node) * node_best_cvar
            exp_followup_cost += float(w_node) * ACTIONS[node_best_a].direct_cost
            if node_best_a != best_prior_a:
                switch_prob += float(w_node)

        matched_prior_best = min(prior_node_objs.values())
        gross_voi = float(max(0.0, matched_prior_best - exp_post_obj))
        net_voi = float(gross_voi - insp_cost)  # > 0 means inspection strictly improves expected objective!
        total_with_insp = float(best_prior_obj - net_voi)

        return {
            "gross_voi": float(max(0.0, gross_voi)),
            "net_voi": float(net_voi),
            "expected_objective_with_inspection": float(total_with_insp),
            "expected_post_cvar": float(exp_post_cvar),
            "expected_followup_cost": float(exp_followup_cost),
            "expected_direct_cost": float(insp_cost + exp_followup_cost),
            "decision_switch_prob": float(switch_prob),
            "prior_best_action": ACTIONS[best_prior_a].name,
        }

    def plan_meso_operational(
        self,
        belief: ParticleBeliefState,
        meso_hazard_cache: HazardScenarioCache,
        cvar_cap: float | None = None,
        max_total_cost: float | None = None,
        ignore_retrofit_lead: bool = False,
    ) -> dict:
        """Lower-level 1-7 day H-JEPA Operational MPC (closures, VoI inspections, repairs)."""
        cap = self.cfg.meso_cvar_cap if cvar_cap is None else float(cvar_cap)
        direct_candidates = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]
        table: dict[str, dict] = {}
        best_name = "noop"
        best_action_id = 0
        best_obj = float("inf")

        for a in direct_candidates:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (not ignore_retrofit_lead and self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                else a
            )
            r = dict(self.evaluate_belief_risk(belief, eff_a, meso_hazard_cache))
            if eff_a != a:
                r["direct_cost"] = ACTIONS[a].direct_cost
                r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
            r["expected_direct_cost"] = r["direct_cost"]
            obj = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cap)
            r["objective"] = obj
            table[ACTIONS[a].name] = r
            if (max_total_cost is None or r["direct_cost"] <= float(max_total_cost) + 1e-9) and obj < best_obj:
                best_obj = obj
                best_name = ACTIONS[a].name
                best_action_id = a

        # Evaluate epistemic physical actions (two-stage inspect -> act)
        for insp_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
            voi_res = self.compute_inspection_voi(
                belief,
                insp_id,
                meso_hazard_cache,
                cap,
                max_total_cost=max_total_cost,
                ignore_retrofit_lead=ignore_retrofit_lead,
            )
            name = ACTIONS[insp_id].name
            table[name] = {
                "direct_cost": ACTIONS[insp_id].direct_cost,
                "expected_followup_cost": voi_res["expected_followup_cost"],
                "expected_direct_cost": voi_res["expected_direct_cost"],
                "cvar_alpha": voi_res["expected_post_cvar"],
                "objective": voi_res["expected_objective_with_inspection"],
                "gross_voi": voi_res["gross_voi"],
                "net_voi": voi_res["net_voi"],
                "decision_switch_prob": voi_res["decision_switch_prob"],
            }
            if (
                max_total_cost is None or voi_res["expected_direct_cost"] <= float(max_total_cost) + 1e-9
            ) and voi_res["expected_objective_with_inspection"] < best_obj:
                best_obj = voi_res["expected_objective_with_inspection"]
                best_name = name
                best_action_id = insp_id

        return {
            "selected_action_id": best_action_id,
            "selected_action": best_name,
            "selected_objective": best_obj,
            "cvar_cap": cap,
            "candidates": table,
        }

    def _evaluate_belief_risk_quad(
        self,
        belief: ParticleBeliefState,
        action_id: int,
        hazard_cache: HazardScenarioCache,
        n_quad: int,
    ) -> dict[str, float]:
        """Evaluate belief risk with lightweight ``_fast_window_cvar`` for rollout/VoI nodes."""
        n_q = max(1, int(n_quad))
        if n_q == 1:
            st_post = apply_physical_action(belief.mean_state(), action_id)
            y_comb = self._cached_lf_loss(hazard_cache, st_post)
            w_comb = hazard_cache.weights
        else:
            w_p = belief.weights / belief.weights.sum()
            damages = np.array([p.damage for p in belief.particles])
            order = np.argsort(damages)
            q_pts = np.linspace(0.15, 0.85, n_q)
            cdf = np.cumsum(w_p[order])
            rep_indices = [int(order[min(np.searchsorted(cdf, q), len(order) - 1)]) for q in q_pts]

            losses_all = []
            weights_all = []
            q_weight = 1.0 / len(rep_indices)
            for r_idx in rep_indices:
                st_post = apply_physical_action(belief.particles[r_idx], action_id)
                losses_all.append(self._cached_lf_loss(hazard_cache, st_post))
                weights_all.append(hazard_cache.weights * q_weight)
            y_comb = np.concatenate(losses_all)
            w_comb = np.concatenate(weights_all)

        mean_loss, cvar_alpha = _fast_window_cvar(
            y_comb,
            w_comb,
            hazard_cache.expected_count,
            alpha=self.cfg.alpha,
            n_grid=201,
            r_disp=hazard_cache.r_disp,
        )
        direct_cost = ACTIONS[action_id].direct_cost
        return {
            "mean_loss": mean_loss,
            "cvar_alpha": cvar_alpha,
            "direct_cost": direct_cost,
            "expected_total_cost": direct_cost + mean_loss,
        }

    def _deterministic_belief_step(
        self,
        belief: ParticleBeliefState,
        action_id: int,
        hazard_cache: HazardScenarioCache,
        dt_days: float,
    ) -> ParticleBeliefState:
        """Propagate particle belief forward one planning step (action + aging + expected fatigue)."""
        nxt = belief.copy()
        d_age = self.cfg.aging_rate_yr * (max(float(dt_days), 0.0) / 365.25)
        t1 = belief.particles[0].T1
        j_t1 = int(np.argmin(np.abs(self.l2_gen.periods - t1)))
        w_sum = float(hazard_cache.weights.sum())
        if w_sum > 0.0 and hazard_cache.expected_count > 1e-9:
            w_n = hazard_cache.weights / w_sum
            p_event = 1.0 - math.exp(-max(float(hazard_cache.expected_count), 0.0))
            exp_sa = p_event * float(np.sum(w_n * hazard_cache.sa_g[:, j_t1]))
        else:
            exp_sa = 0.0

        updated = []
        for p in nxt.particles:
            p_act = apply_physical_action(p, action_id)
            eta_eff, _, _ = p_act.effective_params()
            mu_approx = exp_sa / max(eta_eff, 0.05) if exp_sa > 0.02 else 0.0
            d_eq = 0.045 * max(mu_approx - 0.9, 0.0) ** 1.25
            d_new = float(np.clip(p_act.damage + d_age + d_eq, 0.0, 0.95))
            updated.append(replace(p_act, damage=d_new, closed=False))
        nxt.particles = updated
        return nxt

    def _single_state_belief(self, base_state: AssetCapacityState, damage: float) -> ParticleBeliefState:
        """Construct a 1-particle deterministic belief proxy for fast continuation table lookup."""
        bel = ParticleBeliefState.__new__(ParticleBeliefState)
        bel.n_particles = 1
        bel.rng = np.random.default_rng(0)
        bel.particles = [replace(base_state, damage=float(np.clip(damage, 0.0, 0.95)), closed=False)]
        bel.weights = np.ones(1, dtype=np.float64)
        return bel

    def _continuation_rollout_value(
        self,
        belief: ParticleBeliefState,
        caches: list[HazardScenarioCache],
        step_idx: int,
        cap: float,
        dt_days: float,
    ) -> float:
        """Recursive receding-horizon continuation value sharing ``noop``/``temporary_closure`` subtrees."""
        if step_idx >= len(caches):
            return 0.0
        cache = caches[step_idx]
        follow_actions = (
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        )
        cont_by_class: dict[int, float] = {}
        if step_idx + 1 < len(caches):
            for c_act in (
                ACTION_NAME_TO_ID["noop"],
                ACTION_NAME_TO_ID["minor_repair"],
                ACTION_NAME_TO_ID["seismic_retrofit"],
            ):
                b_nxt = self._deterministic_belief_step(belief, c_act, cache, dt_days)
                cont_by_class[c_act] = self.cfg.discount_gamma * self._continuation_rollout_value(
                    b_nxt, caches, step_idx + 1, cap, dt_days
                )
        else:
            for c_act in (
                ACTION_NAME_TO_ID["noop"],
                ACTION_NAME_TO_ID["minor_repair"],
                ACTION_NAME_TO_ID["seismic_retrofit"],
            ):
                cont_by_class[c_act] = 0.0

        best_val = float("inf")
        for a in follow_actions:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                else a
            )
            r = self._evaluate_belief_risk_quad(belief, eff_a, cache, n_quad=1)
            if eff_a != a:
                r = dict(r)
                r["direct_cost"] = ACTIONS[a].direct_cost
                r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
            j_step = (
                self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cap)
                + cont_by_class[_transition_class(a)]
            )
            if j_step < best_val:
                best_val = j_step
        return best_val

    def plan_meso_rollout(
        self,
        belief: ParticleBeliefState,
        hazard_caches: HazardScenarioCache | Sequence[HazardScenarioCache],
        cvar_cap: float | None = None,
        horizon: int | None = None,
        dt_days: float = 30.0,
        include_inspections: bool = True,
        max_total_cost: float | None = None,
    ) -> dict:
        """Multi-step receding-horizon belief-space MPC with multi-step preposterior VoI.

        Captures multi-period capital benefits of ``minor_repair`` and ``seismic_retrofit``
        across upcoming quiet/swarm hazard windows rather than myopically repeating
        single-step ``temporary_closure`` or ``noop``.
        """
        cap = self.cfg.meso_cvar_cap if cvar_cap is None else float(cvar_cap)
        if isinstance(hazard_caches, HazardScenarioCache):
            h_steps = max(1, int(self.cfg.rollout_horizon if horizon is None else horizon))
            caches = [hazard_caches] * h_steps
        else:
            seq = list(hazard_caches)
            if not seq:
                raise ValueError("hazard_caches sequence must be non-empty")
            h_steps = max(1, int(len(seq) if horizon is None else horizon))
            if len(seq) >= h_steps:
                caches = seq[:h_steps]
            else:
                caches = seq + [seq[-1]] * (h_steps - len(seq))

        direct_candidates = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]

        if h_steps == 1:
            if include_inspections:
                res_1 = self.plan_meso_operational(
                    belief, caches[0], cvar_cap=cap, max_total_cost=max_total_cost
                )
                res_1["rollout_horizon"] = 1
                return res_1
            table_1: dict[str, dict] = {}
            best_name_1 = "noop"
            best_id_1 = 0
            best_obj_1 = float("inf")
            for a in direct_candidates:
                eff_a = (
                    ACTION_NAME_TO_ID["noop"]
                    if (self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                    else a
                )
                r = dict(self.evaluate_belief_risk(belief, eff_a, caches[0]))
                if eff_a != a:
                    r["direct_cost"] = ACTIONS[a].direct_cost
                    r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
                r["expected_direct_cost"] = r["direct_cost"]
                obj = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cap)
                r["objective"] = obj
                table_1[ACTIONS[a].name] = r
                if (max_total_cost is None or r["direct_cost"] <= float(max_total_cost) + 1e-9) and obj < best_obj_1:
                    best_obj_1 = obj
                    best_name_1 = ACTIONS[a].name
                    best_id_1 = a
            return {
                "selected_action_id": best_id_1,
                "selected_action": best_name_1,
                "selected_objective": best_obj_1,
                "cvar_cap": cap,
                "rollout_horizon": 1,
                "candidates": table_1,
            }

        # Exact continuation sharing between noop and temporary_closure (only 3 distinct next-step beliefs)
        cont_0: dict[int, float] = {}
        for c_act in (
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ):
            b1 = self._deterministic_belief_step(belief, c_act, caches[0], dt_days)
            cont_0[c_act] = self.cfg.discount_gamma * self._continuation_rollout_value(
                b1, caches, 1, cap, dt_days
            )

        table: dict[str, dict] = {}
        best_name = "noop"
        best_action_id = 0
        best_obj = float("inf")

        for a in direct_candidates:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                else a
            )
            r0 = dict(self.evaluate_belief_risk(belief, eff_a, caches[0]))
            if eff_a != a:
                r0["direct_cost"] = ACTIONS[a].direct_cost
                r0["expected_total_cost"] = ACTIONS[a].direct_cost + r0["mean_loss"]
            r0["expected_direct_cost"] = r0["direct_cost"]
            j0 = self._penalized_objective(r0["expected_total_cost"], r0["cvar_alpha"], cap)
            cont = cont_0[_transition_class(a)]
            total_obj = j0 + cont
            r0["immediate_objective"] = j0
            r0["continuation_value"] = cont
            r0["objective"] = total_obj
            table[ACTIONS[a].name] = r0
            if (max_total_cost is None or r0["direct_cost"] <= float(max_total_cost) + 1e-9) and total_obj < best_obj:
                best_obj = total_obj
                best_name = ACTIONS[a].name
                best_action_id = a

        if not include_inspections:
            return {
                "selected_action_id": best_action_id,
                "selected_action": best_name,
                "selected_objective": best_obj,
                "cvar_cap": cap,
                "rollout_horizon": h_steps,
                "candidates": table,
            }

        best_prior_a = best_action_id
        best_prior_obj = best_obj

        # Precompute 5-point posterior-damage continuation table shared across both inspection modes
        mu_d, sd_d = belief.damage_mean_and_std()
        mean_st = belief.mean_state()
        spread = max(sd_d, 0.04)
        d_grid = np.linspace(max(0.0, mu_d - 2.5 * spread), min(0.92, mu_d + 2.5 * spread), 5)
        v1_grid: dict[int, np.ndarray] = {}
        for c_act in (ACTION_NAME_TO_ID["noop"], ACTION_NAME_TO_ID["minor_repair"]):
            vals = np.empty(d_grid.size, dtype=np.float64)
            for idx_g, d_val in enumerate(d_grid):
                b_proxy = self._single_state_belief(mean_st, float(d_val))
                b_p1 = self._deterministic_belief_step(b_proxy, c_act, caches[0], dt_days)
                vals[idx_g] = self.cfg.discount_gamma * self._continuation_rollout_value(
                    b_p1, caches, 1, cap, dt_days
                )
            v1_grid[c_act] = vals
        retrofit_cont = cont_0[ACTION_NAME_TO_ID["seismic_retrofit"]]

        gh_x, gh_w = np.polynomial.hermite.hermgauss(self.cfg.n_voi_quad)
        gh_w = gh_w / math.sqrt(math.pi)

        for insp_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
            insp_cost = ACTIONS[insp_id].direct_cost
            if max_total_cost is not None:
                follow_cands = [
                    a for a in direct_candidates if insp_cost + ACTIONS[a].direct_cost <= float(max_total_cost) + 1e-9
                ] or [ACTION_NAME_TO_ID["noop"]]
            else:
                follow_cands = direct_candidates
            obs_sigma = ACTIONS[insp_id].obs_sigma
            assert obs_sigma is not None
            pred_obs_sd = math.hypot(sd_d, obs_sigma)
            obs_nodes = np.clip(mu_d + math.sqrt(2.0) * pred_obs_sd * gh_x, 0.0, 0.96)

            exp_post_obj = 0.0
            exp_post_cvar = 0.0
            exp_followup_cost = 0.0
            switch_prob = 0.0
            prior_node_objs = {a: 0.0 for a in follow_cands}
            for o_val, w_node in zip(obs_nodes, gh_w):
                b_post = belief.copy()
                b_post.assimilate_inspection(float(o_val), obs_sigma)
                mu_post, _ = b_post.damage_mean_and_std()
                node_best_obj = float("inf")
                node_best_cvar = 1.0
                node_best_a = best_prior_a
                for a in follow_cands:
                    eff_a = (
                        ACTION_NAME_TO_ID["noop"]
                        if (self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                        else a
                    )
                    r_p = dict(self._evaluate_belief_risk_quad(b_post, eff_a, caches[0], n_quad=3))
                    if eff_a != a:
                        r_p["direct_cost"] = ACTIONS[a].direct_cost
                        r_p["expected_total_cost"] = ACTIONS[a].direct_cost + r_p["mean_loss"]
                    j_p0 = self._penalized_objective(r_p["expected_total_cost"], r_p["cvar_alpha"], cap)
                    c_cls = _transition_class(a)
                    if c_cls == ACTION_NAME_TO_ID["seismic_retrofit"]:
                        cont_p = retrofit_cont
                    else:
                        cont_p = float(np.interp(mu_post, d_grid, v1_grid[c_cls]))
                    j_tot = j_p0 + cont_p
                    prior_node_objs[a] += float(w_node) * j_tot
                    if j_tot < node_best_obj:
                        node_best_obj = j_tot
                        node_best_cvar = r_p["cvar_alpha"]
                        node_best_a = a
                exp_post_obj += float(w_node) * node_best_obj
                exp_post_cvar += float(w_node) * node_best_cvar
                exp_followup_cost += float(w_node) * ACTIONS[node_best_a].direct_cost
                if node_best_a != best_prior_a:
                    switch_prob += float(w_node)

            # Blackwell-consistent gross VoI on the matched quadrature evaluation functional
            matched_prior_best = min(prior_node_objs.values())
            gross_voi_matched = float(max(0.0, matched_prior_best - exp_post_obj))
            net_voi = float(gross_voi_matched - insp_cost)
            total_with_insp = float(best_prior_obj - net_voi)
            exp_dir_cost = float(insp_cost + exp_followup_cost)
            name = ACTIONS[insp_id].name
            table[name] = {
                "direct_cost": insp_cost,
                "expected_followup_cost": float(exp_followup_cost),
                "expected_direct_cost": exp_dir_cost,
                "cvar_alpha": float(exp_post_cvar),
                "objective": float(total_with_insp),
                "gross_voi": gross_voi_matched,
                "net_voi": float(net_voi),
                "decision_switch_prob": float(switch_prob),
            }
            if (max_total_cost is None or exp_dir_cost <= float(max_total_cost) + 1e-9) and total_with_insp < best_obj:
                best_obj = float(total_with_insp)
                best_name = name
                best_action_id = insp_id

        return {
            "selected_action_id": best_action_id,
            "selected_action": best_name,
            "selected_objective": best_obj,
            "cvar_cap": cap,
            "rollout_horizon": h_steps,
            "candidates": table,
        }

    def compare_all_actions(
        self,
        belief: ParticleBeliefState,
        hazard_cache: HazardScenarioCache,
        cvar_cap: float | None = None,
        ignore_retrofit_lead: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Evaluate all 6 physical/epistemic actions plus expected structural EDPs."""
        cap = self.cfg.meso_cvar_cap if cvar_cap is None else float(cvar_cap)
        plan = self.plan_meso_operational(
            belief, hazard_cache, cvar_cap=cap, ignore_retrofit_lead=ignore_retrofit_lead
        )
        w_n = hazard_cache.weights / max(float(hazard_cache.weights.sum()), 1e-12)
        mean_st = belief.mean_state()

        out: dict[str, dict[str, float]] = {}
        for act_id, spec in ACTIONS.items():
            row = dict(plan["candidates"][spec.name])
            st_post = apply_physical_action(mean_st, act_id)
            edp = self.l3_eval.evaluate(
                hazard_cache.sa_g,
                st_post,
                fidelity=0,
                mag=hazard_cache.mag,
                r_hyp_km=hazard_cache.r_rup_km,
            )
            row["mean_max_idr"] = float(np.sum(w_n * edp["max_idr"]))
            row["mean_base_shear_ratio"] = float(np.sum(w_n * edp["base_shear_ratio"]))
            row["mean_pfa_g"] = float(np.sum(w_n * edp["peak_floor_accel_g"]))
            out[spec.name] = row
        out["_selected"] = {"action": plan["selected_action"], "cvar_cap": cap}  # type: ignore[assignment]
        return out

    def coordinate_portfolio_ddmac(
        self,
        sites: list[PortfolioSiteSpec],
        site_beliefs: list[ParticleBeliefState],
        pp_head,
        pp_params: dict,
        max_emergency_budget: float = 0.08,
        cvar_cap_per_site: float = 0.12,
        seed: int = 0,
        use_rollout: bool = False,
        upcoming_pp_params: Sequence[dict] | None = None,
        use_finite_fault: bool = True,
    ) -> dict:
        """Decentralized portfolio action allocation via Lagrangian dual coordination (DDMAC pattern)."""
        site_plans = []
        for idx, (site, bel) in enumerate(zip(sites, site_beliefs)):
            cache = HazardScenarioCache.from_l0_l2(
                pp_head,
                pp_params,
                self.l2_gen,
                site_lat=site.lat,
                site_lon=site.lon,
                n_draws=200,
                seed=seed + idx,
                vs30=site.vs30_mps,
                use_finite_fault=use_finite_fault,
            )
            if use_rollout:
                if upcoming_pp_params:
                    seq_caches = [cache] + [
                        HazardScenarioCache.from_l0_l2(
                            pp_head,
                            up_par,
                            self.l2_gen,
                            site_lat=site.lat,
                            site_lon=site.lon,
                            n_draws=160,
                            seed=seed + 100 * (u_i + 1) + idx,
                            vs30=site.vs30_mps,
                            use_finite_fault=use_finite_fault,
                        )
                        for u_i, up_par in enumerate(upcoming_pp_params)
                    ]
                else:
                    seq_caches = [cache] * max(2, self.cfg.rollout_horizon)
                plan = self.plan_meso_rollout(
                    bel, seq_caches, cvar_cap=cvar_cap_per_site, max_total_cost=max_emergency_budget
                )
            else:
                plan = self.plan_meso_operational(
                    bel, cache, cvar_cap=cvar_cap_per_site, max_total_cost=max_emergency_budget
                )
            noop_cvar = float(plan["candidates"]["noop"]["cvar_alpha"])
            noop_cap_pen = 45.0 * max(0.0, noop_cvar - cvar_cap_per_site)
            noop_obj = (plan["candidates"]["noop"]["objective"] + noop_cap_pen) * site.importance_weight
            gains = []
            for act_id, spec in ACTIONS.items():
                cand = plan["candidates"][spec.name]
                eff_cost = float(cand.get("expected_direct_cost", spec.direct_cost))
                if act_id != 0 and eff_cost > max_emergency_budget + 1e-9:
                    continue
                cand_cvar = float(cand["cvar_alpha"])
                cand_cap_pen = 45.0 * max(0.0, cand_cvar - cvar_cap_per_site)
                cand_obj = (cand["objective"] + cand_cap_pen) * site.importance_weight
                gains.append((act_id, eff_cost, noop_obj - cand_obj, cand_cvar))
            site_plans.append({"site": site.name, "gains": gains, "noop_cvar": noop_cvar})

        def _cost_of(s_idx: int, a_id: int) -> float:
            return next(c for a, c, _, _ in site_plans[s_idx]["gains"] if a == a_id)

        # Dual ascent on shared budget constraint sum_s expected_direct_cost(a_s) <= max_emergency_budget
        lam_dual = 0.0
        lr_dual = 5.0
        chosen = [0] * len(sites)
        for _ in range(80):
            total_spend = 0.0
            for s_i, sp in enumerate(site_plans):
                best_a = 0
                best_val = -1e18
                for act_id, cost, net_gain, _ in sp["gains"]:
                    val = net_gain - lam_dual * cost
                    if val > best_val:
                        best_val = val
                        best_a = act_id
                chosen[s_i] = best_a
                total_spend += _cost_of(s_i, best_a)
            if total_spend <= max_emergency_budget + 1e-9 and lam_dual == 0.0:
                break
            lam_dual = max(0.0, lam_dual + lr_dual * (total_spend - max_emergency_budget))

        # Hard feasibility projection if discrete action costs still exceed budget
        total_spend = sum(_cost_of(s_i, a) for s_i, a in enumerate(chosen))
        while total_spend > max_emergency_budget + 1e-9:
            best_step = None
            best_ratio = float("inf")
            for s_i, a_cur in enumerate(chosen):
                c_cur = _cost_of(s_i, a_cur)
                if c_cur <= 0.0:
                    continue
                g_cur = next(g for a, _, g, _ in site_plans[s_i]["gains"] if a == a_cur)
                for a_alt, c_alt, g_alt, _ in site_plans[s_i]["gains"]:
                    if c_alt < c_cur - 1e-9:
                        ratio = max(0.0, g_cur - g_alt) / (c_cur - c_alt)
                        if ratio < best_ratio:
                            best_ratio = ratio
                            best_step = (s_i, a_alt)
            if best_step is None:
                break
            chosen[best_step[0]] = best_step[1]
            total_spend = sum(_cost_of(s_i, a) for s_i, a in enumerate(chosen))

        allocations = []
        spend = 0.0
        for s_i, (site, act_id) in enumerate(zip(sites, chosen)):
            c_after = next(cv for a, _, _, cv in site_plans[s_i]["gains"] if a == act_id)
            eff_c = _cost_of(s_i, act_id)
            spend += eff_c
            allocations.append(
                {
                    "site": site.name,
                    "action": ACTIONS[act_id].name,
                    "cost": round(eff_c, 6),
                    "direct_cost": ACTIONS[act_id].direct_cost,
                    "noop_cvar": site_plans[s_i]["noop_cvar"],
                    "post_action_cvar": c_after,
                }
            )
        return {
            "total_budget": max_emergency_budget,
            "cvar_cap_per_site": cvar_cap_per_site,
            "total_spend": spend,
            "dual_multiplier": lam_dual,
            "allocations": allocations,
        }
