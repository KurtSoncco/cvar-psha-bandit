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

from dataclasses import dataclass
import math

import numpy as np

from cvar_psha.core.scoring import fissler_ziegel_score
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    ParticleBeliefState,
    PortfolioSiteSpec,
    _std_norm_cdf,
    apply_physical_action,
    modal_frequency_hz,
)
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator, hypocentral_distance_km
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
    p_pos_single = float(np.sum(w * (y > 1e-9)) / w_sum)
    if r_disp is not None and r_disp > 0.0:
        r_f = float(r_disp)
        p_coll_w = 1.0 - math.pow(1.0 + (lam * p_coll_single) / r_f, -r_f)
        p_zero_w = math.pow(1.0 + (lam * p_pos_single) / r_f, -r_f)
        p_any_ev = 1.0 - math.pow(1.0 + lam / r_f, -r_f)
    else:
        p_coll_w = 1.0 - math.exp(-lam * p_coll_single)
        p_zero_w = math.exp(-lam * p_pos_single)
        p_any_ev = 1.0 - math.exp(-lam)

    # Exact Fissler-Ziegel score integrated against the actual window CDF F_W on grid (instead of single-point [mean_w]!)
    pmf_w = np.empty(n_grid, dtype=np.float64)
    pmf_w[0] = max(cdf_w[0], 0.0)
    pmf_w[1:] = np.maximum(np.diff(cdf_w), 0.0)
    pmf_w_sum = float(pmf_w.sum())
    if pmf_w_sum < 1.0 - 1e-12:
        pmf_w[-1] += 1.0 - pmf_w_sum
    fz_exact = float(fissler_ziegel_score(var_w, cvar_w, grid, alpha=alpha, weights=pmf_w))

    # A30: Comonotone-marks lower bracket P(W_como > g) = P(N >= 1) * P(Y > g)
    surv_como = p_any_ev * p_exc_single
    cdf_como = 1.0 - surv_como
    idx_c = int(np.searchsorted(cdf_como, alpha, side="left"))
    if idx_c >= n_grid:
        cvar_como = 1.0
    else:
        v_c = float(grid[idx_c])
        cvar_como = float(min(1.0, v_c + float(np.trapezoid(surv_como[idx_c:], grid[idx_c:])) / (1.0 - alpha)))

    return {
        "mean_loss": mean_w,
        "var_alpha": var_w,
        "cvar_alpha": cvar_w,
        "prob_collapse": p_coll_w,
        "fz_score": fz_exact,
        # A29 & A30 window-risk diagnostics
        "lam_p_pos": float(lam * p_pos_single),
        "p_zero": float(p_zero_w),
        "p_exceed_var": float(surv_w[min(idx_var, n_grid - 1)]),
        "cvar_saturated": float(cvar_w >= 0.999),
        "cvar_comonotone": cvar_como,
    }


class HazardScenarioCache:
    """Pre-sampled importance-tilted ground-motion ensemble for fast MPC belief evaluation."""

    def __init__(
        self,
        sa_g: np.ndarray,
        z_gm: np.ndarray,
        weights: np.ndarray,
        expected_count: float,
        r_disp: float | None = None,
    ):
        self.sa_g = sa_g
        self.z_gm = z_gm
        self.weights = weights
        self.expected_count = expected_count
        self.r_disp = r_disp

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
        _, r_hyp = hypocentral_distance_km(site_lat, site_lon, scen["lat"], scen["lon"], scen["depth_km"])

        # Defensive-mixture epsilon + waveform shape tilt
        def_eps = 0.15
        is_def = rng.random(n_draws) < def_eps
        d_eps = 1.15
        eps = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_eps)
        q_over_p = (1.0 - def_eps) * np.exp(d_eps * (eps - 0.5 * d_eps)) + def_eps
        iw = scen["iw_scenario"] / np.maximum(q_over_p, 1e-30)

        z_gm = rng.standard_normal((n_draws, l2_gen.cfg.k_gm))
        spec = l2_gen.generate_spectra(scen["mag"], r_hyp, eps, z_gm, vs30=vs30)
        r_val = float(pp_params["r_disp"][0].detach().cpu()) if (use_nb_window and "r_disp" in pp_params) else None
        return cls(
            sa_g=spec["sa_g"],
            z_gm=z_gm,
            weights=iw,
            expected_count=scen["expected_count"],
            r_disp=r_val,
        )

    @classmethod
    def from_catastrophic_rupture(
        cls,
        l2_gen: LatentL2Generator,
        mag_range: tuple[float, float] = (7.2, 7.8),
        r_epi_range_km: tuple[float, float] = (3.0, 18.0),
        depth_km: float = 8.0,
        vs30: float = 240.0,
        expected_count: float = 1.0,
        n_draws: int = 320,
        seed: int = 0,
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
        spec = l2_gen.generate_spectra(mags, r_hyp, eps, z_gm, vs30=vs30)
        return cls(
            sa_g=spec["sa_g"],
            z_gm=z_gm,
            weights=iw,
            expected_count=float(expected_count),
            r_disp=None,
        )


class TwoTimescaleHJEPAMPC:
    """Hierarchical Constrained Latent MPC over ``(z_eq, b(theta_a))``."""

    def __init__(self, l2_gen: LatentL2Generator, l3_eval: MultiFidelityL3, cfg: HJEPAMPCConfig | None = None):
        self.l2_gen = l2_gen
        self.l3_eval = l3_eval
        self.cfg = cfg or HJEPAMPCConfig()

    def evaluate_belief_risk(
        self,
        belief: ParticleBeliefState,
        action_id: int,
        hazard_cache: HazardScenarioCache,
        precomputed_particle_losses: list[np.ndarray] | None = None,
    ) -> dict[str, float]:
        """Integrate single-event losses across ``b(theta_a)`` after ``action_id`` (A32).

        Uses exact particle-weighted expectation when ``n_particles <= 64`` (avoiding Jensen's
        gap in ``mu_coll(alpha_pv)`` from damage-only 5-pt stratification) and reports BOTH the
        predictive-mixture risk ``CVaR_alpha(E_b[P(W|theta)])`` and ``E_b[CVaR_alpha(W|theta)]``.
        """
        w_p = belief.weights / belief.weights.sum()
        n_p = len(belief.particles)

        if n_p <= 64:
            rep_indices = list(range(n_p))
            rep_weights = w_p
        else:
            # Stratify on collapse-relevant scalar eta_eff * mu_coll (not damage alone!)
            risk_key = np.array([p.effective_params()[0] * p.collapse_ductility() for p in belief.particles])
            order = np.argsort(risk_key)
            q_pts = np.linspace(0.1, 0.9, self.cfg.n_belief_quad)
            cdf = np.cumsum(w_p[order])
            rep_indices = [int(order[min(np.searchsorted(cdf, q), n_p - 1)]) for q in q_pts]
            rep_weights = np.full(len(rep_indices), 1.0 / len(rep_indices), dtype=np.float64)

        losses_all = []
        weights_all = []
        exp_particle_cvar = 0.0
        for r_idx, pw in zip(rep_indices, rep_weights):
            if pw <= 1e-12:
                continue
            if precomputed_particle_losses is not None:
                loss_i = precomputed_particle_losses[r_idx]
            else:
                st_post = apply_physical_action(belief.particles[r_idx], action_id)
                loss_i = self.l3_eval.evaluate(hazard_cache.sa_g, st_post, fidelity=0)["loss"]
            losses_all.append(loss_i)
            weights_all.append(hazard_cache.weights * float(pw))
            r_part = compound_poisson_window_cvar(
                loss_i, hazard_cache.weights, hazard_cache.expected_count,
                alpha=self.cfg.alpha, n_grid=201, r_disp=hazard_cache.r_disp,
            )
            exp_particle_cvar += float(pw) * r_part["cvar_alpha"]

        y_comb = np.concatenate(losses_all)
        w_comb = np.concatenate(weights_all)
        risk = compound_poisson_window_cvar(
            y_comb, w_comb, hazard_cache.expected_count, alpha=self.cfg.alpha, r_disp=hazard_cache.r_disp
        )
        direct_cost = ACTIONS[action_id].direct_cost
        risk["direct_cost"] = direct_cost
        risk["expected_total_cost"] = direct_cost + risk["mean_loss"]
        risk["expected_particle_cvar"] = float(exp_particle_cvar)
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
            obj = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], self.cfg.macro_cvar_cap)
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

    def build_preposterior_quadrature(
        self,
        belief: ParticleBeliefState,
        inspect_action_id: int,
    ) -> tuple[np.ndarray, np.ndarray, str, float]:
        """Construct exact Gauss-Legendre preposterior observation nodes & weights ``(obs_nodes, weights, obs_mode, obs_sigma)``.

        - For ``damage_censored`` (visual inspection on ``[0, 0.98]``): exact left/right Tobit boundary
          atoms at ``0.0`` and ``0.98`` plus Gauss-Legendre quadrature over the open interior.
        - For ``modal_frequency`` (SHM): Gauss-Legendre quadrature over ``ln f_obs ~ N(ln f_1(theta), sigma_f^2)``,
          returning physical frequency nodes ``f_obs = exp(y)`` in Hz.
        """
        spec = ACTIONS[inspect_action_id]
        obs_sigma = spec.obs_sigma
        assert obs_sigma is not None
        sig = max(float(obs_sigma), 1e-4)
        obs_mode = spec.obs_mode
        w_parts = belief.weights / max(float(belief.weights.sum()), 1e-30)
        n_gl = max(21, int(self.cfg.n_voi_quad) * 4 + 1)
        gl_x, gl_w = np.polynomial.legendre.leggauss(n_gl)

        if obs_mode == "modal_frequency":
            ln_f = np.array([math.log(max(modal_frequency_hz(p), 1e-6)) for p in belief.particles], dtype=np.float64)
            lo_y = float(np.min(ln_f)) - 5.0 * sig
            hi_y = float(np.max(ln_f)) + 5.0 * sig
            half = 0.5 * (hi_y - lo_y)
            mid = 0.5 * (hi_y + lo_y)
            y_nodes = mid + half * gl_x
            dy_w = half * gl_w
            pdf_mat = np.exp(-0.5 * ((y_nodes[:, None] - ln_f[None, :]) / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)
            q_w = (pdf_mat @ w_parts) * dy_w
            q_sum = float(q_w.sum())
            q_w = (q_w / q_sum) if q_sum > 1e-15 else np.full(n_gl, 1.0 / n_gl)
            return np.exp(y_nodes), q_w, obs_mode, sig

        # Exact Tobit censored Gaussian mixture on [0.0, 0.98]
        lo_bound, hi_bound = 0.0, 0.98
        d_parts = np.array([p.damage for p in belief.particles], dtype=np.float64)
        w_left = float(np.sum(w_parts * _std_norm_cdf((lo_bound - d_parts) / sig)))
        w_right = float(np.sum(w_parts * _std_norm_cdf((d_parts - hi_bound) / sig)))

        lo_int = max(lo_bound, float(np.min(d_parts)) - 5.0 * sig)
        hi_int = min(hi_bound, float(np.max(d_parts)) + 5.0 * sig)
        nodes_list: list[np.ndarray] = []
        weights_list: list[np.ndarray] = []
        if w_left > 1e-15:
            nodes_list.append(np.array([lo_bound], dtype=np.float64))
            weights_list.append(np.array([w_left], dtype=np.float64))
        if hi_int > lo_int + 1e-9:
            half = 0.5 * (hi_int - lo_int)
            mid = 0.5 * (hi_int + lo_int)
            o_int = mid + half * gl_x
            do_w = half * gl_w
            pdf_mat = np.exp(-0.5 * ((o_int[:, None] - d_parts[None, :]) / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)
            w_int = (pdf_mat @ w_parts) * do_w
            nodes_list.append(o_int)
            weights_list.append(w_int)
        if w_right > 1e-15:
            nodes_list.append(np.array([hi_bound], dtype=np.float64))
            weights_list.append(np.array([w_right], dtype=np.float64))

        obs_nodes = np.concatenate(nodes_list) if nodes_list else np.array([0.5 * (lo_bound + hi_bound)])
        q_w = np.concatenate(weights_list) if weights_list else np.array([1.0])
        q_sum = float(q_w.sum())
        q_w = (q_w / q_sum) if q_sum > 1e-15 else np.full(len(obs_nodes), 1.0 / len(obs_nodes))
        return obs_nodes, q_w, obs_mode, sig

    def compute_inspection_voi(
        self,
        belief: ParticleBeliefState,
        inspect_action_id: int,
        hazard_cache: HazardScenarioCache,
        cvar_cap: float,
        node_order: np.ndarray | list[int] | None = None,
    ) -> dict[str, float]:
        """Compute exact Bayes-consistent preposterior two-stage Value of Information (VoI) (T1-3 + G28).

        Uses:
          - Exact Gauss-Legendre preposterior quadrature (frequency-space for SHM, exact Tobit-censored
            boundary atoms + interior Gauss-Legendre for visual inspection);
          - Reweight-only exact Bayes posteriors (``resample=False``) so the Bayes martingale identity
            ``E_o[E_{b(o)}[theta]] == E_b[theta]`` holds to quadrature precision;
          - Value-keyed deterministic CRN streams ``stream_key=(inspect_action_id, quantized_obs)``
            and canonical sorted accumulation so VoI and selected actions are bit-identical under
            node permutation, extra ``copy()`` calls, and zero-weight node skips (Gate G28).
        """
        follow_actions = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]
        # Because VoI nodes use exact reweight-only Bayes updates (resample=False), belief.particles
        # never change across quadrature nodes; precomputing per-particle exceedance curves once gives
        # a ~100x speedup with exact equivalence!
        n_p = len(belief.particles)
        n_grid_v = 1001
        grid_v = np.linspace(0.0, 1.0, n_grid_v)
        w_haz = np.maximum(np.asarray(hazard_cache.weights, dtype=np.float64), 0.0)
        w_haz_sum = max(float(w_haz.sum()), 1e-30)
        lam_v = max(float(hazard_cache.expected_count), 0.0)
        r_disp_v = hazard_cache.r_disp

        precomp_losses: dict[int, list[np.ndarray]] = {}
        precomp_p_exc: dict[int, np.ndarray] = {}
        for a in follow_actions:
            losses_a = [
                self.l3_eval.evaluate(hazard_cache.sa_g, apply_physical_action(p, a), fidelity=0)["loss"]
                for p in belief.particles
            ]
            precomp_losses[a] = losses_a
            if n_p <= 64:
                p_mat = np.empty((n_p, n_grid_v), dtype=np.float64)
                for i_p, loss_i in enumerate(losses_a):
                    p_mat[i_p] = (w_haz[:, None] * (loss_i[:, None] > grid_v[None, :])).sum(axis=0) / w_haz_sum
                precomp_p_exc[a] = p_mat

        def _fast_risk_from_weights(a_id: int, w_vec: np.ndarray) -> tuple[float, float]:
            """Exact (expected_total_cost, cvar_alpha) from precomputed per-particle exceedance matrix."""
            w_n = w_vec / max(float(w_vec.sum()), 1e-30)
            p_exc_mix = w_n @ precomp_p_exc[a_id]
            if lam_v <= 1e-12:
                return ACTIONS[a_id].direct_cost, 0.0
            if r_disp_v is not None and r_disp_v > 0.0:
                surv_w = 1.0 - np.power(1.0 + (lam_v * p_exc_mix) / float(r_disp_v), -float(r_disp_v))
            else:
                surv_w = 1.0 - np.exp(-lam_v * p_exc_mix)
            cdf_w = 1.0 - surv_w
            mean_w = float(np.trapezoid(surv_w, grid_v))
            idx_v = int(np.searchsorted(cdf_w, self.cfg.alpha, side="left"))
            if idx_v >= n_grid_v:
                cvar_w = 1.0
            else:
                var_w = float(grid_v[idx_v])
                cvar_w = float(min(1.0, var_w + float(np.trapezoid(surv_w[idx_v:], grid_v[idx_v:])) / (1.0 - self.cfg.alpha)))
            return ACTIONS[a_id].direct_cost + mean_w, cvar_w

        prior_objs = {}
        for a in follow_actions:
            if n_p <= 64:
                etc, cv = _fast_risk_from_weights(a, belief.weights)
                prior_objs[a] = self._penalized_objective(etc, cv, cvar_cap)
            else:
                r = self.evaluate_belief_risk(belief, a, hazard_cache, precomputed_particle_losses=precomp_losses[a])
                prior_objs[a] = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cvar_cap)
        best_prior_obj = min(prior_objs.values())
        best_prior_a = min(prior_objs, key=prior_objs.get)

        obs_nodes, q_w, obs_mode, obs_sigma = self.build_preposterior_quadrature(belief, inspect_action_id)
        if node_order is not None:
            order_idx = np.asarray(node_order, dtype=int)
            obs_nodes = obs_nodes[order_idx]
            q_w = q_w[order_idx]

        # Evaluate each node with value-keyed CRN copy + reweight-only exact Bayes update
        node_results: list[tuple[float, float, float, float, float, float, float, float]] = []
        for o_val, w_node in zip(obs_nodes, q_w):
            o_f = float(o_val)
            w_f = float(w_node)
            if w_f <= 1e-15:
                continue
            key_q = int(round(o_f * 1e9)) & 0x7FFFFFFF
            b_post = belief.copy(stream_key=(inspect_action_id, key_q))
            if obs_mode == "modal_frequency":
                b_post.assimilate_modal_frequency(o_f, obs_sigma, resample=False)
            else:
                b_post.assimilate_inspection(o_f, obs_sigma, resample=False)

            post_mean = b_post.mean_state()
            node_best_obj = float("inf")
            node_best_cvar = 1.0
            node_best_a = best_prior_a
            for a in follow_actions:
                if n_p <= 64:
                    etc_p, cv_p = _fast_risk_from_weights(a, b_post.weights)
                else:
                    r_post = self.evaluate_belief_risk(b_post, a, hazard_cache, precomputed_particle_losses=precomp_losses[a])
                    etc_p, cv_p = r_post["expected_total_cost"], r_post["cvar_alpha"]
                obj_post = self._penalized_objective(etc_p, cv_p, cvar_cap)
                if obj_post < node_best_obj:
                    node_best_obj = obj_post
                    node_best_cvar = cv_p
                    node_best_a = a
            sw = 1.0 if node_best_a != best_prior_a else 0.0
            node_results.append((o_f, w_f, node_best_obj, node_best_cvar, sw, post_mean.damage, post_mean.eta, post_mean.alpha_pv))

        # Canonical sort by observation value before accumulation => exact bit-identical sums under any node_order!
        node_results.sort(key=lambda row: row[0])
        w_tot = sum(row[1] for row in node_results)
        norm_scale = 1.0 / w_tot if w_tot > 1e-15 else 1.0
        exp_post_obj = sum(row[1] * row[2] for row in node_results) * norm_scale
        exp_post_cvar = sum(row[1] * row[3] for row in node_results) * norm_scale
        switch_prob = sum(row[1] * row[4] for row in node_results) * norm_scale

        # Exact Bayes martingale diagnostics on (D, eta, alpha_pv)
        prior_mean = belief.mean_state()
        e_post_d = sum(row[1] * row[5] for row in node_results) * norm_scale
        e_post_eta = sum(row[1] * row[6] for row in node_results) * norm_scale
        e_post_alp = sum(row[1] * row[7] for row in node_results) * norm_scale

        insp_cost = ACTIONS[inspect_action_id].direct_cost
        total_with_insp = insp_cost + exp_post_obj
        net_voi = best_prior_obj - total_with_insp
        # A33: Report SIGNED gross VoI (convex risk-sensitive J is nonlinear in belief, so negative gross VoI is possible!)
        gross_voi = best_prior_obj - exp_post_obj

        return {
            "gross_voi": float(gross_voi),
            "negative_gross_voi": bool(gross_voi < -1e-9),
            "net_voi": float(net_voi),
            "expected_objective_with_inspection": float(total_with_insp),
            "expected_post_cvar": float(exp_post_cvar),
            "decision_switch_prob": float(switch_prob),
            "prior_best_action": ACTIONS[best_prior_a].name,
            "obs_mode": obs_mode,
            "martingale_err_damage": float(abs(e_post_d - prior_mean.damage)),
            "martingale_err_eta": float(abs(e_post_eta - prior_mean.eta)),
            "martingale_err_alpha": float(abs(e_post_alp - prior_mean.alpha_pv)),
        }

    def plan_meso_operational(
        self,
        belief: ParticleBeliefState,
        meso_hazard_cache: HazardScenarioCache,
        cvar_cap: float | None = None,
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
            r = self.evaluate_belief_risk(belief, a, meso_hazard_cache)
            obj = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cap)
            r["objective"] = obj
            table[ACTIONS[a].name] = r
            if obj < best_obj:
                best_obj = obj
                best_name = ACTIONS[a].name
                best_action_id = a

        # Evaluate epistemic physical actions (two-stage inspect -> act)
        for insp_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
            voi_res = self.compute_inspection_voi(belief, insp_id, meso_hazard_cache, cap)
            name = ACTIONS[insp_id].name
            table[name] = {
                "direct_cost": ACTIONS[insp_id].direct_cost,
                "cvar_alpha": voi_res["expected_post_cvar"],
                "objective": voi_res["expected_objective_with_inspection"],
                "gross_voi": voi_res["gross_voi"],
                "net_voi": voi_res["net_voi"],
                "decision_switch_prob": voi_res["decision_switch_prob"],
            }
            if voi_res["expected_objective_with_inspection"] < best_obj:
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

    def compare_all_actions(
        self,
        belief: ParticleBeliefState,
        hazard_cache: HazardScenarioCache,
        cvar_cap: float | None = None,
    ) -> dict[str, dict[str, float]]:
        """Evaluate all 6 physical/epistemic actions plus expected structural EDPs."""
        cap = self.cfg.meso_cvar_cap if cvar_cap is None else float(cvar_cap)
        plan = self.plan_meso_operational(belief, hazard_cache, cvar_cap=cap)
        w_n = hazard_cache.weights / max(float(hazard_cache.weights.sum()), 1e-12)
        mean_st = belief.mean_state()

        out: dict[str, dict[str, float]] = {}
        for act_id, spec in ACTIONS.items():
            row = dict(plan["candidates"][spec.name])
            if act_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
                # Inspection itself does not alter physical capacity; report EDPs of the physical asset
                # (or its expected follow-up action when decision_switch_prob == 0).
                st_post = apply_physical_action(mean_st, act_id)
            else:
                st_post = apply_physical_action(mean_st, act_id)
            edp = self.l3_eval.evaluate(hazard_cache.sa_g, st_post, fidelity=0)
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
            )
            plan = self.plan_meso_operational(bel, cache, cvar_cap=cvar_cap_per_site)
            noop_obj = plan["candidates"]["noop"]["objective"] * site.importance_weight
            gains = []
            for act_id, spec in ACTIONS.items():
                cand_obj = plan["candidates"][spec.name]["objective"] * site.importance_weight
                gains.append((act_id, spec.direct_cost, noop_obj - cand_obj, plan["candidates"][spec.name]["cvar_alpha"]))
            site_plans.append({"site": site.name, "gains": gains, "noop_cvar": plan["candidates"]["noop"]["cvar_alpha"]})

        # A36: Exact Multiple-Choice Knapsack Dynamic Programming (globally optimal on 0.001 cost grid!)
        # Replaces oscillating constant-step dual ascent + greedy repair with exact DP + dual shadow price.
        unit = 0.001
        B_units = max(0, int(math.floor(max_emergency_budget / unit + 1e-9)))
        n_s = len(sites)
        NEG_INF = -1e18
        dp = np.full((n_s + 1, B_units + 1), NEG_INF, dtype=np.float64)
        choice_dp = np.zeros((n_s, B_units + 1), dtype=int)
        dp[0, :] = 0.0

        for s_i, sp in enumerate(site_plans):
            for act_id, cost, net_gain, _ in sp["gains"]:
                c_u = int(round(cost / unit))
                if c_u > B_units:
                    continue
                cand = dp[s_i, : B_units + 1 - c_u] + net_gain
                target_slice = dp[s_i + 1, c_u:]
                better = cand > target_slice
                dp[s_i + 1, c_u:] = np.where(better, cand, target_slice)
                choice_dp[s_i, c_u:] = np.where(better, act_id, choice_dp[s_i, c_u:])

        best_b = int(np.argmax(dp[n_s]))
        chosen = [0] * n_s
        rem_b = best_b
        for s_i in range(n_s - 1, -1, -1):
            a_opt = int(choice_dp[s_i, rem_b])
            chosen[s_i] = a_opt
            rem_b -= int(round(ACTIONS[a_opt].direct_cost / unit))

        # Shadow dual multiplier lambda = marginal value of budget at optimum (finite difference on DP table)
        if B_units >= 2:
            lam_dual = float(max(0.0, (dp[n_s, B_units] - dp[n_s, max(0, B_units - 2)]) / (2.0 * unit)))
        else:
            lam_dual = 0.0

        allocations = []
        spend = 0.0
        total_gain = 0.0
        for s_i, (site, act_id) in enumerate(zip(sites, chosen)):
            c_after = next(cv for a, _, _, cv in site_plans[s_i]["gains"] if a == act_id)
            g_after = next(g for a, _, g, _ in site_plans[s_i]["gains"] if a == act_id)
            spend += ACTIONS[act_id].direct_cost
            total_gain += g_after
            allocations.append(
                {
                    "site": site.name,
                    "action": ACTIONS[act_id].name,
                    "cost": ACTIONS[act_id].direct_cost,
                    "noop_cvar": site_plans[s_i]["noop_cvar"],
                    "post_action_cvar": c_after,
                }
            )
        return {
            "total_budget": max_emergency_budget,
            "total_spend": spend,
            "dual_multiplier": lam_dual,
            "optimal_total_gain": float(total_gain),
            "solver": "exact_mckp_dp",
            "allocations": allocations,
        }
