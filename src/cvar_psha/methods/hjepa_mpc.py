"""Phase 4: Two-Timescale Physical H-JEPA Latent MPC & VoI Controller (L5).

Implements LeCun's hierarchical latent Model Predictive Control over the
factorized state ``(z_eq, b(theta_a))``:

1. **Compound-Poisson / Negative-Binomial Window Risk Propagator**: Maps single-event
   importance-sampled loss realizations ``{(y_i, w_i)}``, L0's predicted window event
   count ``Lambda(z_eq, Delta)``, and endogenous dispersion ``r(z_eq)`` to the exact
   posterior-predictive window-maximum loss survival curve
   ``1 - F_W(y) = E_{theta ~ b}[1 - F_W(y | theta)]``, discretized window-PMF
   Fissler-Ziegel score (D10), and comonotone-marks lower bracket (A29-A30).
2. **Macro Strategic Planner (Annual / Multi-Year)**: Uses slow tectonic latent
   ``z_slow`` to decide capital ``seismic_retrofit`` vs. ``minor_repair`` vs. ``noop``
   and sets the operational tail-risk subgoal ``r_bar_op`` passed top-down to the
   Meso controller.
3. **Meso Operational Controller & Multi-Step EO-JEPA Rollout (1-7 Day Sequence Mode)**:
   Uses fast undeclustered sequence latent rollouts ``{z_fast,t+k}`` to compute
   exact 17-pt truncated-mixture two-stage Value of Information (VoI, A33-A34) and
   receding-horizon belief rollouts respecting construction lead-time fatigue ordering
   (D12) and unified Park-Ang damage transitions (A35, F7).
4. **Portfolio Coordinator (Exact MCKP DP + Common-Shock Rockafellar-Uryasev)**:
   Combines Exact Multiple-Choice Knapsack Dynamic Programming (A36) with spatially
   correlated common-shock portfolio spectra and Rockafellar-Uryasev tail subgradient
   refinement (D13).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import itertools
import math

import numpy as np

_CACHE_UID_COUNTER = itertools.count(1)

from cvar_psha.core.scoring import fissler_ziegel_score, weighted_quantile
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    ParticleBeliefState,
    PortfolioSiteSpec,
    apply_physical_action,
    park_ang_damage_increment,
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
    macro_cvar_cap: float = 0.28            # Annual acceptable CVaR_0.99 cap
    meso_cvar_cap: float = 0.08             # 7-day operational acceptable CVaR_0.99 cap
    dual_penalty_lambda: float = 6.0        # Augmented-Lagrangian safety violation weight
    n_scenario_samples: int = 320
    n_belief_quad: int = 5                  # Quantile particles when n_particles > 64
    n_voi_quad: int = 5                     # Rollout VoI nodes (single-step compute_inspection_voi uses >=17-pt A34 grid)
    rollout_horizon: int = 3                # Multi-step belief-space planning horizon H
    discount_gamma: float = 0.96            # Step discount factor for receding-horizon rollouts
    aging_rate_yr: float = 0.015            # Expected annual aging drift during belief rollouts
    retrofit_lead_steps: int = 0            # Capital retrofit construction lead-time L (D12)
    use_pijepa_damage_step: bool = False    # Use L3 PI-JEPA / SeisGNO EDPs in Park-Ang belief rollouts
    rollout_uncertainty_beta: float = 0.0   # Conservative CVaR margin for multi-step latent innovation variance
    mpc_low_fidelity_level: int = 0         # 0 = fast calibrated LF/PI-JEPA; 3 = SeisGNO when attached


def _window_stats_from_survival(
    grid: np.ndarray,
    surv_w: np.ndarray,
    surv_como: np.ndarray,
    p_coll_w: float,
    p_zero_w: float,
    lam_p_pos: float,
    alpha: float,
) -> dict[str, float]:
    """Compute window ``(mean_loss, var_alpha, cvar_alpha, fz_score, A29/A30 diagnostics)`` from ``S_W(g)``."""
    n_grid = grid.size
    surv_c = np.clip(surv_w, 0.0, 1.0)
    cdf_w = 1.0 - surv_c
    mean_w = float(np.trapezoid(surv_c, grid))

    idx_var = int(np.searchsorted(cdf_w, alpha, side="left"))
    if idx_var >= n_grid:
        var_w = 1.0
        cvar_w = 1.0
    else:
        var_w = float(grid[idx_var])
        tail_integral = float(np.trapezoid(surv_c[idx_var:], grid[idx_var:]))
        cvar_w = float(min(1.0, var_w + tail_integral / max(1.0 - alpha, 1e-12)))

    # D10 fix: Exact Fissler-Ziegel score integrated against discretized window PMF on grid!
    pmf_w = np.empty(n_grid, dtype=np.float64)
    pmf_w[0] = max(float(cdf_w[0]), 0.0)
    pmf_w[1:] = np.maximum(np.diff(cdf_w), 0.0)
    pmf_w_sum = float(pmf_w.sum())
    if pmf_w_sum < 1.0 - 1e-12:
        pmf_w[-1] += 1.0 - pmf_w_sum
    elif pmf_w_sum > 1.0 + 1e-12:
        pmf_w /= pmf_w_sum
    fz_exact = float(fissler_ziegel_score(var_w, cvar_w, grid, alpha=alpha, weights=pmf_w))

    # A30: Comonotone-marks lower bracket
    cdf_como = 1.0 - np.clip(surv_como, 0.0, 1.0)
    idx_c = int(np.searchsorted(cdf_como, alpha, side="left"))
    if idx_c >= n_grid:
        cvar_como = 1.0
    else:
        v_c = float(grid[idx_c])
        cvar_como = float(min(1.0, v_c + float(np.trapezoid(surv_como[idx_c:], grid[idx_c:])) / max(1.0 - alpha, 1e-12)))

    return {
        "mean_loss": mean_w,
        "var_alpha": var_w,
        "cvar_alpha": cvar_w,
        "prob_collapse": float(np.clip(p_coll_w, 0.0, 1.0)),
        "fz_score": fz_exact,
        "lam_p_pos": float(lam_p_pos),
        "p_zero": float(np.clip(p_zero_w, 0.0, 1.0)),
        "p_exceed_var": float(surv_c[min(idx_var, n_grid - 1)]),
        "cvar_saturated": float(cvar_w >= 0.999),
        "cvar_comonotone": cvar_como,
    }


def _single_event_exceedance_on_grid(y: np.ndarray, w_norm: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Fast ``O(N log N + G log N)`` exceedance ``P(Y > g)`` on ``grid``."""
    order = np.argsort(y, kind="mergesort")
    y_s = y[order]
    cum_w = np.empty(y_s.size + 1, dtype=np.float64)
    cum_w[0] = 0.0
    np.cumsum(w_norm[order], out=cum_w[1:])
    k_idx = np.searchsorted(y_s, grid, side="right")
    return np.clip(1.0 - cum_w[k_idx], 0.0, 1.0)


def compound_poisson_window_cvar(
    event_losses: np.ndarray,
    event_weights: np.ndarray,
    expected_window_events: float,
    alpha: float = 0.99,
    n_grid: int = 1001,
    r_disp: float | None = None,
) -> dict[str, float]:
    """Exact VaR & CVaR of window peak loss ``W = max_{j=1..N} Y_j`` (D10 + A29/A30).

    Supports both Poisson ``N ~ Poisson(Lambda)`` (``r_disp=None`` or ``r -> inf``,
    ``F_W(y) = exp(-Lambda * P(Y > y))``) and endogenous Negative-Binomial /
    Gamma-Poisson cascades ``N ~ NB(Lambda, r(z_t))`` where marginalizing the
    latent Gamma intensity yields ``F_W(y) = (1 + Lambda * P(Y > y) / r)^(-r)``.
    """
    lam = max(float(expected_window_events), 0.0)
    zero_ret = {
        "mean_loss": 0.0,
        "var_alpha": 0.0,
        "cvar_alpha": 0.0,
        "prob_collapse": 0.0,
        "fz_score": 0.0,
        "lam_p_pos": 0.0,
        "p_zero": 1.0,
        "p_exceed_var": 0.0,
        "cvar_saturated": 0.0,
        "cvar_comonotone": 0.0,
    }
    if lam <= 1e-12 or event_losses.size == 0:
        return zero_ret

    y = np.asarray(event_losses, dtype=np.float64)
    w = np.maximum(np.asarray(event_weights, dtype=np.float64), 0.0)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return zero_ret
    w_norm = w / w_sum

    grid = np.linspace(0.0, 1.0, n_grid)
    p_exc_single = _single_event_exceedance_on_grid(y, w_norm, grid)
    p_coll_single = float(np.sum(w_norm * (y >= 0.999)))
    p_pos_single = float(np.sum(w_norm * (y > 1e-9)))

    if r_disp is not None and r_disp > 0.0:
        r_f = float(r_disp)
        surv_w = 1.0 - np.power(1.0 + (lam * p_exc_single) / r_f, -r_f)
        p_coll_w = 1.0 - math.pow(1.0 + (lam * p_coll_single) / r_f, -r_f)
        p_zero_w = math.pow(1.0 + (lam * p_pos_single) / r_f, -r_f)
        p_any_ev = 1.0 - math.pow(1.0 + lam / r_f, -r_f)
    else:
        surv_w = 1.0 - np.exp(-lam * p_exc_single)
        p_coll_w = 1.0 - math.exp(-lam * p_coll_single)
        p_zero_w = math.exp(-lam * p_pos_single)
        p_any_ev = 1.0 - math.exp(-lam)

    surv_como = p_any_ev * p_exc_single
    return _window_stats_from_survival(
        grid=grid,
        surv_w=surv_w,
        surv_como=surv_como,
        p_coll_w=p_coll_w,
        p_zero_w=p_zero_w,
        lam_p_pos=lam * p_pos_single,
        alpha=alpha,
    )


def _fast_window_cvar(
    event_losses: np.ndarray,
    event_weights: np.ndarray,
    expected_window_events: float,
    alpha: float = 0.99,
    n_grid: int = 201,
    r_disp: float | None = None,
) -> tuple[float, float]:
    """Fast ``O(N log N + G log N)`` inner-loop ``(mean_loss, cvar_alpha)`` for rollout lookahead."""
    lam = max(float(expected_window_events), 0.0)
    if lam <= 1e-12 or event_losses.size == 0:
        return 0.0, 0.0
    y = np.asarray(event_losses, dtype=np.float64)
    w = np.maximum(np.asarray(event_weights, dtype=np.float64), 0.0)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return 0.0, 0.0

    grid = np.linspace(0.0, 1.0, n_grid)
    p_exc_single = _single_event_exceedance_on_grid(y, w / w_sum, grid)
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
        z_dur: np.ndarray | None = None,
        latent_epistemic_var: float = 0.0,
    ):
        self.sa_g = sa_g
        self.z_gm = z_gm
        self.weights = weights
        self.expected_count = expected_count
        self.r_disp = r_disp
        self.mag = mag
        self.r_rup_km = r_rup_km
        self.z_dur = z_dur
        self.latent_epistemic_var = float(latent_epistemic_var)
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
        use_nb_window: bool = True,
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

        # D11 fix: Defensive-mixture joint Girsanov tilt across (eps, z_gm[:, 0], z_dur)
        def_eps = 0.15
        is_def = rng.random(n_draws) < def_eps
        d_eps = 1.10
        d_z0 = 0.30
        d_dur = 0.25

        eps = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_eps)
        z_gm = rng.standard_normal((n_draws, l2_gen.cfg.k_gm))
        z_gm[:, 0] += np.where(is_def, 0.0, d_z0)
        z_dur = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_dur)

        log_tilt = (
            d_eps * (eps - 0.5 * d_eps)
            + d_z0 * (z_gm[:, 0] - 0.5 * d_z0)
            + d_dur * (z_dur - 0.5 * d_dur)
        )
        q_over_p = (1.0 - def_eps) * np.exp(np.clip(log_tilt, -40.0, 40.0)) + def_eps
        iw = scen["iw_scenario"] / np.maximum(q_over_p, 1e-30)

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
        lat_var = (
            float(pp_params["latent_epistemic_var"][0].detach().cpu())
            if "latent_epistemic_var" in pp_params
            else 0.0
        )
        return cls(
            sa_g=spec["sa_g"],
            z_gm=z_gm,
            weights=iw,
            expected_count=scen["expected_count"],
            r_disp=r_val,
            mag=scen["mag"],
            r_rup_km=r_eff,
            z_dur=z_dur,
            latent_epistemic_var=lat_var,
        )

    @classmethod
    def sequence_from_l0_rollout(
        cls,
        l0_model,
        batch: dict,
        l2_gen: LatentL2Generator,
        site_lat: float,
        site_lon: float,
        step_horizons_days: Sequence[float] = (7.0, 7.0, 7.0, 7.0),
        exogenous_u_seq: list | None = None,
        n_draws: int = 320,
        seed: int = 0,
        use_nb_window: bool = True,
        vs30: float | None = None,
        use_finite_fault: bool = True,
        common_random_numbers: bool = True,
    ) -> list["HazardScenarioCache"]:
        """Construct a dynamic multi-step ``HazardScenarioCache`` sequence from EO-JEPA L0 latent rollout.

        Replaces static cache repetition in ``plan_meso_rollout`` with L0's distributional
        multi-step latent trajectory ``{z_eq,t+k}``, propagating Omori decay, exogenous
        forcing ``u_k``, and cumulative latent innovation variance into ``r_disp`` while
        enforcing Invariant I1 (asset actions never enter ``sequence_from_l0_rollout``).
        """
        rollout_pars = l0_model.rollout_latent_horizons(
            batch,
            list(step_horizons_days),
            exogenous_u_seq=exogenous_u_seq,
            propagate_variance=True,
        )
        caches: list[HazardScenarioCache] = []
        for k_idx, par_k in enumerate(rollout_pars):
            step_seed = int(seed) if common_random_numbers else (int(seed) + 37 * k_idx)
            caches.append(
                cls.from_l0_l2(
                    l0_model.pp_head,
                    par_k,
                    l2_gen,
                    site_lat=site_lat,
                    site_lon=site_lon,
                    n_draws=n_draws,
                    seed=step_seed,
                    use_nb_window=use_nb_window,
                    vs30=vs30,
                    use_finite_fault=use_finite_fault,
                )
            )
        return caches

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
        d_z0 = 0.25
        d_dur = 0.20
        eps = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_eps)
        z_gm = rng.standard_normal((n_draws, l2_gen.cfg.k_gm))
        z_gm[:, 0] += np.where(is_def, 0.0, d_z0)
        z_dur = rng.standard_normal(n_draws) + np.where(is_def, 0.0, d_dur)

        log_tilt = (
            d_eps * (eps - 0.5 * d_eps)
            + d_z0 * (z_gm[:, 0] - 0.5 * d_z0)
            + d_dur * (z_dur - 0.5 * d_dur)
        )
        q_over_p = (1.0 - def_eps) * np.exp(np.clip(log_tilt, -40.0, 40.0)) + def_eps
        iw = 1.0 / np.maximum(q_over_p, 1e-30)

        if use_finite_fault:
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
            z_dur=z_dur,
        )


def _select_hard_constrained_candidate(
    candidates: dict[str, dict],
    cap: float,
    cost_key: str = "objective",
    budget_cap: float | None = None,
) -> tuple[str, int, dict, bool, float]:
    """Deterministic feasibility-first hard-constrained candidate selector (R4b).

    Filters ``candidates`` to budget-admissible actions when ``budget_cap`` is provided,
    partitions admissible actions into feasible ``F = {a : cvar_alpha(a) <= cap + 1e-12}``,
    selects ``argmin_{a in F} cand[cost_key]`` when ``F`` is non-empty (tie-breaking by
    lower ``cvar_alpha``, then candidate order), and falls back to ``argmin_a cvar_alpha(a)``
    with ``cap_feasible=False`` only when ``F`` is empty.

    Returns ``(selected_action, selected_action_id, selected_candidate, cap_feasible, cap_violation)``.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    items = list(candidates.items())
    if budget_cap is not None:
        b_cap = float(budget_cap)
        admissible = [
            (name, cand)
            for name, cand in items
            if float(cand.get("expected_direct_cost", cand.get("direct_cost", 0.0))) <= b_cap + 1e-9
        ]
        if not admissible:
            admissible = [(name, cand) for name, cand in items if name == "noop"] or items
    else:
        admissible = items

    def _cost_val(cand: dict) -> float:
        return float(cand.get(cost_key, cand.get("expected_total_cost", cand.get("objective", 0.0))))

    cap_f = float(cap)
    feasible = [
        (idx, name, cand)
        for idx, (name, cand) in enumerate(admissible)
        if float(cand["cvar_alpha"]) <= cap_f + 1e-12
    ]

    if feasible:
        _, best_name, best_cand = min(
            feasible,
            key=lambda item: (_cost_val(item[2]), float(item[2]["cvar_alpha"]), item[0]),
        )
        best_cvar = float(best_cand["cvar_alpha"])
        best_aid = int(ACTION_NAME_TO_ID[best_name]) if best_name in ACTION_NAME_TO_ID else -1
        return best_name, best_aid, best_cand, True, float(max(0.0, best_cvar - cap_f))

    _, best_name, best_cand = min(
        ((idx, name, cand) for idx, (name, cand) in enumerate(admissible)),
        key=lambda item: (float(item[2]["cvar_alpha"]), _cost_val(item[2]), item[0]),
    )
    best_cvar = float(best_cand["cvar_alpha"])
    best_aid = int(ACTION_NAME_TO_ID[best_name]) if best_name in ACTION_NAME_TO_ID else -1
    return best_name, best_aid, best_cand, False, float(max(0.0, best_cvar - cap_f))


def _solve_exact_mckp_dp(
    site_gains: list[list[tuple[int, float, float, float]]],
    max_budget: float,
    unit: float = 1e-4,
) -> tuple[list[int], float, float]:
    """A36: Globally optimal Exact Multiple-Choice Knapsack DP on discretized budget grid.

    Returns ``(chosen_action_ids, dual_shadow_price_lambda, optimal_total_gain)``.
    Uses ceiling cost discretization ``ceil(cost / unit)`` so fractional expected follow-up
    inspection costs remain 100% budget-feasible without greedy post-projection oscillation.
    """
    n_s = len(site_gains)
    if n_s == 0:
        return [], 0.0, 0.0
    B_units = max(0, int(math.floor(max_budget / unit + 1e-9)))
    NEG_INF = -1e18
    dp = np.full((n_s + 1, B_units + 1), NEG_INF, dtype=np.float64)
    choice_dp = np.zeros((n_s, B_units + 1), dtype=int)
    dp[0, :] = 0.0

    for s_i, gains in enumerate(site_gains):
        for act_id, cost, net_gain, _ in gains:
            c_u = max(0, int(math.ceil(cost / unit - 1e-9)))
            if c_u > B_units:
                continue
            cand = dp[s_i, : B_units + 1 - c_u] + net_gain
            target_slice = dp[s_i + 1, c_u:]
            better = cand > target_slice
            dp[s_i + 1, c_u:] = np.where(better, cand, target_slice)
            choice_dp[s_i, c_u:] = np.where(better, act_id, choice_dp[s_i, c_u:])

    best_b = int(np.argmax(dp[n_s]))
    opt_gain = float(dp[n_s, best_b])
    chosen = [0] * n_s
    rem_b = best_b
    for s_i in range(n_s - 1, -1, -1):
        a_opt = int(choice_dp[s_i, rem_b])
        chosen[s_i] = a_opt
        c_opt = next(c for a, c, _, _ in site_gains[s_i] if a == a_opt)
        rem_b = max(0, rem_b - max(0, int(math.ceil(c_opt / unit - 1e-9))))

    delta_u = min(B_units, max(2, int(round(0.002 / unit))))
    if delta_u > 0 and B_units >= delta_u:
        lam_dual = float(max(0.0, (dp[n_s, B_units] - dp[n_s, B_units - delta_u]) / (delta_u * unit)))
    else:
        lam_dual = 0.0
    return chosen, lam_dual, opt_gain


class TwoTimescaleHJEPAMPC:
    """Hierarchical Constrained Latent MPC over ``(z_eq, b(theta_a))``."""

    def __init__(self, l2_gen: LatentL2Generator, l3_eval: MultiFidelityL3, cfg: HJEPAMPCConfig | None = None):
        self.l2_gen = l2_gen
        self.l3_eval = l3_eval
        self.cfg = cfg or HJEPAMPCConfig()
        self._lf_loss_memo: dict[tuple, np.ndarray] = {}

    def _cached_lf_loss(
        self,
        hazard_cache: HazardScenarioCache,
        st_post: AssetCapacityState,
        frame_graph: object | None = None,
    ) -> np.ndarray:
        fid = int(self.cfg.mpc_low_fidelity_level)
        if fid == 3 and self.l3_eval.seisgno_model is None:
            fid = 0
        fg_key = getattr(frame_graph, "name", None) if fid == 3 else None
        memo_key = (
            hazard_cache._cache_uid,
            fid,
            fg_key,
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
                fidelity=fid,
                l2_gen=self.l2_gen if fid == 3 else None,
                z_gm=hazard_cache.z_gm if fid == 3 else None,
                mag=hazard_cache.mag,
                r_hyp_km=hazard_cache.r_rup_km,
                z_dur=hazard_cache.z_dur,
                frame_graph=frame_graph if fid == 3 else None,
            )["loss"]
            self._lf_loss_memo[memo_key] = cached_loss
        return cached_loss

    def evaluate_belief_risk(
        self,
        belief: ParticleBeliefState,
        action_id: int,
        hazard_cache: HazardScenarioCache,
        frame_graph: object | None = None,
    ) -> dict[str, float]:
        """Integrate single-event losses across ``b(theta_a)`` after ``action_id`` (A32 + D11 fix).

        1. Uses exact particle weights across all particles when ``n_particles <= 64`` (avoiding
           damage-only 5-pt stratification bias in ``mu_coll(alpha_pv)``; A32).
        2. Evaluates the exact posterior-predictive window survival curve
           ``1 - F_W(y) = E_{theta ~ b}[1 - F_W(y | theta)]`` *outside* the nonlinear Poisson/NB
           survival transform (fixing the ``exp(-Lambda * E_b[p])`` Jensen distortion in A5.1/D11),
           while also reporting ``expected_particle_cvar`` and ``cvar_jensen_gap``.
        """
        lam = max(float(hazard_cache.expected_count), 0.0)
        w_sc = np.maximum(np.asarray(hazard_cache.weights, dtype=np.float64), 0.0)
        w_sc_sum = float(w_sc.sum())
        direct_cost = ACTIONS[action_id].direct_cost
        if lam <= 1e-12 or hazard_cache.sa_g.shape[0] == 0 or w_sc_sum <= 0.0:
            risk = compound_poisson_window_cvar(np.zeros(0), np.zeros(0), 0.0, alpha=self.cfg.alpha)
            risk["direct_cost"] = direct_cost
            risk["expected_total_cost"] = direct_cost
            risk["expected_particle_cvar"] = 0.0
            risk["cvar_jensen_gap"] = 0.0
            return risk

        w_sc_norm = w_sc / w_sc_sum
        w_p = belief.weights / max(float(belief.weights.sum()), 1e-12)
        n_p = len(belief.particles)

        if n_p <= 64:
            rep_indices = list(range(n_p))
            rep_weights = w_p
        else:
            risk_key = np.array([p.effective_params()[0] * p.collapse_ductility() for p in belief.particles])
            order = np.argsort(risk_key)
            q_pts = np.linspace(0.1, 0.9, self.cfg.n_belief_quad)
            cdf = np.cumsum(w_p[order])
            rep_indices = [int(order[min(np.searchsorted(cdf, q), n_p - 1)]) for q in q_pts]
            rep_weights = np.full(len(rep_indices), 1.0 / len(rep_indices), dtype=np.float64)

        # Group particles sharing the same memoized post-action capacity state to avoid redundant work
        grouped: dict[tuple, list[float | np.ndarray]] = {}
        for r_idx, pw in zip(rep_indices, rep_weights):
            pw_f = float(pw)
            if pw_f <= 1e-12:
                continue
            st_post = apply_physical_action(belief.particles[r_idx], action_id)
            g_key = (round(st_post.eta, 2), round(st_post.alpha_pv, 2), round(st_post.damage * 50.0) / 50.0, bool(st_post.closed))
            entry = grouped.get(g_key)
            if entry is None:
                grouped[g_key] = [pw_f, self._cached_lf_loss(hazard_cache, st_post, frame_graph=frame_graph)]
            else:
                entry[0] = float(entry[0]) + pw_f

        n_grid = 1001
        grid = np.linspace(0.0, 1.0, n_grid)
        surv_w_mix = np.zeros(n_grid, dtype=np.float64)
        p_exc_mix = np.zeros(n_grid, dtype=np.float64)
        p_coll_w_mix = 0.0
        p_zero_w_mix = 0.0
        p_pos_mix = 0.0
        exp_particle_cvar = 0.0

        r_disp = hazard_cache.r_disp
        use_nb = (r_disp is not None) and (float(r_disp) > 0.0)
        r_f = float(r_disp) if use_nb else 0.0
        p_any_ev = (1.0 - math.pow(1.0 + lam / r_f, -r_f)) if use_nb else (1.0 - math.exp(-lam))

        for pw_obj, y_part_obj in grouped.values():
            pw_f = float(pw_obj)
            y_part = np.asarray(y_part_obj, dtype=np.float64)
            p_exc_r = _single_event_exceedance_on_grid(y_part, w_sc_norm, grid)
            p_coll_r = float(np.sum(w_sc_norm * (y_part >= 0.999)))
            p_pos_r = float(np.sum(w_sc_norm * (y_part > 1e-9)))
            if use_nb:
                surv_r = 1.0 - np.power(1.0 + (lam * p_exc_r) / r_f, -r_f)
                p_coll_wr = 1.0 - math.pow(1.0 + (lam * p_coll_r) / r_f, -r_f)
                p_zero_wr = math.pow(1.0 + (lam * p_pos_r) / r_f, -r_f)
            else:
                surv_r = 1.0 - np.exp(-lam * p_exc_r)
                p_coll_wr = 1.0 - math.exp(-lam * p_coll_r)
                p_zero_wr = math.exp(-lam * p_pos_r)

            surv_w_mix += pw_f * surv_r
            p_exc_mix += pw_f * p_exc_r
            p_coll_w_mix += pw_f * p_coll_wr
            p_zero_w_mix += pw_f * p_zero_wr
            p_pos_mix += pw_f * p_pos_r

            # Particle-conditional CVaR for E_b[CVaR_alpha(W | theta)]
            cdf_r = 1.0 - surv_r
            idx_vr = int(np.searchsorted(cdf_r, self.cfg.alpha, side="left"))
            if idx_vr >= n_grid:
                cvar_r = 1.0
            else:
                v_r = float(grid[idx_vr])
                cvar_r = min(1.0, v_r + float(np.trapezoid(surv_r[idx_vr:], grid[idx_vr:])) / (1.0 - self.cfg.alpha))
            exp_particle_cvar += pw_f * cvar_r

        surv_como = p_any_ev * p_exc_mix
        risk = _window_stats_from_survival(
            grid=grid,
            surv_w=surv_w_mix,
            surv_como=surv_como,
            p_coll_w=p_coll_w_mix,
            p_zero_w=p_zero_w_mix,
            lam_p_pos=lam * p_pos_mix,
            alpha=self.cfg.alpha,
        )

        # Also compute the legacy pooled-inside-exp approximation to record the Jensen gap diagnostic
        surv_pooled = (
            (1.0 - np.power(1.0 + (lam * p_exc_mix) / r_f, -r_f))
            if use_nb
            else (1.0 - np.exp(-lam * p_exc_mix))
        )
        idx_pool = int(np.searchsorted(1.0 - surv_pooled, self.cfg.alpha, side="left"))
        if idx_pool >= n_grid:
            cvar_pooled = 1.0
        else:
            vp = float(grid[idx_pool])
            cvar_pooled = min(1.0, vp + float(np.trapezoid(surv_pooled[idx_pool:], grid[idx_pool:])) / (1.0 - self.cfg.alpha))

        risk["direct_cost"] = direct_cost
        risk["expected_total_cost"] = direct_cost + risk["mean_loss"]
        risk["expected_particle_cvar"] = float(exp_particle_cvar)
        risk["cvar_jensen_gap"] = float(cvar_pooled - risk["cvar_alpha"])
        return risk

    @staticmethod
    def _select_hard_constrained_candidate(
        candidates: dict[str, dict],
        cap: float,
        cost_key: str = "objective",
        budget_cap: float | None = None,
    ) -> tuple[str, int, dict, bool, float]:
        return _select_hard_constrained_candidate(
            candidates, cap, cost_key=cost_key, budget_cap=budget_cap
        )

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
        evals: dict[str, dict] = {}
        for a in candidates:
            r = self.evaluate_belief_risk(belief, a, annual_hazard_cache)
            # Amortize capital action direct cost over 4-quarter annual planning horizon
            amortized_cost = 0.25 * r["direct_cost"] + r["mean_loss"]
            r["amortized_cost"] = amortized_cost
            r["objective"] = self._penalized_objective(amortized_cost, r["cvar_alpha"], self.cfg.macro_cvar_cap)
            evals[ACTIONS[a].name] = r

        best_name, best_a, _, cap_feasible, cap_violation = _select_hard_constrained_candidate(
            evals, self.cfg.macro_cvar_cap, cost_key="objective"
        )

        # Top-down H-JEPA subgoal: tighten 7-day operational cap if residual annual CVaR is elevated
        post_cvar = evals[best_name]["cvar_alpha"]
        upper_cap = min(self.cfg.meso_cvar_cap, max(0.03, self.cfg.macro_cvar_cap))
        lower_cap = min(0.03, upper_cap)
        subgoal_meso_cap = float(
            np.clip(
                self.cfg.meso_cvar_cap * (1.0 - 0.35 * (post_cvar / max(self.cfg.macro_cvar_cap, 1e-4))),
                lower_cap,
                upper_cap,
            )
        )
        return {
            "recommended_macro_action_id": best_a,
            "recommended_macro_action": best_name,
            "subgoal_meso_cvar_cap": subgoal_meso_cap,
            "cvar_cap": float(self.cfg.macro_cvar_cap),
            "cap_feasible": cap_feasible,
            "cap_violation": cap_violation,
            "evaluations": evals,
        }

    def _build_truncated_mixture_obs_quadrature(
        self,
        belief: ParticleBeliefState,
        obs_sigma: float,
        n_quad_override: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """A34: Exact truncated Gaussian-mixture quadrature ``p(o) = sum_i w_i N(o; D_i, obs_sigma^2)``."""
        d_parts = np.array([p.damage for p in belief.particles], dtype=np.float64)
        w_parts = belief.weights / max(float(belief.weights.sum()), 1e-12)
        lo_o = max(0.0, float(np.min(d_parts)) - 3.5 * obs_sigma)
        hi_o = min(0.98, float(np.max(d_parts)) + 3.5 * obs_sigma)
        n_quad = (
            max(5, int(n_quad_override))
            if n_quad_override is not None
            else max(17, int(self.cfg.n_voi_quad) * 2 + 7)
        )
        obs_nodes = np.linspace(lo_o, max(hi_o, lo_o + 1e-3), n_quad)
        pdf_mat = np.exp(-0.5 * ((obs_nodes[:, None] - d_parts[None, :]) / max(obs_sigma, 1e-4)) ** 2) / (
            math.sqrt(2.0 * math.pi) * max(obs_sigma, 1e-4)
        )
        p_obs = pdf_mat @ w_parts
        trap_w = np.ones(n_quad, dtype=np.float64)
        trap_w[0] = 0.5
        trap_w[-1] = 0.5
        q_w = p_obs * trap_w
        q_sum = float(q_w.sum())
        q_w = (q_w / q_sum) if q_sum > 1e-15 else np.full(n_quad, 1.0 / n_quad)
        return obs_nodes, q_w

    def compute_inspection_voi(
        self,
        belief: ParticleBeliefState,
        inspect_action_id: int,
        hazard_cache: HazardScenarioCache,
        cvar_cap: float,
        max_total_cost: float | None = None,
        ignore_retrofit_lead: bool = True,
        frame_graph: object | None = None,
    ) -> dict[str, float]:
        """Compute preposterior two-stage Value of Information (VoI) on 17-pt mixture quadrature (A33-A34).

        Reports both:
          - ``gross_voi >= 0``: Blackwell-nonnegative decision-switching gain on the matched
            preposterior quadrature functional ``min_a E_o[J(b_post(o), a)] - E_o[min_a J(b_post(o), a)]``;
          - ``signed_gross_voi`` / ``negative_gross_voi`` (A33): signed preposterior difference
            ``min_a J(b_prior, a) - E_o[min_a J(b_post(o), a)]``, capturing risk-sensitive
            convex CVaR belief-splitting effects without masking negative preposterior shifts.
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

        prior_cands: dict[str, dict] = {}
        for a in follow_actions:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (not ignore_retrofit_lead and self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                else a
            )
            r = dict(self.evaluate_belief_risk(belief, eff_a, hazard_cache, frame_graph=frame_graph))
            if eff_a != a:
                r["direct_cost"] = ACTIONS[a].direct_cost
                r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
            r["objective"] = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cvar_cap)
            prior_cands[ACTIONS[a].name] = r
        _, best_prior_a, prior_best_cand, _, _ = _select_hard_constrained_candidate(
            prior_cands, cvar_cap, cost_key="objective"
        )
        best_prior_obj = float(prior_best_cand["objective"])

        obs_sigma = ACTIONS[inspect_action_id].obs_sigma
        assert obs_sigma is not None
        obs_nodes, gh_w = self._build_truncated_mixture_obs_quadrature(belief, obs_sigma)

        exp_post_obj = 0.0
        exp_post_cvar = 0.0
        exp_followup_cost = 0.0
        exp_followup_total_cost = 0.0
        switch_prob = 0.0
        prior_node_objs = {a: 0.0 for a in follow_actions}

        for o_val, w_node in zip(obs_nodes, gh_w):
            if w_node <= 1e-12:
                continue
            b_post = belief.copy()
            b_post.assimilate_inspection(float(o_val), obs_sigma)
            node_cands: dict[str, dict] = {}
            for a in follow_actions:
                eff_a = (
                    ACTION_NAME_TO_ID["noop"]
                    if (not ignore_retrofit_lead and self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                    else a
                )
                r_post = dict(self.evaluate_belief_risk(b_post, eff_a, hazard_cache, frame_graph=frame_graph))
                if eff_a != a:
                    r_post["direct_cost"] = ACTIONS[a].direct_cost
                    r_post["expected_total_cost"] = ACTIONS[a].direct_cost + r_post["mean_loss"]
                obj_post = self._penalized_objective(r_post["expected_total_cost"], r_post["cvar_alpha"], cvar_cap)
                r_post["objective"] = obj_post
                node_cands[ACTIONS[a].name] = r_post
                prior_node_objs[a] += float(w_node) * obj_post
            _, node_best_a, node_best_cand, _, _ = _select_hard_constrained_candidate(
                node_cands, cvar_cap, cost_key="objective"
            )
            exp_post_obj += float(w_node) * float(node_best_cand["objective"])
            exp_post_cvar += float(w_node) * float(node_best_cand["cvar_alpha"])
            exp_followup_cost += float(w_node) * ACTIONS[node_best_a].direct_cost
            exp_followup_total_cost += float(w_node) * float(node_best_cand["expected_total_cost"])
            if node_best_a != best_prior_a:
                switch_prob += float(w_node)

        prior_feasible_follow = [
            a for a in follow_actions if prior_cands[ACTIONS[a].name]["cvar_alpha"] <= cvar_cap + 1e-12
        ]
        if prior_feasible_follow:
            matched_prior_best = min(prior_node_objs[a] for a in prior_feasible_follow)
        else:
            matched_prior_best = prior_node_objs[best_prior_a]
        gross_voi = float(max(0.0, matched_prior_best - exp_post_obj))
        signed_gross_voi = float(best_prior_obj - exp_post_obj)
        net_voi = float(gross_voi - insp_cost)
        signed_net_voi = float(signed_gross_voi - insp_cost)
        total_with_insp = float(best_prior_obj - net_voi)

        return {
            "gross_voi": gross_voi,
            "signed_gross_voi": signed_gross_voi,
            "negative_gross_voi": bool(signed_gross_voi < -1e-9),
            "net_voi": net_voi,
            "signed_net_voi": signed_net_voi,
            "expected_objective_with_inspection": total_with_insp,
            "expected_post_cvar": float(exp_post_cvar),
            "expected_followup_cost": float(exp_followup_cost),
            "expected_followup_total_cost": float(exp_followup_total_cost),
            "expected_total_cost": float(insp_cost + exp_followup_total_cost),
            "expected_direct_cost": float(insp_cost + exp_followup_cost),
            "cap_feasible": bool(exp_post_cvar <= cvar_cap + 1e-12),
            "cap_violation": float(max(0.0, exp_post_cvar - cvar_cap)),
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
        frame_graph: object | None = None,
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

        for a in direct_candidates:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (not ignore_retrofit_lead and self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                else a
            )
            r = dict(self.evaluate_belief_risk(belief, eff_a, meso_hazard_cache, frame_graph=frame_graph))
            if eff_a != a:
                r["direct_cost"] = ACTIONS[a].direct_cost
                r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
            r["expected_direct_cost"] = r["direct_cost"]
            r["objective"] = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cap)
            table[ACTIONS[a].name] = r

        # Evaluate epistemic physical actions (two-stage inspect -> act)
        for insp_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
            voi_res = self.compute_inspection_voi(
                belief,
                insp_id,
                meso_hazard_cache,
                cap,
                max_total_cost=max_total_cost,
                ignore_retrofit_lead=ignore_retrofit_lead,
                frame_graph=frame_graph,
            )
            name = ACTIONS[insp_id].name
            table[name] = {
                "direct_cost": ACTIONS[insp_id].direct_cost,
                "expected_followup_cost": voi_res["expected_followup_cost"],
                "expected_followup_total_cost": voi_res["expected_followup_total_cost"],
                "expected_total_cost": voi_res["expected_total_cost"],
                "expected_direct_cost": voi_res["expected_direct_cost"],
                "cvar_alpha": voi_res["expected_post_cvar"],
                "objective": voi_res["expected_objective_with_inspection"],
                "gross_voi": voi_res["gross_voi"],
                "signed_gross_voi": voi_res["signed_gross_voi"],
                "negative_gross_voi": voi_res["negative_gross_voi"],
                "net_voi": voi_res["net_voi"],
                "decision_switch_prob": voi_res["decision_switch_prob"],
            }

        best_name, best_action_id, best_cand, cap_feasible, cap_violation = _select_hard_constrained_candidate(
            table, cap, cost_key="objective", budget_cap=max_total_cost
        )
        best_obj = float(best_cand["objective"])

        return {
            "selected_action_id": best_action_id,
            "selected_action": best_name,
            "selected_objective": best_obj,
            "cvar_cap": cap,
            "cap_feasible": cap_feasible,
            "cap_violation": cap_violation,
            "candidates": table,
        }

    def _evaluate_belief_risk_quad(
        self,
        belief: ParticleBeliefState,
        action_id: int,
        hazard_cache: HazardScenarioCache,
        n_quad: int,
        frame_graph: object | None = None,
    ) -> dict[str, float]:
        """Evaluate belief risk with lightweight exact particle survival mixture for rollout/VoI nodes."""
        lam = max(float(hazard_cache.expected_count), 0.0)
        direct_cost = ACTIONS[action_id].direct_cost
        w_sc = np.maximum(np.asarray(hazard_cache.weights, dtype=np.float64), 0.0)
        w_sc_sum = float(w_sc.sum())
        if lam <= 1e-12 or hazard_cache.sa_g.shape[0] == 0 or w_sc_sum <= 0.0:
            return {"mean_loss": 0.0, "cvar_alpha": 0.0, "direct_cost": direct_cost, "expected_total_cost": direct_cost}

        w_sc_norm = w_sc / w_sc_sum
        n_q = max(1, int(n_quad))
        if n_q == 1:
            st_post = apply_physical_action(belief.mean_state(), action_id)
            y_comb = self._cached_lf_loss(hazard_cache, st_post, frame_graph=frame_graph)
            mean_loss, cvar_alpha = _fast_window_cvar(
                y_comb, w_sc, lam, alpha=self.cfg.alpha, n_grid=201, r_disp=hazard_cache.r_disp
            )
        else:
            w_p = belief.weights / max(float(belief.weights.sum()), 1e-12)
            risk_key = np.array([p.effective_params()[0] * p.collapse_ductility() for p in belief.particles])
            order = np.argsort(risk_key)
            q_pts = np.linspace(0.15, 0.85, n_q)
            cdf = np.cumsum(w_p[order])
            rep_indices = [int(order[min(np.searchsorted(cdf, q), len(order) - 1)]) for q in q_pts]
            grid = np.linspace(0.0, 1.0, 201)
            surv_mix = np.zeros(201, dtype=np.float64)
            q_weight = 1.0 / len(rep_indices)
            use_nb = (hazard_cache.r_disp is not None) and (float(hazard_cache.r_disp) > 0.0)
            r_f = float(hazard_cache.r_disp) if use_nb else 0.0
            for r_idx in rep_indices:
                st_post = apply_physical_action(belief.particles[r_idx], action_id)
                y_p = self._cached_lf_loss(hazard_cache, st_post, frame_graph=frame_graph)
                p_exc = _single_event_exceedance_on_grid(y_p, w_sc_norm, grid)
                if use_nb:
                    surv_mix += q_weight * (1.0 - np.power(1.0 + (lam * p_exc) / r_f, -r_f))
                else:
                    surv_mix += q_weight * (1.0 - np.exp(-lam * p_exc))
            mean_loss = float(np.trapezoid(surv_mix, grid))
            idx_v = int(np.searchsorted(1.0 - surv_mix, self.cfg.alpha, side="left"))
            if idx_v >= 201:
                cvar_alpha = 1.0
            else:
                v_w = float(grid[idx_v])
                cvar_alpha = float(min(1.0, v_w + float(np.trapezoid(surv_mix[idx_v:], grid[idx_v:])) / (1.0 - self.cfg.alpha)))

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
        *,
        delayed_retrofit_mobilization: bool = False,
        complete_retrofit_end_of_step: bool = False,
    ) -> ParticleBeliefState:
        """Propagate particle belief forward one planning step (A35 + F7 Park-Ang + D12 lead-time fix).

        When ``delayed_retrofit_mobilization=True`` (capital retrofit still under construction
        during step ``t``), particles undergo step-``t`` aging + seismic shaking at un-upgraded
        ``noop`` capacity first; if ``complete_retrofit_end_of_step=True`` (final mobilization
        step completes), the retrofit capacity upgrade is applied *after* shaking while retaining
        50% of any mobilization-window earthquake damage ``d_eq`` (matching ``SeismicAssetPOMDP``).
        """
        nxt = belief.copy()
        d_age = self.cfg.aging_rate_yr * (max(float(dt_days), 0.0) / 365.25)
        t1 = belief.particles[0].T1
        j_t1 = int(np.argmin(np.abs(self.l2_gen.periods - t1)))
        w_sum = float(hazard_cache.weights.sum())
        if w_sum > 0.0 and hazard_cache.expected_count > 1e-9:
            w_n = hazard_cache.weights / w_sum
            lam = max(float(hazard_cache.expected_count), 0.0)
            if hazard_cache.r_disp is not None and hazard_cache.r_disp > 0.0:
                r_f = float(hazard_cache.r_disp)
                p_event = 1.0 - math.pow(1.0 + lam / r_f, -r_f)
            else:
                p_event = 1.0 - math.exp(-lam)
            exp_sa = p_event * float(np.sum(w_n * hazard_cache.sa_g[:, j_t1]))
        else:
            w_n = None
            p_event = 0.0
            exp_sa = 0.0

        act_during_shaking = (
            ACTION_NAME_TO_ID["noop"]
            if (delayed_retrofit_mobilization and action_id == ACTION_NAME_TO_ID["seismic_retrofit"])
            else action_id
        )

        edp_memo: dict[tuple[float, float, float], tuple[float, float]] = {}
        updated = []
        for p in nxt.particles:
            p_act = apply_physical_action(p, act_during_shaking)
            eta_eff, _, t1_eff = p_act.effective_params()
            if self.cfg.use_pijepa_damage_step and w_n is not None and p_event > 1e-6:
                cap_key = (round(p_act.eta, 3), round(p_act.alpha_pv, 3), round(p_act.damage, 2))
                if cap_key not in edp_memo:
                    lf_ev = self.l3_eval.evaluate(
                        hazard_cache.sa_g,
                        p_act,
                        fidelity=0,
                        mag=hazard_cache.mag,
                        r_hyp_km=hazard_cache.r_rup_km,
                        z_dur=hazard_cache.z_dur,
                    )
                    eh_arr = lf_ev["hysteretic_energy_ratio"]
                    idr_arr = lf_ev["max_idr"]
                    edp_memo[cap_key] = (
                        p_event * float(np.sum(w_n * idr_arr)),
                        p_event * float(np.sum(w_n * eh_arr)),
                    )
                exp_idr, exp_eh = edp_memo[cap_key]
                d_eq = park_ang_damage_increment(
                    im_sa_g=exp_sa,
                    eta_eff=eta_eff,
                    max_idr=exp_idr,
                    hysteretic_energy_ratio=exp_eh,
                    t1_eff=t1_eff,
                )
            else:
                d_eq = park_ang_damage_increment(im_sa_g=exp_sa, eta_eff=eta_eff, t1_eff=t1_eff)

            d_new = float(np.clip(p_act.damage + d_age + d_eq, 0.0, 0.95))
            p_post = replace(p_act, damage=d_new, closed=False)
            if complete_retrofit_end_of_step:
                p_up = apply_physical_action(p_post, ACTION_NAME_TO_ID["seismic_retrofit"])
                p_post = replace(p_up, damage=float(np.clip(p_up.damage + 0.50 * d_eq, 0.0, 0.95)), closed=False)
            updated.append(p_post)
        nxt.particles = updated
        return nxt

    def _single_state_belief(self, base_state: AssetCapacityState, damage: float) -> ParticleBeliefState:
        """Construct a 1-particle deterministic belief proxy for fast continuation table lookup."""
        bel = ParticleBeliefState.__new__(ParticleBeliefState)
        bel.n_particles = 1
        bel._seed = 0
        bel._copy_counter = 0
        bel.rng = np.random.default_rng(0)
        bel.particles = [replace(base_state, damage=float(np.clip(damage, 0.0, 0.95)), closed=False)]
        bel.weights = np.ones(1, dtype=np.float64)
        return bel

    def _step_belief_with_lead_time(
        self,
        belief: ParticleBeliefState,
        c_act: int,
        cache: HazardScenarioCache,
        dt_days: float,
        pending_lead: int = 0,
    ) -> tuple[ParticleBeliefState, int]:
        """Advance belief & ``pending_lead`` counter by 1 rollout step respecting ``retrofit_lead_steps`` (D12)."""
        retro_id = ACTION_NAME_TO_ID["seismic_retrofit"]
        lead_cfg = max(0, int(self.cfg.retrofit_lead_steps))
        if pending_lead > 0:
            rem = pending_lead - 1
            b_nxt = self._deterministic_belief_step(
                belief,
                c_act,
                cache,
                dt_days,
                delayed_retrofit_mobilization=(c_act == retro_id),
                complete_retrofit_end_of_step=(rem == 0),
            )
            return b_nxt, rem

        if c_act == retro_id and lead_cfg > 0:
            rem = lead_cfg - 1
            b_nxt = self._deterministic_belief_step(
                belief,
                retro_id,
                cache,
                dt_days,
                delayed_retrofit_mobilization=True,
                complete_retrofit_end_of_step=(rem == 0),
            )
            return b_nxt, rem

        return self._deterministic_belief_step(belief, c_act, cache, dt_days), 0

    def _continuation_rollout_value(
        self,
        belief: ParticleBeliefState,
        caches: list[HazardScenarioCache],
        step_idx: int,
        cap: float,
        dt_days: float,
        pending_lead: int = 0,
        frame_graph: object | None = None,
    ) -> float:
        """Recursive receding-horizon continuation value respecting ``pending_lead`` mobilization (D12)."""
        if step_idx >= len(caches):
            return 0.0
        cache = caches[step_idx]
        retro_id = ACTION_NAME_TO_ID["seismic_retrofit"]
        if pending_lead > 0:
            # Retrofit mobilization already paid & underway; cannot pay for a second simultaneous retrofit
            follow_actions = (
                ACTION_NAME_TO_ID["noop"],
                ACTION_NAME_TO_ID["temporary_closure"],
                ACTION_NAME_TO_ID["minor_repair"],
            )
            trans_classes = (ACTION_NAME_TO_ID["noop"], ACTION_NAME_TO_ID["minor_repair"])
        else:
            follow_actions = (
                ACTION_NAME_TO_ID["noop"],
                ACTION_NAME_TO_ID["temporary_closure"],
                ACTION_NAME_TO_ID["minor_repair"],
                retro_id,
            )
            trans_classes = (ACTION_NAME_TO_ID["noop"], ACTION_NAME_TO_ID["minor_repair"], retro_id)

        cont_by_class: dict[int, float] = {}
        if step_idx + 1 < len(caches):
            for c_act in trans_classes:
                b_nxt, nxt_lead = self._step_belief_with_lead_time(belief, c_act, cache, dt_days, pending_lead=pending_lead)
                cont_by_class[c_act] = self.cfg.discount_gamma * self._continuation_rollout_value(
                    b_nxt, caches, step_idx + 1, cap, dt_days, pending_lead=nxt_lead, frame_graph=frame_graph
                )
        else:
            for c_act in trans_classes:
                cont_by_class[c_act] = 0.0

        step_cands: dict[str, dict] = {}
        for a in follow_actions:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (self.cfg.retrofit_lead_steps > 0 and a == retro_id)
                else a
            )
            r = self._evaluate_belief_risk_quad(belief, eff_a, cache, n_quad=1, frame_graph=frame_graph)
            if eff_a != a:
                r = dict(r)
                r["direct_cost"] = ACTIONS[a].direct_cost
                r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
            cvar_step = r["cvar_alpha"]
            if self.cfg.rollout_uncertainty_beta > 0.0 and cache.latent_epistemic_var > 0.0:
                cvar_step = min(
                    1.0,
                    cvar_step + self.cfg.rollout_uncertainty_beta * math.sqrt(max(cache.latent_epistemic_var, 0.0)),
                )
            j_step = (
                self._penalized_objective(r["expected_total_cost"], cvar_step, cap)
                + cont_by_class[_transition_class(a)]
            )
            step_cands[ACTIONS[a].name] = {
                "cvar_alpha": float(cvar_step),
                "objective": float(j_step),
                "direct_cost": float(r["direct_cost"]),
                "expected_total_cost": float(r["expected_total_cost"]),
            }
        _, _, step_cand, _, _ = _select_hard_constrained_candidate(step_cands, cap, cost_key="objective")
        return float(step_cand["objective"])

    def plan_meso_rollout(
        self,
        belief: ParticleBeliefState,
        hazard_caches: HazardScenarioCache | Sequence[HazardScenarioCache],
        cvar_cap: float | None = None,
        horizon: int | None = None,
        dt_days: float = 30.0,
        include_inspections: bool = True,
        max_total_cost: float | None = None,
        frame_graph: object | None = None,
    ) -> dict:
        """Multi-step receding-horizon belief-space MPC with multi-step preposterior VoI (D12 fixed)."""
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
                    belief, caches[0], cvar_cap=cap, max_total_cost=max_total_cost, frame_graph=frame_graph
                )
                res_1["rollout_horizon"] = 1
                return res_1
            table_1: dict[str, dict] = {}
            for a in direct_candidates:
                eff_a = (
                    ACTION_NAME_TO_ID["noop"]
                    if (self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                    else a
                )
                r = dict(self.evaluate_belief_risk(belief, eff_a, caches[0], frame_graph=frame_graph))
                if eff_a != a:
                    r["direct_cost"] = ACTIONS[a].direct_cost
                    r["expected_total_cost"] = ACTIONS[a].direct_cost + r["mean_loss"]
                r["expected_direct_cost"] = r["direct_cost"]
                r["objective"] = self._penalized_objective(r["expected_total_cost"], r["cvar_alpha"], cap)
                table_1[ACTIONS[a].name] = r
            best_name_1, best_id_1, best_cand_1, cap_feas_1, cap_viol_1 = _select_hard_constrained_candidate(
                table_1, cap, cost_key="objective", budget_cap=max_total_cost
            )
            return {
                "selected_action_id": best_id_1,
                "selected_action": best_name_1,
                "selected_objective": float(best_cand_1["objective"]),
                "cvar_cap": cap,
                "cap_feasible": cap_feas_1,
                "cap_violation": cap_viol_1,
                "rollout_horizon": 1,
                "candidates": table_1,
            }

        # D12 fix: Propagate belief & pending_lead through step 0 properly when retrofit_lead_steps > 0!
        cont_0: dict[int, float] = {}
        for c_act in (
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ):
            b1, nxt_lead = self._step_belief_with_lead_time(belief, c_act, caches[0], dt_days, pending_lead=0)
            cont_0[c_act] = self.cfg.discount_gamma * self._continuation_rollout_value(
                b1, caches, 1, cap, dt_days, pending_lead=nxt_lead, frame_graph=frame_graph
            )

        table: dict[str, dict] = {}
        for a in direct_candidates:
            eff_a = (
                ACTION_NAME_TO_ID["noop"]
                if (self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                else a
            )
            r0 = dict(self.evaluate_belief_risk(belief, eff_a, caches[0], frame_graph=frame_graph))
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

        best_prior_name, best_prior_a, best_prior_cand, dir_feas, dir_viol = _select_hard_constrained_candidate(
            table, cap, cost_key="objective", budget_cap=max_total_cost
        )
        best_prior_obj = float(best_prior_cand["objective"])
        if not include_inspections:
            return {
                "selected_action_id": best_prior_a,
                "selected_action": best_prior_name,
                "selected_objective": best_prior_obj,
                "cvar_cap": cap,
                "cap_feasible": dir_feas,
                "cap_violation": dir_viol,
                "rollout_horizon": h_steps,
                "candidates": table,
            }

        # Precompute 5-point posterior-damage continuation table across all 3 transition classes (including delayed retrofit!)
        mu_d, sd_d = belief.damage_mean_and_std()
        mean_st = belief.mean_state()
        spread = max(sd_d, 0.04)
        d_grid = np.linspace(max(0.0, mu_d - 2.5 * spread), min(0.92, mu_d + 2.5 * spread), 5)
        v1_grid: dict[int, np.ndarray] = {}
        retro_cls = ACTION_NAME_TO_ID["seismic_retrofit"]
        grid_classes = (
            (ACTION_NAME_TO_ID["noop"], ACTION_NAME_TO_ID["minor_repair"], retro_cls)
            if self.cfg.retrofit_lead_steps > 0
            else (ACTION_NAME_TO_ID["noop"], ACTION_NAME_TO_ID["minor_repair"])
        )
        for c_act in grid_classes:
            vals = np.empty(d_grid.size, dtype=np.float64)
            for idx_g, d_val in enumerate(d_grid):
                b_proxy = self._single_state_belief(mean_st, float(d_val))
                b_p1, nxt_lead_p = self._step_belief_with_lead_time(b_proxy, c_act, caches[0], dt_days, pending_lead=0)
                vals[idx_g] = self.cfg.discount_gamma * self._continuation_rollout_value(
                    b_p1, caches, 1, cap, dt_days, pending_lead=nxt_lead_p, frame_graph=frame_graph
                )
            v1_grid[c_act] = vals
        if retro_cls not in v1_grid:
            v1_grid[retro_cls] = np.full(d_grid.size, cont_0[retro_cls], dtype=np.float64)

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
            obs_nodes, gh_w = self._build_truncated_mixture_obs_quadrature(
                belief, obs_sigma, n_quad_override=max(5, int(self.cfg.n_voi_quad))
            )

            exp_post_obj = 0.0
            exp_post_cvar = 0.0
            exp_followup_cost = 0.0
            exp_followup_total_cost = 0.0
            switch_prob = 0.0
            prior_node_objs = {a: 0.0 for a in follow_cands}
            for o_val, w_node in zip(obs_nodes, gh_w):
                if w_node <= 1e-12:
                    continue
                b_post = belief.copy()
                b_post.assimilate_inspection(float(o_val), obs_sigma)
                mu_post, _ = b_post.damage_mean_and_std()
                node_cands: dict[str, dict] = {}
                for a in follow_cands:
                    eff_a = (
                        ACTION_NAME_TO_ID["noop"]
                        if (self.cfg.retrofit_lead_steps > 0 and a == ACTION_NAME_TO_ID["seismic_retrofit"])
                        else a
                    )
                    r_p = dict(self._evaluate_belief_risk_quad(b_post, eff_a, caches[0], n_quad=3, frame_graph=frame_graph))
                    if eff_a != a:
                        r_p["direct_cost"] = ACTIONS[a].direct_cost
                        r_p["expected_total_cost"] = ACTIONS[a].direct_cost + r_p["mean_loss"]
                    j_p0 = self._penalized_objective(r_p["expected_total_cost"], r_p["cvar_alpha"], cap)
                    c_cls = _transition_class(a)
                    cont_p = float(np.interp(mu_post, d_grid, v1_grid[c_cls]))
                    j_tot = j_p0 + cont_p
                    r_p["objective"] = j_tot
                    node_cands[ACTIONS[a].name] = r_p
                    prior_node_objs[a] += float(w_node) * j_tot
                _, node_best_a, node_best_cand, _, _ = _select_hard_constrained_candidate(
                    node_cands, cap, cost_key="objective"
                )
                exp_post_obj += float(w_node) * float(node_best_cand["objective"])
                exp_post_cvar += float(w_node) * float(node_best_cand["cvar_alpha"])
                exp_followup_cost += float(w_node) * ACTIONS[node_best_a].direct_cost
                exp_followup_total_cost += float(w_node) * float(node_best_cand["expected_total_cost"])
                if node_best_a != best_prior_a:
                    switch_prob += float(w_node)

            prior_feasible_follow = [
                a for a in follow_cands if table[ACTIONS[a].name]["cvar_alpha"] <= cap + 1e-12
            ]
            if prior_feasible_follow:
                matched_prior_best = min(prior_node_objs[a] for a in prior_feasible_follow)
            elif best_prior_a in prior_node_objs:
                matched_prior_best = prior_node_objs[best_prior_a]
            else:
                matched_prior_best = min(prior_node_objs.values())
            gross_voi_matched = float(max(0.0, matched_prior_best - exp_post_obj))
            signed_gross_voi = float(best_prior_obj - exp_post_obj)
            net_voi = float(gross_voi_matched - insp_cost)
            total_with_insp = float(best_prior_obj - net_voi)
            exp_dir_cost = float(insp_cost + exp_followup_cost)
            name = ACTIONS[insp_id].name
            table[name] = {
                "direct_cost": insp_cost,
                "expected_followup_cost": float(exp_followup_cost),
                "expected_followup_total_cost": float(exp_followup_total_cost),
                "expected_total_cost": float(insp_cost + exp_followup_total_cost),
                "expected_direct_cost": exp_dir_cost,
                "cvar_alpha": float(exp_post_cvar),
                "objective": float(total_with_insp),
                "gross_voi": gross_voi_matched,
                "signed_gross_voi": signed_gross_voi,
                "negative_gross_voi": bool(signed_gross_voi < -1e-9),
                "net_voi": float(net_voi),
                "decision_switch_prob": float(switch_prob),
            }

        best_name, best_action_id, best_cand, cap_feasible, cap_violation = _select_hard_constrained_candidate(
            table, cap, cost_key="objective", budget_cap=max_total_cost
        )
        return {
            "selected_action_id": best_action_id,
            "selected_action": best_name,
            "selected_objective": float(best_cand["objective"]),
            "cvar_cap": cap,
            "cap_feasible": cap_feasible,
            "cap_violation": cap_violation,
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
                z_dur=hazard_cache.z_dur,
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
        joint_portfolio_cvar_cap: float | None = None,
        evaluate_correlated_portfolio: bool = True,
    ) -> dict:
        """Portfolio action allocation via Exact MCKP DP (A36) + Common-Shock Rockafellar-Uryasev (D13).

        1. Solves the exact Multiple-Choice Knapsack DP on a ``1e-4`` budget grid (globally
           optimal for separable site objectives + per-site CVaR cap penalties).
        2. Evaluates spatially correlated common-shock ground-motion fields across all sites
           simultaneously via ``sample_portfolio_spectra(..., return_full_spectra=True)`` to
           compute the true joint portfolio window ``CVaR_alpha(sum_s omega_s Y_s(a_s))`` and,
           when ``joint_portfolio_cvar_cap`` is active, runs Rockafellar-Uryasev tail-subgradient
           MCKP iterations to tighten joint portfolio tail risk without violating ``max_emergency_budget``.
        """
        _M_FEAS = 1e4
        n_s = len(sites)
        site_plans = []
        for idx, (site, bel) in enumerate(zip(sites, site_beliefs)):
            fg = site.get_frame_graph() if hasattr(site, "get_frame_graph") else getattr(site, "frame_graph", None)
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
                    bel, seq_caches, cvar_cap=cvar_cap_per_site, max_total_cost=max_emergency_budget, frame_graph=fg
                )
            else:
                plan = self.plan_meso_operational(
                    bel, cache, cvar_cap=cvar_cap_per_site, max_total_cost=max_emergency_budget, frame_graph=fg
                )
            noop_cvar = float(plan["candidates"]["noop"]["cvar_alpha"])
            noop_cap_pen = 45.0 * max(0.0, noop_cvar - cvar_cap_per_site)
            noop_obj = (plan["candidates"]["noop"]["objective"] + noop_cap_pen) * site.importance_weight
            gains: list[tuple[int, float, float, float]] = []
            dp_gains: list[tuple[int, float, float, float]] = []
            for act_id, spec in ACTIONS.items():
                cand = plan["candidates"][spec.name]
                eff_cost = float(cand.get("expected_direct_cost", spec.direct_cost))
                if act_id != 0 and eff_cost > max_emergency_budget + 1e-9:
                    continue
                cand_cvar = float(cand["cvar_alpha"])
                cand_cap_pen = 45.0 * max(0.0, cand_cvar - cvar_cap_per_site)
                cand_obj = (cand["objective"] + cand_cap_pen) * site.importance_weight
                base_gain = float(noop_obj - cand_obj)
                if cand_cvar <= cvar_cap_per_site + 1e-12:
                    dp_gain = _M_FEAS + base_gain
                else:
                    dp_gain = base_gain - 500.0 * max(0.0, cand_cvar - cvar_cap_per_site)
                gains.append((act_id, eff_cost, base_gain, cand_cvar))
                dp_gains.append((act_id, eff_cost, dp_gain, cand_cvar))
            site_plans.append(
                {
                    "site": site.name,
                    "gains": gains,
                    "dp_gains": dp_gains,
                    "noop_cvar": noop_cvar,
                    "noop_obj": noop_obj,
                }
            )

        # Step 1: A36 Exact Multiple-Choice Knapsack Dynamic Programming (strict two-tier lexicographic feasibility)
        site_dp_gains = [sp["dp_gains"] for sp in site_plans]
        chosen, lam_dual, _ = _solve_exact_mckp_dp(site_dp_gains, max_emergency_budget, unit=1e-4)
        total_gain = float(
            sum(
                next(g for a, _, g, _ in site_plans[s_idx]["gains"] if a == chosen[s_idx])
                for s_idx in range(n_s)
            )
        )

        # Step 2: D13 Common-shock spatially correlated portfolio tail-risk evaluation & RU-MCKP refinement
        corr_cvar_noop = float("nan")
        corr_cvar_post = float("nan")
        indep_cvar_post = float("nan")
        solver_name = "exact_mckp_dp"

        if evaluate_correlated_portfolio and n_s > 0:
            rng_c = np.random.default_rng(seed + 7919)
            n_common = 200
            c_lat = float(np.mean([s.lat for s in sites]))
            c_lon = float(np.mean([s.lon for s in sites]))
            scen_c = pp_head.sample_scenarios(
                pp_params,
                batch_idx=0,
                n_draws=n_common,
                rng=rng_c,
                mag_tilt=0.80,
                min_engineering_mag=4.5,
                site_lat=c_lat,
                site_lon=c_lon,
                local_radius_km=280.0,
                spatial_temp=0.90,
            )
            iw_c = np.maximum(np.asarray(scen_c["iw_scenario"], dtype=np.float64), 0.0)
            iw_c_norm = iw_c / max(float(iw_c.sum()), 1e-30)
            lam_c = max(float(scen_c["expected_count"]), 0.0)
            r_c = float(pp_params["r_disp"][0].detach().cpu()) if ("r_disp" in pp_params) else None

            coords = np.array([[s.lat, s.lon] for s in sites], dtype=np.float64)
            vs30_arr = np.array([s.vs30_mps for s in sites], dtype=np.float64)
            port_sp = self.l2_gen.sample_portfolio_spectra(
                scen_c["mag"],
                coords,
                scen_c["lat"],
                scen_c["lon"],
                scen_c["depth_km"],
                0.60,
                rng_c,
                vs30_sites=vs30_arr,
                three_component_partition=True,
                use_finite_fault=use_finite_fault,
                return_full_spectra=True,
            )
            sa_port = port_sp["full_sa_sites_g"]  # (n_common, n_s, P)

            imp_w = np.array([max(float(s.importance_weight), 1e-6) for s in sites], dtype=np.float64)
            imp_w /= float(imp_w.sum())

            # Precompute common-shock single-event loss matrix L_{s, a, j} across feasible site actions
            site_act_losses: list[dict[int, np.ndarray]] = []
            for s_i, (site, bel) in enumerate(zip(sites, site_beliefs)):
                mean_st = bel.mean_state()
                _, r_hyp_s = hypocentral_distance_km(
                    site.lat, site.lon, scen_c["lat"], scen_c["lon"], scen_c["depth_km"]
                )
                act_map: dict[int, np.ndarray] = {}
                for act_id, _, _, _ in site_plans[s_i]["gains"]:
                    if act_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
                        # Expected post-inspection physical loss combines noop & temporary_closure by switch_prob
                        st_a = apply_physical_action(mean_st, ACTION_NAME_TO_ID["temporary_closure"])
                        y_cl = self.l3_eval.evaluate(
                            sa_port[:, s_i, :], st_a, fidelity=0, mag=scen_c["mag"], r_hyp_km=r_hyp_s
                        )["loss"]
                        y_0 = act_map.get(0)
                        if y_0 is None:
                            y_0 = self.l3_eval.evaluate(
                                sa_port[:, s_i, :],
                                apply_physical_action(mean_st, 0),
                                fidelity=0,
                                mag=scen_c["mag"],
                                r_hyp_km=r_hyp_s,
                            )["loss"]
                            act_map[0] = y_0
                        act_map[act_id] = 0.5 * y_0 + 0.5 * y_cl
                    else:
                        eff_a = (
                            ACTION_NAME_TO_ID["noop"]
                            if (self.cfg.retrofit_lead_steps > 0 and act_id == ACTION_NAME_TO_ID["seismic_retrofit"])
                            else act_id
                        )
                        if eff_a in act_map:
                            act_map[act_id] = act_map[eff_a]
                        else:
                            st_a = apply_physical_action(mean_st, eff_a)
                            act_map[act_id] = self.l3_eval.evaluate(
                                sa_port[:, s_i, :], st_a, fidelity=0, mag=scen_c["mag"], r_hyp_km=r_hyp_s
                            )["loss"]
                site_act_losses.append(act_map)

            def _joint_port_loss(alloc_ids: Sequence[int]) -> np.ndarray:
                y_tot = np.zeros(n_common, dtype=np.float64)
                for s_idx, a_id in enumerate(alloc_ids):
                    y_tot += imp_w[s_idx] * site_act_losses[s_idx][a_id]
                return np.clip(y_tot, 0.0, 1.0)

            y_noop_port = _joint_port_loss([0] * n_s)
            corr_cvar_noop = compound_poisson_window_cvar(
                y_noop_port, iw_c, lam_c, alpha=self.cfg.alpha, r_disp=r_c
            )["cvar_alpha"]

            y_post_port = _joint_port_loss(chosen)
            corr_cvar_post = compound_poisson_window_cvar(
                y_post_port, iw_c, lam_c, alpha=self.cfg.alpha, r_disp=r_c
            )["cvar_alpha"]

            # Independent-site comparison (shuffling common-shock indices independently per site)
            rng_ind = np.random.default_rng(seed + 8888)
            y_ind_port = np.zeros(n_common, dtype=np.float64)
            for s_idx, a_id in enumerate(chosen):
                perm_j = rng_ind.choice(n_common, size=n_common, replace=True, p=iw_c_norm)
                y_ind_port += imp_w[s_idx] * site_act_losses[s_idx][a_id][perm_j]
            indep_cvar_post = compound_poisson_window_cvar(
                np.clip(y_ind_port, 0.0, 1.0),
                np.ones(n_common, dtype=np.float64),
                lam_c,
                alpha=self.cfg.alpha,
                r_disp=r_c,
            )["cvar_alpha"]

            # Optional Rockafellar-Uryasev common-shock subgradient MCKP refinement when joint cap is exceeded
            if joint_portfolio_cvar_cap is not None and corr_cvar_post > float(joint_portfolio_cvar_cap) + 1e-6:
                j_cap = float(joint_portfolio_cvar_cap)
                mu_joint = 12.0
                best_alloc = list(chosen)
                best_feas_count = sum(
                    1
                    for s_idx in range(n_s)
                    if next(cv for a, _, _, cv in site_plans[s_idx]["gains"] if a == best_alloc[s_idx])
                    <= cvar_cap_per_site + 1e-12
                )
                best_joint_obj = -total_gain + mu_joint * max(0.0, corr_cvar_post - j_cap)
                cur_alloc = list(chosen)
                for _ in range(5):
                    y_cur = _joint_port_loss(cur_alloc)
                    v_q = weighted_quantile(y_cur, iw_c_norm, max(0.80, self.cfg.alpha - 0.04))
                    tail_ind = (y_cur >= v_q).astype(np.float64)
                    tail_mass = max(float(np.sum(iw_c_norm * tail_ind)), 1.0 - self.cfg.alpha)
                    aug_gains: list[list[tuple[int, float, float, float]]] = []
                    for s_idx, sp in enumerate(site_plans):
                        y_s0 = site_act_losses[s_idx][0]
                        t_0 = float(np.sum(iw_c_norm * tail_ind * y_s0)) / tail_mass
                        g_list: list[tuple[int, float, float, float]] = []
                        for act_id, cost, g_dp, cv_s in sp["dp_gains"]:
                            t_a = float(np.sum(iw_c_norm * tail_ind * site_act_losses[s_idx][act_id])) / tail_mass
                            joint_red = mu_joint * imp_w[s_idx] * (t_0 - t_a)
                            g_list.append((act_id, cost, g_dp + joint_red, cv_s))
                        aug_gains.append(g_list)
                    cand_alloc, cand_lam, _ = _solve_exact_mckp_dp(aug_gains, max_emergency_budget, unit=1e-4)
                    cand_base_gain = sum(
                        next(g for a, _, g, _ in site_plans[s_idx]["gains"] if a == cand_alloc[s_idx])
                        for s_idx in range(n_s)
                    )
                    cand_feas_count = sum(
                        1
                        for s_idx in range(n_s)
                        if next(cv for a, _, _, cv in site_plans[s_idx]["gains"] if a == cand_alloc[s_idx])
                        <= cvar_cap_per_site + 1e-12
                    )
                    cand_corr_cvar = compound_poisson_window_cvar(
                        _joint_port_loss(cand_alloc), iw_c, lam_c, alpha=self.cfg.alpha, r_disp=r_c
                    )["cvar_alpha"]
                    cand_joint_obj = -cand_base_gain + mu_joint * max(0.0, cand_corr_cvar - j_cap)
                    if cand_feas_count > best_feas_count or (
                        cand_feas_count == best_feas_count and cand_joint_obj < best_joint_obj - 1e-9
                    ):
                        best_feas_count = cand_feas_count
                        best_joint_obj = cand_joint_obj
                        best_alloc = list(cand_alloc)
                        corr_cvar_post = cand_corr_cvar
                        total_gain = float(cand_base_gain)
                        lam_dual = cand_lam
                        solver_name = "exact_mckp_dp+ru_common_shock"
                    cur_alloc = cand_alloc
                chosen = best_alloc

        def _cost_of(s_idx: int, a_id: int) -> float:
            return next(c for a, c, _, _ in site_plans[s_idx]["gains"] if a == a_id)

        allocations = []
        spend = 0.0
        recomputed_gain = 0.0
        for s_i, (site, act_id) in enumerate(zip(sites, chosen)):
            c_after = next(cv for a, _, _, cv in site_plans[s_i]["gains"] if a == act_id)
            g_after = next(g for a, _, g, _ in site_plans[s_i]["gains"] if a == act_id)
            eff_c = _cost_of(s_i, act_id)
            spend += eff_c
            recomputed_gain += g_after
            allocations.append(
                {
                    "site": site.name,
                    "action": ACTIONS[act_id].name,
                    "cost": round(eff_c, 6),
                    "direct_cost": ACTIONS[act_id].direct_cost,
                    "noop_cvar": site_plans[s_i]["noop_cvar"],
                    "post_action_cvar": c_after,
                    "cap_feasible": bool(c_after <= cvar_cap_per_site + 1e-12),
                    "cap_violation": float(max(0.0, c_after - cvar_cap_per_site)),
                }
            )
        return {
            "total_budget": max_emergency_budget,
            "cvar_cap_per_site": cvar_cap_per_site,
            "total_spend": spend,
            "dual_multiplier": lam_dual,
            "optimal_total_gain": float(recomputed_gain),
            "solver": solver_name,
            "cap_feasible": all(a["cap_feasible"] for a in allocations),
            "cap_violation": float(max((a["cap_violation"] for a in allocations), default=0.0)),
            "num_cap_violations": int(sum(1 for a in allocations if not a["cap_feasible"])),
            "correlated_portfolio_cvar_noop": corr_cvar_noop,
            "correlated_portfolio_cvar_post": corr_cvar_post,
            "independent_portfolio_cvar_post": indep_cvar_post,
            "allocations": allocations,
        }
