"""Phase 4: Two-Timescale Physical H-JEPA Latent MPC & VoI Controller (L5).

Implements LeCun's hierarchical latent Model Predictive Control over the
factorized state ``(z_eq, b(theta_a))``:

1. **Compound-Poisson Window Risk Propagator**: Maps single-event importance-sampled
   loss realizations ``{(y_i, w_i)}`` and L0's predicted window event count
   ``Lambda(z_eq, Delta)`` to the exact window-maximum loss distribution
   ``F_W(y | theta) = exp(-Lambda * P(Y > y | theta))``, then mixed over the particle belief
   ``F_W(y | b) = sum_i b_i F_W(y | theta_i)`` (state fixed over the window).
2. **Macro Strategic Planner (Annual / Multi-Year)**: Uses slow tectonic latent
   ``z_slow`` to decide capital ``seismic_retrofit`` vs. ``minor_repair`` vs. ``noop``
   and sets the operational tail-risk subgoal ``r_bar_op`` passed top-down to the
   Meso controller.
3. **Meso Operational Controller (1-7 Day Sequence Mode)**: Uses fast undeclustered
   sequence latent ``z_fast`` to compute the **two-stage Value of Information (VoI)**
   of ``inspect_shm_ndt`` / ``inspect_visual`` (inspect first, then conditionally
   close/repair if posterior belief reveals severe damage) vs. immediate
   ``temporary_closure``, ``minor_repair``, or ``noop`` under the hard constraint
   ``CVaR_alpha[W_{t:t+Delta} | b_t, a] <= r_bar_op``.  The constraint is enforced by
   rejection (audit V6): an action that violates the cap is chosen only when no candidate
   satisfies it, and then the least-violating one is chosen.  The risk of an inspect-then-act
   option is the CVaR of its *unconditional* window loss (audit F5).
4. **Multi-Site Portfolio Coordinator**: exact multiple-choice knapsack over a finite
   emergency budget; an inspection option is charged its own cost plus its follow-up
   actions (audit F6).

Event losses are the fidelity-0 L3 loss *distribution* (collapse drawn as a Bernoulli
outcome with probability ``p_collapse``), not its conditional mean (audit V7).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from cvar_psha.core.estimators import ess as _ess
from cvar_psha.core.psis import psis_smooth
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
    # Audit V6: the CVaR cap is a HARD constraint (rejection of infeasible actions). Any value > 0
    # enables it (the magnitude is no longer used); <= 0 disables it (risk-neutral baseline).
    dual_penalty_lambda: float = 6.0
    n_scenario_samples: int = 320
    n_belief_quad: int = 5             # Quantile particles from b(theta_a) for belief expectation
    n_voi_quad: int = 5                # Gauss-Hermite observation nodes for two-stage VoI
    rollout_horizon: int = 4           # Default receding-horizon MPC steps
    retrofit_lead_steps: int = 0       # Optional lead steps before full retrofit capacity takes effect
    discount_factor: float = 0.98
    aging_damage_per_day: float = 0.000333


# Audit V6: lexicographic hard-constraint objective. Every feasible action scores its expected
# cost (< 10 by construction: direct cost <= 0.2 plus window mean loss <= 1); every infeasible
# action scores INFEASIBLE_OFFSET + VIOLATION_SCALE * violation + cost, so it can only win when
# no feasible candidate exists, and then the smallest violation wins.
INFEASIBLE_OFFSET = 1.0e3
VIOLATION_SCALE = 1.0e6


def event_loss_mixture(l3_out: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Audit V7: per-event loss distribution from an ``MultiFidelityL3.evaluate`` output.

    At fidelity 0, ``l3_out["loss"]`` is ``E[Y | Sa]`` of the two-point mixture
    ``Y = loss_if_no_collapse`` w.p. ``1 - p`` and ``Y = loss_if_collapse`` w.p. ``p``.  CVaR is a
    tail functional of the loss itself (Liu 2020 Eq. 7, "CVaR_alpha = E{P_loss | P_loss >= VaR_alpha}",
    Multi-Hazard Structures/Urban Lifelines - Water, Drainage and Power/2020 - Liu - Quantifying the
    seismic risk for electric power distribution systems.md#L151), so the mixture is kept: returns
    atoms ``y`` (length 2N), probability
    multipliers ``m = [1 - p, p]`` (to multiply the scenario weights) and collapse flags ``c``.
    Outputs without the component keys (fidelity >= 1, deterministic collapse) reproduce ``loss``.
    """
    loss = np.asarray(l3_out["loss"], dtype=np.float64)
    p = np.clip(np.asarray(l3_out.get("p_collapse", np.zeros_like(loss)), dtype=np.float64), 0.0, 1.0)
    y_nc = np.asarray(l3_out.get("loss_if_no_collapse", loss), dtype=np.float64)
    y_c = np.asarray(l3_out.get("loss_if_collapse", loss), dtype=np.float64)
    c_nc = np.asarray(l3_out.get("collapse_if_no_collapse", np.zeros(loss.shape, dtype=bool)), dtype=bool)
    return (
        np.concatenate([y_nc, y_c]),
        np.concatenate([1.0 - p, p]),
        np.concatenate([c_nc, np.ones(loss.shape, dtype=bool)]),
    )


def _as_mixture(entry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accept a legacy deterministic loss array or an ``event_loss_mixture`` triple."""
    if isinstance(entry, tuple):
        return entry
    y = np.asarray(entry, dtype=np.float64)
    return y, np.ones_like(y), y >= 0.999


def _window_cdf_from_exceedance(p_single: np.ndarray, lam: float, r_disp: float | None) -> np.ndarray:
    """P(W <= g) for a compound Poisson / NB window with single-event exceedance ``p_single(g)``."""
    if r_disp is not None and r_disp > 0.0:
        return np.power(1.0 + (lam * p_single) / float(r_disp), -float(r_disp))
    return np.exp(-lam * p_single)


_np_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))


def _window_risk_from_cdf(cdf_w: np.ndarray, grid: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """(mean, VaR_alpha, CVaR_alpha) of a [0, 1]-valued W from its CDF on ``grid``.

    Rockafellar-Uryasev identity, Liu 2020 Eq. 9 (same md file as above, #L159-L161); identical to
    the arithmetic used inside ``compound_poisson_window_cvar``.
    """
    surv_w = 1.0 - cdf_w
    mean_w = float(_np_trapezoid(surv_w, grid))
    idx_v = int(np.searchsorted(cdf_w, alpha, side="left"))
    if idx_v >= len(grid):
        return mean_w, 1.0, 1.0
    var_w = float(grid[idx_v])
    cvar_w = float(min(1.0, var_w + float(_np_trapezoid(surv_w[idx_v:], grid[idx_v:])) / (1.0 - alpha)))
    return mean_w, var_w, cvar_w


def compound_poisson_window_cvar(
    event_losses: np.ndarray,
    event_weights: np.ndarray,
    expected_window_events: float,
    alpha: float = 0.99,
    n_grid: int = 1001,
    r_disp: float | None = None,
    collapse_flags: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact VaR & CVaR of window peak loss ``W = max_{j=1..N} Y_j``.

    Supports both Poisson ``N ~ Poisson(Lambda)`` (``r_disp=None`` or ``r -> inf``,
    ``F_W(y) = exp(-Lambda * P(Y > y))``) and endogenous Negative-Binomial /
    Gamma-Poisson cascades ``N ~ NB(Lambda, r(z_t))`` where marginalizing the
    latent Gamma intensity yields ``F_W(y) = (1 + Lambda * P(Y > y) / r)^(-r)``.

    ``collapse_flags`` (optional, same length as ``event_losses``) marks the atoms that are
    collapse outcomes (see ``event_loss_mixture``); without it, collapse is read as ``y >= 0.999``.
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
    mean_w = float(_np_trapezoid(surv_w, grid))

    # VaR_alpha: inf { g : F_W(g) >= alpha } <=> P(W > g) <= 1 - alpha
    idx_var = int(np.searchsorted(cdf_w, alpha, side="left"))
    if idx_var >= n_grid:
        var_w = 1.0
        cvar_w = 1.0
    else:
        var_w = float(grid[idx_var])
        # Rockafellar-Uryasev identity: CVaR_alpha(W) = var_w + (1/(1-alpha)) * int_{var_w}^1 P(W > g) dg
        tail_integral = float(_np_trapezoid(surv_w[idx_var:], grid[idx_var:]))
        cvar_w = float(min(1.0, var_w + tail_integral / (1.0 - alpha)))

    if collapse_flags is not None:
        p_coll_single = float(np.sum(w * np.asarray(collapse_flags, dtype=bool)) / w_sum)
    else:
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
        cvar_como = float(min(1.0, v_c + float(_np_trapezoid(surv_como[idx_c:], grid[idx_c:])) / (1.0 - alpha)))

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
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        epistemic_ln_scale: np.ndarray | None = None,
    ):
        self.sa_g = sa_g
        self.z_gm = z_gm
        self.weights = weights
        self.expected_count = expected_count
        self.r_disp = r_disp
        self.mag = mag
        self.r_hyp_km = r_hyp_km
        self.epistemic_ln_scale = epistemic_ln_scale

    @classmethod
    def from_l4_samples(
        cls,
        sa_g: np.ndarray,
        z_gm: np.ndarray,
        weights: np.ndarray,
        expected_count: float,
        r_disp: float | None = None,
        epistemic_ln_scale: np.ndarray | None = None,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
    ) -> "HazardScenarioCache":
        """Construct an L5 hazard cache directly from L4 importance-sampled outputs (audit L5 F3).

        Propagates L4 importance weights and epistemic GMPE/source uncertainty into L5 without
        re-sampling or collapsing epistemic variance.
        """
        sa_arr = np.asarray(sa_g, dtype=np.float64)
        ep_arr = None
        if epistemic_ln_scale is not None:
            ep_arr = np.asarray(epistemic_ln_scale, dtype=np.float64)
            sa_arr = sa_arr * np.exp(ep_arr)[:, None]
        return cls(
            sa_g=sa_arr,
            z_gm=np.asarray(z_gm, dtype=np.float64),
            weights=np.maximum(np.asarray(weights, dtype=np.float64), 0.0),
            expected_count=float(expected_count),
            r_disp=r_disp,
            mag=None if mag is None else np.asarray(mag, dtype=np.float64),
            r_hyp_km=None if r_hyp_km is None else np.asarray(r_hyp_km, dtype=np.float64),
            epistemic_ln_scale=ep_arr,
        )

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
        sigma_epistemic: float = 0.0,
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
        # Audit §6.6: forward actual hypocentral depth to BSSA14 R_JB conversion
        spec = l2_gen.generate_spectra(
            scen["mag"], r_hyp, eps, z_gm, vs30=vs30, hypo_depth_km=scen["depth_km"]
        )
        sa_g = spec["sa_g"]
        ep_shift = None
        if sigma_epistemic > 0.0:
            ep_shift = rng.normal(0.0, float(sigma_epistemic), size=n_draws)
            sa_g = sa_g * np.exp(ep_shift)[:, None]
        r_val = float(pp_params["r_disp"][0].detach().cpu()) if (use_nb_window and "r_disp" in pp_params) else None
        return cls(
            sa_g=sa_g,
            z_gm=z_gm,
            weights=iw,
            expected_count=scen["expected_count"],
            r_disp=r_val,
            mag=scen["mag"],
            r_hyp_km=r_hyp,
            epistemic_ln_scale=ep_shift,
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
        sigma_epistemic: float = 0.0,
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
        spec = l2_gen.generate_spectra(
            mags, r_hyp, eps, z_gm, vs30=vs30, hypo_depth_km=depth_km
        )
        sa_g = spec["sa_g"]
        ep_shift = None
        if sigma_epistemic > 0.0:
            ep_shift = rng.normal(0.0, float(sigma_epistemic), size=n_draws)
            sa_g = sa_g * np.exp(ep_shift)[:, None]
        return cls(
            sa_g=sa_g,
            z_gm=z_gm,
            weights=iw,
            expected_count=float(expected_count),
            r_disp=None,
            mag=mags,
            r_hyp_km=r_hyp,
            epistemic_ln_scale=ep_shift,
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
        compute_ci: bool = False,
        n_bootstrap: int = 80,
        ci_seed: int = 0,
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
        flags_all = []
        exp_particle_cvar = 0.0
        w_haz = np.maximum(np.asarray(hazard_cache.weights, dtype=np.float64), 0.0)
        w_haz_sum = float(w_haz.sum())
        lam = max(float(hazard_cache.expected_count), 0.0)
        r_disp = hazard_cache.r_disp
        live = lam > 1e-12 and w_haz_sum > 0.0
        grid = np.linspace(0.0, 1.0, 1001)
        cdf_mix = np.zeros_like(grid)
        pc_mix = 0.0
        pzero_mix = 0.0
        pw_tot = 0.0
        for r_idx, pw in zip(rep_indices, rep_weights):
            if pw <= 1e-12:
                continue
            # Audit V7: per-event loss DISTRIBUTION (collapse as a Bernoulli atom), not E[Y | Sa].
            if precomputed_particle_losses is not None:
                y_i, m_i, c_i = _as_mixture(precomputed_particle_losses[r_idx])
            else:
                st_post = apply_physical_action(belief.particles[r_idx], action_id)
                y_i, m_i, c_i = event_loss_mixture(self.l3_eval.evaluate(hazard_cache.sa_g, st_post, fidelity=0))
            w_i = np.tile(w_haz, len(y_i) // len(w_haz)) * m_i
            losses_all.append(y_i)
            weights_all.append(w_i * float(pw))
            flags_all.append(c_i)
            # Audit F5 (requires L5 F4): window distribution given theta_i, theta fixed over the window.
            if live:
                p_exc = (w_i[:, None] * (y_i[:, None] > grid[None, :])).sum(axis=0) / w_haz_sum
                cdf_i = _window_cdf_from_exceedance(p_exc, lam, r_disp)
                pc_i = 1.0 - float(_window_cdf_from_exceedance(np.array([np.sum(w_i * c_i) / w_haz_sum]), lam, r_disp)[0])
                pz_i = float(_window_cdf_from_exceedance(np.array([np.sum(w_i * (y_i > 1e-9)) / w_haz_sum]), lam, r_disp)[0])
            else:
                cdf_i, pc_i, pz_i = np.ones_like(grid), 0.0, 1.0
            exp_particle_cvar += float(pw) * _window_risk_from_cdf(cdf_i, grid, self.cfg.alpha)[2]
            cdf_mix += float(pw) * cdf_i
            pc_mix += float(pw) * pc_i
            pzero_mix += float(pw) * pz_i
            pw_tot += float(pw)

        y_comb = np.concatenate(losses_all)
        w_comb = np.concatenate(weights_all)
        c_comb = np.concatenate(flags_all)
        # Pooled-mark call kept for its diagnostics (lam_p_pos, cvar_comonotone); its main outputs mix
        # the belief at the single-event level, exp(-Lambda E_b p), and are replaced below.
        risk = compound_poisson_window_cvar(
            y_comb, w_comb, hazard_cache.expected_count, alpha=self.cfg.alpha, r_disp=hazard_cache.r_disp,
            collapse_flags=c_comb,
        )
        if live and pw_tot > 0.0:
            # Predictive window CDF P(W <= g | b) = sum_i b_i P(W <= g | theta_i): the belief-weighted
            # average of state-conditional probabilities (Andriotis 2021 Eq. 5, Methods, ML and Statistics/
            # AI for Hazards/Multi-Hazard Deep Learning/2021 - Andriotis - Deep reinforcement learning driven
            # inspection and maintenance planning under incomplete information and constraints.md#L77-L79).
            # Mixing at this level makes "inspect, then the same action on every outcome" exactly the direct
            # action (sum_k q_k b^k = b), which the inspect-then-act policy risk below relies on.
            cdf_mix = np.clip(cdf_mix / pw_tot, 0.0, 1.0)
            mean_w, var_w, cvar_w = _window_risk_from_cdf(cdf_mix, grid, self.cfg.alpha)
            idx_var = int(np.searchsorted(cdf_mix, self.cfg.alpha, side="left"))
            pmf_w = np.empty_like(grid)
            pmf_w[0] = max(cdf_mix[0], 0.0)
            pmf_w[1:] = np.maximum(np.diff(cdf_mix), 0.0)
            if float(pmf_w.sum()) < 1.0 - 1e-12:
                pmf_w[-1] += 1.0 - float(pmf_w.sum())
            risk.update({
                "mean_loss": mean_w,
                "var_alpha": var_w,
                "cvar_alpha": cvar_w,
                "prob_collapse": pc_mix / pw_tot,
                "p_zero": pzero_mix / pw_tot,
                "p_exceed_var": float(1.0 - cdf_mix[min(idx_var, len(grid) - 1)]),
                "cvar_saturated": float(cvar_w >= 0.999),
                "fz_score": float(fissler_ziegel_score(var_w, cvar_w, grid, alpha=self.cfg.alpha, weights=pmf_w)),
            })
        direct_cost = ACTIONS[action_id].direct_cost
        risk["direct_cost"] = direct_cost
        risk["expected_total_cost"] = direct_cost + risk["mean_loss"]
        risk["expected_particle_cvar"] = float(exp_particle_cvar)
        # Audit L5 F9: expose IS weight quality (ESS, PSIS k_hat) and optional bootstrap CI
        risk["hazard_ess"] = float(_ess(w_haz))
        if w_haz.size >= 10 and w_haz_sum > 0.0:
            ps = psis_smooth(w_haz)
            risk["hazard_psis_k_hat"] = float(ps.k_hat)
            risk["hazard_psis_reliable"] = bool(ps.reliable)
        else:
            risk["hazard_psis_k_hat"] = float("nan")
            risk["hazard_psis_reliable"] = True
        if compute_ci and live and pw_tot > 0.0 and w_haz.size >= 4:
            rng_ci = np.random.default_rng(ci_seed)
            n_haz = w_haz.size
            boot_cvars = np.empty(n_bootstrap, dtype=np.float64)
            # Precompute per-particle single-event exceedance indicators per scenario draw
            for b_i in range(n_bootstrap):
                mult = rng_ci.poisson(1.0, size=n_haz).astype(np.float64)
                wb = w_haz * mult
                wb_s = float(wb.sum())
                if wb_s <= 0.0:
                    boot_cvars[b_i] = risk["cvar_alpha"]
                    continue
                cdf_b = np.zeros_like(grid)
                for (r_idx, pw), y_i, w_raw_i in zip(zip(rep_indices, rep_weights), losses_all, weights_all):
                    if pw <= 1e-12:
                        continue
                    # Reweight the 2N (or N) mixture atoms by the Poisson multiplier
                    m_rep = len(y_i) // n_haz
                    w_bi = (w_raw_i / float(pw)) * np.tile(mult, m_rep)
                    p_exc_b = (w_bi[:, None] * (y_i[:, None] > grid[None, :])).sum(axis=0) / wb_s
                    cdf_b += float(pw) * _window_cdf_from_exceedance(p_exc_b, lam, r_disp)
                cdf_b = np.clip(cdf_b / pw_tot, 0.0, 1.0)
                boot_cvars[b_i] = _window_risk_from_cdf(cdf_b, grid, self.cfg.alpha)[2]
            risk["cvar_se"] = float(np.std(boot_cvars, ddof=1)) if n_bootstrap > 1 else 0.0
            ci_lo, ci_hi = np.percentile(boot_cvars, [2.5, 97.5])
            risk["cvar_ci95_low"] = float(ci_lo)
            risk["cvar_ci95_high"] = float(ci_hi)
        return risk

    def _penalized_objective(self, expected_total_cost: float, cvar_val: float, cvar_cap: float) -> float:
        """Audit V6: hard CVaR constraint by rejection (lexicographic objective).

        Published problem: ``min_a c(a) s.t. CVaR_alpha[W | a] <= r_bar`` (design note
        docs/l0_l3/EQ-JEPA_sequential_definition.md#L158).  A fixed finite penalty is exact only if it
        exceeds every cost-saving/violation ratio, which a constant cannot guarantee.  Over a finite
        action set the exact solution is: keep feasible actions and minimise cost; if none is
        feasible, minimise the violation.  ``dual_penalty_lambda <= 0`` disables the constraint.
        """
        violation = max(0.0, float(cvar_val) - float(cvar_cap))
        if self.cfg.dual_penalty_lambda <= 0.0 or violation <= 0.0:
            return float(expected_total_cost)
        return float(expected_total_cost) + INFEASIBLE_OFFSET + VIOLATION_SCALE * violation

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
            r["feasible"] = bool(r["cvar_alpha"] <= self.cfg.macro_cvar_cap)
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

    def _penalized_objective_diff(
        self,
        etc_a: float,
        cvar_a: float,
        etc_b: float,
        cvar_b: float,
        cvar_cap: float,
    ) -> float:
        """Exact difference ``_penalized_objective(etc_a, cvar_a) - _penalized_objective(etc_b, cvar_b)``
        canceling ``INFEASIBLE_OFFSET`` analytically when both policies are infeasible so ``1e6`` penalty
        offsets never suffer catastrophic floating-point cancellation.
        """
        va = max(0.0, float(cvar_a) - float(cvar_cap))
        vb = max(0.0, float(cvar_b) - float(cvar_cap))
        if self.cfg.dual_penalty_lambda <= 0.0 or (va <= 0.0 and vb <= 0.0):
            return float(etc_a) - float(etc_b)
        if va > 0.0 and vb > 0.0:
            return (float(etc_a) - float(etc_b)) + VIOLATION_SCALE * (va - vb)
        return self._penalized_objective(etc_a, cvar_a, cvar_cap) - self._penalized_objective(etc_b, cvar_b, cvar_cap)

    def _build_quadrature_and_transition(
        self,
        belief: ParticleBeliefState,
        inspect_action_id: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, float]:
        """Construct adaptive Gauss-Legendre / Tobit preposterior nodes, predictive weights ``q_w``,
        and column-normalized quadrature-differential transition matrix ``P_mat`` (``sum_k P_{k,i} == 1``).
        """
        spec = ACTIONS[inspect_action_id]
        obs_sigma = spec.obs_sigma
        assert obs_sigma is not None
        sig = max(float(obs_sigma), 1e-4)
        obs_mode = spec.obs_mode
        w_parts = belief.weights / max(float(belief.weights.sum()), 1e-30)
        base_n_gl = max(21, int(self.cfg.n_voi_quad) * 4 + 1)

        if obs_mode == "modal_frequency":
            ln_f = np.array([math.log(max(modal_frequency_hz(p), 1e-6)) for p in belief.particles], dtype=np.float64)
            lo_y = float(np.min(ln_f)) - 5.0 * sig
            hi_y = float(np.max(ln_f)) + 5.0 * sig
            span_sigmas = max(hi_y - lo_y, 0.0) / sig
            n_gl = min(121, max(base_n_gl, int(math.ceil(4.5 * span_sigmas)) | 1))
            gl_x, gl_w = np.polynomial.legendre.leggauss(n_gl)
            half = 0.5 * (hi_y - lo_y)
            mid = 0.5 * (hi_y + lo_y)
            y_nodes = mid + half * gl_x
            dy_w = half * gl_w
            pdf_mat = np.exp(-0.5 * ((y_nodes[:, None] - ln_f[None, :]) / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)
            m_mat = dy_w[:, None] * pdf_mat
            obs_nodes = np.exp(y_nodes)
        else:
            # Exact Tobit censored Gaussian mixture on [0.0, 0.98]
            lo_bound, hi_bound = 0.0, 0.98
            d_parts = np.array([p.damage for p in belief.particles], dtype=np.float64)
            m_left = _std_norm_cdf((lo_bound - d_parts) / sig)
            m_right = _std_norm_cdf((d_parts - hi_bound) / sig)
            w_left = float(np.sum(w_parts * m_left))
            w_right = float(np.sum(w_parts * m_right))

            lo_int = max(lo_bound, float(np.min(d_parts)) - 5.0 * sig)
            hi_int = min(hi_bound, float(np.max(d_parts)) + 5.0 * sig)
            span_sigmas = max(hi_int - lo_int, 0.0) / sig
            n_gl = min(121, max(base_n_gl, int(math.ceil(4.5 * span_sigmas)) | 1))
            gl_x, gl_w = np.polynomial.legendre.leggauss(n_gl)

            nodes_list: list[np.ndarray] = []
            m_rows_list: list[np.ndarray] = []
            if w_left > 1e-15:
                nodes_list.append(np.array([lo_bound], dtype=np.float64))
                m_rows_list.append(m_left[None, :])
            if hi_int > lo_int + 1e-9:
                half = 0.5 * (hi_int - lo_int)
                mid = 0.5 * (hi_int + lo_int)
                o_int = mid + half * gl_x
                do_w = half * gl_w
                pdf_mat = np.exp(-0.5 * ((o_int[:, None] - d_parts[None, :]) / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)
                nodes_list.append(o_int)
                m_rows_list.append(do_w[:, None] * pdf_mat)
            if w_right > 1e-15:
                nodes_list.append(np.array([hi_bound], dtype=np.float64))
                m_rows_list.append(m_right[None, :])

            if nodes_list:
                obs_nodes = np.concatenate(nodes_list)
                m_mat = np.vstack(m_rows_list)
            else:
                obs_nodes = np.array([0.5 * (lo_bound + hi_bound)], dtype=np.float64)
                m_mat = np.ones((1, len(d_parts)), dtype=np.float64)

        col_sums = m_mat.sum(axis=0, keepdims=True)
        p_mat = np.where(col_sums > 1e-30, m_mat / np.maximum(col_sums, 1e-30), 1.0 / len(obs_nodes))
        q_raw = p_mat @ w_parts
        keep = q_raw > 1e-15
        if np.any(keep) and not np.all(keep):
            obs_nodes = obs_nodes[keep]
            m_keep = m_mat[keep]
            col_keep = m_keep.sum(axis=0, keepdims=True)
            p_mat = np.where(col_keep > 1e-30, m_keep / np.maximum(col_keep, 1e-30), 1.0 / len(obs_nodes))
            q_raw = p_mat @ w_parts
        q_sum = float(q_raw.sum())
        if q_sum > 1e-15:
            q_w = q_raw / q_sum
        else:
            q_w = np.full(len(obs_nodes), 1.0 / len(obs_nodes), dtype=np.float64)
            p_mat = np.full((len(obs_nodes), len(w_parts)), 1.0 / len(obs_nodes), dtype=np.float64)
        return obs_nodes, q_w, p_mat, obs_mode, sig

    def build_preposterior_quadrature(
        self,
        belief: ParticleBeliefState,
        inspect_action_id: int,
    ) -> tuple[np.ndarray, np.ndarray, str, float]:
        """Construct exact Gauss-Legendre preposterior observation nodes & weights ``(obs_nodes, weights, obs_mode, obs_sigma)``.

        - For ``damage_censored`` (visual inspection on ``[0, 0.98]``): exact left/right Tobit boundary
          atoms at ``0.0`` and ``0.98`` plus adaptive Gauss-Legendre quadrature over the open interior.
        - For ``modal_frequency`` (SHM): adaptive Gauss-Legendre quadrature over ``ln f_obs ~ N(ln f_1(theta), sigma_f^2)``,
          returning physical frequency nodes ``f_obs = exp(y)`` in Hz.
        """
        obs_nodes, q_w, _, obs_mode, sig = self._build_quadrature_and_transition(belief, inspect_action_id)
        return obs_nodes, q_w, obs_mode, sig

    def compute_inspection_voi(
        self,
        belief: ParticleBeliefState,
        inspect_action_id: int,
        hazard_cache: HazardScenarioCache,
        cvar_cap: float,
        node_order: np.ndarray | list[int] | None = None,
        policy_opt: str = "per_node",
    ) -> dict[str, float]:
        """Compute exact Bayes-consistent preposterior two-stage Value of Information (VoI) (T1-3 + G28).

        Policy optimization modes (audit §6.6):
          - ``"per_node"`` (default): at each observation node choose the min-cost follow-up meeting
            the cap under the posterior (least violation if none does), then score by unconditional CVaR.
          - ``"ru_exact"``: Rockafellar-Uryasev separable Lagrangian optimization over the exact
            UNCONDITIONAL policy CVaR cap ``v + (1/(1-alpha)) sum_k q_k E[(W(o_k, a_k) - v)^+] <= cvar_cap``,
            which jointly optimizes the observation-contingent follow-up rule ``a(o_k)`` and strictly
            dominates or matches the per-node heuristic.
        """
        follow_actions = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]
        # Because VoI nodes use exact reweight-only Bayes updates (resample=False), belief.particles
        # never change across quadrature nodes; precomputing per-particle exceedance curves once gives
        # a ~100x speedup with exact equivalence!  (Audit F5: the exact per-particle matrix is now used
        # for every particle count, because the inspect-then-act policy needs each node's full
        # window-loss CDF, not only its CVaR.)
        n_p = len(belief.particles)
        n_grid_v = 1001
        grid_v = np.linspace(0.0, 1.0, n_grid_v)
        w_haz = np.maximum(np.asarray(hazard_cache.weights, dtype=np.float64), 0.0)
        w_haz_sum = max(float(w_haz.sum()), 1e-30)
        lam_v = max(float(hazard_cache.expected_count), 0.0)
        r_disp_v = hazard_cache.r_disp
        w_prior = belief.weights / max(float(belief.weights.sum()), 1e-30)

        precomp_cdf: dict[int, np.ndarray] = {}
        precomp_p_coll: dict[int, np.ndarray] = {}
        precomp_mean_loss: dict[int, np.ndarray] = {}
        for a in follow_actions:
            cdf_mat = np.empty((n_p, n_grid_v), dtype=np.float64)
            pc_vec = np.empty(n_p, dtype=np.float64)
            ml_vec = np.empty(n_p, dtype=np.float64)
            for i_p, p in enumerate(belief.particles):
                # Audit V7: exceedance of the loss distribution (collapse as a Bernoulli atom).
                y_i, m_i, c_i = event_loss_mixture(
                    self.l3_eval.evaluate(hazard_cache.sa_g, apply_physical_action(p, a), fidelity=0)
                )
                w_i = np.tile(w_haz, 2) * m_i
                p_exc = (w_i[:, None] * (y_i[:, None] > grid_v[None, :])).sum(axis=0) / w_haz_sum
                # Window CDF given theta_i (theta fixed over the window; Andriotis 2021 Eq. 5, see
                # evaluate_belief_risk), mixed over the (posterior) belief below.
                cdf_mat[i_p] = _window_cdf_from_exceedance(p_exc, lam_v, r_disp_v)
                ml_vec[i_p] = _window_risk_from_cdf(cdf_mat[i_p], grid_v, self.cfg.alpha)[0] if lam_v > 1e-12 else 0.0
                pc_vec[i_p] = 1.0 - float(
                    _window_cdf_from_exceedance(np.array([float(np.sum(w_i * c_i)) / w_haz_sum]), lam_v, r_disp_v)[0]
                )
            precomp_cdf[a] = cdf_mat
            precomp_p_coll[a] = pc_vec
            precomp_mean_loss[a] = ml_vec

        def _fast_risk_from_weights(a_id: int, w_vec: np.ndarray) -> tuple[float, float, np.ndarray, float]:
            """Exact (expected_total_cost, cvar_alpha, window CDF on grid_v, P(collapse in window))."""
            w_n = w_vec / max(float(w_vec.sum()), 1e-30)
            if lam_v <= 1e-12:
                return ACTIONS[a_id].direct_cost, 0.0, np.ones(n_grid_v, dtype=np.float64), 0.0
            cdf_w = np.clip(w_n @ precomp_cdf[a_id], 0.0, 1.0)
            mean_w, _, cvar_w = _window_risk_from_cdf(cdf_w, grid_v, self.cfg.alpha)
            p_coll_w = float(w_n @ precomp_p_coll[a_id])
            return ACTIONS[a_id].direct_cost + mean_w, cvar_w, cdf_w, p_coll_w

        prior_objs = {}
        prior_risks: dict[int, tuple[float, float, np.ndarray, float]] = {}
        for a in follow_actions:
            etc, cv, cdf_pr, pc_pr = _fast_risk_from_weights(a, w_prior)
            prior_risks[a] = (etc, cv, cdf_pr, pc_pr)
            prior_objs[a] = self._penalized_objective(etc, cv, cvar_cap)
        best_prior_obj = min(prior_objs.values())
        best_prior_a = min(prior_objs, key=prior_objs.get)
        best_prior_etc, best_prior_cvar, _, _ = prior_risks[best_prior_a]

        obs_nodes, q_w, p_mat, obs_mode, obs_sigma = self._build_quadrature_and_transition(belief, inspect_action_id)
        if node_order is not None:
            order_idx = np.asarray(node_order, dtype=int)
            obs_nodes = obs_nodes[order_idx]
            q_w = q_w[order_idx]
            p_mat = p_mat[order_idx]

        d_vec = np.array([p.damage for p in belief.particles], dtype=np.float64)
        eta_vec = np.array([p.eta for p in belief.particles], dtype=np.float64)
        alp_vec = np.array([p.alpha_pv for p in belief.particles], dtype=np.float64)

        # Evaluate each node using exact quadrature-differential transition posterior weights
        node_results: list[tuple] = []
        node_all_actions: list[tuple[float, float, np.ndarray, list[tuple[int, float, float, np.ndarray, float]]]] = []
        for o_val, w_node, p_row in zip(obs_nodes, q_w, p_mat):
            o_f = float(o_val)
            w_f = float(w_node)
            if w_f <= 0.0:
                continue
            joint_row = w_prior * p_row
            j_sum = float(joint_row.sum())
            w_post = (joint_row / j_sum) if j_sum > 1e-30 else w_prior

            post_d = float(w_post @ d_vec)
            post_eta = float(w_post @ eta_vec)
            post_alp = float(w_post @ alp_vec)

            node_best_obj = float("inf")
            node_best_cvar = 1.0
            node_best_a = best_prior_a
            node_best_etc = 0.0
            node_best_cdf = np.ones(n_grid_v, dtype=np.float64)
            node_best_pcoll = 0.0
            act_rows = []
            for a in follow_actions:
                etc_p, cv_p, cdf_p, pc_p = _fast_risk_from_weights(a, w_post)
                act_rows.append((a, etc_p, cv_p, cdf_p, pc_p))
                obj_post = self._penalized_objective(etc_p, cv_p, cvar_cap)
                if obj_post < node_best_obj:
                    node_best_obj = obj_post
                    node_best_cvar = cv_p
                    node_best_a = a
                    node_best_etc = etc_p
                    node_best_cdf = cdf_p
                    node_best_pcoll = pc_p
            sw = 1.0 if node_best_a != best_prior_a else 0.0
            node_all_actions.append((o_f, w_f, w_post, act_rows))
            node_results.append((
                o_f, w_f, node_best_obj, node_best_cvar, sw, post_d, post_eta, post_alp,
                node_best_etc, ACTIONS[node_best_a].direct_cost, node_best_cdf, node_best_pcoll,
                node_best_a, w_post,
            ))

        # Canonical sort by observation value before accumulation => exact bit-identical sums under any node_order!
        node_results.sort(key=lambda row: row[0])
        node_all_actions.sort(key=lambda row: row[0])
        w_tot = sum(row[1] for row in node_results)
        norm_scale = 1.0 / w_tot if w_tot > 1e-15 else 1.0
        exp_post_obj = sum(row[1] * row[2] for row in node_results) * norm_scale
        exp_post_cvar = sum(row[1] * row[3] for row in node_results) * norm_scale
        switch_prob = sum(row[1] * row[4] for row in node_results) * norm_scale
        max_followup_cost = max((row[9] for row in node_results), default=0.0)

        def _evaluate_policy_from_action_choices(
            chosen_actions: list[int],
            q_nodes: np.ndarray,
            w_posts: list[np.ndarray],
        ) -> tuple[np.ndarray, float, float, float, float, float]:
            """Exact unconditional policy CDF, VaR, CVaR, expected cost, follow-up cost, and P(collapse)
            enforcing the probability-simplex martingale conservation identity ``sum_a bar_w_a == w_prior``.
            """
            bar_w: dict[int, np.ndarray] = {a: np.zeros(n_p, dtype=np.float64) for a in follow_actions}
            other_mass = np.zeros(n_p, dtype=np.float64)
            for q_k, wp_k, a_k in zip(q_nodes, w_posts, chosen_actions):
                if a_k != best_prior_a:
                    contrib = float(q_k) * wp_k
                    bar_w[a_k] = bar_w[a_k] + contrib
                    other_mass = other_mass + contrib
            bar_w[best_prior_a] = np.maximum(w_prior - other_mass, 0.0)
            tot_mass = max(sum(float(v.sum()) for v in bar_w.values()), 1e-30)

            if lam_v <= 1e-12:
                cdf_pol = np.ones(n_grid_v, dtype=np.float64)
                var_pol, cvar_pol, mean_loss_pol, pcoll_pol = 0.0, 0.0, 0.0, 0.0
            else:
                cdf_pol = np.zeros(n_grid_v, dtype=np.float64)
                pcoll_pol = 0.0
                for a in follow_actions:
                    if float(bar_w[a].sum()) > 0.0:
                        wa = bar_w[a] / tot_mass
                        cdf_pol = cdf_pol + (wa @ precomp_cdf[a])
                        pcoll_pol += float(wa @ precomp_p_coll[a])
                cdf_pol = np.clip(cdf_pol, 0.0, 1.0)
                mean_loss_pol, var_pol, cvar_pol = _window_risk_from_cdf(cdf_pol, grid_v, self.cfg.alpha)

            fup_cost = sum((float(bar_w[a].sum()) / tot_mass) * ACTIONS[a].direct_cost for a in follow_actions)
            etc_pol = fup_cost + mean_loss_pol
            return cdf_pol, var_pol, cvar_pol, etc_pol, fup_cost, pcoll_pol

        q_sorted = np.array([row[1] * norm_scale for row in node_results], dtype=np.float64)
        wp_sorted = [row[13] for row in node_results]
        acts_per_node = [int(row[12]) for row in node_results]
        cdf_policy, policy_var, policy_cvar, exp_post_etc, exp_followup_cost, policy_pcoll = (
            _evaluate_policy_from_action_choices(acts_per_node, q_sorted, wp_sorted)
        )

        # Audit §6.6: Rockafellar-Uryasev separable Lagrangian optimization under unconditional CVaR cap!
        if policy_opt == "ru_exact" and node_all_actions:
            n_k = len(node_all_actions)
            n_a = len(follow_actions)
            q_vec = np.array([row[1] for row in node_all_actions], dtype=np.float64) * norm_scale
            wp_ru = [row[2] for row in node_all_actions]
            etc_mat = np.empty((n_k, n_a), dtype=np.float64)
            dc_vec = np.array([ACTIONS[a].direct_cost for a in follow_actions], dtype=np.float64)
            cdf_arr = np.empty((n_k, n_a, n_grid_v), dtype=np.float64)
            for k_i, (_, _, _, arows) in enumerate(node_all_actions):
                for a_i, (_, etc_p, _, cdf_p, _) in enumerate(arows):
                    etc_mat[k_i, a_i] = etc_p
                    cdf_arr[k_i, a_i] = cdf_p
            # Precompute E[(W - v)^+] = int_v^1 (1 - F(g)) dg via reverse cumulative trapezoid on grid_v
            surv_arr = 1.0 - cdf_arr
            dg_v = 1.0 / (n_grid_v - 1)
            trap_inc = 0.5 * (surv_arr[:, :, :-1] + surv_arr[:, :, 1:]) * dg_v
            tail_int = np.zeros((n_k, n_a, n_grid_v), dtype=np.float64)
            tail_int[:, :, :-1] = np.cumsum(trap_inc[:, :, ::-1], axis=2)[:, :, ::-1]

            # Start from the per-node heuristic as incumbent so ru_exact NEVER does worse
            best_ru_state = None
            best_ru_gain = 0.0
            v_indices = np.unique(np.linspace(0, min(n_grid_v - 1, int(round(min(cvar_cap, 1.0) * (n_grid_v - 1))) + 10), 25).astype(int))
            lam_grid = (0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 15.0, 50.0, 250.0)
            inv_1ma = 1.0 / (1.0 - self.cfg.alpha)
            insp_c = ACTIONS[inspect_action_id].direct_cost
            inc_etc = exp_post_etc
            inc_cvar = policy_cvar
            for v_idx in v_indices:
                ex_ka = tail_int[:, :, v_idx] * inv_1ma  # (n_k, n_a)
                for lam_ru in lam_grid:
                    lag_ka = etc_mat + lam_ru * ex_ka
                    pick = np.argmin(lag_ka, axis=1)  # (n_k,)
                    cand_acts = [follow_actions[int(p)] for p in pick]
                    cdf_c, var_c, cvar_c, etc_c, fup_c, pcoll_c = _evaluate_policy_from_action_choices(
                        cand_acts, q_vec, wp_ru
                    )
                    gain_over_inc = self._penalized_objective_diff(
                        insp_c + inc_etc, inc_cvar, insp_c + etc_c, cvar_c, cvar_cap
                    )
                    if gain_over_inc > best_ru_gain + 1e-12:
                        best_ru_gain = gain_over_inc
                        best_ru_state = (pick.copy(), cdf_c, var_c, cvar_c, etc_c, fup_c, pcoll_c)
            if best_ru_state is not None:
                pick_best, cdf_policy, policy_var, policy_cvar, exp_post_etc, exp_followup_cost, policy_pcoll = best_ru_state
                max_followup_cost = float(np.max(dc_vec[pick_best]))
                switch_prob = float(np.sum(q_vec * (np.array([follow_actions[p] for p in pick_best]) != best_prior_a)))

        # Exact Bayes martingale diagnostics on (D, eta, alpha_pv)
        prior_mean = belief.mean_state()
        e_post_d = sum(row[1] * row[5] for row in node_results) * norm_scale
        e_post_eta = sum(row[1] * row[6] for row in node_results) * norm_scale
        e_post_alp = sum(row[1] * row[7] for row in node_results) * norm_scale

        insp_cost = ACTIONS[inspect_action_id].direct_cost
        # Policy objective: expected cost (inspection + follow-ups + window loss) under the hard cap on
        # the policy's unconditional CVaR (audit V6 + F5).
        policy_etc = insp_cost + exp_post_etc
        total_with_insp = self._penalized_objective(policy_etc, policy_cvar, cvar_cap)
        net_voi = self._penalized_objective_diff(best_prior_etc, best_prior_cvar, policy_etc, policy_cvar, cvar_cap)
        # A33: Report SIGNED gross VoI (risk-constrained J is nonlinear in belief, so negative gross VoI is possible!)
        gross_voi = self._penalized_objective_diff(best_prior_etc, best_prior_cvar, exp_post_etc, policy_cvar, cvar_cap)

        return {
            "gross_voi": float(gross_voi),
            "negative_gross_voi": bool(gross_voi < -1e-9),
            "net_voi": float(net_voi),
            "expected_objective_with_inspection": float(total_with_insp),
            "expected_total_cost_with_inspection": float(policy_etc),
            "expected_followup_cost": float(exp_followup_cost),
            "max_followup_cost": float(max_followup_cost),
            "policy_cvar": float(policy_cvar),
            "policy_var": float(policy_var),
            "policy_prob_collapse": float(policy_pcoll),
            "expected_post_cvar": float(exp_post_cvar),
            "expected_post_objective": float(exp_post_obj),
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
            r["feasible"] = bool(r["cvar_alpha"] <= cap)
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
                "expected_followup_cost": voi_res["expected_followup_cost"],
                "max_followup_cost": voi_res["max_followup_cost"],
                "expected_total_cost": voi_res["expected_total_cost_with_inspection"],
                # Audit F5: unconditional CVaR of the inspect-then-act policy (not E_o[CVaR]).
                "cvar_alpha": voi_res["policy_cvar"],
                "expected_post_cvar": voi_res["expected_post_cvar"],
                "prob_collapse": voi_res["policy_prob_collapse"],
                "feasible": bool(voi_res["policy_cvar"] <= cap),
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
        budget_mode: str = "expected",
    ) -> dict:
        """Portfolio action allocation by an exact multiple-choice knapsack DP.

        Audit F6: the gain of an inspection option includes its follow-up actions, so its budget
        cost must too.  ``budget_mode="expected"`` charges inspection + expected follow-up direct
        cost (budget met in expectation); ``"worst_case"`` charges inspection + the most expensive
        follow-up the policy can select (budget met on every outcome, a hard budget).
        """
        if budget_mode not in ("expected", "worst_case"):
            raise ValueError(f"budget_mode must be 'expected' or 'worst_case', got {budget_mode!r}")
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
                row = plan["candidates"][spec.name]
                cand_obj = row["objective"] * site.importance_weight
                gains.append((act_id, budgeted_action_cost(row, act_id, budget_mode), noop_obj - cand_obj, row["cvar_alpha"]))
            site_plans.append({"site": site.name, "gains": gains, "noop_cvar": plan["candidates"]["noop"]["cvar_alpha"]})

        # A36: Exact Multiple-Choice Knapsack Dynamic Programming (globally optimal on 0.001 cost grid!)
        unit = 0.001
        chosen, dp_last, B_units = solve_mckp(
            [[(a, c, g) for a, c, g, _ in sp["gains"]] for sp in site_plans], max_emergency_budget, unit=unit
        )
        n_s = len(sites)

        # Shadow dual multiplier lambda = marginal value of budget at optimum (finite difference on DP table)
        if B_units >= 2:
            lam_dual = float(max(0.0, (dp_last[B_units] - dp_last[max(0, B_units - 2)]) / (2.0 * unit)))
        else:
            lam_dual = 0.0

        allocations = []
        spend = 0.0
        direct_spend = 0.0
        total_gain = 0.0
        for s_i, (site, act_id) in enumerate(zip(sites, chosen)):
            c_after = next(cv for a, _, _, cv in site_plans[s_i]["gains"] if a == act_id)
            g_after = next(g for a, _, g, _ in site_plans[s_i]["gains"] if a == act_id)
            b_cost = next(c for a, c, _, _ in site_plans[s_i]["gains"] if a == act_id)
            spend += b_cost
            direct_spend += ACTIONS[act_id].direct_cost
            total_gain += g_after
            allocations.append(
                {
                    "site": site.name,
                    "action": ACTIONS[act_id].name,
                    "cost": b_cost,
                    "direct_cost": ACTIONS[act_id].direct_cost,
                    "noop_cvar": site_plans[s_i]["noop_cvar"],
                    "post_action_cvar": c_after,
                }
            )
        return {
            "total_budget": max_emergency_budget,
            "total_spend": spend,
            "direct_spend": direct_spend,
            "budget_mode": budget_mode,
            "dual_multiplier": lam_dual,
            "optimal_total_gain": float(total_gain),
            "solver": "exact_mckp_dp",
            "allocations": allocations,
        }

    def sequential_damage_window_risk(
        self,
        belief: ParticleBeliefState,
        action_id: int,
        hazard_cache: HazardScenarioCache,
        n_mc_windows: int = 400,
        seed: int = 0,
    ) -> dict[str, float]:
        """Multi-event within-window risk with sequential Park-Ang damage accumulation (audit L5 F7).

        Unlike the static-state compound-Poisson approximation (which holds ``theta_a`` fixed
        across all shocks in a window), draws ``N ~ Poisson(Lambda)`` (or ``NB(Lambda, r)``)
        and sequentially degrades asset damage ``D`` after each shock so aftershocks hit the
        damaged structure. Returns window peak-loss ``(mean_loss, var_alpha, cvar_alpha, prob_collapse)``
        plus ``mean_final_damage``.
        """
        from cvar_psha.core.estimators import weighted_var_cvar

        rng = np.random.default_rng(seed)
        lam = max(float(hazard_cache.expected_count), 0.0)
        if lam <= 1e-12 or hazard_cache.sa_g.shape[0] == 0:
            return {
                "mean_loss": 0.0, "var_alpha": 0.0, "cvar_alpha": 0.0,
                "prob_collapse": 0.0, "mean_final_damage": float(belief.mean_state().damage),
            }

        w_p = belief.weights / max(float(belief.weights.sum()), 1e-30)
        w_h = np.maximum(np.asarray(hazard_cache.weights, dtype=np.float64), 0.0)
        p_h = w_h / max(float(w_h.sum()), 1e-30)
        n_scen = hazard_cache.sa_g.shape[0]

        # Sample event counts N_w
        if hazard_cache.r_disp is not None and hazard_cache.r_disp > 0.0:
            r_v = float(hazard_cache.r_disp)
            lam_w = rng.gamma(shape=r_v, scale=lam / r_v, size=n_mc_windows)
            n_ev = rng.poisson(lam_w)
        else:
            n_ev = rng.poisson(lam, size=n_mc_windows)

        part_picks = rng.choice(len(belief.particles), size=n_mc_windows, p=w_p)
        win_loss = np.zeros(n_mc_windows, dtype=np.float64)
        win_coll = np.zeros(n_mc_windows, dtype=bool)
        final_d = np.empty(n_mc_windows, dtype=np.float64)

        for w_i in range(n_mc_windows):
            st = apply_physical_action(belief.particles[int(part_picks[w_i])], action_id)
            k_shocks = int(n_ev[w_i])
            if k_shocks == 0:
                final_d[w_i] = st.damage
                continue
            s_picks = rng.choice(n_scen, size=k_shocks, p=p_h)
            for s_idx in s_picks:
                out = self.l3_eval.evaluate(hazard_cache.sa_g[s_idx : s_idx + 1], st, fidelity=0)
                p_c = float(out["p_collapse"][0])
                did_coll = bool(rng.random() < p_c) or bool(out["collapse_if_no_collapse"][0])
                y_ev = float(out["loss_if_collapse"][0] if did_coll else out["loss_if_no_collapse"][0])
                win_loss[w_i] = max(win_loss[w_i], y_ev)
                if did_coll:
                    win_coll[w_i] = True
                    st = AssetCapacityState(
                        eta=st.eta, alpha_pv=st.alpha_pv, damage=0.95, T1=st.T1, zeta=st.zeta,
                        closed=st.closed, story_height_m=st.story_height_m,
                        nonstructural_ratio=st.nonstructural_ratio, pfa_capacity_g=st.pfa_capacity_g,
                    )
                    break
                # Accumulate Park-Ang-style damage increment for subsequent aftershocks in the same window
                idr = float(out["max_idr"][0])
                hyst = float(out["hysteretic_energy_ratio"][0])
                dd = max(0.0, 0.35 * max(idr / 0.04 - 0.15, 0.0) + 0.04 * max(hyst, 0.0))
                d_new = float(np.clip(st.damage + dd, 0.0, 0.95))
                st = AssetCapacityState(
                    eta=st.eta, alpha_pv=st.alpha_pv, damage=d_new, T1=st.T1, zeta=st.zeta,
                    closed=st.closed, story_height_m=st.story_height_m,
                    nonstructural_ratio=st.nonstructural_ratio, pfa_capacity_g=st.pfa_capacity_g,
                )
            final_d[w_i] = st.damage

        ones = np.ones(n_mc_windows, dtype=np.float64)
        v_hat, c_hat, _ = weighted_var_cvar(win_loss, ones, self.cfg.alpha)
        return {
            "mean_loss": float(np.mean(win_loss)),
            "var_alpha": float(v_hat),
            "cvar_alpha": float(c_hat),
            "prob_collapse": float(np.mean(win_coll)),
            "mean_final_damage": float(np.mean(final_d)),
        }

    def plan_multistep_mpc(
        self,
        belief: ParticleBeliefState,
        hazard_caches: list[HazardScenarioCache],
        cvar_caps: list[float] | None = None,
        discount: float = 0.98,
        aging_damage_per_step: float = 0.01,
    ) -> dict:
        """Multi-step receding-horizon constrained MPC over ``H = len(hazard_caches)`` periods (audit L5 F8).

        Replaces purely 1-step greedy selection by solving the receding-horizon Bellman recursion
        over direct physical actions ``{noop, temporary_closure, minor_repair, seismic_retrofit}``
        with discounted cumulative cost and per-period hard CVaR caps, capturing multi-period
        amortization of capital retrofits versus repeated short-term closures.
        """
        H = len(hazard_caches)
        if H == 0:
            raise ValueError("hazard_caches must be non-empty")
        caps = [self.cfg.meso_cvar_cap] * H if cvar_caps is None else [float(c) for c in cvar_caps]
        actions = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]

        def _advance_belief(bel: ParticleBeliefState, act_id: int) -> ParticleBeliefState:
            b_next = bel.copy()
            new_parts = []
            for p in b_next.particles:
                st = apply_physical_action(p, act_id)
                # Closure expires after the current period; persistent upgrades (repair/retrofit) carry forward!
                d_aged = float(np.clip(st.damage + aging_damage_per_step, 0.0, 0.95))
                new_parts.append(
                    AssetCapacityState(
                        eta=st.eta, alpha_pv=st.alpha_pv, damage=d_aged, T1=st.T1, zeta=st.zeta,
                        closed=False, story_height_m=st.story_height_m,
                        nonstructural_ratio=st.nonstructural_ratio, pfa_capacity_g=st.pfa_capacity_g,
                    )
                )
            b_next.particles = new_parts
            return b_next

        def _solve(step_t: int, bel: ParticleBeliefState) -> tuple[float, list[int], list[dict]]:
            best_val = float("inf")
            best_seq: list[int] = [actions[0]]
            best_evals: list[dict] = []
            for a in actions:
                r_t = self.evaluate_belief_risk(bel, a, hazard_caches[step_t])
                obj_t = self._penalized_objective(r_t["expected_total_cost"], r_t["cvar_alpha"], caps[step_t])
                if step_t + 1 < H:
                    b_next = _advance_belief(bel, a)
                    fut_val, fut_seq, fut_evals = _solve(step_t + 1, b_next)
                    tot_val = obj_t + discount * fut_val
                    seq = [a] + fut_seq
                    evals = [r_t] + fut_evals
                else:
                    tot_val = obj_t
                    seq = [a]
                    evals = [r_t]
                if tot_val < best_val:
                    best_val = tot_val
                    best_seq = seq
                    best_evals = evals
            return best_val, best_seq, best_evals

        # Evaluate each first-step action's optimal continuation for transparent comparison
        first_step_table: dict[str, dict] = {}
        best_overall_val = float("inf")
        best_overall_seq: list[int] = [actions[0]]
        for a0 in actions:
            r0 = self.evaluate_belief_risk(belief, a0, hazard_caches[0])
            obj0 = self._penalized_objective(r0["expected_total_cost"], r0["cvar_alpha"], caps[0])
            if H > 1:
                fut_val, fut_seq, _ = _solve(1, _advance_belief(belief, a0))
                tot_val = obj0 + discount * fut_val
                seq = [a0] + fut_seq
            else:
                tot_val = obj0
                seq = [a0]
            first_step_table[ACTIONS[a0].name] = {
                "step0_cost": r0["expected_total_cost"],
                "step0_cvar": r0["cvar_alpha"],
                "step0_feasible": bool(r0["cvar_alpha"] <= caps[0]),
                "horizon_objective": float(tot_val),
                "optimal_action_sequence": [ACTIONS[x].name for x in seq],
            }
            if tot_val < best_overall_val:
                best_overall_val = tot_val
                best_overall_seq = seq

        return {
            "horizon_steps": H,
            "recommended_action_id": best_overall_seq[0],
            "recommended_action": ACTIONS[best_overall_seq[0]].name,
            "optimal_action_sequence": [ACTIONS[x].name for x in best_overall_seq],
            "horizon_objective": float(best_overall_val),
            "candidates": first_step_table,
        }

    def plan_meso_rollout(
        self,
        belief: ParticleBeliefState,
        hazard_caches: HazardScenarioCache | list[HazardScenarioCache],
        horizon: int | None = None,
        dt_days: float = 30.0,
        cvar_cap: float | None = None,
        include_inspections: bool = True,
    ) -> dict:
        """Fast memoized receding-horizon POMDP-MPC rollout with optional step-0 VoI inspections."""
        if isinstance(hazard_caches, list):
            H = len(hazard_caches) if horizon is None else max(1, int(horizon))
            caches = (
                hazard_caches[:H]
                if len(hazard_caches) >= H
                else hazard_caches + [hazard_caches[-1]] * (H - len(hazard_caches))
            )
        else:
            H = max(1, int(self.cfg.rollout_horizon if horizon is None else horizon))
            caches = [hazard_caches] * H

        cap = self.cfg.meso_cvar_cap if cvar_cap is None else float(cvar_cap)
        discount = float(self.cfg.discount_factor)
        aging_step = float(self.cfg.aging_damage_per_day) * max(float(dt_days), 0.0)
        direct_actions = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
            ACTION_NAME_TO_ID["seismic_retrofit"],
        ]
        # Operational continuation actions for steps t >= 1 (capital seismic_retrofit is a step-0 commitment)
        cont_actions = [
            ACTION_NAME_TO_ID["noop"],
            ACTION_NAME_TO_ID["temporary_closure"],
            ACTION_NAME_TO_ID["minor_repair"],
        ]

        n_grid_fast = 201
        grid_fast = np.linspace(0.0, 1.0, n_grid_fast)
        dg_fast = 1.0 / (n_grid_fast - 1)
        cdf_cache: dict[tuple[int, float, float, float, bool], np.ndarray] = {}
        step_risk_cache: dict[tuple[int, tuple, int], tuple[float, float, float]] = {}
        dp_memo: dict[tuple[int, tuple], tuple[float, list[int]]] = {}

        def _fast_risk_uniform(cdf_arr: np.ndarray) -> tuple[float, float]:
            surv = 1.0 - cdf_arr
            mean_v = float((surv.sum() - 0.5 * (surv[0] + surv[-1])) * dg_fast)
            idx_v = int(np.searchsorted(cdf_arr, self.cfg.alpha, side="left"))
            if idx_v >= n_grid_fast:
                return mean_v, 1.0
            var_v = float(grid_fast[idx_v])
            if idx_v == n_grid_fast - 1:
                return mean_v, var_v
            s_tail = surv[idx_v:]
            tail_int = float((s_tail.sum() - 0.5 * (s_tail[0] + s_tail[-1])) * dg_fast)
            return mean_v, float(min(1.0, var_v + tail_int / (1.0 - self.cfg.alpha)))

        def _rep_particles(bel: ParticleBeliefState) -> tuple[list[int], np.ndarray]:
            w_p = bel.weights / max(float(bel.weights.sum()), 1e-30)
            n_p = len(bel.particles)
            if n_p <= int(self.cfg.n_belief_quad):
                return list(range(n_p)), w_p
            risk_key = np.array([p.effective_params()[0] * p.collapse_ductility() for p in bel.particles])
            order = np.argsort(risk_key)
            q_pts = np.linspace(0.1, 0.9, int(self.cfg.n_belief_quad))
            cdf = np.cumsum(w_p[order])
            r_idx = [int(order[min(np.searchsorted(cdf, q), n_p - 1)]) for q in q_pts]
            r_w = np.full(len(r_idx), 1.0 / len(r_idx), dtype=np.float64)
            return r_idx, r_w

        def _bel_key(bel: ParticleBeliefState) -> tuple:
            rep_idx, rep_w = _rep_particles(bel)
            return tuple(
                (
                    round(float(bel.particles[idx].eta), 5),
                    round(float(bel.particles[idx].alpha_pv), 5),
                    round(float(bel.particles[idx].damage), 5),
                    round(float(pw), 5),
                )
                for idx, pw in zip(rep_idx, rep_w)
                if pw > 1e-12
            )

        def _fast_eval(step_t: int, bel: ParticleBeliefState, act_id: int) -> tuple[float, float, float]:
            hc = caches[step_t]
            b_key = _bel_key(bel)
            ck = (id(hc), b_key, act_id)
            if ck in step_risk_cache:
                return step_risk_cache[ck]
            lam = max(float(hc.expected_count), 0.0)
            direct_c = ACTIONS[act_id].direct_cost
            w_haz = np.maximum(np.asarray(hc.weights, dtype=np.float64), 0.0)
            w_haz_sum = float(w_haz.sum())
            if lam <= 1e-12 or w_haz_sum <= 0.0 or not b_key:
                res = (direct_c, 0.0, self._penalized_objective(direct_c, 0.0, cap))
                step_risk_cache[ck] = res
                return res

            rep_idx, rep_w = _rep_particles(bel)
            cdf_mix = np.zeros(n_grid_fast, dtype=np.float64)
            pw_tot = 0.0
            for r_idx, pw in zip(rep_idx, rep_w):
                if pw <= 1e-12:
                    continue
                st_post = apply_physical_action(bel.particles[r_idx], act_id)
                pk = (
                    id(hc),
                    round(float(st_post.eta), 5),
                    round(float(st_post.alpha_pv), 5),
                    round(float(st_post.damage), 5),
                    bool(st_post.closed),
                )
                if pk not in cdf_cache:
                    y_i, m_i, _ = event_loss_mixture(self.l3_eval.evaluate(hc.sa_g, st_post, fidelity=0))
                    w_i = np.tile(w_haz, len(y_i) // len(w_haz)) * m_i
                    idx_bin = np.searchsorted(grid_fast, y_i, side="left")
                    hist = np.bincount(idx_bin, weights=w_i, minlength=n_grid_fast + 1)
                    p_exc = np.maximum(0.0, float(w_i.sum()) - np.cumsum(hist[:-1])) / w_haz_sum
                    cdf_cache[pk] = _window_cdf_from_exceedance(p_exc, lam, hc.r_disp)
                cdf_mix += float(pw) * cdf_cache[pk]
                pw_tot += float(pw)
            cdf_mix = np.clip(cdf_mix / max(pw_tot, 1e-15), 0.0, 1.0)
            mean_w, cvar_w = _fast_risk_uniform(cdf_mix)
            etc = direct_c + mean_w
            obj = self._penalized_objective(etc, cvar_w, cap)
            res = (etc, cvar_w, obj)
            step_risk_cache[ck] = res
            return res

        def _advance_belief(bel: ParticleBeliefState, act_id: int) -> ParticleBeliefState:
            b_next = bel.copy()
            new_parts = []
            for p in b_next.particles:
                st = apply_physical_action(p, act_id)
                d_aged = float(np.clip(st.damage + aging_step, 0.0, 0.95))
                new_parts.append(
                    AssetCapacityState(
                        eta=st.eta,
                        alpha_pv=st.alpha_pv,
                        damage=d_aged,
                        T1=st.T1,
                        zeta=st.zeta,
                        closed=False,
                        story_height_m=st.story_height_m,
                        nonstructural_ratio=st.nonstructural_ratio,
                        pfa_capacity_g=st.pfa_capacity_g,
                    )
                )
            b_next.particles = new_parts
            return b_next

        def _solve_cont(step_t: int, bel: ParticleBeliefState) -> tuple[float, list[int]]:
            mk = (step_t, _bel_key(bel))
            if mk in dp_memo:
                return dp_memo[mk]
            best_v = float("inf")
            best_s = [cont_actions[0]]
            for a in cont_actions:
                _, _, obj_t = _fast_eval(step_t, bel, a)
                if step_t + 1 < H:
                    fv, fs = _solve_cont(step_t + 1, _advance_belief(bel, a))
                    tv = obj_t + discount * fv
                    sq = [a] + fs
                else:
                    tv = obj_t
                    sq = [a]
                if tv < best_v:
                    best_v = tv
                    best_s = sq
            dp_memo[mk] = (best_v, best_s)
            return best_v, best_s

        table: dict[str, dict] = {}
        best_action_id = direct_actions[0]
        best_name = ACTIONS[best_action_id].name
        best_obj = float("inf")
        best_seq = [best_action_id]

        for a0 in direct_actions:
            etc0, cvar0, obj0 = _fast_eval(0, belief, a0)
            if H > 1:
                cont_val, fut_seq = _solve_cont(1, _advance_belief(belief, a0))
                tot_obj = obj0 + discount * cont_val
                seq = [a0] + fut_seq
            else:
                cont_val = 0.0
                tot_obj = obj0
                seq = [a0]
            name = ACTIONS[a0].name
            table[name] = {
                "direct_cost": ACTIONS[a0].direct_cost,
                "expected_total_cost": float(etc0),
                "cvar_alpha": float(cvar0),
                "feasible": bool(cvar0 <= cap),
                "step0_objective": float(obj0),
                "continuation_value": float(discount * cont_val),
                "objective": float(tot_obj),
                "optimal_action_sequence": [ACTIONS[x].name for x in seq],
            }
            if tot_obj < best_obj:
                best_obj = tot_obj
                best_action_id = a0
                best_name = name
                best_seq = seq

        best_direct_obj = best_obj

        if include_inspections:
            # Step-0 VoI inspection reusing cached step-0 L3 mixtures on grid_fast (zero duplicate L3 calls!)
            rep_idx0, rep_w0 = _rep_particles(belief)
            rep_bel = belief.copy()
            rep_bel.particles = [belief.particles[idx] for idx in rep_idx0]
            rep_bel.weights = np.asarray(rep_w0, dtype=np.float64).copy()
            n_rp = len(rep_bel.particles)
            hc0 = caches[0]
            lam0 = max(float(hc0.expected_count), 0.0)
            w_haz0 = np.maximum(np.asarray(hc0.weights, dtype=np.float64), 0.0)
            w_haz_sum0 = max(float(w_haz0.sum()), 1e-30)

            pre_cdf0: dict[int, np.ndarray] = {}
            for a0 in direct_actions:
                c_mat = np.ones((n_rp, n_grid_fast), dtype=np.float64)
                if lam0 > 1e-12 and w_haz_sum0 > 0.0:
                    for i_p, p_st in enumerate(rep_bel.particles):
                        st_post = apply_physical_action(p_st, a0)
                        pk = (
                            id(hc0),
                            round(float(st_post.eta), 5),
                            round(float(st_post.alpha_pv), 5),
                            round(float(st_post.damage), 5),
                            bool(st_post.closed),
                        )
                        if pk not in cdf_cache:
                            y_i, m_i, _ = event_loss_mixture(self.l3_eval.evaluate(hc0.sa_g, st_post, fidelity=0))
                            w_i = np.tile(w_haz0, len(y_i) // len(w_haz0)) * m_i
                            idx_bin = np.searchsorted(grid_fast, y_i, side="left")
                            hist = np.bincount(idx_bin, weights=w_i, minlength=n_grid_fast + 1)
                            p_exc = np.maximum(0.0, float(w_i.sum()) - np.cumsum(hist[:-1])) / w_haz_sum0
                            cdf_cache[pk] = _window_cdf_from_exceedance(p_exc, lam0, hc0.r_disp)
                        c_mat[i_p] = cdf_cache[pk]
                pre_cdf0[a0] = c_mat

            prior_step0_objs = {a0: table[ACTIONS[a0].name]["step0_objective"] for a0 in direct_actions}
            best_prior_a0 = min(prior_step0_objs, key=prior_step0_objs.get)
            best_prior_obj0 = prior_step0_objs[best_prior_a0]
            cont_by_follow = {a0: table[ACTIONS[a0].name]["continuation_value"] for a0 in direct_actions}

            orig_rep_w = rep_bel.weights.copy()
            for insp_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
                rep_bel.weights = orig_rep_w.copy()
                obs_nodes, q_w, obs_mode, obs_sigma = self.build_preposterior_quadrature(rep_bel, insp_id)
                node_rows = []
                for o_val, w_node in zip(obs_nodes, q_w):
                    w_f = float(w_node)
                    if w_f <= 1e-15:
                        continue
                    o_f = float(o_val)
                    rep_bel.weights = orig_rep_w.copy()
                    if obs_mode == "modal_frequency":
                        rep_bel.assimilate_modal_frequency(o_f, obs_sigma, resample=False)
                    else:
                        rep_bel.assimilate_inspection(o_f, obs_sigma, resample=False)
                    w_n = rep_bel.weights / max(float(rep_bel.weights.sum()), 1e-30)
                    nb_obj = float("inf")
                    nb_a = best_prior_a0
                    nb_etc = 0.0
                    nb_cdf = np.ones(n_grid_fast, dtype=np.float64)
                    for a0 in direct_actions:
                        cdf_p = np.clip(w_n @ pre_cdf0[a0], 0.0, 1.0)
                        mean_p, cv_p = _fast_risk_uniform(cdf_p)
                        etc_p = ACTIONS[a0].direct_cost + mean_p
                        obj_p = self._penalized_objective(etc_p, cv_p, cap)
                        if obj_p < nb_obj:
                            nb_obj = obj_p
                            nb_a = a0
                            nb_etc = etc_p
                            nb_cdf = cdf_p
                    node_rows.append((w_f, nb_a, nb_etc, ACTIONS[nb_a].direct_cost, nb_cdf))

                w_tot = max(sum(r[0] for r in node_rows), 1e-15)
                exp_post_etc = sum(r[0] * r[2] for r in node_rows) / w_tot
                exp_follow_c = sum(r[0] * r[3] for r in node_rows) / w_tot
                max_follow_c = max((r[3] for r in node_rows), default=0.0)
                sw_p = sum(r[0] * (1.0 if r[1] != best_prior_a0 else 0.0) for r in node_rows) / w_tot
                cdf_pol = np.zeros(n_grid_fast, dtype=np.float64)
                for r in node_rows:
                    cdf_pol += r[0] * r[4]
                cdf_pol = np.clip(cdf_pol / w_tot, 0.0, 1.0)
                _, pol_cvar = _fast_risk_uniform(cdf_pol)
                insp_cost = ACTIONS[insp_id].direct_cost
                pol_etc = insp_cost + exp_post_etc
                step0_insp_obj = self._penalized_objective(pol_etc, pol_cvar, cap)
                gross_v = float(best_prior_obj0 - self._penalized_objective(exp_post_etc, pol_cvar, cap))
                cont_insp = sum(r[0] * cont_by_follow[r[1]] for r in node_rows) / w_tot
                tot_insp_obj = float(step0_insp_obj + cont_insp)
                name = ACTIONS[insp_id].name
                net_v = float(best_direct_obj - tot_insp_obj)
                table[name] = {
                    "direct_cost": insp_cost,
                    "expected_followup_cost": float(exp_follow_c),
                    "max_followup_cost": float(max_follow_c),
                    "expected_total_cost": float(pol_etc),
                    "cvar_alpha": float(pol_cvar),
                    "feasible": bool(pol_cvar <= cap),
                    "continuation_value": float(cont_insp),
                    "objective": float(tot_insp_obj),
                    "gross_voi": gross_v,
                    "signed_gross_voi": gross_v,
                    "net_voi": net_v,
                    "decision_switch_prob": float(sw_p),
                }
                if tot_insp_obj < best_obj:
                    best_obj = tot_insp_obj
                    best_action_id = insp_id
                    best_name = name
                    best_seq = [insp_id] + [ACTION_NAME_TO_ID[x] for x in table[ACTIONS[best_prior_a0].name]["optimal_action_sequence"][1:]]

        return {
            "rollout_horizon": H,
            "selected_action_id": best_action_id,
            "selected_action": best_name,
            "selected_objective": float(best_obj),
            "optimal_action_sequence": [ACTIONS[x].name for x in best_seq],
            "cvar_cap": cap,
            "candidates": table,
        }


def budgeted_action_cost(candidate_row: dict, action_id: int, budget_mode: str = "expected") -> float:
    """Audit F6: budget cost of a planner option, counting the same actions its gain counts.

    Direct actions cost their ``direct_cost``.  An inspect-then-act option costs the inspection plus
    its follow-ups: expected follow-up cost (``"expected"``) or the most expensive follow-up
    (``"worst_case"``, so the budget holds on every observation outcome).
    """
    base = float(ACTIONS[action_id].direct_cost)
    if budget_mode == "worst_case":
        return base + float(candidate_row.get("max_followup_cost", 0.0))
    return base + float(candidate_row.get("expected_followup_cost", 0.0))


def solve_mckp(
    site_options: list[list[tuple[int, float, float]]],
    budget: float,
    unit: float = 0.001,
) -> tuple[list[int], np.ndarray, int]:
    """Exact multiple-choice knapsack: one option ``(action_id, cost, gain)`` per site, total cost <= budget.

    Costs are rounded UP to the ``unit`` grid so that a feasible grid solution is feasible in real
    costs.  Returns ``(chosen action ids, best value per budget level, budget in units)``.
    """
    B_units = max(0, int(math.floor(budget / unit + 1e-9)))
    n_s = len(site_options)
    NEG_INF = -1e18
    dp = np.full((n_s + 1, B_units + 1), NEG_INF, dtype=np.float64)
    choice_dp = np.zeros((n_s, B_units + 1), dtype=int)
    cost_units: list[dict[int, int]] = []
    dp[0, :] = 0.0

    for s_i, opts in enumerate(site_options):
        cu_site: dict[int, int] = {}
        for act_id, cost, net_gain in opts:
            c_u = max(0, int(math.ceil(float(cost) / unit - 1e-9)))
            cu_site[int(act_id)] = c_u
            if c_u > B_units:
                continue
            cand = dp[s_i, : B_units + 1 - c_u] + net_gain
            target_slice = dp[s_i + 1, c_u:]
            better = cand > target_slice
            dp[s_i + 1, c_u:] = np.where(better, cand, target_slice)
            choice_dp[s_i, c_u:] = np.where(better, int(act_id), choice_dp[s_i, c_u:])
        cost_units.append(cu_site)

    best_b = int(np.argmax(dp[n_s]))
    chosen = [0] * n_s
    rem_b = best_b
    for s_i in range(n_s - 1, -1, -1):
        a_opt = int(choice_dp[s_i, rem_b])
        chosen[s_i] = a_opt
        rem_b -= cost_units[s_i][a_opt]
    return chosen, dp[n_s].copy(), B_units
