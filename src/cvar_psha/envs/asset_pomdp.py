"""Phase 4: Partially Observable Asset & Portfolio Maintenance Environment (L5).

Models civil infrastructure assets (bridges, buildings) with hidden capacity state
``theta_a = (eta, alpha_pv, damage, T1, zeta, closed)`` subject to gradual aging,
stochastic seismic ductility accumulation, noisy inspections (Visual vs. SHM/NDT),
temporary closures, repairs, and capital seismic retrofits.

Strictly enforces Invariant I1: physical actions modify only ``theta_a`` or emit
observations ``o_t ~ p(o | damage)`` to update the Bayesian particle belief ``b_t``,
never altering the exogenous seismicity intensity ``lambda`` from L0.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.special import erf

from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState


@dataclass(frozen=True)
class LognormalFragilitySpec:
    """Site-specific multi-state lognormal fragility curve (HAZUS / FEMA P-58).

    Supports single-period ``period_s`` or multi-period composite ``period_weights``
    (e.g. ``((0.60, 0.55), (0.22, 0.25), (0.04, 0.20))``) via weighted geometric mean IM.
    """

    im_medians_g: tuple[float, ...] = (0.18, 0.36, 0.65, 1.15)
    betas: tuple[float, ...] = (0.45, 0.45, 0.45, 0.45)
    damage_state_ratios: tuple[float, ...] = (0.04, 0.16, 0.45, 1.00)
    period_s: float = 0.60
    period_weights: tuple[tuple[float, float], ...] | None = None

    def expected_loss(self, sa_g: np.ndarray, periods: np.ndarray | None = None) -> np.ndarray:
        """Compute expected loss ratio from ``sa_g`` (shape ``(N, P)`` or ``(N,)``)."""
        sa = np.asarray(sa_g, dtype=np.float64)
        if sa.ndim == 2:
            if self.period_weights is not None and periods is not None:
                p_arr = np.asarray(periods, dtype=np.float64)
                w_tot = sum(w for _, w in self.period_weights)
                ln_sa = np.zeros(sa.shape[0], dtype=np.float64)
                for p_t, w_t in self.period_weights:
                    j = int(np.argmin(np.abs(p_arr - p_t)))
                    ln_sa += (w_t / max(w_tot, 1e-12)) * np.log(np.maximum(sa[:, j], 1e-8))
                sa_im = np.exp(ln_sa)
            else:
                if periods is not None:
                    j = int(np.argmin(np.abs(np.asarray(periods, dtype=np.float64) - self.period_s)))
                else:
                    j = min(sa.shape[1] - 1, max(0, sa.shape[1] // 2))
                sa_im = np.maximum(sa[:, j], 1e-8)
        else:
            sa_im = np.maximum(sa, 1e-8)

        ln_sa = np.log(sa_im)
        p_exc = []
        for med, beta in zip(self.im_medians_g, self.betas):
            z = (ln_sa - math.log(max(med, 1e-6))) / max(beta, 1e-4)
            p_exc.append(0.5 * (1.0 + erf(z / math.sqrt(2.0))))
        p_exc_arr = np.stack(p_exc, axis=1)  # (N, K)
        # Ensure monotonicity across damage states
        for k in range(1, p_exc_arr.shape[1]):
            p_exc_arr[:, k] = np.minimum(p_exc_arr[:, k - 1], p_exc_arr[:, k])

        ratios = np.asarray(self.damage_state_ratios, dtype=np.float64)
        p_state = np.empty_like(p_exc_arr)
        p_state[:, :-1] = p_exc_arr[:, :-1] - p_exc_arr[:, 1:]
        p_state[:, -1] = p_exc_arr[:, -1]
        return np.clip(p_state @ ratios, 0.0, 1.0)


@dataclass(frozen=True)
class ActionSpec:
    name: str
    direct_cost: float
    obs_sigma: float | None = None  # None => no inspection observation emitted


ACTIONS: dict[int, ActionSpec] = {
    0: ActionSpec("noop", direct_cost=0.000, obs_sigma=None),
    1: ActionSpec("inspect_visual", direct_cost=0.004, obs_sigma=0.12),
    2: ActionSpec("inspect_shm_ndt", direct_cost=0.012, obs_sigma=0.035),
    3: ActionSpec("temporary_closure", direct_cost=0.018, obs_sigma=None),
    4: ActionSpec("minor_repair", direct_cost=0.055, obs_sigma=None),
    5: ActionSpec("seismic_retrofit", direct_cost=0.180, obs_sigma=None),
}

ACTION_NAME_TO_ID = {spec.name: k for k, spec in ACTIONS.items()}


def apply_physical_action(state: AssetCapacityState, action_id: int) -> AssetCapacityState:
    """Deterministic post-action capacity transition (prior to stochastic aging/shaking)."""
    spec = ACTIONS[action_id]
    # Closure applies only to the current operational step unless renewed
    base = replace(state, closed=False)
    if spec.name == "noop" or spec.name in ("inspect_visual", "inspect_shm_ndt"):
        return base
    if spec.name == "temporary_closure":
        return replace(base, closed=True)
    if spec.name == "minor_repair":
        # Emergency column shoring / epoxy injection with work-zone closure during active repair
        return replace(
            base,
            closed=True,
            eta=max(base.eta, min(0.30, base.eta + 0.05)),
            alpha_pv=max(base.alpha_pv, -0.035),
            damage=max(0.0, 0.20 * base.damage),
        )
    if spec.name == "seismic_retrofit":
        # Upgrades base-shear strength, confinement ductility, and removes post-yield softening!
        return replace(
            base,
            eta=max(base.eta, 0.46),
            alpha_pv=max(base.alpha_pv, 0.03),
            damage=0.02,
        )
    raise ValueError(f"Unknown action_id={action_id}")


class ParticleBeliefState:
    """Bayesian particle filter representing belief ``b_t = p(theta_a | history)``."""

    def __init__(
        self,
        n_particles: int = 48,
        eta_init: float = 0.22,
        alpha_pv_init: float = -0.06,
        damage_mean: float = 0.25,
        damage_std: float = 0.16,
        T1: float = 0.60,
        seed: int = 0,
    ):
        self.n_particles = int(n_particles)
        self.rng = np.random.default_rng(seed)
        damages = np.clip(self.rng.normal(damage_mean, damage_std, size=self.n_particles), 0.0, 0.88)
        etas = np.clip(self.rng.normal(eta_init, 0.02, size=self.n_particles), 0.12, 0.50)
        alphas = np.clip(self.rng.normal(alpha_pv_init, 0.01, size=self.n_particles), -0.12, 0.05)

        self.particles: list[AssetCapacityState] = [
            AssetCapacityState(
                eta=float(etas[i]),
                alpha_pv=float(alphas[i]),
                damage=float(damages[i]),
                T1=T1,
            )
            for i in range(self.n_particles)
        ]
        self.weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)

    def copy(self) -> "ParticleBeliefState":
        clone = ParticleBeliefState.__new__(ParticleBeliefState)
        clone.n_particles = self.n_particles
        clone.rng = np.random.default_rng(int(self.rng.integers(0, 2**31 - 1)))
        clone.particles = list(self.particles)
        clone.weights = self.weights.copy()
        return clone

    def mean_state(self, closed: bool = False) -> AssetCapacityState:
        w = self.weights / self.weights.sum()
        eta_m = float(sum(w[i] * p.eta for i, p in enumerate(self.particles)))
        alp_m = float(sum(w[i] * p.alpha_pv for i, p in enumerate(self.particles)))
        dmg_m = float(sum(w[i] * p.damage for i, p in enumerate(self.particles)))
        return AssetCapacityState(eta=eta_m, alpha_pv=alp_m, damage=dmg_m, T1=self.particles[0].T1, closed=closed)

    def damage_mean_and_std(self) -> tuple[float, float]:
        w = self.weights / self.weights.sum()
        d = np.array([p.damage for p in self.particles], dtype=np.float64)
        mu = float(np.sum(w * d))
        var = float(np.sum(w * (d - mu) ** 2))
        return mu, math.sqrt(max(var, 0.0))

    def transition_action_and_aging(self, action_id: int, dt_days: float, aging_rate_yr: float = 0.015) -> None:
        dt_yr = dt_days / 365.25
        drift = aging_rate_yr * dt_yr
        noise_sd = 0.015 * math.sqrt(max(dt_yr, 1e-4))
        new_particles = []
        for p in self.particles:
            p_act = apply_physical_action(p, action_id)
            d_new = float(np.clip(p_act.damage + drift + self.rng.normal(0.0, noise_sd), 0.0, 0.92))
            new_particles.append(replace(p_act, damage=d_new, closed=False))
        self.particles = new_particles

    def assimilate_inspection(self, obs_damage: float, obs_sigma: float) -> None:
        """Exact Bayesian likelihood update ``w_i <- w_i * N(obs | D_i, obs_sigma^2)``."""
        d = np.array([p.damage for p in self.particles], dtype=np.float64)
        log_lik = -0.5 * ((obs_damage - d) / max(obs_sigma, 1e-4)) ** 2
        log_lik -= np.max(log_lik)
        w_new = self.weights * np.exp(log_lik)
        total = float(w_new.sum())
        if total <= 1e-30:
            self.weights = np.full(self.n_particles, 1.0 / self.n_particles)
        else:
            self.weights = w_new / total

        # Systematic resampling if particle ESS drops below 50%
        ess_p = 1.0 / float(np.sum(self.weights ** 2))
        if ess_p < 0.5 * self.n_particles:
            self._systematic_resample()

    def assimilate_post_event_shaking(self, realized_max_sa_g: float) -> None:
        """Propagate latent seismic fatigue damage given observed ShakeMap Sa(T1)."""
        if realized_max_sa_g <= 0.02:
            return
        updated = []
        for p in self.particles:
            eta_eff, _, _ = p.effective_params()
            mu_approx = realized_max_sa_g / max(eta_eff, 0.05)
            d_inc = 0.045 * max(mu_approx - 0.9, 0.0) ** 1.25 + float(self.rng.normal(0.0, 0.01))
            d_new = float(np.clip(p.damage + max(d_inc, 0.0), 0.0, 0.95))
            updated.append(replace(p, damage=d_new))
        self.particles = updated

    def _systematic_resample(self) -> None:
        n = self.n_particles
        positions = (self.rng.random() + np.arange(n)) / n
        cdf = np.cumsum(self.weights)
        cdf[-1] = 1.0
        idx = np.searchsorted(cdf, positions)
        self.particles = [
            replace(
                self.particles[int(k)],
                damage=float(np.clip(self.particles[int(k)].damage + self.rng.normal(0.0, 0.008), 0.0, 0.94)),
            )
            for k in idx
        ]
        self.weights = np.full(n, 1.0 / n, dtype=np.float64)


@dataclass
class PortfolioSiteSpec:
    name: str
    lat: float
    lon: float
    importance_weight: float = 1.0
    true_state: AssetCapacityState = AssetCapacityState()
    vs30_mps: float = 760.0
    fragility_curve: LognormalFragilitySpec | None = None


CALIFORNIA_10SITE_PORTFOLIO: tuple[PortfolioSiteSpec, ...] = (
    PortfolioSiteSpec("Ridgecrest_Hwy178_Overpass", 35.6225, -117.6709, 1.25, AssetCapacityState(eta=0.20, alpha_pv=-0.07, damage=0.34)),
    PortfolioSiteSpec("ChinaLake_Critical_Facility", 35.6853, -117.6850, 1.35, AssetCapacityState(eta=0.23, alpha_pv=-0.06, damage=0.22)),
    PortfolioSiteSpec("SanBernardino_I10_Interchange", 34.1083, -117.2898, 1.20, AssetCapacityState(eta=0.22, alpha_pv=-0.05, damage=0.28)),
    PortfolioSiteSpec("LosAngeles_Civic_Hospital", 34.0522, -118.2437, 1.50, AssetCapacityState(eta=0.26, alpha_pv=-0.04, damage=0.16)),
    PortfolioSiteSpec("Pasadena_Arroyo_Bridge", 34.1478, -118.1445, 1.00, AssetCapacityState(eta=0.24, alpha_pv=-0.05, damage=0.19)),
    PortfolioSiteSpec("Bakersfield_Aqueduct_Pump", 35.3733, -119.0187, 1.10, AssetCapacityState(eta=0.25, alpha_pv=-0.04, damage=0.15)),
    PortfolioSiteSpec("Riverside_Substation", 33.9806, -117.3755, 1.00, AssetCapacityState(eta=0.25, alpha_pv=-0.05, damage=0.20)),
    PortfolioSiteSpec("LongBeach_Port_Crane", 33.7701, -118.1937, 1.15, AssetCapacityState(eta=0.27, alpha_pv=-0.03, damage=0.12)),
    PortfolioSiteSpec("PalmSprings_Lifeline_Viaduct", 33.8303, -116.5453, 1.05, AssetCapacityState(eta=0.23, alpha_pv=-0.05, damage=0.24)),
    PortfolioSiteSpec("SantaBarbara_Coastal_Bridge", 34.4208, -119.6982, 0.95, AssetCapacityState(eta=0.28, alpha_pv=-0.03, damage=0.10)),
)


class SeismicAssetPOMDP:
    """Single-asset POMDP environment for validating VoI and CVaR-constrained MPC."""

    def __init__(
        self,
        true_initial_state: AssetCapacityState | None = None,
        belief_seed: int = 0,
        env_seed: int = 100,
        retrofit_lead_steps: int = 0,
    ):
        self.true_state = true_initial_state or AssetCapacityState(eta=0.21, alpha_pv=-0.065, damage=0.32)
        self.belief = ParticleBeliefState(
            n_particles=48,
            eta_init=0.22,
            alpha_pv_init=-0.06,
            damage_mean=0.24,
            damage_std=0.18,
            T1=self.true_state.T1,
            seed=belief_seed,
        )
        self.rng = np.random.default_rng(env_seed)
        self.retrofit_lead_steps = max(0, int(retrofit_lead_steps))
        self.pending_retrofit_steps = 0

    def effective_physical_state_for_step(self, state: AssetCapacityState, action_id: int) -> AssetCapacityState:
        """Return physical state active during the current hazard window (respecting retrofit lead-time)."""
        if self.retrofit_lead_steps > 0 and action_id == ACTION_NAME_TO_ID["seismic_retrofit"] and self.pending_retrofit_steps == 0:
            # Capital retrofit starts mobilization/construction; current step still faces un-upgraded structure
            return apply_physical_action(state, ACTION_NAME_TO_ID["noop"])
        return apply_physical_action(state, action_id)

    def observe_inspection(self, action_id: int) -> float | None:
        spec = ACTIONS[action_id]
        if spec.obs_sigma is None:
            return None
        obs = float(np.clip(self.true_state.damage + self.rng.normal(0.0, spec.obs_sigma), 0.0, 0.98))
        self.belief.assimilate_inspection(obs, spec.obs_sigma)
        return obs

    def step_physical(
        self,
        action_id: int,
        dt_days: float,
        realized_max_sa_g: float = 0.0,
        realized_loss: float = 0.0,
        realized_sa_spectrum: np.ndarray | None = None,
        periods: np.ndarray | None = None,
        realized_edps: dict[str, float] | None = None,
    ) -> dict[str, float]:
        spec = ACTIONS[action_id]
        delayed_retrofit = (
            self.retrofit_lead_steps > 0
            and action_id == ACTION_NAME_TO_ID["seismic_retrofit"]
            and self.pending_retrofit_steps == 0
        )
        if delayed_retrofit:
            # Mobilization step: physical upgrade completes after construction window
            self.true_state = apply_physical_action(self.true_state, ACTION_NAME_TO_ID["noop"])
            self.belief.transition_action_and_aging(ACTION_NAME_TO_ID["noop"], dt_days)
        else:
            self.true_state = apply_physical_action(self.true_state, action_id)
            self.belief.transition_action_and_aging(action_id, dt_days)

        # Compute multi-period intensity when full spectrum is provided
        im_eff = float(realized_max_sa_g)
        if realized_sa_spectrum is not None and realized_sa_spectrum.size > 0:
            s_arr = np.maximum(np.asarray(realized_sa_spectrum, dtype=np.float64), 1e-8)
            if periods is not None:
                p_arr = np.asarray(periods, dtype=np.float64)
                t1, t2, _ = self.true_state.modal_periods()
                sa1 = float(s_arr[int(np.argmin(np.abs(p_arr - t1)))])
                sa2 = float(s_arr[int(np.argmin(np.abs(p_arr - t2)))])
                avg_mask = (p_arr >= 0.2) & (p_arr <= 2.0)
                avg_sa = float(np.exp(np.mean(np.log(s_arr[avg_mask])))) if np.any(avg_mask) else sa1
                im_eff = max(im_eff, 0.55 * sa1 + 0.25 * sa2 + 0.20 * avg_sa)
            else:
                im_eff = max(im_eff, float(np.exp(np.mean(np.log(s_arr)))))

        # Aging + post-shaking hidden damage transition on true asset
        dt_yr = dt_days / 365.25
        d_age = 0.015 * dt_yr
        eta_eff, _, _ = self.true_state.effective_params()
        mu_real = im_eff / max(eta_eff, 0.05) if im_eff > 0.02 else 0.0
        d_eq = 0.045 * max(mu_real - 0.9, 0.0) ** 1.25
        if realized_edps is not None:
            hyst_r = float(realized_edps.get("hysteretic_energy_ratio", 0.0))
            max_idr = float(realized_edps.get("max_idr", 0.0))
            d_eq += 0.015 * min(hyst_r, 8.0) + 1.5 * max(max_idr - 0.015, 0.0)
        if realized_loss >= 0.99:
            new_d = 0.95
        else:
            new_d = float(np.clip(self.true_state.damage + d_age + d_eq, 0.0, 0.95))
        self.true_state = replace(self.true_state, damage=new_d, closed=False)
        self.belief.assimilate_post_event_shaking(im_eff)

        # Advance any in-progress capital retrofit mobilization
        if self.pending_retrofit_steps > 0:
            self.pending_retrofit_steps -= 1
            if self.pending_retrofit_steps == 0:
                self.true_state = apply_physical_action(self.true_state, ACTION_NAME_TO_ID["seismic_retrofit"])
                self.belief.particles = [
                    apply_physical_action(p, ACTION_NAME_TO_ID["seismic_retrofit"]) for p in self.belief.particles
                ]
        elif delayed_retrofit:
            if self.retrofit_lead_steps == 1:
                self.true_state = apply_physical_action(self.true_state, ACTION_NAME_TO_ID["seismic_retrofit"])
                self.belief.particles = [
                    apply_physical_action(p, ACTION_NAME_TO_ID["seismic_retrofit"]) for p in self.belief.particles
                ]
            else:
                self.pending_retrofit_steps = self.retrofit_lead_steps - 1

        return {
            "action_cost": spec.direct_cost,
            "seismic_loss": realized_loss,
            "total_step_cost": spec.direct_cost + realized_loss,
            "true_damage": self.true_state.damage,
            "belief_damage_mean": self.belief.damage_mean_and_std()[0],
            "belief_damage_std": self.belief.damage_mean_and_std()[1],
        }
