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
    obs_mode: str = "none"          # "none" | "damage_censored" | "modal_frequency"


ACTIONS: dict[int, ActionSpec] = {
    0: ActionSpec("noop", direct_cost=0.000, obs_sigma=None, obs_mode="none"),
    1: ActionSpec("inspect_visual", direct_cost=0.004, obs_sigma=0.12, obs_mode="damage_censored"),
    # T1-3: Realistic physics-based modal frequency SHM (2% relative frequency noise, sigma_ln_f = 0.02,
    # corresponding to ~0.11 effective damage uncertainty via f(D) = f_0 * sqrt(1 - 0.35 * D)).
    2: ActionSpec("inspect_shm_ndt", direct_cost=0.012, obs_sigma=0.02, obs_mode="modal_frequency"),
    3: ActionSpec("temporary_closure", direct_cost=0.018, obs_sigma=None, obs_mode="none"),
    4: ActionSpec("minor_repair", direct_cost=0.055, obs_sigma=None, obs_mode="none"),
    5: ActionSpec("seismic_retrofit", direct_cost=0.180, obs_sigma=None, obs_mode="none"),
}

ACTION_NAME_TO_ID = {spec.name: k for k, spec in ACTIONS.items()}


def _std_norm_cdf(x: np.ndarray | float) -> np.ndarray:
    """Exact standard normal CDF Phi(x) via scipy.special.erf."""
    return 0.5 * (1.0 + erf(np.asarray(x, dtype=np.float64) / math.sqrt(2.0)))


def modal_frequency_hz(state: AssetCapacityState) -> float:
    """Fundamental effective modal frequency ``f_1(theta) = 1 / T_{1,eff}(theta)`` (Hz)."""
    _, _, t1_eff = state.effective_params()
    return 1.0 / max(float(t1_eff), 1e-6)


def composite_im_for_state(
    state: AssetCapacityState,
    realized_max_sa_g: float,
    realized_sa_spectrum: np.ndarray | None = None,
    periods: np.ndarray | None = None,
) -> float:
    """Compute state-specific multi-period composite intensity measure using ONLY ``state.modal_periods()``."""
    im_eff = float(realized_max_sa_g)
    if realized_sa_spectrum is not None and realized_sa_spectrum.size > 0:
        s_arr = np.maximum(np.asarray(realized_sa_spectrum, dtype=np.float64), 1e-8)
        if periods is not None:
            p_arr = np.asarray(periods, dtype=np.float64)
            t1, t2, _ = state.modal_periods()
            sa1 = float(s_arr[int(np.argmin(np.abs(p_arr - t1)))])
            sa2 = float(s_arr[int(np.argmin(np.abs(p_arr - t2)))])
            avg_mask = (p_arr >= 0.2) & (p_arr <= 2.0)
            avg_sa = float(np.exp(np.mean(np.log(s_arr[avg_mask])))) if np.any(avg_mask) else sa1
            im_eff = max(im_eff, 0.55 * sa1 + 0.25 * sa2 + 0.20 * avg_sa)
        else:
            im_eff = max(im_eff, float(np.exp(np.mean(np.log(s_arr)))))
    return im_eff


def calibrated_park_ang_im_proxy(im_eff: float, eta_eff: float) -> tuple[float, float]:
    """Calibrated Hill-law IM-to-Park-Ang damage increment ``(mean, std)`` matched to audited 3-story MDOF truth (T1-3)."""
    if im_eff <= 0.02:
        return 0.0, 0.0
    mu = max(im_eff / max(eta_eff, 0.05), 0.0)
    # Fitted to audited BSSA14 + exact-Sa(T1) + plastic-only-E_H mdof_3story_response Park-Ang increments
    a_sat = 0.4272
    m0 = 3.1668
    k_pow = 4.9405
    mk = mu ** k_pow
    d_mean = float(a_sat * mk / (mk + m0 ** k_pow))
    d_std = float(min(0.120, 0.006 + 0.55 * d_mean))
    return d_mean, d_std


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
        return replace(base, damage=max(0.0, 0.25 * base.damage))
    if spec.name == "seismic_retrofit":
        # Upgrades base-shear strength and removes negative post-yield softening!
        return replace(
            base,
            eta=max(base.eta, 0.38),
            alpha_pv=max(base.alpha_pv, 0.02),
            damage=0.02,
        )
    raise ValueError(f"Unknown action_id={action_id}")


# Parameter box bounds for Liu-West logit transformation (eta, alpha_pv, damage).
# Slight open padding on damage (-0.002, 0.952) lets particles reach exact [0.0, 0.95] bounds cleanly.
_LW_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.10, 0.55),     # eta
    (-0.14, 0.08),    # alpha_pv
    (-0.002, 0.952),  # damage
)


def _to_logit_space(theta: np.ndarray) -> np.ndarray:
    """Map bounded (N, 3) parameters (eta, alpha_pv, damage) to unbounded logit coordinates."""
    out = np.empty_like(theta, dtype=np.float64)
    eps = 1e-4
    for j, (lo, hi) in enumerate(_LW_BOUNDS):
        u = np.clip((theta[:, j] - lo) / (hi - lo), eps, 1.0 - eps)
        out[:, j] = np.log(u / (1.0 - u))
    return out


def _from_logit_space(phi: np.ndarray) -> np.ndarray:
    """Inverse map from unbounded logit coordinates to bounded (eta, alpha_pv, damage)."""
    out = np.empty_like(phi, dtype=np.float64)
    for j, (lo, hi) in enumerate(_LW_BOUNDS):
        z = np.clip(phi[:, j], -20.0, 20.0)
        u = 1.0 / (1.0 + np.exp(-z))
        out[:, j] = lo + (hi - lo) * u
    out[:, 0] = np.clip(out[:, 0], 0.12, 0.50)
    out[:, 1] = np.clip(out[:, 1], -0.12, 0.05)
    out[:, 2] = np.clip(out[:, 2], 0.0, 0.95)
    return out


class ParticleBeliefState:
    """Bayes-consistent particle filter representing belief ``b_t = p(theta_a | history)`` (T1-3).

    Uses keyed deterministic RNG streams (G28 CRN invariance), exact Tobit censored likelihoods
    for visual inspections, physics-based modal-frequency likelihoods for SHM, per-particle
    post-event shaking propagation (zero true-state leak), and Liu-West (2001) kernel shrinkage
    over all 3 latent parameters ``(eta, alpha_pv, damage)``.
    """

    def __init__(
        self,
        n_particles: int = 48,
        eta_init: float = 0.22,
        alpha_pv_init: float = -0.06,
        damage_mean: float = 0.25,
        damage_std: float = 0.16,
        T1: float = 0.60,
        seed: int = 0,
        liu_west_delta: float = 0.96,
    ):
        self.n_particles = int(n_particles)
        self._seed = int(seed)
        self._copy_counter = 0
        self.liu_west_delta = float(np.clip(liu_west_delta, 0.85, 0.995))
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

    def copy(self, stream_key: tuple[int, ...] | int | None = None) -> "ParticleBeliefState":
        """Keyed CRN-safe copy (A31 + T1-3): never advances ``self.rng``.

        When ``stream_key`` is supplied, also does not mutate ``self._copy_counter``, so
        counterfactual branches and VoI quadrature nodes are bit-identical under permutation,
        extra ``copy()`` calls, and zero-weight node skips (Gate G28).
        """
        clone = ParticleBeliefState.__new__(ParticleBeliefState)
        clone.n_particles = self.n_particles
        clone._seed = self._seed
        clone._copy_counter = 0
        clone.liu_west_delta = self.liu_west_delta
        if stream_key is not None:
            key_seq = (int(stream_key),) if isinstance(stream_key, (int, np.integer)) else tuple(int(k) for k in stream_key)
            # Fold any negative ints safely into unsigned SeedSequence entropy words
            key_words = [k & 0x7FFFFFFF for k in key_seq]
            clone.rng = np.random.default_rng(np.random.SeedSequence([self._seed, 9973, 1, *key_words]))
        else:
            self._copy_counter += 1
            clone.rng = np.random.default_rng(np.random.SeedSequence([self._seed, 9973, 0, self._copy_counter]))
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

    def unique_parameter_fraction(self) -> float:
        """Fraction of unique ``(eta, alpha_pv)`` particle pairs (G29 degeneracy diagnostic)."""
        pairs = {(round(p.eta, 6), round(p.alpha_pv, 6)) for p in self.particles}
        return float(len(pairs) / max(self.n_particles, 1))

    def damage_credible_interval(self, level: float = 0.90) -> tuple[float, float]:
        """Weighted equal-tailed credible interval ``[q_lo, q_hi]`` for latent damage D."""
        w = self.weights / max(float(self.weights.sum()), 1e-30)
        d = np.array([p.damage for p in self.particles], dtype=np.float64)
        order = np.argsort(d)
        d_s = d[order]
        cdf = np.cumsum(w[order])
        cdf[-1] = 1.0
        a = 0.5 * (1.0 - level)
        q_lo = float(np.interp(a, cdf, d_s))
        q_hi = float(np.interp(1.0 - a, cdf, d_s))
        return q_lo, q_hi

    def transition_action_and_aging(self, action_id: int, dt_days: float, aging_rate_yr: float = 0.015) -> None:
        dt_yr = dt_days / 365.25
        drift = aging_rate_yr * dt_yr
        noise_sd = 0.015 * math.sqrt(max(dt_yr, 1e-4))
        new_particles = []
        for p in self.particles:
            p_act = apply_physical_action(p, action_id)
            d_new = float(np.clip(p_act.damage + drift + self.rng.normal(0.0, noise_sd), 0.0, 0.95))
            new_particles.append(replace(p_act, damage=d_new))
        self.particles = new_particles

    def _apply_log_likelihood(self, log_lik: np.ndarray, resample: bool = True) -> None:
        """Exact Bayes weight update with optional Liu-West resampling when ESS < 0.5 * N."""
        ll = np.asarray(log_lik, dtype=np.float64)
        ll_shift = ll - float(np.max(ll))
        w_new = self.weights * np.exp(ll_shift)
        total = float(w_new.sum())
        if total <= 1e-300 or not math.isfinite(total):
            self.weights = np.full(self.n_particles, 1.0 / self.n_particles, dtype=np.float64)
        else:
            self.weights = w_new / total

        if resample:
            ess_p = 1.0 / float(np.sum(self.weights ** 2))
            if ess_p < 0.5 * self.n_particles:
                self._liu_west_resample()

    def assimilate_inspection(
        self,
        obs_damage: float,
        obs_sigma: float,
        resample: bool = True,
        lo: float = 0.0,
        hi: float = 0.98,
    ) -> None:
        """Exact Tobit-censored Bayesian likelihood update on ``[lo, hi]`` for visual damage inspection (T1-3)."""
        d = np.array([p.damage for p in self.particles], dtype=np.float64)
        sig = max(float(obs_sigma), 1e-4)
        if obs_damage <= lo + 1e-12:
            # Left-censored atom: P(D + eps <= lo | D) = Phi((lo - D) / sigma)
            probs = np.maximum(_std_norm_cdf((lo - d) / sig), 1e-300)
            log_lik = np.log(probs)
        elif obs_damage >= hi - 1e-12:
            # Right-censored atom: P(D + eps >= hi | D) = Phi((D - hi) / sigma)
            probs = np.maximum(_std_norm_cdf((d - hi) / sig), 1e-300)
            log_lik = np.log(probs)
        else:
            log_lik = -0.5 * ((obs_damage - d) / sig) ** 2
        self._apply_log_likelihood(log_lik, resample=resample)

    def assimilate_modal_frequency(
        self,
        obs_freq_hz: float,
        rel_sigma: float = 0.02,
        resample: bool = True,
    ) -> None:
        """Physics-based modal-frequency SHM Bayesian update ``ln f_obs ~ N(ln f_1(theta_i), rel_sigma^2)`` (T1-3)."""
        f_pred = np.array([modal_frequency_hz(p) for p in self.particles], dtype=np.float64)
        sig = max(float(rel_sigma), 1e-4)
        y_obs = math.log(max(float(obs_freq_hz), 1e-6))
        y_pred = np.log(np.maximum(f_pred, 1e-6))
        log_lik = -0.5 * ((y_obs - y_pred) / sig) ** 2
        self._apply_log_likelihood(log_lik, resample=resample)

    def assimilate_post_event_shaking(
        self,
        realized_max_sa_g: float,
        realized_sa_spectrum: np.ndarray | None = None,
        periods: np.ndarray | None = None,
    ) -> None:
        """Propagate latent seismic damage using each particle's OWN modal periods (zero true-state leak, T1-3)."""
        updated = []
        for p in self.particles:
            im_eff_i = composite_im_for_state(p, realized_max_sa_g, realized_sa_spectrum, periods)
            if im_eff_i <= 0.02:
                updated.append(p)
                continue
            eta_eff, _, _ = p.effective_params()
            d_mean, d_sd = calibrated_park_ang_im_proxy(im_eff_i, eta_eff)
            d_inc = d_mean + float(self.rng.normal(0.0, d_sd))
            d_new = float(np.clip(p.damage + max(d_inc, 0.0), 0.0, 0.95))
            updated.append(replace(p, damage=d_new))
        self.particles = updated

    def _liu_west_resample(self) -> None:
        """Liu-West (2001) kernel shrinkage resampling over ``(eta, alpha_pv, damage)`` in logit space (T1-3).

        Exactly preserves weighted mean and covariance in transformed coordinates without
        artificially inflating variance, preventing ``(eta, alpha_pv)`` particle degeneracy.
        """
        n = self.n_particles
        w = self.weights / max(float(self.weights.sum()), 1e-30)
        theta = np.array([[p.eta, p.alpha_pv, p.damage] for p in self.particles], dtype=np.float64)
        phi = _to_logit_space(theta)  # (N, 3)

        mu_phi = np.sum(w[:, None] * phi, axis=0)
        diff = phi - mu_phi[None, :]
        cov_phi = (diff * w[:, None]).T @ diff
        cov_phi = 0.5 * (cov_phi + cov_phi.T)

        delta = self.liu_west_delta
        a_lw = (3.0 * delta - 1.0) / (2.0 * delta)
        h_lw = math.sqrt(max(1.0 - a_lw * a_lw, 0.0))

        # Symmetric square root of cov_phi (zero variance axes stay zero!)
        eigvals, eigvecs = np.linalg.eigh(cov_phi)
        eigvals = np.maximum(eigvals, 0.0)
        chol_like = eigvecs @ np.diag(np.sqrt(eigvals))

        # Systematic resampling indices
        positions = (self.rng.random() + np.arange(n)) / n
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        idx = np.searchsorted(cdf, positions)

        # Shrink resampled centers toward weighted mean & add variance-preserving Gaussian kernel
        m_phi = a_lw * phi[idx] + (1.0 - a_lw) * mu_phi[None, :]
        noise = self.rng.standard_normal((n, 3)) @ chol_like.T
        phi_new = m_phi + h_lw * noise
        theta_new = _from_logit_space(phi_new)

        self.particles = [
            replace(
                self.particles[int(idx[j])],
                eta=float(theta_new[j, 0]),
                alpha_pv=float(theta_new[j, 1]),
                damage=float(theta_new[j, 2]),
            )
            for j in range(n)
        ]
        self.weights = np.full(n, 1.0 / n, dtype=np.float64)

    # Alias for backward compatibility
    _systematic_resample = _liu_west_resample


@dataclass
class PortfolioSiteSpec:
    name: str
    lat: float
    lon: float
    importance_weight: float = 1.0
    true_state: AssetCapacityState = AssetCapacityState()
    vs30_mps: float = 760.0
    fragility_curve: LognormalFragilitySpec | None = None
    n_stories: int = 3
    n_bays: int = 2
    span_m: float = 6.0
    frame_graph: object | None = None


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

    def observe_inspection(self, action_id: int) -> float | None:
        spec = ACTIONS[action_id]
        if spec.obs_sigma is None or spec.obs_mode == "none":
            return None
        if spec.obs_mode == "modal_frequency":
            f_true = modal_frequency_hz(self.true_state)
            f_obs = float(f_true * math.exp(float(self.rng.normal(0.0, spec.obs_sigma))))
            self.belief.assimilate_modal_frequency(f_obs, spec.obs_sigma, resample=True)
            return f_obs
        obs = float(np.clip(self.true_state.damage + self.rng.normal(0.0, spec.obs_sigma), 0.0, 0.98))
        self.belief.assimilate_inspection(obs, spec.obs_sigma, resample=True)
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
        # Apply action to true hidden state & belief
        self.true_state = apply_physical_action(self.true_state, action_id)
        self.belief.transition_action_and_aging(action_id, dt_days)

        # Aging + post-shaking hidden damage transition on true asset (A35: single Park-Ang path, no double counting!)
        dt_yr = dt_days / 365.25
        d_age = 0.015 * dt_yr
        eta_eff, _, _ = self.true_state.effective_params()
        if realized_edps is not None:
            # Single Park-Ang damage increment driven purely by structural EDPs (IDR + hysteretic energy)
            hyst_r = float(realized_edps.get("hysteretic_energy_ratio", 0.0))
            max_idr = float(realized_edps.get("max_idr", 0.0))
            if not math.isfinite(hyst_r):
                hyst_r = 0.0
            if not math.isfinite(max_idr):
                max_idr = 0.0
            # Park-Ang (1985): D_inc = max_idr / idr_u + beta_pa * E_H / (F_y u_y mu_u), calibrated to [0, 0.95]
            idr_u = 0.06
            beta_pa = 0.15
            d_eq = 0.35 * max(max_idr / idr_u - 0.08, 0.0) + beta_pa * 0.12 * min(max(hyst_r, 0.0), 10.0)
        else:
            # Calibrated IM-proxy fallback evaluated strictly on true_state (never leaked to belief!)
            im_eff_true = composite_im_for_state(
                self.true_state, realized_max_sa_g, realized_sa_spectrum, periods
            )
            d_eq, _ = calibrated_park_ang_im_proxy(im_eff_true, eta_eff)
        if realized_loss >= 0.99:
            new_d = 0.95
        else:
            new_d = float(np.clip(self.true_state.damage + d_age + d_eq, 0.0, 0.95))
        self.true_state = replace(self.true_state, damage=new_d)
        # T1-3 (Zero true-state leak!): feed ONLY public exogenous ShakeMap spectrum to belief;
        # each particle computes its own composite IM at its own effective modal periods!
        self.belief.assimilate_post_event_shaking(
            realized_max_sa_g, realized_sa_spectrum=realized_sa_spectrum, periods=periods
        )

        return {
            "action_cost": spec.direct_cost,
            "seismic_loss": realized_loss,
            "total_step_cost": spec.direct_cost + realized_loss,
            "true_damage": self.true_state.damage,
            "belief_damage_mean": self.belief.damage_mean_and_std()[0],
            "belief_damage_std": self.belief.damage_mean_and_std()[1],
        }
