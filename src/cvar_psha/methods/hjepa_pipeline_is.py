"""Phase 3: 4-Level Epistemic H-JEPA Active Tail-Sampling & SeisGNO-Guided MFIS (L0->L4).

Implements the unified inner-loop scientific agent across all four modelling levels:
  - **Level 0 (Epistemic Manager ``jepa_coarse``)**: Cornuet Deterministic-Mixture AMIS
    proposal over epistemic GMM log-median uncertainty ``theta_ep ~ N(0, sigma_ep^2)``
    with rolling multi-batch replay ($n >= 16$, D8 fix).
  - **Level 1 (Rupture Scenario Coordinator)**: Tilts magnitude slope ``beta_q`` and
    fault-component spatial weights toward the target site using L0's certified
    ``AnisotropicPointProcessHead`` (with deterministic Gauss-Legendre quadrature A6.1-A6.3
    and exact historical ``bg_cell_probs`` background cancellation, F1/D4 fix).
  - **Level 2 (3D Finite-Fault Collapse-Contour + Residual Worker ``jepa_fine`` + ``Agentic-JEPA``)**:
    Combines physics-informed minimum-norm collapse-contour base shifts ``delta_base``
    over 3D finite-fault ``(R_JB, R_rup, R_x, Z_TOR)`` spectra with an unpenalized-intercept
    ridge readout (A28), Girsanov-tilted duration latent ``z_dur``, and batch-gain
    action-conditioned ``ActionConditionedLightweightJEPA`` trained in consistent gain
    coordinates over a rolling replay buffer (D7/D8 fix).
  - **Level 3 (Active Multi-Fidelity Gatekeeper — Standard LF / PI-JEPA or SeisGNO Tier-A+B+C)**:
    Queries ``f=0`` or ``SeisGNO f=3`` on every candidate and actively triggers high-fidelity
    nonlinear frame/MDOF NLTHA (``f=2``) via Tier-A (``p=1`` deterministic fallback),
    Tier-B (``pi_i > 0`` randomized unbiasing with ``max_hh_leverage = 4.0``, A24/G26),
    and Tier-C (additive loss-space conformal envelope ``[CVaR^-, CVaR^+]``, F10 fix).
  - **Post-hoc Exact Joint 4-Level 16-D Cornuet DM-AMIS (A27 + F13 fix)**: Recomputes exact
    pooled weights ``w_i = T / sum_{t=1}^T (q_t(omega_i) / p(omega_i))`` across the full
    16-D ``(eps, z_gm[14], z_dur)`` finite-fault + gain-scaled proposal snapshots plus
    the analytic upper bound ``W_max`` certificate (Gate G11').
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy import stats

from cvar_psha.core.scoring import (
    ElicitableRiskEstimate,
    estimate_elicitable_tail_risk,
    estimate_mfis_tail_risk,
    weighted_quantile,
)
from cvar_psha.eq_jepa.l2_generator import (
    LatentL2Generator,
    ergodic_crustal_gmm,
    finite_fault_distances,
    hypocentral_distance_km,
)
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.jepa import (
    ActionConditionedLightweightJEPA,
    LightweightJEPA,
    build_target_features,
)


@dataclass
class EpistemicHJEPAConfig:
    alpha: float = 0.99
    sigma_epistemic: float = 0.18     # Epistemic GMM median std (ln units)
    min_engineering_mag: float = 5.0  # Standard PSHA minimum damaging magnitude
    local_radius_km: float = 120.0    # Near-regional PSHA integration radius around asset
    batch_size: int = 150
    n_warmup_lf_batches: int = 0      # Keep HF-anchored AMIS online from batch 0
    n_batches: int = 5
    defensive_eps: float = 0.16
    max_eps_tilt: float = 1.45
    max_zgm_tilt: float = 0.32
    max_zdur_tilt: float = 0.45
    hf_prob_floor: float = 0.03
    hf_prob_max: float = 0.56
    max_hh_leverage: float = 4.0      # A24 explicit Hansen-Hurwitz leverage bound on positive excess
    low_fidelity_level: int = 0       # 0 = BandFactored+AdditiveElastic/PI-JEPA, 3 = SeisGNO
    high_fidelity_level: int = 2      # 2 = Rayleigh MDOF / Frame NLTHA
    use_dm_amis: bool = True          # A27 exact joint 4-level 16-D Cornuet DM-AMIS weights
    site_lat: float = 34.0522
    site_lon: float = -118.2437
    apply_psis: bool = False
    weight_aware_hf_gate: bool = False
    crossfit_cv_beta: bool = False
    k_tilt: int = 2
    ridge_zgm: float = 1.25
    fault_focus: float = 0.85
    fault_focus_scale: float = 0.34
    use_finite_fault: bool = False
    use_action_conditioned_jepa: bool = False
    seed: int = 0


CANONICAL_PARETO_L4_KWARGS: dict[str, float | int | bool] = {
    "defensive_eps": 0.16,
    "max_eps_tilt": 1.45,
    "max_zgm_tilt": 0.26,
    "max_zdur_tilt": 0.45,
    "weight_aware_hf_gate": True,
    "crossfit_cv_beta": True,
    "k_tilt": 2,
    "ridge_zgm": 1.80,
    "hf_prob_floor": 0.025,
    "hf_prob_max": 0.48,
    "fault_focus": 0.88,
    "fault_focus_scale": 0.33,
    "apply_psis": False,
}


def _evaluate_scenario_spectra(
    l2_gen: LatentL2Generator,
    scen: dict[str, np.ndarray],
    cfg: EpistemicHJEPAConfig,
    eps: np.ndarray,
    z_gm: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute point-source or 3D finite-fault distances and conditional spectra."""
    if cfg.use_finite_fault:
        ff = finite_fault_distances(
            cfg.site_lat,
            cfg.site_lon,
            scen["lat"],
            scen["lon"],
            scen["depth_km"],
            scen["mag"],
            strike_rad=scen.get("strike_rad", 0.0),
            u_nuc=-1.0,
            rng=rng,
            strike_jitter_deg=8.0,
        )
        spec = l2_gen.generate_spectra(
            scen["mag"],
            ff["r_hyp_km"],
            eps,
            z_gm,
            epistemic_ln_scale=0.0,
            r_jb_km=ff["r_jb_km"],
            r_rup_km=ff["r_rup_km"],
            r_x_km=ff["r_x_km"],
            z_tor_km=ff["z_tor_km"],
        )
        return ff["r_rup_km"], spec
    _, r_hyp = hypocentral_distance_km(cfg.site_lat, cfg.site_lon, scen["lat"], scen["lon"], scen["depth_km"])
    spec = l2_gen.generate_spectra(scen["mag"], r_hyp, eps, z_gm, epistemic_ln_scale=0.0)
    return r_hyp, spec


def _weighted_ridge_matrix(
    X: np.ndarray,
    Y: np.ndarray,
    w: np.ndarray,
    ridge: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``Y ~ X @ W + b`` with nonnegative weights ``w`` and UNPENALIZED intercept (A28)."""
    n, d = X.shape
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return np.zeros((d, Y.shape[1])), np.zeros(Y.shape[1])
    wn = w / w_sum
    x_mean = np.sum(wn[:, None] * X, axis=0, keepdims=True)
    y_mean = np.sum(wn[:, None] * Y, axis=0)
    Xc = X - x_mean
    Yc = Y - y_mean[None, :]
    A = Xc.T @ (wn[:, None] * Xc) + ridge * np.eye(d)
    B = Xc.T @ (wn[:, None] * Yc)
    W = np.linalg.solve(A, B)
    b = y_mean - (x_mean[0] @ W)
    return W, b


def compute_clipped_normal_log_density(
    x: np.ndarray | float,
    loc: np.ndarray | float,
    scale: np.ndarray | float,
    lo: np.ndarray | float = -np.inf,
    hi: np.ndarray | float = np.inf,
    *,
    is_clipped: np.ndarray | bool | None = None,
    mode: str = "truncated",
) -> np.ndarray | float:
    """Exact log-density (or Radon-Nikodym effective log-q) for bounded/clipped normal draws.

    Parameters
    ----------
    mode:
        - ``"truncated"`` (default): exact truncated-normal log-PDF on ``[lo, hi]`` using
          ``scipy.stats.truncnorm.logpdf`` (returns ``-np.inf`` outside ``[lo, hi]``).
        - ``"clipped"``: for hard-clipped draws ``clip(x_raw, lo, hi)``, returns
          ``stats.norm.logpdf(x, loc, scale)`` on strictly interior draws and ``+np.inf``
          on boundary-clipped draws so ``p(x) / exp(log_q) == 0.0``.
    """
    scalar = (
        np.ndim(x) == 0
        and np.ndim(loc) == 0
        and np.ndim(scale) == 0
        and np.ndim(lo) == 0
        and np.ndim(hi) == 0
    )
    x_arr = np.asarray(x, dtype=np.float64)
    loc_arr = np.asarray(loc, dtype=np.float64)
    scale_arr = np.maximum(np.asarray(scale, dtype=np.float64), 1e-12)
    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)

    if mode == "truncated":
        a = (lo_arr - loc_arr) / scale_arr
        b = (hi_arr - loc_arr) / scale_arr
        out = np.asarray(stats.truncnorm.logpdf(x_arr, a, b, loc=loc_arr, scale=scale_arr), dtype=np.float64)
    elif mode == "clipped":
        if is_clipped is None:
            clipped_mask = (
                (np.isfinite(lo_arr) & (x_arr <= lo_arr))
                | (np.isfinite(hi_arr) & (x_arr >= hi_arr))
            )
        else:
            clipped_mask = np.asarray(is_clipped, dtype=bool)
        log_norm = np.asarray(stats.norm.logpdf(x_arr, loc=loc_arr, scale=scale_arr), dtype=np.float64)
        out = np.where(clipped_mask, np.inf, log_norm)
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'truncated' or 'clipped'")

    return float(out) if scalar else out


def query_probability(
    y_lf: np.ndarray,
    p_coll_lf: np.ndarray,
    v_running: float,
    hf_prob_floor: float = 0.04,
    hf_prob_max: float = 0.65,
    max_hh_leverage: float = 4.0,
    weights: np.ndarray | None = None,
    seisgno_fallback: np.ndarray | None = None,
    seisgno_q_bound: np.ndarray | None = None,
    weight_aware_hf_gate: bool = False,
    hf_gate_gain: float = 1.0,
    deep_coll_damp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Factored Tier-A + Tier-B unbiased MFIS acquisition probability ``p_hf`` (A24, G26).

    Returns ``(p_hf, tier_a_mask)`` where:
      - On ``tier_a_mask`` (deterministic SeisGNO fallback ``Q_hat(eta) > e_tol``): ``p_hf == 1.0``
        (exact FEM evaluation with zero Hansen-Hurwitz variance).
      - On ``~tier_a_mask``: strictly positive ``pi_i in [p_min_lev, p_upper]`` combining
        tail proximity, collapse-boundary uncertainty, optional Neyman error-bound scaling
        ``w_i * Q_hat(eta_i)``, weight-aware tail boost, and the A24 leverage guard.
    """
    yl = np.asarray(y_lf, dtype=np.float64)
    pc = np.asarray(p_coll_lf, dtype=np.float64)
    n = yl.size

    tail_prox = 1.0 / (1.0 + np.exp(-12.0 * (yl - 0.88 * v_running)))
    unc_band = 2.8 * pc * (1.0 - pc)
    score = np.maximum(tail_prox, unc_band)
    if deep_coll_damp is not None:
        score = score * np.asarray(deep_coll_damp, dtype=np.float64)

    if seisgno_q_bound is not None:
        qb = np.clip(np.asarray(seisgno_q_bound, dtype=np.float64), 0.0, 1.0)
        if weights is not None:
            w_norm = np.asarray(weights, dtype=np.float64)
            w_norm = w_norm / max(float(np.mean(w_norm)), 1e-12)
            neyman = np.tanh(1.5 * w_norm * qb / max(float(np.median(qb)) + 0.04, 0.04))
        else:
            neyman = np.tanh(3.0 * qb)
        score = np.maximum(score, neyman)

    if weight_aware_hf_gate and weights is not None:
        iw_arr = np.asarray(weights, dtype=np.float64)
        tail_w_mean = float(np.sum(score * iw_arr)) / max(float(np.sum(score)), 1e-12)
        w_rel_tail = iw_arr / max(tail_w_mean, 1e-12)
        w_factor = np.where(score > 0.08, np.clip(np.sqrt(w_rel_tail), 0.65, 1.85), 0.30)
        p_upper = min(0.92, hf_prob_max * 1.25)
        pi = np.clip(
            hf_prob_floor + hf_gate_gain * (hf_prob_max - hf_prob_floor) * score * w_factor,
            hf_prob_floor,
            p_upper,
        )
    else:
        p_upper = hf_prob_max
        pi = np.clip(
            hf_prob_floor + hf_gate_gain * (hf_prob_max - hf_prob_floor) * score,
            hf_prob_floor,
            hf_prob_max,
        )

    # A24 explicit leverage floor on draws with positive excess above running VaR
    ex_lf = np.maximum(yl - v_running, 0.0)
    if max_hh_leverage > 0.0:
        v_ref = max(v_running, 0.08)
        p_lev = np.where(
            ex_lf > 0.0,
            np.clip(ex_lf / (max_hh_leverage * v_ref), hf_prob_floor, min(1.0, max(p_upper, hf_prob_max))),
            hf_prob_floor,
        )
        pi = np.maximum(pi, p_lev)

    tier_a = np.zeros(n, dtype=bool) if seisgno_fallback is None else np.asarray(seisgno_fallback, dtype=bool)
    p_hf = np.where(tier_a, 1.0, pi)
    return p_hf, tier_a


def compute_analytic_w_max(
    defensive_eps: float,
    beta_p: float,
    beta_q_list: list[float],
    m_lower: float,
    mmax: float,
    comp_defensive_frac: float = 0.25,
    min_loc_ratio: float = 1.0,
) -> float:
    """Exact analytic upper bound ``W_max`` on 16-D Cornuet DM-AMIS weights (Gate G11').

    Each factor of ``q_t(omega) / p(omega)`` is strictly bounded below:
      - epistemic ``theta_ep``: ``>= defensive_eps``
      - fault component ``c``: ``>= comp_defensive_frac`` (0.25)
      - within-component fault focus ``(z1, z2)``: ``>= min_loc_ratio`` (1.0 when ``fault_focus == 0``)
      - joint 16-D ``(eps, z_gm, z_dur)``: ``>= defensive_eps``
      - magnitude ``M``: ``>= min_t (beta_q_t * norm_p) / (beta_p * norm_q_t)``
    """
    dm = max(mmax - m_lower, 1e-6)
    norm_p = max(1.0 - math.exp(-beta_p * dm), 1e-12)
    min_mag_ratio = 1.0
    for bq in beta_q_list:
        norm_q = max(1.0 - math.exp(-bq * dm), 1e-12)
        if bq <= beta_p:
            r_min = (bq * norm_p) / (beta_p * norm_q)
        else:
            r_min = ((bq * norm_p) / (beta_p * norm_q)) * math.exp((beta_p - bq) * dm)
        min_mag_ratio = min(min_mag_ratio, r_min)
    loc_floor = max(min(float(min_loc_ratio), 1.0), 1e-6)
    rho_min = max(defensive_eps * comp_defensive_frac * loc_floor * defensive_eps * min_mag_ratio, 1e-12)
    return float(1.0 / rho_min)


def run_crude_mc_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
    n_samples: int | None = None,
    frame_graph=None,
) -> dict:
    """Baseline 1: Crude Monte Carlo (prior proposal ``q = p``, HF solver on all draws)."""
    rng = np.random.default_rng(cfg.seed)
    N = (cfg.batch_size * cfg.n_batches) if n_samples is None else int(n_samples)
    k_gm = l2_gen.cfg.k_gm

    theta_ep = rng.normal(0.0, cfg.sigma_epistemic, size=N)
    scen = pp_head.sample_scenarios(
        pp_params,
        batch_idx=0,
        n_draws=N,
        rng=rng,
        mag_tilt=0.0,
        min_engineering_mag=cfg.min_engineering_mag,
        site_lat=cfg.site_lat,
        site_lon=cfg.site_lon,
        local_radius_km=cfg.local_radius_km,
        spatial_temp=0.0,
    )
    eps = rng.standard_normal(N)
    z_gm = rng.standard_normal((N, k_gm))
    z_dur = rng.standard_normal(N)

    r_hyp, spec = _evaluate_scenario_spectra(l2_gen, scen, cfg, eps, z_gm, rng)
    sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]

    res_hf = l3_eval.evaluate(
        sa_g,
        theta_a,
        fidelity=cfg.high_fidelity_level,
        l2_gen=l2_gen,
        z_gm=z_gm,
        mag=scen["mag"],
        r_hyp_km=r_hyp,
        z_dur=z_dur,
        frame_graph=frame_graph,
    )
    cost = N * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]

    report = estimate_elicitable_tail_risk(
        res_hf["loss"],
        weights=np.ones(N, dtype=np.float64),
        collapsed=res_hf["collapsed"],
        alpha=cfg.alpha,
        apply_psis=False,
        compute_cost_units=cost,
        seed=cfg.seed + 100,
        analytic_w_max=1.0,
    )
    return {"name": "Crude MC (HF only)", "report": report, "hf_calls": N, "total_draws": N}


def run_disagg_is_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
    n_samples: int | None = None,
    frame_graph=None,
) -> dict:
    """Baseline 2: Scalar-(M, eps) PSHA Disaggregation IS (untilted z_gm, HF on all draws)."""
    rng = np.random.default_rng(cfg.seed + 17)
    N = (cfg.batch_size * cfg.n_batches) if n_samples is None else int(n_samples)
    k_gm = l2_gen.cfg.k_gm

    theta_ep = rng.normal(0.0, cfg.sigma_epistemic, size=N)
    scen = pp_head.sample_scenarios(
        pp_params,
        batch_idx=0,
        n_draws=N,
        rng=rng,
        mag_tilt=0.75,
        min_engineering_mag=cfg.min_engineering_mag,
        site_lat=cfg.site_lat,
        site_lon=cfg.site_lon,
        local_radius_km=cfg.local_radius_km,
        spatial_temp=0.65,
        include_finite_fault_buffer=False,
    )
    is_prior = rng.random(N) < cfg.defensive_eps
    delta_eps = np.where(is_prior, 0.0, 1.15)
    eps = rng.standard_normal(N) + delta_eps
    log_p = -0.5 * eps ** 2
    log_q_shift = -0.5 * (eps - 1.15) ** 2
    q_over_p = (1.0 - cfg.defensive_eps) * np.exp(log_q_shift - log_p) + cfg.defensive_eps
    iw_eps = 1.0 / np.maximum(q_over_p, 1e-30)

    z_gm = rng.standard_normal((N, k_gm))
    z_dur = rng.standard_normal(N)
    iw_total = scen["iw_scenario"] * iw_eps

    r_hyp, spec = _evaluate_scenario_spectra(l2_gen, scen, cfg, eps, z_gm, rng)
    sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]
    res_hf = l3_eval.evaluate(
        sa_g,
        theta_a,
        fidelity=cfg.high_fidelity_level,
        l2_gen=l2_gen,
        z_gm=z_gm,
        mag=scen["mag"],
        r_hyp_km=r_hyp,
        z_dur=z_dur,
        frame_graph=frame_graph,
    )
    cost = N * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]

    report = estimate_elicitable_tail_risk(
        res_hf["loss"],
        weights=iw_total,
        collapsed=res_hf["collapsed"],
        alpha=cfg.alpha,
        apply_psis=cfg.apply_psis,
        compute_cost_units=cost,
        seed=cfg.seed + 200,
    )
    return {
        "name": "Scalar Disagg IS (HF only)",
        "report": report,
        "hf_calls": N,
        "total_draws": N,
        "losses": res_hf["loss"],
        "weights": iw_total,
    }


def run_hjepa_mfis_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
    frame_graph=None,
) -> dict:
    """4-Level Hierarchical Epistemic JEPA + SeisGNO/PI-JEPA Multi-Fidelity IS Agent (Phase 3)."""
    rng = np.random.default_rng(cfg.seed + 33)
    k_gm = l2_gen.cfg.k_gm
    k_tilt = min(max(int(cfg.k_tilt), 1), k_gm)
    m = cfg.batch_size
    lf_level = int(cfg.low_fidelity_level)
    use_seisgno = lf_level == 3

    eta_eff, _, t1_eff = theta_a.effective_params()
    t2_eff = theta_a.modal_periods()[1]
    j_t1 = int(np.argmin(np.abs(l2_gen.periods - t1_eff)))
    j_t2 = int(np.argmin(np.abs(l2_gen.periods - t2_eff)))
    rho_t1 = float(l2_gen.rho_avgsa[j_t1])
    cond_f1 = math.sqrt(max(1.0 - rho_t1 ** 2, 1e-6))
    u_dir = (0.72 * l2_gen.shape_basis[j_t1, :k_tilt] + 0.28 * l2_gen.shape_basis[j_t2, :k_tilt]).astype(np.float64)

    # Level 0 Coarse Epistemic JEPA (with D8 rolling replay buffer) + Level 2 Fine Collapse-Contour JEPA
    jepa_coarse = LightweightJEPA(
        theta_dim=2, feat_dim=3, embed_dim=3, seed=cfg.seed + 1, lr=0.05, use_replay=True, replay_capacity=64
    )
    jepa_fine = LightweightJEPA(theta_dim=4 + 3, feat_dim=3, embed_dim=6, seed=cfg.seed + 2, lr=0.05)
    agentic_jepa = (
        ActionConditionedLightweightJEPA(
            theta_dim=4 + 3,
            action_dim=3,
            feat_dim=3,
            embed_dim=6,
            seed=cfg.seed + 5,
            lr=0.045,
            use_replay=True,
            replay_capacity=96,
        )
        if cfg.use_action_conditioned_jepa
        else None
    )
    cand_action_grid = np.array(
        [
            [1.00, 1.00, 1.00],
            [0.94, 1.06, 1.04],
            [0.88, 0.95, 1.08],
            [0.97, 1.08, 0.96],
            [0.84, 0.88, 1.12],
            [0.95, 1.00, 0.93],
        ],
        dtype=np.float64,
    )
    selected_action_history: list[list[float]] = []
    last_batch_ess_ratio: float = 1.0

    # Adaptive proposal parameters across batches
    mu_ep = 0.0
    mag_tilt = 0.78
    spatial_temp = 1.25
    zdur_tilt = 0.12
    ln_sa_target = math.log(max(eta_eff * 3.8, 0.10))
    W_tilt = np.zeros((6, 1 + k_tilt), dtype=np.float64)
    b_tilt = np.zeros(1 + k_tilt, dtype=np.float64)
    v_running = 0.20

    ep_mean_window: deque[float] = deque(maxlen=6)

    all_y_lf: list[np.ndarray] = []
    all_p_coll_lf: list[np.ndarray] = []
    all_y_hf: list[np.ndarray] = []
    all_coll_hf: list[np.ndarray] = []
    all_xi: list[np.ndarray] = []
    all_p_hf: list[np.ndarray] = []
    all_iw_per_batch: list[np.ndarray] = []
    all_tier_a: list[np.ndarray] = []
    all_q_loss_bound: list[np.ndarray] = []

    # 16-D Cornuet DM-AMIS pool & exact proposal snapshots (A27 + F13 fix!)
    pool_theta_ep: list[np.ndarray] = []
    pool_comp: list[np.ndarray] = []
    pool_mag: list[np.ndarray] = []
    pool_r_eff: list[np.ndarray] = []
    pool_mu_t1: list[np.ndarray] = []
    pool_sig_t1: list[np.ndarray] = []
    pool_iw_loc: list[np.ndarray] = []
    pool_z_joint: list[np.ndarray] = []
    batch_snapshots: list[dict] = []

    w_p_cond_ref: np.ndarray | None = None
    beta_p_ref: float = 2.0
    m_lower_ref: float = cfg.min_engineering_mag
    mmax_ref: float = 8.0
    min_loc_ratio_obs: float = 1.0

    delta_zgm_norms: list[float] = []
    delta_zdur_means: list[float] = []
    hf_calls = 0

    total_steps = cfg.n_warmup_lf_batches + cfg.n_batches
    for step_idx in range(total_steps):
        is_warmup = step_idx < cfg.n_warmup_lf_batches
        if step_idx == cfg.n_warmup_lf_batches:
            ep_mean_window.clear()
        z_coarse = jepa_coarse.encode_context(np.array([mu_ep, mag_tilt]))[0]  # (3,)

        # --- Level 0: Epistemic parameter draw (defensive AMIS / Cornuet DM-AMIS) ---
        mu_ep_t = float(mu_ep)
        ep_mean_window.append(mu_ep_t)
        use_prior_ep = rng.random(m) < cfg.defensive_eps
        theta_ep = np.where(
            use_prior_ep,
            rng.normal(0.0, cfg.sigma_epistemic, size=m),
            rng.normal(mu_ep_t, cfg.sigma_epistemic, size=m),
        )
        s2_ep = cfg.sigma_epistemic ** 2
        p_ep = np.exp(-0.5 * (theta_ep ** 2) / s2_ep)
        q_ep_cur = np.exp(-0.5 * ((theta_ep - mu_ep_t) ** 2) / s2_ep)
        if cfg.use_dm_amis and len(batch_snapshots) > 0:
            q_ep_win = np.mean([np.exp(-0.5 * ((theta_ep - mu_c) ** 2) / s2_ep) for mu_c in ep_mean_window], axis=0)
            q_ep = (1.0 - cfg.defensive_eps) * q_ep_win + cfg.defensive_eps * p_ep
        else:
            q_ep = (1.0 - cfg.defensive_eps) * q_ep_cur + cfg.defensive_eps * p_ep
        iw_ep = p_ep / np.maximum(q_ep, 1e-30)

        # --- Level 1: Rupture Scenario Coordinator (with deterministic A6 quadrature & fault focus) ---
        scen = pp_head.sample_scenarios(
            pp_params,
            batch_idx=0,
            n_draws=m,
            rng=rng,
            mag_tilt=mag_tilt,
            min_engineering_mag=cfg.min_engineering_mag,
            site_lat=cfg.site_lat,
            site_lon=cfg.site_lon,
            local_radius_km=cfg.local_radius_km,
            spatial_temp=spatial_temp,
            include_finite_fault_buffer=False,
            fault_focus=cfg.fault_focus,
            fault_focus_scale=cfg.fault_focus_scale,
        )
        if w_p_cond_ref is None:
            w_p_cond_ref = np.asarray(scen["w_p_cond"], dtype=np.float64).copy()
            beta_p_ref = float(scen["beta_p"])
            m_lower_ref = float(scen["m_lower"])
            mmax_ref = float(scen["mmax"])
            if float(cfg.fault_focus) > 0.0 and np.any(scen["focus_active"]):
                act_m = np.asarray(scen["focus_active"], dtype=bool)
                zp_act = np.asarray(scen["Z_p"], dtype=np.float64)[act_m]
                zq_act = np.maximum(np.asarray(scen["Z_q"], dtype=np.float64)[act_m], 1e-8)
                min_loc_ratio_obs = min(1.0, float(scen["def_loc_eps"]) * float(np.min(zp_act / zq_act)))

        if cfg.use_finite_fault:
            ff_b = finite_fault_distances(
                cfg.site_lat,
                cfg.site_lon,
                scen["lat"],
                scen["lon"],
                scen["depth_km"],
                scen["mag"],
                strike_rad=scen.get("strike_rad", 0.0),
                u_nuc=-1.0,
                rng=rng,
                strike_jitter_deg=8.0,
            )
            r_hyp = ff_b["r_rup_km"]
            mu_t1, sig_t1, _, _ = ergodic_crustal_gmm(
                scen["mag"],
                ff_b["r_hyp_km"],
                np.array([l2_gen.periods[j_t1]]),
                vs30=l2_gen.cfg.vs30,
                med_scale=l2_gen.cfg.med_scale,
                r_jb_km=ff_b["r_jb_km"],
                r_rup_km=ff_b["r_rup_km"],
                r_x_km=ff_b["r_x_km"],
                z_tor_km=ff_b["z_tor_km"],
            )
        else:
            ff_b = None
            _, r_hyp = hypocentral_distance_km(
                cfg.site_lat, cfg.site_lon, scen["lat"], scen["lon"], scen["depth_km"]
            )
            mu_t1, sig_t1, _, _ = ergodic_crustal_gmm(
                scen["mag"],
                r_hyp,
                np.array([l2_gen.periods[j_t1]]),
                vs30=l2_gen.cfg.vs30,
                med_scale=l2_gen.cfg.med_scale,
            )

        # --- Level 2: Conditional Collapse-Contour + JEPA Residual Worker + Agentic-JEPA ---
        ln_med = mu_t1[0] + theta_ep
        sig_1 = np.maximum(sig_t1[0], 0.25)
        g_eps = sig_1 * rho_t1
        g_zgm = (sig_1 * cond_f1)[:, None] * u_dir[None, :]  # (m, k_tilt)
        g_norm2 = np.maximum(g_eps ** 2 + np.sum(g_zgm ** 2, axis=1), 1e-6)
        g_norm = np.sqrt(g_norm2)
        deficit_ln = np.maximum(0.0, ln_sa_target - ln_med)
        deficit_std = deficit_ln / g_norm
        taper = np.exp(-0.22 * np.maximum(deficit_std - 2.0, 0.0) ** 2)
        scale_c = (deficit_ln / g_norm2) * taper
        base_eps = scale_c * g_eps
        base_zgm = scale_c[:, None] * g_zgm

        ctx_raw = np.column_stack(
            [
                (scen["mag"] - 5.0) / 1.5,
                (np.log(np.maximum(r_hyp, 1.0)) - 2.5) / 1.0,
                theta_ep / max(cfg.sigma_epistemic, 1e-4),
                np.clip(deficit_std - 1.0, -2.5, 2.5),
                np.tile(z_coarse, (m, 1)),
            ]
        )
        z_fine = jepa_fine.encode_context(ctx_raw)  # (m, 6)
        res_deltas = z_fine @ W_tilt + b_tilt[None, :]  # (m, 1 + k_tilt)

        eps_gain, zgm_gain, hf_gate_gain = 1.0, 1.0, 1.0
        if agentic_jepa is not None and agentic_jepa.has_goal:
            if last_batch_ess_ratio < 0.24:
                safe_mask = cand_action_grid[:, 0] <= 0.95
                active_grid = cand_action_grid[safe_mask]
            else:
                active_grid = cand_action_grid
            act_scores = agentic_jepa.score_candidate_actions(
                ctx_raw,
                active_grid,
                anchor_action=np.array([0.96, 1.00, 1.00]),
                trust_l2=0.14,
            )
            best_act = active_grid[int(np.argmax(act_scores))]
            eps_gain, zgm_gain, hf_gate_gain = float(best_act[0]), float(best_act[1]), float(best_act[2])
        selected_action_history.append([eps_gain, zgm_gain, hf_gate_gain])

        raw_eps_pre = base_eps + 0.35 * res_deltas[:, 0]
        raw_zgm_pre = base_zgm + 0.35 * res_deltas[:, 1 : 1 + k_tilt]
        delta_eps = np.clip(eps_gain * raw_eps_pre, 0.0, cfg.max_eps_tilt)
        delta_zgm = np.zeros((m, k_gm), dtype=np.float64)
        delta_zgm[:, :k_tilt] = np.clip(
            zgm_gain * raw_zgm_pre,
            -cfg.max_zgm_tilt,
            cfg.max_zgm_tilt,
        )
        boundary_w = np.exp(-0.5 * ((deficit_std - 0.9) / 1.1) ** 2)
        delta_zdur = np.clip(zdur_tilt * boundary_w, -cfg.max_zdur_tilt, cfg.max_zdur_tilt)
        delta_zgm_norms.append(float(np.linalg.norm(delta_zgm, axis=1).mean()))
        delta_zdur_means.append(float(np.mean(delta_zdur)))

        # Defensive mixture on 16-D (eps, z_gm, z_dur)
        is_def = rng.random(m) < cfg.defensive_eps
        u_joint = rng.standard_normal((m, 1 + k_gm + 1))
        d_joint = np.column_stack([delta_eps, delta_zgm, delta_zdur])
        z_joint = u_joint + np.where(is_def[:, None], 0.0, d_joint)
        eps = z_joint[:, 0]
        z_gm = z_joint[:, 1 : 1 + k_gm]
        z_dur = z_joint[:, 1 + k_gm]

        log_q_over_p_shift = np.sum(d_joint * (z_joint - 0.5 * d_joint), axis=1)
        q_over_p_joint = (1.0 - cfg.defensive_eps) * np.exp(np.clip(log_q_over_p_shift, -50.0, 50.0)) + cfg.defensive_eps
        iw_joint = 1.0 / np.maximum(q_over_p_joint, 1e-30)

        iw_batch = iw_ep * scen["iw_scenario"] * iw_joint
        w_sum_b = float(np.sum(iw_batch))
        w_sq_b = float(np.sum(iw_batch ** 2))
        last_batch_ess_ratio = ((w_sum_b ** 2) / max(w_sq_b, 1e-30)) / float(m)

        if not is_warmup:
            pool_theta_ep.append(theta_ep.copy())
            pool_comp.append(np.asarray(scen["comp"], dtype=np.int64).copy())
            pool_mag.append(np.asarray(scen["mag"], dtype=np.float64).copy())
            pool_r_eff.append(np.asarray(r_hyp, dtype=np.float64).copy())
            pool_mu_t1.append(mu_t1[0].copy())
            pool_sig_t1.append(sig_t1[0].copy())
            pool_iw_loc.append(np.asarray(scen["iw_loc"], dtype=np.float64).copy())
            pool_z_joint.append(z_joint.copy())
            batch_snapshots.append(
                {
                    "mu_ep": mu_ep_t,
                    "w_q_cond": np.asarray(scen["w_q_cond"], dtype=np.float64).copy(),
                    "beta_q": float(scen["beta_q"]),
                    "ln_sa_target": float(ln_sa_target),
                    "zdur_tilt": float(zdur_tilt),
                    "z_coarse": z_coarse.copy(),
                    "jepa_fine_ctx_w": jepa_fine.ctx.w.copy(),
                    "jepa_fine_ctx_b": jepa_fine.ctx.b.copy(),
                    "W_tilt": W_tilt.copy(),
                    "b_tilt": b_tilt.copy(),
                    "eps_gain": float(eps_gain),
                    "zgm_gain": float(zgm_gain),
                }
            )

        # Generate spectra
        if ff_b is not None:
            spec = l2_gen.generate_spectra(
                scen["mag"],
                ff_b["r_hyp_km"],
                eps,
                z_gm,
                epistemic_ln_scale=0.0,
                r_jb_km=ff_b["r_jb_km"],
                r_rup_km=ff_b["r_rup_km"],
                r_x_km=ff_b["r_x_km"],
                z_tor_km=ff_b["z_tor_km"],
            )
        else:
            spec = l2_gen.generate_spectra(scen["mag"], r_hyp, eps, z_gm, epistemic_ln_scale=0.0)
        sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]

        # --- Level 3: Active Multi-Fidelity Gatekeeper (Standard f=0 or SeisGNO f=3 Tier-A+B+C) ---
        if use_seisgno:
            res_lf = l3_eval.evaluate(
                sa_g,
                theta_a,
                fidelity=3,
                l2_gen=l2_gen,
                z_gm=z_gm,
                mag=scen["mag"],
                r_hyp_km=r_hyp,
                z_dur=z_dur,
                frame_graph=frame_graph,
            )
            sg_fb = res_lf.get("seisgno_fallback")
            sg_qb = res_lf.get("seisgno_q_bound")
            sg_q_loss = res_lf.get("seisgno_q_loss_bound", sg_qb)
        else:
            res_lf = l3_eval.evaluate(
                sa_g,
                theta_a,
                fidelity=0,
                mag=scen["mag"],
                r_hyp_km=r_hyp,
                z_dur=z_dur,
                frame_graph=frame_graph,
            )
            sg_fb = None
            sg_qb = None
            sg_q_loss = None
        y_lf = res_lf["loss"]
        p_coll_lf = res_lf["p_collapse"]

        if step_idx == 0:
            v_running = max(0.05, weighted_quantile(y_lf, iw_batch, cfg.alpha))

        if is_warmup:
            p_hf = np.zeros(m, dtype=np.float64)
            tier_a = np.zeros(m, dtype=bool)
            xi = np.zeros(m, dtype=bool)
            y_hf = np.zeros(m, dtype=np.float64)
            coll_hf = np.zeros(m, dtype=bool)
        else:
            deep_damp = np.where((p_coll_lf > 0.97) & (sa_g[:, j_t1] > eta_eff * 6.5), 0.35, 1.0)
            p_hf, tier_a = query_probability(
                y_lf,
                p_coll_lf,
                v_running,
                hf_prob_floor=cfg.hf_prob_floor,
                hf_prob_max=cfg.hf_prob_max,
                max_hh_leverage=cfg.max_hh_leverage,
                weights=iw_batch,
                seisgno_fallback=sg_fb,
                seisgno_q_bound=sg_qb,
                weight_aware_hf_gate=cfg.weight_aware_hf_gate,
                hf_gate_gain=hf_gate_gain,
                deep_coll_damp=deep_damp,
            )
            xi = tier_a | (rng.random(m) < p_hf)

            y_hf = np.zeros(m, dtype=np.float64)
            coll_hf = np.zeros(m, dtype=bool)
            if np.any(xi):
                idx_hf = np.flatnonzero(xi)
                res_sub = l3_eval.evaluate(
                    sa_g[idx_hf],
                    theta_a,
                    fidelity=cfg.high_fidelity_level,
                    l2_gen=l2_gen,
                    z_gm=z_gm[idx_hf],
                    mag=scen["mag"][idx_hf],
                    r_hyp_km=r_hyp[idx_hf],
                    z_dur=z_dur[idx_hf],
                    frame_graph=frame_graph,
                )
                y_hf[idx_hf] = res_sub["loss"]
                coll_hf[idx_hf] = res_sub["collapsed"]
                hf_calls += int(idx_hf.size)

        y_best = np.where(xi, y_hf, y_lf)
        v_running = 0.5 * v_running + 0.5 * max(0.02, weighted_quantile(y_best, iw_batch, cfg.alpha))

        h_excess = np.maximum(y_best - 0.85 * v_running, 0.0)
        tail_w = iw_batch * h_excess

        r_max = max(float(np.max(tail_w)), 1e-8)
        feats = np.array(
            [build_target_features(float(y_best[i]), float(tail_w[i] / r_max), float(iw_batch[i])) for i in range(m)]
        )
        jepa_fine.train_step(ctx_raw, feats)

        if agentic_jepa is not None:
            # D7 + D8 fix: train ActionConditionedLightweightJEPA in the EXACT batch-gain coordinate space
            # [eps_gain, zgm_gain, hf_gate_gain] over stratified sub-batch transitions in a rolling n >= 16 replay buffer!
            n_grp = max(4, min(8, m // 8))
            ord_def = np.argsort(deficit_std)
            grp_splits = np.array_split(ord_def, n_grp)
            ctx_grp_list, act_grp_list, feat_grp_list, gw_grp_list = [], [], [], []
            for g_idx in grp_splits:
                if g_idx.size == 0:
                    continue
                # Effective realized gain ratios in the exact [~0.84..1.08] action frame of cand_action_grid
                eff_eps_g = float(
                    np.clip(
                        np.mean(delta_eps[g_idx]) / max(float(np.mean(np.maximum(raw_eps_pre[g_idx], 0.0))), 1e-3),
                        0.75,
                        1.15,
                    )
                ) if float(np.mean(np.maximum(raw_eps_pre[g_idx], 0.0))) > 1e-2 else eps_gain
                raw_z_norm = float(np.mean(np.linalg.norm(raw_zgm_pre[g_idx], axis=1)))
                eff_zgm_g = float(
                    np.clip(
                        float(np.mean(np.linalg.norm(delta_zgm[g_idx, :k_tilt], axis=1))) / max(raw_z_norm, 1e-3),
                        0.75,
                        1.18,
                    )
                ) if raw_z_norm > 1e-2 else zgm_gain
                ctx_grp_list.append(ctx_raw[g_idx].mean(axis=0))
                act_grp_list.append(np.array([0.5 * eps_gain + 0.5 * eff_eps_g, 0.5 * zgm_gain + 0.5 * eff_zgm_g, hf_gate_gain]))
                feat_grp_list.append(feats[g_idx].mean(axis=0))
                tail_eff_g = float(np.mean(tail_w[g_idx] / np.maximum(np.sqrt(iw_batch[g_idx]), 1e-3)))
                gw_grp_list.append(tail_eff_g * min(last_batch_ess_ratio / 0.20, 1.2))
            agentic_jepa.train_step(
                np.vstack(ctx_grp_list),
                np.vstack(act_grp_list),
                np.vstack(feat_grp_list),
                goal_weights=np.asarray(gw_grp_list, dtype=np.float64),
            )

        # D8 fix: feed 4 stratified sub-batch summaries per step into jepa_coarse's rolling replay buffer (n >= 16)
        c_sub_th, c_sub_ft = [], []
        for sub_sl in np.array_split(np.arange(m), min(4, max(m, 1))):
            if sub_sl.size == 0:
                continue
            c_sub_th.append([mu_ep_t + float(np.mean(theta_ep[sub_sl])) * 0.1, mag_tilt])
            c_sub_ft.append(
                [
                    math.tanh(float(tail_w[sub_sl].mean() / r_max)),
                    math.tanh(float((y_best[sub_sl] > v_running).mean() * 5.0)),
                    math.tanh(v_running),
                ]
            )
        jepa_coarse.train_step(np.asarray(c_sub_th, dtype=np.float64), np.asarray(c_sub_ft, dtype=np.float64))

        if float(tail_w.sum()) > 1e-12:
            wn = tail_w / float(tail_w.sum())
            mu_ep = float(
                np.clip(
                    0.5 * mu_ep + 0.5 * float(np.sum(wn * theta_ep)),
                    -2.0 * cfg.sigma_epistemic,
                    2.0 * cfg.sigma_epistemic,
                )
            )
            mean_tail_dm = float(np.sum(wn * (scen["mag"] - cfg.min_engineering_mag)))
            beta_p = float(pp_params["beta"][0].detach().cpu())
            beta_target = np.clip(1.0 / max(mean_tail_dm, 0.45), 0.45, beta_p)
            mag_tilt = float(0.5 * mag_tilt + 0.5 * max(0.0, beta_p - beta_target))
            ln_sa_obs_t1 = np.log(np.maximum(sa_g[:, j_t1], 1e-6))
            ln_sa_onset = weighted_quantile(ln_sa_obs_t1, tail_w, 0.35)
            if math.isfinite(ln_sa_onset):
                ln_sa_target = 0.55 * ln_sa_target + 0.45 * float(ln_sa_onset)
            z_fine_upd = jepa_fine.encode_context(ctx_raw)
            res_targets = np.column_stack([eps - base_eps, z_gm[:, :k_tilt] - base_zgm])
            W_new, b_new = _weighted_ridge_matrix(z_fine_upd, res_targets, tail_w, ridge=float(cfg.ridge_zgm))
            W_tilt = 0.50 * W_tilt + 0.50 * W_new
            b_tilt = 0.50 * b_tilt + 0.50 * b_new
            zdur_tilt = float(
                np.clip(0.5 * zdur_tilt + 0.5 * float(np.sum(wn * z_dur)), -cfg.max_zdur_tilt, cfg.max_zdur_tilt)
            )

        if not is_warmup:
            all_y_lf.append(y_lf)
            all_p_coll_lf.append(p_coll_lf)
            all_y_hf.append(y_hf)
            all_coll_hf.append(coll_hf)
            all_xi.append(xi)
            all_p_hf.append(p_hf)
            all_iw_per_batch.append(iw_batch)
            all_tier_a.append(tier_a)
            if sg_q_loss is not None:
                all_q_loss_bound.append(sg_q_loss)

    # --- Post-hoc Exact Joint 4-Level 16-D Cornuet Deterministic-Mixture AMIS Weights (A27 + F13 fix!) ---
    assert w_p_cond_ref is not None
    beta_q_list = [snap["beta_q"] for snap in batch_snapshots]
    w_max_analytic = compute_analytic_w_max(
        cfg.defensive_eps,
        beta_p_ref,
        beta_q_list,
        m_lower_ref,
        mmax_ref,
        min_loc_ratio=min_loc_ratio_obs,
    )

    if cfg.use_dm_amis and len(batch_snapshots) > 1:
        th_all = np.concatenate(pool_theta_ep)
        c_all = np.concatenate(pool_comp)
        m_all = np.concatenate(pool_mag)
        r_all = np.concatenate(pool_r_eff)
        mu_t1_all = np.concatenate(pool_mu_t1)
        sig_t1_all = np.concatenate(pool_sig_t1)
        iw_loc_all = np.maximum(np.concatenate(pool_iw_loc), 1e-30)
        zj_all = np.concatenate(pool_z_joint, axis=0)  # (N_pool, 1 + k_gm + 1) == 16-D when k_gm == 14!

        N_pool = len(th_all)
        T_batches = len(batch_snapshots)
        s2_ep = cfg.sigma_epistemic ** 2
        dm_span = max(mmax_ref - m_lower_ref, 1e-6)
        norm_p = max(1.0 - math.exp(-beta_p_ref * dm_span), 1e-12)
        p_comp = np.maximum(w_p_cond_ref[c_all], 1e-30)

        ln_med_all = mu_t1_all + th_all
        sig_1_all = np.maximum(sig_t1_all, 0.25)
        g_eps_all = sig_1_all * rho_t1
        g_zgm_all = (sig_1_all * cond_f1)[:, None] * u_dir[None, :]
        g_norm2_all = np.maximum(g_eps_all ** 2 + np.sum(g_zgm_all ** 2, axis=1), 1e-6)
        g_norm_all = np.sqrt(g_norm2_all)
        r_loc_inv = 1.0 / iw_loc_all  # Exact time-invariant within-component focus ratio q_loc / p_loc

        rho_sum = np.zeros(N_pool, dtype=np.float64)
        for snap in batch_snapshots:
            # 1. Level-0 epistemic ratio q_ep_t / p_ep
            lr_ep = -0.5 * ((th_all - snap["mu_ep"]) ** 2 - th_all ** 2) / s2_ep
            r_ep = (1.0 - cfg.defensive_eps) * np.exp(np.clip(lr_ep, -50.0, 50.0)) + cfg.defensive_eps

            # 2. Level-1 component ratio w_q_t[c] / w_p[c] * within-component focus ratio
            r_comp = (np.maximum(snap["w_q_cond"][c_all], 1e-30) / p_comp) * r_loc_inv

            # 3. Level-1 magnitude ratio q_mag_t(M) / p_mag(M)
            bq = snap["beta_q"]
            norm_q = max(1.0 - math.exp(-bq * dm_span), 1e-12)
            r_mag = ((bq / norm_q) / (beta_p_ref / norm_p)) * np.exp(
                np.clip((beta_p_ref - bq) * (m_all - m_lower_ref), -40.0, 40.0)
            )

            # 4. Level-2 exact 16-D (eps, z_gm[14], z_dur) collapse-contour + jepa_fine + gain-scaled Girsanov ratio
            def_ln_t = np.maximum(0.0, snap["ln_sa_target"] - ln_med_all)
            def_std_t = def_ln_t / g_norm_all
            taper_t = np.exp(-0.22 * np.maximum(def_std_t - 2.0, 0.0) ** 2)
            scale_c_t = (def_ln_t / g_norm2_all) * taper_t
            base_eps_t = scale_c_t * g_eps_all
            base_zgm_t = scale_c_t[:, None] * g_zgm_all

            ctx_t = np.column_stack(
                [
                    (m_all - 5.0) / 1.5,
                    (np.log(np.maximum(r_all, 1.0)) - 2.5) / 1.0,
                    th_all / max(cfg.sigma_epistemic, 1e-4),
                    np.clip(def_std_t - 1.0, -2.5, 2.5),
                    np.tile(snap["z_coarse"], (N_pool, 1)),
                ]
            )
            zf_t = np.tanh(ctx_t @ snap["jepa_fine_ctx_w"] + snap["jepa_fine_ctx_b"])
            rd_t = zf_t @ snap["W_tilt"] + snap["b_tilt"][None, :]

            d_ep_t = np.clip(snap["eps_gain"] * (base_eps_t + 0.35 * rd_t[:, 0]), 0.0, cfg.max_eps_tilt)
            d_z_t = np.zeros((N_pool, k_gm), dtype=np.float64)
            d_z_t[:, :k_tilt] = np.clip(
                snap["zgm_gain"] * (base_zgm_t + 0.35 * rd_t[:, 1 : 1 + k_tilt]),
                -cfg.max_zgm_tilt,
                cfg.max_zgm_tilt,
            )
            bw_t = np.exp(-0.5 * ((def_std_t - 0.9) / 1.1) ** 2)
            d_dur_t = np.clip(snap["zdur_tilt"] * bw_t, -cfg.max_zdur_tilt, cfg.max_zdur_tilt)

            dj_t = np.column_stack([d_ep_t, d_z_t, d_dur_t])
            lr_j = np.sum(dj_t * (zj_all - 0.5 * dj_t), axis=1)
            r_joint = (1.0 - cfg.defensive_eps) * np.exp(np.clip(lr_j, -50.0, 50.0)) + cfg.defensive_eps

            rho_sum += r_ep * r_comp * r_mag * r_joint

        iw_final = T_batches / np.maximum(rho_sum, 1e-30)
    else:
        iw_final = np.concatenate(all_iw_per_batch)

    if not (np.all(np.isfinite(iw_final)) and np.all(iw_final >= 0.0)):
        raise RuntimeError("Non-finite or negative importance weights in run_hjepa_mfis_pipeline")
    mean_iw = float(np.mean(iw_final))

    total_draws = cfg.batch_size * cfg.n_batches
    warmup_lf_draws = cfg.batch_size * cfg.n_warmup_lf_batches
    total_cost = (
        (total_draws + warmup_lf_draws) * l3_eval.FIDELITY_COST_UNITS[lf_level]
        + hf_calls * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]
    )

    yl_cat = np.concatenate(all_y_lf)
    yh_cat = np.concatenate(all_y_hf)
    xi_cat = np.concatenate(all_xi)
    q_loss_all = np.concatenate(all_q_loss_bound) if all_q_loss_bound else None

    report = estimate_mfis_tail_risk(
        y_lf=yl_cat,
        y_hf=yh_cat,
        hf_queried=xi_cat,
        p_hf=np.concatenate(all_p_hf),
        weights=iw_final,
        collapsed_hf=np.concatenate(all_coll_hf),
        p_collapse_lf=np.concatenate(all_p_coll_lf),
        alpha=cfg.alpha,
        apply_psis=cfg.apply_psis,
        compute_cost_units=total_cost,
        seed=cfg.seed + 300,
        crossfit_cv_beta=cfg.crossfit_cv_beta,
        analytic_w_max=w_max_analytic,
        q_err_bound=q_loss_all,
        q_err_is_additive=True,
    )
    tier_a_all = np.concatenate(all_tier_a)
    if use_seisgno and cfg.use_action_conditioned_jepa:
        run_name = "4-Level Agentic H-JEPA + SeisGNO MFIS"
    elif cfg.use_action_conditioned_jepa:
        run_name = "4-Level Agentic H-JEPA + MFIS"
    elif use_seisgno:
        run_name = "4-Level H-JEPA + SeisGNO MFIS"
    else:
        run_name = "4-Level H-JEPA + MFIS"

    return {
        "name": run_name,
        "report": report,
        "hf_calls": hf_calls,
        "total_draws": total_draws,
        "hf_query_fraction": hf_calls / max(total_draws, 1),
        "tier_a_fraction": float(np.mean(tier_a_all)),
        "final_mu_ep": mu_ep,
        "final_mag_tilt": mag_tilt,
        "mean_zgm_tilt_norm": float(np.mean(delta_zgm_norms)),
        "mean_zdur_tilt": float(np.mean(delta_zdur_means)),
        "selected_action_history": selected_action_history,
        "analytic_w_max": w_max_analytic,
        "mean_iw": mean_iw,
        "losses": np.where(xi_cat, yh_cat, yl_cat),
        "weights": iw_final,
    }


def run_flat_amis_mfis_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
    frame_graph=None,
) -> dict:
    """Flat AMIS + MFIS ablation (no JEPA context encoder or z_gm readout)."""
    rng = np.random.default_rng(cfg.seed + 33)
    k_gm = l2_gen.cfg.k_gm
    m = cfg.batch_size

    mu_ep = 0.0
    mag_tilt = 0.75
    eps_tilt = 0.95
    v_running = 0.15
    ep_mean_window: deque[float] = deque(maxlen=6)

    all_y_lf, all_p_coll_lf, all_y_hf, all_coll_hf, all_xi, all_p_hf, all_iw = [], [], [], [], [], [], []
    hf_calls = 0

    for step_idx in range(cfg.n_batches):
        ep_mean_window.append(mu_ep)
        use_prior_ep = rng.random(m) < cfg.defensive_eps
        theta_ep = np.where(
            use_prior_ep,
            rng.normal(0.0, cfg.sigma_epistemic, size=m),
            rng.normal(mu_ep, cfg.sigma_epistemic, size=m),
        )
        s2_ep = cfg.sigma_epistemic ** 2
        p_ep = np.exp(-0.5 * (theta_ep ** 2) / s2_ep)
        q_ep_win = np.mean([np.exp(-0.5 * ((theta_ep - mu_c) ** 2) / s2_ep) for mu_c in ep_mean_window], axis=0)
        iw_ep = p_ep / np.maximum((1.0 - cfg.defensive_eps) * q_ep_win + cfg.defensive_eps * p_ep, 1e-30)

        scen = pp_head.sample_scenarios(
            pp_params,
            batch_idx=0,
            n_draws=m,
            rng=rng,
            mag_tilt=mag_tilt,
            min_engineering_mag=cfg.min_engineering_mag,
            site_lat=cfg.site_lat,
            site_lon=cfg.site_lon,
            local_radius_km=cfg.local_radius_km,
            spatial_temp=0.70,
            include_finite_fault_buffer=False,
        )

        is_def = rng.random(m) < cfg.defensive_eps
        eps = rng.standard_normal(m) + np.where(is_def, 0.0, eps_tilt)
        iw_eps = 1.0 / np.maximum(
            (1.0 - cfg.defensive_eps) * np.exp(eps_tilt * (eps - 0.5 * eps_tilt)) + cfg.defensive_eps, 1e-30
        )
        z_gm = rng.standard_normal((m, k_gm))
        z_dur = rng.standard_normal(m)
        iw_batch = iw_ep * scen["iw_scenario"] * iw_eps

        r_hyp, spec_f = _evaluate_scenario_spectra(l2_gen, scen, cfg, eps, z_gm, rng)
        sa_g = spec_f["sa_g"] * np.exp(theta_ep)[:, None]
        res_lf = l3_eval.evaluate(
            sa_g, theta_a, fidelity=0, mag=scen["mag"], r_hyp_km=r_hyp, z_dur=z_dur, frame_graph=frame_graph
        )
        y_lf, p_coll_lf = res_lf["loss"], res_lf["p_collapse"]
        if step_idx == 0:
            v_running = max(0.05, weighted_quantile(y_lf, iw_batch, cfg.alpha))

        tail_prox = 1.0 / (1.0 + np.exp(-12.0 * (y_lf - 0.85 * v_running)))
        unc_band = 3.2 * p_coll_lf * (1.0 - p_coll_lf)
        p_hf = np.clip(
            cfg.hf_prob_floor + (cfg.hf_prob_max - cfg.hf_prob_floor) * np.maximum(tail_prox, unc_band),
            cfg.hf_prob_floor,
            cfg.hf_prob_max,
        )
        xi = rng.random(m) < p_hf
        y_hf = np.zeros(m, dtype=np.float64)
        coll_hf = np.zeros(m, dtype=bool)
        if np.any(xi):
            idx_hf = np.flatnonzero(xi)
            res_sub = l3_eval.evaluate(
                sa_g[idx_hf],
                theta_a,
                fidelity=cfg.high_fidelity_level,
                l2_gen=l2_gen,
                z_gm=z_gm[idx_hf],
                mag=scen["mag"][idx_hf],
                r_hyp_km=r_hyp[idx_hf],
                z_dur=z_dur[idx_hf],
                frame_graph=frame_graph,
            )
            y_hf[idx_hf] = res_sub["loss"]
            coll_hf[idx_hf] = res_sub["collapsed"]
            hf_calls += int(idx_hf.size)

        y_best = np.where(xi, y_hf, y_lf)
        v_running = 0.5 * v_running + 0.5 * max(0.02, weighted_quantile(y_best, iw_batch, cfg.alpha))
        tail_w = iw_batch * np.maximum(y_best - 0.85 * v_running, 0.0)
        if float(tail_w.sum()) > 1e-12:
            wn = tail_w / float(tail_w.sum())
            mu_ep = float(
                np.clip(
                    0.5 * mu_ep + 0.5 * float(np.sum(wn * theta_ep)),
                    -2.0 * cfg.sigma_epistemic,
                    2.0 * cfg.sigma_epistemic,
                )
            )
            mean_tail_dm = float(np.sum(wn * (scen["mag"] - cfg.min_engineering_mag)))
            beta_p = float(pp_params["beta"][0].detach().cpu())
            mag_tilt = float(0.5 * mag_tilt + 0.5 * max(0.0, beta_p - np.clip(1.0 / max(mean_tail_dm, 0.45), 0.45, beta_p)))
            eps_tilt = float(np.clip(0.5 * eps_tilt + 0.5 * float(np.sum(wn * eps)), -cfg.max_eps_tilt, cfg.max_eps_tilt))

        all_y_lf.append(y_lf)
        all_p_coll_lf.append(p_coll_lf)
        all_y_hf.append(y_hf)
        all_coll_hf.append(coll_hf)
        all_xi.append(xi)
        all_p_hf.append(p_hf)
        all_iw.append(iw_batch)

    total_draws = cfg.batch_size * cfg.n_batches
    total_cost = total_draws * l3_eval.FIDELITY_COST_UNITS[0] + hf_calls * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]
    report = estimate_mfis_tail_risk(
        y_lf=np.concatenate(all_y_lf),
        y_hf=np.concatenate(all_y_hf),
        hf_queried=np.concatenate(all_xi),
        p_hf=np.concatenate(all_p_hf),
        weights=np.concatenate(all_iw),
        collapsed_hf=np.concatenate(all_coll_hf),
        p_collapse_lf=np.concatenate(all_p_coll_lf),
        alpha=cfg.alpha,
        apply_psis=cfg.apply_psis,
        compute_cost_units=total_cost,
        seed=cfg.seed + 300,
    )
    return {"name": "Flat AMIS + MFIS", "report": report, "hf_calls": hf_calls, "total_draws": total_draws}


def run_disagg_mfis_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
    frame_graph=None,
) -> dict:
    """Scalar Disaggregation IS + MFIS control-variate ablation (compute-fair comparison)."""
    rng = np.random.default_rng(cfg.seed + 22)
    N = cfg.batch_size * cfg.n_batches
    k_gm = l2_gen.cfg.k_gm

    theta_ep = rng.normal(0.0, cfg.sigma_epistemic, size=N)
    scen = pp_head.sample_scenarios(
        pp_params,
        batch_idx=0,
        n_draws=N,
        rng=rng,
        mag_tilt=0.80,
        min_engineering_mag=cfg.min_engineering_mag,
        site_lat=cfg.site_lat,
        site_lon=cfg.site_lon,
        local_radius_km=cfg.local_radius_km,
        spatial_temp=0.70,
    )
    is_prior = rng.random(N) < cfg.defensive_eps
    eps = rng.standard_normal(N) + np.where(is_prior, 0.0, 1.15)
    iw_eps = 1.0 / np.maximum(
        (1.0 - cfg.defensive_eps) * np.exp(1.15 * (eps - 0.5 * 1.15)) + cfg.defensive_eps, 1e-30
    )
    z_gm = rng.standard_normal((N, k_gm))
    z_dur = rng.standard_normal(N)
    iw_total = scen["iw_scenario"] * iw_eps

    r_hyp, spec_d = _evaluate_scenario_spectra(l2_gen, scen, cfg, eps, z_gm, rng)
    sa_g = spec_d["sa_g"] * np.exp(theta_ep)[:, None]
    res_lf = l3_eval.evaluate(
        sa_g, theta_a, fidelity=0, mag=scen["mag"], r_hyp_km=r_hyp, z_dur=z_dur, frame_graph=frame_graph
    )
    y_lf, p_coll_lf = res_lf["loss"], res_lf["p_collapse"]
    v_est = max(0.05, weighted_quantile(y_lf, iw_total, cfg.alpha))

    tail_prox = 1.0 / (1.0 + np.exp(-12.0 * (y_lf - 0.85 * v_est)))
    unc_band = 3.2 * p_coll_lf * (1.0 - p_coll_lf)
    p_hf = np.clip(
        cfg.hf_prob_floor + (cfg.hf_prob_max - cfg.hf_prob_floor) * np.maximum(tail_prox, unc_band),
        cfg.hf_prob_floor,
        cfg.hf_prob_max,
    )
    xi = rng.random(N) < p_hf
    y_hf = np.zeros(N, dtype=np.float64)
    coll_hf = np.zeros(N, dtype=bool)
    hf_calls = 0
    if np.any(xi):
        idx_hf = np.flatnonzero(xi)
        res_sub = l3_eval.evaluate(
            sa_g[idx_hf],
            theta_a,
            fidelity=cfg.high_fidelity_level,
            l2_gen=l2_gen,
            z_gm=z_gm[idx_hf],
            mag=scen["mag"][idx_hf],
            r_hyp_km=r_hyp[idx_hf],
            z_dur=z_dur[idx_hf],
            frame_graph=frame_graph,
        )
        y_hf[idx_hf] = res_sub["loss"]
        coll_hf[idx_hf] = res_sub["collapsed"]
        hf_calls = int(idx_hf.size)

    total_cost = N * l3_eval.FIDELITY_COST_UNITS[0] + hf_calls * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]
    report = estimate_mfis_tail_risk(
        y_lf=y_lf,
        y_hf=y_hf,
        hf_queried=xi,
        p_hf=p_hf,
        weights=iw_total,
        collapsed_hf=coll_hf,
        p_collapse_lf=p_coll_lf,
        alpha=cfg.alpha,
        apply_psis=cfg.apply_psis,
        compute_cost_units=total_cost,
        seed=cfg.seed + 250,
    )
    return {"name": "Scalar Disagg IS + MFIS", "report": report, "hf_calls": hf_calls, "total_draws": N}
