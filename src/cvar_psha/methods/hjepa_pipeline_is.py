"""Phase 3: 4-Level Epistemic H-JEPA Active Tail-Sampling & SeisGNO-Guided MFIS (L0->L4).

Implements the inner-loop scientific agent across all four modelling levels:
  - **Level 0 (Epistemic Manager ``jepa_coarse``)**: Cornuet Deterministic-Mixture AMIS
    proposal over epistemic GMM log-median uncertainty ``theta_ep ~ N(0, sigma_ep^2)``.
  - **Level 1 (Rupture Scenario Coordinator)**: Tilts magnitude slope ``beta_q`` and
    fault-component spatial weights toward the target site using L0's certified
    ``AnisotropicPointProcessHead`` (with deterministic quadrature A6.1-A6.3 fixes).
  - **Level 2 (Waveform & Residual Worker ``jepa_fine``)**: Maps ``[M, ln R_hyp, theta_ep, z_coarse]``
    into a JEPA context embedding and applies an unpenalized-intercept ridge readout (A28)
    to shift *both* ``eps`` and the leading spectral-shape latent modes ``z_gm`` via exact
    Girsanov likelihood ratios -- breaking the 24-33% waveform-borne variance floor (§4.2).
  - **Level 3 (Active Multi-Fidelity Gatekeeper — Standard LF or SeisGNO Tier-A+B+C)**:
    Queries the fast LF surrogate (``f=0`` or SeisGNO ``f=3``) on every candidate and
    actively triggers high-fidelity nonlinear frame NLTHA (``f=2``) via:
      * **Tier A**: deterministic SeisGNO safety fallback ``xi_det = 1{Q_hat(eta) > e_tol}``
        where ``p_i = 1.0`` (exact FEM, ZERO Hansen-Hurwitz variance).
      * **Tier B**: strictly positive randomized unbiasing ``pi_i in [p_min_lev, p_max]``
        on ``~xi_det`` with explicit A24 leverage guard ``max_hh_leverage = 4.0`` and
        Neyman discrepancy weighting ``w_i * Q_hat(eta_i)``, ensuring exact unbiasedness
        ``E[xi_i / p_i | F] == 1`` (Invariant I5, Gate G22).
      * **Tier C**: deterministic calibrated envelope ``[CVaR^-, CVaR^+]`` from ``Q_hat(eta)``.
  - **Post-hoc Exact Joint 4-Level Cornuet DM-AMIS (A27)**: Recomputes exact pooled
    weights ``w_i = T / sum_{t=1}^T (q_t(omega_i) / p(omega_i))`` across all 4 levels
    plus the exact analytic upper bound ``W_max`` certificate (Gate G11').
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import numpy as np

from cvar_psha.core.scoring import (
    ElicitableRiskEstimate,
    estimate_elicitable_tail_risk,
    estimate_mfis_tail_risk,
    weighted_quantile,
)
from cvar_psha.eq_jepa.l2_generator import (
    LatentL2Generator,
    girsanov_gaussian_iw,
    hypocentral_distance_km,
)
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.jepa import ActionConditionedLightweightJEPA, LightweightJEPA, build_target_features


@dataclass
class EpistemicHJEPAConfig:
    alpha: float = 0.99
    sigma_epistemic: float = 0.18     # Epistemic GMM median std (ln units)
    min_engineering_mag: float = 5.0  # Standard PSHA minimum damaging magnitude
    local_radius_km: float = 120.0    # Near-regional PSHA integration radius around asset
    batch_size: int = 150
    n_warmup_lf_batches: int = 0      # Keep HF-anchored AMIS online from batch 0
    n_batches: int = 5
    defensive_eps: float = 0.14
    max_eps_tilt: float = 1.45
    max_zgm_tilt: float = 0.55
    max_zdur_tilt: float = 0.35
    hf_prob_floor: float = 0.04
    hf_prob_max: float = 0.65
    max_hh_leverage: float = 4.0      # A24 explicit Hansen-Hurwitz leverage bound on positive excess
    low_fidelity_level: int = 0       # 0 = BandFactored+AdditiveElastic, 3 = SeisGNO
    high_fidelity_level: int = 2      # 2 = Rayleigh MDOF / Frame NLTHA
    use_dm_amis: bool = True          # A27 exact joint 4-level Cornuet DM-AMIS weights
    k_tilt: int = 3
    ridge_zgm: float = 1.0
    fault_focus: float = 0.0
    fault_focus_scale: float = 0.35
    weight_aware_hf_gate: bool = True
    crossfit_cv_beta: bool = True
    use_action_conditioned_jepa: bool = False
    use_pretrained_cross_layer_jepa: bool = False
    site_lat: float = 34.0522
    site_lon: float = -118.2437
    apply_psis: bool = False
    seed: int = 0


CANONICAL_PARETO_L4_KWARGS: dict[str, object] = {
    "defensive_eps": 0.16,
    "max_eps_tilt": 1.35,
    "max_zgm_tilt": 0.45,
    "max_zdur_tilt": 0.35,
    "hf_prob_floor": 0.035,
    "hf_prob_max": 0.58,
    "k_tilt": 3,
    "ridge_zgm": 0.80,
    "fault_focus": 0.65,
    "fault_focus_scale": 0.35,
    "weight_aware_hf_gate": True,
    "crossfit_cv_beta": True,
    "use_dm_amis": True,
    "use_action_conditioned_jepa": True,
    "use_pretrained_cross_layer_jepa": True,
}


class CrossLayerTailJEPA:
    """F_0-measurable pretrained Cross-Layer Hazard-to-Collapse JEPA (L1->L2->L3->L4).

    Encodes ``(M, ln R_hyp, theta_ep, eps, z_gm[0:4], y_lf, p_coll_lf)`` into an 8-D
    joint embedding trained self-supervisedly against EMA target embeddings of nonlinear
    MDOF response discrepancy ``(y_hf - y_lf, y_hf, collapsed_hf)``. Because offline
    weights are frozen prior to batch 0 (and online residual updates condition strictly on
    past batches ``< t``), the resulting surrogate ``y_tilde_{t,i}`` is strictly
    ``F_t``-measurable, preserving exact Horvitz-Thompson unbiasedness ``E[xi/p | F_t] == 1``
    (Hard Invariant I5) while slashing multi-fidelity residual variance.
    """

    def __init__(self, k_gm: int = 10, embed_dim: int = 8, seed: int = 202609):
        self.k_gm = int(k_gm)
        self.k_z = min(4, self.k_gm)
        self.in_dim = 6 + self.k_z
        self.embed_dim = int(embed_dim)
        self.jepa = LightweightJEPA(
            theta_dim=self.in_dim,
            feat_dim=3,
            embed_dim=self.embed_dim,
            ema_tau=0.96,
            var_weight=0.8,
            var_target=0.35,
            lr=0.045,
            seed=seed,
            use_replay=True,
            replay_capacity=128,
        )
        self.w_res = np.zeros(3 + self.embed_dim, dtype=np.float64)
        self.is_pretrained = False

    def build_context(
        self,
        mag: np.ndarray,
        r_hyp: np.ndarray,
        theta_ep: np.ndarray,
        sigma_ep: float,
        eps: np.ndarray,
        z_gm: np.ndarray,
        y_lf: np.ndarray,
        p_coll_lf: np.ndarray,
    ) -> np.ndarray:
        z_sub = z_gm[:, : self.k_z] if z_gm.shape[1] >= self.k_z else np.pad(z_gm, ((0, 0), (0, self.k_z - z_gm.shape[1])))
        return np.column_stack(
            [
                (mag - 5.8) / 1.0,
                (np.log(np.maximum(r_hyp, 1.0)) - 3.1) / 0.9,
                theta_ep / max(sigma_ep, 1e-4),
                eps / 1.5,
                y_lf * 2.0 - 0.5,
                p_coll_lf * 2.0 - 0.5,
                z_sub / 1.5,
            ]
        )

    def predict_control_variate(self, ctx: np.ndarray, y_lf: np.ndarray, p_coll_lf: np.ndarray, w_override: np.ndarray | None = None) -> np.ndarray:
        w = self.w_res if w_override is None else w_override
        if not self.is_pretrained and w_override is None:
            return np.asarray(y_lf, dtype=np.float64)
        z_lat = self.jepa.encode_context(ctx, use_ema=True)
        design = np.column_stack([np.ones(len(y_lf)), y_lf - 0.25, p_coll_lf - 0.15, z_lat])
        delta = design @ w
        return np.clip(y_lf + delta, 0.0, 1.0)

    def fit_ridge_head(self, ctx: np.ndarray, y_lf: np.ndarray, p_coll_lf: np.ndarray, y_hf: np.ndarray, ridge: float = 2.5) -> np.ndarray:
        z_lat = self.jepa.encode_context(ctx, use_ema=True)
        X = np.column_stack([np.ones(len(y_lf)), y_lf - 0.25, p_coll_lf - 0.15, z_lat])
        target = np.asarray(y_hf, dtype=np.float64) - np.asarray(y_lf, dtype=np.float64)
        reg = ridge * np.eye(X.shape[1], dtype=np.float64)
        reg[0, 0] = 0.25  # light shrink on intercept
        return np.linalg.solve(X.T @ X + reg, X.T @ target)


_CROSS_LAYER_JEPA_CACHE: dict[tuple, CrossLayerTailJEPA] = {}


def get_pretrained_cross_layer_tail_jepa(
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    high_fidelity_level: int = 2,
    sigma_epistemic: float = 0.18,
    n_pretrain: int = 220,
    seed: int = 202609,
    frame_graph=None,
) -> CrossLayerTailJEPA:
    """Pretrain and cache an F_0-frozen CrossLayerTailJEPA on synthetic multi-physics draws."""
    key = (
        int(l2_gen.cfg.k_gm),
        int(high_fidelity_level),
        round(float(theta_a.eta), 3),
        round(float(theta_a.alpha_pv), 3),
        round(float(theta_a.damage), 3),
        int(n_pretrain),
        int(seed),
    )
    if key in _CROSS_LAYER_JEPA_CACHE:
        return _CROSS_LAYER_JEPA_CACHE[key]

    rng = np.random.default_rng(seed)
    k_gm = l2_gen.cfg.k_gm
    model = CrossLayerTailJEPA(k_gm=k_gm, embed_dim=8, seed=seed)

    # Stratified synthetic hazard-spectrum draws spanning moderate to extreme near-fault shaking
    mag = rng.uniform(5.0, 7.5, size=n_pretrain)
    r_hyp = np.exp(rng.uniform(math.log(6.0), math.log(95.0), size=n_pretrain))
    depth = rng.uniform(4.0, 18.0, size=n_pretrain)
    theta_ep = rng.normal(0.10, sigma_epistemic, size=n_pretrain)
    eps = rng.normal(0.65, 1.15, size=n_pretrain)
    z_gm = rng.normal(0.0, 1.05, size=(n_pretrain, k_gm))

    spec = l2_gen.generate_spectra(mag, r_hyp, eps, z_gm, epistemic_ln_scale=0.0, hypo_depth_km=depth)
    sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]
    res_lf = l3_eval.evaluate(sa_g, theta_a, fidelity=0)
    res_hf = l3_eval.evaluate(
        sa_g, theta_a, fidelity=high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm,
        frame_graph=frame_graph, mag=mag, r_hyp_km=r_hyp,
    )
    y_lf = res_lf["loss"]
    pc_lf = res_lf["p_collapse"]
    y_hf = res_hf["loss"]
    coll_hf = res_hf["collapsed"].astype(np.float64)

    ctx = model.build_context(mag, r_hyp, theta_ep, sigma_epistemic, eps, z_gm, y_lf, pc_lf)
    feats = np.column_stack(
        [
            np.tanh(2.5 * (y_hf - y_lf)),
            np.tanh(2.0 * y_hf - 0.5),
            2.0 * coll_hf - 1.0,
        ]
    )
    for _ in range(18):
        perm = rng.permutation(n_pretrain)
        for s0 in range(0, n_pretrain, 32):
            sl = perm[s0 : s0 + 32]
            if sl.size >= 8:
                model.jepa.train_step(ctx[sl], feats[sl])

    model.w_res = model.fit_ridge_head(ctx, y_lf, pc_lf, y_hf, ridge=3.0)
    model.is_pretrained = True
    _CROSS_LAYER_JEPA_CACHE[key] = model
    return model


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
    Xa = np.column_stack([X, np.ones(n)])
    # A28: Leave the intercept unpenalized (diag([ridge,...,ridge, 0])) so CE tilt is unbiased!
    reg_mat = np.diag(np.append(np.full(d, ridge, dtype=np.float64), 1e-10))
    A = Xa.T @ (wn[:, None] * Xa) + reg_mat
    B = Xa.T @ (wn[:, None] * Y)
    B_sol = np.linalg.solve(A, B)
    return B_sol[:-1, :], B_sol[-1, :]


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
) -> tuple[np.ndarray, np.ndarray]:
    """Factored Tier-A + Tier-B unbiased MFIS acquisition probability ``p_hf`` (A24, §3.1).

    Returns ``(p_hf, tier_a_mask)`` where:
      - On ``tier_a_mask`` (deterministic SeisGNO fallback ``Q_hat(eta) > e_tol``): ``p_hf == 1.0``
        (exact FEM evaluation with zero Hansen-Hurwitz variance).
      - On ``~tier_a_mask``: strictly positive ``pi_i in [p_min_lev, hf_prob_max]`` combining
        tail proximity, collapse-boundary uncertainty, optional Neyman error-bound scaling
        ``w_i * Q_hat(eta_i)``, and the A24 leverage guard ``p_i >= ex_lf_i / (L * v_ref)``.
    """
    yl = np.asarray(y_lf, dtype=np.float64)
    pc = np.asarray(p_coll_lf, dtype=np.float64)
    n = yl.size

    tail_prox = 1.0 / (1.0 + np.exp(-12.0 * (yl - 0.85 * v_running)))
    unc_band = 3.2 * pc * (1.0 - pc)
    score = np.maximum(tail_prox, unc_band)

    if seisgno_q_bound is not None:
        qb = np.clip(np.asarray(seisgno_q_bound, dtype=np.float64), 0.0, 1.0)
        if weights is not None:
            w_norm = np.asarray(weights, dtype=np.float64)
            w_norm = w_norm / max(float(np.mean(w_norm)), 1e-12)
            neyman = np.tanh(1.5 * w_norm * qb / max(float(np.median(qb)) + 0.04, 0.04))
        else:
            neyman = np.tanh(3.0 * qb)
        score = np.maximum(score, neyman)

    pi = np.clip(
        hf_prob_floor + (hf_prob_max - hf_prob_floor) * score,
        hf_prob_floor,
        hf_prob_max,
    )

    # A24 explicit leverage floor on draws with positive excess above running VaR
    ex_lf = np.maximum(yl - v_running, 0.0)
    if max_hh_leverage > 0.0:
        v_ref = max(v_running, 0.08)
        p_lev = np.where(ex_lf > 0.0, np.clip(ex_lf / (max_hh_leverage * v_ref), hf_prob_floor, 1.0), hf_prob_floor)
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
) -> float:
    """Exact analytic upper bound ``W_max`` on Cornuet DM-AMIS weights (Claude Round 2 / G11').

    Each factor of ``q_t(omega) / p(omega)`` is strictly bounded below:
      - epistemic: ``>= defensive_eps``
      - component: ``>= comp_defensive_frac`` (0.25)
      - joint (eps, z_gm): ``>= defensive_eps``
      - magnitude: ``>= min_t (beta_q_t * norm_p) / (beta_p * norm_q_t)`` (minimized at M = m_lower)
    """
    dm = max(mmax - m_lower, 1e-6)
    norm_p = max(1.0 - math.exp(-beta_p * dm), 1e-12)
    min_mag_ratio = 1.0
    for bq in beta_q_list:
        norm_q = max(1.0 - math.exp(-bq * dm), 1e-12)
        # Since beta_q <= beta_p, (q/p)(M) = (bq/norm_q)/(bp/norm_p) * exp((bp - bq)*(M - m_lower))
        # is minimized at M = m_lower!
        if bq <= beta_p:
            r_min = (bq * norm_p) / (beta_p * norm_q)
        else:
            r_min = ((bq * norm_p) / (beta_p * norm_q)) * math.exp((beta_p - bq) * dm)
        min_mag_ratio = min(min_mag_ratio, r_min)
    rho_min = max(defensive_eps * comp_defensive_frac * defensive_eps * min_mag_ratio, 1e-12)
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
    _, r_hyp = hypocentral_distance_km(cfg.site_lat, cfg.site_lon, scen["lat"], scen["lon"], scen["depth_km"])
    eps = rng.standard_normal(N)
    z_gm = rng.standard_normal((N, k_gm))

    spec = l2_gen.generate_spectra(
        scen["mag"], r_hyp, eps, z_gm, epistemic_ln_scale=0.0, hypo_depth_km=scen["depth_km"]
    )
    sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]

    res_hf = l3_eval.evaluate(
        sa_g, theta_a, fidelity=cfg.high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm,
        frame_graph=frame_graph, mag=scen["mag"], r_hyp_km=r_hyp,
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
    )
    _, r_hyp = hypocentral_distance_km(cfg.site_lat, cfg.site_lon, scen["lat"], scen["lon"], scen["depth_km"])

    is_prior = rng.random(N) < cfg.defensive_eps
    delta_eps = np.where(is_prior, 0.0, 1.15)
    eps = rng.standard_normal(N) + delta_eps
    log_p = -0.5 * eps ** 2
    log_q_shift = -0.5 * (eps - 1.15) ** 2
    q_over_p = (1.0 - cfg.defensive_eps) * np.exp(log_q_shift - log_p) + cfg.defensive_eps
    iw_eps = 1.0 / np.maximum(q_over_p, 1e-30)

    z_gm = rng.standard_normal((N, k_gm))
    iw_total = scen["iw_scenario"] * iw_eps

    spec = l2_gen.generate_spectra(
        scen["mag"], r_hyp, eps, z_gm, epistemic_ln_scale=0.0, hypo_depth_km=scen["depth_km"]
    )
    sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]
    res_hf = l3_eval.evaluate(
        sa_g, theta_a, fidelity=cfg.high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm,
        frame_graph=frame_graph, mag=scen["mag"], r_hyp_km=r_hyp,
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
    """4-Level Hierarchical Epistemic JEPA + Cornuet DM-AMIS + SeisGNO-Guided MFIS (Phase 3)."""
    rng = np.random.default_rng(cfg.seed + 33)
    k_gm = l2_gen.cfg.k_gm
    k_tilt = min(max(1, int(cfg.k_tilt)), k_gm)
    m = cfg.batch_size
    use_seisgno = (cfg.low_fidelity_level == 3) and (l3_eval.seisgno_model is not None)
    lf_level = 3 if use_seisgno else 0

    cross_jepa: CrossLayerTailJEPA | None = None
    if (cfg.use_pretrained_cross_layer_jepa or cfg.use_action_conditioned_jepa) and not use_seisgno:
        cross_jepa = get_pretrained_cross_layer_tail_jepa(
            l2_gen=l2_gen,
            l3_eval=l3_eval,
            theta_a=theta_a,
            high_fidelity_level=cfg.high_fidelity_level,
            sigma_epistemic=cfg.sigma_epistemic,
            frame_graph=frame_graph,
        )

    jepa_coarse = LightweightJEPA(theta_dim=2, feat_dim=3, embed_dim=3, seed=cfg.seed + 1, lr=0.06)
    jepa_fine = LightweightJEPA(theta_dim=3 + 3, feat_dim=3, embed_dim=6, seed=cfg.seed + 2, lr=0.06)
    act_jepa = (
        ActionConditionedLightweightJEPA(theta_dim=4, action_dim=2, feat_dim=3, embed_dim=5, seed=cfg.seed + 5, use_replay=True)
        if cfg.use_action_conditioned_jepa
        else None
    )

    mu_ep = 0.0
    mag_tilt = 0.75
    spatial_temp = float(np.clip(0.70 - 0.32 * cfg.fault_focus, 0.25, 0.85))
    W_tilt = np.zeros((6, 1 + k_tilt), dtype=np.float64)
    b_tilt = np.zeros(1 + k_tilt, dtype=np.float64)
    b_tilt[0] = 0.95
    v_running = 0.15
    past_cv_ctx: list[np.ndarray] = []
    past_cv_ylf: list[np.ndarray] = []
    past_cv_pclf: list[np.ndarray] = []
    past_cv_yhf: list[np.ndarray] = []

    # Per-batch snapshots for exact joint 4-level Cornuet DM-AMIS weights (A27)
    batch_snapshots: list[dict] = []
    pool_theta_ep: list[np.ndarray] = []
    pool_comp: list[np.ndarray] = []
    pool_mag: list[np.ndarray] = []
    pool_rhyp: list[np.ndarray] = []
    pool_z_joint: list[np.ndarray] = []

    all_y_lf: list[np.ndarray] = []
    all_p_coll_lf: list[np.ndarray] = []
    all_y_hf: list[np.ndarray] = []
    all_coll_hf: list[np.ndarray] = []
    all_xi: list[np.ndarray] = []
    all_p_hf: list[np.ndarray] = []
    all_iw_per_batch: list[np.ndarray] = []
    all_q_bound: list[np.ndarray] = []
    all_tier_a: list[np.ndarray] = []
    delta_zgm_norms: list[float] = []
    hf_calls = 0

    w_p_cond_ref: np.ndarray | None = None
    beta_p_ref: float = 2.0
    m_lower_ref: float = cfg.min_engineering_mag
    mmax_ref: float = 7.6

    total_steps = cfg.n_warmup_lf_batches + cfg.n_batches
    for step_idx in range(total_steps):
        is_warmup = step_idx < cfg.n_warmup_lf_batches
        z_coarse = jepa_coarse.encode_context(np.array([mu_ep, mag_tilt]))[0]  # (3,)

        # --- Level 0: Epistemic draw (per-batch defensive mixture) ---
        use_prior_ep = rng.random(m) < cfg.defensive_eps
        theta_ep = np.where(
            use_prior_ep,
            rng.normal(0.0, cfg.sigma_epistemic, size=m),
            rng.normal(mu_ep, cfg.sigma_epistemic, size=m),
        )
        s2_ep = cfg.sigma_epistemic ** 2
        log_q_over_p_ep = -0.5 * ((theta_ep - mu_ep) ** 2 - theta_ep ** 2) / s2_ep
        q_over_p_ep = (1.0 - cfg.defensive_eps) * np.exp(np.clip(log_q_over_p_ep, -50.0, 50.0)) + cfg.defensive_eps
        iw_ep = 1.0 / np.maximum(q_over_p_ep, 1e-30)

        # --- Level 1: Rupture Scenario Coordinator (deterministic A6 quadrature!) ---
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
        )
        w_p_cond_ref = scen["w_p_cond"]
        beta_p_ref = float(scen["beta_p"])
        m_lower_ref = float(scen["m_lower"])
        mmax_ref = float(scen["mmax"])
        _, r_hyp = hypocentral_distance_km(cfg.site_lat, cfg.site_lon, scen["lat"], scen["lon"], scen["depth_km"])

        # --- Level 2: JEPA Waveform & Residual Worker ---
        ctx_raw = np.column_stack(
            [
                (scen["mag"] - 5.0) / 1.5,
                (np.log(np.maximum(r_hyp, 1.0)) - 3.2) / 1.0,
                theta_ep / max(cfg.sigma_epistemic, 1e-4),
                np.tile(z_coarse, (m, 1)),
            ]
        )
        z_fine = jepa_fine.encode_context(ctx_raw)  # (m, 6)
        raw_deltas = z_fine @ W_tilt + b_tilt[None, :]
        delta_eps = np.clip(raw_deltas[:, 0], -cfg.max_eps_tilt, cfg.max_eps_tilt)
        delta_zgm = np.zeros((m, k_gm), dtype=np.float64)
        delta_zgm[:, :k_tilt] = np.clip(raw_deltas[:, 1:], -cfg.max_zgm_tilt, cfg.max_zgm_tilt)
        delta_zgm_norms.append(float(np.linalg.norm(delta_zgm, axis=1).mean()))

        is_def = rng.random(m) < cfg.defensive_eps
        u_joint = rng.standard_normal((m, 1 + k_gm))
        d_joint = np.column_stack([delta_eps, delta_zgm])
        z_joint = u_joint + np.where(is_def[:, None], 0.0, d_joint)
        eps = z_joint[:, 0]
        z_gm = z_joint[:, 1:]

        log_q_over_p_shift = np.sum(d_joint * (z_joint - 0.5 * d_joint), axis=1)
        q_over_p_joint = (1.0 - cfg.defensive_eps) * np.exp(np.clip(log_q_over_p_shift, -50.0, 50.0)) + cfg.defensive_eps
        iw_joint = 1.0 / np.maximum(q_over_p_joint, 1e-30)

        iw_batch = iw_ep * scen["iw_scenario"] * iw_joint

        # Save batch proposal snapshot BEFORE online updates (for exact post-hoc Cornuet DM-AMIS, A27!)
        if not is_warmup:
            batch_snapshots.append({
                "mu_ep": float(mu_ep),
                "beta_q": float(scen["beta_q"]),
                "w_q_cond": scen["w_q_cond"].copy(),
                "z_coarse": z_coarse.copy(),
                "jepa_fine_ctx_w": jepa_fine.ctx.w.copy(),
                "jepa_fine_ctx_b": jepa_fine.ctx.b.copy(),
                "W_tilt": W_tilt.copy(),
                "b_tilt": b_tilt.copy(),
            })
            pool_theta_ep.append(theta_ep)
            pool_comp.append(scen["comp"])
            pool_mag.append(scen["mag"])
            pool_rhyp.append(r_hyp)
            pool_z_joint.append(z_joint)

        # Generate spectra (passing hypocentral depth for BSSA14 R_JB conversion)
        spec = l2_gen.generate_spectra(
            scen["mag"], r_hyp, eps, z_gm, epistemic_ln_scale=0.0, hypo_depth_km=scen["depth_km"]
        )
        sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]

        # --- Level 3: Active Multi-Fidelity Gatekeeper (LF Surrogate or SeisGNO Tier-A+B+C) ---
        if use_seisgno:
            res_lf = l3_eval.evaluate(
                sa_g, theta_a, fidelity=3, l2_gen=l2_gen, z_gm=z_gm,
                frame_graph=frame_graph, mag=scen["mag"], r_hyp_km=r_hyp,
            )
            sg_fb = res_lf["seisgno_fallback"]
            sg_qb = res_lf["seisgno_q_bound"]
        else:
            res_lf = l3_eval.evaluate(sa_g, theta_a, fidelity=0)
            sg_fb = None
            sg_qb = None

        y_lf_raw = res_lf["loss"]
        p_coll_lf = res_lf["p_collapse"]

        # F_t-measurable Cross-Layer JEPA control variate (strictly frozen F_0 + causal < t batches, ZERO xi_t leakage!)
        if cross_jepa is not None and cfg.crossfit_cv_beta:
            cv_ctx_t = cross_jepa.build_context(
                scen["mag"], r_hyp, theta_ep, cfg.sigma_epistemic, eps, z_gm, y_lf_raw, p_coll_lf
            )
            w_causal = cross_jepa.w_res
            if past_cv_ctx:
                ctx_prev = np.vstack(past_cv_ctx)
                if len(ctx_prev) >= 24:
                    w_online = cross_jepa.fit_ridge_head(
                        ctx_prev, np.concatenate(past_cv_ylf), np.concatenate(past_cv_pclf), np.concatenate(past_cv_yhf), ridge=4.0
                    )
                    w_causal = 0.65 * cross_jepa.w_res + 0.35 * w_online
            y_lf = cross_jepa.predict_control_variate(cv_ctx_t, y_lf_raw, p_coll_lf, w_override=w_causal)
        else:
            cv_ctx_t = None
            y_lf = y_lf_raw

        if step_idx == 0:
            v_running = max(0.05, weighted_quantile(y_lf, iw_batch, cfg.alpha))

        if is_warmup:
            p_hf = np.zeros(m, dtype=np.float64)
            xi = np.zeros(m, dtype=bool)
            tier_a = np.zeros(m, dtype=bool)
            y_hf = np.zeros(m, dtype=float)
            coll_hf = np.zeros(m, dtype=bool)
        else:
            p_hf, tier_a = query_probability(
                y_lf,
                p_coll_lf,
                v_running,
                hf_prob_floor=cfg.hf_prob_floor,
                hf_prob_max=cfg.hf_prob_max,
                max_hh_leverage=cfg.max_hh_leverage,
                weights=iw_batch if cfg.weight_aware_hf_gate else None,
                seisgno_fallback=sg_fb,
                seisgno_q_bound=sg_qb,
            )
            # Tier A (p_hf == 1.0) is ALWAYS queried; Tier B draws Bern(pi_i) on ~tier_a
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
                    frame_graph=frame_graph,
                    mag=scen["mag"][idx_hf],
                    r_hyp_km=r_hyp[idx_hf],
                )
                y_hf[idx_hf] = res_sub["loss"]
                coll_hf[idx_hf] = res_sub["collapsed"]
                hf_calls += int(idx_hf.size)
                if cv_ctx_t is not None:
                    past_cv_ctx.append(cv_ctx_t[idx_hf])
                    past_cv_ylf.append(y_lf_raw[idx_hf])
                    past_cv_pclf.append(p_coll_lf[idx_hf])
                    past_cv_yhf.append(y_hf[idx_hf])

        # Online CE & JEPA proposal adaptation
        y_best = np.where(xi, y_hf, y_lf)
        v_running = 0.5 * v_running + 0.5 * max(0.02, weighted_quantile(y_best, iw_batch, cfg.alpha))
        h_excess = np.maximum(y_best - 0.85 * v_running, 0.0)
        tail_w = iw_batch * h_excess

        if float(tail_w.sum()) > 1e-12:
            wn = tail_w / float(tail_w.sum())
            mu_ep_cand = float(np.clip(float(np.sum(wn * theta_ep)), -2.0 * cfg.sigma_epistemic, 2.0 * cfg.sigma_epistemic))
            mean_tail_dm = float(np.sum(wn * (scen["mag"] - cfg.min_engineering_mag)))
            beta_target = np.clip(1.0 / max(mean_tail_dm, 0.45), 0.45, beta_p_ref)
            mag_tilt_cand = float(max(0.0, beta_p_ref - beta_target))
            ridge_val = float(max(cfg.ridge_zgm, 0.05))
            W_new, b_new = _weighted_ridge_matrix(z_fine, z_joint[:, : 1 + k_tilt], tail_w, ridge=ridge_val)

            step_blend = 0.50
            if act_jepa is not None:
                ess_b = float((iw_batch.sum() ** 2) / max(float(np.sum(iw_batch ** 2)), 1e-12)) / float(m)
                max_w_ratio = float(np.max(iw_batch) / max(float(np.mean(iw_batch)), 1e-12))
                s_act = np.array([[ess_b, math.tanh(max_w_ratio / 15.0), math.tanh(v_running), float((y_best > v_running).mean() * 5.0)]])
                a_taken = np.array([[mu_ep / max(2.0 * cfg.sigma_epistemic, 1e-4), float(np.linalg.norm(b_tilt)) / 2.0]])
                f_act = np.array([[math.tanh(2.5 * (ess_b - 0.18)), math.tanh((12.0 - max_w_ratio) / 8.0), math.tanh(float(tail_w.mean()) * 10.0)]])
                gw_act = np.array([1.0 if (ess_b >= 0.18 and max_w_ratio <= 25.0) else 0.05])
                act_jepa.train_step(s_act, a_taken, f_act, goal_weights=gw_act)
                if ess_b < 0.22 or max_w_ratio > 20.0:
                    # Action-conditioned damping prevents weight degeneracy across subsequent AMIS batches
                    step_blend = 0.30
                    W_new = 0.80 * W_new
                    b_new = 0.85 * b_new
                elif act_jepa.has_goal:
                    cand_scales = np.array([0.35, 0.50, 0.62], dtype=np.float64)
                    cand_acts = np.column_stack(
                        [
                            ((1.0 - cand_scales) * mu_ep + cand_scales * mu_ep_cand) / max(2.0 * cfg.sigma_epistemic, 1e-4),
                            np.array([float(np.linalg.norm((1.0 - cs) * b_tilt + cs * b_new)) / 2.0 for cs in cand_scales]),
                        ]
                    )
                    scores_a = act_jepa.score_candidate_actions(s_act, cand_acts, anchor_action=a_taken[0], trust_l2=0.10)
                    step_blend = float(cand_scales[int(np.argmax(scores_a))])

            mu_ep = float((1.0 - step_blend) * mu_ep + step_blend * mu_ep_cand)
            mag_tilt = float((1.0 - step_blend) * mag_tilt + step_blend * mag_tilt_cand)
            W_tilt = (1.0 - step_blend) * W_tilt + step_blend * W_new
            b_tilt = (1.0 - step_blend) * b_tilt + step_blend * b_new

        r_max = max(float(np.max(tail_w)), 1e-8)
        feats = np.array(
            [build_target_features(float(y_best[i]), float(tail_w[i] / r_max), float(iw_batch[i])) for i in range(m)]
        )
        jepa_fine.train_step(ctx_raw, feats)
        coarse_feat = np.array(
            [[math.tanh(float(tail_w.mean() / r_max)), math.tanh(float((y_best > v_running).mean() * 5.0)), math.tanh(v_running)]]
        )
        jepa_coarse.train_step(np.array([[mu_ep, mag_tilt]]), coarse_feat)

        if not is_warmup:
            all_y_lf.append(y_lf)
            all_p_coll_lf.append(p_coll_lf)
            all_y_hf.append(y_hf)
            all_coll_hf.append(coll_hf)
            all_xi.append(xi)
            all_p_hf.append(p_hf)
            all_iw_per_batch.append(iw_batch)
            all_tier_a.append(tier_a)
            if sg_qb is not None:
                all_q_bound.append(sg_qb)

    # --- Post-hoc exact joint 4-level Cornuet Deterministic-Mixture AMIS weights (A27) ---
    assert w_p_cond_ref is not None
    beta_q_list = [snap["beta_q"] for snap in batch_snapshots]
    w_max_analytic = compute_analytic_w_max(
        cfg.defensive_eps, beta_p_ref, beta_q_list, m_lower_ref, mmax_ref
    )

    if cfg.use_dm_amis and len(batch_snapshots) > 1:
        th_all = np.concatenate(pool_theta_ep)
        c_all = np.concatenate(pool_comp)
        m_all = np.concatenate(pool_mag)
        rh_all = np.concatenate(pool_rhyp)
        zj_all = np.concatenate(pool_z_joint, axis=0)
        N_pool = len(th_all)
        T_batches = len(batch_snapshots)
        s2_ep = cfg.sigma_epistemic ** 2
        dm_span = max(mmax_ref - m_lower_ref, 1e-6)
        norm_p = max(1.0 - math.exp(-beta_p_ref * dm_span), 1e-12)
        p_comp = np.maximum(w_p_cond_ref[c_all], 1e-30)

        rho_sum = np.zeros(N_pool, dtype=np.float64)
        for snap in batch_snapshots:
            # 1. Level-0 epistemic ratio q_ep_t / p_ep
            lr_ep = -0.5 * ((th_all - snap["mu_ep"]) ** 2 - th_all ** 2) / s2_ep
            r_ep = (1.0 - cfg.defensive_eps) * np.exp(np.clip(lr_ep, -50.0, 50.0)) + cfg.defensive_eps

            # 2. Level-1 component ratio w_q_t[c] / w_p[c] (exact cancellation of f_c(x, depth | c) via A6!)
            r_comp = np.maximum(snap["w_q_cond"][c_all], 1e-30) / p_comp

            # 3. Level-1 magnitude ratio q_mag_t(M) / p_mag(M)
            bq = snap["beta_q"]
            norm_q = max(1.0 - math.exp(-bq * dm_span), 1e-12)
            r_mag = ((bq / norm_q) / (beta_p_ref / norm_p)) * np.exp(np.clip((beta_p_ref - bq) * (m_all - m_lower_ref), -40.0, 40.0))

            # 4. Level-2 joint (eps, z_gm) Girsanov mixture ratio conditioned on batch-t jepa_fine
            ctx_t = np.column_stack([
                (m_all - 5.0) / 1.5,
                (np.log(np.maximum(rh_all, 1.0)) - 3.2) / 1.0,
                th_all / max(cfg.sigma_epistemic, 1e-4),
                np.tile(snap["z_coarse"], (N_pool, 1)),
            ])
            zf_t = np.tanh(ctx_t @ snap["jepa_fine_ctx_w"] + snap["jepa_fine_ctx_b"])
            rd_t = zf_t @ snap["W_tilt"] + snap["b_tilt"][None, :]
            d_ep_t = np.clip(rd_t[:, 0], -cfg.max_eps_tilt, cfg.max_eps_tilt)
            d_z_t = np.zeros((N_pool, k_gm), dtype=np.float64)
            d_z_t[:, :k_tilt] = np.clip(rd_t[:, 1:], -cfg.max_zgm_tilt, cfg.max_zgm_tilt)
            dj_t = np.column_stack([d_ep_t, d_z_t])
            lr_j = np.sum(dj_t * (zj_all - 0.5 * dj_t), axis=1)
            r_joint = (1.0 - cfg.defensive_eps) * np.exp(np.clip(lr_j, -50.0, 50.0)) + cfg.defensive_eps

            rho_sum += r_ep * r_comp * r_mag * r_joint

        iw_final = T_batches / np.maximum(rho_sum, 1e-30)
    else:
        iw_final = np.concatenate(all_iw_per_batch)

    total_draws = cfg.batch_size * cfg.n_batches
    warmup_lf_draws = cfg.batch_size * cfg.n_warmup_lf_batches
    total_cost = (
        (total_draws + warmup_lf_draws) * l3_eval.FIDELITY_COST_UNITS[lf_level]
        + hf_calls * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]
    )

    q_bound_all = np.concatenate(all_q_bound) if all_q_bound else None
    report = estimate_mfis_tail_risk(
        y_lf=np.concatenate(all_y_lf),
        y_hf=np.concatenate(all_y_hf),
        hf_queried=np.concatenate(all_xi),
        p_hf=np.concatenate(all_p_hf),
        weights=iw_final,
        collapsed_hf=np.concatenate(all_coll_hf),
        p_collapse_lf=np.concatenate(all_p_coll_lf),
        alpha=cfg.alpha,
        apply_psis=cfg.apply_psis,
        compute_cost_units=total_cost,
        seed=cfg.seed + 300,
        analytic_w_max=w_max_analytic,
        q_err_bound=q_bound_all,
    )
    tier_a_all = np.concatenate(all_tier_a)
    return {
        "name": "4-Level H-JEPA + SeisGNO MFIS" if use_seisgno else "4-Level H-JEPA + MFIS",
        "report": report,
        "hf_calls": hf_calls,
        "total_draws": total_draws,
        "hf_query_fraction": hf_calls / max(total_draws, 1),
        "tier_a_fraction": float(np.mean(tier_a_all)),
        "final_mu_ep": mu_ep,
        "final_mag_tilt": mag_tilt,
        "mean_zgm_tilt_norm": float(np.mean(delta_zgm_norms)),
        "analytic_w_max": w_max_analytic,
        "weights": iw_final,
    }
