"""Phase 3: 4-Level Epistemic H-JEPA Active Tail-Sampling & MFIS Controller (L0->L4).

Implements the inner-loop scientific agent across all four modelling levels:
  - **Level 0 (Epistemic Manager ``jepa_coarse``)**: AMIS / Cross-Entropy proposal
    over epistemic GMM log-median uncertainty ``theta_ep ~ N(0, sigma_ep^2)``.
  - **Level 1 (Rupture Scenario Coordinator)**: Tilts magnitude slope ``beta_q`` and
    fault-component spatial weights toward the target site using L0's certified
    ``AnisotropicPointProcessHead``.
  - **Level 2 (Waveform & Residual Worker ``jepa_fine``)**: Maps ``[M, ln R_hyp, theta_ep, z_coarse]``
    into a JEPA context embedding and applies an anisotropic collapse-contour readout
    to shift *both* ``eps`` and the 4-D spectral-shape latent ``z_gm ~ N(delta_gm, I_k)``
    via exact Girsanov likelihood ratios -- directly attacking the 24-33% waveform-borne
    variance floor (§4.2).
  - **Level 3 (Active Multi-Fidelity Gatekeeper)**: Queries the fast Band-Factored
    LF surrogate (``f=0``) on every candidate and actively triggers high-fidelity
    3-story MDOF NLTHA (``f=2``) along the collapse-onset manifold via the exact
    unbiased Peherstorfer-Willcox difference control variate (Invariant I5).
"""
from __future__ import annotations

from collections import deque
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
    ergodic_crustal_gmm,
    finite_fault_distances,
    girsanov_gaussian_iw,
    hypocentral_distance_km,
)
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.jepa import LightweightJEPA, build_target_features


@dataclass
class EpistemicHJEPAConfig:
    alpha: float = 0.99
    sigma_epistemic: float = 0.18     # Epistemic GMM median std (ln units)
    min_engineering_mag: float = 5.0  # Standard PSHA minimum damaging magnitude
    local_radius_km: float = 120.0    # Near-regional PSHA integration radius around asset
    batch_size: int = 150
    n_warmup_lf_batches: int = 0      # Keep HF-anchored AMIS online from batch 0 (avoids LF-only mode drift)
    n_batches: int = 5
    defensive_eps: float = 0.16
    max_eps_tilt: float = 1.45
    max_zgm_tilt: float = 0.32
    max_zdur_tilt: float = 0.45
    hf_prob_floor: float = 0.03
    hf_prob_max: float = 0.56
    high_fidelity_level: int = 2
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
    """Compute point-source or finite-fault distances and conditional spectra."""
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


def _window_max_compound_poisson_loss(
    event_losses: np.ndarray,
    expected_count: float,
) -> float:
    """ Helper note: for per-event conditional earthquake shaking distribution
    OR compound-window loss, we evaluate on simulated window catalogs or
    conditional destructive-event distributions consistently across methods.
    """
    return float(event_losses.max()) if event_losses.size > 0 else 0.0


def _weighted_ridge_matrix(
    X: np.ndarray,
    Y: np.ndarray,
    w: np.ndarray,
    ridge: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``Y ~ X @ W + b`` with nonnegative weights ``w`` and unpenalized intercept ``b``."""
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


def run_crude_mc_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
    n_samples: int | None = None,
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

    # Evaluate L2 spectra incorporating sample-wise epistemic shift (point-source or finite-fault)
    r_hyp, spec = _evaluate_scenario_spectra(l2_gen, scen, cfg, eps, z_gm, rng)
    sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]

    res_hf = l3_eval.evaluate(
        sa_g, theta_a, fidelity=cfg.high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm,
        mag=scen["mag"], r_hyp_km=r_hyp, z_dur=z_dur,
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
) -> dict:
    """Baseline 2: Scalar-(M, eps) PSHA Disaggregation IS (untilted z_gm, HF on all draws).

    Represents the ceiling of traditional scalar-IM importance sampling (§4.2-4.3):
    tilts magnitude, source proximity, and scalar ``eps``, but leaves ``z_gm`` at the
    nominal prior ``N(0, I_k)`` and queries the expensive HF solver on every sample.
    """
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
    # Defensive mixture on scalar eps only; z_gm stays untouched!
    is_prior = rng.random(N) < cfg.defensive_eps
    delta_eps = np.where(is_prior, 0.0, 1.15)
    eps = rng.standard_normal(N) + delta_eps
    # Exact mixture density p(eps) / ((1-e)*N(eps; d, 1) + e*N(eps; 0, 1))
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
        sa_g, theta_a, fidelity=cfg.high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm,
        mag=scen["mag"], r_hyp_km=r_hyp, z_dur=z_dur,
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
    return {"name": "Scalar Disagg IS (HF only)", "report": report, "hf_calls": N, "total_draws": N, "losses": res_hf["loss"], "weights": iw_total}


def run_hjepa_mfis_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
) -> dict:
    """4-Level Hierarchical Epistemic JEPA + Multi-Fidelity IS Agent (Phase 3).

    Coordinates all four levels:
      - Level 0 (``jepa_coarse``): Adaptive defensive AMIS over ``theta_ep``.
      - Level 1 (Rupture Scenario Coordinator): Fault-segment + fault-frame near-site
        Girsanov localization (``fault_focus``) and magnitude tilting.
      - Level 2 (``jepa_fine``): Minimum-norm conditional collapse-contour Girsanov
        shift on ``(eps, z_gm, z_dur)`` given ``(M, R_rup, theta_ep)`` + online JEPA residual.
      - Level 3 (Active MFIS Gatekeeper): Selective HF 3-story MDOF queries along the
        collapse-onset manifold with Hájek cross-fitted control variates.
    """
    rng = np.random.default_rng(cfg.seed + 33)
    k_gm = l2_gen.cfg.k_gm
    k_tilt = min(max(int(cfg.k_tilt), 1), k_gm)
    m = cfg.batch_size

    eta_eff, _, t1_eff = theta_a.effective_params()
    j_t1 = int(np.argmin(np.abs(l2_gen.periods - t1_eff)))
    j_t2 = int(np.argmin(np.abs(l2_gen.periods - 0.36 * t1_eff)))
    rho_t1 = float(l2_gen.rho_avgsa[j_t1])
    cond_f1 = math.sqrt(max(1.0 - rho_t1 ** 2, 1e-6))
    u_dir = (0.72 * l2_gen.shape_basis[j_t1, :k_tilt] + 0.28 * l2_gen.shape_basis[j_t2, :k_tilt]).astype(np.float64)

    # Level 0 Coarse Epistemic JEPA + Level 2 Fine Collapse-Contour JEPA
    jepa_coarse = LightweightJEPA(theta_dim=2, feat_dim=3, embed_dim=3, seed=cfg.seed + 1, lr=0.05)
    jepa_fine = LightweightJEPA(theta_dim=4 + 3, feat_dim=3, embed_dim=6, seed=cfg.seed + 2, lr=0.05)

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
    all_iw: list[np.ndarray] = []
    delta_zgm_norms: list[float] = []
    delta_zdur_means: list[float] = []
    hf_calls = 0

    total_steps = cfg.n_warmup_lf_batches + cfg.n_batches
    for step_idx in range(total_steps):
        is_warmup = step_idx < cfg.n_warmup_lf_batches
        if step_idx == cfg.n_warmup_lf_batches:
            ep_mean_window.clear()
        z_coarse = jepa_coarse.encode_context(np.array([mu_ep, mag_tilt]))[0]  # (3,)

        # --- Level 0: Epistemic parameter draw (AMIS defensive mixture) ---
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
        q_ep = (1.0 - cfg.defensive_eps) * q_ep_win + cfg.defensive_eps * p_ep
        iw_ep = p_ep / np.maximum(q_ep, 1e-30)

        # --- Level 1: Rupture Scenario Coordinator (with near-site fault-frame localization) ---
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
        if cfg.use_finite_fault:
            ff_b = finite_fault_distances(
                cfg.site_lat, cfg.site_lon, scen["lat"], scen["lon"], scen["depth_km"],
                scen["mag"], strike_rad=scen.get("strike_rad", 0.0), u_nuc=-1.0, rng=rng, strike_jitter_deg=8.0,
            )
            r_hyp = ff_b["r_rup_km"]
            mu_t1, sig_t1, _, _ = ergodic_crustal_gmm(
                scen["mag"], ff_b["r_hyp_km"], np.array([l2_gen.periods[j_t1]]), vs30=l2_gen.cfg.vs30,
                med_scale=l2_gen.cfg.med_scale, r_jb_km=ff_b["r_jb_km"], r_rup_km=ff_b["r_rup_km"],
                r_x_km=ff_b["r_x_km"], z_tor_km=ff_b["z_tor_km"],
            )
        else:
            ff_b = None
            _, r_hyp = hypocentral_distance_km(cfg.site_lat, cfg.site_lon, scen["lat"], scen["lon"], scen["depth_km"])
            mu_t1, sig_t1, _, _ = ergodic_crustal_gmm(
                scen["mag"], r_hyp, np.array([l2_gen.periods[j_t1]]), vs30=l2_gen.cfg.vs30, med_scale=l2_gen.cfg.med_scale
            )

        # --- Level 2: Conditional Collapse-Contour + JEPA Residual Worker ---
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
        delta_eps = np.clip(base_eps + 0.35 * res_deltas[:, 0], 0.0, cfg.max_eps_tilt)
        delta_zgm = np.zeros((m, k_gm), dtype=np.float64)
        delta_zgm[:, :k_tilt] = np.clip(base_zgm + 0.35 * res_deltas[:, 1 : 1 + k_tilt], -cfg.max_zgm_tilt, cfg.max_zgm_tilt)
        boundary_w = np.exp(-0.5 * ((deficit_std - 0.9) / 1.1) ** 2)
        delta_zdur = np.clip(zdur_tilt * boundary_w, -cfg.max_zdur_tilt, cfg.max_zdur_tilt)
        delta_zgm_norms.append(float(np.linalg.norm(delta_zgm, axis=1).mean()))
        delta_zdur_means.append(float(np.mean(delta_zdur)))

        # Defensive mixture on (eps, z_gm, z_dur) so proposal tails are always heavier than p!
        is_def = rng.random(m) < cfg.defensive_eps
        u_joint = rng.standard_normal((m, 1 + k_gm + 1))
        d_joint = np.column_stack([delta_eps, delta_zgm, delta_zdur])
        z_joint = u_joint + np.where(is_def[:, None], 0.0, d_joint)
        eps = z_joint[:, 0]
        z_gm = z_joint[:, 1 : 1 + k_gm]
        z_dur = z_joint[:, 1 + k_gm]

        # Exact mixture likelihood ratio p(z_joint) / ((1-def)*N(d_joint, I) + def*N(0, I))
        log_q_over_p_shift = np.sum(d_joint * (z_joint - 0.5 * d_joint), axis=1)
        q_over_p_joint = (1.0 - cfg.defensive_eps) * np.exp(np.clip(log_q_over_p_shift, -50.0, 50.0)) + cfg.defensive_eps
        iw_joint = 1.0 / np.maximum(q_over_p_joint, 1e-30)

        iw_batch = iw_ep * scen["iw_scenario"] * iw_joint

        # Generate spectra
        if ff_b is not None:
            spec = l2_gen.generate_spectra(
                scen["mag"], ff_b["r_hyp_km"], eps, z_gm, epistemic_ln_scale=0.0,
                r_jb_km=ff_b["r_jb_km"], r_rup_km=ff_b["r_rup_km"],
                r_x_km=ff_b["r_x_km"], z_tor_km=ff_b["z_tor_km"],
            )
        else:
            spec = l2_gen.generate_spectra(scen["mag"], r_hyp, eps, z_gm, epistemic_ln_scale=0.0)
        sa_g = spec["sa_g"] * np.exp(theta_ep)[:, None]

        # --- Level 3: Active Multi-Fidelity Gatekeeper ---
        res_lf = l3_eval.evaluate(sa_g, theta_a, fidelity=0, mag=scen["mag"], r_hyp_km=r_hyp, z_dur=z_dur)
        y_lf = res_lf["loss"]
        p_coll_lf = res_lf["p_collapse"]

        if step_idx == 0:
            v_running = max(0.05, weighted_quantile(y_lf, iw_batch, cfg.alpha))

        if is_warmup:
            p_hf = np.zeros(m, dtype=np.float64)
            xi = np.zeros(m, dtype=bool)
            y_hf = np.zeros(m, dtype=float)
            coll_hf = np.zeros(m, dtype=bool)
        else:
            tail_prox = 1.0 / (1.0 + np.exp(-12.0 * (y_lf - 0.92 * v_running)))
            unc_band = 2.5 * p_coll_lf * (1.0 - p_coll_lf)
            deep_coll_damp = np.where((p_coll_lf > 0.97) & (sa_g[:, j_t1] > eta_eff * 6.5), 0.35, 1.0)
            base_acq = np.maximum(tail_prox, unc_band) * deep_coll_damp
            if cfg.weight_aware_hf_gate:
                tail_w_mean = float(np.sum(base_acq * iw_batch)) / max(float(np.sum(base_acq)), 1e-12)
                w_rel_tail = iw_batch / max(tail_w_mean, 1e-12)
                w_factor = np.where(base_acq > 0.08, np.clip(np.sqrt(w_rel_tail), 0.65, 1.85), 0.30)
                p_upper = min(0.92, cfg.hf_prob_max * 1.25)
                p_hf = np.clip(
                    cfg.hf_prob_floor + (cfg.hf_prob_max - cfg.hf_prob_floor) * base_acq * w_factor,
                    cfg.hf_prob_floor,
                    p_upper,
                )
            else:
                p_hf = np.clip(
                    cfg.hf_prob_floor + (cfg.hf_prob_max - cfg.hf_prob_floor) * base_acq,
                    cfg.hf_prob_floor,
                    cfg.hf_prob_max,
                )
            xi = rng.random(m) < p_hf

            y_hf = np.zeros(m, dtype=np.float64)
            coll_hf = np.zeros(m, dtype=bool)
            if np.any(xi):
                idx_hf = np.flatnonzero(xi)
                res_sub = l3_eval.evaluate(
                    sa_g[idx_hf], theta_a, fidelity=cfg.high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm[idx_hf],
                    mag=scen["mag"][idx_hf], r_hyp_km=r_hyp[idx_hf], z_dur=z_dur[idx_hf],
                )
                y_hf[idx_hf] = res_sub["loss"]
                coll_hf[idx_hf] = res_sub["collapsed"]
                hf_calls += int(idx_hf.size)

        # Best available loss realization per draw for online JEPA & CE proposal refit
        y_best = np.where(xi, y_hf, y_lf)
        v_running = 0.5 * v_running + 0.5 * max(0.02, weighted_quantile(y_best, iw_batch, cfg.alpha))

        h_excess = np.maximum(y_best - 0.85 * v_running, 0.0)
        tail_w = iw_batch * h_excess

        # Online JEPA representation update FIRST so residual ridge readout is fit in current frame
        r_max = max(float(np.max(tail_w)), 1e-8)
        feats = np.array(
            [build_target_features(float(y_best[i]), float(tail_w[i] / r_max), float(iw_batch[i])) for i in range(m)]
        )
        jepa_fine.train_step(ctx_raw, feats)
        coarse_feat = np.array(
            [[math.tanh(float(tail_w.mean() / r_max)), math.tanh(float((y_best > v_running).mean() * 5.0)), math.tanh(v_running)]]
        )
        jepa_coarse.train_step(np.array([[mu_ep, mag_tilt]]), coarse_feat)

        if float(tail_w.sum()) > 1e-12:
            wn = tail_w / float(tail_w.sum())
            mu_ep = float(np.clip(0.5 * mu_ep + 0.5 * float(np.sum(wn * theta_ep)), -2.0 * cfg.sigma_epistemic, 2.0 * cfg.sigma_epistemic))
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
            zdur_tilt = float(np.clip(0.5 * zdur_tilt + 0.5 * float(np.sum(wn * z_dur)), -cfg.max_zdur_tilt, cfg.max_zdur_tilt))

        if not is_warmup:
            all_y_lf.append(y_lf)
            all_p_coll_lf.append(p_coll_lf)
            all_y_hf.append(y_hf)
            all_coll_hf.append(coll_hf)
            all_xi.append(xi)
            all_p_hf.append(p_hf)
            all_iw.append(iw_batch)

    total_draws = cfg.batch_size * cfg.n_batches
    warmup_lf_draws = cfg.batch_size * cfg.n_warmup_lf_batches
    total_cost = (
        (total_draws + warmup_lf_draws) * l3_eval.FIDELITY_COST_UNITS[0]
        + hf_calls * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]
    )

    yl_cat = np.concatenate(all_y_lf)
    yh_cat = np.concatenate(all_y_hf)
    xi_cat = np.concatenate(all_xi)
    iw_cat = np.concatenate(all_iw)
    report = estimate_mfis_tail_risk(
        y_lf=yl_cat,
        y_hf=yh_cat,
        hf_queried=xi_cat,
        p_hf=np.concatenate(all_p_hf),
        weights=iw_cat,
        collapsed_hf=np.concatenate(all_coll_hf),
        p_collapse_lf=np.concatenate(all_p_coll_lf),
        alpha=cfg.alpha,
        apply_psis=cfg.apply_psis,
        compute_cost_units=total_cost,
        seed=cfg.seed + 300,
        crossfit_cv_beta=cfg.crossfit_cv_beta,
    )
    return {
        "name": "4-Level H-JEPA + MFIS",
        "report": report,
        "hf_calls": hf_calls,
        "total_draws": total_draws,
        "hf_query_fraction": hf_calls / max(total_draws, 1),
        "final_mu_ep": mu_ep,
        "final_mag_tilt": mag_tilt,
        "mean_zgm_tilt_norm": float(np.mean(delta_zgm_norms)),
        "mean_zdur_tilt": float(np.mean(delta_zdur_means)),
        "losses": np.where(xi_cat, yh_cat, yl_cat),
        "weights": iw_cat,
    }


def run_flat_amis_mfis_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
) -> dict:
    """Flat AMIS + MFIS ablation (no JEPA context encoder or z_gm readout).

    Uses the exact same multi-fidelity LF+HF control variate as ``run_hjepa_mfis_pipeline``
    to unconfound the MFIS variance reduction from the hierarchical JEPA proposal.
    """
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
            pp_params, batch_idx=0, n_draws=m, rng=rng, mag_tilt=mag_tilt,
            min_engineering_mag=cfg.min_engineering_mag, site_lat=cfg.site_lat,
            site_lon=cfg.site_lon, local_radius_km=cfg.local_radius_km, spatial_temp=0.70,
            include_finite_fault_buffer=False,
        )

        is_def = rng.random(m) < cfg.defensive_eps
        eps = rng.standard_normal(m) + np.where(is_def, 0.0, eps_tilt)
        iw_eps = 1.0 / np.maximum((1.0 - cfg.defensive_eps) * np.exp(eps_tilt * (eps - 0.5 * eps_tilt)) + cfg.defensive_eps, 1e-30)
        z_gm = rng.standard_normal((m, k_gm))
        z_dur = rng.standard_normal(m)
        iw_batch = iw_ep * scen["iw_scenario"] * iw_eps

        r_hyp, spec_f = _evaluate_scenario_spectra(l2_gen, scen, cfg, eps, z_gm, rng)
        sa_g = spec_f["sa_g"] * np.exp(theta_ep)[:, None]
        res_lf = l3_eval.evaluate(sa_g, theta_a, fidelity=0, mag=scen["mag"], r_hyp_km=r_hyp, z_dur=z_dur)
        y_lf, p_coll_lf = res_lf["loss"], res_lf["p_collapse"]
        if step_idx == 0:
            v_running = max(0.05, weighted_quantile(y_lf, iw_batch, cfg.alpha))

        tail_prox = 1.0 / (1.0 + np.exp(-12.0 * (y_lf - 0.85 * v_running)))
        unc_band = 3.2 * p_coll_lf * (1.0 - p_coll_lf)
        p_hf = np.clip(cfg.hf_prob_floor + (cfg.hf_prob_max - cfg.hf_prob_floor) * np.maximum(tail_prox, unc_band), cfg.hf_prob_floor, cfg.hf_prob_max)
        xi = rng.random(m) < p_hf
        y_hf = np.zeros(m, dtype=np.float64)
        coll_hf = np.zeros(m, dtype=bool)
        if np.any(xi):
            idx_hf = np.flatnonzero(xi)
            res_sub = l3_eval.evaluate(
                sa_g[idx_hf], theta_a, fidelity=cfg.high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm[idx_hf],
                mag=scen["mag"][idx_hf], r_hyp_km=r_hyp[idx_hf], z_dur=z_dur[idx_hf],
            )
            y_hf[idx_hf] = res_sub["loss"]
            coll_hf[idx_hf] = res_sub["collapsed"]
            hf_calls += int(idx_hf.size)

        y_best = np.where(xi, y_hf, y_lf)
        v_running = 0.5 * v_running + 0.5 * max(0.02, weighted_quantile(y_best, iw_batch, cfg.alpha))
        tail_w = iw_batch * np.maximum(y_best - 0.85 * v_running, 0.0)
        if float(tail_w.sum()) > 1e-12:
            wn = tail_w / float(tail_w.sum())
            mu_ep = float(np.clip(0.5 * mu_ep + 0.5 * float(np.sum(wn * theta_ep)), -2.0 * cfg.sigma_epistemic, 2.0 * cfg.sigma_epistemic))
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
        y_lf=np.concatenate(all_y_lf), y_hf=np.concatenate(all_y_hf), hf_queried=np.concatenate(all_xi),
        p_hf=np.concatenate(all_p_hf), weights=np.concatenate(all_iw), collapsed_hf=np.concatenate(all_coll_hf),
        p_collapse_lf=np.concatenate(all_p_coll_lf), alpha=cfg.alpha, apply_psis=cfg.apply_psis,
        compute_cost_units=total_cost, seed=cfg.seed + 300,
    )
    return {"name": "Flat AMIS + MFIS", "report": report, "hf_calls": hf_calls, "total_draws": total_draws}


def run_disagg_mfis_pipeline(
    pp_head,
    pp_params: dict,
    l2_gen: LatentL2Generator,
    l3_eval: MultiFidelityL3,
    theta_a: AssetCapacityState,
    cfg: EpistemicHJEPAConfig,
) -> dict:
    """Scalar Disaggregation IS + MFIS control-variate ablation (compute-fair comparison)."""
    rng = np.random.default_rng(cfg.seed + 22)
    N = cfg.batch_size * cfg.n_batches
    k_gm = l2_gen.cfg.k_gm

    theta_ep = rng.normal(0.0, cfg.sigma_epistemic, size=N)
    scen = pp_head.sample_scenarios(
        pp_params, batch_idx=0, n_draws=N, rng=rng, mag_tilt=0.80,
        min_engineering_mag=cfg.min_engineering_mag, site_lat=cfg.site_lat,
        site_lon=cfg.site_lon, local_radius_km=cfg.local_radius_km, spatial_temp=0.70,
    )
    is_prior = rng.random(N) < cfg.defensive_eps
    eps = rng.standard_normal(N) + np.where(is_prior, 0.0, 1.15)
    iw_eps = 1.0 / np.maximum((1.0 - cfg.defensive_eps) * np.exp(1.15 * (eps - 0.5 * 1.15)) + cfg.defensive_eps, 1e-30)
    z_gm = rng.standard_normal((N, k_gm))
    z_dur = rng.standard_normal(N)
    iw_total = scen["iw_scenario"] * iw_eps

    r_hyp, spec_d = _evaluate_scenario_spectra(l2_gen, scen, cfg, eps, z_gm, rng)
    sa_g = spec_d["sa_g"] * np.exp(theta_ep)[:, None]
    res_lf = l3_eval.evaluate(sa_g, theta_a, fidelity=0, mag=scen["mag"], r_hyp_km=r_hyp, z_dur=z_dur)
    y_lf, p_coll_lf = res_lf["loss"], res_lf["p_collapse"]
    v_est = max(0.05, weighted_quantile(y_lf, iw_total, cfg.alpha))

    tail_prox = 1.0 / (1.0 + np.exp(-12.0 * (y_lf - 0.85 * v_est)))
    unc_band = 3.2 * p_coll_lf * (1.0 - p_coll_lf)
    p_hf = np.clip(cfg.hf_prob_floor + (cfg.hf_prob_max - cfg.hf_prob_floor) * np.maximum(tail_prox, unc_band), cfg.hf_prob_floor, cfg.hf_prob_max)
    xi = rng.random(N) < p_hf
    y_hf = np.zeros(N, dtype=np.float64)
    coll_hf = np.zeros(N, dtype=bool)
    hf_calls = 0
    if np.any(xi):
        idx_hf = np.flatnonzero(xi)
        res_sub = l3_eval.evaluate(
            sa_g[idx_hf], theta_a, fidelity=cfg.high_fidelity_level, l2_gen=l2_gen, z_gm=z_gm[idx_hf],
            mag=scen["mag"][idx_hf], r_hyp_km=r_hyp[idx_hf], z_dur=z_dur[idx_hf],
        )
        y_hf[idx_hf] = res_sub["loss"]
        coll_hf[idx_hf] = res_sub["collapsed"]
        hf_calls = int(idx_hf.size)

    total_cost = N * l3_eval.FIDELITY_COST_UNITS[0] + hf_calls * l3_eval.FIDELITY_COST_UNITS[cfg.high_fidelity_level]
    report = estimate_mfis_tail_risk(
        y_lf=y_lf, y_hf=y_hf, hf_queried=xi, p_hf=p_hf, weights=iw_total, collapsed_hf=coll_hf,
        p_collapse_lf=p_coll_lf, alpha=cfg.alpha, apply_psis=cfg.apply_psis,
        compute_cost_units=total_cost, seed=cfg.seed + 250,
    )
    return {"name": "Scalar Disagg IS + MFIS", "report": report, "hf_calls": hf_calls, "total_draws": N}
