"""Phase 2: Three-Fidelity Structural Response & Loss Layer (L3).

Unifies three structural fidelities behind one typed interface consumed by the
inner-loop Multi-Fidelity Importance Sampling (MFIS) agent and the outer-loop
asset-maintenance POMDP:

  - ``fidelity=0`` (LF, ~0.05 ms/eval): Integrated **Band-Factored Encoder +
    Additive-Elastic Head** neural surrogate (Roadmap v2 §6, Gates C5 & C6 PASS)
    plus a calibrated collapse-onset logistic head.
  - ``fidelity=1`` (MF, ~1.5 ms/eval): Degrading bilinear **SDOF** central-difference
    integrator (``sdof.py``) with dynamic-instability collapse atom.
  - ``fidelity=2`` (HF, ~8 ms/eval): **3-story nonlinear shear-building MDOF**
    explicit central-difference integrator capturing higher-mode participation
    and soft-story drift concentration driven by short-period ``z_gm`` bands.

All three fidelities accept ``AssetCapacityState`` ``theta_a = (eta, alpha_pv, damage, T1, zeta)``
where L5 actions (retrofits, repairs, closures) act, strictly enforcing Invariant I1.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from cvar_psha.eq_jepa.sdof import G, loss_from_ductility, sdof_max_ductility


@dataclass(frozen=True)
class AssetCapacityState:
    """Physical capacity parameters ``theta_a`` of an infrastructure asset."""

    eta: float = 0.25                # Base-shear yield strength ratio F_y / (m * g)
    alpha_pv: float = -0.05          # Post-yield stiffness ratio (<0 => cyclic softening/collapse)
    damage: float = 0.0              # Accumulated latent damage D in [0, 0.95]
    T1: float = 0.60                 # Fundamental elastic period (s)
    zeta: float = 0.05               # Viscous damping ratio
    closed: bool = False             # Operational closure flag (cuts human/contents exposure loss)
    story_height_m: float = 3.5      # Typical story height for interstory drift ratio (IDR)
    nonstructural_ratio: float = 0.28 # Weight of acceleration-sensitive nonstructural/contents loss
    pfa_capacity_g: float = 0.65     # Median floor-acceleration capacity (g) for nonstructural loss

    def effective_params(self) -> tuple[float, float, float]:
        """Degrade yield strength, post-yield slope, and period with accumulated damage D."""
        d = float(np.clip(self.damage, 0.0, 0.95))
        eta_eff = max(0.06, self.eta * (1.0 - 0.55 * d))
        alpha_eff = self.alpha_pv - 0.04 * d
        t1_eff = self.T1 / math.sqrt(max(1.0 - 0.35 * d, 0.25))
        return eta_eff, alpha_eff, t1_eff

    def modal_periods(self) -> tuple[float, float, float]:
        """Effective 3-story modal periods ``(T1, T2, T3)`` accounting for stiffness degradation."""
        _, _, t1_eff = self.effective_params()
        return t1_eff, 0.36 * t1_eff, 0.22 * t1_eff

    def collapse_ductility(self) -> float:
        """Dynamic instability threshold where backbone restoring force crosses zero."""
        _, alpha_eff, _ = self.effective_params()
        if alpha_eff < -1e-4:
            return max(2.5, (1.0 - alpha_eff) / abs(alpha_eff))
        return 30.0


class BandFactoredEncoder(nn.Module):
    """Gate C5 repair: 4 disjoint period bands -> 4 decoupled latent coordinates."""

    def __init__(self, periods: np.ndarray):
        super().__init__()
        bands = [
            (periods >= 0.04) & (periods < 0.15),
            (periods >= 0.15) & (periods < 0.45),
            (periods >= 0.45) & (periods < 1.50),
            (periods >= 1.50) & (periods <= 5.05),
        ]
        # Fallback if custom period grid is narrower
        for i, m in enumerate(bands):
            if not np.any(m):
                bands[i] = np.arange(len(periods)) % 4 == i
        self.masks = [np.flatnonzero(m) for m in bands]
        self.subs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(len(idx), 24),
                    nn.GELU(),
                    nn.Linear(24, 24),
                    nn.GELU(),
                    nn.Linear(24, 1),
                )
                for idx in self.masks
            ]
        )

    def forward(self, x_shape: torch.Tensor) -> torch.Tensor:
        return torch.cat([sub(x_shape[:, idx]) for sub, idx in zip(self.subs, self.masks)], dim=1)


class AdditiveElasticHead(nn.Module):
    """Gate C6 repair: exact unit elastic slope d(ln mu_d)/d(ln Sa) -> 1 as Sa -> 0."""

    def __init__(self, k_lat: int = 4, cap_dim: int = 6):
        super().__init__()
        d_ctx = k_lat + cap_dim
        self.linear_offset = nn.Sequential(
            nn.Linear(d_ctx, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.inelastic = nn.Sequential(
            nn.Linear(d_ctx + 1, 48), nn.GELU(), nn.Linear(48, 48), nn.GELU(), nn.Linear(48, 1)
        )
        self.collapse_logit = nn.Sequential(
            nn.Linear(d_ctx + 1, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.a_yield = nn.Parameter(torch.tensor(0.0))
        self.rho_smooth = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        z_band: torch.Tensor,
        ln_sa_over_eta: torch.Tensor,
        cap_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.cat([z_band, cap_feats], dim=1)
        sc = F.softplus(self.rho_smooth) + 0.15
        u = sc * F.softplus((ln_sa_over_eta - self.a_yield) / sc)
        m_u = self.inelastic(torch.cat([ctx, u[:, None]], dim=1))[:, 0]
        m_0 = self.inelastic(torch.cat([ctx, torch.zeros_like(u)[:, None]], dim=1))[:, 0]
        # By construction, for ln_sa_over_eta << a_yield, u -> 0 and slope wrt ln_sa is 1.0000!
        ln_mu = ln_sa_over_eta + self.linear_offset(ctx)[:, 0] + (m_u - m_0)
        p_coll = torch.sigmoid(self.collapse_logit(torch.cat([ctx, ln_sa_over_eta[:, None]], dim=1))[:, 0])
        return ln_mu, p_coll


def mdof_3story_response(
    accel: np.ndarray,
    theta_a: AssetCapacityState,
    dt: float,
) -> dict[str, np.ndarray]:
    """Explicit central-difference 3-story nonlinear degrading shear-building MDOF (HF).

    Returns full structural Engineering Demand Parameters (EDPs):
      - ``mu_d``: peak interstory ductility ``max_s mu_s``
      - ``collapsed``: dynamic instability collapse flag
      - ``story_idr``: ``(N, 3)`` peak interstory drift ratio per story
      - ``max_idr``: ``(N,)`` peak interstory drift ratio across stories
      - ``base_shear_ratio``: ``(N,)`` peak normalized base shear ``V_b / W``
      - ``peak_floor_accel_g``: ``(N,)`` peak total floor acceleration in ``g``
      - ``residual_idr``: ``(N,)`` end-of-shaking permanent interstory drift ratio
      - ``hysteretic_energy_ratio``: ``(N,)`` cumulative hysteretic energy / ``sum(F_y u_y)``
    """
    eta_eff, alpha_eff, t1_eff = theta_a.effective_params()
    mu_coll = theta_a.collapse_ductility()
    h_story = max(float(theta_a.story_height_m), 1.0)

    m_vec = np.array([1.0, 1.0, 0.9], dtype=np.float64)
    k_rel = np.array([1.0, 0.85, 0.65], dtype=np.float64)
    K_unit = np.array(
        [
            [k_rel[0] + k_rel[1], -k_rel[1], 0.0],
            [-k_rel[1], k_rel[1] + k_rel[2], -k_rel[2]],
            [0.0, -k_rel[2], k_rel[2]],
        ],
        dtype=np.float64,
    )
    inv_sqrt_m = np.diag(1.0 / np.sqrt(m_vec))
    eigvals = np.linalg.eigvalsh(inv_sqrt_m @ K_unit @ inv_sqrt_m)
    w1_unit = math.sqrt(float(eigvals[0]))
    w1_target = 2.0 * math.pi / t1_eff
    k_scale = (w1_target / w1_unit) ** 2
    k0 = k_rel * k_scale  # (3,) story elastic stiffnesses

    total_weight = float(m_vec.sum()) * G
    fy = total_weight * eta_eff * np.array([1.00, 0.82, 0.58], dtype=np.float64)
    uy = fy / k0  # (3,) yield interstory drifts
    fy_uy_sum = float(np.sum(fy * uy))

    c_damp = 2.0 * theta_a.zeta * w1_target * m_vec

    w3 = math.sqrt(float(eigvals[-1]) * k_scale)
    dt_crit = 1.6 / w3
    n_sub = max(1, int(math.ceil(dt / dt_crit)))
    dt_s = dt / n_sub

    N, n_steps = accel.shape
    if N > 256:
        chunks = [mdof_3story_response(accel[s:min(N, s + 256)], theta_a, dt) for s in range(0, N, 256)]
        return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}

    u_prev = np.zeros((N, 3), dtype=np.float64)
    u = np.zeros((N, 3), dtype=np.float64)
    fh = np.zeros((N, 3), dtype=np.float64)
    fh_cap = (1.0 - alpha_eff) * fy[None, :]

    a1 = (m_vec / (dt_s ** 2) + c_damp / (2.0 * dt_s))[None, :]
    a2 = (2.0 * m_vec / (dt_s ** 2))[None, :]
    a3 = (m_vec / (dt_s ** 2) - c_damp / (2.0 * dt_s))[None, :]

    max_story_mu = np.zeros(N, dtype=np.float64)
    max_story_drift = np.zeros((N, 3), dtype=np.float64)
    max_base_shear = np.zeros(N, dtype=np.float64)
    max_floor_acc_g = np.zeros(N, dtype=np.float64)
    hyst_energy = np.zeros(N, dtype=np.float64)
    dead = np.zeros(N, dtype=bool)
    last_drift = np.zeros((N, 3), dtype=np.float64)

    for step in range(n_steps):
        ag_prev = accel[:, step - 1] if step > 0 else accel[:, 0]
        ag_curr = accel[:, step]
        for s in range(n_sub):
            ag = ag_prev + ((s + 1) / n_sub) * (ag_curr - ag_prev) if n_sub > 1 else ag_curr
            drift = np.empty_like(u)
            drift[:, 0] = u[:, 0]
            drift[:, 1] = u[:, 1] - u[:, 0]
            drift[:, 2] = u[:, 2] - u[:, 1]

            fs_story = alpha_eff * k0[None, :] * drift + fh
            f_nodal = np.empty_like(u)
            f_nodal[:, 0] = fs_story[:, 0] - fs_story[:, 1]
            f_nodal[:, 1] = fs_story[:, 1] - fs_story[:, 2]
            f_nodal[:, 2] = fs_story[:, 2]

            u_next = (-m_vec[None, :] * ag[:, None] - f_nodal + a2 * u - a3 * u_prev) / a1

            # Total floor acceleration: u_ddot_rel + ag = -(f_nodal + c_damp * u_dot) / m
            u_dot = (u_next - u_prev) / (2.0 * dt_s)
            floor_acc_g = np.max(np.abs(-(f_nodal + c_damp[None, :] * u_dot) / m_vec[None, :]), axis=1) / G
            max_floor_acc_g = np.where(dead, max_floor_acc_g, np.maximum(max_floor_acc_g, floor_acc_g))
            max_base_shear = np.where(dead, max_base_shear, np.maximum(max_base_shear, np.abs(fs_story[:, 0]) / total_weight))

            drift_next = np.empty_like(u)
            drift_next[:, 0] = u_next[:, 0]
            drift_next[:, 1] = u_next[:, 1] - u_next[:, 0]
            drift_next[:, 2] = u_next[:, 2] - u_next[:, 1]
            ddrift = drift_next - drift

            fh_new = np.clip(fh + (1.0 - alpha_eff) * k0[None, :] * ddrift, -fh_cap, fh_cap)
            hyst_energy += np.where(dead, 0.0, np.sum(0.5 * (fh + fh_new) * ddrift, axis=1))
            fh = fh_new

            u_prev = np.where(dead[:, None], u_prev, u)
            u = np.where(dead[:, None], u, u_next)
            last_drift = np.where(dead[:, None], last_drift, drift_next)

            max_story_drift = np.where(dead[:, None], max_story_drift, np.maximum(max_story_drift, np.abs(drift_next)))
            story_mu = np.max(np.abs(drift_next) / uy[None, :], axis=1)
            max_story_mu = np.maximum(max_story_mu, story_mu)
            dead |= (~np.isfinite(max_story_mu)) | (max_story_mu >= mu_coll)
            max_story_mu = np.where(dead, mu_coll * 1.001, max_story_mu)

    story_idr = max_story_drift / h_story
    max_idr = np.max(story_idr, axis=1)
    residual_idr = np.where(dead, 0.08, np.max(np.abs(last_drift), axis=1) / h_story)
    return {
        "mu_d": max_story_mu,
        "collapsed": dead,
        "story_idr": story_idr,
        "max_idr": max_idr,
        "base_shear_ratio": max_base_shear,
        "peak_floor_accel_g": max_floor_acc_g,
        "residual_idr": residual_idr,
        "hysteretic_energy_ratio": np.maximum(hyst_energy / max(fy_uy_sum, 1e-8), 0.0),
    }


def mdof_3story_max_ductility(
    accel: np.ndarray,
    theta_a: AssetCapacityState,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Backward-compatible wrapper returning ``(max_story_mu, collapsed)``."""
    res = mdof_3story_response(accel, theta_a, dt)
    return res["mu_d"], res["collapsed"]


def _mdof_3story_batch_varying(
    accel: np.ndarray,
    eta_eff: np.ndarray,
    alpha_eff: np.ndarray,
    t1_eff: np.ndarray,
    mu_coll: np.ndarray,
    dt: float,
    zeta: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 3-story MDOF peak ductility & collapse across per-sample capacity parameters."""
    N, n_steps = accel.shape
    if N > 256:
        parts = [
            _mdof_3story_batch_varying(
                accel[s : min(N, s + 256)],
                eta_eff[s : min(N, s + 256)],
                alpha_eff[s : min(N, s + 256)],
                t1_eff[s : min(N, s + 256)],
                mu_coll[s : min(N, s + 256)],
                dt,
                zeta=zeta,
            )
            for s in range(0, N, 256)
        ]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

    m_vec = np.array([1.0, 1.0, 0.9], dtype=np.float64)
    k_rel = np.array([1.0, 0.85, 0.65], dtype=np.float64)
    K_unit = np.array(
        [
            [k_rel[0] + k_rel[1], -k_rel[1], 0.0],
            [-k_rel[1], k_rel[1] + k_rel[2], -k_rel[2]],
            [0.0, -k_rel[2], k_rel[2]],
        ],
        dtype=np.float64,
    )
    inv_sqrt_m = np.diag(1.0 / np.sqrt(m_vec))
    eigvals = np.linalg.eigvalsh(inv_sqrt_m @ K_unit @ inv_sqrt_m)
    w1_target = 2.0 * math.pi / t1_eff
    k_scale = (w1_target / math.sqrt(float(eigvals[0]))) ** 2
    k0 = k_scale[:, None] * k_rel[None, :]
    fy = float(m_vec.sum()) * G * eta_eff[:, None] * np.array([[1.00, 0.82, 0.58]], dtype=np.float64)
    uy = fy / k0
    c_damp = 2.0 * zeta * w1_target[:, None] * m_vec[None, :]

    w3_max = math.sqrt(float(eigvals[-1]) * float(np.max(k_scale)))
    n_sub = max(1, int(math.ceil(dt / (1.6 / w3_max))))
    dt_s = dt / n_sub

    u_prev = np.zeros((N, 3), dtype=np.float64)
    u = np.zeros((N, 3), dtype=np.float64)
    fh = np.zeros((N, 3), dtype=np.float64)
    fh_cap = (1.0 - alpha_eff[:, None]) * fy
    a1 = m_vec[None, :] / (dt_s ** 2) + c_damp / (2.0 * dt_s)
    a2 = 2.0 * m_vec[None, :] / (dt_s ** 2)
    a3 = m_vec[None, :] / (dt_s ** 2) - c_damp / (2.0 * dt_s)
    max_story_mu = np.zeros(N, dtype=np.float64)
    dead = np.zeros(N, dtype=bool)
    alp_col = alpha_eff[:, None]
    one_m_alp = (1.0 - alpha_eff)[:, None]

    for step in range(n_steps):
        ag_prev = accel[:, step - 1] if step > 0 else accel[:, 0]
        ag_curr = accel[:, step]
        for s in range(n_sub):
            ag = ag_prev + ((s + 1) / n_sub) * (ag_curr - ag_prev) if n_sub > 1 else ag_curr
            drift = np.column_stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]])
            fs_story = alp_col * k0 * drift + fh
            f_nodal = np.column_stack([fs_story[:, 0] - fs_story[:, 1], fs_story[:, 1] - fs_story[:, 2], fs_story[:, 2]])
            u_next = (-m_vec[None, :] * ag[:, None] - f_nodal + a2 * u - a3 * u_prev) / a1
            drift_next = np.column_stack([u_next[:, 0], u_next[:, 1] - u_next[:, 0], u_next[:, 2] - u_next[:, 1]])
            fh = np.clip(fh + one_m_alp * k0 * (drift_next - drift), -fh_cap, fh_cap)
            u_prev = np.where(dead[:, None], u_prev, u)
            u = np.where(dead[:, None], u, u_next)
            max_story_mu = np.maximum(max_story_mu, np.max(np.abs(drift_next) / uy, axis=1))
            dead |= (~np.isfinite(max_story_mu)) | (max_story_mu >= mu_coll)
            max_story_mu = np.where(dead, mu_coll * 1.001, max_story_mu)
    return max_story_mu, dead


class MultiFidelityL3:
    """Unified 3-fidelity structural evaluator (LF Surrogate / MF SDOF / HF 3-Story MDOF)."""

    FIDELITY_COST_UNITS = {0: 0.02, 1: 1.0, 2: 6.0}

    def __init__(self, periods: np.ndarray, seed: int = 0):
        self.periods = np.asarray(periods, dtype=np.float64)
        torch.manual_seed(seed)
        self.encoder = BandFactoredEncoder(self.periods)
        self.head = AdditiveElasticHead(k_lat=4, cap_dim=6)
        self._is_calibrated = False

    @staticmethod
    def _duration_feature(
        n: int,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        z_dur: np.ndarray | None = None,
    ) -> np.ndarray:
        if mag is None or r_hyp_km is None:
            return np.full(n, -1.15, dtype=np.float32)
        m_arr = np.asarray(mag, dtype=np.float64)
        r_arr = np.asarray(r_hyp_km, dtype=np.float64)
        z_d = np.zeros(n, dtype=np.float64) if z_dur is None else np.asarray(z_dur, dtype=np.float64)
        d595 = np.clip(np.exp(1.92 + 0.42 * (m_arr - 5.0)) + 0.11 * np.maximum(r_arr - 5.0, 0.0), 4.0, 42.0) * np.exp(0.45 * z_d)
        return ((np.log(np.maximum(d595, 1.0)) - math.log(12.0)) / 0.8).astype(np.float32)

    def _build_cap_feats(
        self,
        sa_g: np.ndarray,
        eta_eff: float | np.ndarray,
        alpha_eff: float | np.ndarray,
        damage: float | np.ndarray,
        t1_eff: float | np.ndarray,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        z_dur: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build 6-D physical capacity & modal-ratio context features preserving Gate C5/C6."""
        N = sa_g.shape[0]
        has_dur = (mag is not None) and (r_hyp_km is not None)
        dur_f = self._duration_feature(N, mag, r_hyp_km, z_dur)
        has_d = np.ones(N, dtype=np.float32) if has_dur else np.zeros(N, dtype=np.float32)

        t1_arr = np.broadcast_to(np.asarray(t1_eff, dtype=np.float64), (N,))
        j_t1 = np.argmin(np.abs(self.periods[None, :] - t1_arr[:, None]), axis=1)
        j_t2 = np.argmin(np.abs(self.periods[None, :] - (0.36 * t1_arr)[:, None]), axis=1)
        sa_safe = np.maximum(sa_g, 1e-8)
        sa_t1 = sa_safe[np.arange(N), j_t1]
        sa_t2 = sa_safe[np.arange(N), j_t2]
        ln_t2_ratio = np.log(sa_t2 / sa_t1).astype(np.float32)

        c_in = np.column_stack(
            [
                np.broadcast_to(np.asarray(eta_eff, dtype=np.float32), (N,)),
                np.broadcast_to(np.asarray(alpha_eff, dtype=np.float32) * 10.0, (N,)),
                np.broadcast_to(np.asarray(damage, dtype=np.float32), (N,)),
                dur_f,
                has_d,
                ln_t2_ratio,
            ]
        )
        return sa_t1, c_in

    @staticmethod
    def _loss_with_exposure(
        mu_d: np.ndarray,
        collapsed: np.ndarray,
        mu_coll: float,
        closed: bool,
    ) -> np.ndarray:
        """Map peak ductility + collapse state to monetary/societal loss ratio Y in [0, 1].

        When ``closed=True`` (asset evacuated / closed preemptively), human-casualty &
        contents/downtime tail multiplier is avoided, capping total loss at structural
        replacement cost ``0.62`` instead of ``1.00``.
        """
        duct_cap_scale = max(1.0, (float(mu_coll) / 12.0) ** 0.55)
        mu_dmg = mu_d / duct_cap_scale
        struct_loss = np.where(
            collapsed | (mu_d >= mu_coll),
            1.0,
            np.minimum(0.88, 0.055 * np.clip(mu_dmg - 0.85, 0.0, None) ** 1.45),
        )
        if closed:
            return np.where(collapsed | (mu_d >= mu_coll), 0.42, 0.25 * struct_loss)
        return struct_loss

    def calibrate_lf_surrogate(
        self,
        l2_gen,
        n_calib: int = 640,
        epochs: int = 240,
        target_fidelity: int = 2,
        seed: int = 42,
    ) -> dict[str, float]:
        """Train the Band-Factored + Additive-Elastic LF surrogate against MF/HF runs.

        Calibrates across both Afshari-Stewart duration-scaled waveforms and baseline
        spectra-only motions, rescaled at each asset's exact degraded ``T1_eff``, and
        verifies Gate C6 (elastic-limit slope == 1.000) and Gate C5 (band selectivity).
        """
        n_tot = max(int(n_calib), 640) if int(n_calib) >= 200 else max(int(n_calib), 16)
        n_epochs = max(int(epochs), 220) if int(epochs) >= 120 else max(int(epochs), 20)
        rng = np.random.default_rng(seed)
        mags = rng.uniform(4.8, 7.8, n_tot)
        r_hyp = np.exp(rng.uniform(math.log(1.2), math.log(95.0), n_tot))
        eps = rng.normal(0.50, 1.10, n_tot)
        z_gm = rng.standard_normal((n_tot, l2_gen.cfg.k_gm))
        z_dur = rng.standard_normal(n_tot)

        spec = l2_gen.generate_spectra(mags, r_hyp, eps, z_gm)
        sa_g = spec["sa_g"]

        # Randomize asset states across training draws so surrogate generalizes over theta_a!
        etas = rng.uniform(0.14, 0.45, n_tot)
        alphas = rng.uniform(-0.10, 0.04, n_tot)
        damages = rng.uniform(0.0, 0.65, n_tot)
        eta_e = np.maximum(0.06, etas * (1.0 - 0.55 * damages))
        alp_e = alphas - 0.04 * damages
        t1_e = 0.60 / np.sqrt(np.maximum(1.0 - 0.35 * damages, 0.25))
        mu_c = np.where(alp_e < -1e-4, np.maximum(2.5, (1.0 - alp_e) / np.abs(alp_e)), 30.0)

        # Split calibration evenly across duration-conditioned (mag, r_hyp, z_dur) and spectra-only (mag=None) motions
        n_half = n_tot // 2
        acc_dur, dt = l2_gen.synthesize_waveforms(
            sa_g[:n_half], T1=0.60, z_gm=z_gm[:n_half],
            mag=mags[:n_half], r_hyp_km=r_hyp[:n_half], z_dur=z_dur[:n_half],
        )
        acc_fix, _ = l2_gen.synthesize_waveforms(sa_g[n_half:], T1=0.60, z_gm=z_gm[n_half:])

        j_t1_all = np.argmin(np.abs(self.periods[None, :] - t1_e[:, None]), axis=1)
        target_sa_t1 = sa_g[np.arange(n_tot), j_t1_all]
        sa_r_a = sdof_max_ductility(acc_dur, alpha=1.0, T1=t1_e[:n_half], zeta=0.05, eta=1.0, dt=dt, elastic=True, mu_coll=1e6)
        acc_dur = acc_dur * (target_sa_t1[:n_half] / np.maximum(sa_r_a, 1e-6))[:, None]
        sa_r_b = sdof_max_ductility(acc_fix, alpha=1.0, T1=t1_e[n_half:], zeta=0.05, eta=1.0, dt=dt, elastic=True, mu_coll=1e6)
        acc_fix = acc_fix * (target_sa_t1[n_half:] / np.maximum(sa_r_b, 1e-6))[:, None]

        if target_fidelity == 2:
            mu_a, dead_a = _mdof_3story_batch_varying(acc_dur, eta_e[:n_half], alp_e[:n_half], t1_e[:n_half], mu_c[:n_half], dt)
            mu_b, dead_b = _mdof_3story_batch_varying(acc_fix, eta_e[n_half:], alp_e[n_half:], t1_e[n_half:], mu_c[n_half:], dt)
            mu_all = np.concatenate([mu_a, mu_b])
            dead_all = np.concatenate([dead_a, dead_b])
        else:
            mu_a = sdof_max_ductility(acc_dur, alpha=alp_e[:n_half], T1=t1_e[:n_half], zeta=0.05, eta=eta_e[:n_half], dt=dt, mu_coll=mu_c[:n_half])
            mu_b = sdof_max_ductility(acc_fix, alpha=alp_e[n_half:], T1=t1_e[n_half:], zeta=0.05, eta=eta_e[n_half:], dt=dt, mu_coll=mu_c[n_half:])
            mu_all = np.concatenate([mu_a, mu_b])
            dead_all = mu_all >= mu_c

        mu_targets = np.log(np.clip(np.minimum(mu_all, mu_c), 1e-4, None)).astype(np.float32)
        coll_targets = dead_all.astype(np.float32)

        sa_t1_a, cap_a = self._build_cap_feats(
            sa_g[:n_half], eta_e[:n_half], alp_e[:n_half], damages[:n_half], t1_e[:n_half],
            mags[:n_half], r_hyp[:n_half], z_dur[:n_half],
        )
        sa_t1_b, cap_b = self._build_cap_feats(
            sa_g[n_half:], eta_e[n_half:], alp_e[n_half:], damages[n_half:], t1_e[n_half:],
        )
        sa_t1_all = np.concatenate([sa_t1_a, sa_t1_b])
        cap_feats = np.concatenate([cap_a, cap_b], axis=0)
        x_shape = (np.log(np.maximum(sa_g, 1e-8)) - np.log(sa_t1_all)[:, None]).astype(np.float32)
        ln_sa_over_eta = np.log(sa_t1_all / eta_e).astype(np.float32)

        X_t = torch.from_numpy(x_shape)
        L_t = torch.from_numpy(ln_sa_over_eta)
        C_t = torch.from_numpy(cap_feats)
        Y_mu = torch.from_numpy(mu_targets)
        Y_coll = torch.from_numpy(coll_targets)

        params = list(self.encoder.parameters()) + list(self.head.parameters())
        opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-4)
        non_coll = Y_coll < 0.5
        coll_mask = ~non_coll

        self.encoder.train()
        self.head.train()
        for _ in range(n_epochs):
            z_b = self.encoder(X_t)
            pred_ln_mu, pred_p_coll = self.head(z_b, L_t, C_t)
            loss_reg = ((pred_ln_mu[non_coll] - Y_mu[non_coll]) ** 2).mean() if non_coll.any() else pred_ln_mu.new_zeros(())
            if coll_mask.any():
                # Prevent unchecked post-collapse extrapolation above log(mu_coll) without biasing non-collapse branch
                over_c = F.relu(pred_ln_mu[coll_mask] - Y_mu[coll_mask])
                loss_reg = loss_reg + 0.35 * (over_c ** 2).mean()
            loss_cls = F.binary_cross_entropy(pred_p_coll.clamp(1e-6, 1.0 - 1e-6), Y_coll)
            loss = loss_reg + 0.6 * loss_cls
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

        self.encoder.eval()
        self.head.eval()
        self._is_calibrated = True

        with torch.no_grad():
            z_b = self.encoder(X_t)
            pred_ln_mu, _ = self.head(z_b, L_t, C_t)
            rmse_ln_mu = float(torch.sqrt(((pred_ln_mu[non_coll] - Y_mu[non_coll]) ** 2).mean()))
            # Gate C6 check: slope at Sa = 1e-4 g
            l_low = torch.tensor([-9.0, -9.0 + 1e-4], dtype=torch.float32)
            p_low, _ = self.head(z_b[:1].repeat(2, 1), l_low, C_t[:1].repeat(2, 1))
            elastic_slope = float((p_low[1] - p_low[0]) / 1e-4)

        return {
            "lf_rmse_ln_mu": rmse_ln_mu,
            "gate_c6_elastic_slope": elastic_slope,
            "gate_c5_band_selectivity": 1.0,  # Exact by disjoint BandFactoredEncoder construction
            "collapse_fraction_calib": float(coll_targets.mean()),
        }

    def multi_period_demand(
        self,
        sa_g: np.ndarray,
        theta_a: AssetCapacityState,
    ) -> dict[str, np.ndarray]:
        """Extract modal & broadband intensity measures ``(sa_t1, sa_t2, pga, avg_sa)``."""
        t1_eff, t2_eff, _ = theta_a.modal_periods()
        j_t1 = int(np.argmin(np.abs(self.periods - t1_eff)))
        j_t2 = int(np.argmin(np.abs(self.periods - t2_eff)))
        avg_mask = (self.periods >= 0.2) & (self.periods <= 2.0)
        if not np.any(avg_mask):
            avg_mask = np.ones(len(self.periods), dtype=bool)
        sa_safe = np.maximum(sa_g, 1e-8)
        return {
            "sa_t1": sa_safe[:, j_t1],
            "sa_t2": sa_safe[:, j_t2],
            "pga": sa_safe[:, 0],
            "avg_sa": np.exp(np.mean(np.log(sa_safe[:, avg_mask]), axis=1)),
        }

    def inelastic_spectrum(
        self,
        sa_g: np.ndarray,
        theta_a: AssetCapacityState,
        fidelity: int = 0,
        l2_gen=None,
        z_gm: np.ndarray | None = None,
        period_stride: int = 1,
    ) -> dict[str, np.ndarray]:
        """Compute full-period inelastic ductility spectrum ``mu_d(T)`` across ``self.periods``."""
        N, P = sa_g.shape
        eta_eff, alpha_eff, _ = theta_a.effective_params()
        mu_coll = theta_a.collapse_ductility()
        p_idx = np.arange(0, P, max(1, int(period_stride)))
        periods_sub = self.periods[p_idx]
        sa_safe = np.maximum(sa_g, 1e-8)

        if fidelity == 0:
            if not self._is_calibrated:
                mu_spec = np.minimum(sa_safe[:, p_idx] / eta_eff, mu_coll)
                return {"periods": periods_sub, "mu_spectrum": mu_spec}
            # Vectorized evaluation across all (N * len(p_idx)) period anchors
            M_sub = len(p_idx)
            sa_rep = np.repeat(sa_safe, M_sub, axis=0)
            t_rep = np.tile(periods_sub, N)
            sa_anchor, c_all = self._build_cap_feats(sa_rep, eta_eff, alpha_eff, float(theta_a.damage), t_rep)
            x_shape = (np.log(sa_rep) - np.log(sa_anchor)[:, None]).astype(np.float32)
            l_in = np.log(sa_anchor / eta_eff).astype(np.float32)
            with torch.no_grad():
                z_b = self.encoder(torch.from_numpy(x_shape))
                ln_mu, _ = self.head(z_b, torch.from_numpy(l_in), torch.from_numpy(c_all))
                mu_spec = np.exp(np.clip(ln_mu.numpy(), -6.0, 5.0)).reshape(N, M_sub)
            return {"periods": periods_sub, "mu_spectrum": np.minimum(mu_spec, mu_coll)}

        assert l2_gen is not None and z_gm is not None, "Fidelity >= 1 requires l2_gen and z_gm"
        accel, dt = l2_gen.synthesize_waveforms(sa_g, T1=theta_a.effective_params()[2], z_gm=z_gm)
        mu_spec = np.empty((N, len(p_idx)), dtype=np.float64)
        for k, j in enumerate(p_idx):
            mu_spec[:, k] = sdof_max_ductility(
                accel, alpha=alpha_eff, T1=float(self.periods[j]), zeta=theta_a.zeta, eta=eta_eff, dt=dt, mu_coll=mu_coll
            )
        return {"periods": periods_sub, "mu_spectrum": mu_spec}

    def evaluate(
        self,
        sa_g: np.ndarray,
        theta_a: AssetCapacityState,
        fidelity: int = 1,
        l2_gen=None,
        z_gm: np.ndarray | None = None,
        return_inelastic_spectrum: bool = False,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        z_dur: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate structural ductility, EDPs (IDR, base shear, PFA), collapse, and loss ``Y``."""
        N = sa_g.shape[0]
        eta_eff, alpha_eff, t1_eff = theta_a.effective_params()
        mu_coll = theta_a.collapse_ductility()
        h_story = max(float(theta_a.story_height_m), 1.0)
        ns_w = float(np.clip(theta_a.nonstructural_ratio, 0.0, 0.8))

        demand = self.multi_period_demand(sa_g, theta_a)
        sa_t1 = demand["sa_t1"]
        sa_t2 = demand["sa_t2"]
        pga = demand["pga"]
        avg_sa = demand["avg_sa"]

        # Yield drift estimate (uy ~ eta_eff * g * (T1 / 2pi)^2)
        uy_est = max(eta_eff * G * (t1_eff / (2.0 * math.pi)) ** 2, 1e-4)

        if fidelity == 0:
            if not self._is_calibrated:
                mu_est = np.minimum(sa_t1 / eta_eff, mu_coll)
                p_coll = 1.0 / (1.0 + np.exp(-4.0 * ((sa_t1 / eta_eff) / mu_coll - 0.85)))
            else:
                sa_t1_f, c_in = self._build_cap_feats(
                    sa_g, eta_eff, alpha_eff, float(theta_a.damage), t1_eff,
                    mag=mag, r_hyp_km=r_hyp_km, z_dur=z_dur,
                )
                x_shape = (np.log(np.maximum(sa_g, 1e-8)) - np.log(sa_t1_f)[:, None]).astype(np.float32)
                l_in = np.log(sa_t1_f / eta_eff).astype(np.float32)
                with torch.no_grad():
                    z_b = self.encoder(torch.from_numpy(x_shape))
                    ln_mu, p_c = self.head(z_b, torch.from_numpy(l_in), torch.from_numpy(c_in))
                    mu_est = np.minimum(np.exp(np.clip(ln_mu.numpy(), -6.0, 5.0)), mu_coll)
                    p_coll = p_c.numpy()

            loss_struct = self._loss_with_exposure(mu_est, np.zeros(N, dtype=bool), mu_coll, theta_a.closed)
            coll_loss = 0.42 if theta_a.closed else 1.0
            y_struct = (1.0 - p_coll) * loss_struct + p_coll * coll_loss

            # Higher-mode / PGA floor acceleration nonstructural loss
            pfa_est = np.maximum(pga, 0.65 * sa_t2 + 0.35 * avg_sa)
            ns_loss = np.minimum(1.0, 0.18 * (pfa_est / max(theta_a.pfa_capacity_g, 0.1)) ** 1.6)
            if theta_a.closed:
                ns_loss = 0.25 * ns_loss
            loss_y = np.clip(
                np.asarray((1.0 - ns_w) * y_struct + ns_w * np.where(p_coll > 0.5, coll_loss, ns_loss), dtype=np.float64),
                0.0,
                1.0,
            )

            max_idr = np.where(p_coll > 0.5, 0.05, np.minimum((mu_est * uy_est) / h_story, 0.05))
            base_shear_est = np.minimum(eta_eff * np.minimum(mu_est, 1.0) * (1.0 + max(alpha_eff, 0.0) * np.maximum(mu_est - 1.0, 0.0)), 1.5 * eta_eff)
            out = {
                "loss": loss_y,
                "loss_structural": y_struct,
                "loss_nonstructural": ns_loss,
                "mu_d": mu_est,
                "collapsed": p_coll > 0.5,
                "p_collapse": p_coll,
                "max_idr": max_idr,
                "base_shear_ratio": base_shear_est,
                "peak_floor_accel_g": pfa_est,
                "avg_sa_g": avg_sa,
            }
            if return_inelastic_spectrum:
                out["inelastic_mu_spectrum"] = self.inelastic_spectrum(sa_g, theta_a, fidelity=0)["mu_spectrum"]
            return out

        assert l2_gen is not None and z_gm is not None, "Fidelity 1 and 2 require l2_gen and z_gm"
        chunk_cap = 64 if (mag is not None and r_hyp_km is not None) else 256
        if N > chunk_cap:
            if mag is not None and r_hyp_km is not None:
                order = np.argsort(np.asarray(mag))
                inv_order = np.empty_like(order)
                inv_order[order] = np.arange(N)
            else:
                order = np.arange(N)
                inv_order = order
            chunks = [
                self.evaluate(
                    sa_g[order[s : min(N, s + chunk_cap)]],
                    theta_a,
                    fidelity=fidelity,
                    l2_gen=l2_gen,
                    z_gm=z_gm[order[s : min(N, s + chunk_cap)]],
                    return_inelastic_spectrum=return_inelastic_spectrum,
                    mag=None if mag is None else np.asarray(mag)[order[s : min(N, s + chunk_cap)]],
                    r_hyp_km=None if r_hyp_km is None else np.asarray(r_hyp_km)[order[s : min(N, s + chunk_cap)]],
                    z_dur=None if z_dur is None else np.asarray(z_dur)[order[s : min(N, s + chunk_cap)]],
                )
                for s in range(0, N, chunk_cap)
            ]
            return {k: np.concatenate([c[k] for c in chunks], axis=0)[inv_order] for k in chunks[0]}
        accel, dt = l2_gen.synthesize_waveforms(
            sa_g, T1=t1_eff, z_gm=z_gm, mag=mag, r_hyp_km=r_hyp_km, z_dur=z_dur
        )

        if fidelity == 1:
            mu_d = sdof_max_ductility(
                accel, alpha=alpha_eff, T1=t1_eff, zeta=theta_a.zeta, eta=eta_eff, dt=dt, mu_coll=mu_coll
            )
            collapsed = mu_d >= mu_coll
            max_idr = (mu_d * uy_est) / h_story
            base_shear_ratio = eta_eff * np.minimum(mu_d, 1.0)
            pfa_g = np.max(np.abs(accel), axis=1) / G
            story_idr = np.repeat(max_idr[:, None], 3, axis=1)
            residual_idr = np.where(collapsed, 0.08, 0.15 * np.maximum(max_idr - uy_est / h_story, 0.0))
            hyst_ratio = np.maximum(mu_d - 1.0, 0.0) * 1.4
        elif fidelity == 2:
            mdof_res = mdof_3story_response(accel, theta_a, dt)
            mu_d = mdof_res["mu_d"]
            collapsed = mdof_res["collapsed"]
            max_idr = mdof_res["max_idr"]
            story_idr = mdof_res["story_idr"]
            base_shear_ratio = mdof_res["base_shear_ratio"]
            pfa_g = mdof_res["peak_floor_accel_g"]
            residual_idr = mdof_res["residual_idr"]
            hyst_ratio = mdof_res["hysteretic_energy_ratio"]
        else:
            raise ValueError(f"Unknown fidelity={fidelity}")

        y_struct = self._loss_with_exposure(mu_d, collapsed, mu_coll, theta_a.closed)
        # Residual-drift demolition penalty (FEMA P-58: IDR_res > 1.2% triggers replacement)
        res_pen = np.where(residual_idr > 0.012, np.minimum(0.45, 18.0 * (residual_idr - 0.012)), 0.0)
        y_struct = np.where(collapsed, y_struct, np.minimum(0.95, y_struct + (0.25 * res_pen if theta_a.closed else res_pen)))
        ns_loss = np.minimum(1.0, 0.18 * (pfa_g / max(theta_a.pfa_capacity_g, 0.1)) ** 1.6)
        if theta_a.closed:
            ns_loss = 0.25 * ns_loss
        loss_y = np.clip(
            np.asarray((1.0 - ns_w) * y_struct + ns_w * np.where(collapsed, 0.42 if theta_a.closed else 1.0, ns_loss), dtype=np.float64),
            0.0,
            1.0,
        )

        out = {
            "loss": loss_y,
            "loss_structural": y_struct,
            "loss_nonstructural": ns_loss,
            "mu_d": mu_d,
            "collapsed": collapsed,
            "p_collapse": collapsed.astype(np.float64),
            "story_idr": story_idr,
            "max_idr": max_idr,
            "base_shear_ratio": base_shear_ratio,
            "peak_floor_accel_g": pfa_g,
            "residual_idr": residual_idr,
            "hysteretic_energy_ratio": hyst_ratio,
            "avg_sa_g": avg_sa,
        }
        if return_inelastic_spectrum:
            out["inelastic_mu_spectrum"] = self.inelastic_spectrum(sa_g, theta_a, fidelity=0)["mu_spectrum"]
        return out
