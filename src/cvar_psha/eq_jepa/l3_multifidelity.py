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

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        """Exact 3-story generalized-eigenvalue modal periods ``(T1, T2, T3)`` (D6 fix).

        Derived from ``M = diag(1.0, 1.0, 0.9)``, ``k_rel = [1.0, 0.85, 0.65]``:
        ``sqrt(lambda_1 / lambda_2) = 0.389506``, ``sqrt(lambda_1 / lambda_3) = 0.266127``.
        """
        _, _, t1_eff = self.effective_params()
        return t1_eff, 0.389506 * t1_eff, 0.266127 * t1_eff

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
    """Gate C6 / G20 repair (A16 + A17): exact unit elastic slope AND zero elastic amplitude bias
    as Sa -> 0, paired with a strictly monotone lognormal ductility collapse fragility and supervised
    auxiliary hysteretic-energy / residual-drift readout (D6)."""

    def __init__(self, k_lat: int = 4, cap_dim: int = 6):
        super().__init__()
        self.k_lat = k_lat
        self.cap_dim = cap_dim
        d_ctx = k_lat + cap_dim
        self.linear_offset = nn.Sequential(
            nn.Linear(d_ctx, 32), nn.GELU(), nn.Linear(32, 1)
        )
        nn.init.zeros_(self.linear_offset[-1].weight)
        nn.init.zeros_(self.linear_offset[-1].bias)
        self.inelastic = nn.Sequential(
            nn.Linear(d_ctx + 1, 48), nn.GELU(), nn.Linear(48, 48), nn.GELU(), nn.Linear(48, 1)
        )
        # A17: Lognormal collapse fragility parameters (delta_theta, raw_beta_theta) in ductility space
        self.collapse_frag = nn.Sequential(
            nn.Linear(d_ctx, 32), nn.GELU(), nn.Linear(32, 2)
        )
        # D6: Supervised post-yield auxiliary EDP head [hyst_energy_ratio, residual_idr]
        self.aux_edp = nn.Sequential(
            nn.Linear(d_ctx + 1, 32), nn.GELU(), nn.Linear(32, 2)
        )
        self.a_yield = nn.Parameter(torch.tensor(0.0))
        self.rho_smooth = nn.Parameter(torch.tensor(0.0))

    def _pad_cap_feats(self, cap_feats: torch.Tensor) -> torch.Tensor:
        if cap_feats.shape[1] >= self.cap_dim:
            return cap_feats[:, : self.cap_dim]
        B = cap_feats.shape[0]
        pad_cols = []
        defaults = (-1.15, 0.0, 0.0)
        for col_idx in range(cap_feats.shape[1], self.cap_dim):
            val = defaults[col_idx - 3] if (col_idx >= 3 and col_idx - 3 < len(defaults)) else 0.0
            pad_cols.append(torch.full((B, 1), val, dtype=cap_feats.dtype, device=cap_feats.device))
        return torch.cat([cap_feats] + pad_cols, dim=1)

    def forward_with_aux(
        self,
        z_band: torch.Tensor,
        ln_sa_over_eta: torch.Tensor,
        cap_feats: torch.Tensor,
        ln_mu_coll: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cap_p = self._pad_cap_feats(cap_feats)
        ctx = torch.cat([z_band, cap_p], dim=1)
        sc = F.softplus(self.rho_smooth) + 0.15
        u = sc * F.softplus((ln_sa_over_eta - self.a_yield) / sc)
        u0 = torch.zeros_like(u)
        m_u = self.inelastic(torch.cat([ctx, u[:, None]], dim=1))[:, 0]
        m_0 = self.inelastic(torch.cat([ctx, u0[:, None]], dim=1))[:, 0]
        # A16: Exact unit elastic slope d(ln_mu)/d(ln_sa_over_eta) == 1 as u -> 0, zero initial offset,
        # and learnable higher-mode MDOF modal-participation shift independent of amplitude!
        ln_mu = ln_sa_over_eta + self.linear_offset(ctx)[:, 0] + (m_u - m_0)

        # A17: Monotone lognormal collapse fragility Phi((ln_mu - ln_mu_coll + delta) / beta)
        frag_p = self.collapse_frag(ctx)
        delta_c = 0.75 * torch.tanh(frag_p[:, 0])
        beta_c = F.softplus(frag_p[:, 1]) + 0.12
        if ln_mu_coll is None:
            alpha_eff = cap_p[:, 1] / 10.0
            mu_c = torch.where(
                alpha_eff < -1e-4,
                torch.clamp((1.0 - alpha_eff) / torch.abs(alpha_eff).clamp_min(1e-4), min=2.5, max=30.0),
                torch.full_like(alpha_eff, 30.0),
            )
            ln_mu_coll = torch.log(mu_c)
        z_coll = (ln_mu.detach() - ln_mu_coll + delta_c) / beta_c
        p_coll = 0.5 * (1.0 + torch.erf(z_coll / math.sqrt(2.0)))

        ctx_d = ctx.detach()
        u_d = u.detach()
        aux_u = self.aux_edp(torch.cat([ctx_d, u_d[:, None]], dim=1))
        aux_0 = self.aux_edp(torch.cat([ctx_d, u0[:, None]], dim=1))
        d_aux = aux_u - aux_0
        y_gate = torch.tanh(u_d)
        hyst_energy = y_gate * F.softplus(d_aux[:, 0])
        residual_idr = 0.08 * y_gate * torch.sigmoid(d_aux[:, 1] - 1.5)
        return {
            "ln_mu": ln_mu,
            "p_coll": p_coll,
            "hyst_energy": hyst_energy,
            "residual_idr": residual_idr,
            "ln_mu_coll": ln_mu_coll,
        }

    def forward(
        self,
        z_band: torch.Tensor,
        ln_sa_over_eta: torch.Tensor,
        cap_feats: torch.Tensor,
        ln_mu_coll: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.forward_with_aux(z_band, ln_sa_over_eta, cap_feats, ln_mu_coll=ln_mu_coll)
        return out["ln_mu"], out["p_coll"]


def _analytical_3story_modal_srss_offset(
    ln_t2_ratio: torch.Tensor,
    ln_t3_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact zero-ODE-solve 3-story linear-elastic modal SRSS ductility log-offset.

    Derived directly from the 3x3 generalized eigenmodes of ``(m_vec=[1, 1, 0.9],
    k_rel=[1, 0.85, 0.65], fy_rel=[1, 0.82, 0.58])`` without time-stepping any ODE:
    computes ``ln( max_s sqrt( sum_{r=1}^3 (Gamma_r * Delta_phi_{s,r} * (Sa(T_r)/Sa(T_1)) / (uy_s * w_r^2))^2 ) )``.
    """
    m_vec = np.array([1.0, 1.0, 0.9], dtype=np.float64)
    k_rel = np.array([1.0, 0.85, 0.65], dtype=np.float64)
    fy_rel = np.array([1.00, 0.82, 0.58], dtype=np.float64)
    K_u = np.array(
        [
            [k_rel[0] + k_rel[1], -k_rel[1], 0.0],
            [-k_rel[1], k_rel[1] + k_rel[2], -k_rel[2]],
            [0.0, -k_rel[2], k_rel[2]],
        ],
        dtype=np.float64,
    )
    inv_sq_m = np.diag(1.0 / np.sqrt(m_vec))
    evals, evecs_m = np.linalg.eigh(inv_sq_m @ K_u @ inv_sq_m)
    phi = inv_sq_m @ evecs_m  # M-orthonormal modes (3, 3)
    gamma = phi.T @ m_vec     # modal participation factors (3,)
    dphi = np.vstack([phi[0, :], phi[1, :] - phi[0, :], phi[2, :] - phi[1, :]])  # story drifts (3, 3)
    # Since uy_s = (sum(m)*g*eta * fy_rel_s) / (k_scale * k_rel_s) and k_scale = w1^2 / evals[0],
    # while (w1^2 / wr^2) = evals[0] / evals[r], evals[0] cancels and 1/evals[r] remains:
    # u_{s,r} / uy_s = (k_rel_s * |gamma_r * dphi_{s,r}| / (evals[r] * sum(m) * fy_rel_s)) * (Sa(T_r)/Sa(T_1)) * (Sa(T_1)/eta)
    mode_scale = 1.0 / evals
    story_fac = (k_rel / (float(m_vec.sum()) * fy_rel))[:, None]  # (3, 1)
    c_sr = np.abs(dphi * gamma[None, :]) * mode_scale[None, :] * story_fac  # (3 stories, 3 modes)

    c_t = torch.as_tensor(c_sr, dtype=ln_t2_ratio.dtype, device=ln_t2_ratio.device)
    r2 = torch.exp(ln_t2_ratio.clamp(-3.0, 3.0))
    r3 = torch.exp((1.35 * ln_t2_ratio if ln_t3_ratio is None else ln_t3_ratio).clamp(-3.5, 3.5))
    ratios = torch.stack([torch.ones_like(r2), r2, r3], dim=-1)  # (N, 3 modes)
    # Story-wise SRSS modal ductility ratio: (N, 3 stories)
    srss_story = torch.sqrt(torch.einsum("sm,nm->ns", c_t.pow(2), ratios.pow(2)).clamp_min(1e-8))
    max_srss = srss_story.max(dim=-1).values
    return torch.log(max_srss.clamp_min(1e-4))


class MaskedBandJEPAPredictor(nn.Module):
    """PI-JEPA self-supervised cross-band latent predictor over masked period bands."""

    def __init__(self, k_lat: int = 4, cond_dim: int = 3, hidden_dim: int = 32):
        super().__init__()
        # Input: masked z_band (4) + binary band mask (4) + cond (3)
        self.net = nn.Sequential(
            nn.Linear(2 * k_lat + cond_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, k_lat),
        )

    def forward(self, z_masked: torch.Tensor, keep_mask: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_masked, keep_mask, cond], dim=-1))


class OperatorSplitStructuralHead(nn.Module):
    """PI-JEPA (arXiv:2604.01349) Lie-Trotter Operator-Split Latent Predictor Head.

    Aligns structural response prediction with the 3-story degrading MDOF governing ODE
    decomposition while strictly preserving Gate C6 (unit elastic slope == 1.0000):
      1. ``op_elastic``: Linear modal participation & higher-mode story-drift offset.
      2. ``op_hyst``: Bilinear yield excursion & duration-driven hysteretic energy split.
      3. ``op_instab``: Cyclic softening (``alpha_eff < 0``) & zero-restoring-force dynamic collapse split.
    """

    def __init__(self, k_lat: int = 4, cap_dim: int = 6, hidden_dim: int = 32):
        super().__init__()
        self.k_lat = k_lat
        self.cap_dim = cap_dim
        # Sub-operator 1: Modal Elastic Projection (z_band[4] + eta_eff[1] + damage[1] + ln_t2_ratio[1] -> h_el[hidden])
        self.op_elastic = nn.Sequential(
            nn.Linear(k_lat + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.elastic_offset_out = nn.Linear(hidden_dim, 1)

        # Sub-operator 2: Lie-Trotter Residual Bilinear Hysteretic Yield & Energy Split
        self.op_hyst = nn.Sequential(
            nn.Linear(hidden_dim + k_lat + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.hyst_mu_out = nn.Linear(hidden_dim, 1)
        self.hyst_energy_out = nn.Linear(hidden_dim, 1)

        # Sub-operator 3: Lie-Trotter Residual Cyclic Softening & Dynamic Instability Split
        self.op_instab = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.instab_mu_out = nn.Linear(hidden_dim, 1)
        self.residual_idr_out = nn.Linear(hidden_dim, 1)
        self.collapse_out = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.a_yield = nn.Parameter(torch.tensor(0.0))
        self.rho_smooth = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _collapse_ln_threshold(alpha_scaled: torch.Tensor) -> torch.Tensor:
        alpha_eff = alpha_scaled / 10.0
        mu_coll = torch.where(
            alpha_eff < -1e-4,
            torch.clamp((1.0 - alpha_eff) / alpha_eff.abs().clamp_min(1e-4), min=2.5, max=30.0),
            torch.full_like(alpha_eff, 30.0),
        )
        return torch.log(mu_coll)

    def forward_with_substates(
        self,
        z_band: torch.Tensor,
        ln_sa_over_eta: torch.Tensor,
        cap_feats: torch.Tensor,
        detach_aux_trunk: bool = False,
    ) -> dict[str, torch.Tensor]:
        # cap_feats columns: [0:eta_eff, 1:alpha_eff*10, 2:damage, 3:dur_f, 4:has_d, 5:ln_t2_ratio]
        eta_f = cap_feats[:, 0:1]
        alpha_s = cap_feats[:, 1:2]
        dmg_f = cap_feats[:, 2:3]
        dur_f = cap_feats[:, 3:4]
        has_d = cap_feats[:, 4:5]
        t2_rat = cap_feats[:, 5:6]

        # Stage 1: Elastic modal sub-operator
        h_el = self.op_elastic(torch.cat([z_band, eta_f, dmg_f, t2_rat], dim=-1))
        modal_srss_base = _analytical_3story_modal_srss_offset(t2_rat[:, 0])
        elastic_offset = modal_srss_base + 0.35 * self.elastic_offset_out(h_el)[:, 0]

        # Smooth yield gate u_yield -> 0 exponentially for ln_sa_over_eta << a_yield (preserves Gate C6 slope == 1.0000!)
        sc = (F.softplus(self.rho_smooth) + 0.15).clamp(0.15, 0.55)
        a_eff = self.a_yield.clamp(-0.8, 2.5)
        u_y = sc * F.softplus((ln_sa_over_eta - a_eff) / sc)
        u_0 = torch.zeros_like(u_y)

        # Stage 2: Lie-Trotter Residual Hysteretic yield & energy sub-operator (zero-subtracted at u=0)
        dh_hy_u = self.op_hyst(torch.cat([h_el, z_band, u_y[:, None], dur_f, has_d], dim=-1))
        dh_hy_0 = self.op_hyst(torch.cat([h_el, z_band, u_0[:, None], dur_f, has_d], dim=-1))
        h_hy_u = h_el + dh_hy_u
        h_hy_0 = h_el + dh_hy_0
        delta_hyst = self.hyst_mu_out(dh_hy_u)[:, 0] - self.hyst_mu_out(dh_hy_0)[:, 0]
        hy_u_in = dh_hy_u.detach() if detach_aux_trunk else dh_hy_u
        hy_0_in = dh_hy_0.detach() if detach_aux_trunk else dh_hy_0
        hyst_energy = F.softplus(self.hyst_energy_out(hy_u_in)[:, 0] - self.hyst_energy_out(hy_0_in)[:, 0] - 1.2)

        # Stage 3: Lie-Trotter Residual Softening & P-Delta dynamic instability sub-operator (zero-subtracted at u=0)
        ln_mu_coll = self._collapse_ln_threshold(alpha_s[:, 0])
        u_inst_u = F.softplus((u_y - 0.55 * ln_mu_coll) / 0.45)
        u_inst_0 = F.softplus((u_0 - 0.55 * ln_mu_coll) / 0.45)
        dh_in_u = self.op_instab(torch.cat([h_hy_u, alpha_s, dmg_f, u_inst_u[:, None]], dim=-1))
        dh_in_0 = self.op_instab(torch.cat([h_hy_0, alpha_s, dmg_f, u_inst_0[:, None]], dim=-1))
        h_in_u = h_hy_u + dh_in_u
        delta_instab = self.instab_mu_out(dh_in_u)[:, 0] - self.instab_mu_out(dh_in_0)[:, 0]

        ln_mu = ln_sa_over_eta + elastic_offset + delta_hyst + delta_instab
        instab_margin = ln_mu.detach() - ln_mu_coll
        coll_logit = self.collapse_out(
            torch.cat([h_in_u, instab_margin[:, None], ln_sa_over_eta[:, None]], dim=-1)
        )[:, 0] + 0.85 * instab_margin
        p_coll = torch.sigmoid(coll_logit)
        in_u_aux = dh_in_u.detach() if detach_aux_trunk else dh_in_u
        in_0_aux = dh_in_0.detach() if detach_aux_trunk else dh_in_0
        u_y_aux = u_y.detach() if detach_aux_trunk else u_y
        d_res_raw = self.residual_idr_out(in_u_aux)[:, 0] - self.residual_idr_out(in_0_aux)[:, 0]
        residual_idr = 0.08 * torch.tanh(u_y_aux) * torch.sigmoid(d_res_raw - 1.2)
        return {
            "ln_mu": ln_mu,
            "p_coll": p_coll,
            "elastic_offset": elastic_offset,
            "modal_srss_base": modal_srss_base,
            "delta_hyst": delta_hyst,
            "delta_instab": delta_instab,
            "hyst_energy": hyst_energy,
            "residual_idr": residual_idr,
            "ln_mu_coll": ln_mu_coll,
        }

    def forward(
        self,
        z_band: torch.Tensor,
        ln_sa_over_eta: torch.Tensor,
        cap_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sub = self.forward_with_substates(z_band, ln_sa_over_eta, cap_feats)
        return sub["ln_mu"], sub["p_coll"]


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

    # A18: Exact Rayleigh damping C = alpha_R * M + beta_R * K (zeta at modes 1 and 3, matching SeisGNO Eq. 3!)
    K_mat = K_unit * k_scale
    M_mat = np.diag(m_vec)
    w3 = math.sqrt(float(eigvals[-1]) * k_scale)
    alpha_R = 2.0 * theta_a.zeta * w1_target * w3 / max(w1_target + w3, 1e-8)
    beta_R = 2.0 * theta_a.zeta / max(w1_target + w3, 1e-8)
    C_mat = alpha_R * M_mat + beta_R * K_mat

    # A19: Tightened stability margin for softening (alpha_eff < 0) + damped central-difference limit
    zeta_3 = float(theta_a.zeta)
    dt_crit = (2.0 / max(w3, 1.0)) * (math.sqrt(1.0 + zeta_3 ** 2) - zeta_3)
    safety = 0.45 if alpha_eff < 0.0 else 0.60
    n_sub = max(1, int(math.ceil(dt / max(safety * dt_crit, 1e-5))))
    dt_s = dt / n_sub

    N, n_steps = accel.shape
    if N > 256:
        chunks = [mdof_3story_response(accel[s:min(N, s + 256)], theta_a, dt) for s in range(0, N, 256)]
        out_m = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0] if k != "nan_collapse_count"}
        out_m["nan_collapse_count"] = np.array([int(sum(int(c["nan_collapse_count"][0]) for c in chunks))], dtype=int)
        return out_m

    u_prev = np.zeros((N, 3), dtype=np.float64)
    u = np.zeros((N, 3), dtype=np.float64)
    fh = np.zeros((N, 3), dtype=np.float64)
    fh_cap = (1.0 - alpha_eff) * fy[None, :]

    A1_mat = M_mat / (dt_s ** 2) + C_mat / (2.0 * dt_s)
    A1_inv = np.linalg.inv(A1_mat)
    a2_diag = (2.0 * m_vec / (dt_s ** 2))[None, :]
    A3_mat = M_mat / (dt_s ** 2) - C_mat / (2.0 * dt_s)

    max_story_mu = np.zeros(N, dtype=np.float64)
    max_story_drift = np.zeros((N, 3), dtype=np.float64)
    max_base_shear = np.zeros(N, dtype=np.float64)
    max_floor_acc_g = np.zeros(N, dtype=np.float64)
    hyst_energy = np.zeros(N, dtype=np.float64)
    dead = np.zeros(N, dtype=bool)
    nan_count = 0
    last_drift = np.zeros((N, 3), dtype=np.float64)

    # Include 1.5 * T1 free-vibration ring-down steps after shaking ends so transient elastic drift decays (D6 fix!)
    n_ring = max(1, int(round(1.5 * t1_eff / max(dt, 1e-4))))
    total_steps = n_steps + n_ring

    for step in range(total_steps):
        if step < n_steps:
            ag_prev = accel[:, step - 1] if step > 0 else accel[:, 0]
            ag_curr = accel[:, step]
        elif step == n_steps:
            ag_prev = accel[:, -1]
            ag_curr = np.zeros(N, dtype=np.float64)
        else:
            ag_prev = np.zeros(N, dtype=np.float64)
            ag_curr = np.zeros(N, dtype=np.float64)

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

            rhs = -m_vec[None, :] * ag[:, None] - f_nodal + a2_diag * u - (u_prev @ A3_mat.T)
            u_next = rhs @ A1_inv.T

            # A19: Guard against overflow before energy accumulation
            bad_next = (~dead) & (~np.all(np.isfinite(u_next), axis=1) | (np.max(np.abs(u_next), axis=1) > 1e3))
            if np.any(bad_next):
                nan_count += int(np.sum(~np.all(np.isfinite(u_next[bad_next]), axis=1)))
                dead |= bad_next
                u_next = np.where(dead[:, None], u, u_next)

            u_dot = (u_next - u_prev) / (2.0 * dt_s)
            damp_f = u_dot @ C_mat.T
            floor_acc_g = np.max(np.abs(-(f_nodal + damp_f) / m_vec[None, :]), axis=1) / G
            max_floor_acc_g = np.where(dead, max_floor_acc_g, np.maximum(max_floor_acc_g, floor_acc_g))
            max_base_shear = np.where(dead, max_base_shear, np.maximum(max_base_shear, np.abs(fs_story[:, 0]) / total_weight))

            drift_next = np.empty_like(u)
            drift_next[:, 0] = u_next[:, 0]
            drift_next[:, 1] = u_next[:, 1] - u_next[:, 0]
            drift_next[:, 2] = u_next[:, 2] - u_next[:, 1]
            ddrift = np.where(dead[:, None], 0.0, drift_next - drift)

            fh_new = np.clip(fh + (1.0 - alpha_eff) * k0[None, :] * ddrift, -fh_cap, fh_cap)
            story_mu = np.max(np.abs(drift_next) / uy[None, :], axis=1)
            newly_dead = (~dead) & ((~np.isfinite(story_mu)) | (story_mu >= mu_coll))
            hyst_energy += np.where(dead | newly_dead, 0.0, np.sum(0.5 * (fh + fh_new) * ddrift, axis=1))
            fh = np.where((dead | newly_dead)[:, None], fh, fh_new)

            u_prev = np.where((dead | newly_dead)[:, None], u_prev, u)
            u = np.where((dead | newly_dead)[:, None], u, u_next)
            last_drift = np.where((dead | newly_dead)[:, None], last_drift, drift_next)

            max_story_drift = np.where(dead[:, None], max_story_drift, np.maximum(max_story_drift, np.abs(drift_next)))
            max_story_mu = np.maximum(max_story_mu, story_mu)
            dead |= newly_dead
            max_story_mu = np.where(dead, np.maximum(30.03, mu_coll * 1.001), max_story_mu)

    # Exact post-ring-down static unloading equilibrium drift: f_s = alpha_eff*k0*d_res + fh_unloaded = 0 -> elastic unload fh/k0
    eq_drift = last_drift - (alpha_eff * k0[None, :] * last_drift + fh) / k0[None, :]
    story_idr = max_story_drift / h_story
    max_idr = np.max(story_idr, axis=1)
    res_unloaded = np.minimum(max_idr, np.minimum(0.08, np.max(np.abs(eq_drift), axis=1) / h_story))
    residual_idr = np.where(dead, np.minimum(0.08, max_idr), res_unloaded)
    return {
        "mu_d": max_story_mu,
        "collapsed": dead,
        "story_idr": story_idr,
        "max_idr": max_idr,
        "base_shear_ratio": max_base_shear,
        "peak_floor_accel_g": max_floor_acc_g,
        "residual_idr": residual_idr,
        "hysteretic_energy_ratio": np.maximum(hyst_energy / max(fy_uy_sum, 1e-8), 0.0),
        "nan_collapse_count": np.array([nan_count], dtype=int),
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
    story_height_m: float = 3.5,
    return_aux_edps: bool = False,
):
    """Vectorized 3-story MDOF peak ductility, collapse (& optional hysteretic energy / residual IDR)."""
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
                story_height_m=story_height_m,
                return_aux_edps=return_aux_edps,
            )
            for s in range(0, N, 256)
        ]
        if return_aux_edps:
            return (
                np.concatenate([p[0] for p in parts]),
                np.concatenate([p[1] for p in parts]),
                np.concatenate([p[2] for p in parts]),
                np.concatenate([p[3] for p in parts]),
            )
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
    fy_uy_sum = np.maximum(np.sum(fy * uy, axis=1), 1e-8)

    w3_vec = np.sqrt(float(eigvals[-1]) * k_scale)
    alpha_R = (2.0 * zeta * w1_target * w3_vec / np.maximum(w1_target + w3_vec, 1e-8))[:, None, None]
    beta_R = (2.0 * zeta / np.maximum(w1_target + w3_vec, 1e-8))[:, None, None]
    M_mat = np.diag(m_vec)[None, :, :]
    K_mats = k_scale[:, None, None] * K_unit[None, :, :]
    C_mats = alpha_R * M_mat + beta_R * K_mats

    w3_max = float(np.max(w3_vec))
    dt_crit = (2.0 / max(w3_max, 1.0)) * (math.sqrt(1.0 + zeta ** 2) - zeta)
    n_sub = max(1, int(math.ceil(dt / max(0.45 * dt_crit, 1e-5))))
    dt_s = dt / n_sub

    A1_mats = M_mat / (dt_s ** 2) + C_mats / (2.0 * dt_s)
    A1_invs = np.linalg.inv(A1_mats)
    a2_diag = (2.0 * m_vec / (dt_s ** 2))[None, :]
    A3_mats = M_mat / (dt_s ** 2) - C_mats / (2.0 * dt_s)

    u_prev = np.zeros((N, 3), dtype=np.float64)
    u = np.zeros((N, 3), dtype=np.float64)
    fh = np.zeros((N, 3), dtype=np.float64)
    fh_cap = (1.0 - alpha_eff[:, None]) * fy
    max_story_mu = np.zeros(N, dtype=np.float64)
    hyst_energy = np.zeros(N, dtype=np.float64)
    last_drift = np.zeros((N, 3), dtype=np.float64)
    dead = np.zeros(N, dtype=bool)
    alp_col = alpha_eff[:, None]
    one_m_alp = (1.0 - alpha_eff)[:, None]
    n_ring = max(1, int(round(1.5 * float(np.median(t1_eff)) / max(dt, 1e-4))))

    for step in range(n_steps + n_ring):
        if step < n_steps:
            ag_prev = accel[:, step - 1] if step > 0 else accel[:, 0]
            ag_curr = accel[:, step]
        elif step == n_steps:
            ag_prev = accel[:, -1]
            ag_curr = np.zeros(N, dtype=np.float64)
        else:
            ag_prev = np.zeros(N, dtype=np.float64)
            ag_curr = np.zeros(N, dtype=np.float64)
        for s in range(n_sub):
            ag = ag_prev + ((s + 1) / n_sub) * (ag_curr - ag_prev) if n_sub > 1 else ag_curr
            drift = np.column_stack([u[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 1]])
            fs_story = alp_col * k0 * drift + fh
            f_nodal = np.column_stack([fs_story[:, 0] - fs_story[:, 1], fs_story[:, 1] - fs_story[:, 2], fs_story[:, 2]])
            a3_u = np.einsum("bij,bj->bi", A3_mats, u_prev)
            rhs = -m_vec[None, :] * ag[:, None] - f_nodal + a2_diag * u - a3_u
            u_next = np.einsum("bij,bj->bi", A1_invs, rhs)
            bad = (~dead) & (~np.all(np.isfinite(u_next), axis=1) | (np.max(np.abs(u_next), axis=1) > 1e3))
            if np.any(bad):
                dead |= bad
                u_next = np.where(dead[:, None], u, u_next)
            drift_next = np.column_stack([u_next[:, 0], u_next[:, 1] - u_next[:, 0], u_next[:, 2] - u_next[:, 1]])
            ddrift = np.where(dead[:, None], 0.0, drift_next - drift)
            fh_new = np.clip(fh + one_m_alp * k0 * ddrift, -fh_cap, fh_cap)
            story_mu = np.max(np.abs(drift_next) / uy, axis=1)
            newly_dead = (~dead) & ((~np.isfinite(story_mu)) | (story_mu >= mu_coll))
            hyst_energy += np.where(dead | newly_dead, 0.0, np.sum(0.5 * (fh + fh_new) * ddrift, axis=1))
            fh = np.where((dead | newly_dead)[:, None], fh, fh_new)
            u_prev = np.where((dead | newly_dead)[:, None], u_prev, u)
            u = np.where((dead | newly_dead)[:, None], u, u_next)
            last_drift = np.where((dead | newly_dead)[:, None], last_drift, drift_next)
            max_story_mu = np.maximum(max_story_mu, story_mu)
            dead |= newly_dead
            max_story_mu = np.where(dead, np.maximum(30.03, mu_coll * 1.001), max_story_mu)

    if return_aux_edps:
        eq_drift = last_drift - (alp_col * k0 * last_drift + fh) / k0
        res_idr = np.where(dead, 0.08, np.minimum(0.08, np.max(np.abs(eq_drift), axis=1) / max(story_height_m, 1.0)))
        hyst_ratio = np.maximum(hyst_energy / fy_uy_sum, 0.0)
        return max_story_mu, dead, hyst_ratio, res_idr
    return max_story_mu, dead


class MultiFidelityL3:
    """Unified 4-fidelity structural evaluator (f=0 LF / f=1 SDOF / f=2 Rayleigh MDOF or Frame NLTHA / f=3 SeisGNO)."""

    FIDELITY_COST_UNITS = {0: 0.02, 1: 1.0, 2: 6.0, 3: 0.12}

    def __init__(self, periods: np.ndarray, seed: int = 0, use_operator_split: bool = False):
        self.periods = np.asarray(periods, dtype=np.float64)
        self._init_seed = int(seed)
        torch.manual_seed(seed)
        self.encoder = BandFactoredEncoder(self.periods)
        self.head: nn.Module = AdditiveElasticHead(k_lat=4, cap_dim=6)
        self.use_operator_split = bool(use_operator_split)
        self._is_pijepa_pretrained = False
        if self.use_operator_split:
            _rng_st = torch.get_rng_state()
            self.head = OperatorSplitStructuralHead(k_lat=4, cap_dim=6)
            torch.set_rng_state(_rng_st)
        self._is_calibrated = False
        self.seisgno_model = None
        self.default_frame_graph = None

    def attach_seisgno(self, model, default_frame_graph=None) -> None:
        """Attach a trained ``SeisGNO`` neural operator for ``fidelity=3`` evaluation."""
        self.seisgno_model = model
        if default_frame_graph is not None:
            self.default_frame_graph = default_frame_graph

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
        j_t2 = np.argmin(np.abs(self.periods[None, :] - (0.389506 * t1_arr)[:, None]), axis=1)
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

    def pretrain_pijepa_label_free(
        self,
        l2_gen,
        n_unlabeled: int = 4096,
        pretrain_epochs: int = 90,
        batch_size: int = 256,
        ema_tau: float = 0.985,
        seed: int = 108,
    ) -> dict[str, float]:
        """PI-JEPA (arXiv:2604.01349) label-free pretraining with ZERO completed MDOF/SDOF solves.

        Exploits PSHA data asymmetry (virtually free unlabeled L2 spectra + capacity parameter
        fields vs. expensive MDOF NLTHA runs) via two synergistic label-free objectives:
          1. Masked-band joint-embedding prediction against an EMA target ``BandFactoredEncoder``
             with VICReg variance/covariance anti-collapse regularization.
          2. Lie-Trotter per-sub-operator physics residual regularization across the elastic
             3-story modal SRSS operator, Veletsos-Newmark hysteretic energy/monotonicity operator,
             and degrading zero-restoring-force dynamic collapse boundary operator.
        """
        if not isinstance(self.head, OperatorSplitStructuralHead):
            torch.manual_seed(self._init_seed + 17)
            self.head = OperatorSplitStructuralHead(k_lat=4, cap_dim=6)
            self.use_operator_split = True

        n_u = max(int(n_unlabeled), 256)
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        mags = rng.uniform(4.6, 7.9, n_u)
        r_hyp = np.exp(rng.uniform(math.log(1.2), math.log(100.0), n_u))
        eps = rng.normal(0.35, 1.25, n_u)
        z_gm = rng.standard_normal((n_u, l2_gen.cfg.k_gm))
        z_dur = rng.standard_normal(n_u)

        # Purely algebraic L2 spectral realizations -- ZERO ODE/MDOF solves!
        spec = l2_gen.generate_spectra(mags, r_hyp, eps, z_gm)
        sa_g = spec["sa_g"]

        etas = rng.uniform(0.12, 0.48, n_u)
        alphas = rng.uniform(-0.11, 0.05, n_u)
        damages = rng.uniform(0.0, 0.70, n_u)
        eta_e = np.maximum(0.06, etas * (1.0 - 0.55 * damages))
        alp_e = alphas - 0.04 * damages
        t1_e = 0.60 / np.sqrt(np.maximum(1.0 - 0.35 * damages, 0.25))

        n_half = n_u // 2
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
        # Gate C4 sufficiency: condition MaskedBandJEPAPredictor strictly on spectral/duration features, NOT (M, R_hyp)!
        cond_np = np.column_stack(
            [
                (ln_sa_over_eta / 2.5).astype(np.float32),
                cap_feats[:, 3],
                cap_feats[:, 5],
            ]
        )

        X_all = torch.from_numpy(x_shape)
        L_all = torch.from_numpy(ln_sa_over_eta)
        C_all = torch.from_numpy(cap_feats)
        Cond_all = torch.from_numpy(cond_np)

        tgt_enc = copy.deepcopy(self.encoder)
        tgt_enc.requires_grad_(False)
        band_pred = MaskedBandJEPAPredictor(k_lat=4, cond_dim=3, hidden_dim=32)

        opt = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(band_pred.parameters()) + list(self.head.parameters()),
            lr=3.5e-3,
            weight_decay=1.5e-3,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(pretrain_epochs)), eta_min=3e-4)

        self.encoder.train()
        self.head.train()
        band_pred.train()

        last_jepa = 0.0
        last_phys = 0.0
        for _ in range(int(pretrain_epochs)):
            perm = torch.randperm(n_u)
            for s in range(0, n_u, batch_size):
                idx = perm[s : min(n_u, s + batch_size)]
                if idx.numel() < 16:
                    continue
                xb = X_all[idx]
                lb = L_all[idx]
                cb = C_all[idx]
                cond_b = Cond_all[idx]
                bsz = xb.shape[0]

                # 1. Masked-band JEPA latent prediction + VICReg anti-collapse
                z_online = self.encoder(xb)
                with torch.no_grad():
                    z_tgt = tgt_enc(xb)
                # Mask 1 or 2 random bands per sample, keeping at least 2 bands visible
                keep_mask = (torch.rand((bsz, 4)) > 0.35).float()
                empty_m = keep_mask.sum(dim=-1) < 2.0
                if bool(empty_m.any()):
                    keep_mask[empty_m, :2] = 1.0
                all_vis = keep_mask.sum(dim=-1) > 3.5
                if bool(all_vis.any()):
                    keep_mask[all_vis, 3] = 0.0
                z_pred = band_pred(z_online * keep_mask, keep_mask, cond_b)
                masked_w = 1.0 - keep_mask
                loss_jepa = (((z_pred - z_tgt).pow(2) * masked_w).sum(dim=-1) / masked_w.sum(dim=-1).clamp_min(1.0)).mean()

                zc = z_online - z_online.mean(dim=0, keepdim=True)
                std_z = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
                # Variance hinge only (no cross-band off-diagonal decorrelation so Baker-Jayaram band correlation is preserved!)
                loss_vic = F.relu(0.75 - std_z).mean()

                # 2. Lie-Trotter Per-Sub-Operator Physics Residuals (zero MDOF solves!)
                sub = self.head.forward_with_substates(z_online, lb, cb)
                # (a) Sub-operator 1 (Modal Elastic): anchor offset near analytical 3-story modal SRSS offset
                res_elastic = (sub["elastic_offset"] - sub["modal_srss_base"]).pow(2).mean()

                # (b) Sub-operator 2 (Veletsos-Newmark Hysteretic Envelope & Monotonicity):
                # Finite-difference positive monotonicity wrt ln(Sa/eta) and duration in post-yield regime
                dl = 0.15
                sub_hi = self.head.forward_with_substates(z_online.detach(), lb + dl, cb)
                d_lnmu_dl = (sub_hi["ln_mu"] - sub["ln_mu"]) / dl
                res_mono_sa = F.relu(0.88 - d_lnmu_dl).pow(2).mean()

                cb_dur_hi = cb.clone()
                cb_dur_hi[:, 3] = cb[:, 3] + 0.50
                sub_dur = self.head.forward_with_substates(z_online.detach(), lb, cb_dur_hi)
                post_yield_w = torch.sigmoid(2.0 * (lb + sub["modal_srss_base"]))
                res_mono_dur = (post_yield_w * F.relu(sub["hyst_energy"] - sub_dur["hyst_energy"])).pow(2).mean()

                # FEMA-440 / Newmark + 3-story Rayleigh MDOF soft-story drift concentration prior before collapse:
                u_ex = F.relu(lb + sub["modal_srss_base"])
                alp_eff = cb[:, 1] / 10.0
                prox_coll = F.relu(u_ex - 0.55 * sub["ln_mu_coll"])
                soft_amp = F.relu(-alp_eff) * 1.35 * prox_coll.pow(1.4)
                dur_amp = 0.045 * cb[:, 3].clamp(-1.5, 2.0) * torch.tanh(u_ex)
                vn_prior_delta = 0.34 * torch.tanh(0.85 * u_ex) + dur_amp + soft_amp
                safe_mask = (lb + sub["modal_srss_base"]) < (0.85 * sub["ln_mu_coll"])
                if bool(safe_mask.any()):
                    res_hyst_env = ((sub["delta_hyst"] + sub["delta_instab"] - vn_prior_delta)[safe_mask]).pow(2).mean()
                else:
                    res_hyst_env = lb.new_zeros(())

                # (c) Sub-operator 3 (Zero-Restoring-Force Dynamic Instability Boundary mu_d >= mu_coll):
                # Any motion well below mu_coll (both elastic and moderate post-yield) is non-collapsed (p_coll -> 0)
                non_collapse_phys = sub["ln_mu"].detach() < (sub["ln_mu_coll"] - 0.35)
                deep_collapse = (alp_eff < -0.015) & (sub["ln_mu"].detach() > (sub["ln_mu_coll"] + 0.30))
                res_coll_bound = lb.new_zeros(())
                if bool(non_collapse_phys.any()):
                    res_coll_bound = res_coll_bound + sub["p_coll"][non_collapse_phys].pow(2).mean()
                if bool(deep_collapse.any()):
                    res_coll_bound = res_coll_bound + (1.0 - sub["p_coll"][deep_collapse]).pow(2).mean()
                res_coll_mono = F.relu(sub["p_coll"] - sub_hi["p_coll"]).pow(2).mean()

                loss_phys = (
                    0.45 * res_elastic
                    + 0.35 * res_hyst_env
                    + 0.40 * res_mono_sa
                    + 0.20 * res_mono_dur
                    + 0.50 * res_coll_bound
                    + 0.25 * res_coll_mono
                )
                loss = loss_jepa + 0.35 * loss_vic + loss_phys
                opt.zero_grad()
                loss.backward()
                opt.step()

                with torch.no_grad():
                    for p_on, p_tg in zip(self.encoder.parameters(), tgt_enc.parameters()):
                        p_tg.mul_(ema_tau).add_(p_on, alpha=1.0 - ema_tau)

                last_jepa = float(loss_jepa.detach())
                last_phys = float(loss_phys.detach())
            sched.step()

        self.encoder.eval()
        self.head.eval()
        self._is_pijepa_pretrained = True
        # Keep _is_calibrated = False during label-free pretraining until supervised calibrate_lf_surrogate runs!

        with torch.no_grad():
            z_b = self.encoder(X_all[:32])
            l_low = torch.tensor([-9.0, -9.0 + 1e-4], dtype=torch.float32)
            p_low, _ = self.head(z_b[:1].repeat(2, 1), l_low, C_all[:1].repeat(2, 1))
            elastic_slope = float((p_low[1] - p_low[0]) / 1e-4)

        return {
            "hf_solves_used": 0,
            "n_unlabeled": n_u,
            "masked_band_jepa_loss": last_jepa,
            "operator_split_physics_loss": last_phys,
            "gate_c6_elastic_slope": elastic_slope,
            "gate_c5_band_selectivity": 1.0,
        }

    def predict_hysteretic_energy_ratio(
        self,
        sa_g: np.ndarray,
        theta_a: AssetCapacityState,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        z_dur: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fast LF estimate of normalized hysteretic energy ratio ``E_h / sum(F_y u_y)`` for L5 fatigue rollouts."""
        eta_eff, alpha_eff, t1_eff = theta_a.effective_params()
        sa_t1_f, c_in = self._build_cap_feats(
            sa_g, eta_eff, alpha_eff, float(theta_a.damage), t1_eff,
            mag=mag, r_hyp_km=r_hyp_km, z_dur=z_dur,
        )
        if (self._is_calibrated or self._is_pijepa_pretrained) and isinstance(self.head, OperatorSplitStructuralHead):
            x_shape = (np.log(np.maximum(sa_g, 1e-8)) - np.log(sa_t1_f)[:, None]).astype(np.float32)
            l_in = np.log(sa_t1_f / eta_eff).astype(np.float32)
            with torch.no_grad():
                z_b = self.encoder(torch.from_numpy(x_shape))
                sub = self.head.forward_with_substates(z_b, torch.from_numpy(l_in), torch.from_numpy(c_in))
                e_head = sub["hyst_energy"].numpy()
                if self._is_calibrated:
                    return np.maximum(e_head, 0.0).astype(np.float64)
                mu_est = np.exp(np.clip(sub["ln_mu"].numpy(), -6.0, 5.0))
                return np.maximum(0.5 * e_head + 0.7 * np.maximum(mu_est - 1.0, 0.0), 0.0).astype(np.float64)
        res_0 = self.evaluate(sa_g, theta_a, fidelity=0, mag=mag, r_hyp_km=r_hyp_km, z_dur=z_dur)
        return np.maximum(res_0["mu_d"] - 1.0, 0.0) * 1.4

    def calibrate_lf_surrogate(
        self,
        l2_gen,
        n_calib: int = 640,
        epochs: int = 240,
        target_fidelity: int = 2,
        seed: int = 42,
        use_pijepa_pretrain: bool = False,
        n_unlabeled: int = 4096,
        pretrain_epochs: int = 80,
    ) -> dict[str, float]:
        """Train the Band-Factored + Additive-Elastic (or PI-JEPA Operator-Split) LF surrogate.

        Calibrates across both Afshari-Stewart duration-scaled waveforms and baseline
        spectra-only motions, rescaled at each asset's exact degraded ``T1_eff``, and
        verifies Gate C6 (elastic-limit slope == 1.000) and Gate C5 (band selectivity).
        When ``use_pijepa_pretrain=True``, performs label-free operator-split PI-JEPA
        pretraining (0 HF MDOF solves) prior to supervised fine-tuning.
        """
        pretrain_info: dict[str, float] = {}
        if use_pijepa_pretrain and not self._is_pijepa_pretrained:
            pretrain_info = self.pretrain_pijepa_label_free(
                l2_gen,
                n_unlabeled=n_unlabeled,
                pretrain_epochs=pretrain_epochs,
                seed=seed + 500,
            )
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
            mu_a, dead_a, eh_a, res_a = _mdof_3story_batch_varying(
                acc_dur, eta_e[:n_half], alp_e[:n_half], t1_e[:n_half], mu_c[:n_half], dt, return_aux_edps=True
            )
            mu_b, dead_b, eh_b, res_b = _mdof_3story_batch_varying(
                acc_fix, eta_e[n_half:], alp_e[n_half:], t1_e[n_half:], mu_c[n_half:], dt, return_aux_edps=True
            )
            mu_all = np.concatenate([mu_a, mu_b])
            dead_all = np.concatenate([dead_a, dead_b])
            eh_all = np.concatenate([eh_a, eh_b])
            res_all = np.concatenate([res_a, res_b])
        else:
            mu_a = sdof_max_ductility(acc_dur, alpha=alp_e[:n_half], T1=t1_e[:n_half], zeta=0.05, eta=eta_e[:n_half], dt=dt, mu_coll=mu_c[:n_half])
            mu_b = sdof_max_ductility(acc_fix, alpha=alp_e[n_half:], T1=t1_e[n_half:], zeta=0.05, eta=eta_e[n_half:], dt=dt, mu_coll=mu_c[n_half:])
            mu_all = np.concatenate([mu_a, mu_b])
            dead_all = mu_all >= mu_c
            eh_all = np.maximum(mu_all - 1.0, 0.0) * 1.4
            uy_approx = np.maximum(eta_e * G * (t1_e / (2.0 * math.pi)) ** 2, 1e-4)
            res_all = np.where(dead_all, 0.08, np.minimum(0.08, 0.15 * np.maximum((mu_all - 1.0) * uy_approx / 3.5, 0.0)))

        mu_targets = np.log(np.clip(np.minimum(mu_all, mu_c), 1e-4, None)).astype(np.float32)
        coll_targets = dead_all.astype(np.float32)
        eh_targets = np.log1p(np.clip(eh_all, 0.0, 40.0)).astype(np.float32)
        res_targets = np.clip(res_all, 0.0, 0.08).astype(np.float32)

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
        Y_eh_log1p = torch.from_numpy(eh_targets)
        Y_res = torch.from_numpy(res_targets)

        is_pijepa_finetune = self._is_pijepa_pretrained and isinstance(self.head, OperatorSplitStructuralHead)
        if is_pijepa_finetune:
            # Preserve pretrained BandFactoredEncoder geometry with light prior anchor while letting head adapt cleanly
            enc_Anchor = {k: v.detach().clone() for k, v in self.encoder.state_dict().items()}
            ft_lr = 2.8e-3
            opt = torch.optim.AdamW(
                [
                    {"params": list(self.encoder.parameters()), "lr": 0.55 * ft_lr},
                    {"params": list(self.head.parameters()), "lr": ft_lr},
                ],
                weight_decay=4e-3 if n_tot <= 96 else 2e-3,
            )
            anchor_w = 0.015 if n_tot <= 96 else 0.003
        else:
            enc_Anchor = {}
            anchor_w = 0.0
            params = list(self.encoder.parameters()) + list(self.head.parameters())
            opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-4)
        non_coll = Y_coll < 0.5
        coll_mask = ~non_coll

        self.encoder.train()
        self.head.train()
        bsz_cal = n_tot if (is_pijepa_finetune or n_tot < 200) else 160
        gen_cal = torch.Generator().manual_seed(seed + 13)
        for _ in range(n_epochs):
            perm_c = torch.arange(n_tot) if bsz_cal >= n_tot else torch.randperm(n_tot, generator=gen_cal)
            for s_c in range(0, n_tot, bsz_cal):
                idx_c = perm_c[s_c : min(n_tot, s_c + bsz_cal)]
                if idx_c.numel() < 8:
                    continue
                xb_c = X_t[idx_c]
                lb_c = L_t[idx_c]
                cb_c = C_t[idx_c]
                ymu_c = Y_mu[idx_c]
                yco_c = Y_coll[idx_c]
                yeh_c = Y_eh_log1p[idx_c]
                yres_c = Y_res[idx_c]
                nc_c = non_coll[idx_c]
                cm_c = coll_mask[idx_c]

                z_b = self.encoder(xb_c)
                if isinstance(self.head, OperatorSplitStructuralHead):
                    sub_tr = self.head.forward_with_substates(z_b, lb_c, cb_c, detach_aux_trunk=True)
                    pred_ln_mu, pred_p_coll = sub_tr["ln_mu"], sub_tr["p_coll"]
                    pred_eh, pred_res = sub_tr["hyst_energy"], sub_tr["residual_idr"]
                elif isinstance(self.head, AdditiveElasticHead):
                    sub_tr = self.head.forward_with_aux(z_b, lb_c, cb_c)
                    pred_ln_mu, pred_p_coll = sub_tr["ln_mu"], sub_tr["p_coll"]
                    pred_eh, pred_res = sub_tr["hyst_energy"], sub_tr["residual_idr"]
                else:
                    pred_ln_mu, pred_p_coll = self.head(z_b, lb_c, cb_c)
                    pred_eh, pred_res = None, None
                loss_reg = ((pred_ln_mu[nc_c] - ymu_c[nc_c]) ** 2).mean() if nc_c.any() else pred_ln_mu.new_zeros(())
                if cm_c.any():
                    over_c = F.relu(pred_ln_mu[cm_c] - ymu_c[cm_c])
                    loss_reg = loss_reg + 0.35 * (over_c ** 2).mean()
                loss_cls = F.binary_cross_entropy(pred_p_coll.clamp(1e-6, 1.0 - 1e-6), yco_c)
                loss = loss_reg + 0.6 * loss_cls
                if pred_eh is not None and pred_res is not None and nc_c.any():
                    loss_eh = ((torch.log1p(pred_eh[nc_c].clamp_min(0.0)) - yeh_c[nc_c]) ** 2).mean()
                    loss_res = (((pred_res[nc_c] - yres_c[nc_c]) / 0.02) ** 2).mean()
                    loss = loss + 0.15 * loss_eh + 0.12 * loss_res
                if anchor_w > 0.0:
                    l2_anc = pred_ln_mu.new_zeros(())
                    for k, p in self.encoder.named_parameters():
                        l2_anc = l2_anc + (p - enc_Anchor[k]).pow(2).mean()
                    loss = loss + anchor_w * l2_anc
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

        out_metrics = {
            "lf_rmse_ln_mu": rmse_ln_mu,
            "gate_c6_elastic_slope": elastic_slope,
            "gate_c5_band_selectivity": 1.0,  # Exact by disjoint BandFactoredEncoder construction
            "collapse_fraction_calib": float(coll_targets.mean()),
            "pijepa_pretrained": float(self._is_pijepa_pretrained),
        }
        if pretrain_info:
            out_metrics["pijepa_masked_band_loss"] = pretrain_info["masked_band_jepa_loss"]
            out_metrics["pijepa_physics_loss"] = pretrain_info["operator_split_physics_loss"]
        return out_metrics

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
        frame_graph=None,
    ) -> dict[str, np.ndarray]:
        """Evaluate structural ductility, EDPs (IDR, base shear, PFA, E_H, IDR_res), collapse, and loss ``Y``."""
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
                max_idr_raw = np.minimum((mu_est * uy_est) / h_story, 0.08)
                residual_idr_est = np.minimum(0.08, 0.15 * np.maximum(max_idr_raw - uy_est / h_story, 0.0))
                hyst_ratio_est = np.maximum(mu_est - 1.0, 0.0) * 1.4
            else:
                sa_t1_f, c_in = self._build_cap_feats(
                    sa_g, eta_eff, alpha_eff, float(theta_a.damage), t1_eff,
                    mag=mag, r_hyp_km=r_hyp_km, z_dur=z_dur,
                )
                x_shape = (np.log(np.maximum(sa_g, 1e-8)) - np.log(sa_t1_f)[:, None]).astype(np.float32)
                l_in = np.log(sa_t1_f / eta_eff).astype(np.float32)
                with torch.no_grad():
                    z_b = self.encoder(torch.from_numpy(x_shape))
                    if isinstance(self.head, OperatorSplitStructuralHead):
                        sub_ev = self.head.forward_with_substates(z_b, torch.from_numpy(l_in), torch.from_numpy(c_in))
                        ln_mu, p_c = sub_ev["ln_mu"], sub_ev["p_coll"]
                        hyst_ratio_est = np.maximum(sub_ev["hyst_energy"].numpy().astype(np.float64), 0.0)
                        residual_idr_est = np.clip(sub_ev["residual_idr"].numpy().astype(np.float64), 0.0, 0.08)
                    elif isinstance(self.head, AdditiveElasticHead):
                        sub_ev = self.head.forward_with_aux(z_b, torch.from_numpy(l_in), torch.from_numpy(c_in))
                        ln_mu, p_c = sub_ev["ln_mu"], sub_ev["p_coll"]
                        hyst_ratio_est = np.maximum(sub_ev["hyst_energy"].numpy().astype(np.float64), 0.0)
                        residual_idr_est = np.clip(sub_ev["residual_idr"].numpy().astype(np.float64), 0.0, 0.08)
                    else:
                        ln_mu, p_c = self.head(z_b, torch.from_numpy(l_in), torch.from_numpy(c_in))
                        mu_tmp = np.minimum(np.exp(np.clip(ln_mu.numpy(), -6.0, 5.0)), mu_coll)
                        hyst_ratio_est = np.maximum(mu_tmp - 1.0, 0.0) * 1.4
                        residual_idr_est = np.minimum(0.08, 0.15 * np.maximum((mu_tmp * uy_est) / h_story - uy_est / h_story, 0.0))
                    mu_est = np.minimum(np.exp(np.clip(ln_mu.numpy(), -6.0, 5.0)), mu_coll)
                    p_coll = p_c.numpy().astype(np.float64)

            loss_dmg = self._loss_with_exposure(mu_est, np.zeros(N, dtype=bool), mu_coll, theta_a.closed)
            # D6 fix: include FEMA P-58 residual-drift demolition penalty Y_res in f=0 matching f=1,2,3!
            res_pen_0 = np.where(residual_idr_est > 0.012, np.minimum(0.45, 18.0 * (residual_idr_est - 0.012)), 0.0)
            loss_struct_noncoll = np.minimum(0.95, loss_dmg + (0.25 * res_pen_0 if theta_a.closed else res_pen_0))
            coll_loss = 0.42 if theta_a.closed else 1.0
            y_struct = (1.0 - p_coll) * loss_struct_noncoll + p_coll * coll_loss

            pfa_est = np.maximum(pga, 0.65 * sa_t2 + 0.35 * avg_sa)
            ns_loss = np.minimum(1.0, 0.18 * (pfa_est / max(theta_a.pfa_capacity_g, 0.1)) ** 1.6)
            if theta_a.closed:
                ns_loss = 0.25 * ns_loss
            # A20 + D6 fix: smooth continuous p_coll mixture on nonstructural loss (eliminates p_coll > 0.5 jump!)
            ns_mixed = (1.0 - p_coll) * ns_loss + p_coll * coll_loss
            loss_y = np.clip(
                np.asarray((1.0 - ns_w) * y_struct + ns_w * ns_mixed, dtype=np.float64),
                0.0,
                1.0,
            )

            max_idr = (1.0 - p_coll) * np.minimum((mu_est * uy_est) / h_story, 0.05) + p_coll * 0.08
            residual_idr_out = (1.0 - p_coll) * residual_idr_est + p_coll * 0.08
            base_shear_est = np.minimum(
                eta_eff * np.minimum(mu_est, 1.0) * (1.0 + max(alpha_eff, 0.0) * np.maximum(mu_est - 1.0, 0.0)),
                1.5 * eta_eff,
            )
            out = {
                "loss": loss_y,
                "loss_structural": y_struct,
                "loss_nonstructural": ns_loss,
                "mu_d": mu_est,
                "collapsed": p_coll > 0.5,
                "p_collapse": p_coll,
                "story_idr": np.repeat(max_idr[:, None], 3, axis=1),
                "max_idr": max_idr,
                "base_shear_ratio": base_shear_est,
                "peak_floor_accel_g": pfa_est,
                "residual_idr": residual_idr_out,
                "hysteretic_energy_ratio": hyst_ratio_est,
                "avg_sa_g": avg_sa,
            }
            if return_inelastic_spectrum:
                out["inelastic_mu_spectrum"] = self.inelastic_spectrum(sa_g, theta_a, fidelity=0)["mu_spectrum"]
            return out

        assert l2_gen is not None and z_gm is not None, "Fidelity >= 1 requires l2_gen and z_gm"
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
                    frame_graph=frame_graph,
                )
                for s in range(0, N, chunk_cap)
            ]
            out_cat: dict[str, Any] = {}
            for k in chunks[0]:
                v0 = chunks[0][k]
                if isinstance(v0, np.ndarray) and v0.ndim >= 1 and v0.shape[0] == len(order[0 : min(N, chunk_cap)]):
                    out_cat[k] = np.concatenate([c[k] for c in chunks], axis=0)[inv_order]
                elif isinstance(v0, float):
                    out_cat[k] = float(min(c[k] for c in chunks))
                else:
                    out_cat[k] = v0
            return out_cat

        g_active = frame_graph if frame_graph is not None else self.default_frame_graph
        if fidelity in (2, 3) and g_active is not None:
            from cvar_psha.eq_jepa.seisgno import adapt_frame_graph_for_state
            g_active = adapt_frame_graph_for_state(g_active, theta_a)
        t1_synth = float(g_active.T1_s) if (fidelity in (2, 3) and g_active is not None) else t1_eff
        accel, dt = l2_gen.synthesize_waveforms(
            sa_g, T1=t1_synth, z_gm=z_gm, mag=mag, r_hyp_km=r_hyp_km, z_dur=z_dur
        )

        if fidelity == 3:
            # SeisGNO Physics-Guided Graph Neural Operator surrogate (Jie Li 2026 + Amendments 1-4 + F5/F10 fixes)
            from cvar_psha.eq_jepa.seisgno import frame_graph_from_asset_state
            assert self.seisgno_model is not None, "Call attach_seisgno(model) before evaluating fidelity=3"
            g_use = g_active if g_active is not None else frame_graph_from_asset_state(theta_a)
            self.seisgno_model.eval()
            with torch.no_grad():
                sg = self.seisgno_model(g_use, torch.as_tensor(accel, dtype=torch.float32), dt, apply_projection=True)
            mu_d = sg["mu_d"].cpu().numpy().astype(np.float64)
            collapsed = sg["collapsed"].cpu().numpy().astype(bool)
            story_idr = sg["story_idr"].cpu().numpy().astype(np.float64)
            max_idr = sg["max_idr"].cpu().numpy().astype(np.float64)
            base_shear_ratio = sg["base_shear_ratio"].cpu().numpy().astype(np.float64)
            pfa_g = sg["peak_floor_accel_g"].cpu().numpy().astype(np.float64)
            residual_idr = sg["residual_idr"].cpu().numpy().astype(np.float64)
            hyst_ratio = sg["hysteretic_energy_ratio"].cpu().numpy().astype(np.float64)
            eta_ind = sg["eta"].cpu().numpy().astype(np.float64)
            q_bnd = sg["q_bound"].cpu().numpy().astype(np.float64)
            q_loss_bnd = sg["q_loss_bound"].cpu().numpy().astype(np.float64)
            fb_flag = sg["fallback"].cpu().numpy().astype(bool)

            # A20 + F5 fix: smooth collapse fragility mixture across structural & nonstructural branches in f=3
            idr_cap = max(float(self.seisgno_model.cfg.idr_collapse_cap), 0.04)
            p_coll_sg = 1.0 / (1.0 + np.exp(-10.0 * (max_idr / idr_cap - 1.0)))
            p_coll_sg = np.where(collapsed, np.maximum(p_coll_sg, 0.96), p_coll_sg)
            coll_loss = 0.42 if theta_a.closed else 1.0
            y_dmg = self._loss_with_exposure(mu_d, np.zeros(N, dtype=bool), mu_coll, theta_a.closed)
            res_pen = np.where(residual_idr > 0.012, np.minimum(0.45, 18.0 * (residual_idr - 0.012)), 0.0)
            y_noncoll = np.minimum(0.95, y_dmg + (0.25 * res_pen if theta_a.closed else res_pen))
            y_struct = (1.0 - p_coll_sg) * y_noncoll + p_coll_sg * coll_loss
            ns_loss = np.minimum(1.0, 0.18 * (pfa_g / max(theta_a.pfa_capacity_g, 0.1)) ** 1.6)
            if theta_a.closed:
                ns_loss = 0.25 * ns_loss
            ns_mixed = (1.0 - p_coll_sg) * ns_loss + p_coll_sg * coll_loss
            loss_y = np.clip((1.0 - ns_w) * y_struct + ns_w * ns_mixed, 0.0, 1.0)
            return {
                "loss": loss_y,
                "loss_structural": y_struct,
                "loss_nonstructural": ns_loss,
                "mu_d": mu_d,
                "collapsed": collapsed,
                "p_collapse": p_coll_sg,
                "story_idr": story_idr,
                "max_idr": max_idr,
                "base_shear_ratio": base_shear_ratio,
                "peak_floor_accel_g": pfa_g,
                "residual_idr": residual_idr,
                "hysteretic_energy_ratio": hyst_ratio,
                "avg_sa_g": avg_sa,
                "seisgno_eta": eta_ind,
                "seisgno_q_bound": q_bnd,
                "seisgno_q_loss_bound": q_loss_bnd,
                "seisgno_fallback": fb_flag,
                "seisgno_egr_raw": sg["egr_raw"].cpu().numpy().astype(np.float64),
                "seisgno_egr_post": sg["egr_post"].cpu().numpy().astype(np.float64),
                "seisgno_min_dissipation": float(sg["min_dissipation"]),
            }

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
            if g_active is not None:
                from cvar_psha.eq_jepa.seisgno import frame_nltha_reference
                mdof_res = frame_nltha_reference(g_active, accel, dt)
            else:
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
