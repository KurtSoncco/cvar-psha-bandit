"""SeisGNO: Physics-Guided Graph Neural Operator for Real-Time Seismic Response
Prediction of Frame Structures (Jie Li, IEEE Access 2026), integrated with
CVaR-PSHA / H-JEPA (L3-L5) with four thermodynamical & gate-compatibility amendments.

Implements all mathematical modules of SeisGNO (Eqs. 2-28, Propositions 1-3):
1. Heterogeneous planar RC frame graph ``FrameStructureGraph`` with exact parameter-free
   Euler-Bernoulli assembly, static condensation ``K_L = K_rr - K_rc K_cc^{-1} K_cr`` (Eq. 3),
   Rayleigh damping ``C = alpha_R M + beta_R K`` (5% at modes 1 and min(3, N)),
   tributary gravity geometric stiffness ``K_G`` (Amendment 3: P-Delta sidesway collapse),
   closed-form yield displacement ``u_y = lambda_y * phi_{1,roof} / omega_1^2`` without
   pushover (Eq. 5), characteristic nondimensionalization (Eq. 4), and Buckingham pi
   similarity groups ``Pi_1, Pi_2, Pi_3`` (Eqs. 6-7, Table II).
2. ``FrameGraphEncoder``: 2-layer message-passing network (Eq. 8, SiLU, residual, LayerNorm).
3. ``TopologyAdaptiveModalSpectralLayer``: on-the-fly generalized eigenproblem
   ``K phi_m = omega_m^2 M phi_m`` (Eq. 9), 90% effective modal mass truncation ``N_phi <= 15``,
   union-find degenerate-mode spectral projector clustering (<1% frequency gap, Prop. 1),
   7-entry sign-invariant modal descriptor ``psi_m`` (Eq. 11), telescoping partition-of-unity
   raised-cosine normalized-frequency bands on ``omega/omega_m`` (Eq. 12, Gate G21),
   nu-grid cached complex kernel MLPs, and 1-hop residual graph channel ``K_theta^loc`` (Eq. 13).
4. ``MemberGSMHysteresisPICNN``: generalized-standard-material member free energy
   ``F_ij = F_ij^e(kappa - kappa^p) + F_ij^h(beta)`` (Eq. 14) with unconstrained-sign
   ``F^h`` (Amendment 2: allows softening while keeping ``D >= 0``) normalized by ``(F^h)'(0)=0``,
   multi-surface yield margins ``g_e = sqrt(s_hat_e^2 + d0^2) - sqrt(Y_{0,e}^2 + d0^2) + c_e^T Y_beta``
   (Amendment 1: exact elastic domain for machine-precision Gate C6 / G16), and an
   all-non-negative softplus PICNN dual dissipation potential ``Phi*_theta(Y; h_ij)`` (Eqs. 15-17)
   with exact analytic forward-mode gradient integrated by 4-substep fixed-point semi-implicit
   Euler, guaranteeing discrete Proposition 2 (``D_ij^k >= Phi*(Y*) >= 0``, Gate G17).
5. ``EnergyBalanceProjector``: relative seismic energy terms ``E_I, E_K, E_S, E_D, E_H`` plus
   gravity potential ``E_G = -0.5 u^T K_G u`` (Eqs. 20-21, Amendment 4), stepwise differentiable
   minimum-norm manifold projection (Eq. 22, disabled post-collapse), and Proposition 3
   drift-bound tracking ``sup_k |g_k^+| <= rho * eps_0 / (1 - rho)`` (Eq. 23, Gate G18).
6. ``OnlineErrorIndicatorAndFallback``: unprojected EOM residual + unprojected energy gap +
   99th-percentile-normalized modal Mahalanobis distance ``d_M`` (Eq. 24), monotone 8-knot
   piecewise-linear quantile regression ``Q_hat_{1-alpha}(eta)`` (Eq. 25) with split-conformal
   finite-sample inflation and OOD ``d_M`` guard (Gate G23).
7. ``SeisGNO``: residual-on-linear operator ``u = u_lin + w(z)`` with 2-sweep Picard coupling
   so ``z == 0 => u == u_lin`` to machine precision (Gate G16), exact equilibrium residual drift
   ``f_s(u_res, z_end) = 0``, and composite loss (Eq. 26) with detached ``L_eta``.
8. ``frame_nltha_reference``: fast multi-story nonlinear frame time-history solver supporting
   arbitrary topologies (2-20 stories) for training and zero-shot cross-topology validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
import torch.nn.functional as F

G_ACCEL = 9.81


# =============================================================================
# 1. Heterogeneous Frame Structure Graph, Assembly & Static Condensation
# =============================================================================

@dataclass
class FrameMember:
    """Single structural beam or column edge in heterogeneous graph G = (V, E)."""
    node_i: int
    node_j: int
    member_type: int          # 0 = column, 1 = beam
    length_m: float
    ei_nm2: float             # Flexural stiffness EI (N*m^2)
    ea_n: float               # Axial stiffness EA (N)
    my_nm: float              # Yield moment M_y (N*m)
    theta_y_rad: float        # Yield chord rotation theta_y (rad)
    theta_u_rad: float        # Ultimate chord rotation theta_u (rad)
    post_yield_ratio: float   # Member bilinear post-yield stiffness ratio a_m
    story_idx: int            # 1-based story index


@dataclass
class FrameStructureGraph:
    """Heterogeneous graph G=(V,E) of a planar multi-story RC frame + cached physics."""

    name: str
    n_stories: int
    n_bays: int
    span_m: float
    story_height_m: float
    fortification_intensity: float
    concrete_grade_mpa: float
    zeta: float

    # Full node coordinates (n_all_nodes, 2): (x, z) in m; base nodes 0..n_bays fixed
    node_coords: np.ndarray
    node_story: np.ndarray           # 0 for base, 1..n_stories for floors
    node_is_base: np.ndarray         # bool (n_all_nodes,)
    story_masses_kg: np.ndarray      # (N_s,) lumped story translational masses
    node_masses_kg: np.ndarray       # (n_free_nodes,) lumped mass per free joint
    members: list[FrameMember]

    # Condensed physical operators on N = n_stories horizontal floor DOFs (Eq. 3)
    # (floor rigid-diaphragm horizontal translations, 1 DOF per story => exact N=n_stories)
    M_L: np.ndarray                  # (N, N) diagonal mass matrix
    K_L: np.ndarray                  # (N, N) statically condensed elastic stiffness
    C_L: np.ndarray                  # (N, N) Rayleigh damping matrix (5% at modes 1 & min(3,N))
    K_G: np.ndarray                  # (N, N) gravity P-Delta geometric stiffness (Amendment 3)
    K_axial_L: np.ndarray            # (N, N) elastic axial/residual contribution so K_L = K_axial_L + sum B^T k_b B
    alpha_R: float
    beta_R: float

    # Static condensation recovery: u_c = T_cr @ u_r, and member-end rotation recovery B_mem
    T_cr: np.ndarray                 # (n_c, N)
    B_mem: np.ndarray                # (|E|, 2, N) maps u_r -> end chord rotations kappa_ij
    k_bend_mem: np.ndarray           # (|E|, 2, 2) local 2x2 Euler-Bernoulli bending stiffness
    my_mem: np.ndarray               # (|E|,) yield moments (N*m)
    theta_y_mem: np.ndarray          # (|E|,) yield rotations (rad)
    theta_u_mem: np.ndarray          # (|E|,) ultimate rotations (rad)
    alpha_mem: np.ndarray            # (|E|,) post-yield stiffness ratios
    member_type_mem: np.ndarray      # (|E|,) 0=col, 1=beam
    story_heights_arr: np.ndarray    # (N,)

    # Cached modal basis (Eq. 9) and characteristic scales (Eqs. 4-7)
    omega: np.ndarray                # (N,) circular frequencies (rad/s)
    phi: np.ndarray                  # (N, N) M-orthonormal modal matrix: phi^T M phi = I
    gamma_m: np.ndarray              # (N,) modal participation factors phi_m^T M iota
    xi_m: np.ndarray                 # (N,) modal damping ratios from Rayleigh C
    n_modes: int                     # N_phi <= 15 reaching 90% cumulative effective mass
    mode_clusters: list[list[int]]   # Union-find clusters for <1% near-degenerate frequencies (Prop. 1)
    modal_descriptors: np.ndarray    # (N_phi, 7) sign-invariant psi_m (Eq. 11)

    T1_s: float                      # Fundamental period T_1 = 2*pi/omega_1
    omega1: float                    # Fundamental circular frequency
    m_tot_kg: float                  # Total structural mass
    lambda_y: float                  # First-yield inertial load scale (Eq. 5)
    u_y_m: float                     # Equivalent yield roof displacement (Eq. 5)
    eta_eff: float                   # Equivalent base-shear yield ratio lambda_y / (Gamma_1 * g)
    xi_eq: float                     # Similarity group Pi_3 (Eq. 7)

    # Condensed story graph connectivity (for node/edge message passing on N story nodes)
    # Plus member-to-story incidence mapping
    edge_index: np.ndarray           # (2, |E_story|) story-graph directed edges for residual channel
    mem_story_nodes: np.ndarray      # (|E|, 2) endpoint story indices in 0..N-1 (base clamped to 0)
    node_features_base: np.ndarray   # (N, 5) nondimensionalized node features (before Pi_1,Pi_2,Pi_3)
    edge_features_base: np.ndarray   # (|E|, 6) nondimensionalized edge features (Table II)

    # Cached member stiffness norm for fast nondimensionalization
    col1_ei: float = 1.0
    col1_my: float = 1.0
    col1_ty: float = 1e-3

    # Optional capacity metadata for double-degradation prevention in MultiFidelityL3
    applied_damage: float | None = None
    applied_alpha_pv: float | None = None
    applied_eta: float | None = None

    def similarity_groups(self, accel_ms2: np.ndarray, dt: float) -> tuple[float, float, float]:
        """Compute Buckingham pi similarity groups (Pi_1, Pi_2, Pi_3) per Eqs. (6)-(7)."""
        a = np.asarray(accel_ms2, dtype=np.float64)
        a_max = float(np.max(np.abs(a))) + 1e-12
        # Characteristic ground-motion period T_g from energy-weighted FFT mean period (Rathje et al. 1998)
        n_fft = 1 << int(math.ceil(math.log2(max(len(a) * 2, 64))))
        freqs = np.fft.rfftfreq(n_fft, d=dt)
        spec2 = np.abs(np.fft.rfft(a, n=n_fft)) ** 2
        band = (freqs >= 0.25) & (freqs <= 20.0)
        if np.any(band) and float(spec2[band].sum()) > 1e-20:
            w_s = spec2[band]
            t_g = float(np.sum(w_s / freqs[band]) / np.sum(w_s))
        else:
            t_g = 0.45
        pi1 = float(np.clip(t_g / max(self.T1_s, 1e-4), 0.05, 10.0))
        pi2 = float(np.clip(a_max * (self.T1_s ** 2) / max(self.u_y_m, 1e-6), 0.0, 200.0))
        pi3 = float(self.xi_eq)
        return pi1, pi2, pi3

    def node_features_with_pi(self, pi1: float, pi2: float, pi3: float) -> np.ndarray:
        """Append global conditioning variables (Pi_1, Pi_2, Pi_3) to every node (Table II)."""
        n = self.n_stories
        pi_vec = np.broadcast_to(
            np.array([[math.log1p(pi1), math.log1p(pi2), pi3]], dtype=np.float32),
            (n, 3),
        )
        return np.concatenate([self.node_features_base, pi_vec], axis=1).astype(np.float32)

    def energy_scale(self) -> float:
        """Characteristic energy m_tot * u_y^2 * omega_1^2 (Eq. 4)."""
        return max(self.m_tot_kg * (self.u_y_m ** 2) * (self.omega1 ** 2), 1e-8)

    def force_scale(self) -> float:
        """Characteristic force m_tot * u_y * omega_1^2 (Eq. 4)."""
        return max(self.m_tot_kg * self.u_y_m * (self.omega1 ** 2), 1e-8)

    def permute_nodes(self, perm: np.ndarray) -> "FrameStructureGraph":
        """Relabel the N condensed story nodes by permutation ``perm`` (for Prop. 1 verification).

        If ``u' = P u`` with ``u'[new] = u[perm[new]]``, then ``M' = P M P^T``, ``K' = P K P^T``.
        """
        p = np.asarray(perm, dtype=int)
        inv_p = np.argsort(p)
        P_idx = np.ix_(p, p)
        M_new = self.M_L[P_idx].copy()
        K_new = self.K_L[P_idx].copy()
        C_new = self.C_L[P_idx].copy()
        KG_new = self.K_G[P_idx].copy()
        Kax_new = self.K_axial_L[P_idx].copy()
        B_new = self.B_mem[:, :, p].copy()
        T_cr_new = self.T_cr[:, p].copy()
        phi_new = self.phi[p, :].copy()
        # Recompute edge_index and mem_story_nodes in relabeled indices
        ei_new = np.vstack([inv_p[self.edge_index[0]], inv_p[self.edge_index[1]]])
        ms_new = inv_p[self.mem_story_nodes]
        nf_new = self.node_features_base[p].copy()
        sh_new = self.story_heights_arr[p].copy()
        sm_new = self.story_masses_kg[p].copy()
        return FrameStructureGraph(
            name=f"{self.name}_perm",
            n_stories=self.n_stories,
            n_bays=self.n_bays,
            span_m=self.span_m,
            story_height_m=self.story_height_m,
            fortification_intensity=self.fortification_intensity,
            concrete_grade_mpa=self.concrete_grade_mpa,
            zeta=self.zeta,
            node_coords=self.node_coords.copy(),
            node_story=self.node_story.copy(),
            node_is_base=self.node_is_base.copy(),
            story_masses_kg=sm_new,
            node_masses_kg=self.node_masses_kg.copy(),
            members=list(self.members),
            M_L=M_new,
            K_L=K_new,
            C_L=C_new,
            K_G=KG_new,
            K_axial_L=Kax_new,
            alpha_R=self.alpha_R,
            beta_R=self.beta_R,
            T_cr=T_cr_new,
            B_mem=B_new,
            k_bend_mem=self.k_bend_mem.copy(),
            my_mem=self.my_mem.copy(),
            theta_y_mem=self.theta_y_mem.copy(),
            theta_u_mem=self.theta_u_mem.copy(),
            alpha_mem=self.alpha_mem.copy(),
            member_type_mem=self.member_type_mem.copy(),
            story_heights_arr=sh_new,
            omega=self.omega.copy(),
            phi=phi_new,
            gamma_m=self.gamma_m.copy(),
            xi_m=self.xi_m.copy(),
            n_modes=self.n_modes,
            mode_clusters=[list(c) for c in self.mode_clusters],
            modal_descriptors=self.modal_descriptors.copy(),
            T1_s=self.T1_s,
            omega1=self.omega1,
            m_tot_kg=self.m_tot_kg,
            lambda_y=self.lambda_y,
            u_y_m=self.u_y_m,
            eta_eff=self.eta_eff,
            xi_eq=self.xi_eq,
            edge_index=ei_new,
            mem_story_nodes=ms_new,
            node_features_base=nf_new,
            edge_features_base=self.edge_features_base.copy(),
            col1_ei=self.col1_ei,
            col1_my=self.col1_my,
            col1_ty=self.col1_ty,
            applied_damage=self.applied_damage,
            applied_alpha_pv=self.applied_alpha_pv,
            applied_eta=self.applied_eta,
        )


def _solve_generalized_modal_basis(
    M_L: np.ndarray,
    K_L: np.ndarray,
    C_L: np.ndarray,
    node_heights_norm: np.ndarray,
    mass_cum_threshold: float = 0.90,
    max_modes: int = 15,
    cluster_tol: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[list[int]], np.ndarray]:
    """Solve K phi = omega^2 M phi via Cholesky, enforce M-orthonormality, cluster near-degenerate modes."""
    n = M_L.shape[0]
    m_diag = np.diag(M_L)
    inv_sqrt_m = 1.0 / np.sqrt(np.maximum(m_diag, 1e-12))
    A = (inv_sqrt_m[:, None] * K_L) * inv_sqrt_m[None, :]
    A = 0.5 * (A + A.T)
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = np.maximum(eigvals, 1e-8)
    omega = np.sqrt(eigvals)
    phi = inv_sqrt_m[:, None] * eigvecs  # phi^T M phi = I exactly

    iota = np.ones(n, dtype=np.float64)
    gamma_m = phi.T @ (M_L @ iota)  # modal participation factors
    m_eff = gamma_m ** 2
    m_tot = float(np.sum(m_diag))
    cum_mass = np.cumsum(m_eff) / max(m_tot, 1e-12)
    idx_reach = int(np.searchsorted(cum_mass, mass_cum_threshold))
    n_modes = min(max(idx_reach + 1, 1), min(n, max_modes))

    # Modal damping ratios xi_m = (phi_m^T C phi_m) / (2 * omega_m)
    c_modal = np.einsum("im,ij,jm->m", phi, C_L, phi)
    xi_m = c_modal / np.maximum(2.0 * omega, 1e-8)

    # Union-find clustering for modes within cluster_tol (1%) relative frequency gap (Prop. 1)
    clusters: list[list[int]] = []
    cur = [0]
    for m in range(1, n_modes):
        if abs(omega[m] - omega[cur[-1]]) / max(omega[cur[-1]], 1e-8) < cluster_tol:
            cur.append(m)
        else:
            clusters.append(cur)
            cur = [m]
    clusters.append(cur)

    # 7-entry sign-invariant modal descriptor psi_m (Eq. 11):
    # [omega_m/omega_1, |Gamma_m|/sqrt(m_tot), xi_m, mu1_h, mu2_h, mu3_h, frac_upper_third]
    # Note: normalizing |Gamma_m| by sqrt(m_tot) makes psi_m strictly dimensionless across scales!
    h_norm = np.asarray(node_heights_norm, dtype=np.float64)
    psi = np.zeros((n_modes, 7), dtype=np.float64)
    sqrt_mtot = math.sqrt(max(m_tot, 1e-12))
    upper_mask = h_norm >= (2.0 / 3.0 - 1e-9)

    for cl in clusters:
        # Cluster-averaged squared modal weights are strictly invariant to orthogonal rotations in eigenspace!
        phi_sq_cl = np.mean(phi[:, cl] ** 2, axis=1)  # (N,)
        w_mass = m_diag * phi_sq_cl
        w_sum = max(float(np.sum(w_mass)), 1e-12)
        p_h = w_mass / w_sum
        mu1 = float(np.sum(p_h * h_norm))
        mu2 = float(np.sum(p_h * (h_norm ** 2)))
        mu3 = float(np.sum(p_h * (h_norm ** 3)))
        f_top = float(np.sum(p_h[upper_mask]))
        w_cl = float(np.mean(omega[cl]))
        g_cl = math.sqrt(float(np.mean(gamma_m[cl] ** 2))) / sqrt_mtot
        xi_cl = float(np.mean(xi_m[cl]))
        for m in cl:
            psi[m] = [w_cl / max(omega[0], 1e-8), g_cl, xi_cl, mu1, mu2, mu3, f_top]

    return omega, phi, gamma_m, xi_m, n_modes, clusters, psi


def build_rc_frame_graph(
    n_stories: int = 3,
    n_bays: int = 2,
    span_m: float = 6.0,
    story_height_m: float = 3.5,
    fortification_intensity: float = 7.5,
    concrete_grade_mpa: float = 35.0,
    zeta: float = 0.05,
    damage: float = 0.0,
    post_yield_ratio: float = -0.02,
    gravity_pdelta_factor: float = 1.0,
    stiffness_scale: float = 1.0,
    strength_scale: float = 1.0,
    name: str | None = None,
) -> FrameStructureGraph:
    """Assemble a code-proportioned planar RC frame graph G=(V,E) and condense to N=n_stories DOFs.

    Code-proportioned empirical scaling (consistent with Jie Li 2026 §4.1: 3-20 stories,
    4-8 m spans, 2-6 bays, C30-C50 concrete, seismic intensity 7-8.5 degrees):
      - Concrete elastic modulus E_c = 4700 * sqrt(f'_c) MPa (ACI 318), cracked inertia 0.55 I_g.
      - Column cross-sections taper gently upward; beam depths scale with span (~L/10).
      - Yield moments M_y scale with fortification intensity (0.10g / 0.15g / 0.20g / 0.30g)
        and design gravity + seismic shear demand so T_1 ~ 0.10 * N_stories (s).
      - Exact Euler-Bernoulli stiffness assembly with rigid-diaphragm floor horizontal DOFs
        and joint rotations statically condensed out via Eq. (3).
    """
    ns = int(max(2, n_stories))
    nb = int(max(1, n_bays))
    n_cols_line = nb + 1
    d = float(np.clip(damage, 0.0, 0.92))

    # Material modulus (Pa)
    e_c = 4700.0 * math.sqrt(max(concrete_grade_mpa, 20.0)) * 1e6
    # Seismic intensity factor (intensity 7 -> 0.10g, 7.5 -> 0.15g, 8 -> 0.20g, 8.5 -> 0.30g)
    inten_factor = 0.10 * (2.0 ** ((fortification_intensity - 7.0) / 1.0))

    # Story lumped mass: tributary floor area (nb * span_m * span_m) * ~950 kg/m^2
    tributary_width = span_m
    floor_area = nb * span_m * tributary_width
    story_masses = np.full(ns, floor_area * 950.0, dtype=np.float64)
    story_masses[-1] *= 0.85  # Roof slightly lighter
    story_heights = np.full(ns, story_height_m, dtype=np.float64)
    story_heights[0] = story_height_m * 1.12  # Slightly taller ground story (realistic RC frame)

    # Node coordinates: (ns + 1) levels x (nb + 1) column lines
    n_all_nodes = (ns + 1) * n_cols_line
    node_coords = np.zeros((n_all_nodes, 2), dtype=np.float64)
    node_story = np.zeros(n_all_nodes, dtype=int)
    node_is_base = np.zeros(n_all_nodes, dtype=bool)
    z_levels = np.concatenate([[0.0], np.cumsum(story_heights)])
    for s in range(ns + 1):
        for j in range(n_cols_line):
            nid = s * n_cols_line + j
            node_coords[nid] = [j * span_m, z_levels[s]]
            node_story[nid] = s
            node_is_base[nid] = (s == 0)

    # Design column & beam sections by story so T_1 ~ 0.10-0.12 * N_s and base shear ratio ~ 0.16-0.30
    # Damage degrades stiffness (1 - 0.35*d), strength (1 - 0.50*d), and ductility capacity
    stiff_dmg = max(1.0 - 0.35 * d, 0.25) * stiffness_scale
    str_dmg = max(1.0 - 0.50 * d, 0.25) * strength_scale
    alpha_eff = float(post_yield_ratio - 0.04 * d)

    # Target story base-story column dimension scales with ns^(0.42) and intensity^(0.25)
    # Proportioned for realistic RC code periods T_1 ~ 0.10-0.14 * N_stories (3-story ~0.48s, 10-story ~1.25s)
    b_col_base = np.clip(0.52 * ((ns / 3.0) ** 0.38) * ((inten_factor / 0.15) ** 0.18) * ((span_m / 6.0) ** 0.25), 0.42, 1.15)
    h_beam_base = np.clip(0.115 * span_m * ((inten_factor / 0.15) ** 0.10), 0.45, 0.95)
    b_beam = 0.55 * h_beam_base

    # Base yield shear demand estimate for code-proportioned M_y (including RC overstrength Omega_0 ~ 1.5)
    m_tot = float(story_masses.sum())
    base_shear_design = m_tot * G_ACCEL * np.clip(0.27 * (inten_factor / 0.15) ** 0.55 * ((3.0 / ns) ** 0.22), 0.14, 0.52)

    members: list[FrameMember] = []
    # Columns: connect (s-1, j) -> (s, j)
    for s in range(1, ns + 1):
        taper = 1.0 - 0.35 * ((s - 1) / max(ns - 1, 1))
        b_col = b_col_base * (taper ** 0.35)
        i_col_cr = 0.55 * (b_col ** 4) / 12.0  # Cracked concrete column inertia
        ei_col = e_c * i_col_cr * stiff_dmg
        ea_col = e_c * (b_col ** 2) * stiff_dmg
        # Cumulative story shear fraction above story s
        shear_frac = float(np.sum(story_masses[s - 1:]) / m_tot)
        v_story = base_shear_design * (shear_frac ** 0.85)
        # Interior columns carry slightly more moment than exterior columns
        for j in range(n_cols_line):
            is_ext = (j == 0) or (j == n_cols_line - 1)
            col_share = (0.85 if is_ext else 1.15) / (0.85 * 2 + 1.15 * max(n_cols_line - 2, 0))
            # Portal-frame moment demand M_col ~ V_col * h_s / 2, strong-column overstrength 1.25
            my_col = 1.25 * (v_story * col_share * story_heights[s - 1] * 0.55) * str_dmg
            theta_y_col = max(my_col * story_heights[s - 1] / (6.0 * max(ei_col, 1.0)), 1.5e-3)
            theta_u_col = max(theta_y_col * (7.5 * (1.0 - 0.35 * d)), 0.025)
            members.append(
                FrameMember(
                    node_i=(s - 1) * n_cols_line + j,
                    node_j=s * n_cols_line + j,
                    member_type=0,
                    length_m=float(story_heights[s - 1]),
                    ei_nm2=float(ei_col),
                    ea_n=float(ea_col),
                    my_nm=float(my_col),
                    theta_y_rad=float(theta_y_col),
                    theta_u_rad=float(theta_u_col),
                    post_yield_ratio=alpha_eff,
                    story_idx=s,
                )
            )

    # Beams: connect (s, j) -> (s, j+1)
    for s in range(1, ns + 1):
        taper = 1.0 - 0.25 * ((s - 1) / max(ns - 1, 1))
        h_bm = h_beam_base * (taper ** 0.25)
        i_bm_cr = 0.40 * b_beam * (h_bm ** 3) / 12.0  # Cracked RC beam
        ei_bm = e_c * i_bm_cr * stiff_dmg
        ea_bm = e_c * (b_beam * h_bm) * stiff_dmg
        shear_frac = float(np.sum(story_masses[s - 1:]) / m_tot)
        v_story = base_shear_design * (shear_frac ** 0.85)
        # Weak-beam strong-column design: beam M_y ~ 0.80 * adjacent column demand
        my_bm = 0.80 * (v_story / max(nb, 1) * story_heights[s - 1] * 0.50) * str_dmg
        theta_y_bm = max(my_bm * span_m / (6.0 * max(ei_bm, 1.0)), 1.5e-3)
        theta_u_bm = max(theta_y_bm * (9.5 * (1.0 - 0.35 * d)), 0.035)
        for j in range(nb):
            members.append(
                FrameMember(
                    node_i=s * n_cols_line + j,
                    node_j=s * n_cols_line + (j + 1),
                    member_type=1,
                    length_m=float(span_m),
                    ei_nm2=float(ei_bm),
                    ea_n=float(ea_bm),
                    my_nm=float(my_bm),
                    theta_y_rad=float(theta_y_bm),
                    theta_u_rad=float(theta_u_bm),
                    post_yield_ratio=alpha_eff,
                    story_idx=s,
                )
            )

    # --- Exact Euler-Bernoulli Global Assembly (Rigid-Diaphragm Floor DOFs + Joint Rotations) ---
    # Retained DOFs r (size ns): horizontal translation u_s for each floor s=1..ns
    # Condensed DOFs c (size n_c = ns * n_cols_line): joint rotation theta_(s,j) at all free joints
    n_r = ns
    n_c = ns * n_cols_line
    n_dof = n_r + n_c

    def rot_dof(story_1based: int, col_j: int) -> int:
        return n_r + (story_1based - 1) * n_cols_line + col_j

    K_full = np.zeros((n_dof, n_dof), dtype=np.float64)
    n_mem = len(members)
    # Build incidence matrix A_mem: (n_mem, 2, n_dof) mapping full DOF vector -> local end chord rotations kappa_ij
    A_mem = np.zeros((n_mem, 2, n_dof), dtype=np.float64)
    k_bend_mem = np.zeros((n_mem, 2, 2), dtype=np.float64)

    for m_idx, mem in enumerate(members):
        L = mem.length_m
        k_loc = (mem.ei_nm2 / L) * np.array([[4.0, 2.0], [2.0, 4.0]], dtype=np.float64)
        k_bend_mem[m_idx] = k_loc
        s_i = node_story[mem.node_i]
        s_j = node_story[mem.node_j]
        c_i = mem.node_i % n_cols_line
        c_j = mem.node_j % n_cols_line

        if mem.member_type == 0:
            # Column from story s_i to s_j = s_i + 1
            # Chord rotation psi = (u_{s_j} - u_{s_i}) / L
            # End chord rotations: kappa_1 = theta_i - psi, kappa_2 = theta_j - psi
            if s_i > 0:
                A_mem[m_idx, 0, rot_dof(s_i, c_i)] = 1.0
                A_mem[m_idx, 0, s_i - 1] += 1.0 / L
                A_mem[m_idx, 1, s_i - 1] += 1.0 / L
            A_mem[m_idx, 1, rot_dof(s_j, c_j)] = 1.0
            A_mem[m_idx, 0, s_j - 1] -= 1.0 / L
            A_mem[m_idx, 1, s_j - 1] -= 1.0 / L
        else:
            # Beam at story s_i = s_j: rigid diaphragm => zero chord sway, kappa_1 = theta_i, kappa_2 = theta_j
            A_mem[m_idx, 0, rot_dof(s_i, c_i)] = 1.0
            A_mem[m_idx, 1, rot_dof(s_j, c_j)] = 1.0

        K_full += A_mem[m_idx].T @ k_loc @ A_mem[m_idx]

    # Static condensation (Eq. 3): K_L = K_rr - K_rc K_cc^{-1} K_cr, u_c = -K_cc^{-1} K_cr u_r
    K_rr = K_full[:n_r, :n_r]
    K_rc = K_full[:n_r, n_r:]
    K_cr = K_full[n_r:, :n_r]
    K_cc = K_full[n_r:, n_r:]
    T_cr = -np.linalg.solve(K_cc, K_cr)            # (n_c, n_r)
    K_L = K_rr + K_rc @ T_cr
    K_L = 0.5 * (K_L + K_L.T)
    M_L = np.diag(story_masses)

    # Recovery matrix R_cond = [I_r; T_cr] maps u_r -> full DOF vector
    R_cond = np.vstack([np.eye(n_r, dtype=np.float64), T_cr])  # (n_dof, n_r)
    B_mem = np.einsum("mij,jr->mir", A_mem, R_cond)            # (n_mem, 2, n_r)

    # Verify exact virtual work decomposition: sum_m B_m^T k_m B_m == K_L
    K_from_mem = np.einsum("mir,mij,mjs->rs", B_mem, k_bend_mem, B_mem)
    K_axial_L = 0.5 * ((K_L - K_from_mem) + (K_L - K_from_mem).T)
    # Clean numerical roundoff (for pure flexural frame K_axial_L is ~0 to 1e-10*||K_L||)
    if np.linalg.norm(K_axial_L) < 1e-9 * np.linalg.norm(K_L):
        K_axial_L = np.zeros_like(K_L)

    # Gravity P-Delta geometric stiffness matrix K_G (Amendment 3)
    # Cumulative gravity load above story s: P_s = sum_{k=s..ns} m_k * g
    K_G = np.zeros((n_r, n_r), dtype=np.float64)
    for s in range(ns):
        p_grav = float(np.sum(story_masses[s:])) * G_ACCEL * gravity_pdelta_factor
        k_g_s = p_grav / story_heights[s]
        if s == 0:
            K_G[0, 0] += k_g_s
        else:
            K_G[s, s] += k_g_s
            K_G[s - 1, s - 1] += k_g_s
            K_G[s, s - 1] -= k_g_s
            K_G[s - 1, s] -= k_g_s

    # Initial undamped eigenproblem to compute Rayleigh damping C = alpha_R M + beta_R K (5% at modes 1 & min(3,N))
    inv_sm = 1.0 / np.sqrt(story_masses)
    eig0 = np.maximum(np.linalg.eigvalsh((inv_sm[:, None] * K_L) * inv_sm[None, :]), 1e-8)
    w_all = np.sqrt(eig0)
    w1 = float(w_all[0])
    w3 = float(w_all[min(2, ns - 1)])
    alpha_R = 2.0 * zeta * w1 * w3 / max(w1 + w3, 1e-8)
    beta_R = 2.0 * zeta / max(w1 + w3, 1e-8)
    C_L = alpha_R * M_L + beta_R * K_L

    # Full modal basis & 7-entry sign-invariant descriptors (Eqs. 9, 11)
    h_norm = z_levels[1:] / max(float(z_levels[-1]), 1e-6)
    omega, phi, gamma_m, xi_m, n_modes, clusters, psi = _solve_generalized_modal_basis(
        M_L, K_L, C_L, h_norm, mass_cum_threshold=0.90, max_modes=15, cluster_tol=0.01
    )

    # Equivalent yield displacement without pushover (Eq. 5 / §2.3): u^(1) = phi_1 / omega_1^2
    phi1 = phi[:, 0]
    if phi1[-1] < 0.0:
        phi1 = -phi1  # canonical sign only for positive u_y definition; operators remain sign-invariant
    u1 = phi1 / (omega[0] ** 2)
    kappa1 = np.einsum("mir,r->mi", B_mem, u1)
    s1 = np.einsum("mij,mj->mi", k_bend_mem, kappa1)
    my_mem = np.array([m.my_nm for m in members], dtype=np.float64)
    theta_y_mem = np.array([m.theta_y_rad for m in members], dtype=np.float64)
    theta_u_mem = np.array([m.theta_u_rad for m in members], dtype=np.float64)
    alpha_mem = np.array([m.post_yield_ratio for m in members], dtype=np.float64)
    member_type_mem = np.array([m.member_type for m in members], dtype=int)

    s1_max = np.maximum(np.max(np.abs(s1), axis=1), 1e-12)
    lambda_y = float(np.min(my_mem / s1_max))
    u_y_m = float(max(lambda_y * abs(u1[-1]), 1e-5))
    T1_s = float(2.0 * math.pi / omega[0])
    eta_eff = float(lambda_y / max(abs(float(gamma_m[0])) * G_ACCEL, 1e-8))

    # Similarity group Pi_3 = xi_eq (Eq. 7) via analytical RC Takeda-pinched cyclic energy at 2 * theta_y
    # For pinched RC fiber section at mu=2 (pinching factor kappa_rc ~ 0.28-0.36 depending on grade/confinement):
    # yields Pi_3 in [0.12, 0.17] matching Jie Li (2026) §3.1!
    a_cyc = np.clip(alpha_mem, -0.15, 0.30)
    kappa_rc = np.clip(0.28 + 0.0025 * (concrete_grade_mpa - 30.0) + 0.025 * (fortification_intensity - 7.0), 0.22, 0.40)
    e_d_cyc = kappa_rc * 4.0 * my_mem * theta_y_mem * (1.0 - a_cyc)
    e_s0_cyc = my_mem * theta_y_mem * (1.0 + a_cyc)
    xi_eq = float(zeta + (1.0 / (4.0 * math.pi)) * float(np.sum(e_d_cyc)) / max(float(np.sum(e_s0_cyc)), 1e-12))

    # Build story-graph connectivity (1-hop chain + 2-hop structural coupling)
    src_e, dst_e = [], []
    for s in range(ns - 1):
        src_e.extend([s, s + 1])
        dst_e.extend([s + 1, s])
    edge_index = np.array([src_e, dst_e], dtype=np.int64)

    # Map every member to condensed story node indices in 0..ns-1
    mem_story_nodes = np.zeros((n_mem, 2), dtype=np.int64)
    for m_idx, mem in enumerate(members):
        si = max(0, node_story[mem.node_i] - 1)
        sj = max(0, node_story[mem.node_j] - 1)
        mem_story_nodes[m_idx] = [si, sj]

    # Table II nondimensionalized node features (N, 5): [m_i/m_tot, z_i/H, story/N, is_base_adj, is_roof]
    node_features_base = np.zeros((ns, 5), dtype=np.float32)
    for s in range(ns):
        node_features_base[s] = [
            float(story_masses[s] / m_tot),
            float(h_norm[s]),
            float((s + 1) / ns),
            1.0 if s == 0 else 0.0,
            1.0 if s == ns - 1 else 0.0,
        ]

    # Table II nondimensionalized edge features (|E|, 6):
    # [EI/EI_col1, L/L_mean, M_y/M_y_col1, theta_u/theta_y_col1, is_col, is_beam]
    col1 = members[0]
    col1_ei = max(col1.ei_nm2, 1.0)
    col1_my = max(col1.my_nm, 1.0)
    col1_ty = max(col1.theta_y_rad, 1e-5)
    mean_l = max(float(np.mean([m.length_m for m in members])), 1e-3)
    edge_features_base = np.zeros((n_mem, 6), dtype=np.float32)
    for m_idx, mem in enumerate(members):
        edge_features_base[m_idx] = [
            float(mem.ei_nm2 / col1_ei),
            float(mem.length_m / mean_l),
            float(mem.my_nm / col1_my),
            float(mem.theta_u_rad / col1_ty),
            1.0 if mem.member_type == 0 else 0.0,
            1.0 if mem.member_type == 1 else 0.0,
        ]

    node_masses_free = np.repeat(story_masses / n_cols_line, n_cols_line)
    tag = name or f"RC_{ns}S_{nb}B_L{span_m:.0f}m_I{fortification_intensity:.1f}"

    return FrameStructureGraph(
        name=tag,
        n_stories=ns,
        n_bays=nb,
        span_m=span_m,
        story_height_m=story_height_m,
        fortification_intensity=fortification_intensity,
        concrete_grade_mpa=concrete_grade_mpa,
        zeta=zeta,
        node_coords=node_coords,
        node_story=node_story,
        node_is_base=node_is_base,
        story_masses_kg=story_masses,
        node_masses_kg=node_masses_free,
        members=members,
        M_L=M_L,
        K_L=K_L,
        C_L=C_L,
        K_G=K_G,
        K_axial_L=K_axial_L,
        alpha_R=alpha_R,
        beta_R=beta_R,
        T_cr=T_cr,
        B_mem=B_mem,
        k_bend_mem=k_bend_mem,
        my_mem=my_mem,
        theta_y_mem=theta_y_mem,
        theta_u_mem=theta_u_mem,
        alpha_mem=alpha_mem,
        member_type_mem=member_type_mem,
        story_heights_arr=story_heights,
        omega=omega,
        phi=phi,
        gamma_m=gamma_m,
        xi_m=xi_m,
        n_modes=n_modes,
        mode_clusters=clusters,
        modal_descriptors=psi,
        T1_s=T1_s,
        omega1=float(omega[0]),
        m_tot_kg=m_tot,
        lambda_y=lambda_y,
        u_y_m=u_y_m,
        eta_eff=eta_eff,
        xi_eq=xi_eq,
        edge_index=edge_index,
        mem_story_nodes=mem_story_nodes,
        node_features_base=node_features_base,
        edge_features_base=edge_features_base,
        col1_ei=col1_ei,
        col1_my=col1_my,
        col1_ty=col1_ty,
        applied_damage=d,
        applied_alpha_pv=alpha_eff,
        applied_eta=eta_eff,
    )


def frame_graph_from_asset_state(
    theta_a,
    n_stories: int = 3,
    n_bays: int = 2,
    span_m: float = 6.0,
    name: str | None = None,
) -> FrameStructureGraph:
    """Build a ``FrameStructureGraph`` calibrated to match ``AssetCapacityState`` (T1, eta, alpha_pv, damage)."""
    eta_eff_tgt, alpha_eff_tgt, t1_eff_tgt = theta_a.effective_params()
    base_g = build_rc_frame_graph(
        n_stories=n_stories,
        n_bays=n_bays,
        span_m=span_m,
        story_height_m=theta_a.story_height_m,
        zeta=theta_a.zeta,
        damage=0.0,
        post_yield_ratio=alpha_eff_tgt,
        name=name,
    )
    stiff_scale = (base_g.T1_s / max(t1_eff_tgt, 0.10)) ** 2
    str_scale = eta_eff_tgt / max(base_g.eta_eff, 1e-4)
    g = build_rc_frame_graph(
        n_stories=n_stories,
        n_bays=n_bays,
        span_m=span_m,
        story_height_m=theta_a.story_height_m,
        zeta=theta_a.zeta,
        damage=0.0,
        post_yield_ratio=alpha_eff_tgt,
        stiffness_scale=stiff_scale,
        strength_scale=str_scale,
        name=name,
    )
    g.applied_damage = float(np.clip(theta_a.damage, 0.0, 0.95))
    g.applied_alpha_pv = float(alpha_eff_tgt)
    g.applied_eta = float(eta_eff_tgt)
    return g


def adapt_frame_graph_for_state(
    graph: FrameStructureGraph,
    theta_a,
) -> FrameStructureGraph:
    """Apply only incremental damage if ``graph`` is undamaged/less-damaged than ``theta_a``.

    Prevents double-degradation when ``graph`` already encodes ``theta_a.damage`` (e.g., from
    ``PortfolioSiteSpec.get_frame_graph()`` or ``frame_graph_from_asset_state``) or when
    ``graph.applied_damage is None`` (externally calibrated graph).
    """
    if graph.applied_damage is None:
        return graph
    d_app = float(np.clip(graph.applied_damage, 0.0, 0.92))
    d_tgt = float(np.clip(getattr(theta_a, "damage", 0.0), 0.0, 0.92))
    if d_tgt <= d_app + 1e-9:
        return graph

    r_k = max(1.0 - 0.35 * d_tgt, 0.25) / max(1.0 - 0.35 * d_app, 0.25)
    r_f = max(1.0 - 0.50 * d_tgt, 0.25) / max(1.0 - 0.50 * d_app, 0.25)
    r_tu = max(1.0 - 0.35 * d_tgt, 0.25) / max(1.0 - 0.35 * d_app, 0.25)

    M_L = graph.M_L.copy()
    K_L = r_k * graph.K_L
    K_axial_L = r_k * graph.K_axial_L
    k_bend_mem = r_k * graph.k_bend_mem
    my_mem = r_f * graph.my_mem
    theta_y_mem = np.maximum(graph.theta_y_mem * (r_f / max(r_k, 1e-8)), 1.5e-3)
    tu_floor = np.where(graph.member_type_mem == 0, 0.025, 0.035)
    theta_u_mem = np.maximum(graph.theta_u_mem * r_tu, tu_floor)
    alpha_mem = graph.alpha_mem - 0.04 * (d_tgt - d_app)

    ns = graph.n_stories
    story_masses = np.diag(M_L)
    inv_sm = 1.0 / np.sqrt(np.maximum(story_masses, 1e-12))
    eig0 = np.maximum(np.linalg.eigvalsh((inv_sm[:, None] * K_L) * inv_sm[None, :]), 1e-8)
    w_all = np.sqrt(eig0)
    w1 = float(w_all[0])
    w3 = float(w_all[min(2, ns - 1)])
    alpha_R = 2.0 * graph.zeta * w1 * w3 / max(w1 + w3, 1e-8)
    beta_R = 2.0 * graph.zeta / max(w1 + w3, 1e-8)
    C_L = alpha_R * M_L + beta_R * K_L

    z_levels = np.concatenate([[0.0], np.cumsum(graph.story_heights_arr)])
    h_norm = z_levels[1:] / max(float(z_levels[-1]), 1e-6)
    omega, phi, gamma_m, xi_m, n_modes, clusters, psi = _solve_generalized_modal_basis(
        M_L, K_L, C_L, h_norm, mass_cum_threshold=0.90, max_modes=15, cluster_tol=0.01
    )

    phi1 = phi[:, 0]
    if phi1[-1] < 0.0:
        phi1 = -phi1
    u1 = phi1 / (omega[0] ** 2)
    kappa1 = np.einsum("mir,r->mi", graph.B_mem, u1)
    s1 = np.einsum("mij,mj->mi", k_bend_mem, kappa1)
    s1_max = np.maximum(np.max(np.abs(s1), axis=1), 1e-12)
    lambda_y = float(np.min(my_mem / s1_max))
    u_y_m = float(max(lambda_y * abs(u1[-1]), 1e-5))
    T1_s = float(2.0 * math.pi / omega[0])
    eta_eff = float(lambda_y / max(abs(float(gamma_m[0])) * G_ACCEL, 1e-8))

    members_new = [
        FrameMember(
            node_i=m.node_i,
            node_j=m.node_j,
            member_type=m.member_type,
            length_m=m.length_m,
            ei_nm2=float(m.ei_nm2 * r_k),
            ea_n=float(m.ea_n * r_k),
            my_nm=float(my_mem[idx]),
            theta_y_rad=float(theta_y_mem[idx]),
            theta_u_rad=float(theta_u_mem[idx]),
            post_yield_ratio=float(alpha_mem[idx]),
            story_idx=m.story_idx,
        )
        for idx, m in enumerate(graph.members)
    ]

    col1 = members_new[0]
    col1_ei = max(col1.ei_nm2, 1.0)
    col1_my = max(col1.my_nm, 1.0)
    col1_ty = max(col1.theta_y_rad, 1e-5)
    mean_l = max(float(np.mean([m.length_m for m in members_new])), 1e-3)
    edge_features_base = np.zeros_like(graph.edge_features_base)
    for m_idx, mem in enumerate(members_new):
        edge_features_base[m_idx] = [
            float(mem.ei_nm2 / col1_ei),
            float(mem.length_m / mean_l),
            float(mem.my_nm / col1_my),
            float(mem.theta_u_rad / col1_ty),
            1.0 if mem.member_type == 0 else 0.0,
            1.0 if mem.member_type == 1 else 0.0,
        ]

    return FrameStructureGraph(
        name=graph.name,
        n_stories=graph.n_stories,
        n_bays=graph.n_bays,
        span_m=graph.span_m,
        story_height_m=graph.story_height_m,
        fortification_intensity=graph.fortification_intensity,
        concrete_grade_mpa=graph.concrete_grade_mpa,
        zeta=graph.zeta,
        node_coords=graph.node_coords.copy(),
        node_story=graph.node_story.copy(),
        node_is_base=graph.node_is_base.copy(),
        story_masses_kg=graph.story_masses_kg.copy(),
        node_masses_kg=graph.node_masses_kg.copy(),
        members=members_new,
        M_L=M_L,
        K_L=K_L,
        C_L=C_L,
        K_G=graph.K_G.copy(),
        K_axial_L=K_axial_L,
        alpha_R=alpha_R,
        beta_R=beta_R,
        T_cr=graph.T_cr.copy(),
        B_mem=graph.B_mem.copy(),
        k_bend_mem=k_bend_mem,
        my_mem=my_mem,
        theta_y_mem=theta_y_mem,
        theta_u_mem=theta_u_mem,
        alpha_mem=alpha_mem,
        member_type_mem=graph.member_type_mem.copy(),
        story_heights_arr=graph.story_heights_arr.copy(),
        omega=omega,
        phi=phi,
        gamma_m=gamma_m,
        xi_m=xi_m,
        n_modes=n_modes,
        mode_clusters=clusters,
        modal_descriptors=psi,
        T1_s=T1_s,
        omega1=float(omega[0]),
        m_tot_kg=graph.m_tot_kg,
        lambda_y=lambda_y,
        u_y_m=u_y_m,
        eta_eff=eta_eff,
        xi_eq=graph.xi_eq,
        edge_index=graph.edge_index.copy(),
        mem_story_nodes=graph.mem_story_nodes.copy(),
        node_features_base=graph.node_features_base.copy(),
        edge_features_base=edge_features_base,
        col1_ei=col1_ei,
        col1_my=col1_my,
        col1_ty=col1_ty,
        applied_damage=d_tgt,
        applied_alpha_pv=float(np.mean(alpha_mem)),
        applied_eta=eta_eff,
    )


def eigenvalue_sensitivity(
    graph: FrameStructureGraph,
    dK_dtheta: np.ndarray,
    dM_dtheta: np.ndarray | None = None,
    mode_idx: int = 0,
) -> float:
    """Exact analytic sensitivity d(omega_m^2)/dtheta = phi_m^T (dK - omega_m^2 dM) phi_m (§2.4 / §3.3c)."""
    phi_m = graph.phi[:, mode_idx]
    w2 = float(graph.omega[mode_idx] ** 2)
    mat = dK_dtheta if dM_dtheta is None else (dK_dtheta - w2 * dM_dtheta)
    return float(phi_m @ (mat @ phi_m))


def compute_member_retrofit_sensitivities(
    graph: FrameStructureGraph,
    accel_batch: np.ndarray,
    dt: float,
    alpha_cvar: float = 0.99,
    seisgno_model: "SeisGNO | None" = None,
    weights: np.ndarray | None = None,
    closed: bool = False,
) -> dict[str, np.ndarray]:
    """O(|E|) reverse-mode SeisGNO CVaR retrofit gradients + analytic Danskin/eigenvalue sensitivities.

    Computes exact nonlinear reverse-mode ``torch.autograd.grad`` sensitivities of smooth
    Rockafellar-Uryasev tail risk ``CVaR_alpha(Y)`` with respect to member log yield moments
    ``ln M_{y,m}`` and log flexural rigidities ``ln EI_m`` through ``SeisGNO`` in a single
    backward pass (fixing F12), alongside closed-form elastic mode-1 ``d(omega_1^2)/d(ln EI_m)``
    and Danskin first-yield weights ``d(ln lambda_y)/d(ln M_{y,m})``.
    """
    n_mem = len(graph.members)
    phi1 = graph.phi[:, 0]
    u1 = phi1 / (graph.omega1 ** 2)
    kappa1 = np.einsum("mir,r->mi", graph.B_mem, u1)
    s1 = np.einsum("mij,mj->mi", graph.k_bend_mem, kappa1)
    s1_max = np.maximum(np.max(np.abs(s1), axis=1), 1e-12)
    ratios = graph.my_mem / s1_max
    binding_idx = int(np.argmin(ratios))

    # Analytic d(omega_1^2)/d(ln EI_m) = phi_1^T (B_m^T k_m B_m) phi_1
    d_w1sq_dlnEI = np.zeros(n_mem, dtype=np.float64)
    for m in range(n_mem):
        Bm_phi = graph.B_mem[m] @ phi1
        d_w1sq_dlnEI[m] = float(Bm_phi @ (graph.k_bend_mem[m] @ Bm_phi))

    # Danskin's theorem on lambda_y = min_m (M_y,m / |s_m(u1)|)
    margin_gap = ratios - ratios[binding_idx]
    danskin_w = np.exp(-margin_gap / max(0.05 * ratios[binding_idx], 1e-6))
    danskin_w /= danskin_w.sum()
    d_ln_lambda_y_dlnMy = danskin_w

    pga_vals = np.max(np.abs(accel_batch), axis=1) / G_ACCEL
    var_pga = float(np.quantile(pga_vals, min(max(alpha_cvar, 0.05), 0.999)))
    tail_pga = float(np.mean(pga_vals[pga_vals >= var_pga])) if np.any(pga_vals >= var_pga) else float(np.mean(pga_vals))
    elastic_proxy_my = tail_pga * d_ln_lambda_y_dlnMy / max(graph.eta_eff, 1e-4)
    elastic_proxy_ei = tail_pga * (d_w1sq_dlnEI / max(graph.omega1 ** 2, 1e-6))

    # Reverse-mode autograd through SeisGNO trajectory -> smooth loss Y -> Rockafellar-Uryasev CVaR_alpha (F12 fix!)
    if seisgno_model is None:
        _saved_rng = torch.get_rng_state()
        torch.manual_seed(0)
        model_eval = SeisGNO(SeisGNOConfig())
        torch.set_rng_state(_saved_rng)
    else:
        model_eval = seisgno_model
    was_training = model_eval.training
    model_eval.eval()
    try:
        ag_np = np.atleast_2d(np.asarray(accel_batch, dtype=np.float64))
        B = ag_np.shape[0]
        if weights is None:
            w_np = np.full(B, 1.0 / max(B, 1), dtype=np.float64)
        else:
            w_raw = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
            w_np = w_raw / max(float(w_raw.sum()), 1e-12)

        device = next(model_eval.parameters()).device
        ag_t = torch.as_tensor(ag_np, device=device, dtype=torch.float32)
        w_t = torch.as_tensor(w_np, device=device, dtype=torch.float32)
        d_ln_my = torch.zeros(n_mem, device=device, dtype=torch.float32, requires_grad=True)
        d_ln_ei = torch.zeros(n_mem, device=device, dtype=torch.float32, requires_grad=True)

        sg = model_eval(
            graph,
            ag_t,
            dt,
            apply_projection=True,
            d_ln_my=d_ln_my,
            d_ln_ei=d_ln_ei,
        )
        # Differentiable FEMA P-58 / A20 structural + residual-drift + nonstructural loss functional
        idr_cap = max(float(model_eval.cfg.idr_collapse_cap), 0.04)
        mu_coll_g = max(2.5, idr_cap * float(np.mean(graph.story_heights_arr)) * graph.n_stories / max(graph.u_y_m, 1e-4))
        duct_scale = max(1.0, (mu_coll_g / 12.0) ** 0.55)
        tau_sm = 0.015
        mu_over = tau_sm * F.softplus((sg["mu_d"] / duct_scale - 0.85) / tau_sm)
        y_dmg = torch.clamp(0.055 * (mu_over + 1e-6).pow(1.45), max=0.88)
        res_over = tau_sm * F.softplus((sg["residual_idr"] - 0.012) / tau_sm)
        y_res = torch.clamp(18.0 * res_over, max=0.45)
        p_coll_sm = torch.sigmoid(8.0 * (sg["max_idr"] / idr_cap - 1.0))
        c_exp = 0.25 if closed else 1.0
        y_coll = 0.42 if closed else 1.0
        y_struct = (1.0 - p_coll_sm) * torch.clamp(c_exp * (y_dmg + y_res), max=0.95) + p_coll_sm * y_coll
        y_ns = c_exp * torch.clamp(0.18 * (sg["peak_floor_accel_g"].clamp_min(1e-5) / 0.65).pow(1.6), max=1.0)
        y_tot = 0.72 * y_struct + 0.28 * ((1.0 - p_coll_sm) * y_ns + p_coll_sm * y_coll)

        # Weighted VaR threshold (detached envelope theorem anchor) + smooth CVaR tail functional
        y_det = y_tot.detach().cpu().numpy().astype(np.float64)
        ord_y = np.argsort(y_det)
        cdf_y = np.cumsum(w_np[ord_y])
        hit_v = np.searchsorted(cdf_y, min(max(alpha_cvar, 0.05), 0.999), side="left")
        v_anchor = float(y_det[ord_y[min(hit_v, B - 1)]])
        tau_cvar = 0.008
        tail_hinge = tau_cvar * F.softplus((y_tot - v_anchor) / tau_cvar)
        denom_tail = max(1.0 - min(alpha_cvar, 1.0 - 1.0 / max(B, 2)), 0.02)
        cvar_smooth = v_anchor + torch.sum(w_t * tail_hinge) / denom_tail

        grad_my, grad_ei = torch.autograd.grad(cvar_smooth, [d_ln_my, d_ln_ei], retain_graph=False, create_graph=False)
        # Positive sensitivity = marginal reduction in CVaR_alpha per unit log strength/stiffness retrofit (-dCVaR/dlntheta)
        sensitivity_my = (-grad_my.detach().cpu().numpy().astype(np.float64))
        sensitivity_ei = (-grad_ei.detach().cpu().numpy().astype(np.float64))
        cvar_val = float(cvar_smooth.detach().cpu())
    finally:
        if was_training:
            model_eval.train()

    return {
        "binding_member_idx": np.array([binding_idx]),
        "d_w1sq_dlnEI": d_w1sq_dlnEI,
        "d_ln_lambda_y_dlnMy": d_ln_lambda_y_dlnMy,
        "cvar_sensitivity_my": sensitivity_my,
        "cvar_sensitivity_ei": sensitivity_ei,
        "elastic_proxy_my": elastic_proxy_my,
        "elastic_proxy_ei": elastic_proxy_ei,
        "cvar_smooth_value": np.array([cvar_val], dtype=np.float64),
    }


# =============================================================================
# 2. Fast Multi-Story Nonlinear Frame Reference Solver (2-20 Stories)
# =============================================================================

def _softening_cap_and_slope(
    kp_cum: np.ndarray,
    my: np.ndarray,
    theta_y: np.ndarray,
    theta_pu: np.ndarray,
    theta_ppc: np.ndarray,
    alpha_neg: np.ndarray,
    r_res: float,
    k_ret_diag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear IMK softening & post-capping envelope M_cap(kp_cum) >= r_res * M_y.

    All inputs share shape ``(K, 2)``. Returns ``(m_cap, h_soft)`` where ``h_soft = -dM_cap/dkp >= 0``.
    """
    m_res = r_res * my
    s1_slope = (np.abs(alpha_neg) / np.maximum(1.0 - alpha_neg, 1e-6)) * (my / np.maximum(theta_y, 1e-6))
    m1 = my - s1_slope * kp_cum
    m_at_u = my - s1_slope * theta_pu
    s2_slope = np.maximum(0.0, (m_at_u - m_res) / np.maximum(theta_ppc, 1e-6))
    m2 = m_at_u - s2_slope * (kp_cum - theta_pu)

    in_reg1 = kp_cum <= theta_pu
    m_raw = np.where(in_reg1, m1, m2)
    h_raw = np.where(in_reg1, s1_slope, s2_slope)
    above_res = m_raw > m_res
    m_cap = np.where(above_res, m_raw, m_res)
    h_soft = np.where(above_res, h_raw, 0.0)
    # Prevent local snap-back on extreme negative alpha_m inputs
    h_soft = np.minimum(h_soft, 0.90 * k_ret_diag)
    return m_cap, h_soft


def _coupled_member_return_mapping(
    s_tot: np.ndarray,
    kappa_p: np.ndarray,
    kappa_p_cum: np.ndarray,
    dkappa: np.ndarray,
    k_bend: np.ndarray,
    my_m: np.ndarray,
    theta_y_m: np.ndarray,
    theta_u_m: np.ndarray,
    alpha_m: np.ndarray,
    r_res: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Thermodynamically consistent 2-end coupled return mapping on ``k_bend = (EI/L)[[4,2],[2,4]]``.

    Predicts elastically along ``k_bend``, enforces yield + IMK post-capping softening toward
    a non-negative residual plateau ``r_res * M_y >= 0`` (without sign inversion past zero),
    and updates ``(s_tot_new, s_h_new, kappa_p_new, kappa_p_cum_new, d_eh_mem)`` with
    ``d_eh_mem >= 0`` identically on all cyclic reversals.
    """
    B, n_mem, _ = s_tot.shape
    ds_el = np.einsum("mij,bmj->bmi", k_bend, dkappa)
    s_trial = s_tot + ds_el

    alpha_pos = np.clip(alpha_m, 0.0, 0.99)
    is_soft = alpha_m < 0.0
    kin_fac = alpha_pos / np.maximum(1.0 - alpha_pos, 1e-6)
    ret_fac = 1.0 / np.maximum(1.0 - alpha_pos, 1e-6)

    q_kin_old = kin_fac[None, :, None] * np.einsum("mij,bmj->bmi", k_bend, kappa_p)
    sigma_trial = s_trial - q_kin_old

    # Current yield / capping envelope half-width per member end
    my_b = np.broadcast_to(my_m[None, :, None], (B, n_mem, 2))
    ty_b = np.broadcast_to(theta_y_m[None, :, None], (B, n_mem, 2))
    theta_pu_1d = np.maximum(theta_u_m - theta_y_m, 1.5 * theta_y_m)
    tpu_b = np.broadcast_to(theta_pu_1d[None, :, None], (B, n_mem, 2))
    tppc_b = 0.5 * tpu_b
    alp_b = np.broadcast_to(alpha_m[None, :, None], (B, n_mem, 2))
    is_soft_b = np.broadcast_to(is_soft[None, :, None], (B, n_mem, 2))

    k_diag_1d = np.diagonal(k_bend, axis1=1, axis2=2)  # (n_mem, 2)
    k_ret_diag_b = np.broadcast_to((ret_fac[:, None] * k_diag_1d)[None, :, :], (B, n_mem, 2))

    m_cap_curr = my_b.copy()
    if np.any(is_soft):
        m_cap_soft, _ = _softening_cap_and_slope(
            kappa_p_cum, my_b, ty_b, tpu_b, tppc_b, alp_b, r_res, k_ret_diag_b
        )
        m_cap_curr = np.where(is_soft_b, m_cap_soft, m_cap_curr)

    viol = np.abs(sigma_trial) > (m_cap_curr + 1e-12)
    any_viol = np.any(viol, axis=-1)

    s_tot_new = s_trial.copy()
    kp_new = kappa_p.copy()
    kp_cum_new = kappa_p_cum.copy()
    d_eh_mem = np.zeros((B, n_mem), dtype=np.float64)

    if np.any(any_viol):
        b_idx, m_idx = np.nonzero(any_viol)
        K_ret_v = ret_fac[m_idx, None, None] * k_bend[m_idx]          # (K, 2, 2)
        k_bend_v = k_bend[m_idx]                                      # (K, 2, 2)
        sig_tr_v = sigma_trial[b_idx, m_idx]                          # (K, 2)
        s_tr_v = s_trial[b_idx, m_idx]                                # (K, 2)
        kp_cum_v = kappa_p_cum[b_idx, m_idx]                          # (K, 2)
        my_v = my_b[b_idx, m_idx]
        ty_v = ty_b[b_idx, m_idx]
        tpu_v = tpu_b[b_idx, m_idx]
        tppc_v = tppc_b[b_idx, m_idx]
        alp_v = alp_b[b_idx, m_idx]
        soft_v = is_soft_b[b_idx, m_idx]
        krd_v = k_ret_diag_b[b_idx, m_idx]

        lam = np.zeros_like(sig_tr_v)
        n_sgn = np.where(sig_tr_v >= 0.0, 1.0, -1.0)
        tol_r = 1e-11 * max(float(np.max(my_v)), 1.0)

        for _ in range(20):
            m_c, h_s = _softening_cap_and_slope(
                kp_cum_v + lam, my_v, ty_v, tpu_v, tppc_v, alp_v, r_res, krd_v
            )
            m_c = np.where(soft_v, m_c, my_v)
            h_s = np.where(soft_v, h_s, 0.0)

            sig_c = sig_tr_v - np.einsum("kij,kj->ki", K_ret_v, n_sgn * lam)
            # If an end at zero increment violates in opposite direction, flip its flow sign
            flip_zero = (lam <= 1e-15) & (np.abs(sig_c) > m_c + 1e-12)
            n_sgn = np.where(flip_zero, np.where(sig_c >= 0.0, 1.0, -1.0), n_sgn)
            r_viol = n_sgn * sig_c - m_c

            act = (lam > 1e-15) | (r_viol > 1e-12)
            if not np.any(act) or float(np.max(np.abs(np.where(act, r_viol, 0.0)))) < tol_r:
                break

            # Strictly diagonally dominant SPD Jacobian: h_jac <= 0.45 * k_ret_diag => d_e > |k_01|
            h_jac = np.minimum(h_s, 0.45 * krd_v)
            d0 = np.maximum(K_ret_v[:, 0, 0] - h_jac[:, 0], 1e-9)
            d1 = np.maximum(K_ret_v[:, 1, 1] - h_jac[:, 1], 1e-9)
            k01 = n_sgn[:, 0] * n_sgn[:, 1] * K_ret_v[:, 0, 1]

            a0 = act[:, 0]
            a1 = act[:, 1]
            both = a0 & a1
            only0 = a0 & ~a1
            only1 = a1 & ~a0

            d_lam = np.zeros_like(lam)
            if np.any(only0):
                d_lam[only0, 0] = r_viol[only0, 0] / d0[only0]
            if np.any(only1):
                d_lam[only1, 1] = r_viol[only1, 1] / d1[only1]
            if np.any(both):
                det = np.maximum(d0[both] * d1[both] - k01[both] ** 2, 1e-12)
                d_lam[both, 0] = (d1[both] * r_viol[both, 0] - k01[both] * r_viol[both, 1]) / det
                d_lam[both, 1] = (d0[both] * r_viol[both, 1] - k01[both] * r_viol[both, 0]) / det

            lam_next = np.maximum(lam + d_lam, 0.0)
            if float(np.max(np.abs(lam_next - lam))) < 1e-13:
                lam = lam_next
                break
            lam = lam_next

        dkp_v = n_sgn * lam
        s_new_v = s_tr_v - np.einsum("kij,kj->ki", k_bend_v, dkp_v)
        sig_new_v = sig_tr_v - np.einsum("kij,kj->ki", K_ret_v, dkp_v)
        kp_cum_after = kp_cum_v + lam

        # Exact plateau clamp on softening ends so numerical roundoff never inverts sign past zero
        m_cap_after, _ = _softening_cap_and_slope(
            kp_cum_after, my_v, ty_v, tpu_v, tppc_v, alp_v, r_res, krd_v
        )
        m_cap_after = np.where(soft_v, m_cap_after, my_v)
        if np.any(soft_v):
            zero_plat = soft_v & (m_cap_after <= 1e-12)
            s_new_v = np.where(zero_plat, 0.0, s_new_v)
            sig_new_v = np.where(zero_plat, 0.0, sig_new_v)

        # Second-law dissipation: dE_H = (s - q_kin)^T dkp = sum_e sig_new_e * dkp_e >= 0
        # For alpha_m <= 0, q_kin == 0 so sig_new == s_new (exact s_tot^T dkappa_p >= 0).
        d_eh_v = np.sum(np.maximum(sig_new_v * dkp_v, 0.0), axis=-1)

        s_tot_new[b_idx, m_idx] = s_new_v
        kp_new[b_idx, m_idx] = kp_new[b_idx, m_idx] + dkp_v
        kp_cum_new[b_idx, m_idx] = kp_cum_after
        d_eh_mem[b_idx, m_idx] = d_eh_v

    return s_tot_new, kp_new, kp_cum_new, d_eh_mem, m_cap_curr


def frame_nltha_reference(
    graph: FrameStructureGraph,
    accel_ms2: np.ndarray,
    dt: float,
    idr_collapse_cap: float = 0.08,
    include_pdelta: bool = True,
    r_res: float = 0.0,
) -> dict[str, np.ndarray]:
    """Nonlinear time-history reference solver on arbitrary ``FrameStructureGraph``.

    Integrates Eq. (2) + Amendment 3 P-Delta:
      M u_ddot + C u_dot + f_s(u, z) - K_G u = -M iota a(t)
    using coupled 2-end member-level elastic-plastic-capping hinges at all 2|E| member ends
    (elastic unloading along ``k_bend``, IMK post-yield/post-capping softening toward
    non-negative residual plateau ``r_res * M_y >= 0`` without sign inversion), exact Rayleigh
    damping (A18), explicit central-difference sub-stepping with strict NaN/overflow
    protection (A19), exact energy balance tracking (Eq. 20), and P-Delta sidesway
    dynamic-instability collapse detection.
    """
    ag_arr = np.asarray(accel_ms2, dtype=np.float64)
    single = ag_arr.ndim == 1
    if single:
        ag_arr = ag_arr[None, :]
    B, Nt = ag_arr.shape
    N = graph.n_stories
    n_mem = len(graph.members)
    r_res_val = float(np.clip(r_res, 0.0, 1.0))

    M_diag = np.diag(graph.M_L)                 # (N,)
    C = graph.C_L                               # (N, N)
    K_L = graph.K_L                             # (N, N)
    K_G = graph.K_G if include_pdelta else np.zeros_like(K_L)
    B_mem = graph.B_mem                         # (n_mem, 2, N)
    k_bend = graph.k_bend_mem                   # (n_mem, 2, 2)
    my_m = graph.my_mem                         # (n_mem,)
    theta_y_m = graph.theta_y_mem               # (n_mem,)
    theta_u_m = graph.theta_u_mem               # (n_mem,)
    alpha_m = graph.alpha_mem                   # (n_mem,)
    alpha_pos = np.clip(alpha_m, 0.0, 0.99)
    kin_fac = alpha_pos / np.maximum(1.0 - alpha_pos, 1e-6)
    h_story = graph.story_heights_arr           # (N,)

    # Column-to-story incidence for P-Delta / story-mechanism sidesway runaway detection
    col_story_masks = []
    col_tu_story = np.zeros(N, dtype=np.float64)
    for s in range(N):
        mask_s = np.array(
            [(m.member_type == 0) and (m.story_idx == s + 1) for m in graph.members],
            dtype=bool,
        )
        col_story_masks.append(mask_s)
        if np.any(mask_s):
            col_tu_story[s] = float(np.min(theta_u_m[mask_s]))
        else:
            col_tu_story[s] = float(np.min(theta_u_m))
    idr_runaway_thresh = np.minimum(
        idr_collapse_cap,
        np.maximum(col_tu_story, 0.5 * idr_collapse_cap),
    )  # (N,)

    # Stability substep selection (strictly accounts for highest modal frequency + Rayleigh damping + softening)
    w_max = float(graph.omega[-1])
    zeta_max = float(graph.xi_m[-1])
    dt_crit = (2.0 / max(w_max, 1.0)) * (math.sqrt(1.0 + zeta_max ** 2) - zeta_max)
    safety = 0.35 if np.any(alpha_m < 0.0) else 0.45
    n_sub = max(1, int(math.ceil(dt / max(safety * dt_crit, 1e-5))))
    dt_s = dt / n_sub

    # Precompute central-difference LHS matrix (M/dt^2 + C/(2*dt))
    A_lhs = np.diag(M_diag / (dt_s ** 2)) + C / (2.0 * dt_s)
    A_lhs_inv = np.linalg.inv(A_lhs)
    A_rhs_prev = np.diag(M_diag / (dt_s ** 2)) - C / (2.0 * dt_s)
    two_M_dt2 = 2.0 * M_diag / (dt_s ** 2)

    u_hist = np.zeros((B, Nt, N), dtype=np.float64)
    v_hist = np.zeros((B, Nt, N), dtype=np.float64)
    acc_tot_hist = np.zeros((B, Nt, N), dtype=np.float64)
    e_i_hist = np.zeros((B, Nt), dtype=np.float64)
    e_k_hist = np.zeros((B, Nt), dtype=np.float64)
    e_d_hist = np.zeros((B, Nt), dtype=np.float64)
    e_s_hist = np.zeros((B, Nt), dtype=np.float64)
    e_h_hist = np.zeros((B, Nt), dtype=np.float64)
    e_g_hist = np.zeros((B, Nt), dtype=np.float64)

    u_prev = np.zeros((B, N), dtype=np.float64)
    u = np.zeros((B, N), dtype=np.float64)
    s_tot = np.zeros((B, n_mem, 2), dtype=np.float64)
    s_h = np.zeros((B, n_mem, 2), dtype=np.float64)
    kappa = np.zeros((B, n_mem, 2), dtype=np.float64)
    kappa_p = np.zeros((B, n_mem, 2), dtype=np.float64)
    kappa_p_cum = np.zeros((B, n_mem, 2), dtype=np.float64)

    e_i = np.zeros(B, dtype=np.float64)
    e_d = np.zeros(B, dtype=np.float64)
    e_h = np.zeros(B, dtype=np.float64)
    dead = np.zeros(B, dtype=bool)
    collapse_by_cap = np.zeros(B, dtype=bool)
    runaway_streak = np.zeros(B, dtype=int)
    nan_collapses = 0
    drift_ceil = max(10.0 * idr_collapse_cap * float(np.sum(h_story)), 2.0)

    k_inv = np.linalg.inv(k_bend)  # (n_mem, 2, 2)
    has_axial = bool(np.any(graph.K_axial_L != 0.0))

    for t_idx in range(Nt):
        if t_idx == 0:
            u_hist[:, 0, :] = 0.0
            v_hist[:, 0, :] = 0.0
            acc_tot_hist[:, 0, :] = 0.0
            continue
        ag_p = ag_arr[:, t_idx - 1]
        ag_c = ag_arr[:, t_idx]
        just_collapsed_step = np.zeros(B, dtype=bool)

        for sub in range(n_sub):
            active_pre = ~dead
            if not np.any(active_pre):
                break
            ag_s = ag_p + ((sub + 0.5) / n_sub) * (ag_c - ag_p) if n_sub > 1 else 0.5 * (ag_p + ag_c)
            f_s = np.einsum("mir,bmi->br", B_mem, s_tot)
            if has_axial:
                f_s = f_s + u @ graph.K_axial_L.T
            f_net = f_s - u @ K_G.T

            rhs = (
                -M_diag[None, :] * ag_s[:, None]
                - f_net
                + two_M_dt2[None, :] * u
                - u_prev @ A_rhs_prev.T
            )
            u_next = rhs @ A_lhs_inv.T

            # Check non-finite BEFORE energy accumulation (A19 fix)
            bad_num = (~np.all(np.isfinite(u_next), axis=1)) | (np.max(np.abs(u_next), axis=1) > drift_ceil)
            if np.any(bad_num & active_pre):
                nan_collapses += int(np.sum((~np.all(np.isfinite(u_next), axis=1)) & active_pre))
            u_next_clean = np.nan_to_num(u_next, nan=0.0, posinf=drift_ceil, neginf=-drift_ceil)
            u_next_clean = np.clip(u_next_clean, -drift_ceil, drift_ceil)

            drifts_curr = np.empty_like(u)
            drifts_curr[:, 0] = u[:, 0]
            if N > 1:
                drifts_curr[:, 1:] = u[:, 1:] - u[:, :-1]

            drifts_next = np.empty_like(u_next_clean)
            drifts_next[:, 0] = u_next_clean[:, 0]
            if N > 1:
                drifts_next[:, 1:] = u_next_clean[:, 1:] - u_next_clean[:, :-1]

            idr_curr = np.abs(drifts_curr) / h_story[None, :]
            idr_next = np.abs(drifts_next) / h_story[None, :]
            max_idr_step = np.max(idr_next, axis=1)
            cap_hit = active_pre & (~bad_num) & (max_idr_step >= idr_collapse_cap)

            # Clamp u_commit cleanly at exact idr_collapse_cap boundary when drift cap is crossed
            u_commit = np.where((active_pre & ~bad_num)[:, None], u_next_clean, u)
            if np.any(cap_hit):
                for b in np.flatnonzero(cap_hit):
                    tau_min = 1.0
                    for s in range(N):
                        if idr_next[b, s] >= idr_collapse_cap:
                            d0 = drifts_curr[b, s] / h_story[s]
                            d1 = drifts_next[b, s] / h_story[s]
                            denom = d1 - d0
                            if abs(denom) > 1e-12:
                                target_sgn = idr_collapse_cap if d1 >= 0.0 else -idr_collapse_cap
                                tau_s = (target_sgn - d0) / denom
                                if 0.0 <= tau_s <= 1.0:
                                    tau_min = min(tau_min, float(tau_s))
                    u_commit[b] = u[b] + tau_min * (u_next_clean[b] - u[b])

            # Commit member constitutive update & energy along u -> u_commit BEFORE freezing dead[b]
            v_mid = (u_commit - u_prev) / (2.0 * dt_s)
            du_step = u_commit - u
            kappa_next = np.einsum("mir,br->bmi", B_mem, u_commit)
            dkappa = kappa_next - kappa

            (
                s_tot_new,
                kp_new,
                kp_cum_new,
                d_eh_mem,
                m_cap_used,
            ) = _coupled_member_return_mapping(
                s_tot,
                kappa_p,
                kappa_p_cum,
                dkappa,
                k_bend,
                my_m,
                theta_y_m,
                theta_u_m,
                alpha_m,
                r_res_val,
            )
            s_el_next = np.einsum("mij,bmj->bmi", k_bend, kappa_next)
            s_h_new = s_tot_new - alpha_pos[None, :, None] * s_el_next

            d_eh_step = np.sum(d_eh_mem, axis=1)
            d_ei_step = -np.sum((M_diag[None, :] * ag_s[:, None]) * du_step, axis=1)
            d_ed_step = np.sum((v_mid @ C.T) * du_step, axis=1)

            e_i = np.where(active_pre, e_i + d_ei_step, e_i)
            e_d = np.where(active_pre, e_d + np.maximum(d_ed_step, 0.0), e_d)
            e_h = np.where(active_pre, e_h + d_eh_step, e_h)

            s_tot = np.where(active_pre[:, None, None], s_tot_new, s_tot)
            s_h = np.where(active_pre[:, None, None], s_h_new, s_h)
            kappa = np.where(active_pre[:, None, None], kappa_next, kappa)
            kappa_p = np.where(active_pre[:, None, None], kp_new, kappa_p)
            kappa_p_cum = np.where(active_pre[:, None, None], kp_cum_new, kappa_p_cum)
            u_prev = np.where(active_pre[:, None], u, u_prev)
            u = np.where(active_pre[:, None], u_commit, u)

            # Dynamic post-yield / P-Delta sidesway instability runaway check (on committed state)
            drifts_comm = np.empty_like(u)
            drifts_comm[:, 0] = u[:, 0]
            if N > 1:
                drifts_comm[:, 1:] = u[:, 1:] - u[:, :-1]
            v_drift = (drifts_comm - drifts_curr) / dt_s
            idr_comm = np.abs(drifts_comm) / h_story[None, :]

            f_s_comm = np.einsum("mir,bmi->br", B_mem, s_tot)
            if has_axial:
                f_s_comm = f_s_comm + u @ graph.K_axial_L.T
            f_pdelta_comm = u @ K_G.T
            # Story restoring shear V_s = sum_{k>=s} f_{s,k} vs P-Delta demand V_{G,s} = sum_{k>=s} (K_G u)_k
            v_story = np.cumsum(f_s_comm[:, ::-1], axis=1)[:, ::-1]
            vg_story = np.cumsum(f_pdelta_comm[:, ::-1], axis=1)[:, ::-1]
            v_net_story = v_story - vg_story

            runaway_now = np.zeros(B, dtype=bool)
            for s in range(N):
                mask_s = col_story_masks[s]
                if not np.any(mask_s):
                    continue
                # Check if columns in story s have softened past capping / near residual plateau
                col_cap_ratio = m_cap_used[:, mask_s, :] / np.maximum(my_m[None, mask_s, None], 1e-6)
                story_softened = np.any(alpha_m[mask_s] < 0.0) & (np.mean(col_cap_ratio, axis=(1, 2)) <= 0.50)
                mech_zero = np.all(col_cap_ratio <= max(r_res_val, 0.05) + 1e-6, axis=(1, 2))
                outward_vel = (drifts_comm[:, s] * v_drift[:, s]) > 0.0
                past_thresh = idr_comm[:, s] >= idr_runaway_thresh[s]
                pdelta_overturn = (drifts_comm[:, s] * v_net_story[:, s]) <= 0.0
                runaway_now |= active_pre & past_thresh & outward_vel & (
                    (story_softened & pdelta_overturn) | (np.any(alpha_m[mask_s] < 0.0) & mech_zero)
                )

            runaway_streak = np.where(runaway_now, runaway_streak + 1, 0)
            sidesway_coll = active_pre & (runaway_streak >= 2)

            newly_dead = active_pre & (bad_num | cap_hit | sidesway_coll)
            collapse_by_cap = collapse_by_cap | (cap_hit & ~bad_num)
            dead = dead | newly_dead
            just_collapsed_step = just_collapsed_step | newly_dead

        # Record outputs at sample time t_idx
        v_rec = np.where((dead & ~just_collapsed_step)[:, None], 0.0, (u - u_prev) / dt_s)
        f_s_rec = np.einsum("mir,bmi->br", B_mem, s_tot)
        if has_axial:
            f_s_rec = f_s_rec + u @ graph.K_axial_L.T
        f_net_rec = f_s_rec - u @ K_G.T
        acc_tot_rec = np.where(
            (dead & ~just_collapsed_step)[:, None],
            0.0,
            -(f_net_rec + v_rec @ C.T) / M_diag[None, :],
        )

        # Instantaneous kinetic, elastic (+ kinematic backstress) strain, and gravity energies
        e_k_rec = 0.5 * np.sum(M_diag[None, :] * (v_rec ** 2), axis=1)
        kappa_e_rec = np.einsum("mij,bmj->bmi", k_inv, s_tot)
        e_s_el = 0.5 * np.sum(s_tot * kappa_e_rec, axis=(1, 2))
        if np.any(kin_fac > 0.0):
            q_kin_rec = kin_fac[None, :, None] * np.einsum("mij,bmj->bmi", k_bend, kappa_p)
            e_s_rec = e_s_el + 0.5 * np.sum(q_kin_rec * kappa_p, axis=(1, 2))
        else:
            e_s_rec = e_s_el
        e_g_rec = -0.5 * np.sum((u @ K_G.T) * u, axis=1)

        u_hist[:, t_idx, :] = u
        v_hist[:, t_idx, :] = v_rec
        acc_tot_hist[:, t_idx, :] = acc_tot_rec
        e_i_hist[:, t_idx] = e_i
        e_k_hist[:, t_idx] = e_k_rec
        e_d_hist[:, t_idx] = e_d
        e_s_hist[:, t_idx] = e_s_rec
        e_h_hist[:, t_idx] = e_h
        e_g_hist[:, t_idx] = e_g_rec

    # Compute story IDRs, residual drift, base shear, PFA, ductility
    story_drifts = np.empty_like(u_hist)
    story_drifts[:, :, 0] = u_hist[:, :, 0]
    if N > 1:
        story_drifts[:, :, 1:] = u_hist[:, :, 1:] - u_hist[:, :, :-1]
    story_idr_hist = np.abs(story_drifts) / h_story[None, None, :]
    story_idr_max = np.max(story_idr_hist, axis=1)           # (B, N)
    max_idr = np.max(story_idr_max, axis=1)                  # (B,)
    roof_disp_max = np.max(np.abs(u_hist[:, :, -1]), axis=1) # (B,)
    mu_d = roof_disp_max / max(graph.u_y_m, 1e-6)
    pfa_g = np.max(np.abs(acc_tot_hist), axis=(1, 2)) / G_ACCEL
    vb_hist = np.abs(np.sum(M_diag[None, None, :] * acc_tot_hist, axis=2))
    base_shear_ratio = np.max(vb_hist, axis=1) / max(graph.m_tot_kg * G_ACCEL, 1e-6)

    # End-of-shaking residual drift: consistent with max_idr and collapse mode
    rhs_res = np.einsum("mir,mij,bmj->br", B_mem, k_bend, kappa_p)
    u_res = np.linalg.solve(K_L - K_G + 1e-6 * np.eye(N), rhs_res.T).T
    drifts_res = np.empty_like(u_res)
    drifts_res[:, 0] = u_res[:, 0]
    if N > 1:
        drifts_res[:, 1:] = u_res[:, 1:] - u_res[:, :-1]
    res_noncoll = np.minimum(max_idr, np.max(np.abs(drifts_res) / h_story[None, :], axis=1))

    drifts_end = np.empty_like(u)
    drifts_end[:, 0] = u[:, 0]
    if N > 1:
        drifts_end[:, 1:] = u[:, 1:] - u[:, :-1]
    end_idr = np.minimum(max_idr, np.max(np.abs(drifts_end) / h_story[None, :], axis=1))

    residual_idr = np.where(
        dead,
        np.where(collapse_by_cap, np.minimum(idr_collapse_cap, max_idr), end_idr),
        res_noncoll,
    )

    e_scale = graph.energy_scale()
    out = {
        "u": u_hist[0] if single else u_hist,
        "v": v_hist[0] if single else v_hist,
        "acc_tot": acc_tot_hist[0] if single else acc_tot_hist,
        "E_I": e_i_hist[0] if single else e_i_hist,
        "E_K": e_k_hist[0] if single else e_k_hist,
        "E_D": e_d_hist[0] if single else e_d_hist,
        "E_S": e_s_hist[0] if single else e_s_hist,
        "E_H": e_h_hist[0] if single else e_h_hist,
        "E_G": e_g_hist[0] if single else e_g_hist,
        "story_idr": story_idr_max[0] if single else story_idr_max,
        "max_idr": float(max_idr[0]) if single else max_idr,
        "mu_d": float(mu_d[0]) if single else mu_d,
        "collapsed": bool(dead[0]) if single else dead,
        "peak_floor_accel_g": float(pfa_g[0]) if single else pfa_g,
        "base_shear_ratio": float(base_shear_ratio[0]) if single else base_shear_ratio,
        "residual_idr": float(residual_idr[0]) if single else residual_idr,
        "hysteretic_energy_ratio": float(e_h_hist[0, -1] / e_scale) if single else (e_h_hist[:, -1] / e_scale),
        "nan_collapse_count": np.array([nan_collapses], dtype=int),
    }
    return out


# =============================================================================
# 3. SeisGNO Neural Architecture Modules (Eqs. 8-26 + Amendments 1-4)
# =============================================================================

def raised_cosine_band_windows(
    nu: torch.Tensor,
    edges: tuple[float, ...] = (0.5, 0.9, 1.1, 2.0),
    half_width: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Telescoping raised-cosine frequency-band windows (Eq. 12, Gate G21).

    Returns ``(chi_bands, chi_id)`` where ``chi_bands`` has shape ``(4, *nu.shape)``
    and ``chi_id`` has shape ``nu.shape``, satisfying:
        sum_{b=1}^4 chi_b(nu) + chi_id(nu) == 1.0  identically for all nu >= 0.
    """
    d = float(half_width)

    def ramp(x: torch.Tensor, e: float) -> torch.Tensor:
        t = ((x - (e - d)) / (2.0 * d)).clamp(0.0, 1.0)
        return 0.5 * (1.0 - torch.cos(math.pi * t))

    ramps = [ramp(nu, e) for e in edges]
    chi0 = 1.0 - ramps[0]
    chi1 = ramps[0] - ramps[1]
    chi2 = ramps[1] - ramps[2]
    chi3 = ramps[2] - ramps[3]
    chi_id = ramps[3]
    return torch.stack([chi0, chi1, chi2, chi3], dim=0), chi_id


class FrameGraphEncoder(nn.Module):
    """Two-layer heterogeneous message-passing graph encoder (Eq. 8)."""

    def __init__(self, node_in_dim: int = 8, edge_in_dim: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.node_in = nn.Linear(node_in_dim, hidden_dim)
        self.edge_in = nn.Linear(edge_in_dim, hidden_dim)
        self.hidden_dim = hidden_dim

        self.mlp_e = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3 * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(2)
        ])
        self.norm_e = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(2)])

        self.mlp_v = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(2)
        ])
        self.norm_v = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(2)])

    def forward(
        self,
        node_feat: torch.Tensor,
        edge_feat: torch.Tensor,
        mem_story_nodes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``node_feat (B, N, d_v)`` and ``edge_feat (B, |E|, d_e)``.

        Strictly equivariant to arbitrary node relabelings P (Prop. 1).
        """
        B, N, _ = node_feat.shape
        E = edge_feat.shape[1]
        h_v = self.node_in(node_feat)  # (B, N, D)
        h_e = self.edge_in(edge_feat)  # (B, E, D)
        src = mem_story_nodes[:, 0]    # (E,)
        dst = mem_story_nodes[:, 1]    # (E,)

        # Incidence count per node for mean pooling
        deg = torch.zeros(N, device=node_feat.device, dtype=node_feat.dtype)
        deg.index_add_(0, src, torch.ones(E, device=node_feat.device, dtype=node_feat.dtype))
        deg.index_add_(0, dst, torch.ones(E, device=node_feat.device, dtype=node_feat.dtype))
        deg = deg.clamp_min(1.0)

        for l in range(2):
            hi = h_v[:, src, :]  # (B, E, D)
            hj = h_v[:, dst, :]  # (B, E, D)
            # Symmetrize endpoint order (hi + hj, |hi - hj|) so edge orientation never breaks equivariance
            e_in = torch.cat([0.5 * (hi + hj), torch.abs(hi - hj), h_e], dim=-1)
            h_e = self.norm_e[l](h_e + self.mlp_e[l](e_in))

            agg = torch.zeros_like(h_v)
            agg.index_add_(1, src, h_e.to(agg.dtype))
            agg.index_add_(1, dst, h_e.to(agg.dtype))
            agg = agg / deg[None, :, None]
            h_v = self.norm_v[l](h_v + self.mlp_v[l](torch.cat([h_v, agg], dim=-1)))

        return h_v, h_e


class LocalResidualGraphOp(nn.Module):
    """First-order neighborhood residual graph operator K_theta^loc (Eq. 13)."""

    def __init__(self, channels: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, v_res: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Apply 1-hop message passing on ``v_res`` of shape ``(B, N, Nt, D)``."""
        B, N, Nt, D = v_res.shape
        if edge_index.numel() == 0:
            return self.norm(v_res)
        src, dst = edge_index[0], edge_index[1]
        vi = v_res[:, src, :, :]  # (B, E, Nt, D)
        vj = v_res[:, dst, :, :]  # (B, E, Nt, D)
        msg = self.edge_mlp(torch.cat([vi, vj - vi], dim=-1))

        agg = torch.zeros_like(v_res)
        agg.index_add_(1, dst, msg.to(agg.dtype))
        deg = torch.zeros(N, device=v_res.device, dtype=v_res.dtype)
        deg.index_add_(0, dst, torch.ones(dst.shape[0], device=v_res.device, dtype=v_res.dtype))
        agg = agg / deg.clamp_min(1.0)[None, :, None, None]
        out = self.node_mlp(torch.cat([v_res, agg], dim=-1))
        return self.norm(v_res + out)


class TopologyAdaptiveModalSpectralLayer(nn.Module):
    """Topology-Adaptive Modal Spectral Operator Layer + Residual Channel (Eqs. 9-13, Prop. 1).

    Uses a 64-point normalized-frequency nu-grid cache for fast CPU/GPU evaluation while
    retaining exact basis-independent cluster spectral projectors P_C = sum_{m in C} phi_m phi_m^T M
    for repeated/near-degenerate eigenvalues (<1% gap).
    """

    def __init__(
        self,
        channels: int = 32,
        kernel_width: int = 48,
        n_nu_grid: int = 64,
        nu_max: float = 2.10,
    ):
        super().__init__()
        self.channels = channels
        self.n_nu_grid = n_nu_grid
        self.nu_max = nu_max
        # 4 band kernels R_theta^(b)(nu, psi_m) -> (real, imag) for each channel (Eq. 12)
        self.band_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1 + 7, kernel_width),
                nn.SiLU(),
                nn.Linear(kernel_width, kernel_width),
                nn.SiLU(),
                nn.Linear(kernel_width, 2 * channels),
            )
            for _ in range(4)
        ])
        # Initialize close to identity gain (1 + 0i) for stable training
        with torch.no_grad():
            for mlp in self.band_mlps:
                mlp[-1].weight.mul_(0.05)
                mlp[-1].bias.zero_()
                mlp[-1].bias[:channels].fill_(1.0)

        self.residual_op = LocalResidualGraphOp(channels)
        self.out_proj = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)

        self.register_buffer("nu_grid", torch.linspace(0.0, nu_max, n_nu_grid))

    def _eval_cluster_kernel_on_freqs(
        self,
        psi_cl: torch.Tensor,
        nu_freqs: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate complex spectral gain K(nu, psi_cl) of shape ``(F, D)`` via nu-grid interpolation."""
        # Evaluate the 4 band MLPs on the compact 64-point nu_grid (exact in psi_cl, linear interp in nu)
        G_pts = self.nu_grid.shape[0]
        psi_rep = psi_cl[None, :].expand(G_pts, -1)
        inp = torch.cat([self.nu_grid[:, None], psi_rep], dim=-1)  # (G, 8)
        chi_g, chi_id_g = raised_cosine_band_windows(self.nu_grid)  # (4, G), (G,)

        re_g = chi_id_g[:, None].expand(G_pts, self.channels).clone()
        im_g = torch.zeros(G_pts, self.channels, device=psi_cl.device, dtype=psi_cl.dtype)
        for b in range(4):
            out_b = self.band_mlps[b](inp)  # (G, 2D)
            re_g = re_g + chi_g[b, :, None] * out_b[:, : self.channels]
            im_g = im_g + chi_g[b, :, None] * out_b[:, self.channels :]

        # Linearly interpolate (re_g, im_g) onto actual normalized frequencies nu_freqs (F,)
        # Above nu_max (> 2.05), chi_id == 1 exactly => exact identity gain (1 + 0i)!
        nu_c = nu_freqs.clamp(0.0, self.nu_max)
        pos = nu_c / self.nu_max * (G_pts - 1)
        idx0 = pos.long().clamp(0, G_pts - 2)
        idx1 = idx0 + 1
        frac = (pos - idx0.to(pos.dtype))[:, None]

        re_f = (1.0 - frac) * re_g[idx0] + frac * re_g[idx1]
        im_f = (1.0 - frac) * im_g[idx0] + frac * im_g[idx1]
        above = (nu_freqs >= self.nu_max)[:, None]
        re_f = torch.where(above, torch.ones_like(re_f), re_f)
        im_f = torch.where(above, torch.zeros_like(im_f), im_f)
        return torch.complex(re_f.float(), im_f.float())  # (F, D)

    def forward(
        self,
        v: torch.Tensor,
        graph: FrameStructureGraph,
        dt: float,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Topology-Adaptive Modal Spectral Operator + Residual Channel to ``v (B, N, Nt, D)``."""
        B, N, Nt, D = v.shape
        device, dtype = v.device, v.dtype

        phi_t = torch.as_tensor(graph.phi[:, : graph.n_modes], device=device, dtype=dtype)      # (N, N_phi)
        m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)                # (N,)
        omega_t = torch.as_tensor(graph.omega[: graph.n_modes], device=device, dtype=dtype)     # (N_phi,)
        psi_t = torch.as_tensor(graph.modal_descriptors, device=device, dtype=dtype)            # (N_phi, 7)

        # Modal projection q_m = phi_m^T M v (Eq. 10): shape (B, N_phi, Nt, D)
        mv = v * m_diag[None, :, None, None]
        q = torch.einsum("nm,bntd->bmtd", phi_t, mv)
        v_proj = torch.einsum("nm,bmtd->bntd", phi_t, q)
        v_trunc_res = v - v_proj

        # Zero-padded FFT along time axis (Eq. 12: up to 25 Hz retained)
        n_fft = 1 << int(math.ceil(math.log2(max(Nt * 2, 64))))
        freqs_hz = torch.fft.rfftfreq(n_fft, d=dt, device=device, dtype=dtype)
        omega_fft = 2.0 * math.pi * freqs_hz  # (F,)

        # Process each frequency cluster with a basis-independent M-orthogonal spectral projector (Prop. 1)
        v_spec = torch.zeros_like(v)
        for cl in graph.mode_clusters:
            # P_C v = sum_{m in C} phi_m q_m (exact, invariant to arbitrary orthogonal rotation of repeated modes!)
            phi_c = phi_t[:, cl]                        # (N, |C|)
            q_c = q[:, cl, :, :]                        # (B, |C|, Nt, D)
            v_c = torch.einsum("nc,bctd->bntd", phi_c, q_c)  # (B, N, Nt, D)

            w_cl = omega_t[cl].mean().clamp_min(1e-6)
            nu_freqs = omega_fft / w_cl
            gain_c = self._eval_cluster_kernel_on_freqs(psi_t[cl[0]], nu_freqs)  # (F, D)

            v_c_fft = torch.fft.rfft(v_c, n=n_fft, dim=2)                        # (B, N, F, D)
            v_c_out = torch.fft.irfft(v_c_fft * gain_c[None, None, :, :], n=n_fft, dim=2)[:, :, :Nt, :]
            v_spec = v_spec + v_c_out

        # Residual channel acting strictly on complement outside modal subspace (Eq. 13)
        v_res = self.residual_op(v_trunc_res, edge_index)
        out = self.norm(v + self.out_proj(F.silu(v_spec + v_res)))
        return out


class MemberGSMHysteresisPICNN(nn.Module):
    """Member-Level Thermodynamically Compatible PICNN Dual Dissipation Potential
    (Eqs. 14-18 + Amendments 1 & 2 + Claude Round 2 GSM multi-surface refinements).

    Guarantees by architectural construction:
      1. Exact elastic domain ``g_e(Y; h) <= 0  <=>  |s_e|/M_y <= Y_{0,e}`` at ``Y_beta = 0``:
         ``z(tau) == 0`` identically for small excitations (Gate C6 / G16 to machine precision).
      2. Convexity of ``Phi*(Y; h)`` in ``Y = (s_1, s_2, Y_beta1, Y_beta2)`` via all-non-negative
         softplus PICNN composed with convex yield margins ``r_e = (g_e)^+`` (Lemma: mixed second
         partials >= 0 => ``grad_r Phi_tilde*(r) >= 0`` on ``R^2_{>=0}``).
      3. Sign-agnostic Proposition 2 (Discrete Second Law): ``D_ij^k = Y*^T (z^{k+1}-z^k)/dtau >= Phi*(Y*) >= 0``,
         even when ``F^h(beta)`` is concave (cyclic softening, Amendment 2)!
      4. Active hardening/softening ``beta_dot_m = sum_e lambda_e c_{e,m} >= 0`` with ``(F^h)'(0) = 0``.
    """

    def __init__(
        self,
        edge_hidden_dim: int = 64,
        picnn_width: int = 24,
        delta0: float = 0.02,
        decoupled_margins: bool = True,
    ):
        super().__init__()
        self.edge_hidden_dim = edge_hidden_dim
        self.picnn_width = picnn_width
        self.delta0 = float(delta0)
        self.decoupled_margins = bool(decoupled_margins)

        # Yield threshold correction Y_{0,e}(h_ij) = 1 + 0.2 * tanh(MLP(h_ij)) in [0.8, 1.2] (Gate G21)
        self.y0_head = nn.Sequential(
            nn.Linear(edge_hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        # Hardening/softening coupling c_e(h_ij) = softplus(MLP(h_ij)) + 1e-3 > 0 (shape |E|, 2 ends x 2 betas)
        self.c_beta_head = nn.Sequential(
            nn.Linear(edge_hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 4),
        )
        # Unconstrained-sign hardening/softening derivative R_theta(beta; h_ij) with R_tilde(0)=0 (Amendment 2!)
        # Bounded smoothly so softening cannot invert the yield margin convexity!
        self.fh_grad_net = nn.Sequential(
            nn.Linear(2 + edge_hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

        # All-non-negative 2-hidden-layer PICNN on r in R_{>=0}^M (M=1 per end if decoupled, else M=2)
        m_in = 1 if decoupled_margins else 2
        self.raw_w_r0 = nn.Parameter(torch.randn(m_in, picnn_width) * 0.2 - 1.2)
        self.raw_w_a1 = nn.Parameter(torch.randn(picnn_width, picnn_width) * 0.2 - 1.5)
        self.raw_w_r1 = nn.Parameter(torch.randn(m_in, picnn_width) * 0.2 - 1.5)
        self.raw_w_out = nn.Parameter(torch.randn(picnn_width, 1) * 0.2 - 1.0)

        # Edge features h_ij enter PICNN ONLY through additive bias terms b_k(h_ij) (Eq. 16!)
        self.b0_head = nn.Linear(edge_hidden_dim, picnn_width)
        self.b1_head = nn.Linear(edge_hidden_dim, picnn_width)

        with torch.no_grad():
            self.y0_head[-1].weight.mul_(0.05)
            self.y0_head[-1].bias.zero_()
            self.c_beta_head[-1].weight.mul_(0.05)
            self.c_beta_head[-1].bias.fill_(-1.5)
            self.fh_grad_net[-1].weight.mul_(0.05)
            self.fh_grad_net[-1].bias.zero_()
            self.b0_head.weight.mul_(0.05)
            self.b0_head.bias.fill_(-0.5)
            self.b1_head.weight.mul_(0.05)
            self.b1_head.bias.fill_(-0.5)

    def _picnn_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        W_r0 = F.softplus(self.raw_w_r0)               # (M, W) >= 0
        W_a1 = F.softplus(self.raw_w_a1)               # (W, W) >= 0
        W_r1 = F.softplus(self.raw_w_r1)               # (M, W) >= 0
        w_out = F.softplus(self.raw_w_out) + 1e-3      # (W, 1) > 0
        return W_r0, W_a1, W_r1, w_out

    @staticmethod
    def _picnn_f_and_grad(
        r_in: torch.Tensor,
        b0: torch.Tensor,
        b1: torch.Tensor,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        W_r0, W_a1, W_r1, w_out = weights
        z0 = torch.matmul(r_in, W_r0) + b0         # (..., W)
        a0 = F.softplus(z0)
        s0 = torch.sigmoid(z0)                     # da0/dz0 in (0, 1)

        z1 = torch.matmul(a0, W_a1) + torch.matmul(r_in, W_r1) + b1
        a1 = F.softplus(z1)
        s1 = torch.sigmoid(z1)                     # da1/dz1 in (0, 1)

        w_out_1d = w_out.squeeze(-1)               # (W,)
        val = torch.matmul(a1, w_out).squeeze(-1)  # (...)
        g_z1 = s1 * w_out_1d                       # (..., W)
        g_a0 = torch.matmul(g_z1, W_a1.T)          # (..., W)
        g_z0 = g_a0 * s0                           # (..., W)
        g_r = torch.matmul(g_z1, W_r1.T) + torch.matmul(g_z0, W_r0.T)  # (..., M)
        return val, g_r

    def _picnn_value_and_grad_r(
        self,
        r: torch.Tensor,
        b0: torch.Tensor,
        b1: torch.Tensor,
        weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        origin_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact analytic forward-mode evaluation of normalized PICNN ``(Phi_tilde*, dPhi_tilde*/dr)``.

        r: (..., M), b0/b1: (..., W). All weights strictly non-negative via softplus (+ floor 1e-3 on w_out).
        Subtracts ``f(0) + grad_r f(0)^T r`` so ``Phi_tilde*(0)=0`` and ``grad_r Phi_tilde*(0)=0`` identically.
        """
        w = self._picnn_weights() if weights is None else weights
        f_r, grad_r = self._picnn_f_and_grad(r, b0, b1, w)
        if origin_cache is None:
            f_0, grad_0 = self._picnn_f_and_grad(torch.zeros_like(r), b0, b1, w)
        else:
            f_0, grad_0 = origin_cache
        active = r > 0.0
        any_active = active.any(dim=-1)
        phi_val = torch.where(any_active, (f_r - f_0 - torch.sum(grad_0 * r, dim=-1)).clamp_min(0.0), torch.zeros_like(f_r))
        phi_grad = torch.where(active, (grad_r - grad_0).clamp_min(0.0), torch.zeros_like(grad_r))
        return phi_val, phi_grad

    def _y_beta_from_beta(
        self,
        beta: torch.Tensor,
        h_e: torch.Tensor,
        theta_u: torch.Tensor,
        alpha_m: torch.Tensor,
        fh_zero_cache: torch.Tensor | None = None,
        compute_fh: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute thermodynamic force ``Y_beta = -dF^h/dbeta`` and free energy ``F^h(beta)`` with ``(F^h)'(0)=0``.

        Uses a smooth bounded anti-derivative so ``F^h`` can have either positive curvature
        (hardening) or negative curvature (softening, Amendment 2) while guaranteeing
        ``c_e^T Y_beta <= Y_{0,e} - eps`` without non-convex clamping inside ``g_e``.
        """
        # Normalized beta_n = beta / theta_u in [0, 2]
        bn = (beta / theta_u[..., None].clamp_min(1e-3)).clamp(0.0, 2.0)
        # Signed learned slope R_tilde(bn; h_e) = R(bn; h_e) - R(0; h_e) => exactly 0 at bn=0!
        x_b = torch.cat([bn, h_e], dim=-1)
        if fh_zero_cache is None:
            x_0 = torch.cat([torch.zeros_like(bn), h_e], dim=-1)
            fh0 = self.fh_grad_net(x_0)
        else:
            fh0 = fh_zero_cache
        r_raw = 0.25 * torch.tanh(self.fh_grad_net(x_b) - fh0)
        # Physical sign hint from member post-yield slope alpha_m (negative => softening => Y_beta > 0)
        phys_slope = torch.clamp(-alpha_m[..., None] * 1.5, -0.20, 0.30)
        y_beta = phys_slope * torch.tanh(bn) - r_raw  # (..., 2), exact 0 when beta == 0!
        if not compute_fh:
            return y_beta, beta.new_zeros(beta.shape[:-1])
        # Approximate F^h(beta) = -int_0^beta Y_beta db via midpoint rule (consistent with Y_beta = -dF^h/dbeta)
        x_half = torch.cat([0.5 * bn, h_e], dim=-1)
        r_half = 0.25 * torch.tanh(self.fh_grad_net(x_half) - fh0)
        y_half = phys_slope * torch.tanh(0.5 * bn) - r_half
        f_h = -torch.sum(y_half * beta, dim=-1)
        return y_beta, f_h

    def potential_and_flow(
        self,
        s_hat: torch.Tensor,
        y_beta: torch.Tensor,
        y0: torch.Tensor,
        c_beta: torch.Tensor,
        b0: torch.Tensor,
        b1: torch.Tensor,
        my_scale: torch.Tensor,
        picnn_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        origin_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate ``(Phi*, dkappa_p/dtau, dbeta/dtau, D_rate)`` analytically (Props. 2, Gate G17).

        Inputs:
          s_hat: (..., 2) normalized member end moments s_e / M_y
          y_beta: (..., 2) conjugate forces Y_beta
          y0: (..., 2) yield thresholds in [0.8, 1.2]
          c_beta: (..., 2, 2) non-negative coupling matrix c_{e,m} >= 1e-3
        """
        d0 = self.delta0
        # Exact yield radius g_e = sqrt(s_hat^2 + d0^2) - sqrt(y0^2 + d0^2) + c_e^T Y_beta (Round 2 fix #1!)
        phi_s = torch.sqrt(s_hat * s_hat + d0 * d0)
        y0_s = torch.sqrt(y0 * y0 + d0 * d0)
        cy = torch.einsum("...em,...m->...e", c_beta, y_beta)
        g_e = phi_s - y0_s + cy
        r_e = F.relu(g_e)  # (..., 2) >= 0, IDENTICALLY 0 in the elastic domain!

        if self.decoupled_margins:
            # Vectorized scalar PICNN over both member ends simultaneously (..., 2, 1)
            r_in = r_e.unsqueeze(-1)                         # (..., 2, 1)
            b0_e = b0.unsqueeze(-2)                          # (..., 1, W)
            b1_e = b1.unsqueeze(-2)                          # (..., 1, W)
            oc = None if origin_cache is None else (origin_cache[0].unsqueeze(-1), origin_cache[1].unsqueeze(-2))
            phi_both, lam_both = self._picnn_value_and_grad_r(r_in, b0_e, b1_e, weights=picnn_weights, origin_cache=oc)
            phi_star = phi_both.sum(dim=-1)                  # (...)
            lam = lam_both.squeeze(-1)                       # (..., 2) >= 0, exact 0 when r_e == 0!
        else:
            phi_star, lam = self._picnn_value_and_grad_r(r_e, b0, b1, weights=picnn_weights, origin_cache=origin_cache)

        # Chain rule: dphi_s/ds_hat = s_hat / sqrt(s_hat^2 + d0^2)
        dphi_ds_hat = s_hat / phi_s.clamp_min(1e-8)
        # Dimensionless plastic flow rates
        kp_dot = lam * dphi_ds_hat                  # (..., 2) in normalized rotation units
        beta_dot = torch.einsum("...e,...em->...m", lam, c_beta)  # (..., 2) >= 0

        # Exact thermodynamic dissipation rate in normalized units: s_hat·kp_dot + y_beta·beta_dot
        # Dimensional dissipation rate scales by M_y * theta_y / T_1 (always >= 0)
        d_norm = torch.sum(s_hat * kp_dot, dim=-1) + torch.sum(y_beta * beta_dot, dim=-1)
        return phi_star, kp_dot, beta_dot, d_norm

    def integrate_members(
        self,
        u_traj: torch.Tensor,
        graph: FrameStructureGraph,
        h_e: torch.Tensor,
        dt: float,
        z_decimation: int = 8,
        n_substeps: int = 4,
        scale_my: torch.Tensor | None = None,
        scale_ei: torch.Tensor | None = None,
        K_L_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Integrate member internal variables z_ij = (kappa_p, beta) along trajectory ``u_traj (B, Nt, N)``.

        Uses semi-implicit midpoint Euler on the decimated plastic time grid (Eq. 15, §2.5-2.6),
        then linearly interpolates z(t) back to all Nt steps. Returns restoring forces ``f_s(u, z)``,
        stored energies ``E_S(t)``, cumulative hysteretic dissipation ``E_H(t)``, and exact per-step
        dissipation rate ``min_D`` for Gate G17 verification!
        """
        B, Nt, N = u_traj.shape
        device, dtype = u_traj.device, u_traj.dtype
        E = len(graph.members)

        B_mem_t = torch.as_tensor(graph.B_mem, device=device, dtype=dtype)          # (E, 2, N)
        k_bend_base = torch.as_tensor(graph.k_bend_mem, device=device, dtype=dtype) # (E, 2, 2)
        k_bend_t = k_bend_base if scale_ei is None else (k_bend_base * scale_ei[:, None, None])
        K_L_t = (
            torch.as_tensor(graph.K_L, device=device, dtype=dtype)
            if K_L_override is None
            else K_L_override
        )
        my_base = torch.as_tensor(graph.my_mem, device=device, dtype=dtype)         # (E,)
        my_t = my_base if scale_my is None else (my_base * scale_my)
        ty_base = torch.as_tensor(graph.theta_y_mem, device=device, dtype=dtype)    # (E,)
        if scale_my is not None or scale_ei is not None:
            s_m = torch.ones_like(ty_base) if scale_my is None else scale_my
            s_e = torch.ones_like(ty_base) if scale_ei is None else scale_ei
            ty_t = ty_base * (s_m / s_e.clamp_min(1e-6))
        else:
            ty_t = ty_base
        tu_t = torch.as_tensor(graph.theta_u_mem, device=device, dtype=dtype)       # (E,)
        am_t = torch.as_tensor(graph.alpha_mem, device=device, dtype=dtype)         # (E,)

        # Edge-conditioned PICNN biases, yield thresholds, and coupling matrices (computed once!)
        y0 = 1.0 + 0.2 * torch.tanh(self.y0_head(h_e))                              # (B, E, 2) in [0.8, 1.2]
        c_beta = (F.softplus(self.c_beta_head(h_e)) + 1e-3).view(B, E, 2, 2)        # (B, E, 2, 2) > 0
        b0 = self.b0_head(h_e)                                                      # (B, E, W)
        b1 = self.b1_head(h_e)                                                      # (B, E, W)

        # Hoist time-invariant PICNN weights, origin baseline (f(0), grad_r f(0)), and fh_grad_net(0)!
        picnn_w = self._picnn_weights()
        m_in = 1 if self.decoupled_margins else 2
        origin_cache = self._picnn_f_and_grad(torch.zeros(B, E, m_in, device=device, dtype=dtype), b0, b1, picnn_w)
        fh0_cache = self.fh_grad_net(torch.cat([torch.zeros(B, E, 2, device=device, dtype=dtype), h_e], dim=-1))

        # Recover all member end chord rotations kappa(t) = B_mem @ u(t): (B, Nt, E, 2)
        kappa_all = torch.einsum("eir,btr->btei", B_mem_t, u_traj)

        step_dec = max(1, int(z_decimation))
        idx_dec = list(range(0, Nt, step_dec))
        if idx_dec[-1] != Nt - 1:
            idx_dec.append(Nt - 1)
        n_dec = len(idx_dec)

        kp = torch.zeros(B, E, 2, device=device, dtype=dtype)
        beta = torch.zeros(B, E, 2, device=device, dtype=dtype)
        kp_dec = [kp]
        beta_dec = [beta]
        eh_cum_dec = [torch.zeros(B, device=device, dtype=dtype)]
        fh_dec = [torch.zeros(B, E, device=device, dtype=dtype)]
        min_d_val = torch.tensor(0.0, device=device, dtype=dtype)
        first_d = True

        eh_running = torch.zeros(B, device=device, dtype=dtype)
        d_scale = my_t * ty_t / max(graph.T1_s, 1e-4)  # (E,) J/s
        tu_exp = tu_t[None, :].expand(B, -1)
        am_exp = am_t[None, :].expand(B, -1)
        hi_sub = 0.5 * tu_t[None, :, None]
        hi_b = 2.0 * tu_t[None, :, None]
        zeros_sub = torch.zeros_like(hi_sub)
        zeros_b = torch.zeros_like(hi_b)
        my_safe = my_t[None, :, None].clamp_min(1.0)

        for k_i in range(1, n_dec):
            t_prev = idx_dec[k_i - 1]
            t_curr = idx_dec[k_i]
            dt_seg = (t_curr - t_prev) * dt
            dtau_s = (dt_seg / max(graph.T1_s, 1e-4)) / n_substeps
            k_start = kappa_all[:, t_prev]  # (B, E, 2)
            k_end = kappa_all[:, t_curr]    # (B, E, 2)

            for s_i in range(n_substeps):
                frac_s = (s_i + 1) / n_substeps
                k_sub = k_start + frac_s * (k_end - k_start)
                # Predictor-corrector semi-implicit midpoint step (exact discrete 2nd Law at Y*!)
                s_p = torch.einsum("eij,bej->bei", k_bend_t, k_sub - kp)
                y_b_p, _ = self._y_beta_from_beta(beta, h_e, tu_exp, am_exp, fh_zero_cache=fh0_cache, compute_fh=False)
                _, kp_d0, b_d0, _ = self.potential_and_flow(
                    s_p / my_safe, y_b_p, y0, c_beta, b0, b1, my_t,
                    picnn_weights=picnn_w, origin_cache=origin_cache,
                )
                dkp0 = torch.clamp((dtau_s * ty_t[None, :, None]) * kp_d0, min=-hi_sub, max=hi_sub)
                db0 = torch.clamp((dtau_s * ty_t[None, :, None]) * b_d0, min=zeros_sub, max=hi_sub)
                kp_mid = kp + 0.5 * dkp0
                beta_mid = torch.clamp(beta + 0.5 * db0, min=zeros_b, max=hi_b)

                # Finalize step with exact midpoint state Y* => exact Discrete Second Law D^k = Y* · (z^{k+1}-z^k)/dt >= 0!
                s_star = torch.einsum("eij,bej->bei", k_bend_t, k_sub - kp_mid)
                y_beta_star, _ = self._y_beta_from_beta(beta_mid, h_e, tu_exp, am_exp, fh_zero_cache=fh0_cache, compute_fh=False)
                _, kp_dot_n, beta_dot_n, d_norm_star = self.potential_and_flow(
                    s_star / my_safe, y_beta_star, y0, c_beta, b0, b1, my_t,
                    picnn_weights=picnn_w, origin_cache=origin_cache,
                )
                dkp_final = (dtau_s * ty_t[None, :, None]) * kp_dot_n
                dbeta_final = (dtau_s * ty_t[None, :, None]) * beta_dot_n
                kp = kp + dkp_final
                beta = torch.clamp(beta + dbeta_final, min=zeros_b, max=hi_b)

                d_phys_mem = d_norm_star * d_scale[None, :]  # (B, E) >= 0 identically!
                cur_min = d_phys_mem.min()
                min_d_val = cur_min if first_d else torch.minimum(min_d_val, cur_min)
                first_d = False
                eh_running = eh_running + torch.sum(d_phys_mem, dim=-1) * (dt_seg / n_substeps)

            _, f_h_end = self._y_beta_from_beta(beta, h_e, tu_exp, am_exp, fh_zero_cache=fh0_cache, compute_fh=True)
            kp_dec.append(kp)
            beta_dec.append(beta)
            eh_cum_dec.append(eh_running)
            fh_dec.append(f_h_end * (my_t[None, :]))

        # Interpolate decimated trajectories back to full Nt grid
        kp_dec_t = torch.stack(kp_dec, dim=1)          # (B, n_dec, E, 2)
        beta_dec_t = torch.stack(beta_dec, dim=1)      # (B, n_dec, E, 2)
        eh_dec_t = torch.stack(eh_cum_dec, dim=1)      # (B, n_dec)
        fh_dec_t = torch.stack(fh_dec, dim=1)          # (B, n_dec, E)

        if n_dec == Nt:
            kp_full, beta_full, eh_full, fh_full = kp_dec_t, beta_dec_t, eh_dec_t, fh_dec_t
        else:
            # Linear interpolation along time dimension
            t_grid = torch.arange(Nt, device=device, dtype=dtype)
            idx_t = torch.tensor(idx_dec, device=device, dtype=dtype)
            # For each t in 0..Nt-1 find segment [seg0, seg1]
            seg1 = torch.searchsorted(idx_t, t_grid).clamp(1, n_dec - 1)
            seg0 = seg1 - 1
            alpha_t = (t_grid - idx_t[seg0]) / (idx_t[seg1] - idx_t[seg0]).clamp_min(1e-6)
            kp_full = kp_dec_t[:, seg0] * (1.0 - alpha_t[None, :, None, None]) + kp_dec_t[:, seg1] * alpha_t[None, :, None, None]
            beta_full = beta_dec_t[:, seg0] * (1.0 - alpha_t[None, :, None, None]) + beta_dec_t[:, seg1] * alpha_t[None, :, None, None]
            eh_full = eh_dec_t[:, seg0] * (1.0 - alpha_t[None, :]) + eh_dec_t[:, seg1] * alpha_t[None, :]
            fh_full = fh_dec_t[:, seg0] * (1.0 - alpha_t[None, :, None]) + fh_dec_t[:, seg1] * alpha_t[None, :, None]

        # Exact thermodynamically consistent restoring force f_s(u, z) = K_L u - sum B_m^T k_m kappa_p
        # Notice: when kp_full == 0 (elastic domain!), f_s(u, 0) == K_L u IDENTICALLY!
        f_inel = torch.einsum("eir,eij,btej->btr", B_mem_t, k_bend_t, kp_full)  # (B, Nt, N)
        f_s = torch.matmul(u_traj, K_L_t.T) - f_inel                            # (B, Nt, N)

        # Stored elastic + hysteretic free energy E_S(t) = sum_e (0.5 (kappa-kp)^T k_e (kappa-kp) + F^h)
        k_el = kappa_all - kp_full
        e_s_el = 0.5 * torch.einsum("btei,eij,btej->bt", k_el, k_bend_t, k_el)
        e_s_full = e_s_el + torch.sum(fh_full, dim=-1)

        return {
            "f_s": f_s,
            "f_inel": f_inel,
            "kappa_p": kp_full,
            "beta": beta_full,
            "E_S": e_s_full,
            "E_H": eh_full,
            "min_dissipation": min_d_val,
            "y0": y0,
        }


# =============================================================================
# 4. Stepwise Differentiable Energy-Balance Projector (Eqs. 20-23, Prop. 3)
# =============================================================================

def compute_energy_balance(
    u: torch.Tensor,
    accel: torch.Tensor,
    f_s: torch.Tensor,
    e_s: torch.Tensor,
    e_h: torch.Tensor,
    graph: FrameStructureGraph,
    dt: float,
    include_pdelta: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute exact relative seismic energy terms (Eq. 20 + Amendment 4 gravity E_G) and gap g(t)."""
    device, dtype = u.device, u.dtype
    m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)
    C_t = torch.as_tensor(graph.C_L, device=device, dtype=dtype)
    KG_t = torch.as_tensor(graph.K_G if include_pdelta else np.zeros_like(graph.K_G), device=device, dtype=dtype)

    # Central finite-difference velocity (causal/consistent with increments du_k = u_k - u_{k-1})
    du = torch.zeros_like(u)
    du[:, 1:, :] = u[:, 1:, :] - u[:, :-1, :]
    v = du / dt

    # Midpoint trapezoidal integration along trajectory
    a_mid = torch.zeros_like(accel)
    a_mid[:, 1:] = 0.5 * (accel[:, 1:] + accel[:, :-1])
    d_ei = -torch.sum((m_diag[None, None, :] * a_mid[:, :, None]) * du, dim=-1)
    e_i = torch.cumsum(d_ei, dim=1)

    e_k = 0.5 * torch.sum(m_diag[None, None, :] * (v ** 2), dim=-1)
    d_ed = torch.sum(torch.matmul(v, C_t.T) * du, dim=-1).clamp_min(0.0)
    e_d = torch.cumsum(d_ed, dim=1)
    e_g = -0.5 * torch.sum(torch.matmul(u, KG_t.T) * u, dim=-1)

    gap = e_i - e_k - e_s - e_d - e_h - e_g
    return {
        "E_I": e_i,
        "E_K": e_k,
        "E_S": e_s,
        "E_D": e_d,
        "E_H": e_h,
        "E_G": e_g,
        "gap": gap,
        "v": v,
    }


def energy_balance_projection(
    u_raw: torch.Tensor,
    accel: torch.Tensor,
    f_s_raw: torch.Tensor,
    e_s_raw: torch.Tensor,
    e_h_raw: torch.Tensor,
    graph: FrameStructureGraph,
    dt: float,
    eps: float = 1e-8,
    include_pdelta: bool = True,
    idr_collapse_cap: float = 0.08,
    stride: int = 1,
    K_L_override: torch.Tensor | None = None,
    C_L_override: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Stepwise differentiable minimum-norm energy-balance projection (Eq. 22, Prop. 3, Amendment 4).

    Corrects predicted displacement increments ``Delta u_k`` step-by-step onto the energy manifold
    ``g(t) = E_I - E_K - E_S - E_D - E_H - E_G = 0`` using exact analytic gradient ``grad_{Delta u_k} g_k^-``.
    Disabled automatically once sidesway collapse is triggered (Amendment 4).
    """
    B, Nt, N = u_raw.shape
    device, dtype = u_raw.device, u_raw.dtype

    m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)   # (N,)
    C_t = torch.as_tensor(graph.C_L, device=device, dtype=dtype) if C_L_override is None else C_L_override
    K_L_t = torch.as_tensor(graph.K_L, device=device, dtype=dtype) if K_L_override is None else K_L_override
    KG_t = torch.as_tensor(graph.K_G if include_pdelta else np.zeros_like(graph.K_G), device=device, dtype=dtype)
    h_t = torch.as_tensor(graph.story_heights_arr, device=device, dtype=dtype)
    e_scale = graph.energy_scale()

    # Pre-compute raw increments
    du_raw = torch.zeros_like(u_raw)
    du_raw[:, 1:, :] = u_raw[:, 1:, :] - u_raw[:, :-1, :]

    # Non-elastic energy increment d(E_H + F_h_resid) carried from member internal state
    # Decompose E_S_raw = 0.5 u^T K_L u + delta_e_s_inel so elastic part updates analytically with u*!
    e_s_el_raw = 0.5 * torch.sum(torch.matmul(u_raw, K_L_t.T) * u_raw, dim=-1)
    e_inel_offset = (e_s_raw - e_s_el_raw) + e_h_raw  # (B, Nt)
    d_inel = torch.zeros_like(e_inel_offset)
    d_inel[:, 1:] = e_inel_offset[:, 1:] - e_inel_offset[:, :-1]

    u_curr = torch.zeros(B, N, device=device, dtype=dtype)
    e_i_acc = torch.zeros(B, device=device, dtype=dtype)
    e_d_acc = torch.zeros(B, device=device, dtype=dtype)
    e_inel_acc = torch.zeros(B, device=device, dtype=dtype)
    g_prev_plus = torch.zeros(B, device=device, dtype=dtype)
    collapsed = torch.zeros(B, device=device, dtype=torch.bool)

    u_corr_list = [u_curr]
    gap_plus_list = [g_prev_plus]
    rho_list = []
    eps0_list = []
    e_i_list = [e_i_acc]
    e_k_list = [torch.zeros(B, device=device, dtype=dtype)]
    e_d_list = [e_d_acc]
    e_s_list = [torch.zeros(B, device=device, dtype=dtype)]
    e_g_list = [torch.zeros(B, device=device, dtype=dtype)]

    K_eff = K_L_t - KG_t
    eps_scaled = eps * (e_scale ** 2) / max(graph.u_y_m ** 2, 1e-8)

    for k in range(1, Nt):
        a_mid = 0.5 * (accel[:, k] + accel[:, k - 1])  # (B,)
        # Buckingham-Pi T1-scaled anchor: preserves smooth O(dt) velocity across 3-12+ story periods without drift!
        alpha_anc = min(0.04, 0.40 * dt / max(graph.T1_s, 0.25))
        du_k = (1.0 - alpha_anc) * du_raw[:, k, :] + alpha_anc * (u_raw[:, k, :] - u_curr)  # (B, N)
        d_in_k = d_inel[:, k]                          # (B,)

        def _eval_gap_and_grad(du_try: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            u_try = u_curr + du_try
            v_try = du_try / dt
            ei_try = e_i_acc - torch.sum((m_diag[None, :] * a_mid[:, None]) * du_try, dim=-1)
            ek_try = 0.5 * torch.sum(m_diag[None, :] * (v_try ** 2), dim=-1)
            c_du = torch.matmul(du_try, C_t.T)
            ed_try = e_d_acc + (torch.sum(c_du * du_try, dim=-1) / dt).clamp_min(0.0)
            es_g_try = 0.5 * torch.sum(torch.matmul(u_try, K_eff.T) * u_try, dim=-1)
            e_in_try = e_inel_acc + d_in_k
            g_try = ei_try - ek_try - ed_try - es_g_try - e_in_try

            # Exact analytic gradient of g_k with respect to du_k (Eq. 22!):
            #   d(E_I)/d(du) = -M iota a_mid
            #   d(E_K)/d(du) = (1/dt^2) M du
            #   d(E_D)/d(du) = (2/dt) C du
            #   d(E_S + E_G)/d(du) = (K_L - K_G) (u_{k-1} + du)
            grad_g = (
                -m_diag[None, :] * a_mid[:, None]
                - (m_diag[None, :] / (dt * dt)) * du_try
                - (2.0 / dt) * c_du
                - torch.matmul(u_try, K_eff.T)
            )
            return g_try, grad_g, ei_try, ek_try, ed_try, es_g_try

        g_minus, grad_g, _, _, _, _ = _eval_gap_and_grad(du_k)
        # Newly generated gap |g_k^- - g_{k-1}^+| (Prop. 3)
        eps0_list.append(torch.abs(g_minus - g_prev_plus))

        # Exact quadratic minimum-norm manifold projection along grad_g (reduces to Eq. 22 as c2 -> 0)
        # g(du + tau * d) = g_minus + b * tau - c2 * tau^2, where d = grad_g, b = ||d||^2 >= 0,
        # c2 = d^T (0.5*M/dt^2 + C/dt + 0.5*(K_L - K_G)) d > 0.
        b_lin = torch.sum(grad_g * grad_g, dim=-1) + eps_scaled
        c2_quad = (
            0.5 * torch.sum((m_diag[None, :] / (dt * dt)) * (grad_g ** 2), dim=-1)
            + torch.sum(torch.matmul(grad_g, C_t.T) * grad_g, dim=-1) / dt
            + 0.5 * torch.sum(torch.matmul(grad_g, K_eff.T) * grad_g, dim=-1)
        ).clamp_min(1e-12)
        disc = b_lin * b_lin + 4.0 * c2_quad * g_minus
        # Citardauq stable root when disc >= 0, exact parabola vertex b / (2*c2) when disc < 0
        tau_root = -2.0 * g_minus / (b_lin + torch.sqrt(disc.clamp_min(0.0)) + 1e-12)
        tau_vert = b_lin / (2.0 * c2_quad + 1e-12)
        tau = torch.where(disc >= 0.0, tau_root, tau_vert)
        step_vec = tau[:, None] * grad_g
        # Soft trust cap preserving strict descent direction without injecting velocity jitter
        step_norm = torch.linalg.norm(step_vec, dim=-1, keepdim=True).clamp_min(1e-12)
        max_step = 0.12 * graph.u_y_m + 0.65 * torch.linalg.norm(du_k, dim=-1, keepdim=True)
        step_vec = step_vec * torch.minimum(torch.ones_like(step_norm), max_step / step_norm)
        du_cand = du_k + step_vec
        g_cand, _, ei_cand, ek_cand, ed_cand, _ = _eval_gap_and_grad(du_cand)
        g_raw_step, _, ei_raw_step, ek_raw_step, ed_raw_step, _ = _eval_gap_and_grad(du_k)
        # Strictly non-expansive stepwise energy contraction |g_k^+| <= |g_k^-| (Prop. 3)
        accept = (~collapsed) & (torch.abs(g_cand) <= torch.abs(g_raw_step))
        du_star = torch.where(accept[:, None], du_cand, du_k)
        g_plus = torch.where(accept, g_cand, g_raw_step)
        ei_k = torch.where(accept, ei_cand, ei_raw_step)
        ek_k = torch.where(accept, ek_cand, ek_raw_step)
        ed_k = torch.where(accept, ed_cand, ed_raw_step)
        u_curr = u_curr + du_star
        e_i_acc = ei_k
        e_d_acc = ed_k
        e_inel_acc = e_inel_acc + d_in_k

        # Contraction ratio rho_k = |g_k^+| / |g_k^-| where |g_k^-| > 1e-6 * e_scale
        valid_g = (~collapsed) & (torch.abs(g_minus) > 1e-5 * e_scale)
        rho_k = torch.where(valid_g, torch.abs(g_plus) / torch.abs(g_minus).clamp_min(1e-12), torch.zeros_like(g_plus))
        rho_list.append(rho_k)
        g_prev_plus = g_plus

        # Check sidesway collapse for subsequent steps
        drifts = torch.empty_like(u_curr)
        drifts[:, 0] = u_curr[:, 0]
        if N > 1:
            drifts[:, 1:] = u_curr[:, 1:] - u_curr[:, :-1]
        idr_k = torch.max(torch.abs(drifts) / h_t[None, :], dim=-1).values
        collapsed = collapsed | (idr_k >= idr_collapse_cap)

        es_k = 0.5 * torch.sum(torch.matmul(u_curr, K_L_t.T) * u_curr, dim=-1) + (e_s_raw[:, k] - e_s_el_raw[:, k])
        eg_k = -0.5 * torch.sum(torch.matmul(u_curr, KG_t.T) * u_curr, dim=-1)

        u_corr_list.append(u_curr)
        gap_plus_list.append(g_plus)
        e_i_list.append(e_i_acc)
        e_k_list.append(ek_k)
        e_d_list.append(e_d_acc)
        e_s_list.append(es_k)
        e_g_list.append(eg_k)

    u_star = torch.stack(u_corr_list, dim=1)
    gap_plus = torch.stack(gap_plus_list, dim=1)
    rho_all = torch.stack(rho_list, dim=1)
    eps0_all = torch.stack(eps0_list, dim=1)
    e_i_out = torch.stack(e_i_list, dim=1)
    e_k_out = torch.stack(e_k_list, dim=1)
    e_d_out = torch.stack(e_d_list, dim=1)
    e_s_out = torch.stack(e_s_list, dim=1)
    e_g_out = torch.stack(e_g_list, dim=1)

    max_ei = torch.max(torch.abs(e_i_out), dim=1).values.clamp_min(1e-8)
    egr_post = torch.max(torch.abs(gap_plus), dim=1).values / max_ei

    # Trajectory-level normalized EGR non-expansiveness guard (when denominator E_I shifts under large raw drift)
    eb_raw_ref = compute_energy_balance(
        u_raw, accel, f_s_raw, e_s_raw, e_h_raw, graph, dt, include_pdelta=include_pdelta
    )
    egr_raw_ref = torch.max(torch.abs(eb_raw_ref["gap"]), dim=1).values / torch.max(
        torch.abs(eb_raw_ref["E_I"]), dim=1
    ).values.clamp_min(1e-8)
    worse_mask = egr_post > egr_raw_ref
    if bool(worse_mask.any()):
        u_star = torch.where(worse_mask[:, None, None], u_raw, u_star)
        gap_plus = torch.where(worse_mask[:, None], eb_raw_ref["gap"], gap_plus)
        e_i_out = torch.where(worse_mask[:, None], eb_raw_ref["E_I"], e_i_out)
        e_k_out = torch.where(worse_mask[:, None], eb_raw_ref["E_K"], e_k_out)
        e_d_out = torch.where(worse_mask[:, None], eb_raw_ref["E_D"], e_d_out)
        e_s_out = torch.where(worse_mask[:, None], eb_raw_ref["E_S"], e_s_out)
        e_g_out = torch.where(worse_mask[:, None], eb_raw_ref["E_G"], e_g_out)
        egr_post = torch.where(worse_mask, egr_raw_ref, egr_post)

    max_rho = torch.max(rho_all, dim=1).values
    max_eps0 = torch.max(eps0_all, dim=1).values / torch.max(torch.abs(e_i_out), dim=1).values.clamp_min(1e-8)

    return {
        "u_star": u_star,
        "gap_plus": gap_plus,
        "E_I": e_i_out,
        "E_K": e_k_out,
        "E_D": e_d_out,
        "E_S": e_s_out,
        "E_H": e_h_raw,
        "E_G": e_g_out,
        "egr_post": egr_post,
        "max_rho": max_rho,
        "max_eps0_rel": max_eps0,
    }


# =============================================================================
# 5. Ground-Truth-Free Online Error Indicator & Conformal Quantile Fallback
# =============================================================================

class OnlineErrorIndicatorAndFallback:
    """Ground-truth-free online error indicator eta & conformalized monotone 8-knot quantile fit
    (Eqs. 24-25 + §3.2 conformal calibration & OOD d_M guard).
    """

    def __init__(
        self,
        gamma: tuple[float, float, float] = (0.62, 0.27, 0.11),
        alpha: float = 0.10,
        e_tol: float = 0.08,
        n_knots: int = 8,
    ):
        self.gamma_paper = np.asarray(gamma, dtype=np.float64)
        self.gamma = self.gamma_paper.copy()
        self.alpha = float(alpha)
        self.e_tol = float(e_tol)
        self.n_knots = int(n_knots)

        # Training modal descriptor distribution for Mahalanobis distance d_M
        self.psi_mean: np.ndarray | None = None
        self.psi_cov_inv: np.ndarray | None = None
        self.dm_p99: float = 1.0

        # Monotone piecewise-linear quantile fit Q_hat_{1-alpha}(eta) + additive loss-space bound (F10 fix!)
        self.knots: np.ndarray | None = None
        self.knot_vals: np.ndarray | None = None
        self.conformal_mult: float = 1.0
        self.loss_knots: np.ndarray | None = None
        self.loss_knot_vals: np.ndarray | None = None
        self.loss_conformal_add: float = 0.0
        self.eta_star: float = 0.086
        self.dm_ood_thresh: float = 2.5

    def fit_modal_distribution(self, train_graphs: list[FrameStructureGraph]) -> None:
        """Fit mean, regularized inverse covariance, and 99th-percentile d_M on training graphs."""
        psis = np.stack([g.modal_descriptors[0] for g in train_graphs], axis=0)  # (N_tr, 7) fundamental mode + pool
        # Also include weighted mean across retained modes for richer topology signature
        psi_agg = np.stack([
            np.concatenate([g.modal_descriptors[0], np.mean(g.modal_descriptors, axis=0)])
            for g in train_graphs
        ], axis=0)  # (N_tr, 14)
        self.psi_mean = psi_agg.mean(axis=0)
        xc = psi_agg - self.psi_mean[None, :]
        cov = (xc.T @ xc) / max(len(train_graphs) - 1, 1) + 1e-3 * np.eye(psi_agg.shape[1])
        self.psi_cov_inv = np.linalg.inv(cov)
        dm_raw = np.array([self._raw_mahalanobis(g) for g in train_graphs], dtype=np.float64)
        self.dm_p99 = max(float(np.percentile(dm_raw, 99)), 1e-4)

    def _raw_mahalanobis(self, graph: FrameStructureGraph) -> float:
        if self.psi_mean is None or self.psi_cov_inv is None:
            return 0.0
        psi_v = np.concatenate([graph.modal_descriptors[0], np.mean(graph.modal_descriptors, axis=0)])
        diff = psi_v - self.psi_mean
        return float(math.sqrt(max(float(diff @ self.psi_cov_inv @ diff), 0.0)))

    def mahalanobis_normalized(self, graph: FrameStructureGraph) -> float:
        """99th-percentile-normalized Mahalanobis distance d_M (Eq. 24)."""
        return self._raw_mahalanobis(graph) / max(self.dm_p99, 1e-4)

    def compute_indicator(
        self,
        r_norm: np.ndarray,
        g_norm: np.ndarray,
        d_m: np.ndarray,
        use_paper_weights: bool = False,
    ) -> np.ndarray:
        """Evaluate online error indicator eta = gamma_1*r_norm + gamma_2*g_norm + gamma_3*d_M (Eq. 24)."""
        g = self.gamma_paper if use_paper_weights else self.gamma
        return g[0] * np.asarray(r_norm, dtype=np.float64) + g[1] * np.asarray(g_norm, dtype=np.float64) + g[2] * np.asarray(d_m, dtype=np.float64)

    @staticmethod
    def _pinball_loss(err: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
        diff = err - q_pred
        return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))

    @staticmethod
    def _eval_pwl(eta: np.ndarray, knots: np.ndarray, vals: np.ndarray) -> np.ndarray:
        """Evaluate nondecreasing piecewise-linear function with linear extrapolation above top knot."""
        e = np.asarray(eta, dtype=np.float64)
        y = np.interp(e, knots, vals)
        # Positive slope linear extrapolation above last knot so severe OOD always triggers fallback!
        if len(knots) >= 2:
            slope_hi = max((vals[-1] - vals[-2]) / max(knots[-1] - knots[-2], 1e-6), 0.25)
            above = e > knots[-1]
            y = np.where(above, vals[-1] + slope_hi * (e - knots[-1]), y)
        return y

    def calibrate(
        self,
        r_norm_cal: np.ndarray,
        g_norm_cal: np.ndarray,
        d_m_cal: np.ndarray,
        true_err_cal: np.ndarray,
        refit_gamma: bool = True,
        conformal_split: float = 0.35,
        seed: int = 0,
        graph_ids: np.ndarray | None = None,
        true_loss_err_cal: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Fit monotone 8-knot piecewise-linear Q_hat_{1-alpha}(eta) + graph-level split-conformal bounds (§3.2, F10 fix).

        Fixes F10:
          1. Splits by disjoint structural graphs when ``graph_ids`` has >= 3 unique topologies
             (preventing correlated-record leakage across fit/conformal splits), and activates
             split-conformal down to ``n >= 8`` without silently falling back to ``n_conf = 0`` at ``n = 24``.
          2. Applies unclipped finite-sample split-conformal quantile scaling (no arbitrary ``2.5`` cap).
          3. Calibrates an additive loss-space conformal upper bound ``Q_hat^loss_{1-alpha}(eta)``
             on ``|Y_HF - Y_SeisGNO|`` so Tier-C CVaR envelopes remain valid even when ``Y_LF == 0``.
        """
        r_c = np.asarray(r_norm_cal, dtype=np.float64)
        g_c = np.asarray(g_norm_cal, dtype=np.float64)
        d_c = np.asarray(d_m_cal, dtype=np.float64)
        e_c = np.asarray(true_err_cal, dtype=np.float64)
        n = len(e_c)
        tau = 1.0 - self.alpha

        rng = np.random.default_rng(seed)
        used_graph_split = False
        if graph_ids is not None:
            gids = np.asarray(graph_ids)
            uniq_g = np.unique(gids)
            if len(uniq_g) >= 3:
                used_graph_split = True
                perm_g = rng.permutation(uniq_g)
                n_conf_g = min(len(uniq_g) - 1, max(1, int(round(conformal_split * len(uniq_g)))))
                conf_g_set = set(perm_g[:n_conf_g].tolist())
                is_conf = np.array([g in conf_g_set for g in gids], dtype=bool)
                conf_idx = np.flatnonzero(is_conf)
                fit_idx = np.flatnonzero(~is_conf)
                n_conf = int(conf_idx.size)
            else:
                perm = rng.permutation(n)
                n_conf = max(4, int(round(conformal_split * n))) if n >= 8 else 0
                conf_idx = perm[:n_conf]
                fit_idx = perm[n_conf:]
        else:
            perm = rng.permutation(n)
            n_conf = max(4, int(round(conformal_split * n))) if n >= 8 else 0
            fit_idx = perm[n_conf:]
            conf_idx = perm[:n_conf]

        if fit_idx.size < 4:
            fit_idx = np.arange(n)
            conf_idx = np.array([], dtype=int)
            n_conf = 0

        # Optional simplex refit of (gamma_1, gamma_2, gamma_3) strictly on fit_idx
        if refit_gamma and len(fit_idx) >= 10:
            def _gamma_obj(u: np.ndarray) -> float:
                ex = np.exp(u - np.max(u))
                w = ex / ex.sum()
                w = np.array([w[0] * 0.92, w[1] * 0.92, 0.08 + w[2] * 0.92])
                w = w / w.sum()
                eta_f = w[0] * r_c[fit_idx] + w[1] * g_c[fit_idx] + w[2] * d_c[fit_idx]
                if np.std(eta_f) < 1e-8 or np.std(e_c[fit_idx]) < 1e-8:
                    return 0.0
                return -float(np.corrcoef(eta_f, e_c[fit_idx])[0, 1])

            res_g = minimize(_gamma_obj, np.log(self.gamma_paper + 1e-6), method="Nelder-Mead")
            ex = np.exp(res_g.x - np.max(res_g.x))
            w_refit = ex / ex.sum()
            w_refit = np.array([w_refit[0] * 0.92, w_refit[1] * 0.92, 0.08 + w_refit[2] * 0.92])
            self.gamma = w_refit / w_refit.sum()

        eta_fit = self.compute_indicator(r_c[fit_idx], g_c[fit_idx], d_c[fit_idx])
        e_fit = e_c[fit_idx]

        q_grid = np.linspace(0.0, 1.0, self.n_knots)
        knots = np.quantile(eta_fit, q_grid)
        for i in range(1, len(knots)):
            if knots[i] <= knots[i - 1] + 1e-6:
                knots[i] = knots[i - 1] + 1e-4

        def _unpack(params: np.ndarray) -> np.ndarray:
            v0 = math.exp(float(np.clip(params[0], -10.0, 2.0)))
            inc = np.exp(np.clip(params[1:], -12.0, 2.0))
            return np.concatenate([[v0], v0 + np.cumsum(inc)])

        def _pwl_obj(params: np.ndarray) -> float:
            vals = _unpack(params)
            pred = self._eval_pwl(eta_fit, knots, vals)
            return self._pinball_loss(e_fit, pred, tau) + 1e-4 * float(np.sum(np.diff(vals) ** 2))

        e_q = max(float(np.quantile(e_fit, tau)), 1e-3)
        p0 = np.full(self.n_knots, math.log(max(e_q / self.n_knots, 1e-4)))
        p0[0] = math.log(max(float(np.quantile(e_fit, 0.25)), 1e-4))
        res_q = minimize(_pwl_obj, p0, method="BFGS", options={"maxiter": 200})
        vals = _unpack(res_q.x)

        self.knots = knots
        self.knot_vals = vals

        # Unclipped finite-sample split-conformal inflation on disjoint conf_idx (F10 fix!)
        if n_conf >= 4:
            eta_conf = self.compute_indicator(r_c[conf_idx], g_c[conf_idx], d_c[conf_idx])
            q_conf = np.maximum(self._eval_pwl(eta_conf, knots, vals), 1e-4)
            scores = e_c[conf_idx] / q_conf
            k_ord = min(n_conf, int(math.ceil((n_conf + 1) * tau))) - 1
            self.conformal_mult = float(max(1.0, np.sort(scores)[max(k_ord, 0)]))
        else:
            self.conformal_mult = 1.0

        # Parallel additive loss-space conformal upper bound Q_hat^loss_{1-alpha}(eta) on |Y_HF - Y_LF| (F10 fix!)
        if true_loss_err_cal is not None:
            le_c = np.clip(np.asarray(true_loss_err_cal, dtype=np.float64), 0.0, 1.0)
            le_fit = le_c[fit_idx]

            def _loss_pwl_obj(params: np.ndarray) -> float:
                lvals = _unpack(params)
                lpred = self._eval_pwl(eta_fit, knots, lvals)
                return self._pinball_loss(le_fit, lpred, tau) + 1e-4 * float(np.sum(np.diff(lvals) ** 2))

            le_q = max(float(np.quantile(le_fit, tau)), 1e-4)
            lp0 = np.full(self.n_knots, math.log(max(le_q / self.n_knots, 1e-5)))
            lp0[0] = math.log(max(float(np.quantile(le_fit, 0.25)), 1e-5))
            res_lq = minimize(_loss_pwl_obj, lp0, method="BFGS", options={"maxiter": 180})
            self.loss_knots = knots.copy()
            self.loss_knot_vals = _unpack(res_lq.x)
            if n_conf >= 4:
                eta_conf = self.compute_indicator(r_c[conf_idx], g_c[conf_idx], d_c[conf_idx])
                lq_conf = self._eval_pwl(eta_conf, self.loss_knots, self.loss_knot_vals)
                l_resid = le_c[conf_idx] - lq_conf
                k_ord = min(n_conf, int(math.ceil((n_conf + 1) * tau))) - 1
                self.loss_conformal_add = float(max(0.0, np.sort(l_resid)[max(k_ord, 0)]))
            else:
                self.loss_conformal_add = 0.0
        else:
            self.loss_knots = knots.copy()
            self.loss_knot_vals = np.clip(0.35 * vals, 0.0, 1.0)
            self.loss_conformal_add = 0.0

        # Solve threshold eta* where Q_hat_{1-alpha}(eta*) == e_tol
        eta_scan = np.linspace(0.0, max(float(knots[-1]) * 2.5, 1.0), 4000)
        q_scan = self.predict_quantile_bound(eta_scan)
        hit = np.flatnonzero(q_scan > self.e_tol)
        self.eta_star = float(eta_scan[hit[0]]) if hit.size > 0 else float(knots[-1])

        eta_all = self.compute_indicator(r_c, g_c, d_c)
        q_all = self.predict_quantile_bound(eta_all)
        corr = float(np.corrcoef(eta_all, e_c)[0, 1]) if np.std(eta_all) > 1e-10 and np.std(e_c) > 1e-10 else 0.0
        cov_all = float(np.mean(e_c <= q_all))
        cov_conf = float(np.mean(e_c[conf_idx] <= q_all[conf_idx])) if n_conf > 0 else cov_all
        return {
            "pearson_r_cal": corr,
            "empirical_coverage_cal": cov_all,
            "empirical_coverage_conf": cov_conf,
            "graph_level_split": bool(used_graph_split),
            "n_conf": int(n_conf),
            "n_conformal_heldout": float(n_conf),
            "conformal_mult": self.conformal_mult,
            "loss_conformal_add": self.loss_conformal_add,
            "eta_star": self.eta_star,
            "gamma_refit_0": float(self.gamma[0]),
            "gamma_refit_1": float(self.gamma[1]),
            "gamma_refit_2": float(self.gamma[2]),
        }

    def predict_quantile_bound(self, eta: np.ndarray) -> np.ndarray:
        """Evaluate conformalized monotone upper error bound Q_hat_{1-alpha}(eta)."""
        e = np.asarray(eta, dtype=np.float64)
        if self.knots is None or self.knot_vals is None:
            return np.clip(e * 0.9, 0.0, 2.0)
        return self.conformal_mult * self._eval_pwl(e, self.knots, self.knot_vals)

    def predict_loss_error_bound(self, eta: np.ndarray) -> np.ndarray:
        """Evaluate additive loss-space conformal upper bound Q_hat^loss_{1-alpha}(eta) in [0, 1] (F10 fix)."""
        e = np.asarray(eta, dtype=np.float64)
        if self.loss_knots is None or self.loss_knot_vals is None:
            return np.clip(0.35 * self.predict_quantile_bound(e), 0.0, 1.0)
        return np.clip(self._eval_pwl(e, self.loss_knots, self.loss_knot_vals) + self.loss_conformal_add, 0.0, 1.0)

    def should_fallback(self, eta: np.ndarray, d_m: np.ndarray | None = None) -> np.ndarray:
        """Tier-A deterministic fallback criterion: Q_hat(eta) > e_tol OR extreme OOD d_M > dm_ood_thresh."""
        q_bound = self.predict_quantile_bound(eta)
        trig = q_bound > self.e_tol
        if d_m is not None:
            trig = trig | (np.asarray(d_m, dtype=np.float64) > self.dm_ood_thresh)
        return trig


# =============================================================================
# 6. Full SeisGNO Surrogate Model (Residual-on-Linear + 2-Sweep Picard)
# =============================================================================

@dataclass
class SeisGNOConfig:
    enc_dim: int = 64
    op_channels: int = 32
    n_op_layers: int = 2
    kernel_width: int = 48
    n_nu_grid: int = 64
    picnn_width: int = 24
    z_decimation: int = 8
    n_substeps: int = 4
    n_picard: int = 2
    z_gate_ref: float = 0.05
    lambda_com: float = 0.10
    lambda_spec: float = 0.05
    lambda_eta: float = 0.01
    e_tol: float = 0.08
    alpha_conf: float = 0.10
    include_pdelta: bool = True
    idr_collapse_cap: float = 0.08
    decoupled_margins: bool = True


class SeisGNO(nn.Module):
    """Physics-Guided Graph Neural Operator for Real-Time Seismic Frame Response.

    Residual-on-Linear formulation (§2.2):
      1. Computes exact parameter-free linear modal response ``u_lin(t)`` via FFT transfer functions.
      2. Resolves ``u <-> z`` via 2-sweep Picard iteration:
         - Member-level GSM-PICNN integrates ``z = (kappa^p, beta)`` from ``u``;
         - Modal Spectral Operator + Residual Channel maps ``[h_v, a_tilde, r_in_tilde]`` -> ``w``;
         - Output gated by ``tanh(||z||_1 / z_ref)`` so ``z == 0 => u == u_lin`` to machine precision (Gate G16!).
      3. Computes raw unprojected EOM residual ``r^raw``, energy gap ``g^raw``, and online indicator ``eta``
         BEFORE applying the stepwise differentiable energy-balance projection ``u*`` (Eqs. 22, 24).
    """

    def __init__(self, cfg: SeisGNOConfig | None = None):
        super().__init__()
        self.cfg = cfg or SeisGNOConfig()
        c = self.cfg

        self.graph_encoder = FrameGraphEncoder(node_in_dim=8, edge_in_dim=6, hidden_dim=c.enc_dim)
        # Lift [h_v (enc_dim), a_tilde (1), r_in_tilde (1), u_lin_tilde (1)] -> op_channels
        self.in_lift = nn.Linear(c.enc_dim + 3, c.op_channels)
        self.op_layers = nn.ModuleList([
            TopologyAdaptiveModalSpectralLayer(
                channels=c.op_channels,
                kernel_width=c.kernel_width,
                n_nu_grid=c.n_nu_grid,
            )
            for _ in range(c.n_op_layers)
        ])
        self.out_proj = nn.Sequential(
            nn.Linear(c.op_channels, c.op_channels),
            nn.SiLU(),
            nn.Linear(c.op_channels, 1),
        )
        with torch.no_grad():
            self.out_proj[-1].weight.mul_(0.05)
            self.out_proj[-1].bias.zero_()

        self.member_hyst = MemberGSMHysteresisPICNN(
            edge_hidden_dim=c.enc_dim,
            picnn_width=c.picnn_width,
            decoupled_margins=c.decoupled_margins,
        )
        self.error_monitor = OnlineErrorIndicatorAndFallback(
            alpha=c.alpha_conf,
            e_tol=c.e_tol,
        )

    @staticmethod
    def linear_modal_response(
        graph: FrameStructureGraph,
        accel: torch.Tensor,
        dt: float,
        K_L_override: torch.Tensor | None = None,
        C_L_override: torch.Tensor | None = None,
        K_G_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact parameter-free linear modal response ``u_lin(t)`` of shape ``(B, Nt, N)`` via FFT.

        Solves M u_ddot + C u_dot + (K_L - K_G) u = -M iota a(t) in modal coordinates.
        When ``K_L_override`` carries autograd (e.g. member stiffness sensitivities ``d_ln_ei``),
        differentiates through ``torch.linalg.eigh`` on the N x N condensed frame matrix.
        """
        B, Nt = accel.shape
        N = graph.n_stories
        device, dtype = accel.device, accel.dtype

        if K_L_override is not None:
            m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)
            inv_sq_m = torch.diag(1.0 / torch.sqrt(m_diag.clamp_min(1e-8)))
            kg_t = (
                torch.as_tensor(graph.K_G, device=device, dtype=dtype)
                if K_G_override is None
                else K_G_override
            )
            c_t = (
                torch.as_tensor(graph.C_L, device=device, dtype=dtype)
                if C_L_override is None
                else C_L_override
            )
            k_eff_sym = 0.5 * ((K_L_override - kg_t) + (K_L_override - kg_t).T)
            a_sym = inv_sq_m @ k_eff_sym @ inv_sq_m
            eigvals, eigvecs = torch.linalg.eigh(a_sym)
            omega_t = torch.sqrt(eigvals.clamp_min(1e-4))
            phi_t = inv_sq_m @ eigvecs
            gamma_t = torch.sum(phi_t * m_diag[:, None], dim=0)
            c_mod_diag = torch.sum(phi_t * (c_t @ phi_t), dim=0)
            xi_t = (c_mod_diag / (2.0 * omega_t).clamp_min(1e-6)).clamp(1e-4, 0.95)
        else:
            phi_t = torch.as_tensor(graph.phi, device=device, dtype=dtype)          # (N, N)
            omega_t = torch.as_tensor(graph.omega, device=device, dtype=dtype)      # (N,)
            gamma_t = torch.as_tensor(graph.gamma_m, device=device, dtype=dtype)    # (N,)
            xi_t = torch.as_tensor(graph.xi_m, device=device, dtype=dtype)          # (N,)

        n_fft = 1 << int(math.ceil(math.log2(max(Nt * 4, 256))))
        freqs = torch.fft.rfftfreq(n_fft, d=dt, device=device, dtype=dtype)
        w = 2.0 * math.pi * freqs                                               # (F,)

        a_fft = torch.fft.rfft(accel, n=n_fft, dim=1)                           # (B, F)
        # H_m(w) = -Gamma_m / (omega_m^2 - w^2 + 2 i xi_m omega_m w)
        w0 = omega_t[:, None]                                                   # (N, 1)
        xi = xi_t[:, None]
        g = gamma_t[:, None]
        den = torch.complex(w0 * w0 - w[None, :] ** 2, 2.0 * xi * w0 * w[None, :])
        H = -g / (den + 1e-12)                                                  # (N, F)

        q_fft = a_fft[:, None, :] * H[None, :, :]                               # (B, N, F)
        q_t = torch.fft.irfft(q_fft, n=n_fft, dim=2)[:, :, :Nt]                 # (B, N, Nt)
        return torch.einsum("nm,bmt->btn", phi_t, q_t)

    @staticmethod
    def spectral_derivatives(u: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """First and second time derivatives (velocity, acceleration) without FFT wraparound Gibbs ringing.

        Uses 4th-order central differences on the interior (t in [2, Nt-3]) and 2nd-order
        central/one-sided differences at boundaries so non-periodic plastic residual drift
        u(T) != 0 never triggers wraparound spikes in EOM residual r^raw or loss L_com.
        """
        Nt = u.shape[1]
        v = torch.zeros_like(u)
        a = torch.zeros_like(u)
        if Nt >= 5:
            v[:, 2:-2, :] = (-u[:, 4:, :] + 8.0 * u[:, 3:-1, :] - 8.0 * u[:, 1:-3, :] + u[:, :-4, :]) / (12.0 * dt)
            a[:, 2:-2, :] = (-u[:, 4:, :] + 16.0 * u[:, 3:-1, :] - 30.0 * u[:, 2:-2, :] + 16.0 * u[:, 1:-3, :] - u[:, :-4, :]) / (12.0 * dt * dt)
            # 2nd-order near boundaries
            v[:, 1, :] = (u[:, 2, :] - u[:, 0, :]) / (2.0 * dt)
            v[:, -2, :] = (u[:, -1, :] - u[:, -3, :]) / (2.0 * dt)
            v[:, 0, :] = (-3.0 * u[:, 0, :] + 4.0 * u[:, 1, :] - u[:, 2, :]) / (2.0 * dt)
            v[:, -1, :] = (3.0 * u[:, -1, :] - 4.0 * u[:, -2, :] + u[:, -3, :]) / (2.0 * dt)
            a[:, 1, :] = (u[:, 2, :] - 2.0 * u[:, 1, :] + u[:, 0, :]) / (dt * dt)
            a[:, -2, :] = (u[:, -1, :] - 2.0 * u[:, -2, :] + u[:, -3, :]) / (dt * dt)
            a[:, 0, :] = a[:, 1, :]
            a[:, -1, :] = a[:, -2, :]
        elif Nt >= 3:
            v[:, 1:-1, :] = (u[:, 2:, :] - u[:, :-2, :]) / (2.0 * dt)
            v[:, 0, :] = (u[:, 1, :] - u[:, 0, :]) / dt
            v[:, -1, :] = (u[:, -1, :] - u[:, -2, :]) / dt
            a[:, 1:-1, :] = (u[:, 2:, :] - 2.0 * u[:, 1:-1, :] + u[:, :-2, :]) / (dt * dt)
        return v, a

    def forward(
        self,
        graph: FrameStructureGraph,
        accel: torch.Tensor,
        dt: float,
        apply_projection: bool = True,
        d_ln_my: torch.Tensor | None = None,
        d_ln_ei: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full SeisGNO forward pass for a batch of ground motions on structure ``graph``.

        Parameters
        ----------
        graph : FrameStructureGraph (any story count N_s, zero-shot topology adaptive!)
        accel : (B, Nt) ground acceleration tensor in m/s^2
        dt : time step (s)
        apply_projection : whether to apply stepwise energy-balance projection (Eq. 22)
        d_ln_my, d_ln_ei : optional (|E|,) log-member perturbations for reverse-mode retrofit sensitivities
        """
        if accel.ndim == 1:
            accel = accel.unsqueeze(0)
        if accel.is_floating_point() and accel.dtype in (torch.float16, torch.bfloat16):
            accel = accel.float()
        with torch.amp.autocast(device_type=accel.device.type, enabled=False):
            return self._forward_fp32(graph, accel, dt, apply_projection=apply_projection, d_ln_my=d_ln_my, d_ln_ei=d_ln_ei)

    def _forward_fp32(
        self,
        graph: FrameStructureGraph,
        accel: torch.Tensor,
        dt: float,
        apply_projection: bool = True,
        d_ln_my: torch.Tensor | None = None,
        d_ln_ei: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, Nt = accel.shape
        N = graph.n_stories
        device, dtype = accel.device, accel.dtype

        scale_my = None if d_ln_my is None else torch.exp(d_ln_my)
        scale_ei = None if d_ln_ei is None else torch.exp(d_ln_ei)

        B_mem_t = torch.as_tensor(graph.B_mem, device=device, dtype=dtype)
        k_bend_base = torch.as_tensor(graph.k_bend_mem, device=device, dtype=dtype)
        K_L_base = torch.as_tensor(graph.K_L, device=device, dtype=dtype)
        C_L_base = torch.as_tensor(graph.C_L, device=device, dtype=dtype)
        K_G_t = torch.as_tensor(graph.K_G if self.cfg.include_pdelta else np.zeros_like(graph.K_G), device=device, dtype=dtype)

        if scale_ei is not None:
            delta_K_L = torch.einsum("mir,mij,mjs,m->rs", B_mem_t, k_bend_base, B_mem_t, scale_ei - 1.0)
            K_L_eff = K_L_base + delta_K_L
            C_L_eff = C_L_base + float(graph.beta_R) * delta_K_L
        else:
            K_L_eff = None
            C_L_eff = None

        # 1. Characteristic nondimensionalization & Buckingham pi groups (Eqs. 4-7)
        a_np = accel.detach().cpu().numpy()
        node_feats = []
        for b in range(B):
            pi1, pi2, pi3 = graph.similarity_groups(a_np[b], dt)
            node_feats.append(graph.node_features_with_pi(pi1, pi2, pi3))
        node_feat_t = torch.as_tensor(np.stack(node_feats, axis=0), device=device, dtype=dtype)  # (B, N, 8)
        edge_base_t = torch.as_tensor(graph.edge_features_base, device=device, dtype=dtype)
        if scale_ei is not None or scale_my is not None:
            cols = [
                edge_base_t[:, 0] * (1.0 if scale_ei is None else scale_ei),
                edge_base_t[:, 1],
                edge_base_t[:, 2] * (1.0 if scale_my is None else scale_my),
                edge_base_t[:, 3],
                edge_base_t[:, 4],
                edge_base_t[:, 5],
            ]
            edge_base_t = torch.stack(cols, dim=-1)
        edge_feat_t = edge_base_t[None, :, :].expand(B, -1, -1)
        mem_nodes_t = torch.as_tensor(graph.mem_story_nodes, device=device, dtype=torch.long)
        edge_index_t = torch.as_tensor(graph.edge_index, device=device, dtype=torch.long)

        # 2. Graph encoder (Eq. 8)
        h_v, h_e = self.graph_encoder(node_feat_t, edge_feat_t, mem_nodes_t)  # (B, N, D), (B, E, D)

        # 3. Exact linear modal response u_lin(t) (§2.2)
        u_lin = self.linear_modal_response(
            graph, accel, dt,
            K_L_override=K_L_eff,
            C_L_override=C_L_eff,
            K_G_override=K_G_t if K_L_eff is not None else None,
        )
        a_tilde = accel * ((graph.T1_s ** 2) / max(graph.u_y_m, 1e-6))        # (B, Nt)
        f_scale = graph.force_scale()

        # 4. Picard sweeps resolving u <-> z coupling (§2.2)
        u_cur = u_lin
        hyst_out: dict[str, torch.Tensor] = {}
        w_prev = torch.zeros_like(u_lin)
        picard_rel_diff = torch.tensor(0.0, device=device, dtype=dtype)

        for sweep in range(max(1, self.cfg.n_picard)):
            hyst_out = self.member_hyst.integrate_members(
                u_cur, graph, h_e, dt,
                z_decimation=self.cfg.z_decimation,
                n_substeps=self.cfg.n_substeps,
                scale_my=scale_my,
                scale_ei=scale_ei,
                K_L_override=K_L_eff,
            )
            z_mag = (
                torch.sum(torch.abs(hyst_out["kappa_p"]), dim=(2, 3))
                + torch.sum(torch.abs(hyst_out["beta"]), dim=(2, 3))
            ) / max(float(np.sum(graph.theta_y_mem)), 1e-6)
            gate_t = torch.tanh(z_mag / max(self.cfg.z_gate_ref, 1e-4))

            r_in_tilde = (hyst_out["f_inel"] - torch.matmul(u_cur, K_G_t.T)) / f_scale
            u_lin_tilde = u_lin / max(graph.u_y_m, 1e-6)

            h_v_exp = h_v[:, :, None, :].expand(B, N, Nt, -1)
            a_exp = a_tilde[:, None, :, None].expand(B, N, Nt, 1)
            r_exp = r_in_tilde.transpose(1, 2).unsqueeze(-1)
            ul_exp = u_lin_tilde.transpose(1, 2).unsqueeze(-1)
            v_field = self.in_lift(torch.cat([h_v_exp, a_exp, r_exp, ul_exp], dim=-1))

            for op_layer in self.op_layers:
                v_field = op_layer(v_field, graph, dt, edge_index_t)

            w_tilde = self.out_proj(v_field).squeeze(-1).transpose(1, 2)
            w_cur = (w_tilde * gate_t[:, :, None]) * graph.u_y_m
            if sweep > 0:
                picard_rel_diff = torch.linalg.norm(w_cur - w_prev) / torch.linalg.norm(w_cur).clamp_min(1e-8)
            w_prev = w_cur
            u_cur = u_lin + w_cur

        # Raw member state consistent with u_raw (for pre-projection online indicator eta!)
        hyst_final = self.member_hyst.integrate_members(
            u_cur, graph, h_e, dt,
            z_decimation=self.cfg.z_decimation,
            n_substeps=self.cfg.n_substeps,
            scale_my=scale_my,
            scale_ei=scale_ei,
            K_L_override=K_L_eff,
        )
        u_raw = u_cur

        # 5. Raw (pre-projection) EOM residual & energy gap for online error indicator (Eqs. 19, 24)
        m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)
        C_t = C_L_base if C_L_eff is None else C_L_eff
        v_raw, a_raw = self.spectral_derivatives(u_raw, dt)
        inertial_f = m_diag[None, None, :] * accel[:, :, None]  # (B, Nt, N)
        eom_res_raw = (
            m_diag[None, None, :] * a_raw
            + torch.matmul(v_raw, C_t.T)
            + hyst_final["f_s"]
            - torch.matmul(u_raw, K_G_t.T)
            + inertial_f
        )
        r_norm_raw = torch.linalg.norm(eom_res_raw.reshape(B, -1), dim=-1) / torch.linalg.norm(
            inertial_f.reshape(B, -1), dim=-1
        ).clamp_min(1e-8)

        eb_raw = compute_energy_balance(
            u_raw, accel, hyst_final["f_s"], hyst_final["E_S"], hyst_final["E_H"],
            graph, dt, include_pdelta=self.cfg.include_pdelta,
        )
        max_ei_raw = torch.max(torch.abs(eb_raw["E_I"]), dim=1).values.clamp_min(1e-8)
        g_norm_raw = torch.max(torch.abs(eb_raw["gap"]), dim=1).values / max_ei_raw

        # 6. Stepwise differentiable energy-balance projection (Eq. 22, Prop. 3) + F5 post-projection plastic state!
        if apply_projection:
            proj = energy_balance_projection(
                u_raw, accel, hyst_final["f_s"], hyst_final["E_S"], hyst_final["E_H"],
                graph, dt,
                include_pdelta=self.cfg.include_pdelta,
                idr_collapse_cap=self.cfg.idr_collapse_cap,
                K_L_override=K_L_eff,
                C_L_override=C_L_eff,
            )
            u_star = proj["u_star"]
            hyst_post = self.member_hyst.integrate_members(
                u_star, graph, h_e, dt,
                z_decimation=self.cfg.z_decimation,
                n_substeps=self.cfg.n_substeps,
                scale_my=scale_my,
                scale_ei=scale_ei,
                K_L_override=K_L_eff,
            )
        else:
            proj = {
                "u_star": u_raw,
                "gap_plus": eb_raw["gap"],
                "E_I": eb_raw["E_I"],
                "E_K": eb_raw["E_K"],
                "E_D": eb_raw["E_D"],
                "E_S": eb_raw["E_S"],
                "E_H": eb_raw["E_H"],
                "E_G": eb_raw["E_G"],
                "egr_post": g_norm_raw,
                "max_rho": torch.zeros(B, device=device, dtype=dtype),
                "max_eps0_rel": g_norm_raw,
            }
            u_star = u_raw
            hyst_post = hyst_final

        # 7. Structural EDPs & exact post-projection equilibrium residual drift f_s(u_res, z_end(u*)) = 0 (§2.4, F5 fix!)
        h_t = torch.as_tensor(graph.story_heights_arr, device=device, dtype=dtype)
        drifts = torch.empty_like(u_star)
        drifts[:, :, 0] = u_star[:, :, 0]
        if N > 1:
            drifts[:, :, 1:] = u_star[:, :, 1:] - u_star[:, :, :-1]
        story_idr_hist = torch.abs(drifts) / h_t[None, None, :]
        story_idr = torch.max(story_idr_hist, dim=1).values             # (B, N)
        max_idr = torch.max(story_idr, dim=1).values                    # (B,)
        mu_d = torch.max(torch.abs(u_star[:, :, -1]), dim=1).values / max(graph.u_y_m, 1e-6)
        collapsed = max_idr >= self.cfg.idr_collapse_cap

        # Exact equilibrium residual drift from POST-projection final plastic rotation kappa_p(u*)_end (F5 fix!)
        k_bend_t = k_bend_base if scale_ei is None else (k_bend_base * scale_ei[:, None, None])
        K_L_t = K_L_base if K_L_eff is None else K_L_eff
        kp_end = hyst_post["kappa_p"][:, -1]                            # (B, E, 2)
        rhs_res = torch.einsum("eir,eij,bej->br", B_mem_t, k_bend_t, kp_end)
        K_res = K_L_t - K_G_t + 1e-6 * torch.eye(N, device=device, dtype=dtype)
        u_res = torch.linalg.solve(K_res, rhs_res.T).T                  # (B, N)
        d_res = torch.empty_like(u_res)
        d_res[:, 0] = u_res[:, 0]
        if N > 1:
            d_res[:, 1:] = u_res[:, 1:] - u_res[:, :-1]
        residual_idr = torch.where(
            collapsed,
            torch.full_like(max_idr, self.cfg.idr_collapse_cap),
            torch.max(torch.abs(d_res) / h_t[None, :], dim=1).values,
        )

        # Total floor acceleration & base shear from projected response
        v_star, a_star = self.spectral_derivatives(u_star, dt)
        acc_tot = a_star + accel[:, :, None]
        pfa_g = torch.max(torch.abs(acc_tot), dim=2).values.max(dim=1).values / G_ACCEL
        vb = torch.abs(torch.sum(m_diag[None, None, :] * acc_tot, dim=2))
        base_shear_ratio = torch.max(vb, dim=1).values / max(graph.m_tot_kg * G_ACCEL, 1e-6)

        # Ground-truth-free online error indicator eta (Eq. 24 — detached from backbone!)
        d_m_val = self.error_monitor.mahalanobis_normalized(graph)
        r_np = r_norm_raw.detach().cpu().numpy()
        g_np = g_norm_raw.detach().cpu().numpy()
        dm_np = np.full(B, d_m_val, dtype=np.float64)
        eta_np = self.error_monitor.compute_indicator(r_np, g_np, dm_np)
        q_bound_np = self.error_monitor.predict_quantile_bound(eta_np)
        q_loss_bound_np = self.error_monitor.predict_loss_error_bound(eta_np)
        fallback_np = self.error_monitor.should_fallback(eta_np, dm_np)
        min_diss_both = torch.minimum(hyst_final["min_dissipation"], hyst_post["min_dissipation"])

        return {
            "u_raw": u_raw,
            "u_star": u_star,
            "u_lin": u_lin,
            "acc_tot": acc_tot,
            "eom_res_raw": eom_res_raw,
            "inertial_f": inertial_f,
            "r_norm_raw": r_norm_raw,
            "g_norm_raw": g_norm_raw,
            "d_m": torch.as_tensor(dm_np, device=device, dtype=dtype),
            "eta": torch.as_tensor(eta_np, device=device, dtype=dtype),
            "q_bound": torch.as_tensor(q_bound_np, device=device, dtype=dtype),
            "q_loss_bound": torch.as_tensor(q_loss_bound_np, device=device, dtype=dtype),
            "fallback": torch.as_tensor(fallback_np, device=device, dtype=torch.bool),
            "E_I": proj["E_I"],
            "E_K": proj["E_K"],
            "E_D": proj["E_D"],
            "E_S": proj["E_S"],
            "E_H": hyst_post["E_H"],
            "E_G": proj["E_G"],
            "gap_raw": eb_raw["gap"],
            "gap_plus": proj["gap_plus"],
            "egr_raw": g_norm_raw,
            "egr_post": proj["egr_post"],
            "max_rho": proj["max_rho"],
            "max_eps0_rel": proj["max_eps0_rel"],
            "min_dissipation": min_diss_both,
            "y0": hyst_post["y0"],
            "picard_rel_diff": picard_rel_diff,
            "story_idr": story_idr,
            "max_idr": max_idr,
            "mu_d": mu_d,
            "collapsed": collapsed,
            "residual_idr": residual_idr,
            "peak_floor_accel_g": pfa_g,
            "base_shear_ratio": base_shear_ratio,
            "hysteretic_energy_ratio": hyst_post["E_H"][:, -1] / graph.energy_scale(),
        }

    def compute_loss(
        self,
        out: dict[str, torch.Tensor],
        u_target: torch.Tensor,
        graph: FrameStructureGraph,
        dt: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Composite training objective L = L_data + l1*L_com + l2*L_spec (Eq. 26).

        Note: L_eta is calibrated strictly post-hoc / detached on C_cal so the backbone can
        never lower L_eta by inflating its own residuals (Eq. 26, §3.2).
        """
        c = self.cfg
        u_pred = out["u_star"]
        u_scale = max(graph.u_y_m, 1e-5)

        # 1. Normalized time-history supervision L_data (relative L2 + L1 peak preservation)
        diff = (u_pred - u_target) / u_scale
        ref_n = torch.linalg.norm((u_target / u_scale).reshape(u_target.shape[0], -1), dim=-1).clamp_min(1e-4)
        pred_err_n = torch.linalg.norm(diff.reshape(u_target.shape[0], -1), dim=-1)
        l_data = torch.mean(pred_err_n / ref_n) + 0.15 * torch.mean(torch.abs(diff))

        # 2. Soft equation-of-motion residual L_com (Eq. 19, sampled uniformly along T)
        res_sq = torch.sum(out["eom_res_raw"] ** 2, dim=-1)               # (B, Nt)
        in_sq_max = torch.max(torch.sum(out["inertial_f"] ** 2, dim=-1), dim=-1).values.clamp_min(1e-6)
        l_com = torch.mean(torch.mean(res_sq, dim=-1) / in_sq_max)

        # 3. Bandwise spectral loss L_spec on 1/3-octave bands 0.5-25 Hz with linear weights 1 -> 3 (Eq. 26)
        Nt = u_target.shape[1]
        n_fft = 1 << int(math.ceil(math.log2(max(Nt * 2, 64))))
        freqs = torch.fft.rfftfreq(n_fft, d=dt, device=u_target.device, dtype=u_target.dtype)
        spec_p = torch.abs(torch.fft.rfft(u_pred / u_scale, n=n_fft, dim=1, norm="ortho"))
        spec_t = torch.abs(torch.fft.rfft(u_target / u_scale, n=n_fft, dim=1, norm="ortho"))

        # 1/3-octave band center frequencies between 0.5 Hz and min(25 Hz, Nyquist)
        f_nyq = min(25.0, 0.5 / dt - 1e-3)
        n_oct = max(2, int(round(3.0 * math.log2(max(f_nyq / 0.5, 1.5)))))
        f_centers = np.geomspace(0.5, f_nyq, n_oct)
        w_bands = np.linspace(1.0, 3.0, n_oct)
        l_spec = u_pred.new_zeros(())
        n_valid_b = 0
        for fc, wb in zip(f_centers, w_bands):
            lo, hi = fc / (2.0 ** (1.0 / 6.0)), fc * (2.0 ** (1.0 / 6.0))
            mask_b = (freqs >= lo) & (freqs <= hi)
            if bool(mask_b.any()):
                l_spec = l_spec + float(wb) * torch.mean(torch.abs(spec_p[:, mask_b, :] - spec_t[:, mask_b, :]))
                n_valid_b += 1
        l_spec = l_spec / max(n_valid_b, 1)

        total = l_data + c.lambda_com * l_com + c.lambda_spec * l_spec
        return total, {
            "loss": float(total.detach()),
            "l_data": float(l_data.detach()),
            "l_com": float(l_com.detach()),
            "l_spec": float(l_spec.detach()),
            "rrmse": float(torch.mean(pred_err_n / ref_n).detach()),
            "min_dissipation": float(out["min_dissipation"].detach()),
            "egr_post": float(out["egr_post"].mean().detach()),
        }


# =============================================================================
# 7. Accuracy Metrics (Eqs. 27-28) & Synthetic Ground-Motion / Training Helpers
# =============================================================================

def seisgno_metrics(
    u_true: np.ndarray,
    u_pred: np.ndarray,
    dt: float,
    story_heights: np.ndarray,
    gap: np.ndarray | None = None,
    e_i: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute SeisGNO evaluation metrics: RRMSE, PDE, IDRE, LSE (1-5 Hz), EGR (Eqs. 27-28)."""
    ut = np.asarray(u_true, dtype=np.float64)
    up = np.asarray(u_pred, dtype=np.float64)
    if ut.ndim == 2:
        ut = ut[None, :, :]
        up = up[None, :, :]
    B, Nt, N = ut.shape

    rrmse_list, pde_list, idre_list, lse_list = [], [], [], []
    h = np.asarray(story_heights, dtype=np.float64)

    n_fft = 1 << int(math.ceil(math.log2(max(Nt * 2, 64))))
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    f_centers = np.geomspace(1.0, 5.0, 8)

    for b in range(B):
        num = np.sqrt(np.sum((ut[b] - up[b]) ** 2))
        den = max(np.sqrt(np.sum(ut[b] ** 2)), 1e-12)
        rrmse_list.append(num / den)

        pt = max(float(np.max(np.abs(ut[b]))), 1e-12)
        pp = float(np.max(np.abs(up[b])))
        pde_list.append(abs(pp - pt) / pt)

        dt_s = np.empty_like(ut[b])
        dp_s = np.empty_like(up[b])
        dt_s[:, 0] = ut[b, :, 0]
        dp_s[:, 0] = up[b, :, 0]
        if N > 1:
            dt_s[:, 1:] = ut[b, :, 1:] - ut[b, :, :-1]
            dp_s[:, 1:] = up[b, :, 1:] - up[b, :, :-1]
        it = max(float(np.max(np.abs(dt_s) / h[None, :])), 1e-12)
        ip = float(np.max(np.abs(dp_s) / h[None, :]))
        idre_list.append(abs(ip - it) / it)

        sp_t = np.abs(np.fft.rfft(ut[b, :, -1], n=n_fft))
        sp_p = np.abs(np.fft.rfft(up[b, :, -1], n=n_fft))
        band_errs = []
        for fc in f_centers:
            m = (freqs >= fc / (2 ** (1 / 6))) & (freqs <= fc * (2 ** (1 / 6)))
            if np.any(m):
                nt_b = max(float(np.linalg.norm(sp_t[m])), 1e-12)
                np_b = max(float(np.linalg.norm(sp_p[m])), 1e-12)
                band_errs.append(abs(20.0 * math.log10(np_b / nt_b)))
        lse_list.append(float(np.mean(band_errs)) if band_errs else 0.0)

    out = {
        "rrmse_pct": float(100.0 * np.mean(rrmse_list)),
        "pde_pct": float(100.0 * np.mean(pde_list)),
        "idre_pct": float(100.0 * np.mean(idre_list)),
        "lse_1_5hz_db": float(np.mean(lse_list)),
    }
    if gap is not None and e_i is not None:
        g_a = np.atleast_2d(np.asarray(gap, dtype=np.float64))
        ei_a = np.atleast_2d(np.asarray(e_i, dtype=np.float64))
        egr_s = np.max(np.abs(g_a), axis=1) / np.maximum(np.max(np.abs(ei_a), axis=1), 1e-12)
        out["egr_median_pct"] = float(100.0 * np.median(egr_s))
    return out


def generate_synthetic_ground_motions(
    n_records: int,
    duration_s: float = 10.0,
    dt: float = 0.02,
    pga_range_g: tuple[float, float] = (0.08, 0.85),
    pulse_fraction: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """Generate diverse broadband + near-fault pulse-like accelerograms (m/s^2) for SeisGNO training/testing."""
    rng = np.random.default_rng(seed)
    nt = int(round(duration_s / dt))
    t = np.arange(nt, dtype=np.float64) * dt
    freqs = np.geomspace(0.25, 16.0, 28)
    out = np.zeros((n_records, nt), dtype=np.float64)

    for i in range(n_records):
        # Corner frequency / site dominant period variation
        f_dom = float(np.exp(rng.uniform(math.log(0.6), math.log(4.5))))
        t_peak = float(rng.uniform(1.2, 3.2))
        decay = float(rng.uniform(0.35, 0.85))
        env = ((t / max(t_peak, 0.2)) ** 1.6) * np.exp(-decay * np.maximum(t - 0.3, 0.0))
        env /= max(float(env.max()), 1e-8)

        # Kanai-Tajimi-like spectral weighting
        spec_w = 1.0 / np.sqrt((1.0 - (freqs / f_dom) ** 2) ** 2 + (0.65 * freqs / f_dom) ** 2)
        phases = rng.uniform(0.0, 2.0 * math.pi, size=len(freqs))
        sig = np.sum((spec_w[:, None] * np.cos(2.0 * math.pi * freqs[:, None] * t[None, :] + phases[:, None])), axis=0) * env

        # Inject near-fault velocity pulse on pulse_fraction of records (Mavroeidis-Papageorgiou Gabor wavelet)
        if rng.random() < pulse_fraction:
            tp = float(rng.uniform(0.6, 2.4))
            t0_p = float(rng.uniform(1.5, 4.0))
            gamma_p = 2.0
            nu_p = float(rng.uniform(0.0, math.pi))
            w_p = 2.0 * math.pi / tp
            arg = (t - t0_p) / (gamma_p * tp)
            bell = np.where(np.abs(arg) <= 0.5, 0.5 * (1.0 + np.cos(2.0 * math.pi * arg)), 0.0)
            pulse = bell * np.cos(w_p * (t - t0_p) + nu_p)
            sig = sig / max(float(np.max(np.abs(sig))), 1e-8) + 0.85 * pulse

        pga_target = float(np.exp(rng.uniform(math.log(pga_range_g[0]), math.log(pga_range_g[1])))) * G_ACCEL
        sig = sig / max(float(np.max(np.abs(sig))), 1e-8) * pga_target
        # Zero-mean baseline correction
        sig = sig - np.mean(sig)
        out[i] = sig
    return out


def train_and_calibrate_seisgno(
    model: SeisGNO,
    train_graphs: list[FrameStructureGraph],
    cal_graphs: list[FrameStructureGraph],
    train_records: np.ndarray,
    cal_records: np.ndarray,
    dt: float = 0.02,
    epochs: int = 18,
    lr: float = 2.5e-3,
    seed: int = 0,
    device: torch.device | str | None = None,
    records_per_graph: int = 4,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Train SeisGNO on ``train_graphs`` and conformal-calibrate ``Q_hat_{1-alpha}(eta)`` on disjoint ``cal_graphs``."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device if device is None else torch.device(device)
    model.to(dev)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    # Precompute NLTHA reference responses for train & cal sets
    n_tr_rec = max(1, min(int(records_per_graph), len(train_records)))
    n_cal_rec = max(1, min(int(records_per_graph), len(cal_records)))
    train_targets: list[tuple[FrameStructureGraph, torch.Tensor, torch.Tensor]] = []
    for g_idx, g in enumerate(train_graphs):
        rec_idx = rng.choice(len(train_records), size=n_tr_rec, replace=False)
        ag_sub = train_records[rec_idx]
        ref = frame_nltha_reference(g, ag_sub, dt, include_pdelta=model.cfg.include_pdelta)
        train_targets.append(
            (
                g,
                torch.tensor(ag_sub, dtype=torch.float32, device=dev),
                torch.tensor(ref["u"], dtype=torch.float32, device=dev),
            )
        )

    cal_targets: list[tuple[int, FrameStructureGraph, torch.Tensor, torch.Tensor, dict[str, np.ndarray]]] = []
    for g_cal_idx, g in enumerate(cal_graphs):
        rec_idx = rng.choice(len(cal_records), size=n_cal_rec, replace=False)
        ag_sub = cal_records[rec_idx]
        ref = frame_nltha_reference(g, ag_sub, dt, include_pdelta=model.cfg.include_pdelta)
        cal_targets.append(
            (
                g_cal_idx,
                g,
                torch.tensor(ag_sub, dtype=torch.float32, device=dev),
                torch.tensor(ref["u"], dtype=torch.float32, device=dev),
                ref,
            )
        )

    # Fit training modal descriptor distribution for Mahalanobis d_M
    model.error_monitor.fit_modal_distribution(train_graphs)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=2e-4)

    history: list[dict[str, float]] = []
    model.train()
    for ep in range(epochs):
        ep_losses, ep_rrmses, ep_mind = [], [], []
        order = rng.permutation(len(train_targets))
        for idx in order:
            g, ag_t, u_tgt = train_targets[int(idx)]
            opt.zero_grad()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(g, ag_t, dt, apply_projection=False)
                loss, stats = model.compute_loss(out, u_tgt, g, dt)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ep_losses.append(stats["loss"])
            ep_rrmses.append(stats["rrmse"])
            ep_mind.append(stats["min_dissipation"])
        sched.step()
        history.append({
            "epoch": ep + 1,
            "loss": float(np.mean(ep_losses)),
            "rrmse": float(np.mean(ep_rrmses)),
            "min_dissipation": float(np.min(ep_mind)),
        })

    # Calibrate online error indicator & graph-split conformal bounds (RRMSE + additive loss space, F10 fix!)
    def _proxy_loss_from_edps(mu_v: np.ndarray, res_v: np.ndarray, pfa_v: np.ndarray, coll_v: np.ndarray, g_obj: FrameStructureGraph) -> np.ndarray:
        idr_cap = max(float(model.cfg.idr_collapse_cap), 0.04)
        mu_coll_g = max(2.5, idr_cap * float(np.mean(g_obj.story_heights_arr)) * g_obj.n_stories / max(g_obj.u_y_m, 1e-4))
        d_scale = max(1.0, (mu_coll_g / 12.0) ** 0.55)
        y_d = np.where(coll_v, 1.0, np.minimum(0.88, 0.055 * np.maximum(mu_v / d_scale - 0.85, 0.0) ** 1.45))
        r_p = np.where(res_v > 0.012, np.minimum(0.45, 18.0 * (res_v - 0.012)), 0.0)
        y_s = np.where(coll_v, 1.0, np.minimum(0.95, y_d + r_p))
        y_n = np.minimum(1.0, 0.18 * (np.maximum(pfa_v, 0.0) / 0.65) ** 1.6)
        return np.clip(0.72 * y_s + 0.28 * np.where(coll_v, 1.0, y_n), 0.0, 1.0)

    model.eval()
    r_cal, g_cal, dm_cal, err_cal, loss_err_cal, gid_cal = [], [], [], [], [], []
    with torch.no_grad():
        for g_cal_idx, g, ag_t, u_tgt, ref in cal_targets:
            out = model(g, ag_t, dt, apply_projection=True)
            u_p = out["u_star"].detach().cpu().numpy()
            u_t = u_tgt.detach().cpu().numpy()
            y_ref = _proxy_loss_from_edps(ref["mu_d"], ref["residual_idr"], ref["peak_floor_accel_g"], ref["collapsed"], g)
            y_prd = _proxy_loss_from_edps(
                out["mu_d"].detach().cpu().numpy(),
                out["residual_idr"].detach().cpu().numpy(),
                out["peak_floor_accel_g"].detach().cpu().numpy(),
                out["collapsed"].detach().cpu().numpy(),
                g,
            )
            for b in range(u_p.shape[0]):
                err_b = float(np.linalg.norm(u_p[b] - u_t[b]) / max(np.linalg.norm(u_t[b]), 1e-8))
                r_cal.append(float(out["r_norm_raw"][b]))
                g_cal.append(float(out["g_norm_raw"][b]))
                dm_cal.append(float(out["d_m"][b]))
                err_cal.append(err_b)
                loss_err_cal.append(float(abs(y_ref[b] - y_prd[b])))
                gid_cal.append(int(g_cal_idx))

    cal_stats = model.error_monitor.calibrate(
        np.asarray(r_cal),
        np.asarray(g_cal),
        np.asarray(dm_cal),
        np.asarray(err_cal),
        refit_gamma=True,
        seed=seed,
        graph_ids=np.asarray(gid_cal),
        true_loss_err_cal=np.asarray(loss_err_cal),
    )
    return {
        "history": history,
        "cal_stats": cal_stats,
        "cal_r_norm": np.asarray(r_cal),
        "cal_g_norm": np.asarray(g_cal),
        "cal_d_m": np.asarray(dm_cal),
        "cal_true_err": np.asarray(err_cal),
        "cal_true_loss_err": np.asarray(loss_err_cal),
        "cal_graph_ids": np.asarray(gid_cal),
    }
