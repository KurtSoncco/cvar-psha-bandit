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
    return build_rc_frame_graph(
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
) -> dict[str, np.ndarray]:
    """O(|E|) analytic retrofit ranking via Danskin's theorem + eigenvalue & envelope sensitivities (§3.3c).

    Ranks each member's marginal reduction in elastic/yield demand per unit stiffness (EI) or
    strength (M_y) increase without O(2^|E|) combinatorial MPC rollouts.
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

    # Danskin's theorem on lambda_y = min_m (M_y,m / |s_m(u1)|):
    # smooth softmax weights approximate exact subgradient on near-tied binding members
    margin_gap = ratios - ratios[binding_idx]
    danskin_w = np.exp(-margin_gap / max(0.05 * ratios[binding_idx], 1e-6))
    danskin_w /= danskin_w.sum()
    d_ln_lambda_y_dlnMy = danskin_w

    # Envelope theorem on CVaR_alpha: dCVaR/dtheta = E[dY/dtheta | Y > VaR_alpha]
    # Elastic/peak proxy score combining stiffness participation and Danskin yield sensitivity
    pga_vals = np.max(np.abs(accel_batch), axis=1) / G_ACCEL
    var_pga = float(np.quantile(pga_vals, alpha_cvar))
    tail_pga = float(np.mean(pga_vals[pga_vals >= var_pga])) if np.any(pga_vals >= var_pga) else float(np.mean(pga_vals))
    sensitivity_my = tail_pga * d_ln_lambda_y_dlnMy / max(graph.eta_eff, 1e-4)
    sensitivity_ei = tail_pga * (d_w1sq_dlnEI / max(graph.omega1 ** 2, 1e-6))
    return {
        "binding_member_idx": np.array([binding_idx]),
        "d_w1sq_dlnEI": d_w1sq_dlnEI,
        "d_ln_lambda_y_dlnMy": d_ln_lambda_y_dlnMy,
        "cvar_sensitivity_my": sensitivity_my,
        "cvar_sensitivity_ei": sensitivity_ei,
    }


# =============================================================================
# 2. Fast Multi-Story Nonlinear Frame Reference Solver (2-20 Stories)
# =============================================================================

# Joint rotational inertia used to regularise the joint-rotation DOFs: J_j = m_j * r^2 with r = 0.10 m and
# m_j the lumped joint mass.  A massless joint whose connected hinges all soften has a negative static rotational
# stiffness, so the static joint problem becomes ill-posed near collapse; a small rotational inertia keeps the
# dynamic problem well posed (same choice as the OpenSees twin used to verify this solver: changes the elastic
# periods by < 0.03 %; see CHANGES_frame.md).
_JOINT_GYRATION_M = 0.10


def _frame_full_incidence(graph: FrameStructureGraph) -> np.ndarray:
    """Full incidence A (|E|, 2, N + n_c): [u_floor; theta_joint] -> member end chord rotations kappa.

    Same kinematics as the assembly in ``build_rc_frame_graph`` (rigid diaphragm, axially rigid members,
    joint DOF order ``N + (story-1) * (n_bays+1) + col``), but *without* the elastic condensation T_cr.
    """
    ns = int(graph.n_stories)
    ncl = int(graph.n_bays) + 1
    n_dof = ns + ns * ncl
    A = np.zeros((len(graph.members), 2, n_dof), dtype=np.float64)
    for m_idx, mem in enumerate(graph.members):
        L = mem.length_m
        s_i, s_j = int(graph.node_story[mem.node_i]), int(graph.node_story[mem.node_j])
        c_i, c_j = mem.node_i % ncl, mem.node_j % ncl
        if mem.member_type == 0:
            if s_i > 0:
                A[m_idx, 0, ns + (s_i - 1) * ncl + c_i] = 1.0
                A[m_idx, 0, s_i - 1] += 1.0 / L
                A[m_idx, 1, s_i - 1] += 1.0 / L
            A[m_idx, 1, ns + (s_j - 1) * ncl + c_j] = 1.0
            A[m_idx, 0, s_j - 1] -= 1.0 / L
            A[m_idx, 1, s_j - 1] -= 1.0 / L
        else:
            A[m_idx, 0, ns + (s_i - 1) * ncl + c_i] = 1.0
            A[m_idx, 1, ns + (s_j - 1) * ncl + c_j] = 1.0
    return A


class _HingedFrame:
    """Planar frame with concentrated plastic hinges at all member ends, in series with the elastic member.

    DOFs x = [u (N floor translations); theta (n_c joint rotations)].  Member end chord rotations
    kappa = A_m x.  Member end moments s = K_e (kappa - theta_p), hinge yield functions
    |s_i - H theta_p,i| <= M_y (linear kinematic hardening/softening), closest-point return mapping with
    exact active-set enumeration (both ends coupled through K_e) and the consistent tangent
    D = K_e - K_e[:, J] (K_e[J, J] + H I)^-1 K_e[J, :]  (Simo & Hughes 1998, multi-surface return map; not in
    the library).

    * ``hinge_stiffness_factor=None``: rigid-plastic hinges (K_e = the repo's EI/L [[4,2],[2,4]], so the elastic
      model is exactly the repo's K_L).  H = a/(1-a) 6EI/L gives the member post-yield ratio a in double
      curvature (both ends yielding: dM/dc = 6EI/L * H/(6EI/L + H) = a 6EI/L).
    * ``hinge_stiffness_factor=n``: elastic hinge springs K_s = n 6EI_mod/L with EI_mod = EI (n+1)/n and
      spring post-yield ratio a_s = a / (1 + n (1-a)) (Ibarra & Krawinkler 2005 stiffness split,
      Literature_MD/Structural Engineering/Performance Based Earthquake Engineering/2005 - Ibarra - Global
      Collapse of Frame Structures Under Seismic Excitations.md#L1463; used only to compare like for like with
      the OpenSees twin).  Series spring-member-spring: K_e = (k_mod^-1 + I/K_s)^-1, H = a_s K_s / (1 - a_s).
    """

    def __init__(
        self,
        graph: FrameStructureGraph,
        include_pdelta: bool = True,
        hinge_stiffness_factor: float | None = None,
        joint_gyration_m: float = _JOINT_GYRATION_M,
        backbone: str = "bilinear",
        modimk_theta_p: float = 0.025,
        modimk_theta_pc: float = 0.15,
        modimk_mc_my: float = 1.13,
        modimk_res_ratio: float = 0.10,
    ) -> None:
        N = int(graph.n_stories)
        A = _frame_full_incidence(graph)
        n_mem, _, n = A.shape
        k = np.asarray(graph.k_bend_mem, dtype=np.float64)
        # The full incidence must reproduce the graph's own condensed stiffness (guards against graphs whose
        # story order was permuted after assembly, e.g. ``permute_nodes``).
        K_full = np.einsum("min,mij,mjp->np", A, k, A)
        K_cond = K_full[:N, :N] - K_full[:N, N:] @ np.linalg.solve(K_full[N:, N:], K_full[N:, :N])
        K_ref = graph.K_L - graph.K_axial_L
        if not np.allclose(K_cond, K_ref, rtol=1e-7, atol=1e-9 * float(np.abs(K_ref).max())):
            raise ValueError("frame_nltha_reference: graph member incidence does not reproduce K_L "
                             "(permuted or inconsistent graph)")
        a = np.minimum(np.asarray(graph.alpha_mem, dtype=np.float64), 1.0 - 1e-9)
        k6 = k[:, 0, 0] + k[:, 0, 1]                       # 6 EI / L (double-curvature member stiffness)
        self.backbone = str(backbone).lower()
        self.modimk_theta_p = float(max(modimk_theta_p, 1e-4))
        self.modimk_theta_pc = float(max(modimk_theta_pc, 1e-4))
        self.modimk_mc_my = float(max(modimk_mc_my, 1.0))
        self.modimk_res_ratio = float(np.clip(modimk_res_ratio, 0.02, 0.50))
        if self.backbone == "modimk":
            # Audit §2b / §6.3 / §6.6: Ibarra-Medina-Krawinkler hardening branch up to theta_p
            # (M_c = mc_my * M_y at plastic rotation theta_p), followed by post-capping softening.
            # Effective hardening modulus H_hard = (mc_my - 1) * M_y / theta_p.
            my_arr = np.asarray(graph.my_mem, dtype=np.float64)
            H_hard = (self.modimk_mc_my - 1.0) * my_arr / self.modimk_theta_p
            a_eff = H_hard / (k6 + H_hard)
        else:
            a_eff = a
        if hinge_stiffness_factor is None:
            Ke = k.copy()
            H = a_eff / (1.0 - a_eff) * k6
        else:
            nh = float(hinge_stiffness_factor)
            k_mod = k * (nh + 1.0) / nh
            Ks = nh * k6 * (nh + 1.0) / nh
            Ke = np.linalg.inv(np.linalg.inv(k_mod) + np.eye(2)[None] / Ks[:, None, None])
            a_s = a_eff / (1.0 + nh * (1.0 - a_eff))
            H = a_s * Ks / (1.0 - a_s)
        Ke = 0.5 * (Ke + np.transpose(Ke, (0, 2, 1)))
        self.N, self.n, self.n_mem = N, n, n_mem
        self.A = A
        self.A_flat = A.reshape(2 * n_mem, n)
        self.Ke, self.Ke_inv, self.H = Ke, np.linalg.inv(Ke), H
        self.My = np.asarray(graph.my_mem, dtype=np.float64)
        self.th_scale = self.My / k6                       # yield-rotation scale for tolerances
        self.k00, self.k01, self.k11 = Ke[:, 0, 0].copy(), Ke[:, 0, 1].copy(), Ke[:, 1, 1].copy()
        # Consistent tangent per active pattern P (0 none, 1 end 1, 2 end 2, 3 both):
        # D_P = Ke - Ke P (P Ke P + H P + (I - P))^-1 P Ke.
        eye = np.eye(2)
        Dp = np.zeros((4, n_mem, 2, 2))
        for p, act in enumerate(([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0])):
            P = np.diag(act)
            Q = P[None] @ Ke @ P[None] + H[:, None, None] * P[None] + (eye - P)[None]
            Dp[p] = Ke - Ke @ P[None] @ np.linalg.inv(Q) @ P[None] @ Ke
        self.Dp = Dp
        self.m_idx = np.arange(n_mem)
        self.G_outer = np.einsum("min,mjp->mijnp", A, A).reshape(4 * n_mem, n * n)
        self.K_G = np.asarray(graph.K_G, dtype=np.float64) if include_pdelta else np.zeros((N, N))
        self.K_lin = np.asarray(graph.K_axial_L, dtype=np.float64) - self.K_G   # linear part on floor DOFs
        self.K_lin_full = np.zeros((n, n))
        self.K_lin_full[:N, :N] = self.K_lin
        self.m_floor = np.diag(graph.M_L).astype(np.float64)
        j_rot = np.asarray(graph.node_masses_kg, dtype=np.float64) * float(joint_gyration_m) ** 2
        self.mass = np.concatenate([self.m_floor, j_rot])
        self.C = np.zeros((n, n))
        self.C[:N, :N] = graph.C_L
        self.h_story = np.asarray(graph.story_heights_arr, dtype=np.float64)
        # Joint-moment normaliser: largest M_y of the members framing into each joint.
        conn = np.abs(A[:, :, N:]).max(axis=1) > 0            # (n_mem, n_c)
        self.my_joint = np.max(np.where(conn, self.My[:, None], 0.0), axis=0)
        self.n_rm_fallback = 0                                # return-map updates without a KKT candidate

    # ------------------------------------------------------------------ constitutive state determination
    def _modimk_backstress_and_yield(self, thp_n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(beta_env, My_eff, H_step)`` for exact bilinear or ModIMK trilinear backbone.

        * ``backbone="bilinear"``: ``beta_env = H * thp_n``, ``My_eff = M_y``, ``H_step = H`` (identical
          to the OpenSees-verified linear kinematic hardening/softening return map).
        * ``backbone="modimk"``: Ibarra-Medina-Krawinkler monotonic envelope:
          - Hardening (``|thp| <= theta_p``): ``M_y -> M_c = mc_my * M_y`` with ``H_step = H_hard``.
          - Post-capping softening (``theta_p < |thp| < theta_p + theta_pc``): linear drop from ``M_c``
            to ``M_res = res_ratio * M_y`` with ``My_eff > 0`` everywhere (``H_step = 0``).
          - Residual plateau (``|thp| >= theta_p + theta_pc``): ``beta_env = 0``, ``My_eff = M_res``, ``H_step = 0``.
        """
        my_b = np.broadcast_to(self.My[None, :, None], thp_n.shape)
        h_b = np.broadcast_to(self.H[None, :, None], thp_n.shape)
        if self.backbone != "modimk":
            return h_b * thp_n, my_b, h_b
        abs_tp = np.abs(thp_n)
        mc = self.modimk_mc_my * my_b
        m_res = self.modimk_res_ratio * my_b
        excess = np.maximum(abs_tp - self.modimk_theta_p, 0.0)
        frac_soft = np.minimum(excess / self.modimk_theta_pc, 1.0)
        in_soft = abs_tp > self.modimk_theta_p
        beta_soft = np.sign(thp_n) * (mc - my_b) * (1.0 - frac_soft)
        my_soft = my_b * (1.0 - frac_soft) + m_res * frac_soft
        beta_env = np.where(in_soft, beta_soft, h_b * thp_n)
        my_eff = np.where(in_soft, my_soft, my_b)
        h_step = np.where(in_soft, 0.0, h_b)
        return beta_env, my_eff, h_step

    def return_map(self, kap: np.ndarray, thp_n: np.ndarray):
        """Exact return mapping for all member ends (b, m, 2).

        Trial xi = K_e (kappa - theta_p,n) - beta_env(theta_p,n).  Plastic increments on the active set J with
        signs sigma_J solve (K_e[J, J] + H_step I) dtheta_J = xi_J - sigma_J M_y_eff; the solution is the unique
        candidate with sigma_J dtheta_J >= 0 and |xi_i - (K_e dtheta)_i| <= M_y_eff on the elastic ends.
        Returns s, the pattern index (0 elastic, 1 end 1, 2 end 2, 3 both) for the consistent tangent,
        theta_p and the number of member updates with no consistent candidate (0 in exact arithmetic).
        """
        k00, k01, k11 = self.k00, self.k01, self.k11
        beta_env, My_eff, H_step = self._modimk_backstress_and_yield(thp_n)
        My0, My1 = My_eff[..., 0], My_eff[..., 1]
        H0, H1 = H_step[..., 0], H_step[..., 1]
        th0, th1 = thp_n[..., 0], thp_n[..., 1]
        d0, d1 = kap[..., 0] - th0, kap[..., 1] - th1
        xi0 = k00 * d0 + k01 * d1 - beta_env[..., 0]
        xi1 = k01 * d0 + k11 * d1 - beta_env[..., 1]
        tm0, tm1 = 1e-11 * My0, 1e-11 * My1
        elastic = (np.abs(xi0) <= My0 + tm0) & (np.abs(xi1) <= My1 + tm1)
        pat = np.zeros(xi0.shape, dtype=np.int64)
        n_bad = 0
        if not np.all(elastic):
            # Candidate enumeration only for the member updates whose trial state violates a yield function.
            ib, im = np.nonzero(~elastic)
            x0, x1 = xi0[ib, im], xi1[ib, im]
            c00, c01, c11 = k00[im], k01[im], k11[im]
            hh0, hh1 = H0[ib, im], H1[ib, im]
            my0, my1 = My0[ib, im], My1[ib, im]
            tmi0, tmi1, tti = 1e-11 * my0, 1e-11 * my1, 1e-11 * self.th_scale[im]
            z = np.zeros_like(x0)
            cand = []
            # end 1 only (its sign must be the trial sign), end 2 only
            g0 = (x0 - np.sign(x0) * my0) / (c00 + hh0)
            cand.append(((np.abs(x0) > my0) & (np.abs(x1 - c01 * g0) <= my1 + tmi1), g0, z, 1))
            g1 = (x1 - np.sign(x1) * my1) / (c11 + hh1)
            cand.append(((np.abs(x1) > my1) & (np.abs(x0 - c01 * g1) <= my0 + tmi0), z, g1, 2))
            # both ends, all sign pairs
            q00, q11 = c00 + hh0, c11 + hh1
            det = q00 * q11 - c01 * c01
            for s0 in (1.0, -1.0):
                for s1 in (1.0, -1.0):
                    r0, r1 = x0 - s0 * my0, x1 - s1 * my1
                    e0 = (q11 * r0 - c01 * r1) / det
                    e1 = (q00 * r1 - c01 * r0) / det
                    cand.append(((s0 * e0 >= -tti) & (s1 * e1 >= -tti), e0, e1, 3))
            found = np.zeros(x0.shape, dtype=bool)
            dt0, dt1 = z.copy(), z.copy()
            p_sub = np.zeros(x0.shape, dtype=np.int64)
            for cond, e0, e1, p in cand:
                take = cond & ~found
                dt0 = np.where(take, e0, dt0)
                dt1 = np.where(take, e1, dt1)
                p_sub = np.where(take, p, p_sub)
                found |= take
            n_bad = int(np.count_nonzero(~found))
            if n_bad:   # not reached in practice; radial return with the trial signs
                r0, r1 = x0 - np.sign(x0) * my0, x1 - np.sign(x1) * my1
                dt0 = np.where(found, dt0, (q11 * r0 - c01 * r1) / det)
                dt1 = np.where(found, dt1, (q00 * r1 - c01 * r0) / det)
                p_sub = np.where(found, p_sub, 3)
            th0, th1 = th0.copy(), th1.copy()
            th0[ib, im] += dt0
            th1[ib, im] += dt1
            d0, d1 = kap[..., 0] - th0, kap[..., 1] - th1
            pat[ib, im] = p_sub
        thp = np.stack([th0, th1], axis=-1)
        s = np.stack([k00 * d0 + k01 * d1, k01 * d0 + k11 * d1], axis=-1)
        return s, pat, thp, n_bad

    def internal(self, x: np.ndarray, thp_n: np.ndarray):
        """Internal force f(x) = sum_m A_m^T s_m + [K_axial - K_G] u, active patterns, moments, plastic rotations."""
        b = x.shape[0]
        kap = (x @ self.A_flat.T).reshape(b, self.n_mem, 2)
        s, pat, thp, n_bad = self.return_map(kap, thp_n)
        self.n_rm_fallback += n_bad
        f = s.reshape(b, -1) @ self.A_flat
        f[:, : self.N] += x[:, : self.N] @ self.K_lin.T
        return f, pat, s, thp

    def tangent(self, pat: np.ndarray) -> np.ndarray:
        """K_t = sum_m A_m^T D_m A_m + [K_axial - K_G] (one product with the outer products of the A_m rows)."""
        D = self.Dp[pat, self.m_idx[None, :]].reshape(pat.shape[0], 4 * self.n_mem)
        return (D @ self.G_outer).reshape(pat.shape[0], self.n, self.n) + self.K_lin_full[None]

    def drifts(self, u: np.ndarray) -> np.ndarray:
        d = np.empty_like(u)
        d[..., 0] = u[..., 0]
        d[..., 1:] = u[..., 1:] - u[..., :-1]
        return d / self.h_story

    # ------------------------------------------------------------------ tolerances
    def tolerances(self, f_scale: float):
        tol = np.empty(self.n)
        tol[: self.N] = 1e-9 * f_scale
        tol[self.N:] = 1e-9 * self.my_joint
        return tol

    # ------------------------------------------------------------------ static equilibrium (load control)
    def static_solve(self, x, thp, f_ext, free, tol, max_iter: int = 60):
        """Newton on f_int(x) = f_ext over the ``free`` DOFs (others prescribed in x). Returns x, s, thp, ok."""
        x = x.copy()
        fi = np.flatnonzero(free)
        ok = np.zeros(x.shape[0], dtype=bool)
        for _ in range(max_iter + 1):
            f, pat, s, thp_new = self.internal(x, thp)
            R = (f - f_ext)[:, fi]
            ok = np.all(np.abs(R) <= tol[fi][None], axis=1) & np.all(np.isfinite(R), axis=1)
            if np.all(ok) or _ == max_iter:
                break
            nc = np.flatnonzero(~ok)
            Kff = self.tangent(pat[nc])[:, fi][:, :, fi]
            try:
                dx = np.linalg.solve(Kff, -R[nc][:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                break
            xs = x[nc]
            xs[:, fi] += dx
            x[nc] = xs
        if not np.all(ok):
            # Newton can 2-cycle between active sets of this piecewise-linear problem; initial-(elastic-)
            # stiffness iterations are a contraction for it (slow but robust), as in OpenSees' fallback.
            nc = np.flatnonzero(~ok)
            K0 = self.tangent(np.zeros((1, self.n_mem), dtype=np.int64))[0][np.ix_(fi, fi)]
            K0_inv = np.linalg.inv(K0)
            xs = x[nc]
            for _ in range(2000):
                f, pat, s_s, th_s = self.internal(xs, thp[nc])
                R = (f - f_ext[nc])[:, fi]
                ok_s = np.all(np.abs(R) <= tol[fi][None], axis=1) & np.all(np.isfinite(R), axis=1)
                if np.all(ok_s) or not np.all(np.isfinite(R)):
                    break
                xs[:, fi] -= R @ K0_inv.T
            x[nc], s[nc], thp_new[nc], ok[nc] = xs, s_s, th_s, ok_s
        return x, s, thp_new, ok

    # ------------------------------------------------------------------ one Newmark step
    def newmark_step(self, x, v, a, thp, s, ag0, ag1, h, tol, max_iter: int = 30):
        """Newmark average acceleration (gamma = 1/2, beta = 1/4) + Newton-Raphson on the full residual.

        Chopra (2020) Dynamics of Structures, Eqs. 5.7.13-5.7.15 and Sec. 16.3.3
        (Literature_MD/Books/Seismology/2020 - Chopra - Dynamics of Structures ... (Fifth Edition in SI Units).md
        #L400-L443, #L1367-L1374):  R = p - [m a + c v + f_S](u_{i+1}),  k_hat = k_T + 2/dt c + 4/dt^2 m.
        """
        N = self.N
        c0 = 4.0 / (h * h)
        mass, C = self.mass, self.C
        p_ext = np.zeros_like(x)
        p_ext[:, :N] = -self.m_floor[None] * ag1[:, None]
        x1 = x + h * v + 0.5 * h * h * a                  # predictor (a_{i+1} = a_i)
        conv = np.zeros(x.shape[0], dtype=bool)
        K_dyn = (2.0 / h) * C + c0 * np.diag(mass)
        for it in range(max_iter + 1):
            f, pat, s1, thp1 = self.internal(x1, thp)
            a1 = c0 * (x1 - x) - (4.0 / h) * v - a
            v1 = v + 0.5 * h * (a + a1)
            R = p_ext - mass[None] * a1 - v1 @ C.T - f
            conv = np.all(np.abs(R) <= tol[None], axis=1) & np.all(np.isfinite(R), axis=1)
            if np.all(conv) or it == max_iter:
                break
            nc = np.flatnonzero(~conv)
            K_hat = self.tangent(pat[nc]) + K_dyn[None]
            try:
                dx = np.linalg.solve(K_hat, R[nc][:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                break
            x1[nc] += dx
        du = (x1 - x)[:, :N]
        d_ei = -np.sum(self.m_floor[None] * (0.5 * (ag0 + ag1))[:, None] * du, axis=1)
        d_ed = np.sum(((0.5 * (v + v1)) @ C.T)[:, :N] * du, axis=1)
        d_eh = np.sum(0.5 * (s + s1) * (thp1 - thp), axis=(1, 2))
        return x1, v1, a1, thp1, s1, d_ei, d_ed, d_eh, conv

    def advance(self, x, v, a, thp, s, ag0, ag1, h, tol, depth: int = 0, max_depth: int = 8):
        """One step with recursive step halving for the records whose Newton iteration did not converge."""
        out = list(self.newmark_step(x, v, a, thp, s, ag0, ag1, h, tol))
        ok = out[-1]
        if np.all(ok) or depth >= max_depth:
            return out
        bad = np.flatnonzero(~ok)
        agm = 0.5 * (ag0 + ag1)
        r1 = self.advance(x[bad], v[bad], a[bad], thp[bad], s[bad], ag0[bad], agm[bad], 0.5 * h, tol,
                          depth + 1, max_depth)
        r2 = self.advance(r1[0], r1[1], r1[2], r1[3], r1[4], agm[bad], ag1[bad], 0.5 * h, tol,
                          depth + 1, max_depth)
        for i in range(5):
            out[i][bad] = r2[i]
        for i in (5, 6, 7):
            out[i][bad] = r1[i] + r2[i]
        out[8][bad] = r1[8] & r2[8]
        return out


def _frame_nltha_core(
    graph: FrameStructureGraph,
    accel_ms2: np.ndarray,
    dt: float,
    idr_collapse_cap: float = 0.08,
    include_pdelta: bool = True,
    hinge_stiffness_factor: float | None = None,
    n_sub: int | None = None,
    joint_gyration_m: float = _JOINT_GYRATION_M,
    diagnostics: bool = False,
    backbone: str = "bilinear",
    init_state: dict[str, np.ndarray] | None = None,
    return_final_state: bool = False,
) -> dict[str, Any]:
    """Implementation of ``frame_nltha_reference`` (private options are for verification only)."""
    ag_arr = np.asarray(accel_ms2, dtype=np.float64)
    single = ag_arr.ndim == 1
    if single:
        ag_arr = ag_arr[None, :]
    B, Nt = ag_arr.shape
    mdl = _HingedFrame(graph, include_pdelta, hinge_stiffness_factor, joint_gyration_m, backbone=backbone)
    N, n = mdl.N, mdl.n
    if n_sub is None:
        # Sub-step: <= 0.004 s and <= T_N / 20 (highest floor mode of K_L).  Accuracy, not stability, sets it
        # (average acceleration is unconditionally stable): at dt/2 = 0.01 s a near-collapse 3-story record
        # was 20 % off the dt/10 solution and Newton needed many step halvings (slower overall).
        t_min = 2.0 * math.pi / float(np.max(graph.omega))
        n_sub = max(1, int(math.ceil(dt / min(0.004, 0.05 * t_min) - 1e-9)))
    h = dt / n_sub
    tol = mdl.tolerances(float(graph.m_tot_kg * G_ACCEL))

    u_hist = np.zeros((B, Nt, N))
    v_hist = np.zeros((B, Nt, N))
    acc_tot_hist = np.zeros((B, Nt, N))
    e_i_hist = np.zeros((B, Nt))
    e_k_hist = np.zeros((B, Nt))
    e_d_hist = np.zeros((B, Nt))
    e_s_hist = np.zeros((B, Nt))
    e_h_hist = np.zeros((B, Nt))
    e_g_hist = np.zeros((B, Nt))

    x = np.zeros((B, n))
    v = np.zeros((B, n))
    thp = np.zeros((B, mdl.n_mem, 2))
    s = np.zeros((B, mdl.n_mem, 2))
    if init_state is not None:
        if "x" in init_state:
            x = np.broadcast_to(np.asarray(init_state["x"], dtype=np.float64), (B, n)).copy()
        elif "u0" in init_state:
            u0_arr = np.broadcast_to(np.asarray(init_state["u0"], dtype=np.float64), (B, N)).copy()
            x[:, :N] = u0_arr
            x[:, N:] = u0_arr @ graph.T_cr.T
        if "v" in init_state:
            v = np.broadcast_to(np.asarray(init_state["v"], dtype=np.float64), (B, n)).copy()
        elif "v0" in init_state:
            v0_arr = np.broadcast_to(np.asarray(init_state["v0"], dtype=np.float64), (B, N)).copy()
            v[:, :N] = v0_arr
            v[:, N:] = v0_arr @ graph.T_cr.T
        if "thp" in init_state:
            thp = np.broadcast_to(np.asarray(init_state["thp"], dtype=np.float64), (B, mdl.n_mem, 2)).copy()
        f0, _, s0, thp = mdl.internal(x, thp)
        s = s0
        rhs0 = -(v @ mdl.C.T) - f0
        rhs0[:, :N] -= mdl.m_floor[None, :] * ag_arr[:, :1]
        acc = rhs0 / mdl.mass[None, :]
    else:
        acc = np.zeros((B, n))
        acc[:, :N] = -ag_arr[:, :1]                     # equilibrium at rest: M a_0 = -M iota a_g(0)
    e_i = np.zeros(B)
    e_d = np.zeros(B)
    e_h = np.zeros(B)
    dead = np.zeros(B, dtype=bool)
    nan_collapses = 0
    jres_max = np.zeros(B)
    jmom_max = np.zeros(B)
    K_G = mdl.K_G
    K_ax = np.asarray(graph.K_axial_L, dtype=np.float64)
    u0_init = x[:, :N]
    u_hist[:, 0, :] = u0_init
    v_hist[:, 0, :] = v[:, :N]
    acc_tot_hist[:, 0, :] = acc[:, :N] + ag_arr[:, :1]
    e_k_hist[:, 0] = 0.5 * np.sum(mdl.mass[None] * v * v, axis=1)
    e_s_hist[:, 0] = 0.5 * np.einsum("bmi,mij,bmj->b", s, mdl.Ke_inv, s) + 0.5 * np.sum((u0_init @ K_ax.T) * u0_init, axis=1)
    e_g_hist[:, 0] = -0.5 * np.sum((u0_init @ K_G.T) * u0_init, axis=1)

    for t_idx in range(1, Nt):
        ag_p = ag_arr[:, t_idx - 1]
        ag_c = ag_arr[:, t_idx]
        for sub in range(n_sub):
            live = np.flatnonzero(~dead)
            if live.size == 0:
                break
            ag0 = ag_p[live] + (sub / n_sub) * (ag_c[live] - ag_p[live])
            ag1 = ag_p[live] + ((sub + 1) / n_sub) * (ag_c[live] - ag_p[live])
            x1, v1, a1, thp1, s1, d_ei, d_ed, d_eh, ok = mdl.advance(
                x[live], v[live], acc[live], thp[live], s[live], ag0, ag1, h, tol
            )
            ok = ok & np.all(np.isfinite(x1), axis=1)
            good = live[ok]
            x[good], v[good], acc[good], thp[good], s[good] = x1[ok], v1[ok], a1[ok], thp1[ok], s1[ok]
            e_i[good] += d_ei[ok]
            e_d[good] += d_ed[ok]
            e_h[good] += d_eh[ok]
            if diagnostics and good.size:
                # Joint moment balance: sum of member-end moments + rotational inertia = 0 (dynamic residual),
                # and the bare member-end moment sum (= -J theta_ddot) relative to the joint M_y.
                msum = s1[ok].reshape(good.size, -1) @ mdl.A_flat[:, N:]
                jres = np.abs(msum + mdl.mass[N:][None] * a1[ok][:, N:]) / mdl.my_joint[None]
                jres_max[good] = np.maximum(jres_max[good], jres.max(axis=1))
                jmom_max[good] = np.maximum(jmom_max[good], (np.abs(msum) / mdl.my_joint[None]).max(axis=1))
            # Numerical failure (no convergence after step halving): flagged as collapse, as before.
            failed = live[~ok]
            nan_collapses += int(failed.size)
            idr_now = np.max(np.abs(mdl.drifts(x[good][:, :N])), axis=1) if good.size else np.zeros(0)
            dead[good[idr_now >= idr_collapse_cap]] = True
            dead[failed] = True

        u = x[:, :N]
        u_hist[:, t_idx, :] = u
        v_hist[:, t_idx, :] = v[:, :N]
        acc_tot_hist[:, t_idx, :] = acc[:, :N] + ag_c[:, None]
        e_i_hist[:, t_idx] = e_i
        e_d_hist[:, t_idx] = e_d
        e_h_hist[:, t_idx] = e_h
        e_k_hist[:, t_idx] = 0.5 * np.sum(mdl.mass[None] * v * v, axis=1)
        e_s_hist[:, t_idx] = 0.5 * np.einsum("bmi,mij,bmj->b", s, mdl.Ke_inv, s) + 0.5 * np.sum((u @ K_ax.T) * u, axis=1)
        e_g_hist[:, t_idx] = -0.5 * np.sum((u @ K_G.T) * u, axis=1)

    story_idr_hist = np.abs(mdl.drifts(u_hist))
    story_idr_max = np.max(story_idr_hist, axis=1)           # (B, N)
    max_idr = np.max(story_idr_max, axis=1)                  # (B,)
    roof_disp_max = np.max(np.abs(u_hist[:, :, -1]), axis=1)
    mu_d = roof_disp_max / max(graph.u_y_m, 1e-6)
    pfa_g = np.max(np.abs(acc_tot_hist), axis=(1, 2)) / G_ACCEL
    vb_hist = np.abs(np.sum(mdl.m_floor[None, None, :] * acc_tot_hist, axis=2))
    base_shear_ratio = np.max(vb_hist, axis=1) / max(graph.m_tot_kg * G_ACCEL, 1e-6)

    # Residual drift: static unloading with joint equilibrium.  From the end-of-record state the remaining
    # internal force f_end is removed in 10 load-control increments (Newton + return mapping at every joint
    # and hinge, P-Delta included).  No static equilibrium (P-Delta instability) => residual = cap.
    residual_idr = np.full(B, float(idr_collapse_cap))
    live = np.flatnonzero(~dead)
    if live.size:
        f_end = mdl.internal(x[live], thp[live])[0]
        xr, thr = x[live].copy(), thp[live].copy()
        ok_r = np.ones(live.size, dtype=bool)
        free = np.ones(n, dtype=bool)
        for lam in np.linspace(1.0, 0.0, 11)[1:]:
            xr, _, thr, ok_k = mdl.static_solve(xr, thr, lam * f_end, free, tol)
            ok_r &= ok_k
        res = np.max(np.abs(mdl.drifts(xr[:, :N])), axis=1)
        residual_idr[live] = np.where(ok_r & (res < idr_collapse_cap), res, idr_collapse_cap)

    e_scale = graph.energy_scale()
    out: dict[str, Any] = {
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
    if diagnostics:
        out["_joint_residual_max"] = jres_max
        out["_joint_moment_sum_max"] = jmom_max
        out["_n_sub"] = n_sub
        out["_rm_fallback"] = mdl.n_rm_fallback
        out["_x_end"] = x
        out["_a_end"] = acc
        out["_thp_end"] = thp
    if return_final_state:
        out["final_state"] = {
            "x": x[0].copy() if single else x.copy(),
            "v": v[0].copy() if single else v.copy(),
            "thp": thp[0].copy() if single else thp.copy(),
            "s": s[0].copy() if single else s.copy(),
        }
    return out


def frame_nltha_reference(
    graph: FrameStructureGraph,
    accel_ms2: np.ndarray,
    dt: float,
    idr_collapse_cap: float = 0.08,
    include_pdelta: bool = True,
    backbone: str = "bilinear",
    init_state: dict[str, np.ndarray] | None = None,
    return_final_state: bool = False,
) -> dict[str, np.ndarray]:
    """Nonlinear time-history reference solver on arbitrary ``FrameStructureGraph``.

    Solves  M x_ddot + C x_dot + f_int(x) = -M iota a_g(t)  on x = [floor translations u; joint rotations]
    (rigid diaphragm, axially rigid members). Supports ``backbone="bilinear"`` (default, matching OpenSees
    concentrated-plasticity twin) and ``backbone="modimk"`` (Ibarra-Medina-Krawinkler hardening + capping),
    as well as nonzero initial states ``init_state`` for multi-shock mainshock-aftershock sequences (T1-2).
    """
    out = _frame_nltha_core(
        graph,
        accel_ms2,
        dt,
        idr_collapse_cap=idr_collapse_cap,
        include_pdelta=include_pdelta,
        backbone=backbone,
        init_state=init_state,
        return_final_state=return_final_state,
    )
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
            h_e_cast = h_e.to(agg.dtype)
            agg.index_add_(1, src, h_e_cast)
            agg.index_add_(1, dst, h_e_cast)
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
        causal: bool = True,
        n_poles: int = 4,
    ):
        super().__init__()
        self.channels = channels
        self.n_nu_grid = n_nu_grid
        self.nu_max = nu_max
        self.causal = bool(causal)
        self.n_poles = max(1, int(n_poles))
        # Legacy acausal band kernels R_theta^(b)(nu, psi_m) -> (real, imag) for each channel (Eq. 12)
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
        with torch.no_grad():
            for mlp in self.band_mlps:
                mlp[-1].weight.mul_(0.05)
                mlp[-1].bias.zero_()
                mlp[-1].bias[:channels].fill_(1.0)

        # T1-2: Strictly causal continuous-time LHP pole-residue modal filter
        # h_c(t) = D_c delta(t) + sum_{r=1}^P 2 exp(-alpha_r t) [A_r cos(beta_r t) - B_r sin(beta_r t)] 1_{t>=0}
        # Maps sign- & rotation-invariant cluster descriptor psi_cl (7,) -> (D_c, alpha_r, beta_r, A_r, B_r).
        self.causal_pole_mlp = nn.Sequential(
            nn.Linear(7, kernel_width),
            nn.SiLU(),
            nn.Linear(kernel_width, kernel_width),
            nn.SiLU(),
            nn.Linear(kernel_width, channels * (1 + 4 * self.n_poles)),
        )
        with torch.no_grad():
            self.causal_pole_mlp[-1].weight.mul_(0.02)
            self.causal_pole_mlp[-1].bias.zero_()
            # Initialize direct feedthrough D_c = 1.0, residues near 0 (near-identity causal filter!)
            self.causal_pole_mlp[-1].bias[:channels].fill_(1.0)

        self.residual_op = LocalResidualGraphOp(channels)
        self.out_proj = nn.Linear(channels, channels)
        self.norm = nn.LayerNorm(channels)

        self.register_buffer("nu_grid", torch.linspace(0.0, nu_max, n_nu_grid))

    def _eval_causal_cluster_impulse(
        self,
        psi_cl: torch.Tensor,
        w_cl: torch.Tensor,
        Nt: int,
        dt: float,
    ) -> torch.Tensor:
        """Causal BIBO-stable LHP pole-residue impulse response ``h_c (Nt, D)`` (T1-2)."""
        device, dtype = psi_cl.device, psi_cl.dtype
        D, P = self.channels, self.n_poles
        raw = self.causal_pole_mlp(psi_cl)  # (D * (1 + 4P),)
        d_feed = raw[:D]                    # (D,)
        pr = raw[D:].view(D, P, 4)
        # Strictly positive decay rates alpha_r > 0 (left-half-plane BIBO stability!)
        alpha_r = w_cl * (F.softplus(pr[..., 0]) + 0.12)   # (D, P)
        beta_r = w_cl * (F.softplus(pr[..., 1]) + 0.05)    # (D, P)
        res_a = 0.25 * torch.tanh(pr[..., 2]) * w_cl       # (D, P)
        res_b = 0.25 * torch.tanh(pr[..., 3]) * w_cl       # (D, P)

        t = torch.arange(Nt, device=device, dtype=dtype) * dt  # (Nt,)
        # Evaluate 2 * exp(-alpha * t) * (A cos(beta * t) - B sin(beta * t)) * dt: (Nt, D, P)
        decay = torch.exp(-torch.clamp(t[:, None, None] * alpha_r[None, :, :], max=40.0))
        ang = t[:, None, None] * beta_r[None, :, :]
        h_smooth = (2.0 * dt) * torch.sum(
            decay * (res_a[None, :, :] * torch.cos(ang) - res_b[None, :, :] * torch.sin(ang)),
            dim=-1,
        )  # (Nt, D)
        # Add direct causal feedthrough delta[k == 0]
        delta0 = torch.zeros_like(h_smooth)
        delta0[0] = d_feed
        return delta0 + h_smooth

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
        return torch.complex(re_f, im_f)  # (F, D)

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
            v_c_fft = torch.fft.rfft(v_c, n=n_fft, dim=2)  # (B, N, F, D)
            if self.causal:
                # T1-2: Exact zero-padded linear convolution with causal impulse h_c(t) = 0 for t < 0
                h_c = self._eval_causal_cluster_impulse(psi_t[cl[0]], w_cl, Nt, dt)  # (Nt, D)
                gain_c = torch.fft.rfft(h_c, n=n_fft, dim=0)                         # (F, D)
            else:
                nu_freqs = omega_fft / w_cl
                gain_c = self._eval_cluster_kernel_on_freqs(psi_t[cl[0]], nu_freqs)  # (F, D)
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
        W_r0 = F.softplus(self.raw_w_r0) + 1e-2        # (M, W) >= 1e-2 (prevents PICNN float32 dead-zone collapse)
        W_a1 = F.softplus(self.raw_w_a1) + 1e-2        # (W, W) >= 1e-2
        W_r1 = F.softplus(self.raw_w_r1) + 1e-2        # (M, W) >= 1e-2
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
        phi_val = (f_r - f_0 - torch.sum(grad_0 * r, dim=-1)).clamp_min(0.0)
        phi_grad = (grad_r - grad_0).clamp_min(0.0)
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
        kp0: torch.Tensor | None = None,
        beta0: torch.Tensor | None = None,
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
        k_bend_t = torch.as_tensor(graph.k_bend_mem, device=device, dtype=dtype)    # (E, 2, 2)
        K_L_t = torch.as_tensor(graph.K_L, device=device, dtype=dtype)              # (N, N)
        my_t = torch.as_tensor(graph.my_mem, device=device, dtype=dtype)            # (E,)
        ty_t = torch.as_tensor(graph.theta_y_mem, device=device, dtype=dtype)       # (E,)
        tu_t = torch.as_tensor(graph.theta_u_mem, device=device, dtype=dtype)       # (E,)
        am_t = torch.as_tensor(graph.alpha_mem, device=device, dtype=dtype)         # (E,)

        # Edge-conditioned PICNN biases, yield thresholds, and coupling matrices (computed once!)
        y0 = 1.0 + 0.2 * torch.tanh(self.y0_head(h_e))                              # (B, E, 2) in [0.8, 1.2]
        c_beta = (F.softplus(self.c_beta_head(h_e)) + 1e-3).view(B, E, 2, 2)        # (B, E, 2, 2) > 0
        b0 = 2.5 * torch.tanh(self.b0_head(h_e) / 2.5)                              # (B, E, W) in [-2.5, 2.5]
        b1 = 2.5 * torch.tanh(self.b1_head(h_e) / 2.5)                              # (B, E, W) in [-2.5, 2.5]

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

        kp = torch.zeros(B, E, 2, device=device, dtype=dtype) if kp0 is None else kp0.to(device=device, dtype=dtype).expand(B, E, 2).clone()
        beta = torch.zeros(B, E, 2, device=device, dtype=dtype) if beta0 is None else beta0.to(device=device, dtype=dtype).expand(B, E, 2).clone()
        tu_exp = tu_t[None, :].expand(B, -1)
        am_exp = am_t[None, :].expand(B, -1)
        _, f_h_init = self._y_beta_from_beta(beta, h_e, tu_exp, am_exp, fh_zero_cache=fh0_cache, compute_fh=True)
        kp_dec = [kp]
        beta_dec = [beta]
        eh_cum_dec = [torch.zeros(B, device=device, dtype=dtype)]
        fh_dec = [f_h_init * (my_t[None, :])]
        min_d_val = torch.tensor(0.0, device=device, dtype=dtype)
        first_d = True

        eh_running = torch.zeros(B, device=device, dtype=dtype)
        d_scale = my_t * ty_t / max(graph.T1_s, 1e-4)  # (E,) J/s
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
    v0: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact relative seismic energy terms (Eq. 20 + Amendment 4 gravity E_G + T1-2 initial energy E_0)."""
    device, dtype = u.device, u.dtype
    m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)
    C_t = torch.as_tensor(graph.C_L, device=device, dtype=dtype)
    KG_t = torch.as_tensor(graph.K_G if include_pdelta else np.zeros_like(graph.K_G), device=device, dtype=dtype)

    # Central finite-difference velocity (causal/consistent with increments du_k = u_k - u_{k-1})
    du = torch.zeros_like(u)
    du[:, 1:, :] = u[:, 1:, :] - u[:, :-1, :]
    v = du / dt
    if v0 is not None:
        v[:, 0, :] = v0.to(device=device, dtype=dtype).expand(u.shape[0], u.shape[2])

    # Midpoint trapezoidal integration along trajectory
    a_mid = torch.zeros_like(accel)
    a_mid[:, 1:] = 0.5 * (accel[:, 1:] + accel[:, :-1])
    d_ei = -torch.sum((m_diag[None, None, :] * a_mid[:, :, None]) * du, dim=-1)
    e_i = torch.cumsum(d_ei, dim=1)

    e_k = 0.5 * torch.sum(m_diag[None, None, :] * (v ** 2), dim=-1)
    d_ed = torch.sum(torch.matmul(v, C_t.T) * du, dim=-1).clamp_min(0.0)
    e_d = torch.cumsum(d_ed, dim=1)
    e_g = -0.5 * torch.sum(torch.matmul(u, KG_t.T) * u, dim=-1)

    # Initial total mechanical energy E_0 = E_K(0) + E_S(0) + E_G(0) (0 when starting from rest)
    e0 = e_k[:, 0] + e_s[:, 0] + e_g[:, 0]
    gap = e_i + e0[:, None] - e_k - e_s - e_d - e_h - e_g
    return {
        "E_I": e_i,
        "E_K": e_k,
        "E_S": e_s,
        "E_D": e_d,
        "E_H": e_h,
        "E_G": e_g,
        "E_0": e0,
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
    v0: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Stepwise differentiable minimum-norm energy-balance projection (Eq. 22, Prop. 3, Amendment 4, T1-2).

    Corrects predicted displacement increments ``Delta u_k`` step-by-step onto the energy manifold
    ``g(t) = E_I + E_0 - E_K - E_S - E_D - E_H - E_G = 0`` using exact analytic gradient ``grad_{Delta u_k} g_k^-``.
    Disabled automatically once sidesway collapse is triggered (Amendment 4).
    """
    B, Nt, N = u_raw.shape
    device, dtype = u_raw.device, u_raw.dtype

    m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)   # (N,)
    C_t = torch.as_tensor(graph.C_L, device=device, dtype=dtype)               # (N, N)
    K_L_t = torch.as_tensor(graph.K_L, device=device, dtype=dtype)             # (N, N)
    KG_t = torch.as_tensor(graph.K_G if include_pdelta else np.zeros_like(graph.K_G), device=device, dtype=dtype)
    h_t = torch.as_tensor(graph.story_heights_arr, device=device, dtype=dtype)
    e_scale = graph.energy_scale()

    # Pre-compute raw increments
    du_raw = torch.zeros_like(u_raw)
    du_raw[:, 1:, :] = u_raw[:, 1:, :] - u_raw[:, :-1, :]

    # Non-elastic energy increment d(E_H + F_h_resid) carried from member internal state
    e_s_el_raw = 0.5 * torch.sum(torch.matmul(u_raw, K_L_t.T) * u_raw, dim=-1)
    e_inel_offset = (e_s_raw - e_s_el_raw) + e_h_raw  # (B, Nt)
    d_inel = torch.zeros_like(e_inel_offset)
    d_inel[:, 1:] = e_inel_offset[:, 1:] - e_inel_offset[:, :-1]

    u_curr = u_raw[:, 0, :].clone()
    v0_t = torch.zeros(B, N, device=device, dtype=dtype) if v0 is None else v0.to(device=device, dtype=dtype).expand(B, N)
    e_k0 = 0.5 * torch.sum(m_diag[None, :] * (v0_t ** 2), dim=-1)
    e_s0 = e_s_raw[:, 0]
    e_g0 = -0.5 * torch.sum(torch.matmul(u_curr, KG_t.T) * u_curr, dim=-1)
    e0_total = e_k0 + e_s0 + e_g0
    e_i_acc = torch.zeros(B, device=device, dtype=dtype)
    e_d_acc = torch.zeros(B, device=device, dtype=dtype)
    e_inel_acc = e_inel_offset[:, 0].clone()
    g_prev_plus = torch.zeros(B, device=device, dtype=dtype)
    collapsed = torch.zeros(B, device=device, dtype=torch.bool)

    u_corr_list = [u_curr]
    gap_plus_list = [g_prev_plus]
    rho_list = []
    eps0_list = []
    e_i_list = [e_i_acc]
    e_k_list = [e_k0]
    e_d_list = [e_d_acc]
    e_s_list = [e_s0]
    e_g_list = [e_g0]

    K_eff = K_L_t - KG_t
    eps_scaled = eps * (e_scale ** 2) / max(graph.u_y_m ** 2, 1e-8)

    for k in range(1, Nt):
        a_mid = 0.5 * (accel[:, k] + accel[:, k - 1])  # (B,)
        du_k = du_raw[:, k, :]                         # (B, N)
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
            g_try = ei_try + e0_total - ek_try - ed_try - es_g_try - e_in_try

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
        du_star = torch.where(collapsed[:, None], du_k, du_k + step_vec)

        g_plus, _, ei_k, ek_k, ed_k, _ = _eval_gap_and_grad(du_star)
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

    max_ei = torch.max(torch.abs(e_i_out) + torch.abs(e0_total)[:, None], dim=1).values.clamp_min(1e-8)
    egr_post = torch.max(torch.abs(gap_plus), dim=1).values / max_ei
    max_rho = torch.max(rho_all, dim=1).values
    max_eps0 = torch.max(eps0_all, dim=1).values / max_ei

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

        # Monotone piecewise-linear quantile fit Q_hat_{1-alpha}(eta)
        self.knots: np.ndarray | None = None
        self.knot_vals: np.ndarray | None = None
        self.conformal_mult: float = 1.0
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
        group_ids: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Fit monotone 8-knot piecewise-linear Q_hat_{1-alpha}(eta) + split-conformal inflation (§3.2).

        Audit L3 F13:
          - Supports graph-level disjoint splitting via ``group_ids`` (eliminating row-level
            same-graph leakage between knot fitting and conformal calibration);
          - Removes the arbitrary 2.5 upper clip on ``conformal_mult`` so the finite-sample
            split-conformal coverage guarantee ``>= 1 - alpha`` holds on exchangeable draws;
          - Reports held-out conformal-split coverage separately from fit-set diagnostics.
        """
        r_c = np.asarray(r_norm_cal, dtype=np.float64)
        g_c = np.asarray(g_norm_cal, dtype=np.float64)
        d_c = np.asarray(d_m_cal, dtype=np.float64)
        e_c = np.asarray(true_err_cal, dtype=np.float64)
        n = len(e_c)
        tau = 1.0 - self.alpha

        rng = np.random.default_rng(seed)
        if group_ids is not None:
            g_arr = np.asarray(group_ids)
            uniq_g = np.unique(g_arr)
            if len(uniq_g) >= 2:
                perm_g = rng.permutation(uniq_g)
                n_g_conf = max(1, int(round(conformal_split * len(uniq_g))))
                conf_groups = set(perm_g[:n_g_conf].tolist())
                conf_mask = np.array([g in conf_groups for g in g_arr], dtype=bool)
                conf_idx = np.flatnonzero(conf_mask)
                fit_idx = np.flatnonzero(~conf_mask)
                n_conf = int(conf_idx.size)
            else:
                perm = rng.permutation(n)
                n_conf = max(10, int(round(conformal_split * n))) if n >= 20 else 0
                fit_idx = perm[n_conf:]
                conf_idx = perm[:n_conf]
        else:
            perm = rng.permutation(n)
            n_conf = max(10, int(round(conformal_split * n))) if n >= 20 else 0
            fit_idx = perm[n_conf:]
            conf_idx = perm[:n_conf]

        # Optional simplex refit of (gamma_1, gamma_2, gamma_3) to maximize correlation / pinball fit
        if refit_gamma and len(fit_idx) >= 20:
            def _gamma_obj(u: np.ndarray) -> float:
                ex = np.exp(u - np.max(u))
                w = ex / ex.sum()
                # Ensure OOD weight gamma_3 >= 0.08 so d_M guard remains active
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

        # Place 8 knots at empirical quantiles of eta_fit
        q_grid = np.linspace(0.0, 1.0, self.n_knots)
        knots = np.quantile(eta_fit, q_grid)
        # Ensure strictly increasing knots
        for i in range(1, len(knots)):
            if knots[i] <= knots[i - 1] + 1e-6:
                knots[i] = knots[i - 1] + 1e-4

        # Parameterize nondecreasing knot heights: v_0 = exp(p_0), v_k = v_{k-1} + exp(p_k)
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

        # Split-conformal finite-sample multiplicative inflation on disjoint conf_idx (no arbitrary 2.5 upper clip!)
        if n_conf >= 1:
            eta_conf = self.compute_indicator(r_c[conf_idx], g_c[conf_idx], d_c[conf_idx])
            q_conf = np.maximum(self._eval_pwl(eta_conf, knots, vals), 1e-4)
            scores = e_c[conf_idx] / q_conf
            k_ord = min(n_conf, int(math.ceil((n_conf + 1) * tau))) - 1
            self.conformal_mult = float(max(float(np.sort(scores)[k_ord]), 1.0))
            cov_conf = float(np.mean(e_c[conf_idx] <= self.conformal_mult * q_conf))
        else:
            self.conformal_mult = 1.0
            cov_conf = float("nan")

        # Solve threshold eta* where Q_hat_{1-alpha}(eta*) == e_tol
        eta_scan = np.linspace(0.0, max(float(knots[-1]) * 2.5, 1.0), 4000)
        q_scan = self.predict_quantile_bound(eta_scan)
        hit = np.flatnonzero(q_scan > self.e_tol)
        self.eta_star = float(eta_scan[hit[0]]) if hit.size > 0 else float(knots[-1])

        eta_all = self.compute_indicator(r_c, g_c, d_c)
        q_all = self.predict_quantile_bound(eta_all)
        corr = float(np.corrcoef(eta_all, e_c)[0, 1]) if np.std(eta_all) > 1e-10 and np.std(e_c) > 1e-10 else 0.0
        cov = float(np.mean(e_c <= q_all))
        return {
            "pearson_r_cal": corr,
            "empirical_coverage_cal": cov,
            "empirical_coverage_conf": cov_conf,
            "conformal_mult": self.conformal_mult,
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
    causal_mode: bool = True
    n_poles: int = 4


class SeisGNO(nn.Module):
    """Physics-Guided Graph Neural Operator for Real-Time Seismic Frame Response.

    Residual-on-Linear formulation (§2.2 + T1-2 strict causality & nonzero initial state z_0):
      1. Computes exact parameter-free causal linear modal response ``u_lin(t)`` solving
         ``M u_ddot + C u_dot + (K_L - K_G) u = -M iota a(t)`` with analytical homogeneous
         free-vibration terms for nonzero ``(u_0, v_0)``.
      2. Resolves ``u <-> z`` via 2-sweep Picard iteration:
         - Member-level GSM-PICNN integrates ``z = (kappa^p, beta)`` from ``u`` starting at ``z_0``;
         - Causal Pole-Residue Modal Operator + Residual Channel maps ``[h_v, a_tilde, r_in_tilde]`` -> ``w``
           using purely structural embeddings ``(h_v, h_e)`` (zero future ground-motion leakage!);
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
                causal=c.causal_mode,
                n_poles=c.n_poles,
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
        self._train_z_dec_override: int | None = None

    @staticmethod
    def linear_modal_response(
        graph: FrameStructureGraph,
        accel: torch.Tensor,
        dt: float,
        include_pdelta: bool = True,
        u0: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact strictly-causal linear modal response ``u_lin(t)`` of shape ``(B, Nt, N)``.

        Audit L3 F11 + T1-2:
          - Solves ``M u_ddot + C u_dot + (K_L - K_G) u = -M iota a(t)`` in modal coordinates
            when ``include_pdelta=True`` and the graph uses standard ``K_L`` modes (preserving
            any custom/synthetic modal overrides such as degenerate-mode invariance tests).
          - Uses exact causal ZOH step-difference impulse convolution ``h_m[k] = g_m(k dt) - g_m((k-1) dt)``
            zero-padded to ``n_fft >= 2 Nt`` (zero future leakage to machine precision, exact static gain,
            unconditionally stable at every period) plus exact analytical homogeneous modal free-vibration
            for nonzero initial state ``(u0, v0)``.
        """
        B, Nt = accel.shape
        N = graph.n_stories
        device, dtype = accel.device, accel.dtype

        phi_np = graph.phi
        omega_np = graph.omega
        gamma_np = graph.gamma_m
        xi_np = graph.xi_m
        if include_pdelta and np.any(graph.K_G != 0.0):
            # Check that graph.phi/omega match K_L (i.e. not a synthetic custom-mode rotation test)
            k_diag_check = graph.phi.T @ (graph.K_L @ graph.phi)
            if np.allclose(k_diag_check, np.diag(graph.omega ** 2), rtol=1e-3, atol=1e-3 * float(np.max(graph.omega ** 2))):
                K_eff_np = 0.5 * ((graph.K_L - graph.K_G) + (graph.K_L - graph.K_G).T)
                m_diag_np = np.diag(graph.M_L)
                inv_sm = 1.0 / np.sqrt(np.maximum(m_diag_np, 1e-12))
                A_eff = (inv_sm[:, None] * K_eff_np) * inv_sm[None, :]
                A_eff = 0.5 * (A_eff + A_eff.T)
                ev_eff, evec_eff = np.linalg.eigh(A_eff)
                if np.all(ev_eff > 1e-6):
                    omega_np = np.sqrt(ev_eff)
                    phi_np = inv_sm[:, None] * evec_eff
                    gamma_np = phi_np.T @ (graph.M_L @ np.ones(N, dtype=np.float64))
                    c_mod = np.einsum("im,ij,jm->m", phi_np, graph.C_L, phi_np)
                    xi_np = np.clip(c_mod / np.maximum(2.0 * omega_np, 1e-8), 1e-4, 0.99)

        phi_t = torch.as_tensor(phi_np, device=device, dtype=dtype)          # (N, N)
        omega_t = torch.as_tensor(omega_np, device=device, dtype=dtype).clamp_min(1e-4)  # (N,)
        gamma_t = torch.as_tensor(gamma_np, device=device, dtype=dtype)      # (N,)
        xi_t = torch.as_tensor(xi_np, device=device, dtype=dtype).clamp(1e-4, 0.99)      # (N,)
        wd_t = omega_t * torch.sqrt((1.0 - xi_t ** 2).clamp_min(1e-6))       # (N,)

        # Exact analytical step response g_m(t) = -(Gamma_m / w_m^2) * [1 - e^{-xi w t}(cos(wd t) + (xi/sqrt(1-xi^2)) sin(wd t))]
        t_k = torch.arange(Nt, device=device, dtype=dtype)[None, :] * dt     # (1, Nt)
        w0 = omega_t[:, None]
        xi = xi_t[:, None]
        wd = wd_t[:, None]
        g = gamma_t[:, None]
        xi_over_rt = xi / torch.sqrt((1.0 - xi ** 2).clamp_min(1e-6))

        exp_t = torch.exp(-torch.clamp(xi * w0 * t_k, max=50.0))
        step_resp = -(g / (w0 * w0)) * (1.0 - exp_t * (torch.cos(wd * t_k) + xi_over_rt * torch.sin(wd * t_k)))
        # Exact causal ZOH impulse response: h[0] = 0, h[k] = step(k*dt) - step((k-1)*dt) for k >= 1
        h_zoh = torch.zeros_like(step_resp)
        if Nt > 1:
            h_zoh[:, 1:] = step_resp[:, 1:] - step_resp[:, :-1]

        # Exact linear causal convolution via zero-padded FFT (n_fft >= 2 * Nt => zero wraparound / zero future leakage!)
        n_fft = 1 << int(math.ceil(math.log2(max(Nt * 2, 64))))
        a_fft = torch.fft.rfft(accel, n=n_fft, dim=1)                        # (B, F)
        h_fft = torch.fft.rfft(h_zoh, n=n_fft, dim=1)                        # (N, F)
        q_t = torch.fft.irfft(a_fft[:, None, :] * h_fft[None, :, :], n=n_fft, dim=2)[:, :, :Nt]  # (B, N, Nt)

        # T1-2: Exact analytical homogeneous modal free-vibration response for nonzero (u0, v0)
        if u0 is not None or v0 is not None:
            m_diag_t = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)  # (N,)
            u0_b = torch.zeros(B, N, device=device, dtype=dtype) if u0 is None else u0.to(device=device, dtype=dtype).expand(B, N)
            v0_b = torch.zeros(B, N, device=device, dtype=dtype) if v0 is None else v0.to(device=device, dtype=dtype).expand(B, N)
            q0 = torch.einsum("nm,bn->bm", phi_t, u0_b * m_diag_t[None, :])   # (B, N)
            qd0 = torch.einsum("nm,bn->bm", phi_t, v0_b * m_diag_t[None, :])  # (B, N)
            cos_wt = torch.cos(wd * t_k)[None, :, :]                          # (1, N, Nt)
            sin_wt = torch.sin(wd * t_k)[None, :, :]                          # (1, N, Nt)
            q_hom = exp_t[None, :, :] * (
                q0[:, :, None] * cos_wt
                + ((qd0 + xi_t[None, :] * omega_t[None, :] * q0) / wd_t[None, :])[:, :, None] * sin_wt
            )
            q_t = q_t + q_hom

        # Reconstruct u_lin = sum_m phi_m q_m: (B, Nt, N)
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
        z0: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full SeisGNO forward pass for a batch of ground motions on structure ``graph``.

        Parameters
        ----------
        graph : FrameStructureGraph (any story count N_s, zero-shot topology adaptive!)
        accel : (B, Nt) ground acceleration tensor in m/s^2
        dt : time step (s)
        apply_projection : whether to apply stepwise energy-balance projection (Eq. 22)
        z0 : optional initial state dict ``{"u0", "v0", "kappa_p0", "beta0"}`` for
            multi-shock mainshock-aftershock sequences (T1-2).
        """
        if accel.ndim == 1:
            accel = accel.unsqueeze(0)
        B, Nt = accel.shape
        N = graph.n_stories
        device, dtype = accel.device, accel.dtype

        u0_t = None if (z0 is None or z0.get("u0") is None) else torch.as_tensor(z0["u0"], device=device, dtype=dtype)
        v0_t = None if (z0 is None or z0.get("v0") is None) else torch.as_tensor(z0["v0"], device=device, dtype=dtype)
        kp0_t = None if (z0 is None or z0.get("kappa_p0") is None) else torch.as_tensor(z0["kappa_p0"], device=device, dtype=dtype)
        beta0_t = None if (z0 is None or z0.get("beta0") is None) else torch.as_tensor(z0["beta0"], device=device, dtype=dtype)

        # 1. Structural node & edge features (T1-2: strictly causal structural features when causal_mode=True)
        if self.cfg.causal_mode:
            nf_struct = graph.node_features_with_pi(0.0, 0.0, float(graph.xi_eq))
            node_feat_t = torch.as_tensor(nf_struct, device=device, dtype=dtype)[None, :, :].expand(B, -1, -1)
        else:
            a_np = accel.detach().cpu().numpy()
            node_feats = []
            for b in range(B):
                pi1, pi2, pi3 = graph.similarity_groups(a_np[b], dt)
                node_feats.append(graph.node_features_with_pi(pi1, pi2, pi3))
            node_feat_t = torch.as_tensor(np.stack(node_feats, axis=0), device=device, dtype=dtype)  # (B, N, 8)
        edge_feat_t = torch.as_tensor(graph.edge_features_base, device=device, dtype=dtype)[None, :, :].expand(B, -1, -1)
        mem_nodes_t = torch.as_tensor(graph.mem_story_nodes, device=device, dtype=torch.long)
        edge_index_t = torch.as_tensor(graph.edge_index, device=device, dtype=torch.long)

        # 2. Graph encoder (Eq. 8): purely structural h_e (and h_v in causal_mode)
        h_v, h_e = self.graph_encoder(node_feat_t, edge_feat_t, mem_nodes_t)  # (B, N, D), (B, E, D)
        if not self.cfg.causal_mode:
            # Always keep constitutive member embedding h_e strictly structural (T1-2)!
            nf_s = graph.node_features_with_pi(0.0, 0.0, float(graph.xi_eq))
            nf_s_t = torch.as_tensor(nf_s, device=device, dtype=dtype)[None, :, :].expand(B, -1, -1)
            _, h_e = self.graph_encoder(nf_s_t, edge_feat_t, mem_nodes_t)

        # 3. Exact causal linear modal response u_lin(t) (§2.2 + L3 F11 + T1-2 z0)
        u_lin = self.linear_modal_response(
            graph, accel, dt, include_pdelta=self.cfg.include_pdelta, u0=u0_t, v0=v0_t
        )  # (B, Nt, N)
        a_tilde = accel * ((graph.T1_s ** 2) / max(graph.u_y_m, 1e-6))        # (B, Nt)
        f_scale = graph.force_scale()
        K_G_t = torch.as_tensor(graph.K_G if self.cfg.include_pdelta else np.zeros_like(graph.K_G), device=device, dtype=dtype)

        # 4. Picard sweeps resolving u <-> z coupling (§2.2)
        # T1-2: step-by-step z_decimation=1 in causal_mode prevents future interpolation lookahead at any t_cut.
        # During training warmup epochs, an explicit coarse-to-fine stride override accelerates ODE sweeps ~4x
        # before exact z_decimation=1 fine-tuning and eval/conformal calibration.
        if self.training and getattr(self, "_train_z_dec_override", None) is not None:
            z_dec_use = max(1, int(self._train_z_dec_override))
            n_sub_use = 1
        else:
            z_dec_use = 1 if self.cfg.causal_mode else self.cfg.z_decimation
            n_sub_use = 1 if self.cfg.causal_mode else self.cfg.n_substeps
        u_cur = u_lin
        hyst_out: dict[str, torch.Tensor] = {}
        w_prev = torch.zeros_like(u_lin)
        picard_rel_diff = torch.tensor(0.0, device=device, dtype=dtype)

        for sweep in range(max(1, self.cfg.n_picard)):
            hyst_out = self.member_hyst.integrate_members(
                u_cur, graph, h_e, dt,
                z_decimation=z_dec_use,
                n_substeps=n_sub_use,
                kp0=kp0_t,
                beta0=beta0_t,
            )
            # Inelastic residual driving force r_in = f_inel - K_G u (EXACTLY 0 when z == 0 and linear!)
            # Note: gate on z_norm so purely elastic excitation gives EXACTLY w == 0 (Gate G16!)
            z_mag = (
                torch.sum(torch.abs(hyst_out["kappa_p"]), dim=(2, 3))
                + torch.sum(torch.abs(hyst_out["beta"]), dim=(2, 3))
            ) / max(float(np.sum(graph.theta_y_mem)), 1e-6)  # (B, Nt), IDENTICALLY 0 elastically!
            gate_t = torch.tanh(z_mag / max(self.cfg.z_gate_ref, 1e-4))  # (B, Nt), IDENTICALLY 0 when z==0!

            # Only invoke operator when nonlinear or training (keeping autograd clean)
            r_in_tilde = (hyst_out["f_inel"] - torch.matmul(u_cur, K_G_t.T)) / f_scale  # (B, Nt, N)
            u_lin_tilde = u_lin / max(graph.u_y_m, 1e-6)

            # Build spatio-temporal feature field (B, N, Nt, enc_dim + 3)
            h_v_exp = h_v[:, :, None, :].expand(B, N, Nt, -1)
            a_exp = a_tilde[:, None, :, None].expand(B, N, Nt, 1)
            r_exp = r_in_tilde.transpose(1, 2).unsqueeze(-1)
            ul_exp = u_lin_tilde.transpose(1, 2).unsqueeze(-1)
            v_field = self.in_lift(torch.cat([h_v_exp, a_exp, r_exp, ul_exp], dim=-1))

            for op_layer in self.op_layers:
                v_field = op_layer(v_field, graph, dt, edge_index_t)

            w_tilde = self.out_proj(v_field).squeeze(-1).transpose(1, 2)  # (B, Nt, N)
            # Exact elastic gate: w == 0 identically whenever z == 0!
            w_cur = (w_tilde * gate_t[:, :, None]) * graph.u_y_m
            if sweep > 0:
                picard_rel_diff = torch.linalg.norm(w_cur - w_prev) / torch.linalg.norm(w_cur).clamp_min(1e-8)
            w_prev = w_cur
            u_cur = u_lin + w_cur

        # Final member state consistent with u_raw
        hyst_final = self.member_hyst.integrate_members(
            u_cur, graph, h_e, dt,
            z_decimation=z_dec_use,
            n_substeps=n_sub_use,
            kp0=kp0_t,
            beta0=beta0_t,
        )
        u_raw = u_cur

        # 5. Raw (pre-projection) EOM residual & energy gap for online error indicator (Eqs. 19, 24)
        m_diag = torch.as_tensor(graph.story_masses_kg, device=device, dtype=dtype)
        C_t = torch.as_tensor(graph.C_L, device=device, dtype=dtype)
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
            graph, dt, include_pdelta=self.cfg.include_pdelta, v0=v0_t,
        )
        max_ei_raw = torch.max(torch.abs(eb_raw["E_I"]) + torch.abs(eb_raw["E_0"])[:, None], dim=1).values.clamp_min(1e-8)
        g_norm_raw = torch.max(torch.abs(eb_raw["gap"]), dim=1).values / max_ei_raw

        # 6. Stepwise differentiable energy-balance projection (Eq. 22, Prop. 3)
        if apply_projection:
            proj = energy_balance_projection(
                u_raw, accel, hyst_final["f_s"], hyst_final["E_S"], hyst_final["E_H"],
                graph, dt,
                include_pdelta=self.cfg.include_pdelta,
                idr_collapse_cap=self.cfg.idr_collapse_cap,
                v0=v0_t,
            )
            u_star = proj["u_star"]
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

        # 7. Structural EDPs & exact equilibrium residual drift f_s(u_res, z_end) = 0 (§2.4)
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

        # Exact equilibrium residual drift from final plastic rotation kappa_p_end
        B_mem_t = torch.as_tensor(graph.B_mem, device=device, dtype=dtype)
        k_bend_t = torch.as_tensor(graph.k_bend_mem, device=device, dtype=dtype)
        K_L_t = torch.as_tensor(graph.K_L, device=device, dtype=dtype)
        kp_end = hyst_final["kappa_p"][:, -1]                           # (B, E, 2)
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
        fallback_np = self.error_monitor.should_fallback(eta_np, dm_np)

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
            "fallback": torch.as_tensor(fallback_np, device=device, dtype=torch.bool),
            "E_I": proj["E_I"],
            "E_K": proj["E_K"],
            "E_D": proj["E_D"],
            "E_S": proj["E_S"],
            "E_H": proj["E_H"],
            "E_G": proj["E_G"],
            "gap_raw": eb_raw["gap"],
            "gap_plus": proj["gap_plus"],
            "egr_raw": g_norm_raw,
            "egr_post": proj["egr_post"],
            "max_rho": proj["max_rho"],
            "max_eps0_rel": proj["max_eps0_rel"],
            "min_dissipation": hyst_final["min_dissipation"],
            "y0": hyst_final["y0"],
            "picard_rel_diff": picard_rel_diff,
            "story_idr": story_idr,
            "max_idr": max_idr,
            "mu_d": mu_d,
            "collapsed": collapsed,
            "residual_idr": residual_idr,
            "peak_floor_accel_g": pfa_g,
            "base_shear_ratio": base_shear_ratio,
            "hysteretic_energy_ratio": proj["E_H"][:, -1] / graph.energy_scale(),
            "kappa_p": hyst_final["kappa_p"],
            "beta": hyst_final["beta"],
            "z_end": {
                "u0": u_star[:, -1],
                "v0": v_star[:, -1],
                "kappa_p0": hyst_final["kappa_p"][:, -1],
                "beta0": hyst_final["beta"][:, -1],
            },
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
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.to(dev)
    amp_on = bool(use_amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and amp_dtype == torch.float16))

    def _safe_nltha_pair(g: FrameStructureGraph, ag_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ref = frame_nltha_reference(g, ag_sub, dt, include_pdelta=model.cfg.include_pdelta)
        u_arr = np.asarray(ref["u"], dtype=np.float64)
        h_tot = max(float(np.sum(g.story_heights_arr)), 3.0)
        ok = np.isfinite(u_arr).all(axis=(1, 2)) & (np.max(np.abs(u_arr), axis=(1, 2)) < 0.25 * h_tot)
        if np.any(ok):
            return ag_sub[ok], u_arr[ok]
        # Dynamically unstable extreme-softening collapse at high PGA: scale down to pre-runaway regime
        ag_scaled = 0.35 * ag_sub
        ref2 = frame_nltha_reference(g, ag_scaled, dt, include_pdelta=model.cfg.include_pdelta)
        u2 = np.nan_to_num(np.asarray(ref2["u"], dtype=np.float64), nan=0.0, posinf=0.15 * h_tot, neginf=-0.15 * h_tot)
        return ag_scaled, np.clip(u2, -0.20 * h_tot, 0.20 * h_tot)

    # Precompute NLTHA reference responses for train & cal sets
    train_targets: list[tuple[FrameStructureGraph, torch.Tensor, torch.Tensor]] = []
    for g_idx, g in enumerate(train_graphs):
        rec_idx = rng.choice(len(train_records), size=min(int(records_per_graph), len(train_records)), replace=False)
        ag_ok, u_ok = _safe_nltha_pair(g, train_records[rec_idx])
        train_targets.append(
            (
                g,
                torch.tensor(ag_ok, dtype=torch.float32, device=dev),
                torch.tensor(u_ok, dtype=torch.float32, device=dev),
            )
        )

    cal_targets: list[tuple[FrameStructureGraph, torch.Tensor, torch.Tensor]] = []
    for g in cal_graphs:
        rec_idx = rng.choice(len(cal_records), size=min(int(records_per_graph), len(cal_records)), replace=False)
        ag_ok, u_ok = _safe_nltha_pair(g, cal_records[rec_idx])
        cal_targets.append(
            (
                g,
                torch.tensor(ag_ok, dtype=torch.float32, device=dev),
                torch.tensor(u_ok, dtype=torch.float32, device=dev),
            )
        )

    # Fit training modal descriptor distribution for Mahalanobis d_M
    model.error_monitor.fit_modal_distribution(train_graphs)

    opt = torch.optim.AdamW(model.parameters(), lr=min(float(lr), 1.5e-3), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1.2e-4)

    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    exact_finetune_epochs = 8 if (epochs >= 16 and model.cfg.causal_mode) else epochs
    exact_start_ep = max(0, epochs - exact_finetune_epochs)
    exact_stall_epochs = 0
    model.train()
    for ep in range(epochs):
        if ep < exact_start_ep:
            model._train_z_dec_override = 4
        else:
            if ep == exact_start_ep and exact_start_ep > 0:
                model.load_state_dict({k: v.to(dev) for k, v in best_state.items()}, strict=True)
                best_loss = float("inf")
            model._train_z_dec_override = None
        ep_losses, ep_rrmses, ep_mind = [], [], []
        order = rng.permutation(len(train_targets))
        for idx in order:
            g, ag_t, u_tgt = train_targets[int(idx)]
            # Train backbone with soft EOM + spectral + data loss (Fig. 5); hard energy projection applied at eval/cal
            opt.zero_grad()
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_on):
                out = model(g, ag_t, dt, apply_projection=False)
                loss, stats = model.compute_loss(out, u_tgt, g, dt)
            if not torch.isfinite(loss):
                continue
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                total_gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                if not bool(torch.isfinite(total_gn)):
                    opt.zero_grad()
                    continue
                opt.step()
            ep_losses.append(stats["loss"])
            ep_rrmses.append(stats["rrmse"])
            ep_mind.append(stats["min_dissipation"])
        sched.step()
        mean_ep_loss = float(np.mean(ep_losses)) if ep_losses else float("inf")
        mean_ep_rrmse = float(np.mean(ep_rrmses)) if ep_rrmses else 1.0
        min_ep_diss = float(np.min(ep_mind)) if ep_mind else 0.0
        prev_best = best_loss
        if mean_ep_loss < best_loss:
            best_loss = mean_ep_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep >= exact_start_ep and math.isfinite(prev_best) and (prev_best - mean_ep_loss) / max(abs(prev_best), 1e-6) < 0.0025:
                exact_stall_epochs += 1
            else:
                exact_stall_epochs = 0
        elif ep >= 2 and mean_ep_loss > best_loss * 1.05:
            # Elastic yield-gate dead-zone rollback: restore best state, clear stale AdamW momentum, and damp LR
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()}, strict=True)
            opt.state.clear()
            for pg in opt.param_groups:
                pg["lr"] = max(float(pg["lr"]) * 0.65, 1.0e-4)
            if ep >= exact_start_ep:
                exact_stall_epochs += 1
        elif ep >= exact_start_ep:
            exact_stall_epochs += 1
        phase_tag = "exact-dt" if ep >= exact_start_ep else "coarse-dt"
        history.append({
            "epoch": ep + 1,
            "phase": phase_tag,
            "loss": mean_ep_loss,
            "rrmse": mean_ep_rrmse,
            "best_loss": best_loss,
            "min_dissipation": min_ep_diss,
        })
        if (ep + 1) % 4 == 0 or ep == 0 or ep == exact_start_ep or (ep + 1) == epochs:
            print(
                f"    [SeisGNO:{phase_tag}] epoch {ep + 1}/{epochs} | loss={history[-1]['loss']:.4f} (best={best_loss:.4f}) | rrmse={history[-1]['rrmse']:.4f} | min_diss={history[-1]['min_dissipation']:.2e}",
                flush=True,
            )
        if ep >= exact_start_ep + 3 and exact_stall_epochs >= 4:
            print(f"    [SeisGNO] Early-converged at epoch {ep + 1}/{epochs} (best_loss={best_loss:.4f}).", flush=True)
            break

    model._train_z_dec_override = None
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()}, strict=True)

    # Calibrate online error indicator & conformalized monotone 8-knot quantile fit on disjoint cal_graphs!
    model.eval()
    r_cal, g_cal, dm_cal, err_cal, gid_cal = [], [], [], [], []
    with torch.no_grad():
        for g_idx, (g, ag_t, u_tgt) in enumerate(cal_targets):
            out = model(g, ag_t, dt, apply_projection=True)
            u_p = out["u_star"].detach().cpu().numpy()
            u_t = u_tgt.detach().cpu().numpy()
            for b in range(u_p.shape[0]):
                err_b = float(np.linalg.norm(u_p[b] - u_t[b]) / max(np.linalg.norm(u_t[b]), 1e-8))
                r_cal.append(float(out["r_norm_raw"][b].detach().cpu()))
                g_cal.append(float(out["g_norm_raw"][b].detach().cpu()))
                dm_cal.append(float(out["d_m"][b].detach().cpu()))
                err_cal.append(err_b)
                gid_cal.append(g_idx)

    cal_stats = model.error_monitor.calibrate(
        np.asarray(r_cal), np.asarray(g_cal), np.asarray(dm_cal), np.asarray(err_cal),
        refit_gamma=True, seed=seed, group_ids=np.asarray(gid_cal),
    )
    return {
        "history": history,
        "cal_stats": cal_stats,
        "cal_r_norm": np.asarray(r_cal),
        "cal_g_norm": np.asarray(g_cal),
        "cal_d_m": np.asarray(dm_cal),
        "cal_true_err": np.asarray(err_cal),
    }
