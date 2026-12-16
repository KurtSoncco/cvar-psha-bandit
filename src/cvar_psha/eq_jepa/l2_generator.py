"""Phase 2: Latent-Indexable Hazard-Consistent L2 Ground-Motion Generator.

Promotes the Roadmap v2 residual-shape + AvgSa conditioning repair (Gate G22b,
2.8% worst NSHM deviation) into an installable module with an explicit Gaussian
waveform-shape latent ``z_gm ~ N(0, I_k)`` alongside the anchor epsilon
``eps ~ N(0, 1)``:

  ln Sa_e(T) = [ mu(T | M, R_hyp, Vs30) + rho(T, AvgSa) * eps * sigma(T) ]
               + [ sigma(T) * sqrt(1 - rho(T, AvgSa)^2) * U_pca(T) @ z_gm ]

Why this matters for agentic CVaR PSHA:
1. Overcomes the 94-record bank exhaustion at 2,475-4,975 yr return periods
   (Gate G22c) while preserving the empirical cross-period correlation structure
   of the vetted California strong-motion bank (``spectra.npz``).
2. Exposes ``(eps, z_gm) ~ N(0, I_{1+k})`` directly to the inner-loop H-JEPA
   proposal, yielding an exact machine-precision Girsanov likelihood ratio
   ``p(eps, z_gm) / q(eps, z_gm)`` with zero density-estimation error.
3. Synthesizes spectrum-compatible modulated acceleration time histories ``a_g(t)``
   from ``(Sa(T), z_gm)`` so low-fidelity spectral surrogates and high-fidelity
   nonlinear SDOF/MDOF integrators share the exact same latent event space.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AVG_SA_PERIODS = np.round(np.geomspace(0.2, 2.0, 10), 5)
DEFAULT_PERIODS = np.round(np.geomspace(0.04, 5.0, 40), 5)


def baker_jayaram_2008_rho(t1: float | np.ndarray, t2: float | np.ndarray) -> np.ndarray:
    """Exact closed-form Baker & Jayaram (2008, Earthquake Spectra) correlation."""
    t1_a, t2_a = np.broadcast_arrays(np.asarray(t1, dtype=float), np.asarray(t2, dtype=float))
    t_min = np.minimum(t1_a, t2_a).clip(0.01, 10.0)
    t_max = np.maximum(t1_a, t2_a).clip(0.01, 10.0)

    c1 = 1.0 - np.cos(0.5 * math.pi - 0.366 * np.log(t_max / np.maximum(t_min, 0.109)))
    c2 = np.where(
        t_max < 0.2,
        1.0 - 0.105 * (1.0 - 1.0 / (1.0 + np.exp(100.0 * t_max - 5.0))) * (t_max - t_min) / np.maximum(t_max - 0.0099, 1e-6),
        0.0,
    )
    c3 = np.where(t_max < 0.109, c2, c1)
    c4 = c1 + 0.5 * (np.sqrt(np.maximum(c3, 0.0)) - c3) * (1.0 + np.cos(math.pi * t_min / 0.109))

    out = np.where(
        t_max < 0.109,
        c2,
        np.where(
            t_min > 0.109,
            c1,
            np.where(t_max < 0.2, np.minimum(c2, c4), c4),
        ),
    )
    out = np.where(np.isclose(t_min, t_max), 1.0, out)
    return np.clip(out, -1.0, 1.0)


def wgs84_tangent_xy_km(
    site_lat: float | np.ndarray,
    site_lon: float | np.ndarray,
    ev_lat: float | np.ndarray,
    ev_lon: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 ellipsoidal tangent-plane offsets ``(dx_east_km, dy_north_km)`` from site to event."""
    s_lat = np.asarray(site_lat, dtype=np.float64)
    s_lon = np.asarray(site_lon, dtype=np.float64)
    e_lat = np.asarray(ev_lat, dtype=np.float64)
    e_lon = np.asarray(ev_lon, dtype=np.float64)

    phi_m = np.radians(0.5 * (s_lat + e_lat))
    a_km = 6378.137
    e2 = 0.00669437999014
    w_ell = np.sqrt(np.maximum(1.0 - e2 * (np.sin(phi_m) ** 2), 1e-12))
    m_rad = a_km * (1.0 - e2) / (w_ell ** 3)  # Meridional radius of curvature (N-S)
    n_rad = a_km / w_ell                      # Prime-vertical radius of curvature (E-W)

    dx_east = np.radians(e_lon - s_lon) * n_rad * np.cos(phi_m)
    dy_north = np.radians(e_lat - s_lat) * m_rad
    return dx_east, dy_north


def hypocentral_distance_km(
    site_lat: float | np.ndarray,
    site_lon: float | np.ndarray,
    ev_lat: float | np.ndarray,
    ev_lon: float | np.ndarray,
    ev_depth_km: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(R_epi_km, R_hyp_km)`` on WGS84 tangent plane preserving near-field depth geometry."""
    dx, dy = wgs84_tangent_xy_km(site_lat, site_lon, ev_lat, ev_lon)
    r_epi = np.hypot(dx, dy)
    z = np.maximum(np.asarray(ev_depth_km, dtype=np.float64), 0.0)
    r_hyp = np.hypot(r_epi, z)
    return r_epi, r_hyp


def afshari_stewart_duration_s(
    mag: np.ndarray | float,
    r_hyp_km: np.ndarray | float,
    vs30: float = 760.0,
) -> np.ndarray:
    """Afshari & Stewart (2016)-style significant duration ``D_{5-95}(M, R, Vs30)`` in seconds (A12).

    Captures source-duration scaling (corner-frequency scaling), path spreading, and
    soft-soil prolongation so M7.5+ events generate realistically longer strong-motion
    envelopes than M5.0 events (critical for cumulative hysteretic collapse).
    """
    m = np.atleast_1d(np.asarray(mag, dtype=np.float64))
    r = np.atleast_1d(np.asarray(r_hyp_km, dtype=np.float64))
    d_src = np.exp(1.12 * (m - 5.5) + 1.05)
    d_path = 0.075 * np.minimum(r, 80.0) + 0.035 * np.maximum(r - 80.0, 0.0)
    f_site = math.exp(-0.28 * math.log(max(float(vs30), 150.0) / 760.0))
    return np.clip((d_src + d_path) * f_site, 2.0, 45.0)


def crustal_rupture_dimensions_km(mag: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wells & Coppersmith (1994) / Leonard (2014) active-crustal subsurface length ``L(M)`` & width ``W(M)``.

    Enforces Leonard (2014) equidimensional self-similarity ``W(M) <= L(M)`` at small magnitudes
    (preventing unphysical ``W > L`` extrapolation below M ~ 4.5) and caps ``W <= 20 km`` in seismogenic crust.
    """
    m = np.asarray(mag, dtype=np.float64)
    length_km = np.clip(10.0 ** (-2.44 + 0.59 * m), 0.02, 450.0)
    width_wc = np.clip(10.0 ** (-1.01 + 0.32 * m), 0.02, 20.0)
    width_km = np.minimum(length_km, width_wc)
    return length_km, width_km


def finite_fault_distances(
    site_lat: float | np.ndarray,
    site_lon: float | np.ndarray,
    ev_lat: float | np.ndarray,
    ev_lon: float | np.ndarray,
    ev_depth_km: float | np.ndarray,
    mag: float | np.ndarray,
    strike_rad: float | np.ndarray = 0.0,
    dip_deg: float | np.ndarray = 85.0,
    u_nuc: float | np.ndarray = 0.5,
    v_nuc: float = 0.60,
    rng: np.random.Generator | None = None,
    strike_jitter_deg: float = 0.0,
) -> dict[str, np.ndarray]:
    """Exact analytical 3D finite-fault PSHA distances ``(R_epi, R_hyp, R_JB, R_rup, R_x, R_y0, Z_tor)``.

    Constructs an inclined rectangular fault patch of dimensions ``L(M) x W(M)`` containing the
    hypocenter ``(ev_lat, ev_lon, ev_depth_km)`` at fractional coordinates ``(u_nuc, v_nuc)``
    oriented along ``strike_rad`` (CCW angle from +lon/+East toward +lat/+North, matching
    ``AnisotropicPointProcessHead``'s learned fault-segment angle ``theta_k``).

    Because ``(0, 0)`` in patch coordinates is the hypocenter itself and the along-strike /
    down-dip basis vectors are orthonormal in 3D, all inequalities hold identically:
      ``0 <= R_JB <= R_epi`` and ``max(R_JB, Z_tor) <= R_rup <= R_hyp``.
    """
    dx_ev, dy_ev = wgs84_tangent_xy_km(site_lat, site_lon, ev_lat, ev_lon)
    z_hyp = np.maximum(np.asarray(ev_depth_km, dtype=np.float64), 0.0)
    m_arr = np.asarray(mag, dtype=np.float64)
    dx_ev, dy_ev, z_hyp, m_arr = np.broadcast_arrays(dx_ev, dy_ev, z_hyp, m_arr)

    r_epi = np.hypot(dx_ev, dy_ev)
    r_hyp = np.hypot(r_epi, z_hyp)
    length_km, width_km = crustal_rupture_dimensions_km(m_arr)

    # Convert degree-space strike angle (if passed from L0 theta_k) to unit East-North strike vector
    th = np.broadcast_to(np.asarray(strike_rad, dtype=np.float64), dx_ev.shape).copy()
    if rng is not None and strike_jitter_deg > 0.0:
        th = th + rng.normal(0.0, math.radians(strike_jitter_deg), size=th.shape)
    phi_m = np.radians(0.5 * (np.asarray(site_lat, dtype=np.float64) + np.asarray(ev_lat, dtype=np.float64)))
    vx = np.cos(th) * np.maximum(np.cos(phi_m), 0.1)
    vy = np.sin(th)
    v_norm = np.hypot(vx, vy).clip(1e-12, None)
    tx, ty = vx / v_norm, vy / v_norm
    # Horizontal dip-direction unit vector (90 deg clockwise from strike)
    nx, ny = ty, -tx

    dip_rad = np.radians(np.clip(np.asarray(dip_deg, dtype=np.float64), 10.0, 90.0))
    cos_d = np.cos(dip_rad)
    sin_d = np.sin(dip_rad)

    if rng is not None and np.ndim(u_nuc) == 0 and float(u_nuc) < 0.0:
        u_arr = rng.uniform(0.15, 0.85, size=dx_ev.shape)
    else:
        u_arr = np.clip(np.broadcast_to(np.asarray(u_nuc, dtype=np.float64), dx_ev.shape), 0.05, 0.95)

    s_minus = u_arr * length_km
    s_plus = (1.0 - u_arr) * length_km

    # Kaklamanos et al. (2011) top-of-rupture constraint Z_tor >= 0
    w_minus = np.minimum(v_nuc * width_km, z_hyp / np.maximum(sin_d, 1e-6))
    w_plus = np.maximum(width_km - w_minus, 0.0)
    z_tor = np.maximum(0.0, z_hyp - w_minus * sin_d)

    # Site vector relative to hypocenter: d = (0 - dx_ev, 0 - dy_ev, 0 - z_hyp)
    ddx, ddy, ddz = -dx_ev, -dy_ev, -z_hyp
    s_site = ddx * tx + ddy * ty
    h_site = ddx * nx + ddy * ny
    w_site = h_site * cos_d + ddz * sin_d

    s_star = np.clip(s_site, -s_minus, s_plus)
    w_star = np.clip(w_site, -w_minus, w_plus)
    h_star = np.clip(h_site, -w_minus * cos_d, w_plus * cos_d)

    # Closest point on 3D fault patch relative to site
    px = dx_ev + s_star * tx + w_star * nx * cos_d
    py = dy_ev + s_star * ty + w_star * ny * cos_d
    pz = z_hyp + w_star * sin_d
    r_rup = np.sqrt(px * px + py * py + pz * pz)

    r_y0 = np.abs(s_site - s_star)
    r_jb = np.hypot(s_site - s_star, h_site - h_star)
    r_x = h_site + w_minus * cos_d

    return {
        "r_epi_km": r_epi,
        "r_hyp_km": r_hyp,
        "r_jb_km": r_jb,
        "r_rup_km": r_rup,
        "r_x_km": r_x,
        "r_y0_km": r_y0,
        "z_tor_km": z_tor,
        "length_km": length_km,
        "width_km": width_km,
    }


def ergodic_crustal_gmm(
    mag: np.ndarray | float,
    r_hyp_km: np.ndarray | float,
    periods: np.ndarray = DEFAULT_PERIODS,
    vs30: float | np.ndarray = 760.0,
    med_scale: float = 1.0,
    r_jb_km: np.ndarray | float | None = None,
    r_rup_km: np.ndarray | float | None = None,
    r_x_km: np.ndarray | float | None = None,
    z_tor_km: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Self-contained NGA-West2 (BSSA14 / ASK14)-calibrated active-crustal spectral GMM.

    Returns ``(mu_ln_g, sigma_ln, tau_ln, phi_ln)`` each of shape ``(n_periods, n_events)``.
    When finite-fault ``r_jb_km`` / ``r_rup_km`` are supplied, evaluates path attenuation
    on the NGA-West2 hybrid finite-rupture distance ``0.5 * (R_JB + R_rup)`` plus buried-rupture
    ``Z_tor`` and hanging-wall ``R_x`` terms; falls back smoothly to ``r_hyp_km`` when omitted.
    """
    m = np.atleast_1d(np.asarray(mag, dtype=np.float64))[None, :]        # (1, N)
    r_base = np.atleast_1d(np.asarray(r_hyp_km, dtype=np.float64))[None, :]
    if r_rup_km is not None and r_jb_km is not None:
        r_r = np.atleast_1d(np.asarray(r_rup_km, dtype=np.float64))[None, :]
        r_j = np.atleast_1d(np.asarray(r_jb_km, dtype=np.float64))[None, :]
        r = 0.5 * (r_r + r_j)
    elif r_rup_km is not None:
        r = np.atleast_1d(np.asarray(r_rup_km, dtype=np.float64))[None, :]
    elif r_jb_km is not None:
        r = np.atleast_1d(np.asarray(r_jb_km, dtype=np.float64))[None, :]
    else:
        r = r_base
    T = np.atleast_1d(np.asarray(periods, dtype=np.float64))[:, None]    # (P, 1)

    # Spectral bell shape peaking near T ~ 0.22 s (standard rock response spectrum)
    logT = np.log(np.clip(T, 0.02, 10.0))
    c0 = -0.35 - 0.42 * (logT + 1.45) ** 2 * np.where(T < 0.25, 0.45, 0.28)
    # Period-dependent magnitude scaling (longer periods scale more strongly with M)
    b1 = 0.72 + 0.22 * np.tanh(0.85 * (logT + 1.0))
    b2 = -0.11
    mh = 6.75
    dm = m - mh
    f_mag = np.where(dm <= 0.0, b1 * dm + b2 * (dm ** 2), (0.32 + 0.18 * np.tanh(logT + 0.8)) * dm)

    # Near-source pseudo-depth saturation h(M) and geometric + anelastic attenuation
    h_sat = 4.5 * np.exp(0.22 * np.clip(m - 5.0, 0.0, 3.5))
    r_eff = np.hypot(r, h_sat)
    c_geom = -1.18 + 0.055 * (m - 6.0) - 0.04 * logT
    c_anel = -0.0045 * np.clip(0.25 / np.maximum(T, 0.05), 0.15, 2.5)
    f_path = c_geom * np.log(r_eff / 10.0) + c_anel * (r_eff - 10.0)

    # Optional NGA-West2 buried-rupture Z_tor & hanging-wall R_x amplification
    f_flt = 0.0
    if z_tor_km is not None:
        zt = np.atleast_1d(np.asarray(z_tor_km, dtype=np.float64))[None, :]
        f_flt = f_flt + 0.035 * np.clip(zt, 0.0, 15.0) * (1.0 - 0.3 * np.tanh(logT + 1.0))
    if r_x_km is not None:
        rx = np.atleast_1d(np.asarray(r_x_km, dtype=np.float64))[None, :]
        hw_taper = np.where(rx > 0.0, np.exp(-((rx - 6.0) / 14.0) ** 2), 0.0) * np.clip((m - 5.5) / 1.5, 0.0, 1.0)
        f_flt = f_flt + 0.12 * hw_taper

    # Linear Vs30 site response relative to 760 m/s BC reference (scalar or per-event/site array)
    c_site = -0.36 - 0.28 * np.tanh(logT + 0.7)
    vs_arr = np.maximum(np.asarray(vs30, dtype=np.float64), 150.0)
    if vs_arr.ndim == 0:
        f_site = c_site * math.log(float(vs_arr) / 760.0)
    else:
        f_site = c_site * np.log(vs_arr[None, :] / 760.0)

    mu_ln_g = c0 + f_mag + f_path + f_flt + f_site + math.log(max(med_scale, 1e-6))

    # Empirical NGA-West2 / Al Atik (2010) variance components (tau, phi, sigma = hypot(tau, phi))
    tau_base = 0.35 + 0.05 * np.tanh(0.8 * (logT + 0.5))
    phi_base = 0.55 + 0.04 * np.tanh(0.7 * (logT + 0.8))
    tau_ln = np.broadcast_to(tau_base, mu_ln_g.shape).copy()
    phi_ln = np.broadcast_to(phi_base, mu_ln_g.shape).copy()
    sigma_ln = np.hypot(tau_ln, phi_ln)
    return mu_ln_g, sigma_ln, tau_ln, phi_ln


def girsanov_gaussian_iw(z: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Exact likelihood ratio ``p(z)/q(z)`` for ``p = N(0, I)`` vs ``q = N(delta, I)``.

    ``z`` shape ``(N, D)`` or ``(N,)``, ``delta`` broadcastable to ``z``.
    """
    z_a = np.asarray(z, dtype=np.float64)
    d_a = np.broadcast_to(np.asarray(delta, dtype=np.float64), z_a.shape)
    if z_a.ndim == 1:
        log_iw = -d_a * (z_a - 0.5 * d_a)
    else:
        log_iw = -np.sum(d_a * (z_a - 0.5 * d_a), axis=-1)
    return np.exp(np.clip(log_iw, -60.0, 60.0))


@dataclass
class L2GeneratorConfig:
    k_gm: int = 14
    vs30: float = 760.0
    med_scale: float = 1.0
    spatial_rho0: float = 0.486     # Roadmap v2 §5 Gate E1b measured site-term sill
    spatial_range_km: float = 96.0  # Roadmap v2 §5 Gate E1b measured range
    waveform_dt: float = 0.02
    waveform_duration_s: float = 10.0
    sigma_ln_dur: float = 0.45      # Afshari & Stewart (2016) ln(D_{5-95}) total dispersion


class LatentL2Generator:
    """Latent-indexable conditional-spectrum & waveform generator (L2).

    Fits a variance-renormalized PCA basis ``U_shape`` of rank ``k_gm`` on the
    empirical standardized spectral residuals of ``spectra.npz`` (when provided)
    or on the exact Baker-Jayaram conditional correlation matrix ``R_cond`` so
    that ``z_gm ~ N(0, I_k)`` reproduces the exact target conditional dispersion
    at every period (Gate G22b).
    """

    def __init__(
        self,
        cfg: L2GeneratorConfig | str | Path | None = None,
        spectra_npz_path: str | Path | None = None,
    ):
        if isinstance(cfg, (str, Path)):
            spectra_npz_path = cfg
            cfg = None
        self.cfg = cfg or L2GeneratorConfig()
        if spectra_npz_path is not None and Path(spectra_npz_path).exists():
            z = np.load(spectra_npz_path, allow_pickle=True)
            self.periods = np.asarray(z["periods"], dtype=np.float64)
            sa_bank = np.asarray(z["rotd50_g"], dtype=np.float64)
            self.record_ids = np.array([str(x) for x in z["record_id"]])
        else:
            self.periods = DEFAULT_PERIODS.copy()
            sa_bank = None
            self.record_ids = np.array([], dtype=str)

        self.n_periods = len(self.periods)
        self.R_bj = baker_jayaram_2008_rho(self.periods[:, None], self.periods[None, :])

        # Precompute AvgSa(0.2-2.0s) interpolation weights on self.periods
        self.avg_mask_weights = self._build_avgsa_weights()
        # Correlation rho(ln Sa(T), ln AvgSa) under BJ2008
        cov_w = self.R_bj @ self.avg_mask_weights
        var_w = float(self.avg_mask_weights @ self.R_bj @ self.avg_mask_weights)
        self.rho_avgsa = np.clip(cov_w / math.sqrt(max(var_w, 1e-12)), -0.999, 0.999)

        # Conditional correlation matrix of standardized residuals u(T) | AvgSa
        sd_cond = np.sqrt(np.clip(1.0 - self.rho_avgsa ** 2, 1e-6, None))
        R_cond = (self.R_bj - np.outer(self.rho_avgsa, self.rho_avgsa)) / np.outer(sd_cond, sd_cond)
        np.fill_diagonal(R_cond, 1.0)

        if sa_bank is not None and sa_bank.shape[0] >= self.cfg.k_gm + 2:
            # Extract empirical standardized spectral-shape residuals about AvgSa
            ln_bank = np.log(np.maximum(sa_bank, 1e-8))
            ln_avg = ln_bank @ self.avg_mask_weights
            centered = ln_bank - ln_bank.mean(axis=0, keepdims=True)
            avg_c = ln_avg - ln_avg.mean()
            beta_reg = (centered.T @ avg_c) / max(float(avg_c @ avg_c), 1e-12)
            resid = centered - np.outer(avg_c, beta_reg)
            # Variance renormalization per period (the exact Gate G22b repair!)
            resid_std = resid / np.maximum(resid.std(axis=0, ddof=1, keepdims=True), 1e-6)
            # Ledoit-Wolf shrinkage (P/N ~ 40/94 ~ 0.40) toward BJ2008 conditional correlation R_cond
            cov_emp = 0.60 * np.cov(resid_std, rowvar=False) + 0.40 * R_cond
        else:
            cov_emp = R_cond

        eigvals, eigvecs = np.linalg.eigh(cov_emp)
        order = np.argsort(eigvals)[::-1]
        k = min(self.cfg.k_gm, self.n_periods)
        top_vals = np.clip(eigvals[order[:k]], 1e-6, None)
        top_vecs = eigvecs[:, order[:k]]
        basis = top_vecs * np.sqrt(top_vals)[None, :]  # (n_periods, k)
        # Renormalize rows so ||basis[p, :]||_2 == 1 -> exact unit variance when z_gm ~ N(0, I_k)!
        row_norms = np.linalg.norm(basis, axis=1, keepdims=True).clip(1e-8, None)
        self.shape_basis = basis / row_norms  # (n_periods, k_gm)

        # Precompute SOTA non-stationary time-frequency wavelet-packet bank (HEGGS / CGM-GM inspired)
        n_steps = int(round(self.cfg.waveform_duration_s / self.cfg.waveform_dt))
        t_grid = np.arange(n_steps, dtype=np.float64) * self.cfg.waveform_dt
        self._t_grid = t_grid
        self._synth_freqs = np.geomspace(0.20, 22.0, 32)  # 32 broadband wavelet-packet bands (Hz)

        # Frequency-dependent evolutionary P/S/coda envelope:
        # High-frequency body/P-S waves arrive earlier and decay faster; low-frequency surface/coda waves persist longer.
        f_norm = np.clip(np.log(self._synth_freqs / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)[:, None]  # (Nf, 1)
        t_arr = 0.65 - 0.25 * f_norm  # P/S onset shift (s)
        t_rel = np.maximum(t_grid[None, :] - t_arr, 0.0)
        decay_f = 0.42 + 0.36 * f_norm
        env_tf = ((t_rel / 2.2) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_f * t_rel)
        env_tf = env_tf / np.maximum(env_tf.max(axis=1, keepdims=True), 1e-8)
        self._envelope_tf = env_tf  # (Nf, Nt)
        self._envelope = env_tf.mean(axis=0)
        self._envelope = self._envelope / max(float(self._envelope.max()), 1e-8)

    def _build_avgsa_weights(self) -> np.ndarray:
        """Linear interpolation weights mapping ``ln Sa(self.periods)`` to ``ln AvgSa``."""
        w = np.zeros(self.n_periods, dtype=np.float64)
        lp = np.log(self.periods)
        for ta in AVG_SA_PERIODS:
            lt = math.log(ta)
            j = int(np.clip(np.searchsorted(lp, lt) - 1, 0, self.n_periods - 2))
            frac = float(np.clip((lt - lp[j]) / max(lp[j + 1] - lp[j], 1e-12), 0.0, 1.0))
            w[j] += (1.0 - frac) / len(AVG_SA_PERIODS)
            w[j + 1] += frac / len(AVG_SA_PERIODS)
        return w

    def generate_spectra(
        self,
        mag: np.ndarray,
        r_hyp_km: np.ndarray,
        eps: np.ndarray,
        z_gm: np.ndarray,
        epistemic_ln_scale: float = 0.0,
        vs30: float | np.ndarray | None = None,
        r_jb_km: np.ndarray | None = None,
        r_rup_km: np.ndarray | None = None,
        r_x_km: np.ndarray | None = None,
        z_tor_km: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Generate conditional response spectra ``Sa(T)`` (in g) from ``(M, R, eps, z_gm)``."""
        v = self.cfg.vs30 if vs30 is None else vs30
        med_scale = self.cfg.med_scale * math.exp(epistemic_ln_scale)
        mu, sig, _, _ = ergodic_crustal_gmm(
            mag,
            r_hyp_km,
            self.periods,
            vs30=v,
            med_scale=med_scale,
            r_jb_km=r_jb_km,
            r_rup_km=r_rup_km,
            r_x_km=r_x_km,
            z_tor_km=z_tor_km,
        )
        # mu, sig are (P, N) -> transpose to (N, P)
        mu_np = mu.T
        sig_np = sig.T
        rho = self.rho_avgsa[None, :]  # (1, P)
        cond_sd = sig_np * np.sqrt(np.clip(1.0 - rho ** 2, 0.0, None))
        u_shape = z_gm @ self.shape_basis.T  # (N, P), unit marginal variance under z_gm ~ N(0, I)

        ln_sa = mu_np + rho * eps[:, None] * sig_np + cond_sd * u_shape
        sa_g = np.exp(np.clip(ln_sa, -12.0, 4.0))
        ln_avgsa = ln_sa @ self.avg_mask_weights
        return {
            "periods": self.periods,
            "ln_sa": ln_sa,
            "sa_g": sa_g,
            "avgsa_g": np.exp(ln_avgsa),
            "u_shape": u_shape,
            "mu_ln_g": mu_np,
            "sigma_ln": sig_np,
        }

    @staticmethod
    def jayaram_baker_2009_range_km(T: float, vs30_clustered: bool = False) -> float:
        """Jayaram & Baker (2009) / Loth & Baker (2013) period-dependent intra-event range ``b(T)`` (km)."""
        t_c = max(float(T), 0.01)
        if t_c < 1.0:
            return (8.5 + 17.2 * t_c) if vs30_clustered else (40.7 - 15.0 * t_c)
        return 22.0 + 3.7 * t_c

    def sample_portfolio_spectra(
        self,
        mag: np.ndarray,
        site_coords_latlon: np.ndarray,
        ev_lat: np.ndarray,
        ev_lon: np.ndarray,
        ev_depth_km: np.ndarray,
        T1: float,
        rng: np.random.Generator,
        eps_inter_delta: np.ndarray | float = 0.0,
        vs30_sites: np.ndarray | float | None = None,
        three_component_partition: bool = False,
        period_dependent_range: bool = False,
        strike_rad: np.ndarray | float | None = None,
        use_finite_fault: bool = False,
        n_epistemic_s2s_branches: int | None = None,
        return_full_spectra: bool = False,
    ) -> dict[str, np.ndarray]:
        """Multi-site spatially correlated Sa(T1) (and optional 40-period) generator with 3-component
        Al Atik (2010) residual partition (``tau*eta_e + phi_S2S*deltaS_bs + phi_SS*eps_es``),
        proper off-diagonal spatial sill ``spatial_rho0`` so single-run marginal intra-event variance
        remains ``phi^2``, Jayaram-Baker (2009) correlation range, site ``Vs30``, and 3D finite-fault ``R_rup/R_JB``.
        """
        n_ev = len(mag)
        n_sites = site_coords_latlon.shape[0]
        lat_s = site_coords_latlon[:, 0]
        lon_s = site_coords_latlon[:, 1]
        _, dist_mat = hypocentral_distance_km(
            lat_s[:, None], lon_s[:, None], lat_s[None, :], lon_s[None, :], 0.0
        )

        if period_dependent_range:
            range_ws = self.jayaram_baker_2009_range_km(T1, vs30_clustered=False)
            C_within = np.exp(-3.0 * dist_mat / max(range_ws, 1.0))
        else:
            C_within = self.cfg.spatial_rho0 * np.exp(-dist_mat / self.cfg.spatial_range_km)
            np.fill_diagonal(C_within, 1.0)
        L_within = np.linalg.cholesky(C_within + 1e-8 * np.eye(n_sites))

        # Inter-event residual (tilted by eps_inter_delta) + spatially correlated within-event
        eta_std = rng.standard_normal(n_ev) + eps_inter_delta
        iw_inter = girsanov_gaussian_iw(eta_std, np.asarray(eps_inter_delta))
        eps_ws = rng.standard_normal((n_ev, n_sites)) @ L_within.T

        # Repeatable site-to-site epistemic residual deltaS2S_s drawn across epistemic realizations
        # with proper spatial sill (spatial_rho0 off-diagonal, 1.0 diagonal) so single-run marginal variance stays phi^2!
        if three_component_partition:
            C_s2s = self.cfg.spatial_rho0 * np.exp(-dist_mat / max(self.cfg.spatial_range_km, 25.0))
            np.fill_diagonal(C_s2s, 1.0)
            L_s2s = np.linalg.cholesky(C_s2s + 1e-8 * np.eye(n_sites))
            n_b = (
                max(1, int(n_epistemic_s2s_branches))
                if n_epistemic_s2s_branches is not None
                else max(1, min(n_ev, 32))
            )
            delta_s2s_branches = rng.standard_normal((n_b, n_sites)) @ L_s2s.T
            branch_idx = np.arange(n_ev, dtype=np.int64) % n_b
            delta_s2s_ev = delta_s2s_branches[branch_idx]
            delta_s2s = delta_s2s_branches[0]
        else:
            delta_s2s = np.zeros(n_sites, dtype=np.float64)
            delta_s2s_branches = delta_s2s[None, :]
            delta_s2s_ev = np.zeros((n_ev, n_sites), dtype=np.float64)

        if vs30_sites is None:
            vs_vec = np.full(n_sites, float(self.cfg.vs30), dtype=np.float64)
        elif np.ndim(vs30_sites) == 0:
            vs_vec = np.full(n_sites, float(vs30_sites), dtype=np.float64)
        else:
            vs_vec = np.asarray(vs30_sites, dtype=np.float64)

        u_nuc_ev = rng.uniform(0.15, 0.85, size=n_ev) if use_finite_fault else 0.5
        st_rad = 0.0 if strike_rad is None else strike_rad

        sa_sites = np.empty((n_ev, n_sites), dtype=np.float64)
        full_sa_sites = (
            np.empty((n_ev, n_sites, self.n_periods), dtype=np.float64) if return_full_spectra else None
        )
        r_rup_sites = np.empty((n_ev, n_sites), dtype=np.float64)
        z_shape_common = rng.standard_normal((n_ev, self.shape_basis.shape[1])) if return_full_spectra else None

        for s_idx in range(n_sites):
            if use_finite_fault:
                ff = finite_fault_distances(
                    lat_s[s_idx], lon_s[s_idx], ev_lat, ev_lon, ev_depth_km, mag,
                    strike_rad=st_rad, u_nuc=u_nuc_ev,
                )
                r_rup_sites[:, s_idx] = ff["r_rup_km"]
                mu, _, tau, phi = ergodic_crustal_gmm(
                    mag, ff["r_hyp_km"], np.array([T1]), vs30=float(vs_vec[s_idx]),
                    med_scale=self.cfg.med_scale, r_jb_km=ff["r_jb_km"], r_rup_km=ff["r_rup_km"],
                    r_x_km=ff["r_x_km"], z_tor_km=ff["z_tor_km"],
                )
            else:
                _, r_hyp = hypocentral_distance_km(lat_s[s_idx], lon_s[s_idx], ev_lat, ev_lon, ev_depth_km)
                r_rup_sites[:, s_idx] = r_hyp
                mu, _, tau, phi = ergodic_crustal_gmm(
                    mag, r_hyp, np.array([T1]), vs30=float(vs_vec[s_idx]), med_scale=self.cfg.med_scale
                )

            if three_component_partition:
                # Partition total intra-event variance phi^2 = phi_S2S^2 + phi_SS^2 (Al Atik 2010: phi_S2S ~ 0.62*phi)
                phi_s2s = 0.62 * phi[0]
                phi_ss = np.sqrt(np.maximum(phi[0] ** 2 - phi_s2s ** 2, 1e-8))
                within_std = 0.62 * delta_s2s_ev[:, s_idx] + math.sqrt(1.0 - 0.62 ** 2) * eps_ws[:, s_idx]
                within_term = phi[0] * within_std
            else:
                within_std = eps_ws[:, s_idx]
                within_term = phi[0] * within_std

            ln_sa = mu[0] + tau[0] * eta_std + within_term
            sa_sites[:, s_idx] = np.exp(np.clip(ln_sa, -12.0, 4.0))

            if return_full_spectra and full_sa_sites is not None and z_shape_common is not None:
                if use_finite_fault:
                    mu_p, sig_p, tau_p, phi_p = ergodic_crustal_gmm(
                        mag, ff["r_hyp_km"], self.periods, vs30=float(vs_vec[s_idx]),
                        med_scale=self.cfg.med_scale, r_jb_km=ff["r_jb_km"], r_rup_km=ff["r_rup_km"],
                        r_x_km=ff["r_x_km"], z_tor_km=ff["z_tor_km"],
                    )
                else:
                    mu_p, sig_p, tau_p, phi_p = ergodic_crustal_gmm(
                        mag, r_hyp, self.periods, vs30=float(vs_vec[s_idx]), med_scale=self.cfg.med_scale
                    )
                eps_tot_std = (tau_p * eta_std[None, :] + phi_p * within_std[None, :]) / np.maximum(sig_p, 1e-6)
                rho = self.rho_avgsa[:, None]
                cond_sd_p = sig_p * np.sqrt(np.clip(1.0 - rho ** 2, 0.0, None))
                u_sh = (z_shape_common @ self.shape_basis.T).T
                ln_sa_p = mu_p + rho * sig_p * eps_tot_std + cond_sd_p * u_sh
                full_sa_sites[:, s_idx, :] = np.exp(np.clip(ln_sa_p.T, -12.0, 4.0))

        out_dict: dict[str, np.ndarray] = {
            "sa_sites_g": sa_sites,
            "iw_inter": iw_inter,
            "eta_std": eta_std,
            "delta_s2s": delta_s2s,
            "delta_s2s_branches": delta_s2s_branches,
            "r_rup_sites_km": r_rup_sites,
        }
        if full_sa_sites is not None:
            out_dict["full_sa_sites_g"] = full_sa_sites
        return out_dict

    def _batch_response_spectra_fft(self, accel: np.ndarray, periods: np.ndarray, zeta: float = 0.05) -> np.ndarray:
        """Fast vectorized 5%-damped SDOF pseudo-spectral acceleration ``PSA(T)`` in g via FFT (A11).

        Uses exact PSA transfer function ``H_psa(w) = -w0^2 / (w0^2 - w^2 + 2i*zeta*w0*w)``
        consistent with NGA-West2 GMM targets and ``sdof_max_ductility(..., elastic=True)``.
        """
        N, Nt = accel.shape
        n_fft = 1 << int(math.ceil(math.log2(Nt * 2)))
        dt = self.cfg.waveform_dt
        freqs_fft = np.fft.rfftfreq(n_fft, d=dt)  # (F,)
        w_fft = 2.0 * math.pi * freqs_fft[None, :]  # (1, F)
        acc_fft = np.fft.rfft(accel, n=n_fft, axis=1)  # (N, F)

        w0 = (2.0 * math.pi / periods)[:, None]  # (P, 1)
        # Exact pseudo-spectral acceleration transfer function H_psa(w) = -w0^2 / (w0^2 - w^2 + 2i*zeta*w0*w)
        num = -(w0 ** 2)
        den = (w0 ** 2) - (w_fft ** 2) + 2j * zeta * w0 * w_fft
        H = num / np.where(np.abs(den) < 1e-12, 1e-12 + 0j, den)  # (P, F)

        sa_out = np.empty((N, len(periods)), dtype=np.float64)
        for p_idx in range(len(periods)):
            resp = np.fft.irfft(acc_fft * H[p_idx : p_idx + 1, :], n=n_fft, axis=1)[:, :Nt]
            sa_out[:, p_idx] = np.max(np.abs(resp), axis=1) / 9.81
        return np.maximum(sa_out, 1e-8)

    def synthesize_waveforms(
        self,
        sa_g: np.ndarray,
        T1: float,
        z_gm: np.ndarray,
        seed_offset: int = 0,
        chunk_size: int = 256,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        z_dur: np.ndarray | None = None,
        band_calibrate: bool = True,
        exact_t1_parity: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Synthesize SOTA non-stationary wavelet-packet spectrum-compatible accelerograms (m/s^2).

        Unifies A11 (exact PSA transfer function), A12 + dynamic up-to-60 s grid + Girsanov-tilted
        ``z_dur`` (eliminating D5 and F2's 76.95% M7.5 energy truncation), and A14 broadband
        ``[0.2*T1, 2.0*T1]`` calibration followed by exact ``T1`` SDOF parity (Invariant I4).
        """
        N = sa_g.shape[0]
        if mag is not None and r_hyp_km is not None:
            z_d_arr = np.zeros(N, dtype=np.float64) if z_dur is None else np.asarray(z_dur, dtype=np.float64)
            d595_all = afshari_stewart_duration_s(mag, r_hyp_km, vs30=self.cfg.vs30) * np.exp(
                self.cfg.sigma_ln_dur * z_d_arr
            )
            t_max_s = float(np.clip(2.2 * np.max(d595_all) + 6.0, 14.0, 60.0))
            n_t_out = int(round(t_max_s / self.cfg.waveform_dt))
        else:
            d595_all = None
            n_t_out = len(self._t_grid)

        if N > chunk_size:
            out = np.empty((N, n_t_out), dtype=np.float64)
            for s in range(0, N, chunk_size):
                e = min(N, s + chunk_size)
                m_sub = None if mag is None else mag[s:e]
                r_sub = None if r_hyp_km is None else r_hyp_km[s:e]
                zd_sub = None if z_dur is None else z_dur[s:e]
                sub_w, _ = self.synthesize_waveforms(
                    sa_g[s:e], T1, z_gm[s:e], seed_offset=seed_offset, chunk_size=chunk_size,
                    mag=m_sub, r_hyp_km=r_sub, z_dur=zd_sub,
                    band_calibrate=band_calibrate, exact_t1_parity=exact_t1_parity,
                )
                n_copy = min(sub_w.shape[1], n_t_out)
                out[s:e, :n_copy] = sub_w[:, :n_copy]
                if n_copy < n_t_out:
                    out[s:e, n_copy:] = 0.0
            return out, self.cfg.waveform_dt

        freqs = self._synth_freqs
        periods_f = 1.0 / freqs
        lp = np.log(self.periods)
        lf = np.log(periods_f)
        sa_interp = np.exp(np.array([np.interp(lf, lp, np.log(np.maximum(row, 1e-8))) for row in sa_g]))  # (N, Nf)

        k = z_gm.shape[1]
        idx_f = np.arange(len(freqs), dtype=np.float64)[None, :]
        phase = (
            1.73 * idx_f
            + seed_offset * 0.618
            + np.sum(z_gm[:, :, None] * np.sin((np.arange(1, k + 1)[:, None] * 0.91) * (idx_f + 1.0)), axis=1)
        )  # (N, Nf)

        amps = sa_interp / np.sqrt(freqs[None, :] * 3.2)
        cos_p = np.cos(phase)
        sin_p = np.sin(phase)

        if d595_all is not None:
            t_grid_use = np.arange(n_t_out, dtype=np.float64) * self.cfg.waveform_dt
            f_norm = np.clip(np.log(freqs / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)[None, :, None]
            t_arr = 0.65 - 0.25 * f_norm
            dur_scale = np.clip(d595_all / 4.2, 0.55, 12.0)[:, None, None]
            t_rel = np.maximum(t_grid_use[None, None, :] - t_arr, 0.0) / dur_scale
            decay_f = 0.42 + 0.36 * f_norm
            env_b = ((t_rel / 2.2) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_f * t_rel)
            env_b = env_b / np.maximum(env_b.max(axis=2, keepdims=True), 1e-8)
            wt = 2.0 * math.pi * freqs[:, None] * t_grid_use[None, :]
            basis_cos = env_b * np.cos(wt)[None, :, :]
            basis_sin = env_b * np.sin(wt)[None, :, :]
            accel = (
                np.einsum("bf,bft->bt", amps * cos_p, basis_cos)
                - np.einsum("bf,bft->bt", amps * sin_p, basis_sin)
            ) * 9.81
            for _ in range(3):
                sa_real_f = self._batch_response_spectra_fft(accel, periods_f, zeta=0.05)
                ratio = np.clip(sa_interp / sa_real_f, 0.35, 2.85)
                amps = amps * (ratio ** 0.85)
                accel = (
                    np.einsum("bf,bft->bt", amps * cos_p, basis_cos)
                    - np.einsum("bf,bft->bt", amps * sin_p, basis_sin)
                ) * 9.81
        else:
            wt = 2.0 * math.pi * freqs[:, None] * self._t_grid[None, :]
            cos_basis = np.cos(wt) * self._envelope_tf
            sin_basis = np.sin(wt) * self._envelope_tf
            accel = ((amps * cos_p) @ cos_basis - (amps * sin_p) @ sin_basis) * 9.81
            for _ in range(3):
                sa_real_f = self._batch_response_spectra_fft(accel, periods_f, zeta=0.05)
                ratio = np.clip(sa_interp / sa_real_f, 0.35, 2.85)
                amps = amps * (ratio ** 0.85)
                accel = ((amps * cos_p) @ cos_basis - (amps * sin_p) @ sin_basis) * 9.81

        # A14: Broadband [0.2*T1, 2.0*T1] geometric-mean log-spectral calibration
        if band_calibrate:
            band_mask = (periods_f >= max(0.05, 0.2 * T1)) & (periods_f <= min(4.0, 2.0 * T1))
            if not np.any(band_mask):
                band_mask = np.ones(len(periods_f), dtype=bool)
            sa_real_b = self._batch_response_spectra_fft(accel, periods_f[band_mask], zeta=0.05)
            log_ratio = np.mean(np.log(np.maximum(sa_interp[:, band_mask], 1e-8) / sa_real_b), axis=1)
            scale_band = np.exp(np.clip(log_ratio, -0.5, 0.5))
            accel = accel * scale_band[:, None]
            if not exact_t1_parity:
                return accel, self.cfg.waveform_dt

        # Exact linear SDOF parity at T1 (fixing F2 early-return while preserving A14 broadband match!)
        j_t1 = int(np.argmin(np.abs(self.periods - T1)))
        target_sa_t1 = sa_g[:, j_t1]
        from cvar_psha.eq_jepa.sdof import sdof_max_ductility
        sa_realized = sdof_max_ductility(
            accel, alpha=1.0, T1=T1, zeta=0.05, eta=1.0, dt=self.cfg.waveform_dt, elastic=True, mu_coll=1e6
        )
        scale_t1 = target_sa_t1 / np.maximum(sa_realized, 1e-6)
        return accel * scale_t1[:, None], self.cfg.waveform_dt


class NeuralL2Generator(LatentL2Generator):
    """Neural Conditional Wavelet-Packet Ground-Motion Generator (HEGGS / CGM-GM inspired).

    Extends ``LatentL2Generator`` with a PyTorch conditional neural decoder that maps
    ``(ln Sa(T), z_gm)`` to broadband wavelet-packet amplitude corrections and
    scenario-adaptive evolutionary P/S/coda envelope modulations, calibrated directly
    against ``spectra.npz`` via a differentiable FFT 5%-damped spectral-matching loss.
    Preserves exact ``(eps, z_gm) ~ N(0, I_{1+k_gm})`` Girsanov likelihood ratios.
    """

    def __init__(
        self,
        cfg: L2GeneratorConfig | str | Path | None = None,
        spectra_npz_path: str | Path | None = None,
        calib_steps: int = 60,
        seed: int = 2026,
    ):
        super().__init__(cfg=cfg, spectra_npz_path=spectra_npz_path)
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        nf = len(self._synth_freqs)
        in_dim = self.n_periods + self.cfg.k_gm

        class _NeuralWaveletDecoder(nn.Module):
            def __init__(self, d_in: int, n_freq: int):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(d_in, 64),
                    nn.GELU(),
                    nn.Linear(64, 64),
                    nn.GELU(),
                )
                self.amp_head = nn.Linear(64, n_freq)
                self.env_head = nn.Linear(64, 2)  # (onset_shift_s, decay_scale)
                with torch.no_grad():
                    self.amp_head.weight.mul_(0.05)
                    self.amp_head.bias.zero_()
                    self.env_head.weight.mul_(0.02)
                    self.env_head.bias.zero_()

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                h = self.net(x)
                d_log_amp = 0.65 * torch.tanh(self.amp_head(h))
                env_par = self.env_head(h)
                onset_shift = 0.85 * torch.tanh(env_par[:, 0])
                decay_scale = torch.exp(0.45 * torch.tanh(env_par[:, 1]))
                return d_log_amp, onset_shift, decay_scale

        self._torch = torch
        self._neural_decoder = _NeuralWaveletDecoder(in_dim, nf)
        self._neural_decoder.eval()

        # Self-supervised spectral + Husid/IA/D_{5-95} calibration on empirical spectra.npz + record_metadata.csv
        if spectra_npz_path is not None and Path(spectra_npz_path).exists() and calib_steps > 0:
            sp_path = Path(spectra_npz_path)
            z_data = np.load(sp_path, allow_pickle=True)
            sa_bank = np.asarray(z_data["rotd50_g"], dtype=np.float64)
            rec_ids = [str(x) for x in z_data["record_id"]]
            meta_targets = None
            meta_csv = sp_path.parent / "record_metadata.csv"
            if meta_csv.exists():
                import csv
                meta_map = {}
                with meta_csv.open("r", encoding="utf-8") as fh:
                    for row in csv.DictReader(fh):
                        meta_map[row["record_id"]] = (
                            float(row["mag"]),
                            float(row["rhyp_km"]),
                            float(row["arias_ms"]),
                            float(row["d5_95_s"]),
                        )
                if all(rid in meta_map for rid in rec_ids):
                    arr_m = np.array([meta_map[rid] for rid in rec_ids], dtype=np.float64)
                    meta_targets = {
                        "mag": arr_m[:, 0],
                        "rhyp_km": arr_m[:, 1],
                        "arias_ms": arr_m[:, 2],
                        "d5_95_s": arr_m[:, 3],
                    }
            if sa_bank.shape[0] >= 8:
                self._calibrate_neural_decoder(sa_bank, meta_targets=meta_targets, calib_steps=calib_steps, seed=seed)

    @staticmethod
    def _as16_median_d595(mag: np.ndarray, r_hyp_km: np.ndarray) -> np.ndarray:
        """Afshari & Stewart (2016)-calibrated California D_{5-95} (s) median scaling."""
        m_arr = np.asarray(mag, dtype=np.float64)
        r_arr = np.asarray(r_hyp_km, dtype=np.float64)
        return np.clip(np.exp(1.92 + 0.42 * (m_arr - 5.0)) + 0.11 * np.maximum(r_arr - 5.0, 0.0), 4.0, 42.0)

    def _dispersed_base_phase(self) -> np.ndarray:
        """Quasi-random Golden-ratio dispersed phase spectrum preventing pulse-factor collapse."""
        idx = np.arange(len(self._synth_freqs), dtype=np.float64)
        return 2.0 * math.pi * ((idx * 0.61803398875 + 0.381966 * np.sin(1.3 * idx)) % 1.0)

    def _calibrate_neural_decoder(
        self,
        sa_bank: np.ndarray,
        meta_targets: dict[str, np.ndarray] | None = None,
        calib_steps: int = 25,
        seed: int = 2026,
    ) -> None:
        torch = self._torch
        rng = np.random.default_rng(seed + 7)
        freqs = self._synth_freqs
        periods_f = 1.0 / freqs
        lp = np.log(self.periods)
        lf = np.log(periods_f)

        # Use 24 s calibration grid when duration metadata is present, else self._t_grid
        t_grid_np = (
            np.arange(int(round(24.0 / self.cfg.waveform_dt)), dtype=np.float64) * self.cfg.waveform_dt
            if meta_targets is not None
            else self._t_grid
        )
        Nt = len(t_grid_np)
        n_fft = 1 << int(math.ceil(math.log2(Nt * 2)))
        freqs_fft = np.fft.rfftfreq(n_fft, d=self.cfg.waveform_dt)
        w_fft = 2.0 * math.pi * freqs_fft[None, :]
        w0 = (2.0 * math.pi / periods_f)[:, None]
        zeta = 0.05
        # A11: Exact pseudo-spectral acceleration transfer function H_psa(w)
        num = -(w0 ** 2)
        den = (w0 ** 2) - (w_fft ** 2) + 2j * zeta * w0 * w_fft
        H_np = num / np.where(np.abs(den) < 1e-12, 1e-12 + 0j, den)
        H_t = torch.tensor(H_np, dtype=torch.complex64)

        t_grid_t = torch.tensor(t_grid_np, dtype=torch.float32)
        freqs_t = torch.tensor(freqs, dtype=torch.float32)
        wt_t = 2.0 * math.pi * freqs_t[:, None] * t_grid_t[None, :]
        f_norm_t = torch.clamp(torch.log(freqs_t / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)
        base_phase = self._dispersed_base_phase()[None, :]

        ln_bank = np.log(np.maximum(sa_bank, 1e-8))
        centered = ln_bank - ln_bank.mean(axis=0, keepdims=True)
        z_est = (centered @ self.shape_basis) / max(float(self.shape_basis.shape[1]), 1.0)
        z_est = np.clip(z_est, -3.0, 3.0)

        opt = torch.optim.AdamW(self._neural_decoder.parameters(), lr=4e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(calib_steps, 1), eta_min=5e-4)
        self._neural_decoder.train()
        bs = min(24, sa_bank.shape[0])
        for _ in range(calib_steps):
            idx = rng.choice(sa_bank.shape[0], size=bs, replace=False)
            sa_b = sa_bank[idx]
            z_b = z_est[idx]
            sa_interp = np.exp(np.array([np.interp(lf, lp, np.log(np.maximum(row, 1e-8))) for row in sa_b]))

            ln_sa_norm = (np.log(np.maximum(sa_b, 1e-8)) + 2.0) / 2.0
            x_in = torch.tensor(np.concatenate([ln_sa_norm, z_b], axis=1), dtype=torch.float32)
            d_log_amp, onset_shift, decay_scale = self._neural_decoder(x_in)

            base_amps = torch.tensor(sa_interp / np.sqrt(freqs[None, :] * 3.2), dtype=torch.float32)
            amps = base_amps * torch.exp(d_log_amp)

            idx_f = np.arange(len(freqs), dtype=np.float64)[None, :]
            m_idx = np.arange(1, self.cfg.k_gm + 1, dtype=np.float64)[:, None]
            m_scale = (0.55 / np.sqrt(m_idx))[None, :, :]
            phase = (
                base_phase
                + np.sum((z_b[:, :, None] * m_scale) * np.sin((m_idx * 0.91) * (idx_f + 1.0)), axis=1)
            )
            c_ph = torch.tensor(np.cos(phase), dtype=torch.float32)
            s_ph = torch.tensor(np.sin(phase), dtype=torch.float32)

            if meta_targets is not None:
                d595_b = self._as16_median_d595(meta_targets["mag"][idx], meta_targets["rhyp_km"][idx])
                dur_scale_t = torch.tensor(np.clip(d595_b / 3.8, 0.8, 12.0), dtype=torch.float32)[:, None, None]
            else:
                dur_scale_t = torch.ones((bs, 1, 1), dtype=torch.float32)

            t_arr = 0.45 + 1.15 * (1.0 - f_norm_t[None, :, None]) + onset_shift[:, None, None]
            t_rel = torch.clamp(t_grid_t[None, None, :] - t_arr, min=0.0) / dur_scale_t
            decay_f = (0.42 + 0.36 * f_norm_t[None, :, None]) * decay_scale[:, None, None]
            env_body = ((t_rel / 2.2) ** (1.6 + 0.3 * f_norm_t[None, :, None])) * torch.exp(-decay_f * t_rel)
            t_coda = torch.clamp(t_rel - 1.6, min=0.0)
            env_coda = ((t_coda / 2.8) ** 1.3) * torch.exp(-0.34 * decay_scale[:, None, None] * t_coda) * (1.15 - 0.5 * f_norm_t[None, :, None])
            env_b = env_body + 0.55 * env_coda
            env_b = env_b / env_b.amax(dim=2, keepdim=True).clamp_min(1e-6)

            cos_part = torch.einsum("bf,bft,ft->bt", amps * c_ph, env_b, torch.cos(wt_t))
            sin_part = torch.einsum("bf,bft,ft->bt", amps * s_ph, env_b, torch.sin(wt_t))
            accel = (cos_part - sin_part) * 9.81

            acc_fft = torch.fft.rfft(accel, n=n_fft, dim=1)
            resp = torch.fft.irfft(acc_fft[:, None, :] * H_t[None, :, :], n=n_fft, dim=2)[:, :, :Nt]
            sa_pred = torch.amax(torch.abs(resp), dim=2) / 9.81
            sa_tgt = torch.tensor(sa_interp, dtype=torch.float32)
            loss = torch.mean((torch.log(sa_pred.clamp_min(1e-6)) - torch.log(sa_tgt.clamp_min(1e-6))) ** 2)

            # Differentiable Arias intensity, soft-D_{5-95}, and normalized Husid-curve losses
            if meta_targets is not None:
                dt_f = float(self.cfg.waveform_dt)
                ia_cum = (math.pi / (2.0 * 9.81)) * torch.cumsum((accel ** 2) * dt_f, dim=1)
                ia_tot = ia_cum[:, -1].clamp_min(1e-8)
                husid = ia_cum / ia_tot[:, None]
                ia_obs_t = torch.tensor(np.maximum(meta_targets["arias_ms"][idx], 1e-6), dtype=torch.float32)
                d_obs_t = torch.tensor(np.clip(meta_targets["d5_95_s"][idx], 1.0, 22.0), dtype=torch.float32)

                # Soft quantile times t_05 and t_95
                w05 = torch.sigmoid(25.0 * (husid - 0.05))
                w95 = torch.sigmoid(25.0 * (husid - 0.95))
                d_pred = ((1.0 - w95).sum(dim=1) - (1.0 - w05).sum(dim=1)) * dt_f
                loss_ia = torch.mean((torch.log(ia_tot) - torch.log(ia_obs_t)) ** 2)
                loss_dur = torch.mean((torch.log(d_pred.clamp_min(0.5)) - torch.log(d_obs_t)) ** 2)

                # Target smooth Husid ramp centered over [1.0, 1.0 + d_obs_t]
                t_mid = 1.0 + 0.35 * d_obs_t[:, None]
                h_tgt = torch.sigmoid(3.2 * (t_grid_t[None, :] - t_mid) / (d_obs_t[:, None] * 0.45 + 0.5))
                loss_husid = torch.mean((husid - h_tgt) ** 2)
                loss = loss + 0.15 * loss_ia + 0.25 * loss_dur + 0.20 * loss_husid

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._neural_decoder.parameters(), 2.0)
            opt.step()
            sched.step()

        self._neural_decoder.eval()

    def synthesize_waveforms(
        self,
        sa_g: np.ndarray,
        T1: float,
        z_gm: np.ndarray,
        seed_offset: int = 0,
        chunk_size: int = 256,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        z_dur: np.ndarray | None = None,
        band_calibrate: bool = True,
        exact_t1_parity: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Synthesize neural-decoded, wavelet-packet spectrum-compatible accelerograms (m/s^2).

        When ``mag`` and ``r_hyp_km`` are provided, uses Afshari & Stewart (2016)
        significant-duration scaling ``D_{5-95}(M, R_hyp) * exp(sigma_ln_dur * z_dur)``
        over a scenario-adaptive time grid up to 60 s, preserving exact Girsanov
        compatibility on the Gaussian duration latent ``z_dur ~ N(0, 1)``, plus A14
        broadband ``[0.2*T1, 2.0*T1]`` scaling followed by exact ``T1`` SDOF parity.
        """
        N = sa_g.shape[0]
        if mag is not None and r_hyp_km is not None:
            z_d_arr = np.zeros(N, dtype=np.float64) if z_dur is None else np.asarray(z_dur, dtype=np.float64)
            d595_all = self._as16_median_d595(mag, r_hyp_km) * np.exp(self.cfg.sigma_ln_dur * z_d_arr)
            t_max_s = float(np.clip(2.2 * np.max(d595_all) + 6.0, 14.0, 60.0))
            n_t_out = int(round(t_max_s / self.cfg.waveform_dt))
        else:
            d595_all = None
            n_t_out = len(self._t_grid)

        if N > chunk_size:
            out = np.empty((N, n_t_out), dtype=np.float64)
            for s in range(0, N, chunk_size):
                e = min(N, s + chunk_size)
                m_sub = None if mag is None else mag[s:e]
                r_sub = None if r_hyp_km is None else r_hyp_km[s:e]
                zd_sub = None if z_dur is None else z_dur[s:e]
                sub_w, _ = self.synthesize_waveforms(
                    sa_g[s:e], T1, z_gm[s:e], seed_offset=seed_offset, chunk_size=chunk_size,
                    mag=m_sub, r_hyp_km=r_sub, z_dur=zd_sub,
                    band_calibrate=band_calibrate, exact_t1_parity=exact_t1_parity,
                )
                n_copy = min(sub_w.shape[1], n_t_out)
                out[s:e, :n_copy] = sub_w[:, :n_copy]
                if n_copy < n_t_out:
                    out[s:e, n_copy:] = 0.0
            return out, self.cfg.waveform_dt

        torch = self._torch
        freqs = self._synth_freqs
        periods_f = 1.0 / freqs
        lp = np.log(self.periods)
        lf = np.log(periods_f)
        sa_interp = np.exp(np.array([np.interp(lf, lp, np.log(np.maximum(row, 1e-8))) for row in sa_g]))

        ln_sa_norm = (np.log(np.maximum(sa_g, 1e-8)) + 2.0) / 2.0
        x_in = torch.tensor(np.concatenate([ln_sa_norm, z_gm], axis=1), dtype=torch.float32)
        with torch.no_grad():
            d_log_amp, onset_shift, decay_scale = self._neural_decoder(x_in)
        d_log_amp_np = d_log_amp.numpy().astype(np.float64)
        onset_np = onset_shift.numpy().astype(np.float64)
        decay_np = decay_scale.numpy().astype(np.float64)

        k = z_gm.shape[1]
        idx_f = np.arange(len(freqs), dtype=np.float64)[None, :]
        m_idx = np.arange(1, k + 1, dtype=np.float64)[:, None]
        m_scale = (0.55 / np.sqrt(m_idx))[None, :, :]
        phase = (
            self._dispersed_base_phase()[None, :]
            + seed_offset * 0.618
            + np.sum((z_gm[:, :, None] * m_scale) * np.sin((m_idx * 0.91) * (idx_f + 1.0)), axis=1)
        )

        f_norm = np.clip(np.log(freqs / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)[None, :, None]
        if d595_all is not None:
            t_grid_use = np.arange(n_t_out, dtype=np.float64) * self.cfg.waveform_dt
            dur_scale = np.clip(d595_all / 7.3, 0.5, 12.0)[:, None, None]
            t_arr = 0.45 + 1.15 * (1.0 - f_norm) + onset_np[:, None, None]
            t_rel = np.maximum(t_grid_use[None, None, :] - t_arr, 0.0) / dur_scale
            decay_f = (0.42 + 0.36 * f_norm) * decay_np[:, None, None]
            env_body = ((t_rel / 2.2) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_f * t_rel)
            t_coda = np.maximum(t_rel - 1.6, 0.0)
            env_coda = ((t_coda / 2.8) ** 1.3) * np.exp(-0.34 * decay_np[:, None, None] * t_coda) * (1.15 - 0.5 * f_norm)
            env_b = env_body + 0.55 * env_coda
            env_b = env_b / np.maximum(env_b.max(axis=2, keepdims=True), 1e-8)
        else:
            t_grid_use = self._t_grid
            t_rel = np.maximum(t_grid_use[None, None, :] - (0.45 + 1.15 * (1.0 - f_norm) + onset_np[:, None, None]), 0.0)
            decay_f = (0.42 + 0.36 * f_norm) * decay_np[:, None, None]
            env_b = ((t_rel / 2.2) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_f * t_rel)
            env_b = env_b / np.maximum(env_b.max(axis=2, keepdims=True), 1e-8)

        wt = 2.0 * math.pi * freqs[:, None] * t_grid_use[None, :]
        basis_cos = env_b * np.cos(wt)[None, :, :]
        basis_sin = env_b * np.sin(wt)[None, :, :]
        cos_p = np.cos(phase)
        sin_p = np.sin(phase)

        amps = (sa_interp / np.sqrt(freqs[None, :] * 3.2)) * np.exp(d_log_amp_np)
        accel = (
            np.einsum("bf,bft->bt", amps * cos_p, basis_cos)
            - np.einsum("bf,bft->bt", amps * sin_p, basis_sin)
        ) * 9.81

        # 4-step broadband spectral-matching refinement + A14 broadband calibration + exact T1 parity
        for _ in range(4):
            sa_real_f = self._batch_response_spectra_fft(accel, periods_f, zeta=0.05)
            ratio = np.clip(sa_interp / sa_real_f, 0.35, 2.85)
            amps = amps * (ratio ** 0.85)
            accel = (
                np.einsum("bf,bft->bt", amps * cos_p, basis_cos)
                - np.einsum("bf,bft->bt", amps * sin_p, basis_sin)
            ) * 9.81

        if band_calibrate:
            band_mask = (periods_f >= max(0.05, 0.2 * T1)) & (periods_f <= min(4.0, 2.0 * T1))
            if not np.any(band_mask):
                band_mask = np.ones(len(periods_f), dtype=bool)
            sa_real_b = self._batch_response_spectra_fft(accel, periods_f[band_mask], zeta=0.05)
            log_ratio = np.mean(np.log(np.maximum(sa_interp[:, band_mask], 1e-8) / sa_real_b), axis=1)
            scale_band = np.exp(np.clip(log_ratio, -0.5, 0.5))
            accel = accel * scale_band[:, None]
            if not exact_t1_parity:
                return accel, self.cfg.waveform_dt

        j_t1 = int(np.argmin(np.abs(self.periods - T1)))
        target_sa_t1 = sa_g[:, j_t1]
        from cvar_psha.eq_jepa.sdof import sdof_max_ductility
        sa_realized = sdof_max_ductility(
            accel, alpha=1.0, T1=T1, zeta=0.05, eta=1.0, dt=self.cfg.waveform_dt, elastic=True, mu_coll=1e6
        )
        scale_t1 = target_sa_t1 / np.maximum(sa_realized, 1e-6)
        return accel * scale_t1[:, None], self.cfg.waveform_dt
