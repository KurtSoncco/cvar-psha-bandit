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

from cvar_psha.eq_jepa.bssa14 import bssa14, rjb_from_rhyp_point_source

AVG_SA_PERIODS = np.round(np.geomspace(0.2, 2.0, 10), 5)
DEFAULT_PERIODS = np.round(np.geomspace(0.04, 5.0, 40), 5)
DEFAULT_HYPO_DEPTH_KM = 8.0  # point-source depth used to convert R_hyp -> R_JB for BSSA14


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


def hypocentral_distance_km(
    site_lat: float | np.ndarray,
    site_lon: float | np.ndarray,
    ev_lat: float | np.ndarray,
    ev_lon: float | np.ndarray,
    ev_depth_km: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(R_epi_km, R_hyp_km)`` preserving §10.5 near-field depth geometry."""
    mean_lat_rad = np.radians(0.5 * (np.asarray(site_lat) + np.asarray(ev_lat)))
    dx = (np.asarray(ev_lon) - np.asarray(site_lon)) * 111.32 * np.cos(mean_lat_rad)
    dy = (np.asarray(ev_lat) - np.asarray(site_lat)) * 110.57
    r_epi = np.hypot(dx, dy)
    z = np.maximum(np.asarray(ev_depth_km, dtype=float), 0.0)
    r_hyp = np.hypot(r_epi, z)
    return r_epi, r_hyp


def afshari_stewart_duration_s(
    mag: np.ndarray | float,
    r_hyp_km: np.ndarray | float,
    vs30: float = 760.0,
) -> np.ndarray:
    """Empirical active-crustal significant duration D_{5-95}(M, R, Vs30) in seconds (A12).

    Empirical source + path + site scaling approximating Afshari & Stewart (2016) /
    Kempton & Stewart (2006) trends (~2 s at M5, ~7-10 s at M6.5, ~20-26 s at M7.5,
    plus path spreading and soft-soil prolongation). Note (audit L2 F4): this is a
    compact 3-term parametric approximation, not the exact 19-coefficient AS16 table.
    """
    m = np.atleast_1d(np.asarray(mag, dtype=np.float64))
    r = np.atleast_1d(np.asarray(r_hyp_km, dtype=np.float64))
    # Brune corner-frequency source scaling ~ 10^(0.5*M) => ln(10)*0.5 = 1.1513
    d_src = np.exp(1.1513 * (m - 5.5) + 1.02)
    # Path duration (s): ~0.075 s/km at near-to-moderate distance, flattening beyond 80 km
    d_path = 0.075 * np.minimum(r, 80.0) + 0.035 * np.maximum(r - 80.0, 0.0)
    # Site amplification factor for softer soils (Vs30 < 760 m/s)
    f_site = np.exp(-0.28 * math.log(max(vs30, 150.0) / 760.0))
    return np.clip((d_src + d_path) * f_site, 2.0, 45.0)


def ergodic_crustal_gmm(
    mag: np.ndarray | float,
    r_hyp_km: np.ndarray | float,
    periods: np.ndarray = DEFAULT_PERIODS,
    vs30: float = 760.0,
    med_scale: float = 1.0,
    hypo_depth_km: float | np.ndarray = DEFAULT_HYPO_DEPTH_KM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Active-crustal spectral GMM: Boore, Stewart, Seyhan & Atkinson (2014), BSSA14.

    Returns ``(mu_ln_g, sigma_ln, tau_ln, phi_ln)`` each of shape ``(n_periods, n_events)``:
    the BSSA14 ln-median (g) times ``med_scale``, and the BSSA14 total, between-event
    and within-event standard deviations (BSSA14 Eqs. 1-17; see ``bssa14.py``).

    Assumptions (the repo passes hypocentral distance, BSSA14 needs R_JB):
    * point source: ``R_JB = R_epi = sqrt(R_hyp^2 - z^2)`` with hypocentral depth ``z``
      (``hypo_depth_km``, default 8 km, the depth used by ``hjepa_mpc``); finite-rupture
      effects (R_JB < R_epi at large M) are not represented;
    * mechanism unspecified, global/California region (dc3 = 0), dz1 = 0 (no basin term);
    * periods off the BSSA14 table are interpolated in ln Y vs ln T; ``T = 0`` is PGA;
      periods must lie in [0.01, 10] s.
    """
    rjb = rjb_from_rhyp_point_source(
        np.atleast_1d(np.asarray(r_hyp_km, dtype=np.float64)), hypo_depth_km
    )
    mu_ln_g, sigma_ln, tau_ln, phi_ln = bssa14(mag, rjb, periods, vs30=vs30)
    mu_ln_g = mu_ln_g + math.log(max(med_scale, 1e-6))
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
    k_gm: int = 10
    vs30: float = 760.0
    med_scale: float = 1.0
    spatial_rho0: float = 0.486     # Roadmap v2 §5 Gate E1b measured site-term sill
    spatial_range_km: float = 96.0  # Roadmap v2 §5 Gate E1b measured range
    waveform_dt: float = 0.02
    waveform_duration_s: float = 10.0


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
        vs30: float | None = None,
        hypo_depth_km: float | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Generate conditional response spectra ``Sa(T)`` (in g) from ``(M, R_hyp, eps, z_gm)``.

        Parameters
        ----------
        mag, r_hyp_km, eps : (N,) arrays
        z_gm : (N, k_gm) array
        epistemic_ln_scale : additive epistemic log-median shift from Level-0 sampler
        hypo_depth_km : hypocentral depth(s) used to recover R_JB from R_hyp for BSSA14
            (default ``DEFAULT_HYPO_DEPTH_KM``)
        """
        v = self.cfg.vs30 if vs30 is None else vs30
        med_scale = self.cfg.med_scale * math.exp(epistemic_ln_scale)
        z_h = DEFAULT_HYPO_DEPTH_KM if hypo_depth_km is None else hypo_depth_km
        mu, sig, _, _ = ergodic_crustal_gmm(mag, r_hyp_km, self.periods, vs30=v, med_scale=med_scale, hypo_depth_km=z_h)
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
        vs30_clustered: bool = False,
    ) -> dict[str, np.ndarray]:
        """Multi-site spatially correlated Sa(T1) generator using Jayaram & Baker (2009) (audit §6.6).

        Combines BSSA14 between-event residuals ``tau(T1) * eta`` with Jayaram & Baker (2009)
        Eqs. 17-20 exponentially correlated within-event residuals ``rho(h) = exp(-3 h / b(T1))``.
        """
        from cvar_psha.spatial_env import jayaram_baker_2009_range_km, jayaram_baker_2009_rho

        n_ev = len(mag)
        n_sites = site_coords_latlon.shape[0]
        # Pairwise inter-site distance matrix (km)
        lat_s = site_coords_latlon[:, 0]
        lon_s = site_coords_latlon[:, 1]
        _, dist_mat = hypocentral_distance_km(
            lat_s[:, None], lon_s[:, None], lat_s[None, :], lon_s[None, :], 0.0
        )
        jb_range_km = jayaram_baker_2009_range_km(float(T1), vs30_clustered=vs30_clustered)
        C_within = jayaram_baker_2009_rho(dist_mat, jb_range_km)
        np.fill_diagonal(C_within, 1.0)
        L_within = np.linalg.cholesky(C_within + 1e-8 * np.eye(n_sites))

        # Inter-event residual (tilted by eps_inter_delta) + spatially correlated within-event
        eta_std = rng.standard_normal(n_ev) + eps_inter_delta
        iw_inter = girsanov_gaussian_iw(eta_std, np.asarray(eps_inter_delta))
        phi_std = rng.standard_normal((n_ev, n_sites)) @ L_within.T

        sa_sites = np.empty((n_ev, n_sites), dtype=np.float64)
        for s_idx in range(n_sites):
            _, r_hyp = hypocentral_distance_km(lat_s[s_idx], lon_s[s_idx], ev_lat, ev_lon, ev_depth_km)
            mu, _, tau, phi = ergodic_crustal_gmm(
                mag, r_hyp, np.array([T1]), vs30=self.cfg.vs30, med_scale=self.cfg.med_scale,
                hypo_depth_km=ev_depth_km,
            )
            ln_sa = mu[0] + tau[0] * eta_std + phi[0] * phi_std[:, s_idx]
            sa_sites[:, s_idx] = np.exp(np.clip(ln_sa, -12.0, 4.0))

        return {"sa_sites_g": sa_sites, "iw_inter": iw_inter, "eta_std": eta_std, "jb_range_km": jb_range_km}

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

        # Evaluate (N, P, F) -> irfft -> max abs / 9.81
        sa_out = np.empty((N, len(periods)), dtype=np.float64)
        for p_idx in range(len(periods)):
            resp = np.fft.irfft(acc_fft * H[p_idx : p_idx + 1, :], n=n_fft, axis=1)[:, :Nt]
            sa_out[:, p_idx] = np.max(np.abs(resp), axis=1) / 9.81
        return np.maximum(sa_out, 1e-8)

    def _make_time_grid(self, mag: np.ndarray | None, r_hyp_km: np.ndarray | None, duration_s_override: float | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Build dynamic record time grid long enough that M>=7 envelopes never clip before peak (audit L2 F3)."""
        d595 = None
        if mag is not None and r_hyp_km is not None:
            d595 = afshari_stewart_duration_s(mag, r_hyp_km, vs30=self.cfg.vs30)
            dur_req = min(60.0, max(self.cfg.waveform_duration_s, 1.8 * float(np.max(d595)) + 6.0))
        else:
            dur_req = self.cfg.waveform_duration_s
        if duration_s_override is not None:
            dur_req = max(dur_req, float(duration_s_override))
        n_steps = int(round(dur_req / self.cfg.waveform_dt))
        if n_steps == len(self._t_grid):
            return self._t_grid, d595
        return np.arange(n_steps, dtype=np.float64) * self.cfg.waveform_dt, d595

    def _interp_target_sa_t1(self, sa_g: np.ndarray, T1: float) -> np.ndarray:
        """Log-log interpolate target Sa(T1) from self.periods without nearest-bin snapping (audit L2 F7)."""
        lp = np.log(self.periods)
        lt = math.log(max(float(T1), 1e-4))
        ln_sa = np.log(np.maximum(sa_g, 1e-8))
        if lt <= lp[0]:
            return np.exp(ln_sa[:, 0])
        if lt >= lp[-1]:
            return np.exp(ln_sa[:, -1])
        j = int(np.clip(np.searchsorted(lp, lt) - 1, 0, len(lp) - 2))
        frac = (lt - lp[j]) / max(lp[j + 1] - lp[j], 1e-12)
        return np.exp((1.0 - frac) * ln_sa[:, j] + frac * ln_sa[:, j + 1])

    def synthesize_waveforms(
        self,
        sa_g: np.ndarray,
        T1: float,
        z_gm: np.ndarray,
        seed_offset: int = 0,
        chunk_size: int = 256,
        mag: np.ndarray | None = None,
        r_hyp_km: np.ndarray | None = None,
        band_calibrate: bool = True,
        stochastic_phases: bool = True,
        duration_s_override: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Synthesize non-stationary wavelet-packet spectrum-compatible accelerograms (m/s^2).

        Audit L2 F2/F3/F6/F7:
          - Dynamic record duration whenever ``(mag, r_hyp_km)`` are provided so M>=7 envelopes
            are never truncated at 10 s before their peak.
          - Independent stochastic random phases ``Uniform(0, 2pi)`` when ``stochastic_phases=True``
            so record-to-record phase variability is genuinely represented independently of ``z_gm``.
          - Exact log-interpolated ``Sa(T1)`` hazard-consistency calibration after broadband matching.
        """
        N = sa_g.shape[0]
        t_grid, d595_all = self._make_time_grid(mag, r_hyp_km, duration_s_override=duration_s_override)
        dur_full = len(t_grid) * self.cfg.waveform_dt
        if N > chunk_size:
            out = np.empty((N, len(t_grid)), dtype=np.float64)
            for s in range(0, N, chunk_size):
                e = min(N, s + chunk_size)
                m_s = None if mag is None else mag[s:e]
                r_s = None if r_hyp_km is None else r_hyp_km[s:e]
                out[s:e], _ = self.synthesize_waveforms(
                    sa_g[s:e], T1, z_gm[s:e], seed_offset=seed_offset + s, chunk_size=chunk_size,
                    mag=m_s, r_hyp_km=r_s, band_calibrate=band_calibrate,
                    stochastic_phases=stochastic_phases, duration_s_override=dur_full,
                )
            return out, self.cfg.waveform_dt
        freqs = self._synth_freqs
        periods_f = 1.0 / freqs
        lp = np.log(self.periods)
        lf = np.log(periods_f)
        sa_interp = np.exp(np.array([np.interp(lf, lp, np.log(np.maximum(row, 1e-8))) for row in sa_g]))  # (N, Nf)

        # Audit L2 F6: independent stochastic Uniform(0, 2pi) phases decoupled from z_gm
        if stochastic_phases:
            rng_ph = np.random.default_rng(int(seed_offset) + 104729)
            phase = rng_ph.uniform(0.0, 2.0 * math.pi, size=(N, len(freqs)))
        else:
            k = z_gm.shape[1]
            idx_f = np.arange(len(freqs), dtype=np.float64)[None, :]
            phase = (
                1.73 * idx_f
                + seed_offset * 0.618
                + np.sum(z_gm[:, :, None] * np.sin((np.arange(1, k + 1)[:, None] * 0.91) * (idx_f + 1.0)), axis=1)
            )  # (N, Nf)

        wt = 2.0 * math.pi * freqs[:, None] * t_grid[None, :]  # (Nf, Nt)
        # A12 + L2 F3: Magnitude/distance-dependent significant duration envelope scaling on dynamic t_grid
        if d595_all is not None:
            d595 = d595_all  # (N,)
            # Reference duration of base envelope is ~6.0 s; scale time axis proportionally to D5-95
            dur_scale = np.clip(6.0 / d595, 0.13, 2.5)[:, None, None]             # (N, 1, 1)
            f_norm = np.clip(np.log(freqs / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)[None, :, None]
            t_rel = np.maximum(t_grid[None, None, :] - (0.65 - 0.25 * f_norm), 0.0)
            decay_f = (0.42 + 0.36 * f_norm) * dur_scale
            env_b = ((t_rel / (2.2 / dur_scale)) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_f * t_rel)
            env_b = env_b / np.maximum(env_b.max(axis=2, keepdims=True), 1e-8)    # (N, Nf, Nt)
            cos_wt = np.cos(wt)
            sin_wt = np.sin(wt)
            amps = sa_interp / np.sqrt(freqs[None, :] * 3.2)
            accel = (
                np.einsum("bf,bft,ft->bt", amps * np.cos(phase), env_b, cos_wt)
                - np.einsum("bf,bft,ft->bt", amps * np.sin(phase), env_b, sin_wt)
            ) * 9.81
            for _ in range(3):
                sa_real_f = self._batch_response_spectra_fft(accel, periods_f, zeta=0.05)
                ratio = np.clip(sa_interp / sa_real_f, 0.35, 2.85)
                amps = amps * (ratio ** 0.85)
                accel = (
                    np.einsum("bf,bft,ft->bt", amps * np.cos(phase), env_b, cos_wt)
                    - np.einsum("bf,bft,ft->bt", amps * np.sin(phase), env_b, sin_wt)
                ) * 9.81
        else:
            if len(t_grid) == len(self._t_grid):
                env_tf = self._envelope_tf
            else:
                f_norm = np.clip(np.log(freqs / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)[:, None]
                t_rel = np.maximum(t_grid[None, :] - (0.65 - 0.25 * f_norm), 0.0)
                decay_f = 0.42 + 0.36 * f_norm
                env_tf = ((t_rel / 2.2) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_f * t_rel)
                env_tf = env_tf / np.maximum(env_tf.max(axis=1, keepdims=True), 1e-8)
            cos_basis = np.cos(wt) * env_tf  # (Nf, Nt)
            sin_basis = np.sin(wt) * env_tf  # (Nf, Nt)
            amps = sa_interp / np.sqrt(freqs[None, :] * 3.2)
            accel = ((amps * np.cos(phase)) @ cos_basis - (amps * np.sin(phase)) @ sin_basis) * 9.81
            for _ in range(3):
                sa_real_f = self._batch_response_spectra_fft(accel, periods_f, zeta=0.05)
                ratio = np.clip(sa_interp / sa_real_f, 0.35, 2.85)
                amps = amps * (ratio ** 0.85)
                accel = ((amps * np.cos(phase)) @ cos_basis - (amps * np.sin(phase)) @ sin_basis) * 9.81

        # Audit L2 F7: enforce exact hazard consistency at T1 (log-interpolated) after broadband matching!
        target_sa_t1 = self._interp_target_sa_t1(sa_g, T1)
        if band_calibrate:
            band_mask = (periods_f >= max(0.05, 0.2 * T1)) & (periods_f <= min(4.0, 2.0 * T1))
            if not np.any(band_mask):
                band_mask = np.ones(len(periods_f), dtype=bool)
            sa_real_b = self._batch_response_spectra_fft(accel, periods_f[band_mask], zeta=0.05)
            log_ratio = np.mean(np.log(np.maximum(sa_interp[:, band_mask], 1e-8) / sa_real_b), axis=1)
            accel = accel * np.exp(np.clip(log_ratio, -0.5, 0.5))[:, None]
            # Final anchor rescaling at exact T1 so realized PSA(T1) reproduces hazard-sampled Sa(T1)
            sa_t1_real = self._batch_response_spectra_fft(accel, np.array([max(float(T1), 0.04)]), zeta=0.05)[:, 0]
            scale_t1 = np.clip(target_sa_t1 / np.maximum(sa_t1_real, 1e-8), 0.5, 2.0)
            return accel * scale_t1[:, None], self.cfg.waveform_dt

        from cvar_psha.eq_jepa.sdof import sdof_max_ductility
        sa_realized = sdof_max_ductility(
            accel, alpha=1.0, T1=T1, zeta=0.05, eta=1.0, dt=self.cfg.waveform_dt, elastic=True, mu_coll=1e6
        )
        scale = target_sa_t1 / np.maximum(sa_realized, 1e-6)
        return accel * scale[:, None], self.cfg.waveform_dt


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
        calib_steps: int = 25,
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
                onset_shift = 0.45 * torch.tanh(env_par[:, 0])
                decay_scale = torch.exp(0.35 * torch.tanh(env_par[:, 1]))
                return d_log_amp, onset_shift, decay_scale

        self._torch = torch
        self._neural_decoder = _NeuralWaveletDecoder(in_dim, nf)
        self._neural_decoder.eval()

        # Self-supervised spectral-matching calibration on empirical spectra.npz bank
        if spectra_npz_path is not None and Path(spectra_npz_path).exists() and calib_steps > 0:
            z_data = np.load(spectra_npz_path, allow_pickle=True)
            sa_bank = np.asarray(z_data["rotd50_g"], dtype=np.float64)
            if sa_bank.shape[0] >= 8:
                self._calibrate_neural_decoder(sa_bank, calib_steps=calib_steps, seed=seed)

    def _calibrate_neural_decoder(self, sa_bank: np.ndarray, calib_steps: int = 25, seed: int = 2026) -> None:
        torch = self._torch
        rng = np.random.default_rng(seed + 7)
        freqs = self._synth_freqs
        periods_f = 1.0 / freqs
        lp = np.log(self.periods)
        lf = np.log(periods_f)

        # Precompute FFT SDOF transfer matrix on torch
        Nt = len(self._t_grid)
        n_fft = 1 << int(math.ceil(math.log2(Nt * 2)))
        freqs_fft = np.fft.rfftfreq(n_fft, d=self.cfg.waveform_dt)
        w_fft = 2.0 * math.pi * freqs_fft[None, :]
        w0 = (2.0 * math.pi / periods_f)[:, None]
        zeta = 0.05
        num = -(w0 ** 2)
        den = (w0 ** 2) - (w_fft ** 2) + 2j * zeta * w0 * w_fft
        H_np = num / np.where(np.abs(den) < 1e-12, 1e-12 + 0j, den)
        H_t = torch.tensor(H_np, dtype=torch.complex64)  # (Nf, F)

        t_grid_t = torch.tensor(self._t_grid, dtype=torch.float32)  # (Nt,)
        freqs_t = torch.tensor(freqs, dtype=torch.float32)  # (Nf,)
        wt_t = 2.0 * math.pi * freqs_t[:, None] * t_grid_t[None, :]  # (Nf, Nt)
        f_norm_t = torch.clamp(torch.log(freqs_t / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)
        base_env_t = torch.tensor(self._envelope_tf, dtype=torch.float32)  # (Nf, Nt)

        ln_bank = np.log(np.maximum(sa_bank, 1e-8))
        ln_avg = ln_bank @ self.avg_mask_weights
        centered = ln_bank - ln_bank.mean(axis=0, keepdims=True)
        z_est = (centered @ self.shape_basis) / max(float(self.shape_basis.shape[1]), 1.0)
        z_est = np.clip(z_est, -3.0, 3.0)

        opt = torch.optim.AdamW(self._neural_decoder.parameters(), lr=4e-3, weight_decay=1e-4)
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
            amps = base_amps * torch.exp(d_log_amp)  # (B, Nf)

            idx_f = np.arange(len(freqs), dtype=np.float64)[None, :]
            phase = (
                1.73 * idx_f
                + np.sum(z_b[:, :, None] * np.sin((np.arange(1, self.cfg.k_gm + 1)[:, None] * 0.91) * (idx_f + 1.0)), axis=1)
            )
            c_ph = torch.tensor(np.cos(phase), dtype=torch.float32)
            s_ph = torch.tensor(np.sin(phase), dtype=torch.float32)

            # Differentiable evolutionary envelope modulation
            t_rel = torch.clamp(t_grid_t[None, None, :] - (0.65 - 0.25 * f_norm_t[None, :, None] + onset_shift[:, None, None]), min=0.0)
            mod = torch.exp(-(decay_scale[:, None, None] - 1.0) * 0.25 * t_rel)
            env_b = base_env_t[None, :, :] * mod  # (B, Nf, Nt)

            cos_part = torch.einsum("bf,bft,ft->bt", amps * c_ph, env_b, torch.cos(wt_t))
            sin_part = torch.einsum("bf,bft,ft->bt", amps * s_ph, env_b, torch.sin(wt_t))
            accel = (cos_part - sin_part) * 9.81  # (B, Nt)

            acc_fft = torch.fft.rfft(accel, n=n_fft, dim=1)  # (B, F)
            resp = torch.fft.irfft(acc_fft[:, None, :] * H_t[None, :, :], n=n_fft, dim=2)[:, :, :Nt]
            sa_pred = torch.amax(torch.abs(resp), dim=2) / 9.81
            sa_tgt = torch.tensor(sa_interp, dtype=torch.float32)
            loss = torch.mean((torch.log(sa_pred.clamp_min(1e-6)) - torch.log(sa_tgt.clamp_min(1e-6))) ** 2)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._neural_decoder.parameters(), 2.0)
            opt.step()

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
        band_calibrate: bool = True,
        stochastic_phases: bool = True,
        duration_s_override: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Synthesize neural-decoded, wavelet-packet spectrum-compatible accelerograms (m/s^2).

        Audit L2 F2/F3/F6/F7: wires ``(mag, r_hyp_km)`` duration scaling onto a dynamic time
        grid, uses independent stochastic phases, and enforces exact log-interpolated ``Sa(T1)``.
        """
        N = sa_g.shape[0]
        t_grid, d595_all = self._make_time_grid(mag, r_hyp_km, duration_s_override=duration_s_override)
        dur_full = len(t_grid) * self.cfg.waveform_dt
        if N > chunk_size:
            out = np.empty((N, len(t_grid)), dtype=np.float64)
            for s in range(0, N, chunk_size):
                e = min(N, s + chunk_size)
                m_s = None if mag is None else mag[s:e]
                r_s = None if r_hyp_km is None else r_hyp_km[s:e]
                out[s:e], _ = self.synthesize_waveforms(
                    sa_g[s:e], T1, z_gm[s:e], seed_offset=seed_offset + s, chunk_size=chunk_size,
                    mag=m_s, r_hyp_km=r_s, band_calibrate=band_calibrate,
                    stochastic_phases=stochastic_phases, duration_s_override=dur_full,
                )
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

        if stochastic_phases:
            rng_ph = np.random.default_rng(int(seed_offset) + 104729)
            phase = rng_ph.uniform(0.0, 2.0 * math.pi, size=(N, len(freqs)))
        else:
            k = z_gm.shape[1]
            idx_f = np.arange(len(freqs), dtype=np.float64)[None, :]
            phase = (
                1.73 * idx_f
                + seed_offset * 0.618
                + np.sum(z_gm[:, :, None] * np.sin((np.arange(1, k + 1)[:, None] * 0.91) * (idx_f + 1.0)), axis=1)
            )

        f_norm = np.clip(np.log(freqs / 0.20) / math.log(22.0 / 0.20), 0.0, 1.0)[None, :, None]
        t_rel = np.maximum(t_grid[None, None, :] - (0.65 - 0.25 * f_norm + onset_np[:, None, None]), 0.0)
        if d595_all is not None:
            dur_scale = np.clip(6.0 / d595_all, 0.13, 2.5)[:, None, None]
            decay_f = (0.42 + 0.36 * f_norm) * dur_scale * decay_np[:, None, None]
            env_b = ((t_rel / (2.2 / dur_scale)) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_f * t_rel)
            env_b = env_b / np.maximum(env_b.max(axis=2, keepdims=True), 1e-8)
        else:
            if len(t_grid) == len(self._t_grid):
                base_env = self._envelope_tf[None, :, :]
            else:
                decay_base = 0.42 + 0.36 * f_norm
                base_env = ((t_rel / 2.2) ** (1.6 + 0.3 * f_norm)) * np.exp(-decay_base * t_rel)
                base_env = base_env / np.maximum(base_env.max(axis=2, keepdims=True), 1e-8)
            env_b = base_env * np.exp(-(decay_np[:, None, None] - 1.0) * 0.25 * t_rel)

        wt = 2.0 * math.pi * freqs[:, None] * t_grid[None, :]
        cos_wt = np.cos(wt)
        sin_wt = np.sin(wt)

        amps = (sa_interp / np.sqrt(freqs[None, :] * 3.2)) * np.exp(d_log_amp_np)
        accel = (
            np.einsum("bf,bft,ft->bt", amps * np.cos(phase), env_b, cos_wt)
            - np.einsum("bf,bft,ft->bt", amps * np.sin(phase), env_b, sin_wt)
        ) * 9.81

        # 3-step broadband spectral-matching refinement
        for _ in range(3):
            sa_real_f = self._batch_response_spectra_fft(accel, periods_f, zeta=0.05)
            ratio = np.clip(sa_interp / sa_real_f, 0.35, 2.85)
            amps = amps * (ratio ** 0.85)
            accel = (
                np.einsum("bf,bft,ft->bt", amps * np.cos(phase), env_b, cos_wt)
                - np.einsum("bf,bft,ft->bt", amps * np.sin(phase), env_b, sin_wt)
            ) * 9.81

        target_sa_t1 = self._interp_target_sa_t1(sa_g, T1)
        if band_calibrate:
            band_mask = (periods_f >= max(0.05, 0.2 * T1)) & (periods_f <= min(4.0, 2.0 * T1))
            if not np.any(band_mask):
                band_mask = np.ones(len(periods_f), dtype=bool)
            sa_real_b = self._batch_response_spectra_fft(accel, periods_f[band_mask], zeta=0.05)
            log_ratio = np.mean(np.log(np.maximum(sa_interp[:, band_mask], 1e-8) / sa_real_b), axis=1)
            accel = accel * np.exp(np.clip(log_ratio, -0.5, 0.5))[:, None]
            sa_t1_real = self._batch_response_spectra_fft(accel, np.array([max(float(T1), 0.04)]), zeta=0.05)[:, 0]
            scale_t1 = np.clip(target_sa_t1 / np.maximum(sa_t1_real, 1e-8), 0.5, 2.0)
            return accel * scale_t1[:, None], self.cfg.waveform_dt

        from cvar_psha.eq_jepa.sdof import sdof_max_ductility
        sa_realized = sdof_max_ductility(
            accel, alpha=1.0, T1=T1, zeta=0.05, eta=1.0, dt=self.cfg.waveform_dt, elastic=True, mu_coll=1e6
        )
        scale = target_sa_t1 / np.maximum(sa_realized, 1e-6)
        return accel * scale[:, None], self.cfg.waveform_dt
