"""Transparent CSEP-ready baselines; ETASLite is a benchmark, not an ETAS replacement.

ETASLite follows the ETES model of Helmstetter, Kagan & Jackson (2006) (HKJ06, "Hazards/Seismic
Hazard and Risk/2006 - Helmstetter - Comparison of Short-Term and Time-Independent Earthquake
Forecast Models for Southern California.md"):
    lambda(t, r, m) = P_m(m) mu_s mu_0(r) + P_m(m) sum_{t_i<t} rho(m_i) psi(t - t_i) f(r - r_i, m_i)
(Eqs. 9-14), with the power-law spatial kernel of Eqs. 17 and 19. Offspring magnitudes follow
P_m independently of the parent (Eq. 9; Helmstetter & Sornette 2002, "Hazards/Multi
Hazard/Methods/Hawkes and Point Processes/2002 - Helmstetter - Subcritical and supercritical
regimes in epidemic models of earthquake aftershocks.md#L116"). Audit F19/F20.
"""
from __future__ import annotations

import math
import warnings
from datetime import datetime

import numpy as np

from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid

KM_PER_DEG_LAT = 110.57
KM_PER_DEG_LON = 111.32  # at the equator; times cos(latitude)


def _days(dt) -> float:
    return dt.total_seconds() / 86400.0


class HistoricalRateBaseline:
    def __init__(self, grid: RegionGrid, smoothing: float = 0.1): self.grid, self.smoothing = grid, smoothing

    def fit_predict(self, history: list[EarthquakeEvent], horizon_days: float,
                    issue_time: datetime | None = None, history_start: datetime | None = None) -> np.ndarray:
        """Expected counts per (cell, magnitude bin) in a window of ``horizon_days``.

        The rate is (count in the history window) / (window length), the window being
        [history_start, issue_time) (audit F20: the old code divided by the span between the
        first and last event, which inflates the rate of a sparse or late-starting history).
        Without ``history_start``/``issue_time`` the event span is used, with a warning.
        """
        rates = np.full((self.grid.n_cells, self.grid.n_mag), self.smoothing, float)
        if not history: return rates
        if history_start is None or issue_time is None:
            warnings.warn("HistoricalRateBaseline: history window not given; using the first-to-last "
                          "event span, which overestimates the rate", stacklevel=2)
        t0 = history_start if history_start is not None else history[0].time
        t1 = issue_time if issue_time is not None else history[-1].time
        duration = max(_days(t1 - t0), 1.)
        for e in history:
            c, m = self.grid.cell_index(e), self.grid.mag_index(e.magnitude)
            if c is not None and m is not None: rates[c,m] += 1
        return rates/duration*horizon_days


def omori_cdf(s, c: float, p: float) -> np.ndarray:
    """Psi(s) = int_0^s psi, psi(t) = (p-1) c^(p-1) / (t+c)^p (HKJ06 Eq. 12); 0 for s <= 0."""
    s = np.maximum(np.asarray(s, dtype=float), 0.0)
    return 1.0 - (c / (s + c)) ** (p - 1.0)


def omori_pdf(s, c: float, p: float) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return np.where(s > 0, (p - 1.0) * c ** (p - 1.0) / (np.maximum(s, 0.0) + c) ** p, 0.0)


def powerlaw_kernel_density(x, y, d) -> np.ndarray:
    """f(r) = d / (2 pi (r^2 + d^2)^1.5) per km^2: HKJ06 Eq. 17 with C_pl = d/(2 pi), so that
    int_R^2 f = 1 (HKJ06 L185)."""
    u = x * x + y * y + d * d
    return d / (2.0 * math.pi * u * np.sqrt(u))


def _pl_quadrant_mass(x, y, d):
    """int_0^x int_0^y f for f of powerlaw_kernel_density (signed in x and y):
    arctan(|x||y| / (d sqrt(x^2+y^2+d^2))) / (2 pi) (solid angle of a rectangle)."""
    return (np.sign(x) * np.sign(y) / (2.0 * math.pi)
            * np.arctan(np.abs(x) * np.abs(y) / (d * np.sqrt(x * x + y * y + d * d))))


def powerlaw_rect_mass(x1, x2, y1, y2, d):
    """Exact mass of the normalised power-law kernel over [x1,x2] x [y1,y2] (km, parent at 0)."""
    return (_pl_quadrant_mass(x2, y2, d) - _pl_quadrant_mass(x1, y2, d)
            - _pl_quadrant_mass(x2, y1, d) + _pl_quadrant_mass(x1, y1, d))


class ETASLiteBaseline(HistoricalRateBaseline):
    """ETES forecast (HKJ06 Eqs. 9-14, 17, 19, 22) with point-process maximum-likelihood
    background rate ``mu_s`` and productivity ``k``.

    Defaults are HKJ06 Table 1 model 4 (power-law kernel, alpha = 0.8, p = 1.18, f_d = 0.006),
    c = 0.0035 d (L129), d0 = 0.5 km (Eq. 19) and b = 1, m_max = 8 (L139). ``q`` must stay
    1.5 (the kernel exponent of Eq. 17, for which the cell integral is analytic). The minimum
    magnitude m_d is the lowest magnitude edge of the grid. ``k`` and ``mu_s`` are fitted by
    :meth:`fit` on a training period unless given explicitly.

    Expected counts in a window [t, t + Delta) (Eq. 22, integrated in time, space, magnitude):
        N(c, m) = P_m(m) [mu_s mu_0(c) Delta
                          + k sum_i 10^{alpha (m_i - m_d)} (Psi(a_i + Delta) - Psi(a_i)) F_i(c)],
    a_i the parent's age at t and F_i(c) the exact kernel mass in cell c. Used this way (HKJ06's
    direct use of Eq. 9) it omits events triggered by yet-unobserved events inside the window
    (HKJ06 L151-L155), so long windows during sequences are underestimated.

    Review 2026-12-18 (audit/H9_REVIEW.md): two options make ETASLite a complete ETES forecast,
    and both are on by default. Pass ``in_window_cascade=False, decluster_background=False``
    for the earlier (legacy) behaviour, which reproduces the stored H9 "ETASLite" results.

    * ``in_window_cascade``: expected counts include every generation triggered inside the
      window. With branching ratio n = k E[10^(alpha (m - m_d))], W(tau) solves the renewal
      equation W(tau) = 1 + n int_0^tau psi(u) W(tau - u) du (Helmstetter & Sornette 2002,
      Eqs. 7-9), and
          N(c, m) = P_m(m) [mu_s mu_0(c) int_0^Delta W(v) dv
                            + k sum_i 10^{alpha (m_i - m_d)} (I1_i F_i(c) + (Psi_i - I1_i) F'_i(c))],
      Psi_i = int_0^Delta W(v) psi(a_i + Delta - v) dv, I1_i = Psi(a_i + Delta) - Psi(a_i) the
      first generation. F'_i uses d_i + E[d(m)]: the HKJ06 Eq. 17 kernel (q = 1.5) is the
      bivariate Cauchy law, so a child's own offspring are spread with scale d_i + d(m_child).
      The renewal solver is the one the H-JEPA head uses (model_hjepa._solve_volterra_cascade_grid),
      so (c) and ETASLite share identical cascade arithmetic.
    * ``decluster_background``: mu_0 (HKJ06 Eq. 14) is estimated jointly with (mu_s, k) by EM as
      the background-responsibility-weighted histogram (stochastic declustering, Zhuang et al.
      2002) instead of the histogram of all events (aftershocks included).
    """

    def __init__(self, grid, k=None, alpha=0.8, c_days=0.0035, p=1.18, d_km=0.5, q=1.5,
                 f_d=0.006, b=1.0, m_max=8.0, mu_s=None, smoothing=0.1,
                 in_window_cascade=True, decluster_background=True, n_volterra_grid=96,
                 m_d: float | None = None, bg_cascade_spread: str = "in_cell_local",
                 fit_kernel_params: bool = False, max_branching_ratio: float | None = None,
                 causal_rolling_thin_days: float | None = None,
                 stai_mode: str = "none", stai_pi_min: float = 0.02, stai_kappa_max: float = 25.0,
                 fit_spatial_scale: bool = False, n_opt_starts: int = 1,
                 use_analytic_grad: bool = True):
        super().__init__(grid, smoothing)
        self.in_window_cascade, self.decluster_background = bool(in_window_cascade), bool(decluster_background)
        self.n_volterra_grid = int(n_volterra_grid)
        self.fit_kernel_params = bool(fit_kernel_params)
        self.max_branching_ratio = None if max_branching_ratio is None else float(max_branching_ratio)
        if self.max_branching_ratio is not None and not (0.0 < self.max_branching_ratio < 1.0):
            raise ValueError(f"max_branching_ratio must lie in (0, 1), got {self.max_branching_ratio}")
        self.causal_rolling_thin_days = (
            None if causal_rolling_thin_days is None else float(causal_rolling_thin_days)
        )
        if self.causal_rolling_thin_days is not None and self.causal_rolling_thin_days <= 0.0:
            raise ValueError(f"causal_rolling_thin_days must be positive, got {self.causal_rolling_thin_days}")
        if stai_mode not in ("none", "hkj06_dynamic"):
            raise ValueError(f"stai_mode must be 'none' or 'hkj06_dynamic', got {stai_mode!r}")
        self.stai_mode = stai_mode
        self.stai_pi_min = float(stai_pi_min)
        self.stai_kappa_max = float(stai_kappa_max)
        if not (0.0 < self.stai_pi_min <= 1.0) or self.stai_kappa_max < 0.0:
            raise ValueError("Invalid STAI stabilization constants (stai_pi_min, stai_kappa_max)")
        self.fit_spatial_scale = bool(fit_spatial_scale)
        self.n_opt_starts = max(1, int(n_opt_starts))
        self.use_analytic_grad = bool(use_analytic_grad)
        if bg_cascade_spread not in ("in_cell_local", "cauchy_convolved"):
            raise ValueError(f"bg_cascade_spread must be 'in_cell_local' or 'cauchy_convolved', got {bg_cascade_spread!r}")
        self.bg_cascade_spread = bg_cascade_spread
        if q != 1.5:
            raise ValueError("ETASLite uses the HKJ06 power-law kernel exponent 1.5 (Eq. 17)")
        self.k, self.alpha, self.c_days, self.p, self.d_km, self.q = k, alpha, c_days, p, d_km, q
        self.f_d, self.b, self.m_max, self.mu_s = f_d, b, m_max, mu_s
        self.m_d = float(grid.magnitude_edges[0] if m_d is None else m_d)
        if self.m_d >= float(self.m_max):
            raise ValueError(f"m_d ({self.m_d}) must be strictly less than m_max ({self.m_max})")
        if self.m_d > float(grid.magnitude_edges[0]) + 1e-12:
            raise ValueError(f"m_d ({self.m_d}) cannot exceed lowest target magnitude bin ({grid.magnitude_edges[0]})")
        self.mu0 = np.full(grid.n_cells, 1.0 / grid.n_cells)
        self.target_thin_ratio: float | None = None
        self._sub_mags_train: np.ndarray | None = None
        self.fit_info: dict = {}

    # ------------------------------------------------------------------ kernels
    def d_of_m(self, m) -> np.ndarray:
        """Spatial regularisation distance d(m) = d0 + f_d 0.01 10^(0.5 m) km (HKJ06 Eq. 19)."""
        return self.d_km + self.f_d * 0.01 * 10.0 ** (0.5 * np.asarray(m, dtype=float))

    def productivity(self, m) -> np.ndarray:
        """rho(m) / k = 10^(alpha (m - m_d)) (HKJ06 Eq. 11)."""
        return 10.0 ** (self.alpha * (np.asarray(m, dtype=float) - self.m_d))

    def magnitude_bin_probs(self) -> np.ndarray:
        """P_m over the grid's magnitude bins: GR with b on [m_d, m_max] (HKJ06 Eq. 13, L139).

        When ``m_d < grid.magnitude_edges[0]`` and ``target_thin_ratio`` has been calibrated on the
        training period, allocates relative bin weights across ``[m_0, m_max]`` using the complete-target
        GR ``b`` while scaling total ``M >= m_d -> M >= m_0`` probability by ``target_thin_ratio`` so
        sub-threshold detection roll-off never distorts ``M >= 2.8`` magnitude bins.
        """
        m0_tgt = float(self.grid.magnitude_edges[0])
        if self.target_thin_ratio is not None and self.m_d < m0_tgt - 1e-12:
            e = np.clip(np.asarray(self.grid.magnitude_edges, dtype=float), m0_tgt, self.m_max)
            sf = 10.0 ** (-self.b * (e - m0_tgt))
            rel = (sf[:-1] - sf[1:]) / max(1.0 - 10.0 ** (-self.b * (self.m_max - m0_tgt)), 1e-12)
            return float(self.target_thin_ratio) * rel
        e = np.clip(np.asarray(self.grid.magnitude_edges, dtype=float), self.m_d, self.m_max)
        sf = 10.0 ** (-self.b * (e - self.m_d))
        return (sf[:-1] - sf[1:]) / (1.0 - 10.0 ** (-self.b * (self.m_max - self.m_d)))

    def _cell_edges(self):
        g = self.grid
        return np.linspace(g.min_lon, g.max_lon, g.n_lon + 1), np.linspace(g.min_lat, g.max_lat, g.n_lat + 1)

    def mean_child_d(self) -> float:
        """E[d(m)] under P_m: the extra Cauchy scale of a child's offspring.

        When ``m_d < m0_tgt`` and ``target_thin_ratio`` is set, combines exact truncated-GR
        expectation on complete ``[m0_tgt, m_max]`` with the empirical training moment on
        ``[m_d, m0_tgt)`` rather than assuming unthinned GR roll-off below ``m0_tgt``.
        """
        beta, h = self.b * math.log(10.0), 0.5 * math.log(10.0)
        m0_tgt = float(self.grid.magnitude_edges[0])
        if self.target_thin_ratio is not None and self.m_d < m0_tgt - 1e-12:
            r_tgt = float(np.clip(self.target_thin_ratio, 1e-6, 1.0 - 1e-6))
            dm_hi = self.m_max - m0_tgt
            if abs(beta - h) < 1e-12:
                e_pow_hi = beta * dm_hi / max(1.0 - math.exp(-beta * dm_hi), 1e-12)
            else:
                e_pow_hi = (
                    (beta / (beta - h))
                    * (1.0 - math.exp(-(beta - h) * dm_hi))
                    / max(1.0 - math.exp(-beta * dm_hi), 1e-12)
                )
            d_hi = float(self.d_km + self.f_d * 0.01 * (10.0 ** (0.5 * m0_tgt)) * e_pow_hi)
            if self._sub_mags_train is not None and self._sub_mags_train.size > 0:
                d_lo = float(np.mean(self.d_of_m(self._sub_mags_train)))
            else:
                dm_lo = m0_tgt - self.m_d
                if abs(beta - h) < 1e-12:
                    e_pow_lo = beta * dm_lo / max(1.0 - math.exp(-beta * dm_lo), 1e-12)
                else:
                    e_pow_lo = (
                        (beta / (beta - h))
                        * (1.0 - math.exp(-(beta - h) * dm_lo))
                        / max(1.0 - math.exp(-beta * dm_lo), 1e-12)
                    )
                d_lo = float(self.d_km + self.f_d * 0.01 * (10.0 ** (0.5 * self.m_d)) * e_pow_lo)
            return float(r_tgt * d_hi + (1.0 - r_tgt) * d_lo)
        dm = self.m_max - self.m_d
        if abs(beta - h) < 1e-12:
            e_pow = beta * dm / (1.0 - math.exp(-beta * dm))
        else:
            e_pow = beta / (beta - h) * (1.0 - math.exp(-(beta - h) * dm)) / (1.0 - math.exp(-beta * dm))
        return float(self.d_km + self.f_d * 0.01 * 10.0 ** (0.5 * self.m_d) * e_pow)

    def _cell_scale_masses(self, lat, lon, scale_d_km: float) -> np.ndarray:
        """Exact rectangle kernel mass in every cell for isotropic Cauchy scale ``scale_d_km``."""
        lat, lon = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (lat, lon))
        lon_e, lat_e = self._cell_edges()
        xe = (lon_e[None, :] - lon[:, None]) * KM_PER_DEG_LON * np.cos(np.radians(lat))[:, None]
        ye = (lat_e[None, :] - lat[:, None]) * KM_PER_DEG_LAT
        d = np.full((len(lat), 1, 1), float(scale_d_km), dtype=float)
        G = _pl_quadrant_mass(xe[:, None, :], ye[:, :, None], d)
        cell = G[:, 1:, 1:] - G[:, :-1, 1:] - G[:, 1:, :-1] + G[:, :-1, :-1]
        return cell.reshape(len(lat), -1)

    def cell_masses(self, lat, lon, mag, extra_d_km: float = 0.0) -> np.ndarray:
        """F_i(c): exact mass of parent i's kernel in every cell, shape (n_parents, n_cells),
        on the local flat projection x = dlon 111.32 cos(lat_i), y = dlat 110.57 km.
        ``extra_d_km`` widens the kernel scale d(m_i) (used for in-window cascade generations)."""
        lat, lon, mag = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (lat, lon, mag))
        lon_e, lat_e = self._cell_edges()
        xe = (lon_e[None, :] - lon[:, None]) * KM_PER_DEG_LON * np.cos(np.radians(lat))[:, None]
        ye = (lat_e[None, :] - lat[:, None]) * KM_PER_DEG_LAT
        d = (self.d_of_m(mag) + float(extra_d_km))[:, None, None]
        G = _pl_quadrant_mass(xe[:, None, :], ye[:, :, None], d)       # (P, n_lat+1, n_lon+1)
        cell = G[:, 1:, 1:] - G[:, :-1, 1:] - G[:, 1:, :-1] + G[:, :-1, :-1]
        return cell.reshape(len(lat), -1)

    def _arrays(self, events, t_ref: datetime):
        ev = [e for e in events if self.m_d <= e.magnitude <= self.m_max]
        t = np.array([_days(e.time - t_ref) for e in ev], dtype=float)
        lat = np.array([e.latitude for e in ev], dtype=float)
        lon = np.array([e.longitude for e in ev], dtype=float)
        mag = np.array([e.magnitude for e in ev], dtype=float)
        o = np.argsort(t, kind="stable")
        return t[o], lat[o], lon[o], mag[o]

    def _arrays_with_depth(self, events, t_ref: datetime):
        ev = [e for e in events if self.m_d <= e.magnitude <= self.m_max]
        t = np.array([_days(e.time - t_ref) for e in ev], dtype=float)
        lat = np.array([e.latitude for e in ev], dtype=float)
        lon = np.array([e.longitude for e in ev], dtype=float)
        dep = np.array([max(float(e.depth_km), 0.0) for e in ev], dtype=float)
        mag = np.array([e.magnitude for e in ev], dtype=float)
        o = np.argsort(t, kind="stable")
        return t[o], lat[o], lon[o], dep[o], mag[o]

    def _causal_subthreshold_scales(
        self,
        t_all: np.ndarray,
        lat_all: np.ndarray,
        lon_all: np.ndarray,
        mag_all: np.ndarray,
        t_win: np.ndarray,
    ) -> np.ndarray:
        """Compute strictly causal rolling sub-threshold parent completeness factors ``gamma_sub(t_w)``.

        When ``causal_rolling_thin_days`` is active and ``m_d < m0_tgt``, normalizes the local
        ``[t_w - L, t_w)`` sub-threshold ``[m_d, m0_tgt)`` to ``>= m0_tgt`` detection ratio against
        the training-calibrated ``target_thin_ratio`` via Empirical-Bayes shrinkage (pseudocount 50),
        stabilizing forecasts symmetrically under secular seismic network densification.
        """
        n_win = len(t_win)
        m0_tgt = float(self.grid.magnitude_edges[0])
        if (
            self.causal_rolling_thin_days is None
            or self.target_thin_ratio is None
            or self.m_d >= m0_tgt - 1e-12
            or n_win == 0
        ):
            return np.ones(n_win, dtype=np.float64)
        in_reg = self._in_region(lat_all, lon_all)
        t_reg = t_all[in_reg]
        m_reg = mag_all[in_reg]
        if t_reg.size == 0:
            return np.ones(n_win, dtype=np.float64)
        pref_m28 = np.concatenate([[0], np.cumsum((m_reg >= m0_tgt).astype(np.int64))])
        lb = float(self.causal_rolling_thin_days)
        i_lo = np.searchsorted(t_reg, t_win - lb, side="left")
        i_hi = np.searchsorted(t_reg, t_win, side="left")
        n_m20 = np.maximum(i_hi - i_lo, 0).astype(np.float64)
        n_m28 = np.maximum(pref_m28[i_hi] - pref_m28[i_lo], 0).astype(np.float64)
        r_glob = float(np.clip(self.target_thin_ratio, 1e-4, 1.0 - 1e-4))
        r_loc = np.clip((n_m28 + 50.0 * r_glob) / (n_m20 + 50.0), 1e-4, 1.0 - 1e-4)
        gamma = (r_loc * (1.0 - r_glob)) / (r_glob * (1.0 - r_loc))
        return np.clip(gamma, 0.20, 5.0)

    def _cell_of(self, lat, lon):
        g = self.grid
        i = np.clip(((lat - g.min_lat) / (g.max_lat - g.min_lat) * g.n_lat).astype(int), 0, g.n_lat - 1)
        j = np.clip(((lon - g.min_lon) / (g.max_lon - g.min_lon) * g.n_lon).astype(int), 0, g.n_lon - 1)
        return i * g.n_lon + j

    def _in_region(self, lat, lon):
        g = self.grid
        return (lat >= g.min_lat) & (lat <= g.max_lat) & (lon >= g.min_lon) & (lon <= g.max_lon)

    def _region_box_masses_and_grad(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        mag: np.ndarray,
        d_km: float | None = None,
        f_d: float | None = None,
        need_grad: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Exact outer-region kernel mass ``F_i = sum_c F_i(c)`` (1 bounding rectangle) and optional ``(d_0, f_d)`` derivatives."""
        if lat.size == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, (z if need_grad else None), (z if need_grad else None)
        g = self.grid
        d0 = float(self.d_km if d_km is None else d_km)
        fd = float(self.f_d if f_d is None else f_d)
        s_m = 0.01 * (10.0 ** (0.5 * np.asarray(mag, dtype=np.float64)))
        d = d0 + fd * s_m
        cos_l = KM_PER_DEG_LON * np.cos(np.radians(lat))
        x1 = (g.min_lon - lon) * cos_l
        x2 = (g.max_lon - lon) * cos_l
        y1 = (g.min_lat - lat) * KM_PER_DEG_LAT
        y2 = (g.max_lat - lat) * KM_PER_DEG_LAT
        F_reg = np.maximum(powerlaw_rect_mass(x1, x2, y1, y2, d), 0.0)
        if not need_grad:
            return F_reg, None, None

        def _dq_dd(x: np.ndarray, y: np.ndarray, dv: np.ndarray) -> np.ndarray:
            r2 = x * x + y * y
            u = r2 + dv * dv
            sq = np.sqrt(np.maximum(u, 1e-30))
            xy = x * y
            # d/dd [arctan(xy / (d sqrt(r^2 + d^2))) / (2 pi)]
            num = -xy * (r2 + 2.0 * dv * dv)
            den = 2.0 * math.pi * np.maximum(sq * (dv * dv * u + xy * xy), 1e-30)
            return num / den

        dF_dd = _dq_dd(x2, y2, d) - _dq_dd(x1, y2, d) - _dq_dd(x2, y1, d) + _dq_dd(x1, y1, d)
        return F_reg, dF_dd, dF_dd * s_m

    def _causal_stai_mc(
        self,
        t_eval: np.ndarray,
        t_src: np.ndarray,
        mag_src: np.ndarray,
        m_floor: float | None = None,
    ) -> np.ndarray:
        """Dynamic short-term post-mainshock completeness ``Mc(t) = max(m_floor, max_{t_r < t} [M_r - 4.5 - 0.75 log10(t - t_r)])``.

        Follows Helmstetter, Kagan & Jackson (2006, BSSA 96(1), Eq. 15) and Werner, Helmstetter,
        Jackson & Kagan (2011, arXiv:0910.4981, Section 6.3, Eqs. 18-19), strictly causal (``t_r < t``).
        """
        mf = float(self.m_d if m_floor is None else m_floor)
        t_ev = np.asarray(t_eval, dtype=np.float64)
        mc = np.full(t_ev.shape, mf, dtype=np.float64)
        if self.stai_mode != "hkj06_dynamic" or t_ev.size == 0 or t_src.size == 0:
            return mc
        # Werner et al. (2011, p. 25, below Eq. 20): m0(t) is due to all prior m > 5 earthquakes
        big_mk = mag_src > max(5.0, mf + 0.75)
        if not np.any(big_mk):
            return mc
        t_b = t_src[big_mk]
        m_b = mag_src[big_mk]
        order = np.argsort(t_ev, kind="stable")
        t_sorted = t_ev[order]
        mc_sorted = np.full(t_sorted.size, mf, dtype=np.float64)
        m_cap = float(self.m_max) - 0.05
        for tr, mr in zip(t_b, m_b):
            dt_act = min(10.0 ** ((float(mr) - 4.5 - mf) / 0.75), 365.0)
            i0 = int(np.searchsorted(t_sorted, float(tr), side="right"))
            if i0 >= t_sorted.size:
                continue
            i1 = int(np.searchsorted(t_sorted, float(tr) + dt_act, side="right"))
            if i1 <= i0:
                continue
            dt = np.maximum(t_sorted[i0:i1] - float(tr), 1e-5)
            cand = np.minimum(float(mr) - 4.5 - 0.75 * np.log10(dt), m_cap)
            mc_sorted[i0:i1] = np.maximum(mc_sorted[i0:i1], cand)
        mc_out = np.empty_like(mc_sorted)
        mc_out[order] = mc_sorted
        return mc_out

    def _stai_survival_prob(self, mc_vals: np.ndarray, b_val: float | None = None) -> np.ndarray:
        """Detected event fraction ``pi(t) = P(M >= Mc(t) | M >= m_d)`` on ``[m_d, m_max]``."""
        bv = float(self.b if b_val is None else b_val)
        beta = bv * math.log(10.0)
        mc = np.clip(np.asarray(mc_vals, dtype=np.float64), self.m_d, self.m_max)
        m0_tgt = float(self.grid.magnitude_edges[0])
        if self.target_thin_ratio is not None and self.m_d < m0_tgt - 1e-12:
            r_tgt = float(np.clip(self.target_thin_ratio, 1e-6, 1.0 - 1e-6))
            dm_lo = m0_tgt - self.m_d
            dm_hi = self.m_max - m0_tgt
            # Continuous piecewise survival matching target_thin_ratio at m0_tgt
            s_lo_frac = (1.0 - np.exp(-beta * np.clip(mc - self.m_d, 0.0, dm_lo))) / max(1.0 - math.exp(-beta * dm_lo), 1e-12)
            pi_lo = 1.0 - (1.0 - r_tgt) * s_lo_frac
            pi_hi = r_tgt * (
                np.exp(-beta * np.maximum(mc - m0_tgt, 0.0)) - math.exp(-beta * dm_hi)
            ) / max(1.0 - math.exp(-beta * dm_hi), 1e-12)
            return np.clip(np.where(mc <= m0_tgt, pi_lo, pi_hi), 0.0, 1.0)
        span = self.m_max - self.m_d
        return np.clip((np.exp(-beta * (mc - self.m_d)) - math.exp(-beta * span)) / max(1.0 - math.exp(-beta * span), 1e-12), 0.0, 1.0)

    def _stai_effective_productivity_and_grad(
        self,
        mag: np.ndarray,
        mc_at_par: np.ndarray,
        alpha: float,
        need_grad: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Normalized productivity ``rho*(m_i, t_i) / k`` including undetected ``[m_d, Mc(t_i))`` siblings.

        Implements Eq. (20) of Werner, Helmstetter, Jackson & Kagan (2011, arXiv:0910.4981, p. 25),
        stabilized by this study's pre-registered numerical bounds ``(stai_pi_min, stai_kappa_max)``.
        """
        ln10 = math.log(10.0)
        dm_par = np.asarray(mag, dtype=np.float64) - self.m_d
        rho0 = 10.0 ** (float(alpha) * dm_par)
        drho0 = (ln10 * dm_par * rho0) if need_grad else None
        if self.stai_mode != "hkj06_dynamic":
            return rho0, drho0

        dm_c = np.clip(np.asarray(mc_at_par, dtype=np.float64) - self.m_d, 0.0, self.m_max - 0.05 - self.m_d)
        act = dm_c > 1e-9
        if not np.any(act):
            return rho0, drho0

        pi_raw = self._stai_survival_prob(self.m_d + dm_c)
        pi_eff = np.maximum(pi_raw, self.stai_pi_min)
        kappa = np.minimum((1.0 - pi_eff) / pi_eff, self.stai_kappa_max)

        beta = float(self.b) * ln10
        a = float(alpha) * ln10
        dm_a = dm_c[act]
        mc_a = self.m_d + dm_a
        m0_tgt = float(self.grid.magnitude_edges[0])

        def _seg_moment_and_grad(m_lo_arr: np.ndarray, m_hi_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dm_seg = np.maximum(m_hi_arr - m_lo_arr, 0.0)
            has_s = dm_seg > 1e-12
            dm_s = np.where(has_s, dm_seg, 1.0)
            u_s = (beta - a) * dm_s
            den_s = np.maximum(-np.expm1(-beta * dm_s), 1e-15)
            sm = np.abs(u_s) < 1e-4
            u_safe = np.where(sm, 1.0, u_s)
            phi = np.where(sm, 1.0 - 0.5 * u_s + (u_s * u_s) / 6.0 - (u_s ** 3) / 24.0, -np.expm1(-u_safe) / u_safe)
            dphi = np.where(
                sm,
                -0.5 + u_s / 3.0 - (u_s * u_s) / 8.0 + (u_s ** 3) / 30.0,
                (u_safe * np.exp(-u_safe) + np.expm1(-u_safe)) / (u_safe * u_safe),
            )
            shift_m = m_lo_arr - self.m_d
            s1 = 10.0 ** (float(alpha) * shift_m)
            ds1 = ln10 * shift_m * s1
            base_m = (beta * dm_s / den_s) * phi
            dbase_m = (beta * dm_s / den_s) * dphi * (-ln10 * dm_s)
            e_val = np.where(has_s, s1 * base_m, 0.0)
            de_val = np.where(has_s, ds1 * base_m + s1 * dbase_m, 0.0)
            return e_val, de_val

        if self.target_thin_ratio is not None and self.m_d < m0_tgt - 1e-12:
            # Match the exact piecewise r_tgt-thinned probability measure used in _stai_survival_prob
            r_tgt = float(np.clip(self.target_thin_ratio, 1e-6, 1.0 - 1e-6))
            dm_lo_full = m0_tgt - self.m_d
            dm_hi_full = self.m_max - m0_tgt
            hi_lo = np.minimum(mc_a, m0_tgt)
            w_lo = (1.0 - r_tgt) * (-np.expm1(-beta * np.maximum(hi_lo - self.m_d, 0.0))) / max(
                -math.expm1(-beta * dm_lo_full), 1e-15
            )
            w_hi = r_tgt * (-np.expm1(-beta * np.maximum(mc_a - m0_tgt, 0.0))) / max(
                -math.expm1(-beta * dm_hi_full), 1e-15
            )
            w_sum = np.maximum(w_lo + w_hi, 1e-15)
            e_lo, de_lo = _seg_moment_and_grad(np.full_like(mc_a, self.m_d), hi_lo)
            e_hi, de_hi = _seg_moment_and_grad(np.full_like(mc_a, m0_tgt), np.maximum(mc_a, m0_tgt))
            rho_miss = (w_lo * e_lo + w_hi * e_hi) / w_sum
            drho_miss = (w_lo * de_lo + w_hi * de_hi) / w_sum
        else:
            rho_miss, drho_miss = _seg_moment_and_grad(np.full_like(mc_a, self.m_d), mc_a)

        rho_tot = rho0.copy()
        rho_tot[act] = rho_tot[act] + kappa[act] * rho_miss
        if not need_grad or drho0 is None:
            return rho_tot, None

        drho_tot = drho0.copy()
        drho_tot[act] = drho_tot[act] + kappa[act] * drho_miss
        return rho_tot, drho_tot

    def _build_stai_deficit_panels(
        self,
        t_det: np.ndarray,
        mag_det: np.ndarray,
        T: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Build fine disjoint STAI blind-zone panels ``[a_m, b_m)`` with smooth deficit ``D_m = 1 - pi(u)`` in ``[0, T)``.

        Integrating the singular Omori density ``psi(u - t_i; c, p)`` analytically on ``[max(a_m, t_i), b_m)``
        resolves the ``u = t_i^+`` Omori spike for every aftershock ``t_i`` without quadrature aliasing or clamping.
        """
        empty = np.zeros(0, dtype=np.float64)
        if self.stai_mode != "hkj06_dynamic" or T <= 0.0 or t_det.size == 0:
            return empty, empty, empty, float(T)
        big_mk = mag_det > max(5.0, self.m_d + 0.75)
        if not np.any(big_mk):
            return empty, empty, empty, float(T)

        t_b = t_det[big_mk]
        m_b = mag_det[big_mk]
        raw_iv: list[tuple[float, float]] = []
        breaks: list[float] = []
        for tr, mr in zip(t_b, m_b):
            dt_act = min(10.0 ** ((float(mr) - 4.5 - self.m_d) / 0.75), 365.0)
            a0 = max(0.0, float(tr))
            b0 = min(float(T), float(tr) + dt_act)
            if b0 > a0 + 1e-8:
                raw_iv.append((a0, b0))
                if 0.0 < float(tr) < float(T):
                    breaks.append(float(tr))
                log_offs = np.logspace(-5.0, math.log10(max(dt_act, 2e-5)), num=128, endpoint=False)
                lin_offs = np.arange(0.01, dt_act, 0.01, dtype=np.float64)
                for tp in float(tr) + np.concatenate([log_offs, lin_offs]):
                    if a0 < float(tp) < b0:
                        breaks.append(float(tp))
                if b0 < float(T):
                    breaks.append(b0)
        if not raw_iv:
            return empty, empty, empty, float(T)

        raw_iv.sort(key=lambda x: x[0])
        merged: list[list[float]] = [[raw_iv[0][0], raw_iv[0][1]]]
        for a0, b0 in raw_iv[1:]:
            if a0 <= merged[-1][1] + 1e-9:
                merged[-1][1] = max(merged[-1][1], b0)
            else:
                merged.append([a0, b0])

        br_arr = np.unique(np.asarray(breaks, dtype=np.float64)) if breaks else empty
        pan_a_l, pan_b_l = [], []
        for a_m, b_m in merged:
            in_b = br_arr[(br_arr > a_m + 1e-9) & (br_arr < b_m - 1e-9)]
            edges = np.concatenate([[a_m], in_b, [b_m]])
            pan_a_l.append(edges[:-1])
            pan_b_l.append(edges[1:])

        pan_a = np.concatenate(pan_a_l)
        pan_b = np.concatenate(pan_b_l)
        # 3-point Simpson evaluation of smooth D(u) = 1 - pi(Mc(u)) inside each fine sub-panel (a_m, b_m)
        eps_e = 1e-7 * np.maximum(pan_b - pan_a, 1e-9)
        pts_lo = pan_a + eps_e
        pts_mid = 0.5 * (pan_a + pan_b)
        pts_hi = pan_b - eps_e
        d_lo = np.clip(1.0 - self._stai_survival_prob(self._causal_stai_mc(pts_lo, t_det, mag_det, m_floor=self.m_d)), 0.0, 1.0)
        d_mid = np.clip(1.0 - self._stai_survival_prob(self._causal_stai_mc(pts_mid, t_det, mag_det, m_floor=self.m_d)), 0.0, 1.0)
        d_hi = np.clip(1.0 - self._stai_survival_prob(self._causal_stai_mc(pts_hi, t_det, mag_det, m_floor=self.m_d)), 0.0, 1.0)
        pan_def = np.clip((d_lo + 4.0 * d_mid + d_hi) / 6.0, 0.0, 1.0)
        keep_p = (pan_b > pan_a + 1e-12) & (pan_def > 1e-12)
        pan_a = pan_a[keep_p]
        pan_b = pan_b[keep_p]
        pan_def = pan_def[keep_p]
        T_eff = max(float(T) - float(np.sum((pan_b - pan_a) * pan_def)), 1e-6)
        return pan_a, pan_b, pan_def, T_eff

    def _window_detected_bin_factors(
        self,
        t_src: np.ndarray,
        mag_src: np.ndarray,
        t_win: np.ndarray,
        horizon_days: float,
    ) -> np.ndarray:
        """Omori-intensity-weighted detected event thinning per ``(window, target_mag_bin)`` using ONLY pre-``t_win`` events.

        Implements ``STAGE4_TRACK_A_PREREGISTRATION.md`` §3: 'Forecasts are of detected events,
        with Mc(t) computed from events before the issue time only.' Weights within-window
        quadrature nodes ``t_w + v`` by the pre-``t_w`` box-total Omori+background rate profile
        ``Lambda(t_w + v | H_{< t_w})`` so multi-day post-mainshock windows are unbiased under
        rapid early Omori decay.
        """
        n_win = len(t_win)
        n_mag = self.grid.n_mag
        factors = np.ones((n_win, n_mag), dtype=np.float64)
        if self.stai_mode != "hkj06_dynamic" or n_win == 0 or t_src.size == 0:
            return factors

        m0_tgt = float(self.grid.magnitude_edges[0])
        big_mk = mag_src > max(5.0, m0_tgt + 0.75)
        if not np.any(big_mk):
            return factors

        t_b = t_src[big_mk]
        m_b = mag_src[big_mk]
        mc_start = np.full(n_win, m0_tgt, dtype=np.float64)
        for tr, mr in zip(t_b, m_b):
            dt_act = min(10.0 ** ((float(mr) - 4.5 - m0_tgt) / 0.75), 365.0)
            act_w = (t_win > float(tr)) & (t_win <= float(tr) + dt_act)
            if np.any(act_w):
                dt0 = np.maximum(t_win[act_w] - float(tr), 1e-5)
                mc_start[act_w] = np.maximum(mc_start[act_w], float(mr) - 4.5 - 0.75 * np.log10(dt0))

        aff_idx = np.flatnonzero(mc_start > m0_tgt + 1e-9)
        if aff_idx.size == 0:
            return factors

        gl_x, gl_w = np.polynomial.legendre.leggauss(16)
        H = max(float(horizon_days), 1e-6)
        u_q = 0.5 * (gl_x + 1.0)
        v_q = H * (u_q * u_q)
        w_v = gl_w * u_q
        w_v = w_v / w_v.sum()

        edges = np.clip(np.asarray(self.grid.magnitude_edges, dtype=np.float64), m0_tgt, self.m_max)
        beta = float(self.b) * math.log(10.0)
        sf_lo = np.exp(-beta * (edges[:-1] - m0_tgt))
        sf_hi = np.exp(-beta * (edges[1:] - m0_tgt))
        bin_mass = np.maximum(sf_lo - sf_hi, 1e-15)
        m_cap = float(self.m_max) - 0.05

        mu_bg = max(float(self.mu_s) if self.mu_s is not None else 1.0, 1e-4)
        k_val = max(float(self.k) if self.k is not None else 0.0, 0.0)
        c_o = max(float(self.c_days), 1e-5)
        p_o = float(self.p)
        q_o = max(p_o - 1.0, 1e-3)
        alp_o = float(self.alpha)

        for wi in aff_idx:
            tw = float(t_win[wi])
            pre_mk = t_b < tw
            if not np.any(pre_mk):
                continue
            tb_p = t_b[pre_mk][:, None]
            mb_p = m_b[pre_mk][:, None]
            t_pts = tw + v_q[None, :]
            dt_p = np.maximum(t_pts - tb_p, 1e-5)
            mc_pts = np.minimum(np.max(mb_p - 4.5 - 0.75 * np.log10(dt_p), axis=0), m_cap)
            mc_pts = np.clip(mc_pts, m0_tgt, self.m_max)
            mc_clamped = np.clip(mc_pts[:, None], edges[:-1][None, :], edges[1:][None, :])
            det_frac_pts = np.clip((np.exp(-beta * (mc_clamped - m0_tgt)) - sf_hi[None, :]) / bin_mass[None, :], 0.0, 1.0)

            # Weight quadrature nodes by strictly pre-tw causal box intensity profile Lambda(tw + v | H_{< tw})
            i_hi_pre = int(np.searchsorted(t_src, tw, side="left"))
            i_lo_pre = int(np.searchsorted(t_src, tw - 365.0, side="left"))
            if k_val > 0.0 and i_hi_pre > 0:
                if i_lo_pre > 0:
                    old_big = np.flatnonzero(mag_src[:i_lo_pre] >= 4.5)
                    p_sel = np.concatenate([old_big, np.arange(i_lo_pre, i_hi_pre, dtype=np.int64)])
                else:
                    p_sel = np.arange(0, i_hi_pre, dtype=np.int64)
                dt_all = np.maximum(v_q[None, :] + (tw - t_src[p_sel][:, None]), 1e-6)
                rho_all = 10.0 ** (alp_o * np.maximum(mag_src[p_sel] - self.m_d, 0.0))
                om_pts = q_o * (c_o ** q_o) / ((dt_all + c_o) ** p_o)
                lam_pts = mu_bg + k_val * np.sum(rho_all[:, None] * om_pts, axis=0)
                w_eff = w_v * lam_pts
                w_eff = w_eff / max(float(w_eff.sum()), 1e-30)
            else:
                w_eff = w_v
            factors[wi] = w_eff @ det_frac_pts
        return factors

    def _window_subthreshold_detect_scale(
        self,
        t_src: np.ndarray,
        mag_src: np.ndarray,
        t_win: np.ndarray,
        horizon_days: float,
    ) -> np.ndarray:
        """Strictly pre-``t_win`` causal sub-threshold ``[m_d, m0_tgt)`` STAI survival factor ``(W, 1)``."""
        n_win = len(t_win)
        out = np.ones((n_win, 1), dtype=np.float64)
        m0_tgt = float(self.grid.magnitude_edges[0])
        if self.stai_mode != "hkj06_dynamic" or self.m_d >= m0_tgt - 1e-12 or n_win == 0 or t_src.size == 0:
            return out
        big_mk = mag_src > max(5.0, self.m_d + 0.75)
        if not np.any(big_mk):
            return out
        t_b = t_src[big_mk]
        m_b = mag_src[big_mk]
        mc_start = np.full(n_win, self.m_d, dtype=np.float64)
        for tr, mr in zip(t_b, m_b):
            dt_act = min(10.0 ** ((float(mr) - 4.5 - self.m_d) / 0.75), 365.0)
            act_w = (t_win > float(tr)) & (t_win <= float(tr) + dt_act)
            if np.any(act_w):
                dt0 = np.maximum(t_win[act_w] - float(tr), 1e-5)
                mc_start[act_w] = np.maximum(mc_start[act_w], float(mr) - 4.5 - 0.75 * np.log10(dt0))
        aff_idx = np.flatnonzero(mc_start > self.m_d + 1e-9)
        if aff_idx.size == 0:
            return out

        gl_x, gl_w = np.polynomial.legendre.leggauss(12)
        H = max(float(horizon_days), 1e-6)
        u_q = 0.5 * (gl_x + 1.0)
        v_q = H * (u_q * u_q)
        w_v = gl_w * u_q
        w_v = w_v / w_v.sum()
        thin_tgt = float(np.sum(self.magnitude_bin_probs()))
        sub_denom = max(1.0 - thin_tgt, 1e-12)
        for wi in aff_idx:
            tw = float(t_win[wi])
            pre_mk = t_b < tw
            if not np.any(pre_mk):
                continue
            dt_p = np.maximum((tw + v_q[None, :]) - t_b[pre_mk][:, None], 1e-5)
            mc_pts = np.clip(np.max(m_b[pre_mk][:, None] - 4.5 - 0.75 * np.log10(dt_p), axis=0), self.m_d, m0_tgt)
            pi_pts = np.clip((self._stai_survival_prob(mc_pts) - thin_tgt) / sub_denom, 0.0, 1.0)
            out[wi, 0] = float(w_v @ pi_pts)
        return out

    def _compute_trigger_potential_S_and_grads(
        self,
        t: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        mag: np.ndarray,
        mc_par: np.ndarray,
        idx_t: np.ndarray,
        alpha: float,
        c_days: float,
        p: float,
        d_km: float | None = None,
        f_d: float | None = None,
        need_grad: bool = False,
        need_spatial_grad: bool = False,
    ) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
        """Exact float64 trigger potential ``S_j`` and optional analytic partial derivatives wrt ``(alpha, c, p[, d_0, f_d])``."""
        n_tgt = idx_t.size
        S = np.zeros(n_tgt, dtype=np.float64)
        if n_tgt == 0:
            g_empty = (
                {k: np.zeros(0, dtype=np.float64) for k in (("alpha", "c", "p", "d0", "fd") if need_spatial_grad else ("alpha", "c", "p"))}
                if need_grad
                else None
            )
            return S, g_empty

        d0 = float(self.d_km if d_km is None else d_km)
        fd = float(self.f_d if f_d is None else f_d)
        s_m = 0.01 * (10.0 ** (0.5 * mag))
        dd = d0 + fd * s_m
        rho, drho_da = self._stai_effective_productivity_and_grad(mag, mc_par, alpha, need_grad=need_grad)
        cos_lon_par = KM_PER_DEG_LON * np.cos(np.radians(lat))

        g_acc = (
            {k: np.zeros(n_tgt, dtype=np.float64) for k in (("alpha", "c", "p", "d0", "fd") if need_spatial_grad else ("alpha", "c", "p"))}
            if need_grad
            else None
        )

        q_om = float(p) - 1.0
        c_d = float(c_days)
        log_c = math.log(max(c_d, 1e-30))
        inv_qm1 = 1.0 / max(q_om, 1e-15)
        qm1_over_c = q_om / max(c_d, 1e-30)
        om_norm = q_om * (c_d ** q_om) / (2.0 * math.pi)

        use_torch = n_tgt > 1200
        if use_torch:
            import torch

            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            lat_c64 = lat - float(lat.mean())
            lon_c64 = lon - float(lon.mean())
            t_t = torch.from_numpy(t).to(device=dev, dtype=torch.float64)
            lat_t = torch.from_numpy(lat_c64).to(device=dev, dtype=torch.float64)
            lon_t = torch.from_numpy(lon_c64).to(device=dev, dtype=torch.float64)
            cos_t = torch.from_numpy(cos_lon_par).to(device=dev, dtype=torch.float64)
            dd_t = torch.from_numpy(dd).to(device=dev, dtype=torch.float64)
            dd2_t = dd_t * dd_t
            pref_t = torch.from_numpy(rho * om_norm * dd).to(device=dev, dtype=torch.float64)
            da_rat_t = (
                torch.from_numpy(np.where(rho > 1e-300, drho_da / np.maximum(rho, 1e-300), 0.0)).to(device=dev, dtype=torch.float64)
                if (need_grad and drho_da is not None)
                else None
            )
            sm_t = torch.from_numpy(s_m).to(device=dev, dtype=torch.float64) if (need_grad and need_spatial_grad) else None

            neg_p = -float(p)
            p_f = float(p)
            km_lat = float(KM_PER_DEG_LAT)
            # Keep float64 CUDA working memory < 2.2 GB on 23 GB NVIDIA A10
            tgt_chunk = 1024 if dev.type == "cuda" else 384
            par_chunk = 32768 if dev.type == "cuda" else 16384
            with torch.no_grad():
                for s0 in range(0, n_tgt, tgt_chunk):
                    jj = idx_t[s0 : s0 + tgt_chunk]
                    t_jj_min = float(t[jj[0]])
                    t_jj_max = float(t[jj[-1]])
                    n_par = int(np.searchsorted(t, t_jj_max, side="left"))
                    if n_par == 0:
                        continue
                    jj_t = torch.from_numpy(jj).to(device=dev, dtype=torch.long)
                    tj = t_t[jj_t][:, None]
                    laj = lat_t[jj_t][:, None]
                    loj = lon_t[jj_t][:, None]
                    b_len = len(jj)
                    acc_s = torch.zeros(b_len, device=dev, dtype=torch.float64)
                    if need_grad:
                        acc_ga = torch.zeros(b_len, device=dev, dtype=torch.float64)
                        acc_gc = torch.zeros(b_len, device=dev, dtype=torch.float64)
                        acc_gp = torch.zeros(b_len, device=dev, dtype=torch.float64)
                        if need_spatial_grad:
                            acc_gd0 = torch.zeros(b_len, device=dev, dtype=torch.float64)
                            acc_gfd = torch.zeros(b_len, device=dev, dtype=torch.float64)

                    for p0 in range(0, n_par, par_chunk):
                        p1 = min(p0 + par_chunk, n_par)
                        dt_64 = tj - t_t[None, p0:p1]
                        all_pos = float(t[p1 - 1]) < t_jj_min
                        if all_pos:
                            dt_c = dt_64 + c_d
                        else:
                            pos = dt_64 > 0.0
                            dt_c = torch.where(pos, dt_64, torch.zeros_like(dt_64)) + c_d
                        log_dtc = torch.log(dt_c)
                        om = torch.exp(neg_p * log_dtc)
                        dx = (loj - lon_t[None, p0:p1]) * cos_t[None, p0:p1]
                        dy = (laj - lat_t[None, p0:p1]) * km_lat
                        r2 = dx * dx + dy * dy
                        u_sp = r2 + dd2_t[None, p0:p1]
                        kern = pref_t[None, p0:p1] * om * torch.rsqrt(u_sp) / u_sp
                        if not all_pos:
                            kern = torch.where(pos, kern, torch.zeros_like(kern))
                        acc_s += kern.sum(dim=1)
                        if need_grad and da_rat_t is not None:
                            acc_ga += (kern * da_rat_t[None, p0:p1]).sum(dim=1)
                            acc_gc += (kern * (qm1_over_c - p_f / dt_c)).sum(dim=1)
                            acc_gp += (kern * (inv_qm1 + log_c - log_dtc)).sum(dim=1)
                            if need_spatial_grad and sm_t is not None:
                                dlogf_dd = (r2 - 2.0 * dd2_t[None, p0:p1]) / (dd_t[None, p0:p1] * u_sp)
                                kd = kern * dlogf_dd
                                acc_gd0 += kd.sum(dim=1)
                                acc_gfd += (kd * sm_t[None, p0:p1]).sum(dim=1)

                    S[s0 : s0 + b_len] = acc_s.cpu().numpy()
                    if need_grad and g_acc is not None:
                        g_acc["alpha"][s0 : s0 + b_len] = acc_ga.cpu().numpy()
                        g_acc["c"][s0 : s0 + b_len] = acc_gc.cpu().numpy()
                        g_acc["p"][s0 : s0 + b_len] = acc_gp.cpu().numpy()
                        if need_spatial_grad:
                            g_acc["d0"][s0 : s0 + b_len] = acc_gd0.cpu().numpy()
                            g_acc["fd"][s0 : s0 + b_len] = acc_gfd.cpu().numpy()
        else:
            da_rat = np.where(rho > 1e-300, drho_da / np.maximum(rho, 1e-300), 0.0) if (need_grad and drho_da is not None) else None
            dd2 = dd * dd
            pref = rho * om_norm * dd
            par_chunk = 8192
            for s0 in range(0, n_tgt, 256):
                jj = idx_t[s0 : s0 + 256]
                n_par = int(np.searchsorted(t, t[jj].max(), side="left"))
                if n_par == 0:
                    continue
                b_len = len(jj)
                acc_s = np.zeros(b_len, dtype=np.float64)
                if need_grad:
                    acc_ga = np.zeros(b_len, dtype=np.float64)
                    acc_gc = np.zeros(b_len, dtype=np.float64)
                    acc_gp = np.zeros(b_len, dtype=np.float64)
                    if need_spatial_grad:
                        acc_gd0 = np.zeros(b_len, dtype=np.float64)
                        acc_gfd = np.zeros(b_len, dtype=np.float64)
                for p0 in range(0, n_par, par_chunk):
                    p1 = min(p0 + par_chunk, n_par)
                    dt = t[jj][:, None] - t[None, p0:p1]
                    pos = dt > 0.0
                    if not np.any(pos):
                        continue
                    dt_c = np.where(pos, dt, 0.0) + c_d
                    log_dtc = np.log(dt_c)
                    om = np.exp(-float(p) * log_dtc)
                    dx = (lon[jj][:, None] - lon[None, p0:p1]) * cos_lon_par[None, p0:p1]
                    dy = (lat[jj][:, None] - lat[None, p0:p1]) * KM_PER_DEG_LAT
                    r2 = dx * dx + dy * dy
                    u_sp = r2 + dd2[None, p0:p1]
                    kern = np.where(pos, pref[None, p0:p1] * om / (u_sp * np.sqrt(u_sp)), 0.0)
                    acc_s += kern.sum(axis=1)
                    if need_grad and da_rat is not None:
                        acc_ga += (kern * da_rat[None, p0:p1]).sum(axis=1)
                        acc_gc += (kern * (qm1_over_c - float(p) / dt_c)).sum(axis=1)
                        acc_gp += (kern * (inv_qm1 + log_c - log_dtc)).sum(axis=1)
                        if need_spatial_grad:
                            dlogf_dd = (r2 - 2.0 * dd2[None, p0:p1]) / (dd[None, p0:p1] * u_sp)
                            kd = kern * dlogf_dd
                            acc_gd0 += kd.sum(axis=1)
                            acc_gfd += (kd * s_m[None, p0:p1]).sum(axis=1)
                S[s0 : s0 + b_len] = acc_s
                if need_grad and g_acc is not None:
                    g_acc["alpha"][s0 : s0 + b_len] = acc_ga
                    g_acc["c"][s0 : s0 + b_len] = acc_gc
                    g_acc["p"][s0 : s0 + b_len] = acc_gp
                    if need_spatial_grad:
                        g_acc["d0"][s0 : s0 + b_len] = acc_gd0
                        g_acc["fd"][s0 : s0 + b_len] = acc_gfd
        return S, g_acc

    def _mean_productivity_and_grad(self, alpha: float | None = None) -> tuple[float, float]:
        """Exact ``E[10^(alpha (m - m_d))]`` and ``d/d(alpha) E[10^(alpha (m - m_d))]``."""
        alp = float(self.alpha if alpha is None else alpha)
        ln10 = math.log(10.0)
        beta, a = float(self.b) * ln10, alp * ln10

        def _seg_e_and_de(dm: float) -> tuple[float, float]:
            u = (beta - a) * dm
            den = max(1.0 - math.exp(-beta * dm), 1e-15)
            if abs(u) < 1e-4:
                phi = 1.0 - 0.5 * u + (u * u) / 6.0 - (u * u * u) / 24.0
                dphi = -0.5 + u / 3.0 - (u * u) / 8.0 + (u * u * u) / 30.0
            else:
                phi = (1.0 - math.exp(-u)) / u
                dphi = (u * math.exp(-u) - (1.0 - math.exp(-u))) / (u * u)
            pref = (beta * dm) / den
            return pref * phi, pref * dphi * (-ln10 * dm)

        m0_tgt = float(self.grid.magnitude_edges[0])
        if self.target_thin_ratio is not None and self.m_d < m0_tgt - 1e-12:
            r_tgt = float(np.clip(self.target_thin_ratio, 1e-6, 1.0 - 1e-6))
            dm_hi = self.m_max - m0_tgt
            e_hi0, de_hi0 = _seg_e_and_de(dm_hi)
            sh = 10.0 ** (alp * (m0_tgt - self.m_d))
            dsh = ln10 * (m0_tgt - self.m_d) * sh
            e_hi = sh * e_hi0
            de_hi = dsh * e_hi0 + sh * de_hi0
            if self._sub_mags_train is not None and self._sub_mags_train.size > 0:
                dm_s = self._sub_mags_train - self.m_d
                p_s = 10.0 ** (alp * dm_s)
                e_lo = float(np.mean(p_s))
                de_lo = float(np.mean(ln10 * dm_s * p_s))
            else:
                e_lo, de_lo = _seg_e_and_de(m0_tgt - self.m_d)
            return float(r_tgt * e_hi + (1.0 - r_tgt) * e_lo), float(r_tgt * de_hi + (1.0 - r_tgt) * de_lo)
        return _seg_e_and_de(self.m_max - self.m_d)
    def _fit_truncated_gr_b(self, mag_tgt: np.ndarray, m_lo: float | None = None) -> float:
        """Exact maximum-likelihood Gutenberg-Richter b-value on truncated support [m_lo, m_max]."""
        from scipy.optimize import brentq

        m_ref = float(self.m_d if m_lo is None else m_lo)
        m_sub = mag_tgt[mag_tgt >= m_ref]
        if m_sub.size < 20:
            return float(self.b)
        dm_bar = float(np.mean(m_sub - m_ref))
        span = float(self.m_max - m_ref)
        if dm_bar <= 1e-6:
            return 2.2
        if dm_bar >= 0.499 * span:
            return 0.35

        def _score(b_val: float) -> float:
            beta = b_val * math.log(10.0)
            eb = math.exp(min(beta * span, 500.0))
            return (1.0 / beta) - dm_bar - (span / max(eb - 1.0, 1e-300))

        lo, hi = 0.35, 2.20
        if _score(lo) <= 0.0:
            return lo
        if _score(hi) >= 0.0:
            return hi
        return float(brentq(_score, lo, hi, xtol=1e-12))

    def _compute_trigger_potential_S(
        self,
        t: np.ndarray,
        lat: np.ndarray,
        lon: np.ndarray,
        mag: np.ndarray,
        idx_t: np.ndarray,
        alpha: float,
        c_days: float,
        p: float,
        fast_approx_lookback_days: float | None = None,
        use_fp32_kernel: bool = False,
    ) -> np.ndarray:
        """Compute S_j = sum_{t_i < t_j} rho_i(alpha) psi(t_j - t_i; c, p) f(r_j - r_i; d_i)."""
        rho = 10.0 ** (float(alpha) * (mag - self.m_d))
        dd = self.d_of_m(mag)
        cos_lon_par = KM_PER_DEG_LON * np.cos(np.radians(lat))
        S = np.zeros(idx_t.size, dtype=float)
        if idx_t.size == 0:
            return S

        use_torch = idx_t.size > 2500
        if use_torch:
            import torch

            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            k_dt = torch.float32 if use_fp32_kernel else torch.float64
            # Always keep timestamps in float64 and mean-center (lat, lon) in float64 before float32 upload
            # so co-located aftershock pairs retain sub-centimeter precision without 120-deg float32 cancellation!
            lat_c64 = lat - float(lat.mean())
            lon_c64 = lon - float(lon.mean())
            t_t = torch.from_numpy(t).to(device=dev, dtype=torch.float64)
            lat_t = torch.from_numpy(lat_c64).to(device=dev, dtype=k_dt)
            lon_t = torch.from_numpy(lon_c64).to(device=dev, dtype=k_dt)
            cos_t = torch.from_numpy(cos_lon_par).to(device=dev, dtype=k_dt)
            dd2_t = torch.from_numpy(dd * dd).to(device=dev, dtype=k_dt)
            pref_np = rho * ((float(p) - 1.0) * (float(c_days) ** (float(p) - 1.0))) * dd / (2.0 * math.pi)
            pref_t = torch.from_numpy(pref_np).to(device=dev, dtype=k_dt)
            big_idx_t = (
                torch.from_numpy(np.flatnonzero(mag >= self.m_d + 1.2)).to(device=dev, dtype=torch.long)
                if fast_approx_lookback_days is not None
                else None
            )
            neg_p = -float(p)
            c_d = float(c_days)
            km_lat = float(KM_PER_DEG_LAT)
            tgt_chunk = (2048 if use_fp32_kernel else 1024) if dev.type == "cuda" else (1024 if use_fp32_kernel else 512)
            par_chunk = 65536 if dev.type == "cuda" else 32768
            with torch.no_grad():
                for s0 in range(0, idx_t.size, tgt_chunk):
                    jj = idx_t[s0:s0 + tgt_chunk]
                    t_jj_min = float(t[jj[0]])
                    t_jj_max = float(t[jj[-1]])
                    n_par = int(np.searchsorted(t, t_jj_max, side="left"))
                    if n_par == 0:
                        continue
                    jj_t = torch.from_numpy(jj).to(device=dev, dtype=torch.long)
                    tj = t_t[jj_t][:, None]
                    laj = lat_t[jj_t][:, None]
                    loj = lon_t[jj_t][:, None]
                    acc_s = torch.zeros(len(jj), device=dev, dtype=torch.float64)

                    if fast_approx_lookback_days is not None:
                        p_lo = int(np.searchsorted(t, t_jj_min - float(fast_approx_lookback_days), side="left"))
                    else:
                        p_lo = 0

                    for p0 in range(p_lo, n_par, par_chunk):
                        p1 = min(p0 + par_chunk, n_par)
                        dt_64 = tj - t_t[None, p0:p1]
                        if float(t[p1 - 1]) < t_jj_min:
                            # Strictly past parent block: dt > 0 identically for all pairs (zero mask allocation!)
                            dt_c = dt_64.to(k_dt) + c_d
                            om = torch.exp(neg_p * torch.log(dt_c))
                            dx = (loj - lon_t[None, p0:p1]) * cos_t[None, p0:p1]
                            dy = (laj - lat_t[None, p0:p1]) * km_lat
                            u_sp = dx * dx + dy * dy + dd2_t[None, p0:p1]
                            kern = pref_t[None, p0:p1] * om * torch.rsqrt(u_sp) / u_sp
                            acc_s += kern.sum(dim=1, dtype=torch.float64)
                        else:
                            pos = dt_64 > 0.0
                            dt_c = torch.where(pos, dt_64, torch.zeros_like(dt_64)).to(k_dt) + c_d
                            om = torch.exp(neg_p * torch.log(dt_c))
                            dx = (loj - lon_t[None, p0:p1]) * cos_t[None, p0:p1]
                            dy = (laj - lat_t[None, p0:p1]) * km_lat
                            u_sp = dx * dx + dy * dy + dd2_t[None, p0:p1]
                            kern = pref_t[None, p0:p1] * om * torch.rsqrt(u_sp) / u_sp
                            acc_s += torch.where(pos, kern, torch.zeros_like(kern)).sum(dim=1, dtype=torch.float64)

                    if p_lo > 0 and big_idx_t is not None and big_idx_t.numel() > 0:
                        old_big = big_idx_t[big_idx_t < p_lo]
                        if old_big.numel() > 0:
                            dt_64 = tj - t_t[old_big][None, :]
                            dt_c = dt_64.clamp_min(0.0).to(k_dt) + c_d
                            om = torch.exp(neg_p * torch.log(dt_c))
                            dx = (loj - lon_t[old_big][None, :]) * cos_t[old_big][None, :]
                            dy = (laj - lat_t[old_big][None, :]) * km_lat
                            u_sp = dx * dx + dy * dy + dd2_t[old_big][None, :]
                            kern = pref_t[old_big][None, :] * om * torch.rsqrt(u_sp) / u_sp
                            pos = dt_64 > 0.0
                            acc_s += torch.where(pos, kern, torch.zeros_like(kern)).sum(dim=1, dtype=torch.float64)

                    S[s0:s0 + len(jj)] = acc_s.cpu().numpy()
        else:
            par_chunk = 16384
            for s0 in range(0, idx_t.size, 256):
                jj = idx_t[s0:s0 + 256]
                n_par = int(np.searchsorted(t, t[jj].max(), side="left"))
                if n_par == 0:
                    continue
                acc_s = np.zeros(len(jj), dtype=float)
                for p0 in range(0, n_par, par_chunk):
                    p1 = min(p0 + par_chunk, n_par)
                    dt = t[jj][:, None] - t[None, p0:p1]
                    x = (lon[jj][:, None] - lon[None, p0:p1]) * cos_lon_par[None, p0:p1]
                    y = (lat[jj][:, None] - lat[None, p0:p1]) * KM_PER_DEG_LAT
                    contrib = rho[None, p0:p1] * omori_pdf(dt, c_days, p) * powerlaw_kernel_density(x, y, dd[None, p0:p1])
                    acc_s += np.where(dt > 0, contrib, 0.0).sum(axis=1)
                S[s0:s0 + len(jj)] = acc_s
        return S

    def _em_solve_rates(
        self,
        S: np.ndarray,
        comp_k: float,
        cell_t: np.ndarray,
        area: np.ndarray,
        mu0_init: np.ndarray,
        T: float,
        update_mu0: bool,
        k_max: float | None,
        max_iter: int,
        tol: float,
    ) -> tuple[float, float, np.ndarray, int, bool, float]:
        """Exact (or subcritical-box-projected) EM solver for (mu_s, k, mu0) given S and comp_k."""
        g = self.grid
        n = cell_t.size
        mu0 = mu0_init.copy()
        u = mu0[cell_t] / area[cell_t]
        mu_s = 0.5 * n / max(T, 1e-12)
        k = 0.5 * n / max(comp_k, 1e-12)
        if k_max is not None:
            k = min(k, k_max)
        done = False
        it = 0
        for it in range(max_iter):
            bg, tr = mu_s * u, k * S
            phi = bg / np.maximum(bg + tr, 1e-300)
            mu_new = float(phi.sum() / max(T, 1e-12))
            k_new = float((n - phi.sum()) / max(comp_k, 1e-300))
            if k_max is not None and k_new > k_max:
                k_new = float(k_max)
            done = abs(mu_new - mu_s) <= tol * max(mu_s, 1e-12) and abs(k_new - k) <= tol * max(k, 1e-12)
            if update_mu0:
                hist = np.bincount(cell_t, weights=phi, minlength=g.n_cells) + self.smoothing
                mu0_new = hist / hist.sum()
                done = done and float(np.abs(mu0_new - mu0).max()) <= tol
                mu0 = mu0_new
                u = mu0[cell_t] / area[cell_t]
            mu_s, k = mu_new, k_new
            if done:
                break
        lam = np.maximum(mu_s * u + k * S, 1e-300)
        ll = float(np.log(lam).sum() - mu_s * T - k * comp_k)
        return mu_s, k, mu0, it + 1, done, ll

    # ------------------------------------------------------------------ fitting
    def fit(self, events: list[EarthquakeEvent], t_start: datetime, t_end: datetime,
            background_probs: np.ndarray | None = None, max_iter: int = 2000, tol: float = 1e-10) -> dict:
        """Maximum-likelihood fitting on the training period [t_start, t_end).

        Supports:
          - Fixed-parameter EM (``fit_kernel_params=False``), optionally with STAI ``stai_mode='hkj06_dynamic'`` (Candidate 1C).
          - Single-start or multi-start (``n_opt_starts >= 4``) float64 analytic-gradient profile MLE over
            ``(alpha, c_days, p)`` (Candidate 1A) or ``(alpha, c_days, p, d_km, f_d)`` (Candidate 1B, ``fit_spatial_scale=True``),
            recording full ``STAGE4_TRACK_A_PREREGISTRATION.md`` §3 Gate 1 convergence diagnostics.
        """
        g = self.grid
        t_raw, lat_raw, lon_raw, mag_raw = self._arrays([e for e in events if e.time < t_end], t_start)
        T = _days(t_end - t_start)

        # Apply STAI event selection m_i >= Mc(t_i) (Werner et al. 2011 Eqs. 18-19; STAGE4_TRACK_A_PREREGISTRATION.md §3)
        if self.stai_mode == "hkj06_dynamic" and t_raw.size > 0:
            mc_raw = self._causal_stai_mc(t_raw, t_raw, mag_raw, m_floor=self.m_d)
            det_keep = mag_raw >= (mc_raw - 1e-12)
            n_stai_censored_in_span = int(np.sum((t_raw >= 0.0) & self._in_region(lat_raw, lon_raw) & (~det_keep)))
            t, lat, lon, mag, mc_par = (
                t_raw[det_keep],
                lat_raw[det_keep],
                lon_raw[det_keep],
                mag_raw[det_keep],
                mc_raw[det_keep],
            )
        else:
            n_stai_censored_in_span = 0
            t, lat, lon, mag = t_raw, lat_raw, lon_raw, mag_raw
            mc_par = np.full(t.size, self.m_d, dtype=np.float64)

        tgt = (t >= 0.0) & self._in_region(lat, lon)
        idx_t = np.flatnonzero(tgt)
        update_mu0 = background_probs is None and self.decluster_background
        if background_probs is None:
            hist = np.bincount(self._cell_of(lat[tgt], lon[tgt]), minlength=g.n_cells).astype(float) + self.smoothing
            mu0_init = hist / hist.sum()
        else:
            mu0_init = np.asarray(background_probs, dtype=float)
            mu0_init = mu0_init / mu0_init.sum()
        lon_e, lat_e = self._cell_edges()
        i_lat, _ = np.divmod(np.arange(g.n_cells), g.n_lon)
        lat_c = 0.5 * (lat_e[i_lat] + lat_e[i_lat + 1])
        area = (lon_e[1] - lon_e[0]) * KM_PER_DEG_LON * np.cos(np.radians(lat_c)) * (lat_e[1] - lat_e[0]) * KM_PER_DEG_LAT

        cell_t = self._cell_of(lat[idx_t], lon[idx_t])

        eff_max_br = self.max_branching_ratio
        if self.fit_kernel_params and eff_max_br is None and self.in_window_cascade:
            eff_max_br = 0.99 if (self.stai_mode == "hkj06_dynamic" or self.n_opt_starts >= 4) else 0.985

        m0_tgt = float(g.magnitude_edges[0])
        # Fit GR b strictly on STAI-complete target events m >= max(m0_tgt, Mc(t))
        if (self.fit_kernel_params or self.stai_mode == "hkj06_dynamic") and idx_t.size >= 25:
            quiet_tgt = mag[idx_t][mc_par[idx_t] <= m0_tgt + 1e-9]
            m_pool_b = quiet_tgt if np.sum(quiet_tgt >= m0_tgt) >= 25 else mag[idx_t]
            m_fit_lo = m0_tgt if (np.sum(m_pool_b >= m0_tgt) >= 25) else self.m_d
            self.b = self._fit_truncated_gr_b(m_pool_b, m_lo=m_fit_lo)

        if (self.fit_kernel_params or self.causal_rolling_thin_days is not None or self.stai_mode == "hkj06_dynamic") and self.m_d < m0_tgt - 1e-12 and idx_t.size > 0:
            # Estimate baseline sub-threshold thin ratio on non-STAI quiet periods (Mc(t) == m_d)
            quiet_mk = mc_par[idx_t] <= self.m_d + 1e-9
            idx_q = idx_t[quiet_mk] if int(np.sum(quiet_mk)) >= 25 else idx_t
            sub_mk = (mag[idx_q] >= self.m_d) & (mag[idx_q] < m0_tgt)
            self._sub_mags_train = mag[idx_q][sub_mk].copy() if np.any(sub_mk) else None
            self.target_thin_ratio = float(np.sum(mag[idx_q] >= m0_tgt)) / float(max(idx_q.size, 1))
        else:
            self._sub_mags_train = None
            self.target_thin_ratio = None

        pan_a_stai, pan_b_stai, pan_def_stai, T_eff = self._build_stai_deficit_panels(t, mag, T)
        log_pi_obs_sum = (
            float(np.sum(np.log(np.maximum(self._stai_survival_prob(mc_par[idx_t]), 1e-30))))
            if (self.stai_mode == "hkj06_dynamic" and idx_t.size > 0)
            else 0.0
        )

        def _omori_comp_and_grads(cd: float, pv: float, need_g: bool) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
            t_hi = np.maximum(T - t, 0.0)
            t_lo = np.maximum(-t, 0.0)
            q_v = pv - 1.0
            lp_hi = np.log1p(t_hi / cd)
            lp_lo = np.log1p(t_lo / cd)
            g_hi = np.exp(-q_v * lp_hi)
            g_lo = np.exp(-q_v * lp_lo)
            psi_int = np.maximum(g_lo - g_hi, 0.0)
            dpsi_dc = dpsi_dp = None
            if need_g:
                dg_hi_dc = q_v * g_hi * (t_hi / (cd * (t_hi + cd)))
                dg_lo_dc = q_v * g_lo * (t_lo / (cd * (t_lo + cd)))
                dpsi_dc = dg_lo_dc - dg_hi_dc
                dg_hi_dp = -g_hi * lp_hi
                dg_lo_dp = -g_lo * lp_lo
                dpsi_dp = dg_lo_dp - dg_hi_dp
            if pan_a_stai.size > 0 and t.size > 0:
                # Exact analytical integration of psi(u - t_i; cd, pv) across fine STAI panels [max(a_m, t_i), b_m)
                def_int = np.zeros(t.size, dtype=np.float64)
                def_dc = np.zeros(t.size, dtype=np.float64) if need_g else None
                def_dp = np.zeros(t.size, dtype=np.float64) if need_g else None
                for p0 in range(0, t.size, 2048):
                    p1 = min(p0 + 2048, t.size)
                    tp_b = t[p0:p1, None]
                    u_lo = np.maximum(pan_a_stai[None, :], np.maximum(tp_b, 0.0))
                    u_hi = np.maximum(pan_b_stai[None, :], u_lo)
                    s_lo = u_lo - tp_b
                    s_hi = u_hi - tp_b
                    l_lo = np.log1p(s_lo / cd)
                    l_hi = np.log1p(s_hi / cd)
                    e_lo = np.exp(-q_v * l_lo)
                    e_hi = np.exp(-q_v * l_hi)
                    def_int[p0:p1] = (e_lo - e_hi) @ pan_def_stai
                    if need_g and def_dc is not None and def_dp is not None:
                        de_lo_c = q_v * e_lo * (s_lo / (cd * (s_lo + cd)))
                        de_hi_c = q_v * e_hi * (s_hi / (cd * (s_hi + cd)))
                        def_dc[p0:p1] = (de_lo_c - de_hi_c) @ pan_def_stai
                        def_dp[p0:p1] = ((-e_lo * l_lo) - (-e_hi * l_hi)) @ pan_def_stai
                psi_int = np.maximum(psi_int - def_int, 0.0)
                if need_g and dpsi_dc is not None and dpsi_dp is not None and def_dc is not None and def_dp is not None:
                    dpsi_dc = dpsi_dc - def_dc
                    dpsi_dp = dpsi_dp - def_dp
            return psi_int, dpsi_dc, dpsi_dp

        opt_nit = 0
        opt_converged = True
        gate1_diag: dict | None = None

        use_stage4_multistart = self.fit_kernel_params and (
            self.use_analytic_grad and (self.stai_mode == "hkj06_dynamic" or self.fit_spatial_scale or self.n_opt_starts > 1)
        )

        if use_stage4_multistart and idx_t.size >= 25:
            from scipy.optimize import minimize

            alp_lo, alp_hi = 0.08, 1.45
            c_lo, c_hi = 1e-4, 0.50
            p_lo_b, p_hi_b = 1.015, 1.95
            d0_lo, d0_hi = 0.15, 6.0
            fd_lo, fd_hi = 5e-4, 0.80
            u_bound = 9.0

            F_reg_fixed, _, _ = (
                (np.zeros(0, dtype=np.float64), None, None)
                if self.fit_spatial_scale
                else self._region_box_masses_and_grad(lat, lon, mag, need_grad=False)
            )

            def _sig(x: float) -> float:
                xc = float(np.clip(x, -30.0, 30.0))
                return 1.0 / (1.0 + math.exp(-xc))

            def _unpack_u(th_u: np.ndarray) -> tuple[tuple[float, float, float, float, float], np.ndarray]:
                s0, s1, s2 = _sig(th_u[0]), _sig(th_u[1]), _sig(th_u[2])
                alp = alp_lo + (alp_hi - alp_lo) * s0
                jac0 = (alp_hi - alp_lo) * s0 * (1.0 - s0)
                l_cr = math.log(c_hi / c_lo)
                cd = c_lo * math.exp(l_cr * s1)
                jac1 = cd * l_cr * s1 * (1.0 - s1)
                pv = p_lo_b + (p_hi_b - p_lo_b) * s2
                jac2 = (p_hi_b - p_lo_b) * s2 * (1.0 - s2)
                if self.fit_spatial_scale:
                    s3, s4 = _sig(th_u[3]), _sig(th_u[4])
                    l_dr = math.log(d0_hi / d0_lo)
                    l_fr = math.log(fd_hi / fd_lo)
                    d0v = d0_lo * math.exp(l_dr * s3)
                    fdv = fd_lo * math.exp(l_fr * s4)
                    jac = np.array([jac0, jac1, jac2, d0v * l_dr * s3 * (1.0 - s3), fdv * l_fr * s4 * (1.0 - s4)], dtype=np.float64)
                else:
                    d0v, fdv = float(self.d_km), float(self.f_d)
                    jac = np.array([jac0, jac1, jac2], dtype=np.float64)
                return (alp, cd, pv, d0v, fdv), jac

            def _logit_lin(v: float, lo: float, hi: float) -> float:
                r = min(max((v - lo) / (hi - lo), 1e-4), 1.0 - 1e-4)
                return math.log(r / (1.0 - r))

            def _logit_log(v: float, lo: float, hi: float) -> float:
                r = min(max(math.log(max(v, lo * 1.0002) / lo) / math.log(hi / lo), 1e-4), 1.0 - 1e-4)
                return math.log(r / (1.0 - r))

            def _pack_u(a_v: float, c_v: float, p_v: float, d0_v: float, fd_v: float) -> np.ndarray:
                base = [_logit_lin(a_v, alp_lo, alp_hi), _logit_log(c_v, c_lo, c_hi), _logit_lin(p_v, p_lo_b, p_hi_b)]
                if self.fit_spatial_scale:
                    base.extend([_logit_log(d0_v, d0_lo, d0_hi), _logit_log(fd_v, fd_lo, fd_hi)])
                return np.asarray(base, dtype=np.float64)

            val_grad_cache: dict[tuple[float, ...], tuple[float, np.ndarray]] = {}

            def _neg_pen_ll_and_grad(th_u: np.ndarray) -> tuple[float, np.ndarray]:
                key = tuple(round(float(v), 12) for v in th_u)
                hit = val_grad_cache.get(key)
                if hit is not None:
                    return hit

                (alp, cd, pv, d0v, fdv), jac_u = _unpack_u(th_u)
                self.alpha, self.c_days, self.p, self.d_km, self.f_d = alp, cd, pv, d0v, fdv
                mp, dmp_da = self._mean_productivity_and_grad(alp)
                k_cap = (eff_max_br / mp) if eff_max_br is not None else None

                rho_v, drho_da = self._stai_effective_productivity_and_grad(mag, mc_par, alp, need_grad=True)
                assert drho_da is not None
                psi_int, dpsi_dc, dpsi_dp = _omori_comp_and_grads(cd, pv, need_g=True)
                assert dpsi_dc is not None and dpsi_dp is not None

                if self.fit_spatial_scale:
                    F_reg, dF_dd0, dF_dfd = self._region_box_masses_and_grad(
                        lat, lon, mag, d_km=d0v, f_d=fdv, need_grad=True
                    )
                else:
                    F_reg, dF_dd0, dF_dfd = F_reg_fixed, None, None

                ck = float(np.sum(rho_v * psi_int * F_reg))
                S_v, gS = self._compute_trigger_potential_S_and_grads(
                    t,
                    lat,
                    lon,
                    mag,
                    mc_par,
                    idx_t,
                    alp,
                    cd,
                    pv,
                    d_km=d0v,
                    f_d=fdv,
                    need_grad=True,
                    need_spatial_grad=self.fit_spatial_scale,
                )
                assert gS is not None
                mu_v, k_v, mu0_v, _, _, ll_raw = self._em_solve_rates(
                    S_v, ck, cell_t, area, mu0_init, T_eff, update_mu0, k_cap, max_iter=800, tol=1e-11
                )
                pen_prior = (float(self.smoothing) * float(np.sum(np.log(np.maximum(mu0_v, 1e-300))))) if update_mu0 else 0.0
                ll_pen = ll_raw + pen_prior + log_pi_obs_sum

                u_v = mu0_v[cell_t] / area[cell_t]
                lam_v = np.maximum(mu_v * u_v + k_v * S_v, 1e-300)
                w_k_over_lam = k_v / lam_v

                dck_da = float(np.sum(drho_da * psi_int * F_reg))
                dck_dc = float(np.sum(rho_v * dpsi_dc * F_reg))
                dck_dp = float(np.sum(rho_v * dpsi_dp * F_reg))

                dl_da = float(np.sum(w_k_over_lam * gS["alpha"])) - k_v * dck_da
                if k_cap is not None and abs(k_v - k_cap) <= 1e-12 * max(k_cap, 1.0):
                    # Exact chain rule along active branching-cap manifold k_cap(alpha) = n_max / mp(alpha)
                    dl_dk = float(np.sum(S_v / lam_v)) - ck
                    dkcap_da = -(k_cap / max(mp, 1e-30)) * dmp_da
                    dl_da += dl_dk * dkcap_da

                dl_dc = float(np.sum(w_k_over_lam * gS["c"])) - k_v * dck_dc
                dl_dp = float(np.sum(w_k_over_lam * gS["p"])) - k_v * dck_dp

                if self.fit_spatial_scale and dF_dd0 is not None and dF_dfd is not None:
                    dck_dd0 = float(np.sum(rho_v * psi_int * dF_dd0))
                    dck_dfd = float(np.sum(rho_v * psi_int * dF_dfd))
                    dl_dd0 = float(np.sum(w_k_over_lam * gS["d0"])) - k_v * dck_dd0
                    dl_dfd = float(np.sum(w_k_over_lam * gS["fd"])) - k_v * dck_dfd
                    grad_phys = np.array([dl_da, dl_dc, dl_dp, dl_dd0, dl_dfd], dtype=np.float64)
                else:
                    grad_phys = np.array([dl_da, dl_dc, dl_dp], dtype=np.float64)

                neg_val = -float(ll_pen)
                neg_grad_u = -(grad_phys * jac_u)
                val_grad_cache[key] = (neg_val, neg_grad_u)
                return neg_val, neg_grad_u

            cand_templates = [
                (float(self.alpha), float(self.c_days), float(self.p), float(self.d_km), float(self.f_d)),
                (0.78, 0.005, 1.18, 0.50, 0.08 if self.fit_spatial_scale else float(self.f_d)),
                (0.45, 0.015, 1.12, 0.80 if self.fit_spatial_scale else float(self.d_km), 0.015 if self.fit_spatial_scale else float(self.f_d)),
                (0.92, 0.002, 1.26, 0.35 if self.fit_spatial_scale else float(self.d_km), 0.22 if self.fit_spatial_scale else float(self.f_d)),
                (0.62, 0.009, 1.20, 1.20 if self.fit_spatial_scale else float(self.d_km), 0.04 if self.fit_spatial_scale else float(self.f_d)),
                (0.36, 0.022, 1.15, 0.55 if self.fit_spatial_scale else float(self.d_km), 0.14 if self.fit_spatial_scale else float(self.f_d)),
            ]
            n_st = max(self.n_opt_starts, 1)
            starts_u = [_pack_u(*cand_templates[i % len(cand_templates)]) for i in range(n_st)]
            dim_u = starts_u[0].size
            bnds_u = [(-u_bound, u_bound)] * dim_u

            start_records: list[dict] = []
            best_fun = float("inf")
            best_u = starts_u[0]
            total_nit = 0

            for s_idx, x0_u in enumerate(starts_u):
                res_s = minimize(
                    _neg_pen_ll_and_grad,
                    x0_u,
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bnds_u,
                    options={"maxiter": 140, "maxfun": 450, "ftol": 1e-13, "gtol": 1e-6},
                )
                x_s = np.asarray(res_s.x, dtype=np.float64)
                f_s, g_u_s = _neg_pen_ll_and_grad(x_s)
                # Projected gradient on [-u_bound, u_bound]^d
                proj_g = np.where(
                    (x_s <= -u_bound + 1e-9) & (g_u_s > 0.0),
                    0.0,
                    np.where((x_s >= u_bound - 1e-9) & (g_u_s < 0.0), 0.0, g_u_s),
                )
                (a_s, c_s, p_s, d0_s, fd_s), jac_s = _unpack_u(x_s)
                # Prevent sigmoid Jacobian squashing near |u| -> u_bound from hiding physical bound hits or gradients:
                # |u| >= 5.5 corresponds to < 0.41% of physical box span from a parameter bound.
                on_box = bool(np.any(np.abs(x_s) >= 5.5))
                phys_scales = (
                    np.array([1.0, c_s, max(p_s - 1.0, 1e-3), d0_s, fd_s], dtype=np.float64)
                    if self.fit_spatial_scale
                    else np.array([1.0, c_s, max(p_s - 1.0, 1e-3)], dtype=np.float64)
                )
                phys_scaled_g = (proj_g / np.maximum(jac_s, 1e-12)) * phys_scales
                pg_inf = float(max(np.max(np.abs(proj_g)), 0.1 * np.max(np.abs(phys_scaled_g)) if not on_box else np.max(np.abs(proj_g))))
                self.alpha, self.c_days, self.p, self.d_km, self.f_d = a_s, c_s, p_s, d0_s, fd_s
                mp_s, _ = self._mean_productivity_and_grad(a_s)
                k_cap_s = (eff_max_br / mp_s) if eff_max_br is not None else None
                rho_s, _ = self._stai_effective_productivity_and_grad(mag, mc_par, a_s, need_grad=False)
                psi_s, _, _ = _omori_comp_and_grads(c_s, p_s, need_g=False)
                F_s, _, _ = (
                    self._region_box_masses_and_grad(lat, lon, mag, d_km=d0_s, f_d=fd_s, need_grad=False)
                    if self.fit_spatial_scale
                    else (F_reg_fixed, None, None)
                )
                S_s, _ = self._compute_trigger_potential_S_and_grads(
                    t, lat, lon, mag, mc_par, idx_t, a_s, c_s, p_s, d_km=d0_s, f_d=fd_s, need_grad=False
                )
                mu_s_i, k_s_i, _, _, em_ok_s, ll_raw_s = self._em_solve_rates(
                    S_s, float(np.sum(rho_s * psi_s * F_s)), cell_t, area, mu0_init, T_eff, update_mu0, k_cap_s, max_iter=1000, tol=1e-11
                )
                n_br_s = float(k_s_i * mp_s)
                conv_s = bool((bool(res_s.success) or pg_inf <= 1e-4) and pg_inf <= 1e-4 and (not on_box) and em_ok_s)
                nit_s = int(getattr(res_s, "nit", 0))
                total_nit += nit_s
                start_records.append(
                    {
                        "start_idx": s_idx,
                        "converged": conv_s,
                        "scipy_success": bool(res_s.success),
                        "nit": nit_s,
                        "proj_grad_inf_norm": pg_inf,
                        "on_box_bound": on_box,
                        "neg_pen_ll": float(f_s),
                        "loglik": float(ll_raw_s + log_pi_obs_sum),
                        "alpha": float(a_s),
                        "c_days": float(c_s),
                        "p": float(p_s),
                        "d_km": float(d0_s),
                        "f_d": float(fd_s),
                        "mu_s": float(mu_s_i),
                        "k": float(k_s_i),
                        "branching_ratio": n_br_s,
                    }
                )
                if f_s < best_fun:
                    best_fun = f_s
                    best_u = x_s.copy()

            (self.alpha, self.c_days, self.p, self.d_km, self.f_d), _ = _unpack_u(best_u)
            opt_nit = total_nit
            alphas_st = [r["alpha"] for r in start_records]
            ns_st = [r["branching_ratio"] for r in start_records]
            all_conv = all(r["converged"] for r in start_records)
            max_pg = max(r["proj_grad_inf_norm"] for r in start_records)
            alpha_sp = float(max(alphas_st) - min(alphas_st)) if len(alphas_st) > 1 else 0.0
            n_sp = float(max(ns_st) - min(ns_st)) if len(ns_st) > 1 else 0.0
            no_box = all(not r["on_box_bound"] for r in start_records)
            best_rec = min(start_records, key=lambda r: r["neg_pen_ll"])
            cap_not_bind = bool(best_rec["branching_ratio"] < 0.985)
            opt_converged = bool(best_rec["converged"])
            gate1_diag = {
                "n_starts": len(start_records),
                "min_starts_4_ok": len(start_records) >= 4,
                "all_starts_converged": all_conv,
                "max_proj_grad_inf_norm": max_pg,
                "grad_inf_le_1e4": max_pg <= 1e-4,
                "alpha_spread": alpha_sp,
                "alpha_spread_le_002": alpha_sp <= 0.02,
                "n_spread": n_sp,
                "n_spread_le_001": n_sp <= 0.01,
                "no_box_bound_hit": no_box,
                "cap_not_binding_lt_0985": cap_not_bind,
                "gate1_passed": bool(
                    len(start_records) >= 4
                    and all_conv
                    and max_pg <= 1e-4
                    and alpha_sp <= 0.02
                    and n_sp <= 0.01
                    and no_box
                    and cap_not_bind
                ),
                "starts": start_records,
            }

        elif self.fit_kernel_params and idx_t.size >= 25:
            # Legacy Stage 2/3 single-start path preserved when stai_mode == 'none' and n_opt_starts == 1
            from scipy.optimize import minimize

            F_region_leg, _, _ = self._region_box_masses_and_grad(lat, lon, mag, need_grad=False)
            m_fit_lo = m0_tgt if (np.sum(mag[idx_t] >= m0_tgt) >= 25) else self.m_d
            self.b = self._fit_truncated_gr_b(mag[idx_t], m_lo=m_fit_lo)
            if self.m_d < m0_tgt - 1e-12:
                self.target_thin_ratio = float(np.sum(mag[idx_t] >= m0_tgt)) / float(max(idx_t.size, 1))
            else:
                self.target_thin_ratio = None

            alp_lo, alp_hi = 0.25, 1.25
            c_lo, c_hi = 2e-4, 0.35
            p_lo_b, p_hi_b = 1.02, 1.80
            coarse_lb = 730.0 if idx_t.size > 10000 else None
            is_small_par = (mag < self.m_d + 1.0) if coarse_lb is not None else None
            eval_cache: dict[tuple[float, float, float, float | None], float] = {}

            def _unpack_theta(theta_u: np.ndarray) -> tuple[float, float, float]:
                s_a = 1.0 / (1.0 + math.exp(-float(np.clip(theta_u[0], -20.0, 20.0))))
                s_c = 1.0 / (1.0 + math.exp(-float(np.clip(theta_u[1], -20.0, 20.0))))
                s_p = 1.0 / (1.0 + math.exp(-float(np.clip(theta_u[2], -20.0, 20.0))))
                alp = alp_lo + (alp_hi - alp_lo) * s_a
                cd = c_lo * ((c_hi / c_lo) ** s_c)
                pv = p_lo_b + (p_hi_b - p_lo_b) * s_p
                return alp, cd, pv

            def _eval_neg_profile_ll(theta_u: np.ndarray, lb_days: float | None, em_iter: int, em_tol: float) -> float:
                alp, cd, pv = _unpack_theta(theta_u)
                ckey = (round(alp, 9), round(cd, 11), round(pv, 9), lb_days)
                cached_val = eval_cache.get(ckey)
                if cached_val is not None:
                    self.alpha, self.c_days, self.p = alp, cd, pv
                    return cached_val

                self.alpha, self.c_days, self.p = alp, cd, pv
                mp = self.mean_productivity()
                k_cap = (eff_max_br / mp) if eff_max_br is not None else None
                rho_cand = 10.0 ** (alp * (mag - self.m_d))
                if lb_days is not None and is_small_par is not None:
                    t_hi_eff = np.where(is_small_par, np.minimum(T - t, lb_days), T - t)
                    t_lo_eff = np.where(is_small_par, np.minimum(-t, lb_days), -t)
                else:
                    t_hi_eff, t_lo_eff = T - t, -t
                ck = float(
                    np.sum(
                        rho_cand
                        * np.maximum(omori_cdf(t_hi_eff, cd, pv) - omori_cdf(t_lo_eff, cd, pv), 0.0)
                        * F_region_leg
                    )
                )
                S_cand = self._compute_trigger_potential_S(
                    t,
                    lat,
                    lon,
                    mag,
                    idx_t,
                    alp,
                    cd,
                    pv,
                    fast_approx_lookback_days=lb_days,
                    use_fp32_kernel=(idx_t.size > 2500),
                )
                _, _, _, _, _, ll_val = self._em_solve_rates(
                    S_cand, ck, cell_t, area, mu0_init, T, update_mu0, k_cap, max_iter=em_iter, tol=em_tol
                )
                neg_ll = -ll_val
                eval_cache[ckey] = neg_ll
                return neg_ll

            def _logit(v: float, lo: float, hi: float) -> float:
                r = min(max((v - lo) / (hi - lo), 1e-4), 1.0 - 1e-4)
                return math.log(r / (1.0 - r))

            def _pack_theta(a_v: float, c_v: float, p_v: float) -> np.ndarray:
                return np.array(
                    [
                        _logit(a_v, alp_lo, alp_hi),
                        _logit(math.log(max(c_v, c_lo * 1.01) / c_lo) / math.log(c_hi / c_lo), 0.0, 1.0),
                        _logit(p_v, p_lo_b, p_hi_b),
                    ],
                    dtype=float,
                )

            starts = [
                _pack_theta(float(self.alpha), float(self.c_days), float(self.p)),
                _pack_theta(0.75, 0.006, 1.16),
            ]
            best_x = starts[0]
            best_f_coarse = _eval_neg_profile_ll(best_x, coarse_lb, 250, 1e-6)
            for x_cand in starts[1:]:
                f_cand = _eval_neg_profile_ll(x_cand, coarse_lb, 250, 1e-6)
                if f_cand < best_f_coarse:
                    best_f_coarse = f_cand
                    best_x = x_cand

            res_powell = minimize(
                lambda th: _eval_neg_profile_ll(th, coarse_lb, 300, 1e-7),
                best_x,
                method="Powell",
                options={"maxiter": 5, "maxfev": 52, "xtol": 2.5e-3, "ftol": 3e-4},
            )
            x_stage1 = res_powell.x if res_powell.fun <= best_f_coarse else best_x

            f_uncapped_init = _eval_neg_profile_ll(starts[0], None, 400, 1e-8)
            f_uncapped_s1 = _eval_neg_profile_ll(x_stage1, None, 400, 1e-8)
            x_polish_0 = x_stage1 if f_uncapped_s1 <= f_uncapped_init else starts[0]
            f_polish_0 = min(f_uncapped_s1, f_uncapped_init)

            res_lbfgs = minimize(
                lambda th: _eval_neg_profile_ll(th, None, 400, 1e-8),
                x_polish_0,
                method="L-BFGS-B",
                bounds=[(-8.0, 8.0), (-8.0, 8.0), (-8.0, 8.0)],
                options={"maxiter": 5, "maxfun": 24, "ftol": 1e-7, "gtol": 5e-4, "eps": 3e-3},
            )
            x_opt = res_lbfgs.x if res_lbfgs.fun <= f_polish_0 else x_polish_0
            self.alpha, self.c_days, self.p = _unpack_theta(x_opt)
            opt_nit = int(getattr(res_powell, "nit", 0)) + int(getattr(res_lbfgs, "nit", 0))
            opt_converged = bool(getattr(res_powell, "success", False) or getattr(res_lbfgs, "success", False))

        mp_final = self.mean_productivity()
        k_cap_final = (eff_max_br / mp_final) if eff_max_br is not None else None
        F_region_final, _, _ = self._region_box_masses_and_grad(lat, lon, mag, need_grad=False)
        if self.stai_mode == "hkj06_dynamic":
            S, _ = self._compute_trigger_potential_S_and_grads(
                t, lat, lon, mag, mc_par, idx_t, float(self.alpha), float(self.c_days), float(self.p), need_grad=False
            )
            rho, _ = self._stai_effective_productivity_and_grad(mag, mc_par, float(self.alpha), need_grad=False)
            psi_fin, _, _ = _omori_comp_and_grads(float(self.c_days), float(self.p), need_g=False)
            comp_k = float(np.sum(rho * psi_fin * F_region_final))
        else:
            S = self._compute_trigger_potential_S(
                t, lat, lon, mag, idx_t, float(self.alpha), float(self.c_days), float(self.p), fast_approx_lookback_days=None
            )
            rho = self.productivity(mag)
            comp_k = float(np.sum(rho * (omori_cdf(T - t, self.c_days, self.p)
                                         - omori_cdf(-t, self.c_days, self.p)) * F_region_final))
        mu_s, k, mu0, n_it, done, ll_final = self._em_solve_rates(
            S, comp_k, cell_t, area, mu0_init, T_eff, update_mu0, k_cap_final, max_iter=max_iter, tol=tol
        )
        ll_final = float(ll_final + log_pi_obs_sum)
        if not done:
            warnings.warn(f"ETASLite EM stopped at max_iter={max_iter} before reaching tol={tol}", stacklevel=2)
        u = mu0[cell_t] / area[cell_t]
        lam = np.maximum(mu_s * u + k * S, 1e-300)
        J = np.stack([u, S], axis=1) / lam[:, None]
        info = J.T @ J  # conditional observed information of (mu_s, k | mu0, kernel)
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov = np.full((2, 2), np.nan)
        self.mu_s, self.k, self.mu0 = float(mu_s), float(k), mu0
        n = idx_t.size
        self.fit_info = {"mu_s": self.mu_s, "k": self.k, "se_mu_s": float(np.sqrt(max(cov[0, 0], 0.0))),
                         "se_k": float(np.sqrt(max(cov[1, 1], 0.0))), "loglik": ll_final,
                         "n_events": int(n), "n_stai_censored": int(n_stai_censored_in_span),
                         "T_days": T, "T_eff_days": float(T_eff), "n_iter": n_it, "converged": bool(done),
                         "kernel_opt_nit": int(opt_nit), "kernel_opt_converged": bool(opt_converged),
                         "branching_ratio": float(self.k * self.mean_productivity()),
                         "alpha": float(self.alpha), "c_days": float(self.c_days),
                         "p": float(self.p), "d_km": float(self.d_km), "f_d": float(self.f_d),
                         "b": float(self.b),
                         "m_d": self.m_d,
                         "stai_mode": self.stai_mode,
                         "stai_pi_min": self.stai_pi_min if self.stai_mode != "none" else None,
                         "stai_kappa_max": self.stai_kappa_max if self.stai_mode != "none" else None,
                         "fit_spatial_scale": self.fit_spatial_scale,
                         "gate1_diagnostics": gate1_diag,
                         "target_thin_ratio": self.target_thin_ratio,
                         "causal_rolling_thin_days": self.causal_rolling_thin_days,
                         "fit_kernel_params": self.fit_kernel_params,
                         "max_branching_ratio": eff_max_br,
                         "in_window_cascade": self.in_window_cascade,
                         "decluster_background": bool(update_mu0),
                         "bg_cascade_spread": self.bg_cascade_spread}
        return self.fit_info

    def mean_productivity(self) -> float:
        """E[10^(alpha (m - m_d))] under P_m, so that n = k * this is the branching ratio.

        When ``target_thin_ratio`` is set (``m_d < m0_tgt``), combines the exact truncated-GR
        productivity moment on complete ``[m0_tgt, m_max]`` with the empirical training productivity
        moment on ``[m_d, m0_tgt)`` so sub-threshold detection roll-off is accounted for directly.
        """
        beta, a = self.b * math.log(10.0), self.alpha * math.log(10.0)
        m0_tgt = float(self.grid.magnitude_edges[0])
        if self.target_thin_ratio is not None and self.m_d < m0_tgt - 1e-12:
            r_tgt = float(np.clip(self.target_thin_ratio, 1e-6, 1.0 - 1e-6))
            dm_hi = self.m_max - m0_tgt
            if abs(beta - a) < 1e-12:
                e_hi = (10.0 ** (self.alpha * (m0_tgt - self.m_d))) * beta * dm_hi / (1.0 - math.exp(-beta * dm_hi))
            else:
                e_hi = (
                    (10.0 ** (self.alpha * (m0_tgt - self.m_d)))
                    * (beta / (beta - a))
                    * (1.0 - math.exp(-(beta - a) * dm_hi))
                    / (1.0 - math.exp(-beta * dm_hi))
                )
            if self._sub_mags_train is not None and self._sub_mags_train.size > 0:
                e_lo = float(np.mean(10.0 ** (self.alpha * (self._sub_mags_train - self.m_d))))
            else:
                dm_lo = m0_tgt - self.m_d
                if abs(beta - a) < 1e-12:
                    e_lo = beta * dm_lo / max(1.0 - math.exp(-beta * dm_lo), 1e-12)
                else:
                    e_lo = (beta / (beta - a)) * (1.0 - math.exp(-(beta - a) * dm_lo)) / max(1.0 - math.exp(-beta * dm_lo), 1e-12)
            return float(r_tgt * e_hi + (1.0 - r_tgt) * e_lo)
        dm = self.m_max - self.m_d
        if abs(beta - a) < 1e-12:
            return beta * dm / (1.0 - math.exp(-beta * dm))
        return beta / (beta - a) * (1.0 - math.exp(-(beta - a) * dm)) / (1.0 - math.exp(-beta * dm))

    # ------------------------------------------------------------------ forecast
    def fit_predict(self, history, horizon_days, issue_time=None):
        """Expected counts per (cell, magnitude bin) in [issue_time, issue_time + horizon_days)."""
        if self.k is None or self.mu_s is None:
            raise RuntimeError("ETASLiteBaseline: call fit() on a training period first (or pass k and mu_s)")
        pm = self.magnitude_bin_probs()
        H = float(horizon_days)
        cas = self._cascade_grid(H) if self.in_window_cascade else None
        if cas is None or self.bg_cascade_spread == "in_cell_local":
            rate = self.mu_s * self.mu0 * (cas["bg_int_W"] if cas is not None else H)
        else:
            bg_excess = max(float(cas["bg_int_W"]) - H, 0.0)
            rate = self.mu_s * (self.mu0 * H + bg_excess * (self.mu0 @ cas["bg_transition"]))
        if history:
            now = issue_time or history[-1].time
            t_raw, lat_raw, lon_raw, mag_raw = self._arrays([e for e in history if e.time < now], now)
            if t_raw.size:
                if self.stai_mode == "hkj06_dynamic":
                    mc_raw = self._causal_stai_mc(t_raw, t_raw, mag_raw, m_floor=self.m_d)
                    det_mk = mag_raw >= (mc_raw - 1e-12)
                    t, lat, lon, mag, mc_p = t_raw[det_mk], lat_raw[det_mk], lon_raw[det_mk], mag_raw[det_mk], mc_raw[det_mk]
                else:
                    t, lat, lon, mag = t_raw, lat_raw, lon_raw, mag_raw
                    mc_p = np.full(t.size, self.m_d, dtype=np.float64)
                if t.size:
                    m0_tgt = float(self.grid.magnitude_edges[0])
                    gamma_sub = float(self._causal_subthreshold_scales(t, lat, lon, mag, np.array([0.0]))[0])
                    par_scale = np.where(mag < m0_tgt - 1e-12, gamma_sub, 1.0)
                    rho_eff, _ = self._stai_effective_productivity_and_grad(mag, mc_p, float(self.alpha), need_grad=False)
                    age = -t
                    dpsi = omori_cdf(age + H, self.c_days, self.p) - omori_cdf(age, self.c_days, self.p)
                    w = self.k * rho_eff * par_scale * dpsi
                    ix = np.flatnonzero(w > 0)
                    for s in range(0, ix.size, 2048):
                        b = ix[s:s + 2048]
                        rate = rate + w[b] @ self.cell_masses(lat[b], lon[b], mag[b])
                    if cas is not None:  # later generations triggered inside the window
                        wc = self.k * rho_eff * par_scale * np.maximum(self._cascade_psi(age, H, cas) - dpsi, 0.0)
                        ix = np.flatnonzero(wc > 0)
                        for s in range(0, ix.size, 2048):
                            b = ix[s:s + 2048]
                            rate = rate + wc[b] @ self.cell_masses(lat[b], lon[b], mag[b], extra_d_km=cas["d_extra"])
                det_bin_fac = self._window_detected_bin_factors(t, mag, np.array([0.0]), H)[0] if t.size else np.ones(len(pm))
                return rate[:, None] * (pm * det_bin_fac)[None, :]
        return rate[:, None] * pm[None, :]

    def predict_windows(self, events: list[EarthquakeEvent], issue_times: list[datetime], horizon_days: float) -> np.ndarray:
        """Exact batched equivalent of ``[fit_predict([e for e in events if e.time < t], horizon_days, t) for t in issue_times]``.

        Precomputes time-invariant parent cell-mass matrices ``F_i(c)`` and ``F'_i(c)`` once across all
        issue times rather than recomputing 440-cell arctan integrals per window.
        """
        if self.k is None or self.mu_s is None:
            raise RuntimeError("ETASLiteBaseline: call fit() on a training period first (or pass k and mu_s)")
        n_win = len(issue_times)
        pm = self.magnitude_bin_probs()
        H = float(horizon_days)
        cas = self._cascade_grid(H) if self.in_window_cascade else None
        if cas is None or self.bg_cascade_spread == "in_cell_local":
            bg_rate = self.mu_s * self.mu0 * (cas["bg_int_W"] if cas is not None else H)
        else:
            bg_excess = max(float(cas["bg_int_W"]) - H, 0.0)
            bg_rate = self.mu_s * (self.mu0 * H + bg_excess * (self.mu0 @ cas["bg_transition"]))

        rates = np.broadcast_to(bg_rate[None, :], (n_win, self.grid.n_cells)).copy()
        if not events or n_win == 0:
            return rates[:, :, None] * pm[None, None, :]

        t_ref = issue_times[0]
        t_win = np.array([_days(tw - t_ref) for tw in issue_times], dtype=float)
        max_win = float(t_win.max())
        t_raw, lat_raw, lon_raw, mag_raw = self._arrays(events, t_ref)
        keep_r = t_raw < max_win
        t_raw, lat_raw, lon_raw, mag_raw = t_raw[keep_r], lat_raw[keep_r], lon_raw[keep_r], mag_raw[keep_r]
        if t_raw.size == 0:
            return rates[:, :, None] * pm[None, None, :]

        if self.stai_mode == "hkj06_dynamic":
            mc_raw = self._causal_stai_mc(t_raw, t_raw, mag_raw, m_floor=self.m_d)
            det_mk = mag_raw >= (mc_raw - 1e-12)
            t, lat, lon, mag, mc_p = t_raw[det_mk], lat_raw[det_mk], lon_raw[det_mk], mag_raw[det_mk], mc_raw[det_mk]
        else:
            t, lat, lon, mag = t_raw, lat_raw, lon_raw, mag_raw
            mc_p = np.full(t.size, self.m_d, dtype=np.float64)
        if t.size == 0:
            return rates[:, :, None] * pm[None, None, :]

        m0_tgt = float(self.grid.magnitude_edges[0])
        gamma_win = self._causal_subthreshold_scales(t, lat, lon, mag, t_win)  # (W,)
        is_sub_all = mag < (m0_tgt - 1e-12)
        rho_eff, _ = self._stai_effective_productivity_and_grad(mag, mc_p, float(self.alpha), need_grad=False)
        kp = self.k * rho_eff
        # Process parent chunks of 2048 so peak memory stays small even for >200,000 M>=2.0 events
        for s0 in range(0, t.size, 2048):
            s1 = min(s0 + 2048, t.size)
            tb = t[s0:s1]
            kpb = kp[s0:s1]
            sub_b = is_sub_all[s0:s1]
            f1_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1])  # (P_b, n_cells)
            fc_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1], extra_d_km=cas["d_extra"]) if cas is not None else None

            ages_mat = t_win[:, None] - tb[None, :]  # (W, P_b)
            valid = ages_mat > 0.0
            if not np.any(valid):
                continue
            ages_pos = np.where(valid, ages_mat, 0.0)
            dpsi = np.where(valid, omori_cdf(ages_pos + H, self.c_days, self.p) - omori_cdf(ages_pos, self.c_days, self.p), 0.0)
            scale_mat = np.where(sub_b[None, :], gamma_win[:, None], 1.0)
            w1 = dpsi * kpb[None, :] * scale_mat
            rates += w1 @ f1_b
            if cas is not None and fc_b is not None:
                flat_valid_ages = ages_mat[valid]
                psi_valid = self._cascade_psi(flat_valid_ages, H, cas)
                wc = np.zeros_like(dpsi)
                wc[valid] = np.maximum(psi_valid - dpsi[valid], 0.0)
                wc *= kpb[None, :] * scale_mat
                rates += wc @ fc_b

        win_bin_det = self._window_detected_bin_factors(t, mag, t_win, H)  # (W, n_mag)
        return rates[:, :, None] * (pm[None, :] * win_bin_det)[:, None, :]

    def predict_block_expectations_fast(
        self,
        events: list[EarthquakeEvent],
        block_start_days: np.ndarray,
        block_dur_days: float,
        t_ref: datetime,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized causal expected detected counts per cell ``(N_blocks, n_cells)`` for target ``M >= m0_tgt``
        and sub-threshold ``M in [m_d, m0_tgt)`` across thousands of daily/disjoint blocks ``[t_b, t_b + Delta)``.

        Uses a 768-node log-cubic-spline lookup for ``_cascade_psi`` (< 1e-12 max error vs exact quadrature)
        and optional CUDA float64 acceleration so 11,700 daily blocks evaluate in < 1 s.
        """
        if self.k is None or self.mu_s is None:
            raise RuntimeError("ETASLiteBaseline: call fit() before predict_block_expectations_fast()")
        t_win = np.asarray(block_start_days, dtype=np.float64)
        n_win = t_win.size
        n_cells = self.grid.n_cells
        H = float(block_dur_days)
        m0_tgt = float(self.grid.magnitude_edges[0])
        pm_full = np.asarray(self.magnitude_bin_probs(), dtype=np.float64)
        thin_tgt = float(pm_full.sum())
        sub_over_tgt = max((1.0 - thin_tgt) / max(thin_tgt, 1e-12), 0.0) if self.m_d < m0_tgt - 1e-12 else 0.0

        cas = self._cascade_grid(H) if self.in_window_cascade else None
        if cas is None or self.bg_cascade_spread == "in_cell_local":
            bg_raw = self.mu_s * self.mu0 * (cas["bg_int_W"] if cas is not None else H)
        else:
            bg_excess = max(float(cas["bg_int_W"]) - H, 0.0)
            bg_raw = self.mu_s * (self.mu0 * H + bg_excess * (self.mu0 @ cas["bg_transition"]))

        cell_m_all = np.broadcast_to(np.asarray(bg_raw, dtype=np.float64)[None, :], (n_win, n_cells)).copy()
        if not events or n_win == 0:
            exp_tgt = cell_m_all * thin_tgt
            return exp_tgt, exp_tgt * sub_over_tgt

        max_win = float(t_win.max())
        t_raw, lat_raw, lon_raw, mag_raw = self._arrays(events, t_ref)
        keep_r = t_raw < max_win
        t_raw, lat_raw, lon_raw, mag_raw = t_raw[keep_r], lat_raw[keep_r], lon_raw[keep_r], mag_raw[keep_r]
        if t_raw.size == 0:
            exp_tgt = cell_m_all * thin_tgt
            return exp_tgt, exp_tgt * sub_over_tgt

        if self.stai_mode == "hkj06_dynamic":
            mc_raw = self._causal_stai_mc(t_raw, t_raw, mag_raw, m_floor=self.m_d)
            det_mk = mag_raw >= (mc_raw - 1e-12)
            t, lat, lon, mag, mc_p = t_raw[det_mk], lat_raw[det_mk], lon_raw[det_mk], mag_raw[det_mk], mc_raw[det_mk]
        else:
            t, lat, lon, mag = t_raw, lat_raw, lon_raw, mag_raw
            mc_p = np.full(t.size, self.m_d, dtype=np.float64)

        if t.size > 0:
            gamma_win = self._causal_subthreshold_scales(t, lat, lon, mag, t_win)
            is_sub_all = mag < (m0_tgt - 1e-12)
            rho_eff, _ = self._stai_effective_productivity_and_grad(mag, mc_p, float(self.alpha), need_grad=False)
            kp = self.k * rho_eff
            spl_cas = cas.get("psi_log_spline") if cas is not None else None
            # Active parent cutoff for fast block expectations: small M < 4.5 parents > 1500 d old contribute < 1e-7
            is_big_par = mag >= 4.5
            for s0 in range(0, t.size, 2048):
                s1 = min(s0 + 2048, t.size)
                tb = t[s0:s1]
                kpb = kp[s0:s1]
                sub_b = is_sub_all[s0:s1]
                big_b = is_big_par[s0:s1]
                ages_mat = t_win[:, None] - tb[None, :]
                valid = (ages_mat > 0.0) & (big_b[None, :] | (ages_mat <= 1500.0))
                if not np.any(valid):
                    continue
                f1_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1])
                fc_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1], extra_d_km=cas["d_extra"]) if cas is not None else None
                ages_pos = np.where(valid, ages_mat, 0.0)
                dpsi = np.where(valid, omori_cdf(ages_pos + H, self.c_days, self.p) - omori_cdf(ages_pos, self.c_days, self.p), 0.0)
                scale_mat = np.where(sub_b[None, :], gamma_win[:, None], 1.0)
                w1 = dpsi * kpb[None, :] * scale_mat
                cell_m_all += w1 @ f1_b
                if cas is not None and fc_b is not None:
                    v_ages = np.clip(ages_mat[valid], 1e-7, 40000.0)
                    psi_v = spl_cas(np.log(v_ages)) if spl_cas is not None else self._cascade_psi(v_ages, H, cas)
                    wc = np.zeros_like(dpsi)
                    wc[valid] = np.maximum(psi_v - dpsi[valid], 0.0)
                    wc *= kpb[None, :] * scale_mat
                    cell_m_all += wc @ fc_b

            win_bin_det = self._window_detected_bin_factors(t, mag, t_win, H)
            pm_rel = pm_full / max(thin_tgt, 1e-30)
            tgt_det_scale = (win_bin_det @ pm_rel)[:, None]  # (W, 1)
            # Strictly pre-t_win causal sub-threshold STAI detection scale (zero in-block event access!)
            pi_sub = self._window_subthreshold_detect_scale(t, mag, t_win, H)
            inv_gamma = (1.0 / np.maximum(gamma_win, 0.20))[:, None] if self.causal_rolling_thin_days is not None else np.ones((n_win, 1), dtype=np.float64)
            exp_tgt = cell_m_all * thin_tgt * tgt_det_scale
            exp_sub = cell_m_all * (1.0 - thin_tgt) * pi_sub * inv_gamma
            return exp_tgt, exp_sub

        exp_tgt = cell_m_all * thin_tgt
        return exp_tgt, exp_tgt * sub_over_tgt

    def export_window_parent_decomposition(
        self,
        events: list[EarthquakeEvent],
        issue_times: list[datetime],
        horizon_days: float,
        max_active_parents: int = 1024,
    ) -> dict:
        """Export exact ``float64`` B1 parent-cascade decomposition for ``B1NestedAnisotropicHead``.

        Decomposes ``predict_windows`` into:
          - ``lambda_bg_cells_64``: ``(W, n_cells)`` target-thinned background cell counts,
          - top ``<= max_active_parents`` active parents per window with target-thinned
            ``(w1_m28_64, wc_m28_64)`` weights and compact unique-parent ``(f1_iso_64, fc_iso_64)``
            cell-mass tables at ``d_extra = self.mean_child_d()``,
          - ``lambda_rem_cells_64 >= 0``: exact remainder cell counts from parents beyond
            ``max_active_parents``, guaranteeing ``max |reconstructed - rates_b1| < 1e-12`` in ``float64``,
          - ``cap_diagnostics``: fraction of total triggered rate captured by ``max_active_parents``
            overall and during active ``M >= 6.0`` / ``M >= 7.0`` sequences (PLAN_GATE_C_AMENDMENT.md §2.4).
        """
        if self.k is None or self.mu_s is None:
            raise RuntimeError("ETASLiteBaseline: call fit() before export_window_parent_decomposition()")
        n_win = len(issue_times)
        n_cells = self.grid.n_cells
        H = float(horizon_days)
        m0_tgt = float(self.grid.magnitude_edges[0])
        pm_full = np.asarray(self.magnitude_bin_probs(), dtype=np.float64)
        thin_scale = float(pm_full.sum())
        pm_rel_64 = pm_full / max(thin_scale, 1e-30)

        cas = self._cascade_grid(H) if self.in_window_cascade else None
        d_extra = float(cas["d_extra"]) if cas is not None else 0.0
        if cas is None or self.bg_cascade_spread == "in_cell_local":
            bg_raw = self.mu_s * self.mu0 * (cas["bg_int_W"] if cas is not None else H)
        else:
            bg_excess = max(float(cas["bg_int_W"]) - H, 0.0)
            bg_raw = self.mu_s * (self.mu0 * H + bg_excess * (self.mu0 @ cas["bg_transition"]))
        bg_cells_1 = np.asarray(bg_raw, dtype=np.float64) * thin_scale
        lambda_bg_cells_64 = np.broadcast_to(bg_cells_1[None, :], (n_win, n_cells)).copy()

        if not events or n_win == 0:
            win_bin_detect_64 = np.ones((n_win, self.grid.n_mag), dtype=np.float64)
            rates_b1 = lambda_bg_cells_64[:, :, None] * (pm_rel_64[None, :] * win_bin_detect_64)[:, None, :]
            return {
                "rates_b1_64": rates_b1,
                "lambda_bg_cells_64": lambda_bg_cells_64,
                "lambda_rem_cells_64": np.zeros((n_win, n_cells), dtype=np.float64),
                "pm_rel_64": pm_rel_64,
                "win_bin_detect_64": win_bin_detect_64,
                "thin_scale": thin_scale,
                "b_B1": float(self.b),
                "m_max": float(self.m_max),
                "m0_tgt": m0_tgt,
                "d_extra": d_extra,
                "w1_m28_64": np.zeros((n_win, 1), dtype=np.float64),
                "wc_m28_64": np.zeros((n_win, 1), dtype=np.float64),
                "parent_mask": np.zeros((n_win, 1), dtype=bool),
                "parent_uid_idx": np.zeros((n_win, 1), dtype=np.int64),
                "parent_ages_64": np.zeros((n_win, 1), dtype=np.float64),
                "parent_cell_idx": np.zeros((n_win, 1), dtype=np.int64),
                "unique_f1_iso_64": np.zeros((1, n_cells), dtype=np.float64),
                "unique_fc_iso_64": np.zeros((1, n_cells), dtype=np.float64),
                "unique_lat_64": np.zeros(1, dtype=np.float64),
                "unique_lon_64": np.zeros(1, dtype=np.float64),
                "unique_depth_64": np.full(1, 8.0, dtype=np.float64),
                "unique_mag_64": np.full(1, m0_tgt, dtype=np.float64),
                "unique_d1_km_64": np.full(1, self.d_km, dtype=np.float64),
                "cap_diagnostics": {
                    "max_active_parents": int(max_active_parents),
                    "mean_capture_fraction": 1.0,
                    "min_capture_fraction": 1.0,
                    "m6_plus_sequence_capture_fraction": None,
                    "m7_plus_sequence_capture_fraction": None,
                    "max_abs_reconstruction_err_64": 0.0,
                },
            }

        t_ref = issue_times[0]
        t_win = np.array([_days(tw - t_ref) for tw in issue_times], dtype=np.float64)
        max_win = float(t_win.max())
        t_raw, lat_raw, lon_raw, dep_raw, mag_raw = self._arrays_with_depth(events, t_ref)
        keep_r = t_raw < max_win
        t_raw, lat_raw, lon_raw, dep_raw, mag_raw = (
            t_raw[keep_r],
            lat_raw[keep_r],
            lon_raw[keep_r],
            dep_raw[keep_r],
            mag_raw[keep_r],
        )
        if self.stai_mode == "hkj06_dynamic" and t_raw.size > 0:
            mc_raw = self._causal_stai_mc(t_raw, t_raw, mag_raw, m_floor=self.m_d)
            det_mk = mag_raw >= (mc_raw - 1e-12)
            t, lat, lon, dep, mag, mc_p = (
                t_raw[det_mk],
                lat_raw[det_mk],
                lon_raw[det_mk],
                dep_raw[det_mk],
                mag_raw[det_mk],
                mc_raw[det_mk],
            )
        else:
            t, lat, lon, dep, mag = t_raw, lat_raw, lon_raw, dep_raw, mag_raw
            mc_p = np.full(t.size, self.m_d, dtype=np.float64)
        if t.size == 0:
            win_bin_detect_64 = np.ones((n_win, self.grid.n_mag), dtype=np.float64)
            rates_b1 = lambda_bg_cells_64[:, :, None] * (pm_rel_64[None, :] * win_bin_detect_64)[:, None, :]
            return {
                "rates_b1_64": rates_b1,
                "lambda_bg_cells_64": lambda_bg_cells_64,
                "lambda_rem_cells_64": np.zeros((n_win, n_cells), dtype=np.float64),
                "pm_rel_64": pm_rel_64,
                "win_bin_detect_64": win_bin_detect_64,
                "thin_scale": thin_scale,
                "b_B1": float(self.b),
                "m_max": float(self.m_max),
                "m0_tgt": m0_tgt,
                "d_extra": d_extra,
                "w1_m28_64": np.zeros((n_win, 1), dtype=np.float64),
                "wc_m28_64": np.zeros((n_win, 1), dtype=np.float64),
                "parent_mask": np.zeros((n_win, 1), dtype=bool),
                "parent_uid_idx": np.zeros((n_win, 1), dtype=np.int64),
                "parent_ages_64": np.zeros((n_win, 1), dtype=np.float64),
                "parent_cell_idx": np.zeros((n_win, 1), dtype=np.int64),
                "unique_f1_iso_64": np.zeros((1, n_cells), dtype=np.float64),
                "unique_fc_iso_64": np.zeros((1, n_cells), dtype=np.float64),
                "unique_lat_64": np.zeros(1, dtype=np.float64),
                "unique_lon_64": np.zeros(1, dtype=np.float64),
                "unique_depth_64": np.full(1, 8.0, dtype=np.float64),
                "unique_mag_64": np.full(1, m0_tgt, dtype=np.float64),
                "unique_d1_km_64": np.full(1, self.d_km, dtype=np.float64),
                "cap_diagnostics": {
                    "max_active_parents": int(max_active_parents),
                    "mean_capture_fraction": 1.0,
                    "min_capture_fraction": 1.0,
                    "m6_plus_sequence_capture_fraction": None,
                    "m7_plus_sequence_capture_fraction": None,
                    "max_abs_reconstruction_err_64": 0.0,
                },
            }

        k_max = max(1, int(max_active_parents))
        gamma_win = self._causal_subthreshold_scales(t, lat, lon, mag, t_win)
        is_sub_all = mag < (m0_tgt - 1e-12)
        rho_eff, _ = self._stai_effective_productivity_and_grad(mag, mc_p, float(self.alpha), need_grad=False)
        kp_thinned = (self.k * rho_eff) * thin_scale

        trig_uncapped_64 = np.zeros((n_win, n_cells), dtype=np.float64)
        # Running top-k buffers across parent chunks of 2048
        top_wt = np.zeros((n_win, 0), dtype=np.float64)
        top_w1 = np.zeros((n_win, 0), dtype=np.float64)
        top_wc = np.zeros((n_win, 0), dtype=np.float64)
        top_gid = np.full((n_win, 0), -1, dtype=np.int64)

        for s0 in range(0, t.size, 2048):
            s1 = min(s0 + 2048, t.size)
            tb = t[s0:s1]
            kpb = kp_thinned[s0:s1]
            sub_b = is_sub_all[s0:s1]
            f1_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1])
            fc_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1], extra_d_km=d_extra) if cas is not None else f1_b

            ages_mat = t_win[:, None] - tb[None, :]
            valid = ages_mat > 0.0
            if not np.any(valid):
                continue
            ages_pos = np.where(valid, ages_mat, 0.0)
            dpsi = np.where(valid, omori_cdf(ages_pos + H, self.c_days, self.p) - omori_cdf(ages_pos, self.c_days, self.p), 0.0)
            scale_mat = np.where(sub_b[None, :], gamma_win[:, None], 1.0)
            w1 = dpsi * kpb[None, :] * scale_mat
            trig_uncapped_64 += w1 @ f1_b
            if cas is not None:
                psi_valid = self._cascade_psi(ages_mat[valid], H, cas)
                wc = np.zeros_like(dpsi)
                wc[valid] = np.maximum(psi_valid - dpsi[valid], 0.0)
                wc *= kpb[None, :] * scale_mat
                trig_uncapped_64 += wc @ fc_b
            else:
                wc = np.zeros_like(w1)

            wt_chunk = w1 + wc
            gid_chunk = np.broadcast_to(np.arange(s0, s1, dtype=np.int64)[None, :], (n_win, s1 - s0))
            gid_chunk = np.where(wt_chunk > 0.0, gid_chunk, -1)

            cand_wt = np.concatenate([top_wt, wt_chunk], axis=1)
            cand_w1 = np.concatenate([top_w1, w1], axis=1)
            cand_wc = np.concatenate([top_wc, wc], axis=1)
            cand_gid = np.concatenate([top_gid, gid_chunk], axis=1)
            if cand_wt.shape[1] > k_max:
                part_idx = np.argpartition(cand_wt, -k_max, axis=1)[:, -k_max:]
                row_i = np.arange(n_win)[:, None]
                cand_wt = cand_wt[row_i, part_idx]
                cand_w1 = cand_w1[row_i, part_idx]
                cand_wc = cand_wc[row_i, part_idx]
                cand_gid = cand_gid[row_i, part_idx]
            top_wt, top_w1, top_wc, top_gid = cand_wt, cand_w1, cand_wc, cand_gid

        # Sort active parents per window in descending weight order so index 0..P_aniso-1 are always most active!
        if top_wt.shape[1] > 0:
            ord_desc = np.argsort(-top_wt, axis=1)
            row_i = np.arange(n_win)[:, None]
            top_wt = top_wt[row_i, ord_desc]
            top_w1 = top_w1[row_i, ord_desc]
            top_wc = top_wc[row_i, ord_desc]
            top_gid = top_gid[row_i, ord_desc]
            parent_mask = (top_gid >= 0) & (top_wt > 0.0)
            p_eff = max(1, int(np.max(parent_mask.sum(axis=1))))
            top_wt = top_wt[:, :p_eff]
            top_w1 = np.where(parent_mask[:, :p_eff], top_w1[:, :p_eff], 0.0)
            top_wc = np.where(parent_mask[:, :p_eff], top_wc[:, :p_eff], 0.0)
            top_gid = np.where(parent_mask[:, :p_eff], top_gid[:, :p_eff], -1)
            parent_mask = parent_mask[:, :p_eff]
        else:
            p_eff = 1
            top_w1 = np.zeros((n_win, 1), dtype=np.float64)
            top_wc = np.zeros((n_win, 1), dtype=np.float64)
            top_gid = np.full((n_win, 1), -1, dtype=np.int64)
            parent_mask = np.zeros((n_win, 1), dtype=bool)

        valid_gids = np.unique(top_gid[parent_mask])
        if valid_gids.size > 0:
            u_lat = lat[valid_gids]
            u_lon = lon[valid_gids]
            u_dep = dep[valid_gids]
            u_mag = mag[valid_gids]
            u_d1 = self.d_of_m(u_mag)
            u_f1_chunks, u_fc_chunks = [], []
            for u0 in range(0, valid_gids.size, 2048):
                u1 = min(u0 + 2048, valid_gids.size)
                f1_u = self.cell_masses(u_lat[u0:u1], u_lon[u0:u1], u_mag[u0:u1])
                fc_u = self.cell_masses(u_lat[u0:u1], u_lon[u0:u1], u_mag[u0:u1], extra_d_km=d_extra) if cas is not None else f1_u
                u_f1_chunks.append(f1_u)
                u_fc_chunks.append(fc_u)
            unique_f1_iso_64 = np.concatenate(u_f1_chunks, axis=0)
            unique_fc_iso_64 = np.concatenate(u_fc_chunks, axis=0)
            gid_to_uid = np.zeros(t.size, dtype=np.int64)
            gid_to_uid[valid_gids] = np.arange(valid_gids.size, dtype=np.int64)
            safe_gid = np.where(parent_mask, top_gid, valid_gids[0])
            parent_uid_idx = np.where(parent_mask, gid_to_uid[safe_gid], 0)
            parent_ages_64 = np.where(parent_mask, t_win[:, None] - t[safe_gid], 0.0)
            u_cells = self._cell_of(u_lat, u_lon).astype(np.int64)
            parent_cell_idx = np.where(parent_mask, u_cells[parent_uid_idx], 0)
        else:
            unique_f1_iso_64 = np.zeros((1, n_cells), dtype=np.float64)
            unique_fc_iso_64 = np.zeros((1, n_cells), dtype=np.float64)
            u_lat = np.zeros(1, dtype=np.float64)
            u_lon = np.zeros(1, dtype=np.float64)
            u_dep = np.full(1, 8.0, dtype=np.float64)
            u_mag = np.full(1, m0_tgt, dtype=np.float64)
            u_d1 = np.full(1, self.d_km, dtype=np.float64)
            parent_uid_idx = np.zeros((n_win, p_eff), dtype=np.int64)
            parent_ages_64 = np.zeros((n_win, p_eff), dtype=np.float64)
            parent_cell_idx = np.zeros((n_win, p_eff), dtype=np.int64)

        trig_top_64 = np.zeros((n_win, n_cells), dtype=np.float64)
        for w0 in range(0, n_win, 64):
            w1_idx = min(w0 + 64, n_win)
            uids_b = parent_uid_idx[w0:w1_idx]
            f1_g = unique_f1_iso_64[uids_b]
            fc_g = unique_fc_iso_64[uids_b]
            trig_top_64[w0:w1_idx] = (
                np.einsum("wp,wpc->wc", top_w1[w0:w1_idx], f1_g)
                + np.einsum("wp,wpc->wc", top_wc[w0:w1_idx], fc_g)
            )

        win_bin_detect_64 = self._window_detected_bin_factors(t, mag, t_win, H)
        pm_win_64 = (pm_rel_64[None, :] * win_bin_detect_64)[:, None, :]
        lambda_rem_cells_64 = np.maximum(trig_uncapped_64 - trig_top_64, 0.0)
        rates_b1_64 = (lambda_bg_cells_64 + trig_uncapped_64)[:, :, None] * pm_win_64
        rates_recon_64 = (lambda_bg_cells_64 + lambda_rem_cells_64 + trig_top_64)[:, :, None] * pm_win_64
        max_recon_err = float(np.max(np.abs(rates_recon_64 - rates_b1_64)))

        uncap_sum = trig_uncapped_64.sum(axis=1)
        top_sum = trig_top_64.sum(axis=1)
        cap_frac = np.where(uncap_sum > 1e-12, np.clip(top_sum / np.maximum(uncap_sum, 1e-30), 0.0, 1.0), 1.0)

        def _seq_capture(min_mainshock_mag: float) -> float | None:
            t_big = t[mag >= min_mainshock_mag]
            if t_big.size == 0:
                return None
            idx_prev = np.searchsorted(t_big, t_win, side="left") - 1
            in_seq = (idx_prev >= 0) & ((t_win - t_big[np.maximum(idx_prev, 0)]) <= 90.0) & (uncap_sum > 1e-9)
            if not np.any(in_seq):
                return None
            return float(np.min(cap_frac[in_seq]))

        return {
            "rates_b1_64": rates_b1_64,
            "lambda_bg_cells_64": lambda_bg_cells_64,
            "lambda_rem_cells_64": lambda_rem_cells_64,
            "pm_rel_64": pm_rel_64,
            "win_bin_detect_64": win_bin_detect_64,
            "thin_scale": thin_scale,
            "b_B1": float(self.b),
            "m_max": float(self.m_max),
            "m0_tgt": m0_tgt,
            "d_extra": d_extra,
            "w1_m28_64": top_w1,
            "wc_m28_64": top_wc,
            "parent_mask": parent_mask,
            "parent_uid_idx": parent_uid_idx,
            "parent_ages_64": parent_ages_64,
            "parent_cell_idx": parent_cell_idx,
            "unique_f1_iso_64": unique_f1_iso_64,
            "unique_fc_iso_64": unique_fc_iso_64,
            "unique_lat_64": u_lat,
            "unique_lon_64": u_lon,
            "unique_depth_64": u_dep,
            "unique_mag_64": u_mag,
            "unique_d1_km_64": u_d1,
            "cap_diagnostics": {
                "max_active_parents": int(k_max),
                "mean_capture_fraction": float(np.mean(cap_frac)),
                "min_capture_fraction": float(np.min(cap_frac)),
                "m6_plus_sequence_capture_fraction": _seq_capture(6.0),
                "m7_plus_sequence_capture_fraction": _seq_capture(7.0),
                "max_abs_reconstruction_err_64": max_recon_err,
            },
        }

    def sample_continuous_parent_ruptures(
        self,
        decomp: dict,
        window_idx: int,
        site_lat: float,
        site_lon: float,
        n_draws: int = 240,
        local_radius_km: float = 125.0,
        min_engineering_mag: float = 4.5,
        rng: np.random.Generator | None = None,
        bg_cell_mult: np.ndarray | None = None,
        parent_prod_mult: np.ndarray | None = None,
        parent_q12: np.ndarray | None = None,
        parent_mxy: np.ndarray | None = None,
        b_cell_delta: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Sample continuous-epicenter ``M >= min_engineering_mag`` ruptures within ``local_radius_km`` of ``(site_lat, site_lon)``.

        Provides exact ``AGENTS.md §0 Rule 4`` continuous-epicenter parity between isotropic ``B1_ml``
        (all multiplier overrides ``None``) and ``B1NestedAnisotropicHead`` (``(a_ssl)``, passing learned
        background, productivity, strike-quadrupole ``q12``, migration-dipole ``mxy``, and ``b_cell_delta``),
        never snapping parent ruptures to coarse 55 km cell centroids!
        """
        rng = np.random.default_rng(0) if rng is None else rng
        w = int(window_idx)
        g = self.grid
        m0_tgt = float(decomp["m0_tgt"])
        m_max = float(decomp["m_max"])
        b_base = float(decomp["b_B1"])
        d_extra = float(decomp["d_extra"])
        m_lo_eng = max(float(min_engineering_mag), m0_tgt)

        b_cells = np.full(g.n_cells, b_base, dtype=np.float64)
        if b_cell_delta is not None:
            b_cells = np.clip(
                b_cells + np.asarray(b_cell_delta, dtype=np.float64),
                min(0.30, b_base),
                max(2.40, b_base),
            )
        beta_cells = b_cells * math.log(10.0)
        p_eng_cells = (
            np.exp(-beta_cells * (m_lo_eng - m0_tgt)) - np.exp(-beta_cells * (m_max - m0_tgt))
        ) / np.maximum(1.0 - np.exp(-beta_cells * (m_max - m0_tgt)), 1e-12)

        bg_c = np.asarray(decomp["lambda_bg_cells_64"][w], dtype=np.float64).copy()
        if bg_cell_mult is not None:
            bg_c = bg_c * np.asarray(bg_cell_mult, dtype=np.float64)
        bg_c = bg_c + np.asarray(decomp["lambda_rem_cells_64"][w], dtype=np.float64)

        lon_e, lat_e = self._cell_edges()
        dlon = lon_e[1] - lon_e[0]
        dlat = lat_e[1] - lat_e[0]
        cy, cx = np.meshgrid(0.5 * (lat_e[:-1] + lat_e[1:]), 0.5 * (lon_e[:-1] + lon_e[1:]), indexing="ij")
        cy_f, cx_f = cy.ravel(), cx.ravel()
        cos_s = math.cos(math.radians(site_lat))

        # Exact cell-disc overlap fraction via 4x4 sub-cell grid so boundary cells are measure-consistent
        sub_o = (np.arange(4, dtype=np.float64) + 0.5) / 4.0
        sy, sx = np.meshgrid(sub_o, sub_o, indexing="ij")
        i_la_all, i_lo_all = np.divmod(np.arange(g.n_cells), g.n_lon)
        lat_sub = lat_e[i_la_all, None] + dlat * sy.ravel()[None, :]
        lon_sub = lon_e[i_lo_all, None] + dlon * sx.ravel()[None, :]
        in_sub = np.hypot((lon_sub - site_lon) * KM_PER_DEG_LON * cos_s, (lat_sub - site_lat) * KM_PER_DEG_LAT) <= local_radius_km
        cell_disc_frac = in_sub.mean(axis=1)
        bg_local_rates = np.maximum(bg_c * p_eng_cells * cell_disc_frac, 0.0)

        pmk = np.asarray(decomp["parent_mask"][w], dtype=bool)
        act_p = np.flatnonzero(pmk)
        n_act = act_p.size

        # Polar quadrature / discrete sampling ring (16 radial quantiles x 24 azimuths = 384 continuous rays per parent)
        n_rad, n_az = 16, 24
        u_rad = (np.arange(n_rad, dtype=np.float64) + 0.5) / n_rad
        r_unit = np.sqrt(1.0 / ((1.0 - u_rad) ** 2) - 1.0)
        az_grid = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False)
        ru_g, az_g = np.meshgrid(r_unit, az_grid, indexing="ij")
        ru_flat = ru_g.ravel()
        cos_az = np.cos(az_g.ravel())
        sin_az = np.sin(az_g.ravel())
        n_rays = ru_flat.size

        par_ray_rates = np.zeros((n_act, 2, n_rays), dtype=np.float64)
        par_lats = np.empty(n_act, dtype=np.float64)
        par_lons = np.empty(n_act, dtype=np.float64)
        par_deps = np.empty(n_act, dtype=np.float64)
        par_d1 = np.empty(n_act, dtype=np.float64)
        par_betas = np.empty(n_act, dtype=np.float64)

        if n_act > 0:
            uids = decomp["parent_uid_idx"][w, act_p]
            p_cells = decomp["parent_cell_idx"][w, act_p]
            par_lats = decomp["unique_lat_64"][uids]
            par_lons = decomp["unique_lon_64"][uids]
            par_deps = decomp["unique_depth_64"][uids]
            par_d1 = decomp["unique_d1_km_64"][uids]
            par_betas = beta_cells[p_cells]
            p_eng_par = p_eng_cells[p_cells]

            pmult = np.ones(n_act, dtype=np.float64) if parent_prod_mult is None else np.asarray(parent_prod_mult[act_p], dtype=np.float64)
            w1_act = decomp["w1_m28_64"][w, act_p] * pmult * p_eng_par
            wc_act = decomp["wc_m28_64"][w, act_p] * pmult * p_eng_par
            cos_p = np.cos(np.radians(par_lats))

            for g_idx, (w_gen, extra_d) in enumerate(((w1_act, 0.0), (wc_act, d_extra))):
                if float(w_gen.sum()) <= 1e-15:
                    continue
                d_vec = par_d1 + extra_d  # (n_act,)
                r_km = d_vec[:, None] * ru_flat[None, :]  # (n_act, n_rays)
                dx_km = r_km * cos_az[None, :]
                dy_km = r_km * sin_az[None, :]
                rlat = par_lats[:, None] + dy_km / KM_PER_DEG_LAT
                rlon = par_lons[:, None] + dx_km / (KM_PER_DEG_LON * np.maximum(cos_p[:, None], 1e-4))
                in_box = (
                    (rlat >= g.min_lat) & (rlat <= g.max_lat) & (rlon >= g.min_lon) & (rlon <= g.max_lon)
                )
                in_disc = (
                    np.hypot((rlon - site_lon) * KM_PER_DEG_LON * cos_s, (rlat - site_lat) * KM_PER_DEG_LAT)
                    <= local_radius_km
                )
                if parent_q12 is not None or parent_mxy is not None:
                    q12_a = np.zeros((n_act, 2), dtype=np.float64) if parent_q12 is None else np.asarray(parent_q12[act_p], dtype=np.float64)
                    mxy_a = np.zeros((n_act, 2), dtype=np.float64) if parent_mxy is None else np.asarray(parent_mxy[act_p], dtype=np.float64)
                    u2 = r_km * r_km + (d_vec * d_vec)[:, None]
                    eta_ray = (
                        q12_a[:, [0]] * (dx_km * dx_km - dy_km * dy_km) / u2
                        + q12_a[:, [1]] * (2.0 * dx_km * dy_km) / u2
                        + mxy_a[:, [0]] * dx_km / np.sqrt(u2)
                        + mxy_a[:, [1]] * dy_km / np.sqrt(u2)
                    )
                    w_ray = np.exp(np.clip(eta_ray, -8.0, 8.0))
                    # Normalize over all rays so total R^2 Cauchy probability is 1.0 (preserving exact parent productivity!)
                    w_ray = w_ray / np.maximum(w_ray.sum(axis=1, keepdims=True), 1e-30)
                else:
                    w_ray = np.full((n_act, n_rays), 1.0 / n_rays, dtype=np.float64)
                par_ray_rates[:, g_idx, :] = w_gen[:, None] * w_ray * (in_box & in_disc)

        tot_bg = float(bg_local_rates.sum())
        tot_par = float(par_ray_rates.sum())
        lam_local = tot_bg + tot_par
        if lam_local <= 1e-12:
            return {
                "lat": np.full(16, site_lat, dtype=np.float64),
                "lon": np.full(16, site_lon, dtype=np.float64),
                "depth_km": np.full(16, 8.0, dtype=np.float64),
                "mag": np.full(16, m_lo_eng, dtype=np.float64),
                "weights": np.ones(16, dtype=np.float64),
                "expected_count": 0.0,
            }

        # Combine background cells + active parent rays into one exact categorical target & proximity-tilted proposal
        bg_idx_act = np.flatnonzero(bg_local_rates > 0.0)
        n_bg_act = bg_idx_act.size
        flat_par = par_ray_rates.ravel()
        par_nz = np.flatnonzero(flat_par > 0.0)

        p_atoms = np.concatenate([bg_local_rates[bg_idx_act], flat_par[par_nz]]) / lam_local
        # Compute approximate distance to site for importance-proposal tilting toward close ruptures
        dist_bg = np.hypot((cx_f[bg_idx_act] - site_lon) * KM_PER_DEG_LON * cos_s, (cy_f[bg_idx_act] - site_lat) * KM_PER_DEG_LAT)
        if par_nz.size > 0:
            p_i_nz, rem_nz = np.divmod(par_nz, 2 * n_rays)
            g_i_nz, r_i_nz = np.divmod(rem_nz, n_rays)
            d_nz = par_d1[p_i_nz] + np.where(g_i_nz == 1, d_extra, 0.0)
            r_nz = d_nz * ru_flat[r_i_nz]
            cos_pnz = np.maximum(np.cos(np.radians(par_lats[p_i_nz])), 1e-4)
            la_nz = par_lats[p_i_nz] + (r_nz * sin_az[r_i_nz]) / KM_PER_DEG_LAT
            lo_nz = par_lons[p_i_nz] + (r_nz * cos_az[r_i_nz]) / (KM_PER_DEG_LON * cos_pnz)
            dist_par = np.hypot((lo_nz - site_lon) * KM_PER_DEG_LON * cos_s, (la_nz - site_lat) * KM_PER_DEG_LAT)
        else:
            p_i_nz = g_i_nz = r_i_nz = np.zeros(0, dtype=np.int64)
            la_nz = lo_nz = dist_par = np.zeros(0, dtype=np.float64)

        dist_atoms = np.concatenate([dist_bg, dist_par])
        prox = np.exp(-dist_atoms / 40.0)
        q_atoms = 0.25 * p_atoms + 0.75 * ((p_atoms * prox) / max(float(np.sum(p_atoms * prox)), 1e-30))
        q_atoms = q_atoms / q_atoms.sum()

        picks = rng.choice(p_atoms.size, size=n_draws, p=q_atoms)
        iw_spatial = p_atoms[picks] / np.maximum(q_atoms[picks], 1e-30)

        lats_out = np.empty(n_draws, dtype=np.float64)
        lons_out = np.empty(n_draws, dtype=np.float64)
        deps_out = np.empty(n_draws, dtype=np.float64)
        betas_out = np.empty(n_draws, dtype=np.float64)

        is_bg_pick = picks < n_bg_act
        if np.any(is_bg_pick):
            n_b_draws = int(is_bg_pick.sum())
            c_chosen = bg_idx_act[picks[is_bg_pick]]
            ila_c, ilo_c = np.divmod(c_chosen, g.n_lon)
            # Sample uniformly inside cell intersected with local disc
            la_b = lat_e[ila_c] + dlat * rng.random(n_b_draws)
            lo_b = lon_e[ilo_c] + dlon * rng.random(n_b_draws)
            for _ in range(12):
                bad = np.hypot((lo_b - site_lon) * KM_PER_DEG_LON * cos_s, (la_b - site_lat) * KM_PER_DEG_LAT) > local_radius_km
                if not np.any(bad):
                    break
                nb = int(bad.sum())
                la_b[bad] = lat_e[ila_c[bad]] + dlat * rng.random(nb)
                lo_b[bad] = lon_e[ilo_c[bad]] + dlon * rng.random(nb)
            lats_out[is_bg_pick] = la_b
            lons_out[is_bg_pick] = lo_b
            deps_out[is_bg_pick] = rng.uniform(4.0, 14.0, size=n_b_draws)
            betas_out[is_bg_pick] = beta_cells[c_chosen]

        if np.any(~is_bg_pick):
            k_par = picks[~is_bg_pick] - n_bg_act
            n_p_draws = int(k_par.size)
            # Add continuous jitter within each (u_rad, az) polar cell while keeping inside disc & box
            pi_d = p_i_nz[k_par]
            gi_d = g_i_nz[k_par]
            ri_d = r_i_nz[k_par]
            ir_bin, iaz_bin = np.divmod(ri_d, n_az)
            u_j = np.clip((ir_bin + rng.random(n_p_draws)) / n_rad, 1e-6, 1.0 - 1e-6)
            az_j = (iaz_bin + rng.random(n_p_draws)) * (2.0 * math.pi / n_az)
            d_j = par_d1[pi_d] + np.where(gi_d == 1, d_extra, 0.0)
            r_j = np.minimum(d_j * np.sqrt(1.0 / ((1.0 - u_j) ** 2) - 1.0), 250.0)
            cos_pj = np.maximum(np.cos(np.radians(par_lats[pi_d])), 1e-4)
            la_p = par_lats[pi_d] + (r_j * np.sin(az_j)) / KM_PER_DEG_LAT
            lo_p = par_lons[pi_d] + (r_j * np.cos(az_j)) / (KM_PER_DEG_LON * cos_pj)
            out_dom = (
                (la_p < g.min_lat) | (la_p > g.max_lat) | (lo_p < g.min_lon) | (lo_p > g.max_lon)
                | (np.hypot((lo_p - site_lon) * KM_PER_DEG_LON * cos_s, (la_p - site_lat) * KM_PER_DEG_LAT) > local_radius_km)
            )
            la_p = np.where(out_dom, la_nz[k_par], la_p)
            lo_p = np.where(out_dom, lo_nz[k_par], lo_p)
            lats_out[~is_bg_pick] = la_p
            lons_out[~is_bg_pick] = lo_p
            deps_out[~is_bg_pick] = np.clip(par_deps[pi_d] + rng.normal(0.0, 2.0, size=n_p_draws), 1.5, 25.0)
            betas_out[~is_bg_pick] = par_betas[pi_d]

        # Importance-tilted magnitude sampling on [m_lo_eng, m_max] toward larger M >= 5.5 ruptures
        beta_q = np.maximum(0.45 * betas_out, 0.55)
        span_m = max(m_max - m_lo_eng, 0.2)
        norm_p = np.maximum(1.0 - np.exp(-betas_out * span_m), 1e-12)
        norm_q = np.maximum(1.0 - np.exp(-beta_q * span_m), 1e-12)
        u_m = rng.random(n_draws)
        mags_out = m_lo_eng - np.log1p(-u_m * norm_q) / beta_q
        log_iw_m = (
            np.log(betas_out / norm_p)
            - np.log(beta_q / norm_q)
            - (betas_out - beta_q) * (mags_out - m_lo_eng)
        )
        iw_tot = iw_spatial * np.exp(np.clip(log_iw_m, -30.0, 30.0))
        return {
            "lat": lats_out,
            "lon": lons_out,
            "depth_km": deps_out,
            "mag": mags_out,
            "weights": iw_tot,
            "expected_count": float(lam_local),
        }

    # ------------------------------------------------------------------ in-window cascade
    def _cascade_grid(self, horizon_days: float) -> dict:
        """Renewal solution W on a grid up to the horizon (cached per horizon and fitted n)."""
        import torch
        from scipy.interpolate import CubicSpline
        from cvar_psha.eq_jepa.model_hjepa import _eval_volterra_bg_integral, _eval_volterra_psi, _solve_volterra_cascade_grid
        n = float(self.k) * self.mean_productivity()
        if not n < 1.0:
            raise ValueError(f"ETASLite in-window cascade needs a subcritical branching ratio, got n = {n:.4f}")
        key = (
            round(float(horizon_days), 9),
            round(n, 12),
            round(float(self.c_days), 12),
            round(float(self.p), 12),
            round(float(self.d_km), 9),
            round(float(self.f_d), 9),
            round(float(self.b), 9),
            None if self.target_thin_ratio is None else round(float(self.target_thin_ratio), 9),
            self.n_volterra_grid,
        )
        cache = getattr(self, "_cascade_cache", {})
        if key not in cache:
            f64 = lambda v: torch.tensor(float(v), dtype=torch.float64)
            tau, W, _ = _solve_volterra_cascade_grid(f64(n), f64(self.c_days), f64(self.p),
                                                     t_max=max(float(horizon_days), 1.0), n_grid=self.n_volterra_grid)
            bg = float(_eval_volterra_bg_integral(torch.tensor([float(horizon_days)], dtype=torch.float64), tau, W)[0])
            d_ext = self.mean_child_d()
            lon_e, lat_e = self._cell_edges()
            i_la, i_lo = np.divmod(np.arange(self.grid.n_cells), self.grid.n_lon)
            lat_c = 0.5 * (lat_e[i_la] + lat_e[i_la + 1])
            lon_c = 0.5 * (lon_e[i_lo] + lon_e[i_lo + 1])
            bg_tr = self._cell_scale_masses(lat_c, lon_c, scale_d_km=d_ext)
            log_ages = np.linspace(math.log(1e-7), math.log(40000.0), 768)
            psi_grid = _eval_volterra_psi(
                torch.from_numpy(np.exp(log_ages))[None, :],
                torch.tensor([float(horizon_days)], dtype=torch.float64),
                tau,
                W,
                f64(self.c_days),
                f64(self.p),
            )[0].numpy()
            psi_spl = CubicSpline(log_ages, psi_grid, bc_type="natural", extrapolate=True)
            cache[key] = {
                "tau": tau,
                "W": W,
                "bg_int_W": bg,
                "n": n,
                "d_extra": d_ext,
                "bg_transition": bg_tr,
                "psi_log_spline": psi_spl,
            }
            self._cascade_cache = cache
        return cache[key]

    def _cascade_psi(self, age: np.ndarray, horizon_days: float, cas: dict) -> np.ndarray:
        """Psi_i = int_0^Delta W(v) psi(a_i + Delta - v) dv: expected events of all generations in the
        window per unit direct productivity of a parent of age a_i."""
        import torch
        from cvar_psha.eq_jepa.model_hjepa import _eval_volterra_psi
        out = np.empty(age.size)
        f64 = lambda v: torch.tensor(float(v), dtype=torch.float64)
        for s in range(0, age.size, 65536):
            a = torch.tensor(np.asarray(age[s:s + 65536], dtype=float), dtype=torch.float64)[None, :]
            out[s:s + 65536] = _eval_volterra_psi(a, torch.tensor([float(horizon_days)], dtype=torch.float64),
                                                   cas["tau"], cas["W"], f64(self.c_days), f64(self.p))[0].numpy()
        return out
