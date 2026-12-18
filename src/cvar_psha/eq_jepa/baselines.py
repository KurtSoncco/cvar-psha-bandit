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
                 fit_kernel_params: bool = False, max_branching_ratio: float | None = None):
        super().__init__(grid, smoothing)
        self.in_window_cascade, self.decluster_background = bool(in_window_cascade), bool(decluster_background)
        self.n_volterra_grid = int(n_volterra_grid)
        self.fit_kernel_params = bool(fit_kernel_params)
        self.max_branching_ratio = None if max_branching_ratio is None else float(max_branching_ratio)
        if self.max_branching_ratio is not None and not (0.0 < self.max_branching_ratio < 1.0):
            raise ValueError(f"max_branching_ratio must lie in (0, 1), got {self.max_branching_ratio}")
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
        """E[d(m)] under P_m (GR with b on [m_d, m_max]): the extra Cauchy scale of a child's offspring."""
        beta, h = self.b * math.log(10.0), 0.5 * math.log(10.0)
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

    def _cell_of(self, lat, lon):
        g = self.grid
        i = np.clip(((lat - g.min_lat) / (g.max_lat - g.min_lat) * g.n_lat).astype(int), 0, g.n_lat - 1)
        j = np.clip(((lon - g.min_lon) / (g.max_lon - g.min_lon) * g.n_lon).astype(int), 0, g.n_lon - 1)
        return i * g.n_lon + j

    def _in_region(self, lat, lon):
        g = self.grid
        return (lat >= g.min_lat) & (lat <= g.max_lat) & (lon >= g.min_lon) & (lon <= g.max_lon)

    # ------------------------------------------------------------------ fitting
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
            t_t = torch.from_numpy(t).to(device=dev, dtype=torch.float64)
            lat_t = torch.from_numpy(lat).to(device=dev, dtype=torch.float64)
            lon_t = torch.from_numpy(lon).to(device=dev, dtype=torch.float64)
            cos_t = torch.from_numpy(cos_lon_par).to(device=dev, dtype=torch.float64)
            dd2_t = torch.from_numpy(dd * dd).to(device=dev, dtype=torch.float64)
            pref_np = rho * ((float(p) - 1.0) * (float(c_days) ** (float(p) - 1.0))) * dd / (2.0 * math.pi)
            pref_t = torch.from_numpy(pref_np).to(device=dev, dtype=torch.float64)
            big_idx_t = (
                torch.from_numpy(np.flatnonzero(mag >= self.m_d + 1.2)).to(device=dev, dtype=torch.long)
                if fast_approx_lookback_days is not None
                else None
            )
            neg_p = -float(p)
            c_d = float(c_days)
            tgt_chunk = 1024 if dev.type == "cuda" else 512
            par_chunk = 65536 if dev.type == "cuda" else 32768
            with torch.no_grad():
                for s0 in range(0, idx_t.size, tgt_chunk):
                    jj = idx_t[s0:s0 + tgt_chunk]
                    n_par = int(np.searchsorted(t, t[jj].max(), side="left"))
                    if n_par == 0:
                        continue
                    jj_t = torch.from_numpy(jj).to(device=dev, dtype=torch.long)
                    tj = t_t[jj_t][:, None]
                    laj = lat_t[jj_t][:, None]
                    loj = lon_t[jj_t][:, None]
                    acc_s = torch.zeros(len(jj), device=dev, dtype=torch.float64)

                    if fast_approx_lookback_days is not None:
                        p_lo = int(np.searchsorted(t, t[jj].min() - float(fast_approx_lookback_days), side="left"))
                    else:
                        p_lo = 0

                    for p0 in range(p_lo, n_par, par_chunk):
                        p1 = min(p0 + par_chunk, n_par)
                        dt = tj - t_t[None, p0:p1]
                        pos = dt > 0.0
                        dt_c = torch.where(pos, dt, torch.zeros_like(dt)) + c_d
                        om = torch.exp(neg_p * torch.log(dt_c))
                        dx = (loj - lon_t[None, p0:p1]) * cos_t[None, p0:p1]
                        dy = (laj - lat_t[None, p0:p1]) * KM_PER_DEG_LAT
                        u_sp = dx * dx + dy * dy + dd2_t[None, p0:p1]
                        kern = pref_t[None, p0:p1] * om / (u_sp * torch.sqrt(u_sp))
                        acc_s += torch.where(pos, kern, torch.zeros_like(kern)).sum(dim=1)

                    if p_lo > 0 and big_idx_t is not None and big_idx_t.numel() > 0:
                        old_big = big_idx_t[big_idx_t < p_lo]
                        if old_big.numel() > 0:
                            dt = tj - t_t[old_big][None, :]
                            pos = dt > 0.0
                            dt_c = torch.where(pos, dt, torch.zeros_like(dt)) + c_d
                            om = torch.exp(neg_p * torch.log(dt_c))
                            dx = (loj - lon_t[old_big][None, :]) * cos_t[old_big][None, :]
                            dy = (laj - lat_t[old_big][None, :]) * KM_PER_DEG_LAT
                            u_sp = dx * dx + dy * dy + dd2_t[old_big][None, :]
                            kern = pref_t[old_big][None, :] * om / (u_sp * torch.sqrt(u_sp))
                            acc_s += torch.where(pos, kern, torch.zeros_like(kern)).sum(dim=1)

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

    def fit(self, events: list[EarthquakeEvent], t_start: datetime, t_end: datetime,
            background_probs: np.ndarray | None = None, max_iter: int = 2000, tol: float = 1e-10) -> dict:
        """Maximum-likelihood fitting on the training period [t_start, t_end).

        When ``fit_kernel_params=False`` (default), holds ``(alpha, c_days, p, b)`` fixed and
        estimates ``(mu_s, k)`` (plus declustered ``mu_0`` when ``decluster_background=True``) via EM.
        When ``fit_kernel_params=True`` (full-strength B0/B1 ETAS per PLAN_GATE_C_AMENDMENT.md §3),
        estimates ``b`` by exact truncated Gutenberg-Richter MLE on [m_d, m_max] and maximizes the
        profiled space-time point-process log-likelihood jointly over ``(alpha, c_days, p)`` and
        ``(mu_s, k, mu_0)`` (subject to ``branching_ratio <= max_branching_ratio`` when specified),
        followed by an exact untruncated EM polish at the optimal kernel parameters.
        """
        g = self.grid
        t, lat, lon, mag = self._arrays([e for e in events if e.time < t_end], t_start)
        T = _days(t_end - t_start)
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
        F_region = np.concatenate([self.cell_masses(lat[s:s + 2048], lon[s:s + 2048], mag[s:s + 2048]).sum(axis=1)
                                   for s in range(0, t.size, 2048)]) if t.size else np.zeros(0)

        eff_max_br = self.max_branching_ratio
        if self.fit_kernel_params and eff_max_br is None and self.in_window_cascade:
            eff_max_br = 0.98

        m0_tgt = float(g.magnitude_edges[0])
        if self.fit_kernel_params and idx_t.size >= 25:
            from scipy.optimize import minimize

            # Fit GR b strictly on complete target threshold m0_tgt so sub-threshold M < m0_tgt roll-off
            # never corrupts [m0_tgt, m_max] bin slopes or heavy-tail productivity!
            m_fit_lo = m0_tgt if (np.sum(mag[idx_t] >= m0_tgt) >= 25) else self.m_d
            self.b = self._fit_truncated_gr_b(mag[idx_t], m_lo=m_fit_lo)
            if self.m_d < m0_tgt - 1e-12:
                self.target_thin_ratio = float(np.sum(mag[idx_t] >= m0_tgt)) / float(max(idx_t.size, 1))
            else:
                self.target_thin_ratio = None
            fast_lb = 365.0 if idx_t.size > 40000 else None
            is_small_par = (mag < self.m_d + 1.2) if fast_lb is not None else None

            def _neg_profile_ll(theta_u: np.ndarray) -> float:
                # Smooth bounded parameterization: alpha in [0.35, 1.15], c in [4e-4, 0.25], p in [1.03, 1.65]
                s_a = 1.0 / (1.0 + math.exp(-float(np.clip(theta_u[0], -20.0, 20.0))))
                s_c = 1.0 / (1.0 + math.exp(-float(np.clip(theta_u[1], -20.0, 20.0))))
                s_p = 1.0 / (1.0 + math.exp(-float(np.clip(theta_u[2], -20.0, 20.0))))
                alp = 0.35 + 0.80 * s_a
                cd = 4e-4 * ((0.25 / 4e-4) ** s_c)
                pv = 1.03 + 0.62 * s_p

                self.alpha, self.c_days, self.p = alp, cd, pv
                mp = self.mean_productivity()
                k_cap = (eff_max_br / mp) if eff_max_br is not None else None
                rho_cand = 10.0 ** (alp * (mag - self.m_d))
                t_hi_comp = np.minimum(T - t, fast_lb) if (fast_lb is not None and is_small_par is not None) else (T - t)
                if fast_lb is not None and is_small_par is not None:
                    t_hi_eff = np.where(is_small_par, t_hi_comp, T - t)
                    t_lo_eff = np.where(is_small_par, np.minimum(-t, fast_lb), -t)
                else:
                    t_hi_eff, t_lo_eff = T - t, -t
                ck = float(np.sum(rho_cand * np.maximum(omori_cdf(t_hi_eff, cd, pv) - omori_cdf(t_lo_eff, cd, pv), 0.0) * F_region))
                S_cand = self._compute_trigger_potential_S(
                    t, lat, lon, mag, idx_t, alp, cd, pv, fast_approx_lookback_days=fast_lb
                )
                _, _, _, _, _, ll_val = self._em_solve_rates(
                    S_cand, ck, cell_t, area, mu0_init, T, update_mu0, k_cap, max_iter=250, tol=1e-6
                )
                return -ll_val

            def _logit(v: float, lo: float, hi: float) -> float:
                r = min(max((v - lo) / (hi - lo), 1e-4), 1.0 - 1e-4)
                return math.log(r / (1.0 - r))

            x0 = np.array([
                _logit(float(self.alpha), 0.35, 1.15),
                _logit(math.log(max(float(self.c_days), 4.1e-4) / 4e-4) / math.log(0.25 / 4e-4), 0.0, 1.0),
                _logit(float(self.p), 1.03, 1.65),
            ], dtype=float)
            opt_res = minimize(
                _neg_profile_ll,
                x0,
                method="Nelder-Mead",
                options={"maxiter": 45, "xatol": 2e-2, "fatol": 0.5},
            )
            _neg_profile_ll(opt_res.x)

        mp_final = self.mean_productivity()
        k_cap_final = (eff_max_br / mp_final) if eff_max_br is not None else None
        S = self._compute_trigger_potential_S(
            t, lat, lon, mag, idx_t, float(self.alpha), float(self.c_days), float(self.p), fast_approx_lookback_days=None
        )
        rho = self.productivity(mag)
        comp_k = float(np.sum(rho * (omori_cdf(T - t, self.c_days, self.p)
                                     - omori_cdf(-t, self.c_days, self.p)) * F_region))
        mu_s, k, mu0, n_it, done, ll_final = self._em_solve_rates(
            S, comp_k, cell_t, area, mu0_init, T, update_mu0, k_cap_final, max_iter=max_iter, tol=tol
        )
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
                         "n_events": int(n), "T_days": T, "n_iter": n_it, "converged": bool(done),
                         "branching_ratio": float(self.k * self.mean_productivity()),
                         "alpha": float(self.alpha), "c_days": float(self.c_days),
                         "p": float(self.p), "b": float(self.b),
                         "m_d": self.m_d,
                         "target_thin_ratio": self.target_thin_ratio,
                         "fit_kernel_params": self.fit_kernel_params,
                         "max_branching_ratio": eff_max_br,
                         "in_window_cascade": self.in_window_cascade,
                         "decluster_background": bool(update_mu0),
                         "bg_cascade_spread": self.bg_cascade_spread}
        return self.fit_info

    def mean_productivity(self) -> float:
        """E[10^(alpha (m - m_d))] under P_m, so that n = k * this is the branching ratio.

        When ``target_thin_ratio`` is set (``m_d < m0_tgt``), accounts for sub-threshold detection
        roll-off on ``[m_d, m0_tgt)`` so observed ``M >= m_d`` branching matches the fitted catalog's
        empirical ``[m_d, m0_tgt)`` vs ``[m0_tgt, m_max]`` mixture!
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
            t, lat, lon, mag = self._arrays([e for e in history if e.time < now], now)
            if t.size:
                age = -t
                dpsi = omori_cdf(age + H, self.c_days, self.p) - omori_cdf(age, self.c_days, self.p)
                w = self.k * self.productivity(mag) * dpsi
                ix = np.flatnonzero(w > 0)
                for s in range(0, ix.size, 2048):
                    b = ix[s:s + 2048]
                    rate = rate + w[b] @ self.cell_masses(lat[b], lon[b], mag[b])
                if cas is not None:  # later generations triggered inside the window
                    wc = self.k * self.productivity(mag) * np.maximum(self._cascade_psi(age, H, cas) - dpsi, 0.0)
                    ix = np.flatnonzero(wc > 0)
                    for s in range(0, ix.size, 2048):
                        b = ix[s:s + 2048]
                        rate = rate + wc[b] @ self.cell_masses(lat[b], lon[b], mag[b], extra_d_km=cas["d_extra"])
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
        t, lat, lon, mag = self._arrays(events, t_ref)
        keep = t < max_win
        t, lat, lon, mag = t[keep], lat[keep], lon[keep], mag[keep]
        if t.size == 0:
            return rates[:, :, None] * pm[None, None, :]

        kp = self.k * self.productivity(mag)
        # Process parent chunks of 2048 so peak memory stays small even for >200,000 M>=2.0 events
        for s0 in range(0, t.size, 2048):
            s1 = min(s0 + 2048, t.size)
            tb = t[s0:s1]
            kpb = kp[s0:s1]
            f1_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1])  # (P_b, n_cells)
            fc_b = self.cell_masses(lat[s0:s1], lon[s0:s1], mag[s0:s1], extra_d_km=cas["d_extra"]) if cas is not None else None

            ages_mat = t_win[:, None] - tb[None, :]  # (W, P_b)
            valid = ages_mat > 0.0
            if not np.any(valid):
                continue
            ages_pos = np.where(valid, ages_mat, 0.0)
            dpsi = np.where(valid, omori_cdf(ages_pos + H, self.c_days, self.p) - omori_cdf(ages_pos, self.c_days, self.p), 0.0)
            w1 = dpsi * kpb[None, :]
            rates += w1 @ f1_b
            if cas is not None and fc_b is not None:
                flat_valid_ages = ages_mat[valid]
                psi_valid = self._cascade_psi(flat_valid_ages, H, cas)
                wc = np.zeros_like(dpsi)
                wc[valid] = np.maximum(psi_valid - dpsi[valid], 0.0)
                wc *= kpb[None, :]
                rates += wc @ fc_b

        return rates[:, :, None] * pm[None, None, :]

    # ------------------------------------------------------------------ in-window cascade
    def _cascade_grid(self, horizon_days: float) -> dict:
        """Renewal solution W on a grid up to the horizon (cached per horizon and fitted n)."""
        import torch
        from cvar_psha.eq_jepa.model_hjepa import _eval_volterra_bg_integral, _solve_volterra_cascade_grid
        n = float(self.k) * self.mean_productivity()
        if not n < 1.0:
            raise ValueError(f"ETASLite in-window cascade needs a subcritical branching ratio, got n = {n:.4f}")
        key = (round(float(horizon_days), 9), n, self.c_days, self.p, self.n_volterra_grid)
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
            cache[key] = {"tau": tau, "W": W, "bg_int_W": bg, "n": n, "d_extra": d_ext, "bg_transition": bg_tr}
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
