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
                 m_d: float | None = None, bg_cascade_spread: str = "in_cell_local"):
        super().__init__(grid, smoothing)
        self.in_window_cascade, self.decluster_background = bool(in_window_cascade), bool(decluster_background)
        self.n_volterra_grid = int(n_volterra_grid)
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
        self.fit_info: dict = {}

    # ------------------------------------------------------------------ kernels
    def d_of_m(self, m) -> np.ndarray:
        """Spatial regularisation distance d(m) = d0 + f_d 0.01 10^(0.5 m) km (HKJ06 Eq. 19)."""
        return self.d_km + self.f_d * 0.01 * 10.0 ** (0.5 * np.asarray(m, dtype=float))

    def productivity(self, m) -> np.ndarray:
        """rho(m) / k = 10^(alpha (m - m_d)) (HKJ06 Eq. 11)."""
        return 10.0 ** (self.alpha * (np.asarray(m, dtype=float) - self.m_d))

    def magnitude_bin_probs(self) -> np.ndarray:
        """P_m over the grid's magnitude bins: GR with b on [m_d, m_max] (HKJ06 Eq. 13, L139)."""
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
    def fit(self, events: list[EarthquakeEvent], t_start: datetime, t_end: datetime,
            background_probs: np.ndarray | None = None, max_iter: int = 2000, tol: float = 1e-10) -> dict:
        """Maximum-likelihood ``mu_s`` and ``k`` on the training period [t_start, t_end).

        Space-time point-process log-likelihood of the ETES intensity (HKJ06 Eq. 9; Ogata 1988
        form sum_j log lambda(t_j, r_j) - int lambda), with the kernel shapes held fixed:
            log L = sum_j log(mu_s u(r_j) + k S_j) - mu_s T - k sum_i rho_i [Psi]_i F_i(region),
        u = mu_0 / cell area (km^2), S_j = sum_{t_i<t_j} rho_i psi(t_j - t_i) f(r_j - r_i).
        Target events are the events in the region with m >= m_d in the period; every earlier
        event (any location, m >= m_d) acts as a parent. log L is concave in (mu_s, k); it is
        maximised by EM (Poisson-mixture responsibilities). ``mu_0`` (background cell
        probabilities, HKJ06 Eq. 14) is ``background_probs`` if given; otherwise, with
        ``decluster_background`` (default), it is updated in the same EM as the smoothed
        histogram of the background responsibilities phi_j (stochastic declustering, Zhuang et
        al. 2002); with ``decluster_background=False`` it is the smoothed histogram of all
        training events (legacy).
        """
        g = self.grid
        t, lat, lon, mag = self._arrays([e for e in events if e.time < t_end], t_start)
        T = _days(t_end - t_start)
        tgt = (t >= 0.0) & self._in_region(lat, lon)
        update_mu0 = background_probs is None and self.decluster_background
        if background_probs is None:
            hist = np.bincount(self._cell_of(lat[tgt], lon[tgt]), minlength=g.n_cells).astype(float) + self.smoothing
            mu0 = hist / hist.sum()
        else:
            mu0 = np.asarray(background_probs, dtype=float)
            mu0 = mu0 / mu0.sum()
        lon_e, lat_e = self._cell_edges()
        i_lat, i_lon = np.divmod(np.arange(g.n_cells), g.n_lon)
        lat_c = 0.5 * (lat_e[i_lat] + lat_e[i_lat + 1])
        area = (lon_e[1] - lon_e[0]) * KM_PER_DEG_LON * np.cos(np.radians(lat_c)) * (lat_e[1] - lat_e[0]) * KM_PER_DEG_LAT

        rho = self.productivity(mag)
        dd = self.d_of_m(mag)
        cos_lon_par = KM_PER_DEG_LON * np.cos(np.radians(lat))
        idx_t = np.flatnonzero(tgt)
        S = np.zeros(idx_t.size)
        if idx_t.size > 5000:
            import torch
            t_t = torch.from_numpy(t)
            lat_t = torch.from_numpy(lat)
            lon_t = torch.from_numpy(lon)
            cos_t = torch.from_numpy(cos_lon_par)
            dd2_t = torch.from_numpy(dd * dd)
            pref_t = torch.from_numpy(rho * ((self.p - 1.0) * (self.c_days ** (self.p - 1.0))) * dd / (2.0 * math.pi))
            neg_p = -float(self.p)
            c_d = float(self.c_days)
            par_chunk = 32768
            with torch.no_grad():
                for s0 in range(0, idx_t.size, 512):
                    jj = idx_t[s0:s0 + 512]
                    n_par = int(np.searchsorted(t, t[jj].max(), side="left"))
                    if n_par == 0:
                        continue
                    jj_t = torch.from_numpy(jj)
                    tj = t_t[jj_t][:, None]
                    laj = lat_t[jj_t][:, None]
                    loj = lon_t[jj_t][:, None]
                    acc_s = torch.zeros(len(jj), dtype=torch.float64)
                    for p0 in range(0, n_par, par_chunk):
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
                    S[s0:s0 + len(jj)] = acc_s.numpy()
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
                    contrib = rho[None, p0:p1] * omori_pdf(dt, self.c_days, self.p) * powerlaw_kernel_density(x, y, dd[None, p0:p1])
                    acc_s += np.where(dt > 0, contrib, 0.0).sum(axis=1)
                S[s0:s0 + len(jj)] = acc_s
        cell_t = self._cell_of(lat[idx_t], lon[idx_t])
        u = mu0[cell_t] / area[cell_t]
        F_region = np.concatenate([self.cell_masses(lat[s:s + 2048], lon[s:s + 2048], mag[s:s + 2048]).sum(axis=1)
                                   for s in range(0, t.size, 2048)]) if t.size else np.zeros(0)
        comp_k = float(np.sum(rho * (omori_cdf(T - t, self.c_days, self.p)
                                     - omori_cdf(-t, self.c_days, self.p)) * F_region))
        n = idx_t.size
        mu_s, k = 0.5 * n / T, 0.5 * n / max(comp_k, 1e-12)
        for it in range(max_iter):
            bg, tr = mu_s * u, k * S
            phi = bg / np.maximum(bg + tr, 1e-300)
            mu_new, k_new = phi.sum() / T, (n - phi.sum()) / max(comp_k, 1e-300)
            done = abs(mu_new - mu_s) <= tol * mu_s and abs(k_new - k) <= tol * max(k, 1e-12)
            if update_mu0:  # M-step for the background cell probabilities (Zhuang et al. 2002)
                hist = np.bincount(cell_t, weights=phi, minlength=g.n_cells) + self.smoothing
                mu0_new = hist / hist.sum()
                done = done and float(np.abs(mu0_new - mu0).max()) <= tol
                mu0 = mu0_new
                u = mu0[cell_t] / area[cell_t]
            mu_s, k = mu_new, k_new
            if done:
                break
        if not done:
            warnings.warn(f"ETASLite EM stopped at max_iter={max_iter} before reaching tol={tol}", stacklevel=2)
        lam = mu_s * u + k * S
        J = np.stack([u, S], axis=1) / lam[:, None]
        info = J.T @ J  # observed information of (mu_s, k)
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            cov = np.full((2, 2), np.nan)
        self.mu_s, self.k, self.mu0 = float(mu_s), float(k), mu0
        self.fit_info = {"mu_s": self.mu_s, "k": self.k, "se_mu_s": float(np.sqrt(cov[0, 0])),
                         "se_k": float(np.sqrt(cov[1, 1])), "loglik": float(np.log(lam).sum() - mu_s * T - k * comp_k),
                         "n_events": int(n), "T_days": T, "n_iter": it + 1, "converged": bool(done),
                         "branching_ratio": float(self.k * self.mean_productivity()),
                         "m_d": self.m_d,
                         "in_window_cascade": self.in_window_cascade,
                         "decluster_background": bool(update_mu0),
                         "bg_cascade_spread": self.bg_cascade_spread}
        return self.fit_info

    def mean_productivity(self) -> float:
        """E[10^(alpha (m - m_d))] under P_m, so that n = k * this is the branching ratio."""
        beta, a = self.b * math.log(10.0), self.alpha * math.log(10.0)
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
