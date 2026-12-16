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
    return d / (2.0 * math.pi * (x * x + y * y + d * d) ** 1.5)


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
    a_i the parent's age at t and F_i(c) the exact kernel mass in cell c. Like HKJ06's direct
    use of Eq. 9, this omits events triggered by yet-unobserved events inside the window
    (HKJ06 L151-L155), so long windows during sequences are underestimated.
    """

    def __init__(self, grid, k=None, alpha=0.8, c_days=0.0035, p=1.18, d_km=0.5, q=1.5,
                 f_d=0.006, b=1.0, m_max=8.0, mu_s=None, smoothing=0.1):
        super().__init__(grid, smoothing)
        if q != 1.5:
            raise ValueError("ETASLite uses the HKJ06 power-law kernel exponent 1.5 (Eq. 17)")
        self.k, self.alpha, self.c_days, self.p, self.d_km, self.q = k, alpha, c_days, p, d_km, q
        self.f_d, self.b, self.m_max, self.mu_s = f_d, b, m_max, mu_s
        self.m_d = float(grid.magnitude_edges[0])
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

    def cell_masses(self, lat, lon, mag) -> np.ndarray:
        """F_i(c): exact mass of parent i's kernel in every cell, shape (n_parents, n_cells),
        on the local flat projection x = dlon 111.32 cos(lat_i), y = dlat 110.57 km."""
        lat, lon, mag = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (lat, lon, mag))
        lon_e, lat_e = self._cell_edges()
        xe = (lon_e[None, :] - lon[:, None]) * KM_PER_DEG_LON * np.cos(np.radians(lat))[:, None]
        ye = (lat_e[None, :] - lat[:, None]) * KM_PER_DEG_LAT
        d = self.d_of_m(mag)[:, None, None]
        G = _pl_quadrant_mass(xe[:, None, :], ye[:, :, None], d)       # (P, n_lat+1, n_lon+1)
        cell = G[:, 1:, 1:] - G[:, :-1, 1:] - G[:, 1:, :-1] + G[:, :-1, :-1]
        return cell.reshape(len(lat), -1)

    def _arrays(self, events, t_ref: datetime):
        ev = [e for e in events if e.magnitude >= self.m_d]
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
        probabilities, HKJ06 Eq. 14) is ``background_probs`` or, by default, the smoothed
        histogram of the training events.
        """
        g = self.grid
        t, lat, lon, mag = self._arrays([e for e in events if e.time < t_end], t_start)
        T = _days(t_end - t_start)
        tgt = (t >= 0.0) & self._in_region(lat, lon)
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
        idx_t = np.flatnonzero(tgt)
        S = np.zeros(idx_t.size)
        for s0 in range(0, idx_t.size, 256):
            jj = idx_t[s0:s0 + 256]
            n_par = int(np.searchsorted(t, t[jj].max(), side="left"))
            if n_par == 0:
                continue
            dt = t[jj][:, None] - t[None, :n_par]
            x = (lon[jj][:, None] - lon[None, :n_par]) * KM_PER_DEG_LON * np.cos(np.radians(lat[None, :n_par]))
            y = (lat[jj][:, None] - lat[None, :n_par]) * KM_PER_DEG_LAT
            contrib = rho[None, :n_par] * omori_pdf(dt, self.c_days, self.p) * powerlaw_kernel_density(x, y, dd[None, :n_par])
            S[s0:s0 + len(jj)] = np.where(dt > 0, contrib, 0.0).sum(axis=1)
        u = mu0[self._cell_of(lat[idx_t], lon[idx_t])] / area[self._cell_of(lat[idx_t], lon[idx_t])]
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
            mu_s, k = mu_new, k_new
            if done:
                break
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
                         "n_events": int(n), "T_days": T, "n_iter": it + 1,
                         "branching_ratio": float(self.k * self.mean_productivity())}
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
        rate = self.mu_s * self.mu0 * float(horizon_days)
        if history:
            now = issue_time or history[-1].time
            t, lat, lon, mag = self._arrays([e for e in history if e.time < now], now)
            if t.size:
                age = -t
                dpsi = omori_cdf(age + horizon_days, self.c_days, self.p) - omori_cdf(age, self.c_days, self.p)
                w = self.k * self.productivity(mag) * dpsi
                ix = np.flatnonzero(w > 0)
                for s in range(0, ix.size, 2048):
                    b = ix[s:s + 2048]
                    rate = rate + w[b] @ self.cell_masses(lat[b], lon[b], mag[b])
        return rate[:, None] * pm[None, :]
