"""MLE-calibrated Spatiotemporal ETAS Baseline for L0/L1 Prospective Benchmarking.

Implements a classical Ogata-style spatiotemporal Epidemic-Type Aftershock Sequence
(ETAS) model fit by maximum likelihood on the 2006-2018 training catalog:

  lambda(t, x, y | H_t) = mu_0 * u(x, y)
    + sum_{t_i < t} K * 10^{alpha (M_i - M_0)}
      * ((p - 1) c^{p - 1}) / (t - t_i + c)^p
      * (1 / (2 pi sigma_i^2)) * exp(-r_i^2 / (2 sigma_i^2))

where sigma_i = d_0 * 10^{gamma (M_i - M_0)} is magnitude-dependent spatial
aftershock zone scaling, and u(x, y) is a Gaussian-smoothed 2006-2018 background
seismicity density with a CSEP uniform floor.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, optimize
import torch

from cvar_psha.eq_jepa.model_hjepa import LN10, AnisotropicPPConfig


class SpatiotemporalETASBaseline:
    """Classical MLE-fitted spatiotemporal ETAS point-process baseline."""

    def __init__(self, cfg: AnisotropicPPConfig):
        self.cfg = cfg
        self.bg_grid: np.ndarray | None = None
        self.depth_edges: np.ndarray = np.linspace(cfg.min_depth, cfg.max_depth, 14)
        self.depth_density: np.ndarray | None = None
        self.beta: float = LN10
        self.mmax: float = 7.70

        # Grid cell centers (degrees) and area (deg^2)
        lon_edges = np.linspace(cfg.min_lon, cfg.max_lon, cfg.n_grid_lon + 1)
        lat_edges = np.linspace(cfg.min_lat, cfg.max_lat, cfg.n_grid_lat + 1)
        self.lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
        self.lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
        self.dlon = float(lon_edges[1] - lon_edges[0])
        self.dlat = float(lat_edges[1] - lat_edges[0])
        self.cell_area_deg2 = self.dlon * self.dlat
        lon_g, lat_g = np.meshgrid(self.lon_c, self.lat_c)  # (n_lat, n_lon)
        self.grid_lon_flat = lon_g.ravel()
        self.grid_lat_flat = lat_g.ravel()

        # ETAS parameters: (mu_0_day, K, alpha, c_days, p, d0_deg, gamma)
        self.params: dict[str, float] = {
            "mu0_day": 1.0,
            "K": 0.04,
            "alpha": 0.65,
            "c_days": 0.05,
            "p": 1.15,
            "d0_deg": 0.08,
            "gamma": 0.22,
        }

    def _window_rates(
        self,
        item: dict[str, torch.Tensor],
        theta_vec: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Compute (expected_total_count, cell_probs_flat) for one prospective window."""
        assert self.bg_grid is not None
        mu0_day = math.exp(float(np.clip(theta_vec[0], -6.0, 4.0)))
        K = math.exp(float(np.clip(theta_vec[1], -8.0, 2.0)))
        alpha = float(np.clip(theta_vec[2], 0.15, 1.35))
        c_days = math.exp(float(np.clip(theta_vec[3], -6.0, 1.0)))
        p = 1.02 + 1.2 * (1.0 / (1.0 + math.exp(-float(np.clip(theta_vec[4], -6.0, 6.0)))))
        d0_deg = math.exp(float(np.clip(theta_vec[5], -4.5, 0.5)))
        gamma = float(np.clip(theta_vec[6], 0.0, 0.55))

        h = float(item["horizon_days"])
        bg_rate_flat = mu0_day * h * self.bg_grid.ravel()  # integrates to mu0_day * h

        mask = item["event_mask"].numpy()
        if not mask.any():
            tot = float(bg_rate_flat.sum())
            return max(tot, 1e-6), bg_rate_flat / max(tot, 1e-12)

        ev = item["events"].numpy()[mask]
        dt = np.maximum(ev[:, 0].astype(np.float64), 1e-4)
        lats = ev[:, 1].astype(np.float64)
        lons = ev[:, 2].astype(np.float64)
        mags = ev[:, 4].astype(np.float64)
        dm = np.clip(mags - self.cfg.mag_min, 0.0, 5.5)

        # Exact integral of normalized Omori-Utsu kernel (p-1) c^(p-1) (dt + s + c)^(-p) over s in [0, h]
        omori_int = (c_days ** (p - 1.0)) * (
            np.power(dt + c_days, 1.0 - p) - np.power(dt + h + c_days, 1.0 - p)
        )
        ev_counts = K * np.power(10.0, alpha * dm) * omori_int  # (E,)

        # Magnitude-dependent isotropic spatial Gaussian on deg grid (with cos(lat) foreshortening)
        sig_deg = np.clip(d0_deg * np.power(10.0, gamma * dm), 0.03, 2.5)  # (E,)
        dx = (self.grid_lon_flat[None, :] - lons[:, None]) * math.cos(math.radians(36.5))
        dy = self.grid_lat_flat[None, :] - lats[:, None]
        r2 = dx * dx + dy * dy
        k_spat = np.exp(-0.5 * r2 / (sig_deg[:, None] ** 2))
        k_spat = k_spat / np.maximum(k_spat.sum(axis=1, keepdims=True), 1e-12)  # exact discrete cell norm

        trig_flat = ev_counts @ k_spat
        total_flat = np.maximum(bg_rate_flat + trig_flat, 1e-12)
        tot = float(total_flat.sum())
        return max(tot, 1e-6), total_flat / max(tot, 1e-12)

    def fit(self, cached_items: list[dict[str, torch.Tensor]], train_indices: list[int]) -> None:
        c = self.cfg
        all_lats, all_lons, all_deps, all_mags = [], [], [], []
        for idx in train_indices:
            m = cached_items[idx]["future_mask"].numpy()
            if m.any():
                ev = cached_items[idx]["future_events"].numpy()[m]
                all_lats.append(ev[:, 1])
                all_lons.append(ev[:, 2])
                all_deps.append(ev[:, 3])
                all_mags.append(ev[:, 4])

        if all_lats:
            lats_cat = np.concatenate(all_lats)
            lons_cat = np.concatenate(all_lons)
            deps_cat = np.concatenate(all_deps)
            mags_cat = np.concatenate(all_mags)

            lon_edges = np.linspace(c.min_lon, c.max_lon, c.n_grid_lon + 1)
            lat_edges = np.linspace(c.min_lat, c.max_lat, c.n_grid_lat + 1)
            h2, _, _ = np.histogram2d(lats_cat, lons_cat, bins=[lat_edges, lon_edges])
            h2_smooth = ndimage.gaussian_filter(h2.astype(np.float64), sigma=0.85) + 0.05
            self.bg_grid = h2_smooth / float(h2_smooth.sum())

            dh, _ = np.histogram(deps_cat, bins=self.depth_edges)
            dh = np.maximum(dh, 1)
            dz = np.diff(self.depth_edges)
            self.depth_density = (dh / dh.sum()) / dz

            mean_dm = max(float(np.mean(mags_cat) - c.mag_min), 0.15)
            self.beta = float(np.clip(1.0 / mean_dm, 0.45 * LN10, 1.6 * LN10))
        else:
            self.bg_grid = np.full((c.n_grid_lat, c.n_grid_lon), 1.0 / (c.n_grid_lat * c.n_grid_lon))
            dz = np.diff(self.depth_edges)
            self.depth_density = np.full(len(dz), 1.0 / (c.max_depth - c.min_depth))

        # Precompute training future event grid cell indices
        train_items = [cached_items[i] for i in train_indices]
        train_cells = []
        for it in train_items:
            m = it["future_mask"].numpy()
            if m.any():
                fut = it["future_events"].numpy()[m]
                i_lat = np.clip(((fut[:, 1] - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).astype(int), 0, c.n_grid_lat - 1)
                i_lon = np.clip(((fut[:, 2] - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).astype(int), 0, c.n_grid_lon - 1)
                train_cells.append(i_lat * c.n_grid_lon + i_lon)
            else:
                train_cells.append(np.empty(0, dtype=int))

        def _neg_ll(theta_vec: np.ndarray) -> float:
            nll = 0.0
            for it, cells in zip(train_items, train_cells):
                tot, probs = self._window_rates(it, theta_vec)
                n_obs = len(cells)
                nll += tot
                if n_obs > 0:
                    nll -= n_obs * math.log(max(tot, 1e-12)) + float(np.sum(np.log(np.maximum(probs[cells], 1e-12))))
            return nll / max(len(train_items), 1)

        x0 = np.array([math.log(0.8), math.log(0.04), 0.65, math.log(0.05), -2.0, math.log(0.08), 0.22], dtype=np.float64)
        bounds = [(-3.0, 2.5), (-6.0, 0.5), (0.20, 1.25), (-5.0, 0.0), (-4.0, 3.0), (-3.5, 0.0), (0.0, 0.45)]
        res = optimize.minimize(_neg_ll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 45})
        self._theta_opt = res.x.copy()
        self.params = {
            "mu0_day": math.exp(float(self._theta_opt[0])),
            "K": math.exp(float(self._theta_opt[1])),
            "alpha": float(self._theta_opt[2]),
            "c_days": math.exp(float(self._theta_opt[3])),
            "p": 1.02 + 1.2 / (1.0 + math.exp(-float(self._theta_opt[4]))),
            "d0_deg": math.exp(float(self._theta_opt[5])),
            "gamma": float(self._theta_opt[6]),
        }

    def predict_window(self, item: dict[str, torch.Tensor]) -> tuple[float, np.ndarray]:
        return self._window_rates(item, self._theta_opt)

    def log_likelihood_item(self, item: dict[str, torch.Tensor]) -> tuple[float, float, np.ndarray]:
        """Return ``(log_likelihood, predicted_count, spatial_cell_probs)``."""
        assert self.depth_density is not None
        c = self.cfg
        mu, cell_probs = self.predict_window(item)
        h = float(item["horizon_days"])
        mask = item["future_mask"].numpy()
        ll = -mu
        if mask.any():
            fut = item["future_events"].numpy()[mask]
            lats, lons, deps, mags = fut[:, 1], fut[:, 2], fut[:, 3], fut[:, 4]
            i_lat = np.clip(((lats - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).astype(int), 0, c.n_grid_lat - 1)
            i_lon = np.clip(((lons - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).astype(int), 0, c.n_grid_lon - 1)
            obs_cells = i_lat * c.n_grid_lon + i_lon
            f_xy = np.maximum(cell_probs[obs_cells], 1e-12) / self.cell_area_deg2
            i_dep = np.clip(np.searchsorted(self.depth_edges, deps, side="right") - 1, 0, len(self.depth_density) - 1)
            f_z = self.depth_density[i_dep]
            norm_m = 1.0 - math.exp(-self.beta * (self.mmax - c.mag_min))
            f_m = (self.beta / norm_m) * np.exp(-self.beta * (mags - c.mag_min))
            ll += float(np.sum(np.log(max(mu / h, 1e-12)) + np.log(f_xy) + np.log(f_z) + np.log(f_m)))
        return ll, mu, cell_probs
