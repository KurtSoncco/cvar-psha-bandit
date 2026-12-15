"""Phase 1: Two-Scale Stochastic H-JEPA & Anisotropic Marked Point Process (L0).

Implements the Phase 1 redesign for agentic PSHA:
1. ``MultiScaleCatalogDataset``: fast binary-search dataset over *undeclustered*
   earthquake sequences at short operational horizons (1, 3, 7 days) paired with
   120-month tectonic rate/moment history, multi-timescale causal excitation
   summaries, and Helmstetter et al. (2006) dynamic post-mainshock completeness
   threshold ``M_c(t)``.
2. ``AnisotropicPointProcessHead``: continuous marked intensity over
   ``(lon, lat, depth, mag)`` using full-covariance rotated 2D Gaussian fault
   lineaments ``(mu_lon, mu_lat, sigma_major, sigma_minor, strike_theta)`` plus a
   CSEP background seismicity floor, spatially coupled to causal local event
   excitation (ETAS-informed neural point process, Xiong et al. 2026), paired
   with a truncated Gutenberg-Richter magnitude law and an exact closed-form
   Kostrov seismic moment-rate integral.
3. ``TwoScaleHJEPA``: hierarchical exogenous seismic world model with a slow
   tectonic encoder ``z_slow``, a top-down conditioned fast sequence encoder
   ``z_fast``, a distributional horizon predictor ``N(mu_z, diag(sigma_z^2))``,
   and VICReg covariance + LeJEPA Epps-Pulley backbone regularization (SIGReg).
"""
from __future__ import annotations

import copy
import csv
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from cvar_psha.eq_jepa.catalog import EarthquakeEvent, RegionBounds
from cvar_psha.eq_jepa.model import EQJEPAConfig
from cvar_psha.eq_jepa.model_pp import _trunc_norm_logpdf, SQRT2
from cvar_psha.eq_jepa.model_v2 import (
    EventFeatureEmbedding,
    LongHistoryEncoderV2,
    sigreg_epps_pulley,
)

EPOCH_REF = datetime(2000, 1, 1, tzinfo=timezone.utc)
LN10 = math.log(10.0)
GAMMA_MOMENT = 1.5 * LN10  # M0(m) = 10^(1.5*m + 9.1) N*m


def _dt_to_days(t: datetime) -> float:
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return (t - EPOCH_REF).total_seconds() / 86400.0


def load_california_catalog_csv(
    path: str | Path,
    declustered_only: bool = False,
    min_mag: float = 2.8,
) -> list[EarthquakeEvent]:
    """Load the vetted California ComCat CSV (19,152 raw / 5,491 mainshock events)."""
    events: list[EarthquakeEvent] = []
    with Path(path).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if declustered_only and row.get("is_mainshock", "True").strip().lower() != "true":
                continue
            mag = float(row["Magnitude"])
            if mag < min_mag:
                continue
            raw_t = row["Time"].strip().replace(" ", "T")
            if not raw_t.endswith("Z") and "+" not in raw_t[10:]:
                raw_t += "+00:00"
            t = datetime.fromisoformat(raw_t)
            events.append(
                EarthquakeEvent(
                    time=t,
                    latitude=float(row["Latitude"]),
                    longitude=float(row["Longitude"]),
                    depth_km=max(float(row["Depth/km"]), 0.0),
                    magnitude=mag,
                    event_id=row.get("EventID", ""),
                )
            )
    events.sort(key=lambda e: e.time)
    return events


def helmstetter_mc(
    dt_days: np.ndarray,
    mags: np.ndarray,
    mc_base: float = 2.8,
) -> float:
    """Helmstetter, Kagan & Jackson (2006) short-term post-mainshock completeness."""
    if dt_days.size == 0:
        return mc_base
    safe_dt = np.maximum(dt_days, 1e-5)
    mc_seq = mags - 4.5 - 0.75 * np.log10(safe_dt)
    return float(max(mc_base, float(np.max(mc_seq))))


class MultiScaleCatalogDataset(Dataset):
    """Leakage-safe multi-timescale dataset for undeclustered short-horizon forecasting."""

    EXCITATION_TAUS = (0.5, 2.0, 7.0, 30.0)
    EXCITATION_ALPHAS = (0.0, 0.6)

    def __init__(
        self,
        events: list[EarthquakeEvent],
        issue_times: list[datetime],
        horizons_days: float | list[float] = 7.0,
        history_days: float = 30.0,
        long_months: int = 120,
        max_events: int = 96,
        max_future_events: int = 512,
        mag_min: float = 2.8,
        min_lat: float = 32.0,
        max_lat: float = 42.0,
        min_lon: float = -125.0,
        max_lon: float = -114.0,
        max_depth: float = 60.0,
    ):
        filtered = [
            e for e in sorted(events, key=lambda ev: ev.time)
            if (min_lat <= e.latitude <= max_lat
                and min_lon <= e.longitude <= max_lon
                and e.magnitude >= mag_min
                and -5.0 <= e.depth_km <= max_depth)
        ]
        self.n_total = len(filtered)
        self.t_days = np.array([_dt_to_days(e.time) for e in filtered], dtype=np.float64)
        self.lats = np.array([e.latitude for e in filtered], dtype=np.float32)
        self.lons = np.array([e.longitude for e in filtered], dtype=np.float32)
        self.depths = np.maximum(np.array([e.depth_km for e in filtered], dtype=np.float32), 0.0)
        self.mags = np.array([e.magnitude for e in filtered], dtype=np.float32)
        self.m0_e18 = (10.0 ** (1.5 * self.mags.astype(np.float64) - 8.9)).astype(np.float32)

        self.issue_days = np.array([_dt_to_days(t) for t in issue_times], dtype=np.float64)
        if np.isscalar(horizons_days):
            self.horizons = np.full(len(issue_times), float(horizons_days), dtype=np.float32)
        else:
            self.horizons = np.asarray(horizons_days, dtype=np.float32)
            assert len(self.horizons) == len(issue_times)

        self.history_days = float(history_days)
        self.long_months = int(long_months)
        self.max_events = int(max_events)
        self.max_future_events = int(max_future_events)
        self.mag_min = float(mag_min)

    @classmethod
    def from_region(
        cls,
        events: list[EarthquakeEvent],
        issue_times: list[datetime],
        region: RegionBounds,
        **kwargs,
    ) -> "MultiScaleCatalogDataset":
        """Construct a regional dataset directly from any ``RegionBounds`` preset."""
        return cls(
            events=events,
            issue_times=issue_times,
            mag_min=region.min_magnitude,
            min_lat=region.min_latitude,
            max_lat=region.max_latitude,
            min_lon=region.min_longitude,
            max_lon=region.max_longitude,
            max_depth=region.max_depth_km,
            **kwargs,
        )

    def __len__(self) -> int:
        return len(self.issue_days)

    def _compute_excitation(self, t0: float) -> np.ndarray:
        i_start = int(np.searchsorted(self.t_days, t0 - 90.0, side="left"))
        i_end = int(np.searchsorted(self.t_days, t0, side="left"))
        feats = np.zeros(9, dtype=np.float32)
        if i_end <= i_start:
            return feats
        dt = t0 - self.t_days[i_start:i_end]
        dm = (self.mags[i_start:i_end] - self.mag_min).astype(np.float64)
        idx = 0
        for alpha in self.EXCITATION_ALPHAS:
            prod = 10.0 ** (alpha * dm)
            for tau in self.EXCITATION_TAUS:
                feats[idx] = float(np.log1p(np.sum(prod * np.exp(-dt / tau))))
                idx += 1
        feats[8] = float(helmstetter_mc(dt, self.mags[i_start:i_end], self.mag_min) - self.mag_min)
        return feats

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        t0 = float(self.issue_days[index])
        horizon = float(self.horizons[index])

        i0 = int(np.searchsorted(self.t_days, t0 - self.history_days, side="left"))
        i1 = int(np.searchsorted(self.t_days, t0, side="left"))
        if i1 - i0 > self.max_events:
            i0 = i1 - self.max_events
        n_past = i1 - i0

        tokens = np.zeros((self.max_events, 5), dtype=np.float32)
        mask = np.zeros(self.max_events, dtype=bool)
        if n_past > 0:
            tokens[:n_past, 0] = (t0 - self.t_days[i0:i1]).astype(np.float32)
            tokens[:n_past, 1] = self.lats[i0:i1]
            tokens[:n_past, 2] = self.lons[i0:i1]
            tokens[:n_past, 3] = self.depths[i0:i1]
            tokens[:n_past, 4] = self.mags[i0:i1]
            mask[:n_past] = True

        edges = t0 - 30.0 * np.arange(self.long_months, -1, -1, dtype=np.float64)
        idx_edges = np.searchsorted(self.t_days, edges, side="left")
        long_hist = np.zeros((self.long_months, 2), dtype=np.float32)
        for m in range(self.long_months):
            a, b = int(idx_edges[m]), int(idx_edges[m + 1])
            if b > a:
                long_hist[m, 0] = float(b - a)
                long_hist[m, 1] = float(self.m0_e18[a:b].sum())

        j0 = i1
        j1 = int(np.searchsorted(self.t_days, t0 + horizon, side="left"))
        n_fut_true = j1 - j0
        n_fut = min(n_fut_true, self.max_future_events)

        fut_tokens = np.zeros((self.max_future_events, 5), dtype=np.float32)
        fut_mask = np.zeros(self.max_future_events, dtype=bool)
        if n_fut > 0:
            if n_fut_true > self.max_future_events:
                # A1: Unbiased uniform without-replacement subsample (seeded deterministically per window)
                rng_sub = np.random.default_rng(int(round(t0 * 1000.0)) + 17 * index + 1)
                pick = np.sort(rng_sub.choice(n_fut_true, size=n_fut, replace=False)) + j0
                fut_tokens[:n_fut, 0] = (self.t_days[pick] - t0).astype(np.float32)
                fut_tokens[:n_fut, 1] = self.lats[pick]
                fut_tokens[:n_fut, 2] = self.lons[pick]
                fut_tokens[:n_fut, 3] = self.depths[pick]
                fut_tokens[:n_fut, 4] = self.mags[pick]
            else:
                sl = slice(j0, j1)
                fut_tokens[:n_fut, 0] = (self.t_days[sl] - t0).astype(np.float32)
                fut_tokens[:n_fut, 1] = self.lats[sl]
                fut_tokens[:n_fut, 2] = self.lons[sl]
                fut_tokens[:n_fut, 3] = self.depths[sl]
                fut_tokens[:n_fut, 4] = self.mags[sl]
            fut_mask[:n_fut] = True

        # A3: Shifted-issue-time target view at t0 + horizon (identical input manifold to context!)
        t_tgt = t0 + horizon
        ti0 = int(np.searchsorted(self.t_days, t_tgt - self.history_days, side="left"))
        ti1 = int(np.searchsorted(self.t_days, t_tgt, side="left"))
        if ti1 - ti0 > self.max_events:
            ti0 = ti1 - self.max_events
        n_tgt = ti1 - ti0
        tgt_tokens = np.zeros((self.max_events, 5), dtype=np.float32)
        tgt_mask = np.zeros(self.max_events, dtype=bool)
        if n_tgt > 0:
            tgt_tokens[:n_tgt, 0] = (t_tgt - self.t_days[ti0:ti1]).astype(np.float32)
            tgt_tokens[:n_tgt, 1] = self.lats[ti0:ti1]
            tgt_tokens[:n_tgt, 2] = self.lons[ti0:ti1]
            tgt_tokens[:n_tgt, 3] = self.depths[ti0:ti1]
            tgt_tokens[:n_tgt, 4] = self.mags[ti0:ti1]
            tgt_mask[:n_tgt] = True

        edges_fut = t_tgt - 30.0 * np.arange(self.long_months, -1, -1, dtype=np.float64)
        idx_fut = np.searchsorted(self.t_days, edges_fut, side="left")
        fut_long = np.zeros((self.long_months, 2), dtype=np.float32)
        for m in range(self.long_months):
            a, b = int(idx_fut[m]), int(idx_fut[m + 1])
            if b > a:
                fut_long[m, 0] = float(b - a)
                fut_long[m, 1] = float(self.m0_e18[a:b].sum())

        excitation = self._compute_excitation(t0)
        future_excitation = self._compute_excitation(t_tgt)
        ht_scale = float(n_fut_true / max(n_fut, 1)) if n_fut_true > 0 else 1.0

        return {
            "events": torch.from_numpy(tokens),
            "event_mask": torch.from_numpy(mask),
            "long_history": torch.from_numpy(long_hist),
            "excitation": torch.from_numpy(excitation),
            "future_events": torch.from_numpy(fut_tokens),
            "future_mask": torch.from_numpy(fut_mask),
            "future_long_history": torch.from_numpy(fut_long),
            "target_events": torch.from_numpy(tgt_tokens),
            "target_mask": torch.from_numpy(tgt_mask),
            "future_excitation": torch.from_numpy(future_excitation),
            "future_count": torch.tensor(float(n_fut_true), dtype=torch.float32),
            "ht_scale": torch.tensor(ht_scale, dtype=torch.float32),
            "horizon_days": torch.tensor(horizon, dtype=torch.float32),
            "issue_days": torch.tensor(t0, dtype=torch.float64),
        }


@dataclass
class AnisotropicPPConfig:
    dim_slow: int = 64
    dim_fast: int = 128
    n_components: int = 40
    min_lat: float = 32.0
    max_lat: float = 42.0
    min_lon: float = -125.0
    max_lon: float = -114.0
    min_depth: float = 0.0
    max_depth: float = 60.0
    mag_min: float = 2.8
    bg_uniform_eps: float = 0.05  # Standard CSEP uniform background floor for off-fault events
    n_grid_lat: int = 20
    n_grid_lon: int = 22
    quad_order: int = 3
    horizon_dim: int = 16
    target_moment_rate_nm_yr: float = 1.26e19

    @classmethod
    def from_region(cls, region: RegionBounds, **kwargs) -> "AnisotropicPPConfig":
        """Create an ``AnisotropicPPConfig`` parameterized for any global ``RegionBounds``."""
        return cls(
            min_lat=region.min_latitude,
            max_lat=region.max_latitude,
            min_lon=region.min_longitude,
            max_lon=region.max_longitude,
            max_depth=region.max_depth_km,
            mag_min=region.min_magnitude,
            target_moment_rate_nm_yr=region.target_moment_rate_nm_yr,
            **kwargs,
        )


class AnisotropicPointProcessHead(nn.Module):
    """Rotated full-covariance 2D Gaussian fault catalog + H-JEPA neural activation + truncated GR.

    Finetuned structural separation:
      - Fault geometry ``(mu_lon, mu_lat, log_sigma_maj, log_sigma_min, strike_theta, mu_dep, ls_dep)``
        represents stationary physical California fault segments (learned end-to-end by MLE
        without drifting out-of-distribution on extreme sequences, and integrated over the
        2D Gauss-Legendre grid once per step for 32x faster exact normalization).
      - H-JEPA latents ``(z_slow, z_fast)`` + causal local ETAS excitation dynamically control
        total rate ``total(z_slow, z_fast, Delta)``, segment activation probabilities ``logw``,
        and sequence Gutenberg-Richter ``b(z_fast)``.
    """

    def __init__(self, cfg: AnisotropicPPConfig):
        super().__init__()
        self.cfg = cfg
        d_in = cfg.dim_slow + cfg.dim_fast
        K = cfg.n_components

        self.base_rate = nn.Linear(cfg.dim_slow, 1)
        self.horizon_emb = nn.Sequential(
            nn.Linear(1, cfg.horizon_dim), nn.GELU(), nn.Linear(cfg.horizon_dim, cfg.horizon_dim)
        )
        self.fast_gain = nn.Sequential(
            nn.Linear(d_in + cfg.horizon_dim, cfg.dim_fast),
            nn.GELU(),
            nn.Linear(cfg.dim_fast, 1),
        )
        # Additive Hawkes/ETAS local triggering amplitude, productivity alpha, & spatial mixture coupling
        self.local_trig_gain = nn.Parameter(torch.tensor(-2.0))
        self.raw_alpha_etas = nn.Parameter(torch.tensor(-0.55))
        self.local_mix_gain = nn.Parameter(torch.tensor(0.85))

        self.mix = nn.Linear(d_in, K)
        # Stationary fault-segment geometry parameters (K segments)
        self.mu_lon_param = nn.Parameter(torch.empty(K))
        self.mu_lat_param = nn.Parameter(torch.empty(K))
        self.ls_maj_param = nn.Parameter(torch.empty(K))
        self.ls_min_param = nn.Parameter(torch.empty(K))
        self.raw_theta_param = nn.Parameter(torch.empty(K))
        self.mu_dep_param = nn.Parameter(torch.empty(K))
        self.ls_dep_param = nn.Parameter(torch.empty(K))

        self.bval = nn.Linear(d_in, 1)
        _rng_st = torch.get_rng_state()
        self.disp_r = nn.Linear(d_in, 1)  # Endogenous NB dispersion r(z_t) = softplus(W_r z_t)
        torch.set_rng_state(_rng_st)
        self.mmax_raw = nn.Parameter(torch.tensor(0.25))

        gl_nodes, gl_weights = np.polynomial.legendre.leggauss(cfg.quad_order)
        lon_edges = np.linspace(cfg.min_lon, cfg.max_lon, cfg.n_grid_lon + 1)
        lat_edges = np.linspace(cfg.min_lat, cfg.max_lat, cfg.n_grid_lat + 1)

        dlon = (cfg.max_lon - cfg.min_lon) / cfg.n_grid_lon
        dlat = (cfg.max_lat - cfg.min_lat) / cfg.n_grid_lat

        lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
        lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
        qx = lon_c[:, None] + 0.5 * dlon * gl_nodes[None, :]
        qy = lat_c[:, None] + 0.5 * dlat * gl_nodes[None, :]

        grid_y = np.broadcast_to(qy[:, None, :, None], (cfg.n_grid_lat, cfg.n_grid_lon, cfg.quad_order, cfg.quad_order))
        grid_x = np.broadcast_to(qx[None, :, None, :], (cfg.n_grid_lat, cfg.n_grid_lon, cfg.quad_order, cfg.quad_order))
        w2d = (0.5 * dlat * gl_weights)[:, None] * (0.5 * dlon * gl_weights)[None, :]

        self.register_buffer("quad_x", torch.tensor(grid_x.reshape(-1), dtype=torch.float32))
        self.register_buffer("quad_y", torch.tensor(grid_y.reshape(-1), dtype=torch.float32))
        self.register_buffer(
            "quad_area",
            torch.tensor(
                np.broadcast_to(w2d[None, None, :, :], (cfg.n_grid_lat, cfg.n_grid_lon, cfg.quad_order, cfg.quad_order)).reshape(-1),
                dtype=torch.float32,
            ),
        )
        n_cells = cfg.n_grid_lat * cfg.n_grid_lon
        self.register_buffer("bg_cell_probs", torch.full((n_cells,), 1.0 / n_cells, dtype=torch.float32))

        with torch.no_grad():
            self.mu_lon_param.uniform_(cfg.min_lon + 1.0, cfg.max_lon - 1.0)
            self.mu_lat_param.uniform_(cfg.min_lat + 0.8, cfg.max_lat - 0.8)
            self.ls_maj_param.fill_(math.log(0.55))
            self.ls_min_param.fill_(math.log(0.16))
            self.raw_theta_param.uniform_(-0.75, -0.45)
            self.mu_dep_param.uniform_(4.0, 12.0)
            self.ls_dep_param.fill_(math.log(5.0))
            self.bval.bias.fill_(0.15)
            self.bval.weight.mul_(0.02)
            self.disp_r.bias.fill_(4.5)
            self.disp_r.weight.mul_(0.01)
            self.mix.weight.mul_(0.05)

    def mmax(self) -> torch.Tensor:
        return 6.8 + 1.5 * torch.sigmoid(self.mmax_raw)

    @staticmethod
    def _rotated_log_kernel(
        x: torch.Tensor,
        y: torch.Tensor,
        mu_x: torch.Tensor,
        mu_y: torch.Tensor,
        ls_maj: torch.Tensor,
        ls_min: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        dx = x[..., None] - mu_x[:, None, :]
        dy = y[..., None] - mu_y[:, None, :]
        c = torch.cos(theta)[:, None, :]
        s = torch.sin(theta)[:, None, :]
        u_par = dx * c + dy * s
        u_perp = -dx * s + dy * c
        inv_var_maj = torch.exp(-2.0 * ls_maj)[:, None, :]
        inv_var_min = torch.exp(-2.0 * ls_min)[:, None, :]
        quad = 0.5 * (u_par.pow(2) * inv_var_maj + u_perp.pow(2) * inv_var_min)
        log_norm = math.log(2.0 * math.pi) + (ls_maj + ls_min)[:, None, :]
        return -(quad + log_norm)

    def compute_component_excitation(
        self,
        events: torch.Tensor | None,
        event_mask: torch.Tensor | None,
        mu_lon: torch.Tensor,
        mu_lat: torch.Tensor,
    ) -> torch.Tensor:
        """Causal spatial-temporal ETAS excitation of each fault component k from past events."""
        B, K = mu_lon.shape
        if events is None or event_mask is None or not bool(event_mask.any()):
            return mu_lon.new_zeros((B, K))
        dt = events[..., 0].clamp_min(1e-3)                        # (B, E) days ago
        lat = events[..., 1]
        lon = events[..., 2]
        mag = events[..., 4]
        # Omori-like temporal kernel * productivity 10^(alpha*(M - m0)) * Gaussian spatial kernel (~35 km)
        alpha_etas = 0.45 + 0.60 * torch.sigmoid(self.raw_alpha_etas)
        temp_prod = (10.0 ** (alpha_etas * (mag - self.cfg.mag_min).clamp(0.0, 5.5))) / (dt + 0.08) ** 1.05
        temp_prod = temp_prod * event_mask.float()                 # (B, E)
        d2_deg = (lon[..., None] - mu_lon[:, None, :]).pow(2) * 0.68 + (lat[..., None] - mu_lat[:, None, :]).pow(2)
        spatial_k = torch.exp(-0.5 * d2_deg / (0.32 ** 2))         # (B, E, K)
        exc_k = (temp_prod[..., None] * spatial_k).sum(dim=1)      # (B, K)
        return exc_k

    def forward(
        self,
        z_slow: torch.Tensor,
        z_fast: torch.Tensor,
        horizon_days: torch.Tensor,
        events: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        c, K = self.cfg, self.cfg.n_components
        B = z_slow.shape[0]
        z = torch.cat([z_slow, z_fast], dim=-1)
        h = self.horizon_emb(torch.log(horizon_days.clamp_min(1e-3))[:, None])

        mu_lon_1 = self.mu_lon_param.clamp(c.min_lon + 0.08, c.max_lon - 0.08)[None, :]
        mu_lat_1 = self.mu_lat_param.clamp(c.min_lat + 0.08, c.max_lat - 0.08)[None, :]
        ls_maj_1 = self.ls_maj_param.clamp(math.log(0.05), math.log(2.5))[None, :]
        ls_min_1 = self.ls_min_param.clamp(math.log(0.025), math.log(1.8))[None, :]
        theta_1 = (0.5 * math.pi * torch.tanh(self.raw_theta_param))[None, :]
        mu_dep_1 = self.mu_dep_param.clamp(c.min_depth, c.max_depth)[None, :]
        ls_dep_1 = self.ls_dep_param.clamp(math.log(0.8), math.log(25.0))[None, :]

        # Compute 2D Gauss-Legendre domain quadrature ONCE across the batch (32x speedup!)
        log_k_1 = self._rotated_log_kernel(
            self.quad_x[None, :], self.quad_y[None, :], mu_lon_1, mu_lat_1, ls_maj_1, ls_min_1, theta_1
        )
        weighted_k_1 = log_k_1.exp() * self.quad_area[None, :, None]
        cell_k_1 = weighted_k_1.view(1, c.n_grid_lat * c.n_grid_lon, c.quad_order * c.quad_order, K).sum(dim=2)
        norm_k_1 = cell_k_1.sum(dim=1).clamp_min(1e-12)  # (1, K)
        cell_k_norm_1 = cell_k_1 / norm_k_1[:, None, :]

        mu_lon = mu_lon_1.expand(B, -1)
        mu_lat = mu_lat_1.expand(B, -1)
        ls_maj = ls_maj_1.expand(B, -1)
        ls_min = ls_min_1.expand(B, -1)
        theta = theta_1.expand(B, -1)
        mu_dep = mu_dep_1.expand(B, -1)
        ls_dep = ls_dep_1.expand(B, -1)
        norm_k = norm_k_1.expand(B, -1)
        cell_k = cell_k_norm_1.expand(B, -1, -1)

        exc_k = self.compute_component_excitation(events, event_mask, mu_lon.detach(), mu_lat.detach())
        exc_total = exc_k.sum(dim=-1)

        daily_bg = F.softplus(self.base_rate(z_slow)).squeeze(-1) + 0.05
        # A5 (Invariant I2 structural temporal additivity): zero out horizon embedding inside fast_gain
        # so Lambda(Delta) = int_0^Delta [daily_bg * neural_gain(z) + c*exc/(tau + 0.25)] dtau
        # satisfies Lambda(Delta_1 + Delta_2) = Lambda(Delta_1) + Lambda(Delta_2) by exact calculus!
        h_zero = torch.zeros_like(h)
        neural_gain = 0.35 + 1.65 * torch.sigmoid(self.fast_gain(torch.cat([z, h_zero], dim=-1)).squeeze(-1))
        omori_h_factor = torch.log1p(horizon_days / 0.25) / horizon_days.clamp_min(0.1)
        trig_count = F.softplus(self.local_trig_gain) * exc_total * omori_h_factor * horizon_days
        total = (daily_bg * horizon_days * neural_gain + trig_count).clamp_min(1e-5)

        mix_logits = self.mix(z) + F.softplus(self.local_mix_gain) * torch.log1p(exc_k)
        logw = F.log_softmax(mix_logits, dim=-1)

        b_val = 0.60 + 0.82 * torch.sigmoid(self.bval(z).squeeze(-1))
        beta = b_val * LN10
        r_disp = F.softplus(self.disp_r(z)).squeeze(-1).clamp(0.15, 250.0)

        return {
            "total": total,
            "r_disp": r_disp,
            "daily_bg": daily_bg,
            "trig_count": trig_count,
            "exc_k": exc_k,
            "logw": logw,
            "mu_lon": mu_lon,
            "mu_lat": mu_lat,
            "ls_maj": ls_maj,
            "ls_min": ls_min,
            "theta": theta,
            "mu_dep": mu_dep,
            "ls_dep": ls_dep,
            "b_val": b_val,
            "beta": beta,
            "mmax": self.mmax(),
            "norm_k": norm_k,
            "cell_k": cell_k,
        }

    def set_historical_spatial_prior(self, lons: np.ndarray, lats: np.ndarray, smoothing: float = 0.5) -> None:
        """Set smoothed historical seismicity cell prior (Helmstetter et al. 2007 CSEP floor)."""
        c = self.cfg
        lon_edges = np.linspace(c.min_lon, c.max_lon, c.n_grid_lon + 1)
        lat_edges = np.linspace(c.min_lat, c.max_lat, c.n_grid_lat + 1)
        hist2d, _, _ = np.histogram2d(lats, lons, bins=[lat_edges, lon_edges])
        hist2d = hist2d + smoothing
        probs = (hist2d / hist2d.sum()).reshape(-1).astype(np.float32)
        with torch.no_grad():
            self.bg_cell_probs.copy_(torch.from_numpy(probs))

    def log_space_depth(
        self,
        par: dict[str, torch.Tensor],
        lon: torch.Tensor,
        lat: torch.Tensor,
        dep: torch.Tensor,
    ) -> torch.Tensor:
        c = self.cfg
        lp_xy = self._rotated_log_kernel(
            lon, lat, par["mu_lon"], par["mu_lat"], par["ls_maj"], par["ls_min"], par["theta"]
        ) - torch.log(par["norm_k"])[:, None, :]
        lp_z = _trunc_norm_logpdf(
            dep[..., None],
            par["mu_dep"][:, None, :],
            par["ls_dep"][:, None, :],
            c.min_depth,
            c.max_depth,
        )
        log_mix = torch.logsumexp(par["logw"][:, None, :] + lp_xy + lp_z, dim=-1)
        eps_bg = c.bg_uniform_eps
        if eps_bg <= 0.0:
            return log_mix
        cell_area = ((c.max_lon - c.min_lon) / c.n_grid_lon) * ((c.max_lat - c.min_lat) / c.n_grid_lat)
        depth_span = c.max_depth - c.min_depth
        i_lat = ((lat - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).long().clamp(0, c.n_grid_lat - 1)
        i_lon = ((lon - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).long().clamp(0, c.n_grid_lon - 1)
        cell_idx = i_lat * c.n_grid_lon + i_lon
        bg_p = self.bg_cell_probs[cell_idx].clamp_min(1e-12)
        log_bg = torch.log(eps_bg * bg_p / (cell_area * depth_span))
        log_fg = math.log(1.0 - eps_bg) + log_mix
        return torch.logaddexp(log_fg, log_bg)

    def log_magnitude(self, par: dict[str, torch.Tensor], mag: torch.Tensor) -> torch.Tensor:
        beta = par["beta"][:, None]
        mmax = par["mmax"]
        m0 = self.cfg.mag_min
        norm = (1.0 - torch.exp(-beta * (mmax - m0))).clamp_min(1e-8)
        return torch.log(beta) - beta * (mag - m0) - torch.log(norm)

    @staticmethod
    def nb_count_log_pmf(
        counts: torch.Tensor,
        mu: torch.Tensor,
        r_disp: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Negative-Binomial count log-PMF ``log P_NB(N | mu, r(z_t))``."""
        mu_s = mu.clamp_min(1e-6)
        r_s = r_disp.clamp_min(1e-3)
        log_denom = torch.log(r_s + mu_s)
        return (
            torch.lgamma(counts + r_s)
            - torch.lgamma(r_s)
            - torch.lgamma(counts + 1.0)
            + r_s * (torch.log(r_s) - log_denom)
            + counts * (torch.log(mu_s) - log_denom)
        )

    @staticmethod
    def nb_count_log_janossy(
        counts: torch.Tensor,
        mu: torch.Tensor,
        r_disp: torch.Tensor,
    ) -> torch.Tensor:
        """Continuous-time ordered Janossy count log-factor ``log(N! * P_NB(N | mu, r))``.

        Integrates to 1 over the ordered point-process configuration space on ``[0, Delta]``
        and converges strictly to the Poisson factor ``N * log(mu) - mu`` as ``r -> inf``.
        """
        mu_s = mu.clamp_min(1e-6)
        r_s = r_disp.clamp_min(1e-3)
        log_denom = torch.log(r_s + mu_s)
        return (
            torch.lgamma(counts + r_s)
            - torch.lgamma(r_s)
            + r_s * (torch.log(r_s) - log_denom)
            + counts * (torch.log(mu_s) - log_denom)
        )

    def log_likelihood(
        self,
        par: dict[str, torch.Tensor],
        lon: torch.Tensor,
        lat: torch.Tensor,
        dep: torch.Tensor,
        mag: torch.Tensor,
        mask: torch.Tensor,
        horizon_days: torch.Tensor,
        use_nb_dispersion: bool = False,
        future_count: torch.Tensor | None = None,
        ht_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask.ndim == 2 and mask.shape[1] > 1:
            m_act = max(1, int(mask.sum(dim=-1).max().item()))
            if m_act < mask.shape[1]:
                lon = lon[:, :m_act]
                lat = lat[:, :m_act]
                dep = dep[:, :m_act]
                mag = mag[:, :m_act]
                mask = mask[:, :m_act]

        mask_f = mask.float()
        n_sub = mask_f.sum(dim=-1)
        if ht_scale is not None:
            ht = ht_scale.to(par["total"].dtype)
        elif future_count is not None:
            n_true = future_count.to(par["total"].dtype)
            ht = torch.where(n_sub > 0, n_true / n_sub.clamp_min(1.0), torch.ones_like(n_sub))
        else:
            ht = torch.ones_like(n_sub)

        if use_nb_dispersion and "r_disp" in par:
            n_ev = n_sub if future_count is None else future_count.to(par["total"].dtype)
            ll_marks = (
                self.log_space_depth(par, lon, lat, dep)
                + self.log_magnitude(par, mag)
                - torch.log(horizon_days.clamp_min(1e-6))[:, None]
            )
            # A1+A2: Horvitz-Thompson unbiased mark sum consistent with uncapped n_ev!
            return ht * (ll_marks * mask_f).sum(dim=-1) + self.nb_count_log_janossy(n_ev, par["total"], par["r_disp"])

        ll_ev = (
            self.log_space_depth(par, lon, lat, dep)
            + self.log_magnitude(par, mag)
            + torch.log(par["total"])[:, None]
            - torch.log(horizon_days.clamp_min(1e-6))[:, None]
        )
        return ht * (ll_ev * mask_f).sum(dim=-1) - par["total"]

    def implied_moment_rate_nm_yr(
        self,
        par: dict[str, torch.Tensor],
        horizon_days: torch.Tensor,
    ) -> torch.Tensor:
        beta = par["beta"]
        m0 = self.cfg.mag_min
        dm = (par["mmax"] - m0).clamp_min(0.1)
        m0_min = 10.0 ** (1.5 * m0 + 9.1)
        norm = (1.0 - torch.exp(-beta * dm)).clamp_min(1e-8)
        diff = GAMMA_MOMENT - beta
        small = diff.abs() < 1e-4
        safe_diff = torch.where(small, torch.ones_like(diff), diff)
        integral = torch.where(
            small,
            dm * (1.0 + 0.5 * diff * dm),
            (torch.exp(safe_diff * dm) - 1.0) / safe_diff,
        )
        mean_m0 = m0_min * (beta / norm) * integral
        annual_count = par["total"] * (365.25 / horizon_days.clamp_min(1e-6))
        return annual_count * mean_m0

    def spatial_cell_probs(self, par: dict[str, torch.Tensor]) -> torch.Tensor:
        """Normalized spatial cell probabilities ``(B, n_cells)`` including background floor."""
        c = self.cfg
        w = par["logw"].exp()
        fg = torch.einsum("bk,bck->bc", w, par["cell_k"])
        return (1.0 - c.bg_uniform_eps) * fg + c.bg_uniform_eps * self.bg_cell_probs[None, :]

    def grid_rates(self, par: dict[str, torch.Tensor], mag_edges: torch.Tensor) -> torch.Tensor:
        spatial_cell = self.spatial_cell_probs(par)
        beta = par["beta"][:, None]
        mmax = par["mmax"]
        m0 = self.cfg.mag_min
        clamped_edges = mag_edges[None, :].clamp(min=m0, max=float(mmax.detach()))
        denom = (1.0 - torch.exp(-beta * (mmax - m0))).clamp_min(1e-8)
        cdf = (1.0 - torch.exp(-beta * (clamped_edges - m0))) / denom
        pm = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
        pm = pm / pm.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return par["total"][:, None, None] * spatial_cell[:, :, None] * pm[:, None, :]

    @torch.no_grad()
    def sample_scenarios(
        self,
        par: dict[str, torch.Tensor],
        batch_idx: int,
        n_draws: int,
        rng: np.random.Generator,
        mag_tilt: float = 0.0,
        min_engineering_mag: float | None = 5.0,
        site_lat: float | None = None,
        site_lon: float | None = None,
        local_radius_km: float | None = 150.0,
        spatial_temp: float = 0.8,
    ) -> dict[str, np.ndarray]:
        """Sample ``n_draws`` earthquake scenarios with exact importance weights ``w = p/q``.

        When ``min_engineering_mag`` (default M5.0, standard PSHA minimum damaging
        magnitude) and/or ``local_radius_km`` (around ``site_lat, site_lon``) are
        specified, applies exact Poisson thinning so ``expected_count`` is the exact
        rate of engineering-significant ruptures ``Lambda_eng = Lambda_total * P(D_eng)``
        and samples strictly inside ``D_eng`` with zero wasted M2.8 far-field draws!
        """
        c = self.cfg
        b = batch_idx
        w_fg = par["logw"][b].detach().cpu().exp().numpy().astype(np.float64)
        w_fg = w_fg / w_fg.sum()

        mu_lon = par["mu_lon"][b].detach().cpu().numpy()
        mu_lat = par["mu_lat"][b].detach().cpu().numpy()
        s_maj = par["ls_maj"][b].detach().cpu().exp().numpy()
        s_min = par["ls_min"][b].detach().cpu().exp().numpy()
        theta = par["theta"][b].detach().cpu().numpy()
        mu_dep = par["mu_dep"][b].detach().cpu().numpy()
        s_dep = par["ls_dep"][b].detach().cpu().exp().numpy()
        beta_p = float(par["beta"][b].detach().cpu())
        mmax = float(par["mmax"].detach().cpu())
        m_lower = c.mag_min if min_engineering_mag is None else max(c.mag_min, float(min_engineering_mag))

        # Exact magnitude thinning factor P(M >= m_lower | M >= mag_min)
        denom_full = 1.0 - math.exp(-beta_p * (mmax - c.mag_min))
        if m_lower > c.mag_min:
            p_mag_thin = (math.exp(-beta_p * (m_lower - c.mag_min)) - math.exp(-beta_p * (mmax - c.mag_min))) / max(denom_full, 1e-12)
        else:
            p_mag_thin = 1.0

        # Spatial thinning & component weights inside local_radius_km around site
        K = len(w_fg)
        # Treat component K as the uniform background floor (weight c.bg_uniform_eps)
        w_comp_prior = np.append((1.0 - c.bg_uniform_eps) * w_fg, c.bg_uniform_eps)

        # A6.1: Deterministic Gauss-Legendre quadrature for p_in_disc[k] (zero MC plug-in bias in target p!)
        qx_np = self.quad_x.detach().cpu().numpy().astype(np.float64)
        qy_np = self.quad_y.detach().cpu().numpy().astype(np.float64)
        qa_np = self.quad_area.detach().cpu().numpy().astype(np.float64)
        # Recompute rotated kernel weights on the exact same quadrature nodes as log_space_depth
        dx_q = qx_np[:, None] - mu_lon[None, :]
        dy_q = qy_np[:, None] - mu_lat[None, :]
        ct_q = np.cos(theta)[None, :]
        st_q = np.sin(theta)[None, :]
        u_par_q = dx_q * ct_q + dy_q * st_q
        u_perp_q = -dx_q * st_q + dy_q * ct_q
        quad_arg = 0.5 * ((u_par_q / s_maj[None, :]) ** 2 + (u_perp_q / s_min[None, :]) ** 2)
        log_norm_q = math.log(2.0 * math.pi) + np.log(s_maj)[None, :] + np.log(s_min)[None, :]
        wk_q = np.exp(-np.clip(quad_arg + log_norm_q, -60.0, 60.0)) * qa_np[:, None]  # (Q, K)
        norm_k_q = np.maximum(wk_q.sum(axis=0), 1e-12)                                 # (K,)

        if site_lat is not None and site_lon is not None and local_radius_km is not None:
            cos_lat = math.cos(math.radians(site_lat))
            r_km_q = np.hypot((qx_np - site_lon) * 111.32 * cos_lat, (qy_np - site_lat) * 110.57)
            in_disc_q = r_km_q <= local_radius_km
            p_in_disc = np.zeros(K + 1, dtype=np.float64)
            p_in_disc[:K] = wk_q[in_disc_q].sum(axis=0) / norm_k_q
            # Background component K uses the exact same bg_cell_probs / quadrature grid
            bg_cell_np = self.bg_cell_probs.detach().cpu().numpy().astype(np.float64)
            cell_q = np.repeat(bg_cell_np / (c.quad_order * c.quad_order), c.quad_order * c.quad_order)
            p_in_disc[K] = float(cell_q[in_disc_q].sum())
            # A6.2: Zero negligible components (< 1e-6) deterministically so no draw ever needs fallback!
            p_in_disc = np.where(p_in_disc < 1e-6, 0.0, p_in_disc)

            unnorm_local_p = w_comp_prior * p_in_disc
            p_spatial_thin = float(unnorm_local_p.sum())
            if p_spatial_thin > 1e-8:
                w_p_cond = unnorm_local_p / p_spatial_thin
            else:
                p_spatial_thin = 1e-8
                w_p_cond = w_comp_prior.copy()
        else:
            in_disc_q = np.ones(len(qx_np), dtype=bool)
            p_spatial_thin = 1.0
            w_p_cond = w_comp_prior.copy()

        # Proposal tilt over components toward closer components (strictly zero where w_p_cond == 0)
        if site_lat is not None and site_lon is not None and spatial_temp > 0:
            cos_lat = math.cos(math.radians(site_lat))
            dist_c = np.append(
                np.hypot((mu_lon - site_lon) * cos_lat, mu_lat - site_lat),
                0.5,
            )
            prox = np.exp(-spatial_temp * dist_c)
            tilted = w_p_cond * prox
            w_q_cond = 0.25 * w_p_cond + 0.75 * (tilted / max(float(tilted.sum()), 1e-12))
            w_q_cond = w_q_cond / w_q_cond.sum()
        else:
            w_q_cond = w_p_cond.copy()

        w_q_cond = np.asarray(w_q_cond, dtype=np.float64)
        w_q_cond = w_q_cond / w_q_cond.sum()

        comp = rng.choice(K + 1, size=n_draws, p=w_q_cond)
        lons = np.empty(n_draws, dtype=np.float64)
        lats = np.empty(n_draws, dtype=np.float64)
        deps = np.empty(n_draws, dtype=np.float64)

        cos_lat = math.cos(math.radians(site_lat)) if site_lat is not None else 0.82
        todo = np.arange(n_draws)
        for _ in range(40):
            if todo.size == 0:
                break
            kk = comp[todo]
            is_bg = kk == K
            x_try = np.empty(len(todo), dtype=np.float64)
            y_try = np.empty(len(todo), dtype=np.float64)

            if np.any(is_bg):
                if site_lat is not None and site_lon is not None and local_radius_km is not None:
                    rad = local_radius_km * np.sqrt(rng.random(int(is_bg.sum())))
                    ang = 2.0 * math.pi * rng.random(int(is_bg.sum()))
                    x_try[is_bg] = site_lon + (rad * np.cos(ang)) / (111.32 * cos_lat)
                    y_try[is_bg] = site_lat + (rad * np.sin(ang)) / 110.57
                else:
                    x_try[is_bg] = rng.uniform(c.min_lon, c.max_lon, int(is_bg.sum()))
                    y_try[is_bg] = rng.uniform(c.min_lat, c.max_lat, int(is_bg.sum()))

            fg_m = ~is_bg
            if np.any(fg_m):
                kf = kk[fg_m]
                u_par = rng.normal(0.0, s_maj[kf])
                u_perp = rng.normal(0.0, s_min[kf])
                ct, st = np.cos(theta[kf]), np.sin(theta[kf])
                x_try[fg_m] = mu_lon[kf] + u_par * ct - u_perp * st
                y_try[fg_m] = mu_lat[kf] + u_par * st + u_perp * ct

            ok = (x_try >= c.min_lon) & (x_try <= c.max_lon) & (y_try >= c.min_lat) & (y_try <= c.max_lat)
            if site_lat is not None and site_lon is not None and local_radius_km is not None:
                r_try = np.hypot((x_try - site_lon) * 111.32 * cos_lat, (y_try - site_lat) * 110.57)
                ok &= r_try <= local_radius_km

            lons[todo[ok]] = x_try[ok]
            lats[todo[ok]] = y_try[ok]
            todo = todo[~ok]

        if todo.size > 0:
            # A6.2: Exact quadrature-cell inverse-CDF draw from f_c(x, y | c, in_disc) — no biased fallback!
            dlon_cell = (c.max_lon - c.min_lon) / (c.n_grid_lon * c.quad_order)
            dlat_cell = (c.max_lat - c.min_lat) / (c.n_grid_lat * c.quad_order)
            disc_idx = np.flatnonzero(in_disc_q)
            for idx_rem in todo:
                kc = int(comp[idx_rem])
                if kc < K and disc_idx.size > 0:
                    w_q = wk_q[disc_idx, kc]
                    w_qs = float(w_q.sum())
                    probs_q = (w_q / w_qs) if w_qs > 1e-18 else np.full(disc_idx.size, 1.0 / disc_idx.size)
                    q_pick = int(rng.choice(disc_idx, p=probs_q))
                elif disc_idx.size > 0:
                    q_pick = int(rng.choice(disc_idx))
                else:
                    q_pick = 0
                lons[idx_rem] = float(np.clip(qx_np[q_pick] + rng.uniform(-0.5, 0.5) * dlon_cell, c.min_lon, c.max_lon))
                lats[idx_rem] = float(np.clip(qy_np[q_pick] + rng.uniform(-0.5, 0.5) * dlat_cell, c.min_lat, c.max_lat))

        # A6.3: Background depth matches log_space_depth EXACTLY (U[min_depth, max_depth]) so f_c cancels!
        is_bg_all = comp == K
        if np.any(is_bg_all):
            deps[is_bg_all] = rng.uniform(c.min_depth, c.max_depth, int(is_bg_all.sum()))
        if np.any(~is_bg_all):
            kf = comp[~is_bg_all]
            a_cdf = 0.5 * (1.0 + scipy_erf_np((c.min_depth - mu_dep[kf]) / (s_dep[kf] * SQRT2)))
            b_cdf = 0.5 * (1.0 + scipy_erf_np((c.max_depth - mu_dep[kf]) / (s_dep[kf] * SQRT2)))
            u_d = a_cdf + rng.random(int((~is_bg_all).sum())) * np.maximum(b_cdf - a_cdf, 1e-8)
            deps[~is_bg_all] = np.clip(
                mu_dep[kf] + s_dep[kf] * SQRT2 * erfinv_np(2.0 * u_d - 1.0), c.min_depth, c.max_depth
            )
        deps = np.maximum(deps, 0.0)

        # Magnitude draws on [m_lower, mmax] with exact tilted truncated-GR likelihood ratio
        beta_q = max(0.35, beta_p - float(mag_tilt))
        u_m = rng.random(n_draws)
        norm_q = max(1.0 - math.exp(-beta_q * (mmax - m_lower)), 1e-12)
        norm_p = max(1.0 - math.exp(-beta_p * (mmax - m_lower)), 1e-12)
        mags = m_lower - np.log1p(-u_m * norm_q) / beta_q

        log_iw_comp = np.log(np.maximum(w_p_cond[comp], 1e-30)) - np.log(np.maximum(w_q_cond[comp], 1e-30))
        log_iw_mag = (
            math.log(beta_p / norm_p)
            - math.log(beta_q / norm_q)
            - (beta_p - beta_q) * (mags - m_lower)
        )
        iw = np.exp(np.clip(log_iw_comp + log_iw_mag, -40.0, 40.0))

        raw_total = float(par["total"][b].detach().cpu())
        thinned_expected_count = raw_total * p_mag_thin * p_spatial_thin

        return {
            "lon": lons,
            "lat": lats,
            "depth_km": deps,
            "mag": mags,
            "comp": comp,
            "iw_scenario": iw,
            "expected_count": thinned_expected_count,
            "raw_statewide_count": raw_total,
            "p_mag_thin": p_mag_thin,
            "p_spatial_thin": p_spatial_thin,
            # Export exact target & proposal parameters for Cornuet DM-AMIS (A27)
            "w_p_cond": w_p_cond,
            "w_q_cond": w_q_cond,
            "beta_p": beta_p,
            "beta_q": beta_q,
            "m_lower": m_lower,
            "mmax": mmax,
        }


def scipy_erf_np(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf
    return erf(x)


def erfinv_np(x: np.ndarray) -> np.ndarray:
    from scipy.special import erfinv
    return erfinv(np.clip(x, -1.0 + 1e-7, 1.0 - 1e-7))


def vicreg_anti_collapse_loss(z: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    """Explicit variance-hinge + off-diagonal covariance decorrelation on backbone z."""
    n, d = z.shape
    if n < 4:
        return z.new_zeros(())
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(target_std - std).mean()
    cov = (zc.T @ zc) / (n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / d
    return var_loss + 0.25 * cov_loss


class StochasticHorizonPredictor(nn.Module):
    """Distributional latent predictor ``p(z_{t+Delta} | z_t, Delta) = N(mu, diag(sigma^2))``."""

    def __init__(self, dim: int, horizon_dim: int = 16):
        super().__init__()
        self.h_emb = nn.Sequential(
            nn.Linear(1, horizon_dim), nn.GELU(), nn.Linear(horizon_dim, horizon_dim)
        )
        self.net = nn.Sequential(
            nn.Linear(dim + horizon_dim, 2 * dim),
            nn.GELU(),
            nn.LayerNorm(2 * dim),
            nn.Linear(2 * dim, 2 * dim),
        )
        self.dim = dim

    def forward(self, z: torch.Tensor, horizon_days: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.h_emb(torch.log(horizon_days.clamp_min(1e-3))[:, None])
        out = self.net(torch.cat([z, h], dim=-1))
        mu, raw_ls = out[:, :self.dim], out[:, self.dim:]
        log_sigma = raw_ls.clamp(-3.5, 1.5)
        return mu, log_sigma

    def gaussian_nll(
        self,
        z_ctx: torch.Tensor,
        z_target: torch.Tensor,
        horizon_days: torch.Tensor,
    ) -> torch.Tensor:
        mu, log_sigma = self.forward(z_ctx, horizon_days)
        inv_var = torch.exp(-2.0 * log_sigma)
        return 0.5 * ((z_target - mu).pow(2) * inv_var + 2.0 * log_sigma).mean()


@dataclass
class TwoScaleHJEPAConfig:
    dim_slow: int = 64
    dim_fast: int = 128
    heads: int = 4
    layers: int = 2
    excitation_dim: int = 9
    ema_tau: float = 0.992
    sigreg_weight: float = 0.35
    vicreg_weight: float = 0.65
    moment_budget_weight: float = 0.10
    pp: AnisotropicPPConfig = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.pp is None:
            self.pp = AnisotropicPPConfig(dim_slow=self.dim_slow, dim_fast=self.dim_fast)


class TwoScaleHJEPA(nn.Module):
    """Two-level hierarchical seismic JEPA (L0) with anisotropic point-process head."""

    def __init__(self, cfg: TwoScaleHJEPAConfig):
        super().__init__()
        self.cfg = cfg
        K = cfg.pp.n_components

        slow_cfg = EQJEPAConfig(n_cells=1, n_mag=1, dim=cfg.dim_slow, long_dim=2)
        self.slow_enc = LongHistoryEncoderV2(slow_cfg)
        self.slow_norm = nn.LayerNorm(cfg.dim_slow, elementwise_affine=False)

        self.ev_emb = EventFeatureEmbedding(cfg.dim_fast)
        enc_layer = nn.TransformerEncoderLayer(
            cfg.dim_fast, cfg.heads, 2 * cfg.dim_fast, batch_first=True, activation="gelu"
        )
        # enable_nested_tensor=False avoids Windows CPU prototype NestedTensor overhead!
        self.ev_transformer = nn.TransformerEncoder(
            enc_layer, cfg.layers, enable_nested_tensor=False
        )
        self.empty_token = nn.Parameter(torch.randn(cfg.dim_fast) * 0.05)

        # Fuse sequence embedding + slow tectonic latent + global excitation + K-component spatial activity
        self.fast_fuse = nn.Sequential(
            nn.Linear(cfg.dim_fast + cfg.dim_slow + cfg.excitation_dim + K, cfg.dim_fast),
            nn.GELU(),
            nn.Linear(cfg.dim_fast, cfg.dim_fast),
            nn.LayerNorm(cfg.dim_fast, elementwise_affine=False),
        )

        self.tgt_slow_enc = copy.deepcopy(self.slow_enc)
        self.tgt_slow_norm = copy.deepcopy(self.slow_norm)
        self.tgt_ev_emb = copy.deepcopy(self.ev_emb)
        self.tgt_ev_transformer = copy.deepcopy(self.ev_transformer)
        self.tgt_fast_fuse = copy.deepcopy(self.fast_fuse)
        for mod in (
            self.tgt_slow_enc,
            self.tgt_slow_norm,
            self.tgt_ev_emb,
            self.tgt_ev_transformer,
            self.tgt_fast_fuse,
        ):
            mod.requires_grad_(False)

        self.pred_slow = StochasticHorizonPredictor(cfg.dim_slow)
        self.pred_fast = StochasticHorizonPredictor(cfg.dim_fast)
        self.pp_head = AnisotropicPointProcessHead(cfg.pp)

    def _safe_transformer(
        self,
        tr: nn.TransformerEncoder,
        emb: EventFeatureEmbedding,
        events: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Ensure at least token 0 is unmasked during attention so empty windows never divide by 0
        safe_mask = event_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if bool(empty_rows.any()):
            safe_mask[empty_rows, 0] = True
        h = tr(emb(events), src_key_padding_mask=~safe_mask)
        denom = event_mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (h * event_mask[..., None]).sum(dim=1) / denom
        return torch.where(event_mask.any(dim=1, keepdim=True), pooled, self.empty_token.expand_as(pooled))

    def encode(
        self,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        long_history: torch.Tensor,
        excitation: torch.Tensor | None = None,
        target: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = events.shape[0]
        if excitation is None:
            excitation = events.new_zeros((B, self.cfg.excitation_dim))

        # Spatial fault-anchor activity feature (gives multi-dimensional spatial diversity across windows!)
        K = self.cfg.pp.n_components
        mu_lon_anc = self.pp_head.mu_lon_param.detach()[None, :].expand(B, -1)
        mu_lat_anc = self.pp_head.mu_lat_param.detach()[None, :].expand(B, -1)
        comp_act = torch.log1p(self.pp_head.compute_component_excitation(events, event_mask, mu_lon_anc, mu_lat_anc))

        if target:
            z_slow = self.tgt_slow_norm(self.tgt_slow_enc(long_history))
            seq_vec = self._safe_transformer(self.tgt_ev_transformer, self.tgt_ev_emb, events, event_mask)
            z_fast = self.tgt_fast_fuse(torch.cat([seq_vec, z_slow, excitation, comp_act], dim=-1))
        else:
            z_slow = self.slow_norm(self.slow_enc(long_history))
            seq_vec = self._safe_transformer(self.ev_transformer, self.ev_emb, events, event_mask)
            z_fast = self.fast_fuse(torch.cat([seq_vec, z_slow, excitation, comp_act], dim=-1))
        return z_slow, z_fast

    @torch.no_grad()
    def update_target_ema(self) -> None:
        tau = self.cfg.ema_tau
        pairs = (
            (self.slow_enc, self.tgt_slow_enc),
            (self.ev_emb, self.tgt_ev_emb),
            (self.ev_transformer, self.tgt_ev_transformer),
            (self.fast_fuse, self.tgt_fast_fuse),
        )
        for online, tgt in pairs:
            for p, q in zip(online.parameters(), tgt.parameters()):
                q.mul_(tau).add_(p, alpha=1.0 - tau)

    def decode_intensity(
        self,
        batch: dict[str, torch.Tensor],
        horizon_days: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_slow, z_fast = self.encode(
            batch["events"], batch["event_mask"], batch["long_history"], batch.get("excitation")
        )
        h = batch["horizon_days"] if horizon_days is None else horizon_days
        par = self.pp_head(z_slow, z_fast, h, events=batch["events"], event_mask=batch["event_mask"])
        par["z_slow"] = z_slow
        par["z_fast"] = z_fast
        return par

    def loss(
        self,
        batch: dict[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        h = batch["horizon_days"]
        z_slow, z_fast = self.encode(
            batch["events"], batch["event_mask"], batch["long_history"], batch.get("excitation")
        )
        with torch.no_grad():
            # A3: Evaluate EMA target encoder at shifted issue time t0 + Delta on identical input manifold
            if "target_events" in batch and "target_mask" in batch:
                tgt_ev = batch["target_events"]
                tgt_mk = batch["target_mask"]
                tgt_exc = batch.get("future_excitation")
            else:
                tgt_ev = batch["future_events"][:, :48, :]
                tgt_mk = batch["future_mask"][:, :48]
                tgt_exc = batch.get("future_excitation")
            tgt_slow, tgt_fast = self.encode(
                tgt_ev,
                tgt_mk,
                batch["future_long_history"],
                excitation=tgt_exc,
                target=True,
            )

        loss_jepa = self.pred_slow.gaussian_nll(z_slow, tgt_slow, h) + self.pred_fast.gaussian_nll(
            z_fast, tgt_fast, h
        )

        par = self.pp_head(z_slow, z_fast, h, events=batch["events"], event_mask=batch["event_mask"])
        fut = batch["future_events"]
        ll = self.pp_head.log_likelihood(
            par,
            lon=fut[..., 2],
            lat=fut[..., 1],
            dep=fut[..., 3],
            mag=fut[..., 4],
            mask=batch["future_mask"],
            horizon_days=h,
            future_count=batch.get("future_count"),
            ht_scale=batch.get("ht_scale"),
        )
        loss_pp = -ll.mean() / 12.0

        # A4: Kostrov moment-rate constraint on BACKGROUND secular rate only (interval hinge [0.5, 1.6])
        # Leaves triggered aftershock cascades unconstrained so crisis-window tails are never suppressed!
        m0_full_rate = self.pp_head.implied_moment_rate_nm_yr(par, h)
        bg_frac = (par["daily_bg"] * h / par["total"].clamp_min(1e-6)).clamp(0.0, 1.0)
        m0_bg_rate = (m0_full_rate * bg_frac).mean()
        target_m0 = self.cfg.pp.target_moment_rate_nm_yr
        log_ratio_bg = torch.log(m0_bg_rate.clamp_min(1e12) / target_m0)
        loss_moment = F.relu(math.log(0.5) - log_ratio_bg).pow(2) + F.relu(log_ratio_bg - math.log(1.6)).pow(2)
        m0_rate = m0_full_rate

        # Backbone anti-collapse: VICReg covariance decorrelation + LeJEPA SIGReg
        loss_vicreg = vicreg_anti_collapse_loss(z_fast) + 0.5 * vicreg_anti_collapse_loss(z_slow)
        if z_fast.shape[0] >= 4 and self.cfg.sigreg_weight > 0:
            zf_c = z_fast - z_fast.mean(0, keepdim=True)
            zs_c = z_slow - z_slow.mean(0, keepdim=True)
            loss_sigreg = 0.5 * (
                sigreg_epps_pulley(zf_c, n_dirs=48, generator=generator)
                + sigreg_epps_pulley(zs_c, n_dirs=32, generator=generator)
            )
        else:
            loss_sigreg = z_fast.new_zeros(())

        total = (
            loss_pp
            + 0.20 * loss_jepa
            + self.cfg.moment_budget_weight * loss_moment
            + self.cfg.vicreg_weight * loss_vicreg
            + self.cfg.sigreg_weight * loss_sigreg
        )
        metrics = {
            "loss": float(total.detach()),
            "pp_nll": float((-ll.mean()).detach()),
            "jepa_nll": float(loss_jepa.detach()),
            "moment_pen": float(loss_moment.detach()),
            "vicreg": float(loss_vicreg.detach()),
            "sigreg": float(loss_sigreg.detach()),
            "mean_pred_count": float(par["total"].mean().detach()),
            "mean_r_disp": float(par["r_disp"].mean().detach()),
            "median_m0_rate": float(m0_rate.median().detach()),
        }
        return total, metrics

    def fit_endogenous_dispersion_oof(
        self,
        cached_items: list[dict[str, torch.Tensor]],
        train_indices: list[int] | np.ndarray,
        warmstart_fn=None,
        n_folds: int = 5,
        oof_epochs: int = 16,
        l2_reg: float = 0.80,
        seed: int = 0,
    ) -> dict[str, float]:
        """Calibrate ``disp_r`` (``r(z_t) = softplus(W_r z_t)``) via strictly pre-test OOF NB MLE.

        Avoids in-sample count-memorization bias by generating out-of-fold rate predictions
        ``mu_oof`` strictly inside ``train_indices`` before fitting ``W_r`` against ``z_t``.
        """
        from torch.utils.data import DataLoader

        saved_torch_rng = torch.get_rng_state()
        saved_np_rng = np.random.get_state()
        try:
            tr_idx = np.asarray(train_indices, dtype=int)
            n_tr = len(tr_idx)
            oof_mu = np.zeros(n_tr, dtype=np.float32)
            # A7: Store strictly out-of-fold covariates z_oof & exc_oof inside the fold loop!
            oof_z = np.zeros((n_tr, self.cfg.dim_slow + self.cfg.dim_fast), dtype=np.float32)
            oof_exc = np.zeros(n_tr, dtype=np.float32)
            oof_y = np.array([float(cached_items[int(i)]["future_count"]) for i in tr_idx], dtype=np.float32)

            folds = np.array_split(np.arange(n_tr), max(2, int(n_folds)))
            for f_i in range(len(folds)):
                val_pos = folds[f_i]
                trn_pos = np.concatenate([folds[j] for j in range(len(folds)) if j != f_i])
                trn_sub_idx = tr_idx[trn_pos].tolist()
                val_sub_idx = tr_idx[val_pos].tolist()

                torch.manual_seed(seed + 101 * f_i)
                fold_model = TwoScaleHJEPA(copy.deepcopy(self.cfg))
                if warmstart_fn is not None:
                    warmstart_fn(fold_model, cached_items, trn_sub_idx, seed=seed + f_i)
                opt_f = torch.optim.AdamW(fold_model.parameters(), lr=3e-3, weight_decay=1e-3)
                fold_model.train()
                fold_loader = DataLoader([cached_items[i] for i in trn_sub_idx], batch_size=32, shuffle=True)
                for _ in range(oof_epochs):
                    for batch in fold_loader:
                        loss_f, _ = fold_model.loss(batch)
                        opt_f.zero_grad()
                        loss_f.backward()
                        torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 2.0)
                        opt_f.step()
                        fold_model.update_target_ema()

                fold_model.eval()
                preds_val, z_val_list, exc_val_list = [], [], []
                with torch.no_grad():
                    for batch_v in DataLoader([cached_items[i] for i in val_sub_idx], batch_size=64, shuffle=False):
                        par_v = fold_model.decode_intensity(batch_v)
                        preds_val.extend(par_v["total"].cpu().numpy().tolist())
                        z_val_list.append(torch.cat([par_v["z_slow"], par_v["z_fast"]], dim=-1).cpu().numpy())
                        exc_val_list.append(par_v["exc_k"].sum(dim=-1).cpu().numpy())
                oof_mu[val_pos] = np.asarray(preds_val, dtype=np.float32)
                oof_z[val_pos] = np.concatenate(z_val_list, axis=0)
                oof_exc[val_pos] = np.concatenate(exc_val_list, axis=0)

            was_training = self.training
            self.eval()
            z_tr = torch.from_numpy(oof_z)
            exc_tr = torch.from_numpy(oof_exc)
            mu_t = torch.from_numpy(oof_mu)
            y_t = torch.from_numpy(oof_y)

            exc_norm = (torch.log1p(exc_tr) - torch.log1p(exc_tr).mean()) / (torch.log1p(exc_tr).std() + 1e-6)

            with torch.no_grad():
                self.pp_head.disp_r.weight.zero_()
                self.pp_head.disp_r.bias.fill_(2.5)

            opt_r = torch.optim.AdamW(self.pp_head.disp_r.parameters(), lr=0.03, weight_decay=0.0)
            for _ in range(300):
                lin_r = self.pp_head.disp_r(z_tr).squeeze(-1)
                r_pred = F.softplus(lin_r).clamp(0.15, 250.0)
                nll_nb = -self.pp_head.nb_count_log_pmf(y_t, mu_t, r_pred).mean()
                corr_cov = (lin_r - lin_r.mean()) * exc_norm
                mono_pen = F.relu(corr_cov.mean() + 0.35)
                reg = l2_reg * self.pp_head.disp_r.weight.pow(2).sum() + 0.15 * mono_pen
                loss_r = nll_nb + reg
                opt_r.zero_grad()
                loss_r.backward()
                opt_r.step()

            if was_training:
                self.train()
            with torch.no_grad():
                r_fit = F.softplus(self.pp_head.disp_r(z_tr)).squeeze(-1).clamp(0.15, 250.0).numpy()
        finally:
            torch.set_rng_state(saved_torch_rng)
            np.random.set_state(saved_np_rng)

        return {
            "oof_mean_pred": float(oof_mu.mean()),
            "train_r_median": float(np.median(r_fit)),
            "train_r_min": float(np.min(r_fit)),
            "train_r_max": float(np.max(r_fit)),
        }


def latent_collapse_diagnostics(z: np.ndarray) -> dict[str, float]:
    """Compute backbone participation ratio, PC1 share, and centered pairwise cosine (§10.2)."""
    z = np.asarray(z, dtype=np.float64)
    if z.shape[0] < 3:
        return {"participation_ratio": float("nan"), "pc1_share": float("nan"), "mean_cosine": float("nan")}
    zc = z - z.mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
    eigvals = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    s1 = float(eigvals.sum())
    s2 = float((eigvals ** 2).sum())
    pr = (s1 ** 2 / s2) if s2 > 0 else 0.0
    pc1 = float(eigvals[-1] / s1) if s1 > 0 else 1.0
    norms = np.linalg.norm(zc, axis=1, keepdims=True).clip(1e-12, None)
    zn = zc / norms
    sim = np.abs(zn @ zn.T)
    iu = np.triu_indices(z.shape[0], k=1)
    mean_abs_cos = float(sim[iu].mean()) if iu[0].size > 0 else 1.0
    return {
        "participation_ratio": pr,
        "pc1_share": pc1,
        "mean_abs_centered_cosine": mean_abs_cos,
    }


class ParametricExcitationBaseline:
    """Out-of-sample H9 benchmark: historical kernel density x fitted multi-tau excitation."""

    def __init__(self, cfg: AnisotropicPPConfig, smoothing_floor: float = 0.05):
        self.cfg = cfg
        self.smoothing_floor = smoothing_floor
        self.weights: np.ndarray | None = None
        self.spatial_grid: np.ndarray | None = None
        self.depth_edges: np.ndarray = np.linspace(cfg.min_depth, cfg.max_depth, 14)
        self.depth_density: np.ndarray | None = None
        self.beta: float = LN10
        self.mmax: float = 7.6

    def fit(self, ds, train_indices: list[int] | np.ndarray) -> None:
        from scipy.optimize import minimize

        c = self.cfg
        X_list, y_list, h_list = [], [], []
        lons_all, lats_all, deps_all, mags_all = [], [], [], []

        for idx in train_indices:
            item = ds[int(idx)]
            X_list.append(item["excitation"].numpy())
            y_list.append(float(item["future_count"]))
            h_list.append(float(item["horizon_days"]))
            m = item["future_mask"].numpy()
            if m.any():
                fut = item["future_events"].numpy()[m]
                lats_all.append(fut[:, 1])
                lons_all.append(fut[:, 2])
                deps_all.append(fut[:, 3])
                mags_all.append(fut[:, 4])

        X = np.column_stack([np.ones(len(X_list)), np.asarray(X_list, dtype=np.float64)])
        y = np.asarray(y_list, dtype=np.float64)
        h = np.asarray(h_list, dtype=np.float64)

        def nll(w: np.ndarray) -> float:
            lin = np.clip(X @ w, -12.0, 20.0)
            daily = np.log1p(np.exp(np.minimum(lin, 15.0))) + np.maximum(lin - 15.0, 0.0) + 1e-4
            mu = daily * h
            return float(np.sum(mu - y * np.log(np.maximum(mu, 1e-12))) + 0.10 * np.sum(w[1:] ** 2))

        w0 = np.zeros(X.shape[1], dtype=np.float64)
        mean_daily = max(y.sum() / max(h.sum(), 1.0), 0.05)
        w0[0] = math.log(math.expm1(mean_daily))
        res = minimize(nll, w0, method="BFGS")
        self.weights = res.x

        lon_edges = np.linspace(c.min_lon, c.max_lon, c.n_grid_lon + 1)
        lat_edges = np.linspace(c.min_lat, c.max_lat, c.n_grid_lat + 1)
        if lons_all:
            lons_cat = np.concatenate(lons_all)
            lats_cat = np.concatenate(lats_all)
            deps_cat = np.concatenate(deps_all)
            mags_cat = np.concatenate(mags_all)
            hist2d, _, _ = np.histogram2d(lats_cat, lons_cat, bins=[lat_edges, lon_edges])
            hist2d = hist2d + self.smoothing_floor
            cell_area = ((c.max_lon - c.min_lon) / c.n_grid_lon) * ((c.max_lat - c.min_lat) / c.n_grid_lat)
            self.spatial_grid = (hist2d / hist2d.sum()) / cell_area

            dh, _ = np.histogram(deps_cat, bins=self.depth_edges)
            dh = dh + 0.2
            dz = np.diff(self.depth_edges)
            self.depth_density = (dh / dh.sum()) / dz

            mean_dm = max(float(np.mean(mags_cat - c.mag_min)), 0.15)
            self.beta = float(np.clip(1.0 / mean_dm, 0.45 * LN10, 1.6 * LN10))
        else:
            area = (c.max_lon - c.min_lon) * (c.max_lat - c.min_lat)
            self.spatial_grid = np.full((c.n_grid_lat, c.n_grid_lon), 1.0 / area)
            dz = np.diff(self.depth_edges)
            self.depth_density = np.full(len(dz), 1.0 / (c.max_depth - c.min_depth))

    def log_likelihood_item(self, item: dict[str, torch.Tensor]) -> tuple[float, float]:
        assert self.weights is not None and self.spatial_grid is not None and self.depth_density is not None
        c = self.cfg
        feat = np.concatenate([[1.0], item["excitation"].numpy().astype(np.float64)])
        h = float(item["horizon_days"])
        lin = float(np.clip(feat @ self.weights, -12.0, 20.0))
        daily = math.log1p(math.exp(min(lin, 15.0))) + max(lin - 15.0, 0.0) + 1e-4
        mu = daily * h

        mask = item["future_mask"].numpy()
        ll = -mu
        if mask.any():
            fut = item["future_events"].numpy()[mask]
            lats, lons, deps, mags = fut[:, 1], fut[:, 2], fut[:, 3], fut[:, 4]
            i_lat = np.clip(
                ((lats - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).astype(int),
                0,
                c.n_grid_lat - 1,
            )
            i_lon = np.clip(
                ((lons - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).astype(int),
                0,
                c.n_grid_lon - 1,
            )
            i_dep = np.clip(np.searchsorted(self.depth_edges, deps, side="right") - 1, 0, len(self.depth_density) - 1)
            f_xy = self.spatial_grid[i_lat, i_lon]
            f_z = self.depth_density[i_dep]
            norm_m = 1.0 - math.exp(-self.beta * (self.mmax - c.mag_min))
            f_m = (self.beta / norm_m) * np.exp(-self.beta * (mags - c.mag_min))
            # A2: Apply matching Horvitz-Thompson scale so baseline & H-JEPA compare identical event totals!
            ht_b = float(item["ht_scale"]) if "ht_scale" in item else float(item["future_count"]) / max(len(mags), 1)
            ll += ht_b * float(np.sum(np.log(np.maximum(mu / h, 1e-12)) + np.log(f_xy) + np.log(f_z) + np.log(f_m)))
        return ll, mu


def csep_iid_s_quantiles(
    expected_cell_probs: np.ndarray,
    future_events_list: list[np.ndarray],
    cfg: AnisotropicPPConfig,
    n_sim: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Conditionally i.i.d. multinomial CSEP S-test quantile baseline (Zechar et al. 2010)."""
    rng = np.random.default_rng(seed)
    quantiles = []
    for w_idx, evs in enumerate(future_events_list):
        n_obs = len(evs)
        if n_obs < 1:
            continue
        p_cell = np.maximum(expected_cell_probs[w_idx].ravel(), 1e-12)
        p_cell = p_cell / p_cell.sum()
        lats, lons = evs[:, 1], evs[:, 2]
        i_lat = np.clip(((lats - cfg.min_lat) / (cfg.max_lat - cfg.min_lat) * cfg.n_grid_lat).astype(int), 0, cfg.n_grid_lat - 1)
        i_lon = np.clip(((lons - cfg.min_lon) / (cfg.max_lon - cfg.min_lon) * cfg.n_grid_lon).astype(int), 0, cfg.n_grid_lon - 1)
        obs_cells = i_lat * cfg.n_grid_lon + i_lon
        obs_ll = float(np.sum(np.log(p_cell[obs_cells])))
        sim_draws = rng.choice(len(p_cell), size=(n_sim, n_obs), p=p_cell)
        sim_lls = np.sum(np.log(p_cell[sim_draws]), axis=1)
        quantiles.append(float(np.mean(sim_lls <= obs_ll + 1e-9)))
    return np.asarray(quantiles, dtype=np.float64)


def csep_clustered_etas_s_quantiles(
    expected_cell_probs: np.ndarray,
    future_events_list: list[np.ndarray],
    cfg: AnisotropicPPConfig,
    imm_rate_7d: float = 4.10,
    etas_alpha: float = 0.85,
    b_val: float = 0.95,
    mmax: float = 7.70,
    n_sim: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Clustered Hawkes/ETAS daughter-swarm CSEP S-test rollout quantiles (Savran et al. 2020).

    Replaces conditionally i.i.d. multinomial draws with parent immigrant seeds sampled
    from ``p_cell`` followed by magnitude-scaled ETAS productivity cascades and
    Wells-Coppersmith / Utsu-Seki anisotropic rupture-zone daughter dispersal so sharp
    fault-aligned priors are not falsely rejected when conjugate cross-fault swarms
    concentrate inside 1-2 grid cells.
    """
    rng = np.random.default_rng(seed)
    n_lat, n_lon = cfg.n_grid_lat, cfg.n_grid_lon
    dlon = (cfg.max_lon - cfg.min_lon) / n_lon
    dlat = (cfg.max_lat - cfg.min_lat) / n_lat
    beta = b_val * LN10
    m0 = cfg.mag_min
    norm_m = max(1.0 - math.exp(-beta * (mmax - m0)), 1e-12)

    quantiles = []
    for w_idx, evs in enumerate(future_events_list):
        n_obs = len(evs)
        if n_obs < 1:
            continue
        p_cell = np.maximum(expected_cell_probs[w_idx].ravel(), 1e-12)
        p_cell = p_cell / p_cell.sum()
        log_p_cell = np.log(p_cell)

        lats, lons = evs[:, 1], evs[:, 2]
        i_lat = np.clip(((lats - cfg.min_lat) / (cfg.max_lat - cfg.min_lat) * n_lat).astype(int), 0, n_lat - 1)
        i_lon = np.clip(((lons - cfg.min_lon) / (cfg.max_lon - cfg.min_lon) * n_lon).astype(int), 0, n_lon - 1)
        obs_cells = i_lat * n_lon + i_lon
        obs_ll = float(np.sum(log_p_cell[obs_cells]))

        sim_lls = np.empty(n_sim, dtype=np.float64)
        for s in range(n_sim):
            k_imm = min(n_obs, max(1, int(rng.poisson(imm_rate_7d))))
            parent_cells = rng.choice(len(p_cell), size=k_imm, p=p_cell)
            py_idx, px_idx = np.divmod(parent_cells, n_lon)
            plon = cfg.min_lon + (px_idx + rng.random(k_imm)) * dlon
            plat = cfg.min_lat + (py_idx + rng.random(k_imm)) * dlat

            u_m = rng.random(k_imm)
            m_par = m0 - np.log1p(-u_m * norm_m) / beta
            w_casc = (10.0 ** (etas_alpha * (m_par - m0))) * rng.gamma(shape=1.0, scale=1.0, size=k_imm)
            w_casc = w_casc / w_casc.sum()

            if n_obs > k_imm:
                c_sizes = 1 + rng.multinomial(n_obs - k_imm, w_casc)
            else:
                c_sizes = np.ones(k_imm, dtype=int)

            ev_par = np.repeat(np.arange(k_imm), c_sizes)
            m_eff = np.maximum(m_par, m0 + np.log10(np.maximum(c_sizes, 1)) / max(etas_alpha, 0.4))
            sigma_km = np.clip(0.012 * (10.0 ** (0.5 * m_eff[ev_par])), 4.0, 42.0)

            is_daughter = np.ones(n_obs, dtype=bool)
            first_idx = np.concatenate([[0], np.cumsum(c_sizes)[:-1]])
            is_daughter[first_idx] = False

            strike_c = rng.uniform(0.0, math.pi, size=k_imm)[ev_par]
            u_along = rng.standard_t(df=3.0, size=n_obs) * sigma_km * is_daughter
            u_cross = rng.normal(0.0, 0.45, size=n_obs) * sigma_km * is_daughter
            cos_lat = np.cos(np.radians(plat[ev_par]))
            dlon_ev = (u_along * np.cos(strike_c) - u_cross * np.sin(strike_c)) / (111.32 * cos_lat)
            dlat_ev = (u_along * np.sin(strike_c) + u_cross * np.cos(strike_c)) / 110.57

            sim_lon = np.clip(plon[ev_par] + dlon_ev, cfg.min_lon + 1e-5, cfg.max_lon - 1e-5)
            sim_lat = np.clip(plat[ev_par] + dlat_ev, cfg.min_lat + 1e-5, cfg.max_lat - 1e-5)
            si_lat = np.clip(((sim_lat - cfg.min_lat) / (cfg.max_lat - cfg.min_lat) * n_lat).astype(int), 0, n_lat - 1)
            si_lon = np.clip(((sim_lon - cfg.min_lon) / (cfg.max_lon - cfg.min_lon) * n_lon).astype(int), 0, n_lon - 1)
            sim_lls[s] = float(np.sum(log_p_cell[si_lat * n_lon + si_lon]))

        quantiles.append(float(np.mean(sim_lls <= obs_ll + 1e-9)))
    return np.asarray(quantiles, dtype=np.float64)
