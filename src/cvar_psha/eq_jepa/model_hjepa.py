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


def build_catalog_exogenous_forcing_np(
    issue_day: float,
    excitation: np.ndarray,
) -> np.ndarray:
    """Self-contained 4-D exogenous physical forcing vector ``u_t`` (EO-JEPA style).

    Combines annual hydrological/crustal-loading phase ``(sin, cos)`` with causal
    short-term (0.5d) and long-term (30d) regional stressing impulses. External
    geodetic/EO tensors (InSAR/GNSS/ERA5) can override ``exogenous_u`` directly.
    """
    phase = 2.0 * math.pi * (float(issue_day) % 365.25) / 365.25
    short_stress = float(np.tanh(0.25 * float(excitation[4]))) if excitation.size >= 5 else 0.0
    long_stress = float(np.tanh(0.25 * float(excitation[7]))) if excitation.size >= 8 else 0.0
    return np.array(
        [math.sin(phase), math.cos(phase), short_stress, long_stress],
        dtype=np.float32,
    )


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
        multi_horizons_days: tuple[float, ...] | list[float] | None = None,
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
        self.multi_horizons_days = (
            tuple(float(h) for h in multi_horizons_days)
            if multi_horizons_days is not None
            else None
        )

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

    def _select_backward_window_tokens(self, t_ref: float) -> tuple[np.ndarray, np.ndarray]:
        """Build backward-age event tokens on ``[t_ref - history_days, t_ref)`` retaining top-M events."""
        i0 = int(np.searchsorted(self.t_days, t_ref - self.history_days, side="left"))
        i1 = int(np.searchsorted(self.t_days, t_ref, side="left"))
        if i1 - i0 > self.max_events:
            # Never evict major mainshocks (e.g. M7.1 Ridgecrest) under dense M2.8 aftershock chatter:
            # keep top-16 largest-magnitude events in [i0, i1) plus the most recent (max_events - 16) events.
            n_top = min(16, self.max_events // 4)
            n_rec = self.max_events - n_top
            recent_idx = np.arange(i1 - n_rec, i1, dtype=np.int64)
            older_idx = np.arange(i0, i1 - n_rec, dtype=np.int64)
            if older_idx.size <= n_top:
                sel_idx = np.concatenate([older_idx, recent_idx])
            else:
                top_rel = np.argpartition(self.mags[older_idx], -n_top)[-n_top:]
                top_older = np.sort(older_idx[top_rel])
                sel_idx = np.concatenate([top_older, recent_idx])
        else:
            sel_idx = np.arange(i0, i1, dtype=np.int64)
        n_sel = int(sel_idx.size)
        tokens = np.zeros((self.max_events, 5), dtype=np.float32)
        mask = np.zeros(self.max_events, dtype=bool)
        if n_sel > 0:
            tokens[:n_sel, 0] = (t_ref - self.t_days[sel_idx]).astype(np.float32)
            tokens[:n_sel, 1] = self.lats[sel_idx]
            tokens[:n_sel, 2] = self.lons[sel_idx]
            tokens[:n_sel, 3] = self.depths[sel_idx]
            tokens[:n_sel, 4] = self.mags[sel_idx]
            mask[:n_sel] = True
        return tokens, mask

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        t0 = float(self.issue_days[index])
        horizon = float(self.horizons[index])

        tokens, mask = self._select_backward_window_tokens(t0)
        i1 = int(np.searchsorted(self.t_days, t0, side="left"))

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
                # A1: Unbiased uniform without-replacement Horvitz-Thompson subsample (deterministically seeded)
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

        # A3 + F3/D2 fix: Shifted-issue-time backward-age target view on [t0 + horizon - history_days, t0 + horizon)
        # retaining n_top largest events so context and target live on the exact same backward-age manifold!
        t_tgt = t0 + horizon
        tgt_tokens, tgt_mask = self._select_backward_window_tokens(t_tgt)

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
        exogenous_u = build_catalog_exogenous_forcing_np(t0, excitation)
        ht_scale = float(n_fut_true / max(n_fut, 1)) if n_fut_true > 0 else 1.0

        item: dict[str, torch.Tensor] = {
            "events": torch.from_numpy(tokens),
            "event_mask": torch.from_numpy(mask),
            "long_history": torch.from_numpy(long_hist),
            "excitation": torch.from_numpy(excitation),
            "exogenous_u": torch.from_numpy(exogenous_u),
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

        if self.multi_horizons_days is not None:
            m_cap = min(self.max_future_events, 128)
            n_mh = len(self.multi_horizons_days)
            mh_ev = np.zeros((n_mh, m_cap, 5), dtype=np.float32)
            mh_mk = np.zeros((n_mh, m_cap), dtype=bool)
            mh_tgt_ev = np.zeros((n_mh, self.max_events, 5), dtype=np.float32)
            mh_tgt_mk = np.zeros((n_mh, self.max_events), dtype=bool)
            mh_fut_exc = np.zeros((n_mh, 9), dtype=np.float32)
            mh_lh = np.zeros((n_mh, self.long_months, 2), dtype=np.float32)
            mh_cnt = np.zeros(n_mh, dtype=np.float32)
            mh_ht = np.ones(n_mh, dtype=np.float32)
            mh_hor = np.asarray(self.multi_horizons_days, dtype=np.float32)
            for h_idx, h_val in enumerate(self.multi_horizons_days):
                t_mh = t0 + float(h_val)
                j1_m = int(np.searchsorted(self.t_days, t_mh, side="left"))
                nf_true = j1_m - j0
                nf_c = min(nf_true, m_cap)
                mh_cnt[h_idx] = float(nf_true)
                mh_ht[h_idx] = float(nf_true / max(nf_c, 1)) if nf_true > 0 else 1.0
                if nf_c > 0:
                    if nf_true > m_cap:
                        rng_mh = np.random.default_rng(int(round(t_mh * 1000.0)) + 31 * index + h_idx + 1)
                        pick_m = np.sort(rng_mh.choice(nf_true, size=nf_c, replace=False)) + j0
                        mh_ev[h_idx, :nf_c, 0] = (self.t_days[pick_m] - t0).astype(np.float32)
                        mh_ev[h_idx, :nf_c, 1] = self.lats[pick_m]
                        mh_ev[h_idx, :nf_c, 2] = self.lons[pick_m]
                        mh_ev[h_idx, :nf_c, 3] = self.depths[pick_m]
                        mh_ev[h_idx, :nf_c, 4] = self.mags[pick_m]
                    else:
                        sl_m = slice(j0, j1_m)
                        mh_ev[h_idx, :nf_c, 0] = (self.t_days[sl_m] - t0).astype(np.float32)
                        mh_ev[h_idx, :nf_c, 1] = self.lats[sl_m]
                        mh_ev[h_idx, :nf_c, 2] = self.lons[sl_m]
                        mh_ev[h_idx, :nf_c, 3] = self.depths[sl_m]
                        mh_ev[h_idx, :nf_c, 4] = self.mags[sl_m]
                    mh_mk[h_idx, :nf_c] = True
                mh_tgt_ev[h_idx], mh_tgt_mk[h_idx] = self._select_backward_window_tokens(t_mh)
                mh_fut_exc[h_idx] = self._compute_excitation(t_mh)
                edges_m = t_mh - 30.0 * np.arange(self.long_months, -1, -1, dtype=np.float64)
                idx_m = np.searchsorted(self.t_days, edges_m, side="left")
                for m_i in range(self.long_months):
                    a_m, b_m = int(idx_m[m_i]), int(idx_m[m_i + 1])
                    if b_m > a_m:
                        mh_lh[h_idx, m_i, 0] = float(b_m - a_m)
                        mh_lh[h_idx, m_i, 1] = float(self.m0_e18[a_m:b_m].sum())
            item["multi_horizons"] = torch.from_numpy(mh_hor)
            item["multi_future_events"] = torch.from_numpy(mh_ev)
            item["multi_future_mask"] = torch.from_numpy(mh_mk)
            item["multi_target_events"] = torch.from_numpy(mh_tgt_ev)
            item["multi_target_mask"] = torch.from_numpy(mh_tgt_mk)
            item["multi_future_excitation"] = torch.from_numpy(mh_fut_exc)
            item["multi_future_long_history"] = torch.from_numpy(mh_lh)
            item["multi_future_count"] = torch.from_numpy(mh_cnt)
            item["multi_ht_scale"] = torch.from_numpy(mh_ht)

        return item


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
    enforce_exact_bg_additivity: bool | None = None  # None = True on fresh/A5 models, auto-preserves legacy v4 ckpt (F4)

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
            if cfg.enforce_exact_bg_additivity is not False:
                # Zero output layer of horizon_emb on fresh/A5 models so background rate is strictly horizon-linear
                # while legacy pre-A5 checkpoints (e.g. l0_hjepa_v4.pt) retain their trained weights on load (F4).
                self.horizon_emb[-1].weight.zero_()
                self.horizon_emb[-1].bias.zero_()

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
        precomputed_exc_k: torch.Tensor | None = None,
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

        if precomputed_exc_k is not None:
            exc_k = precomputed_exc_k
        else:
            exc_k = self.compute_component_excitation(events, event_mask, mu_lon.detach(), mu_lat.detach())
        exc_total = exc_k.sum(dim=-1)

        daily_bg = F.softplus(self.base_rate(z_slow)).squeeze(-1) + 0.05
        # Gated A5 (fixing F4): when enforce_exact_bg_additivity is True (or None on fresh/A5-trained models where
        # horizon_emb[-1] is zero), zeroing h makes the background secular count daily_bg * neural_gain(z) * Delta
        # strictly additive: Lambda_bg(Delta_1 + Delta_2) = Lambda_bg(Delta_1) + Lambda_bg(Delta_2), while legacy
        # pre-retrain l0_hjepa_v4.pt checkpoints preserve their exact calibrated horizon_emb outputs when None.
        use_bg_add = (
            bool(c.enforce_exact_bg_additivity)
            if c.enforce_exact_bg_additivity is not None
            else bool(self.horizon_emb[-1].weight.detach().abs().max().item() == 0.0)
        )
        h_eff = torch.zeros_like(h) if use_bg_add else h
        neural_gain = 0.35 + 1.65 * torch.sigmoid(self.fast_gain(torch.cat([z, h_eff], dim=-1)).squeeze(-1))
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
            ht = torch.where(n_sub > 0.5, (n_true / n_sub.clamp_min(1.0)).clamp_min(1.0), torch.ones_like(n_sub))
        else:
            ht = torch.ones_like(n_sub)

        if use_nb_dispersion and "r_disp" in par:
            n_ev = n_sub if future_count is None else future_count.to(par["total"].dtype)
            ll_marks = (
                self.log_space_depth(par, lon, lat, dep)
                + self.log_magnitude(par, mag)
                - torch.log(horizon_days.clamp_min(1e-6))[:, None]
            )
            # A1+A2: Horvitz-Thompson unbiased mark sum consistent with uncapped n_ev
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
        include_finite_fault_buffer: bool = False,
        fault_focus: float = 0.0,
        fault_focus_scale: float = 0.28,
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
        # Treat component K as the historical background floor (weight c.bg_uniform_eps)
        w_comp_prior = np.append((1.0 - c.bg_uniform_eps) * w_fg, c.bg_uniform_eps)

        # A6.1: Deterministic 2D Gauss-Legendre quadrature for p_in_disc[k] (zero MC plug-in bias in target p!)
        qx_np = self.quad_x.detach().cpu().numpy().astype(np.float64)
        qy_np = self.quad_y.detach().cpu().numpy().astype(np.float64)
        qa_np = self.quad_area.detach().cpu().numpy().astype(np.float64)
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

        bg_cell_np = self.bg_cell_probs.detach().cpu().numpy().astype(np.float64)
        bg_cell_np = np.maximum(bg_cell_np, 1e-12)
        bg_cell_np = bg_cell_np / bg_cell_np.sum()
        n_cells_tot = c.n_grid_lat * c.n_grid_lon
        q_per_cell = c.quad_order * c.quad_order
        dlon_parent = (c.max_lon - c.min_lon) / c.n_grid_lon
        dlat_parent = (c.max_lat - c.min_lat) / c.n_grid_lat
        parent_area = dlon_parent * dlat_parent
        parent_of_q = np.repeat(np.arange(n_cells_tot, dtype=np.int64), q_per_cell)
        cell_q = bg_cell_np[parent_of_q] * (qa_np / max(parent_area, 1e-12))

        if site_lat is not None and site_lon is not None and local_radius_km is not None:
            # Expand sampling disc by half-length of an M7.6 rupture (~52 km) when finite-fault buffer is requested
            eff_radius_km = (
                float(local_radius_km) + 0.5 * min(120.0, 10.0 ** (-2.44 + 0.59 * min(mmax, 7.6)))
                if include_finite_fault_buffer
                else float(local_radius_km)
            )
            cos_lat = math.cos(math.radians(site_lat))
            use_focus = float(fault_focus) > 0.0
            def_loc_eps = 0.22
            tau_loc = float(np.clip(fault_focus_scale, 0.16, 1.0))

            r_km_q = np.hypot((qx_np - site_lon) * 111.32 * cos_lat, (qy_np - site_lat) * 110.57)
            in_disc_q = r_km_q <= eff_radius_km
            p_in_disc = np.zeros(K + 1, dtype=np.float64)
            p_in_disc[:K] = wk_q[in_disc_q].sum(axis=0) / norm_k_q
            p_in_disc[K] = float(cell_q[in_disc_q].sum())
            # A6.2: Zero negligible components (< 1e-6) deterministically so no draw ever needs biased fallback!
            p_in_disc = np.where(p_in_disc < 1e-6, 0.0, p_in_disc)

            if use_focus:
                n_probe = 1024
                u1 = rng.standard_normal((K, n_probe))
                u2 = rng.standard_normal((K, n_probe))
                ct, st = np.cos(theta)[:, None], np.sin(theta)[:, None]
                xp = mu_lon[:, None] + u1 * s_maj[:, None] * ct - u2 * s_min[:, None] * st
                yp = mu_lat[:, None] + u1 * s_maj[:, None] * st + u2 * s_min[:, None] * ct
                in_dom = (xp >= c.min_lon) & (xp <= c.max_lon) & (yp >= c.min_lat) & (yp <= c.max_lat)
                r_km = np.hypot((xp - site_lon) * 111.32 * cos_lat, (yp - site_lat) * 110.57)
                in_disc_p = in_dom & (r_km <= eff_radius_km)
                Z_p = np.mean(in_disc_p, axis=1)
                dx_s = site_lon - mu_lon
                dy_s = site_lat - mu_lat
                ct_1, st_1 = np.cos(theta), np.sin(theta)
                z_par_site = (dx_s * ct_1 + dy_s * st_1) / np.maximum(s_maj, 1e-4)
                z_perp_site = (-dx_s * st_1 + dy_s * ct_1) / np.maximum(s_min, 1e-4)
                focus_active = (Z_p >= 0.08) & (p_in_disc[:K] > 0.0)
                d_par = np.where(focus_active, np.clip(float(fault_focus) * z_par_site, -2.5, 2.5), 0.0)
                d_perp = np.where(focus_active, np.clip(float(fault_focus) * z_perp_site, -2.5, 2.5), 0.0)
                tau_k = np.where(focus_active, tau_loc, 1.0)
                z1_q = d_par[:, None] + tau_k[:, None] * u1
                z2_q = d_perp[:, None] + tau_k[:, None] * u2
                xq = mu_lon[:, None] + z1_q * s_maj[:, None] * ct - z2_q * s_min[:, None] * st
                yq = mu_lat[:, None] + z1_q * s_maj[:, None] * st + z2_q * s_min[:, None] * ct
                in_dom_q = (xq >= c.min_lon) & (xq <= c.max_lon) & (yq >= c.min_lat) & (yq <= c.max_lat)
                in_disc_focus = in_dom_q & (np.hypot((xq - site_lon) * 111.32 * cos_lat, (yq - site_lat) * 110.57) <= eff_radius_km)
                Z_q = np.where(focus_active, (1.0 - def_loc_eps) * np.mean(in_disc_focus, axis=1) + def_loc_eps * Z_p, Z_p)
            else:
                focus_active = np.zeros(K, dtype=bool)
                d_par = np.zeros(K, dtype=np.float64)
                d_perp = np.zeros(K, dtype=np.float64)
                tau_k = np.ones(K, dtype=np.float64)
                Z_p = p_in_disc[:K].copy()
                Z_q = Z_p.copy()

            # Bounding-box parent cells intersecting the disc for exact bg_cell_probs rejection sampling (fixing F1 & D4!)
            dlon_rad = eff_radius_km / max(111.32 * cos_lat, 1e-4)
            dlat_rad = eff_radius_km / 110.57
            i_lon_lo = max(0, int(math.floor((site_lon - dlon_rad - c.min_lon) / dlon_parent)))
            i_lon_hi = min(c.n_grid_lon - 1, int(math.floor((site_lon + dlon_rad - c.min_lon) / dlon_parent)))
            i_lat_lo = max(0, int(math.floor((site_lat - dlat_rad - c.min_lat) / dlat_parent)))
            i_lat_hi = min(c.n_grid_lat - 1, int(math.floor((site_lat + dlat_rad - c.min_lat) / dlat_parent)))
            iy_grid, ix_grid = np.meshgrid(
                np.arange(i_lat_lo, i_lat_hi + 1, dtype=np.int64),
                np.arange(i_lon_lo, i_lon_hi + 1, dtype=np.int64),
                indexing="ij",
            )
            bg_bbox_cells = (iy_grid * c.n_grid_lon + ix_grid).ravel()
            if bg_bbox_cells.size == 0:
                bg_bbox_cells = np.arange(n_cells_tot, dtype=np.int64)
            bg_bbox_probs = bg_cell_np[bg_bbox_cells]
            bg_bbox_probs = bg_bbox_probs / bg_bbox_probs.sum()

            unnorm_local_p = w_comp_prior * p_in_disc
            p_spatial_thin = float(unnorm_local_p.sum())
            if p_spatial_thin > 1e-8:
                w_p_cond = unnorm_local_p / p_spatial_thin
            else:
                p_spatial_thin = 1e-8
                w_p_cond = w_comp_prior.copy()
        else:
            in_disc_q = np.ones(len(qx_np), dtype=bool)
            use_focus = False
            def_loc_eps = 0.22
            focus_active = np.zeros(K, dtype=bool)
            d_par = np.zeros(K, dtype=np.float64)
            d_perp = np.zeros(K, dtype=np.float64)
            tau_k = np.ones(K, dtype=np.float64)
            Z_p = np.ones(K, dtype=np.float64)
            Z_q = np.ones(K, dtype=np.float64)
            eff_radius_km = 0.0
            bg_bbox_cells = np.arange(n_cells_tot, dtype=np.int64)
            bg_bbox_probs = bg_cell_np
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
        iw_loc = np.ones(n_draws, dtype=np.float64)
        loc_z1 = np.zeros(n_draws, dtype=np.float64)
        loc_z2 = np.zeros(n_draws, dtype=np.float64)

        cos_lat = math.cos(math.radians(site_lat)) if site_lat is not None else 0.82
        todo = np.arange(n_draws)
        for _ in range(40):
            if todo.size == 0:
                break
            kk = comp[todo]
            is_bg = kk == K
            x_try = np.empty(len(todo), dtype=np.float64)
            y_try = np.empty(len(todo), dtype=np.float64)
            iw_try = np.ones(len(todo), dtype=np.float64)
            z1_try = np.zeros(len(todo), dtype=np.float64)
            z2_try = np.zeros(len(todo), dtype=np.float64)

            if np.any(is_bg):
                # F1 & D4 fix: Draw background (lon, lat) from the EXACT historical bg_cell_probs piecewise-constant
                # density so q_t(x, y | c = K, in_disc) == p(x, y | c = K, in_disc) and f_K cancels identically!
                nb = int(is_bg.sum())
                picked_cells = rng.choice(bg_bbox_cells, size=nb, p=bg_bbox_probs)
                i_lat_c, i_lon_c = np.divmod(picked_cells, c.n_grid_lon)
                x_try[is_bg] = c.min_lon + (i_lon_c + rng.random(nb)) * dlon_parent
                y_try[is_bg] = c.min_lat + (i_lat_c + rng.random(nb)) * dlat_parent

            fg_m = ~is_bg
            if np.any(fg_m):
                kf = kk[fg_m]
                nf = int(fg_m.sum())
                if use_focus:
                    act_f = focus_active[kf]
                    use_def_f = (~act_f) | (rng.random(nf) < def_loc_eps)
                    t_f = tau_k[kf]
                    z1 = np.where(use_def_f, rng.standard_normal(nf), d_par[kf] + t_f * rng.standard_normal(nf))
                    z2 = np.where(use_def_f, rng.standard_normal(nf), d_perp[kf] + t_f * rng.standard_normal(nf))
                    z1_try[fg_m] = z1
                    z2_try[fg_m] = z2
                    u_par = z1 * s_maj[kf]
                    u_perp = z2 * s_min[kf]
                    log_ratio = (
                        -2.0 * np.log(t_f)
                        + 0.5 * (z1 ** 2 + z2 ** 2)
                        - 0.5 * (((z1 - d_par[kf]) ** 2 + (z2 - d_perp[kf]) ** 2) / (t_f ** 2))
                    )
                    q_over_p_loc = np.where(
                        act_f,
                        (1.0 - def_loc_eps) * np.exp(np.clip(log_ratio, -40.0, 40.0)) + def_loc_eps,
                        1.0,
                    )
                    norm_ratio = np.where(act_f, Z_q[kf] / np.maximum(Z_p[kf], 1e-8), 1.0)
                    iw_try[fg_m] = norm_ratio / np.maximum(q_over_p_loc, 1e-30)
                else:
                    z1 = rng.standard_normal(nf)
                    z2 = rng.standard_normal(nf)
                    z1_try[fg_m] = z1
                    z2_try[fg_m] = z2
                    u_par = z1 * s_maj[kf]
                    u_perp = z2 * s_min[kf]
                ct, st = np.cos(theta[kf]), np.sin(theta[kf])
                x_try[fg_m] = mu_lon[kf] + u_par * ct - u_perp * st
                y_try[fg_m] = mu_lat[kf] + u_par * st + u_perp * ct

            ok = (x_try >= c.min_lon) & (x_try <= c.max_lon) & (y_try >= c.min_lat) & (y_try <= c.max_lat)
            if site_lat is not None and site_lon is not None and local_radius_km is not None and local_radius_km > 0.0:
                r_try = np.hypot((x_try - site_lon) * 111.32 * cos_lat, (y_try - site_lat) * 110.57)
                ok &= r_try <= eff_radius_km

            lons[todo[ok]] = x_try[ok]
            lats[todo[ok]] = y_try[ok]
            iw_loc[todo[ok]] = iw_try[ok]
            loc_z1[todo[ok]] = z1_try[ok]
            loc_z2[todo[ok]] = z2_try[ok]
            todo = todo[~ok]

        if todo.size > 0:
            # A6.2 + F1 fix: Exact quadrature-cell inverse-CDF draw weighted by wk_q (fg) or cell_q (bg)!
            dlon_cell = (c.max_lon - c.min_lon) / (c.n_grid_lon * c.quad_order)
            dlat_cell = (c.max_lat - c.min_lat) / (c.n_grid_lat * c.quad_order)
            disc_idx = np.flatnonzero(in_disc_q)
            bg_q_sub = cell_q[disc_idx] if disc_idx.size > 0 else np.array([], dtype=np.float64)
            bg_q_sum = float(bg_q_sub.sum()) if disc_idx.size > 0 else 0.0
            probs_bg_q = (
                (bg_q_sub / bg_q_sum)
                if (disc_idx.size > 0 and bg_q_sum > 1e-18)
                else (np.full(disc_idx.size, 1.0 / max(disc_idx.size, 1)) if disc_idx.size > 0 else np.array([1.0]))
            )
            for idx_rem in todo:
                kc = int(comp[idx_rem])
                if kc < K and disc_idx.size > 0:
                    w_q = wk_q[disc_idx, kc]
                    w_qs = float(w_q.sum())
                    probs_q = (w_q / w_qs) if w_qs > 1e-18 else np.full(disc_idx.size, 1.0 / disc_idx.size)
                    q_pick = int(rng.choice(disc_idx, p=probs_q))
                elif disc_idx.size > 0:
                    q_pick = int(rng.choice(disc_idx, p=probs_bg_q))
                else:
                    q_pick = 0
                x_fb = float(np.clip(qx_np[q_pick] + rng.uniform(-0.5, 0.5) * dlon_cell, c.min_lon, c.max_lon))
                y_fb = float(np.clip(qy_np[q_pick] + rng.uniform(-0.5, 0.5) * dlat_cell, c.min_lat, c.max_lat))
                lons[idx_rem] = x_fb
                lats[idx_rem] = y_fb
                iw_loc[idx_rem] = 1.0
                if kc < K:
                    dx_fb = x_fb - mu_lon[kc]
                    dy_fb = y_fb - mu_lat[kc]
                    ct_fb, st_fb = math.cos(float(theta[kc])), math.sin(float(theta[kc]))
                    loc_z1[idx_rem] = (dx_fb * ct_fb + dy_fb * st_fb) / max(float(s_maj[kc]), 1e-6)
                    loc_z2[idx_rem] = (-dx_fb * st_fb + dy_fb * ct_fb) / max(float(s_min[kc]), 1e-6)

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
        iw = np.exp(np.clip(log_iw_comp + log_iw_mag, -40.0, 40.0)) * iw_loc

        raw_total = float(par["total"][b].detach().cpu())
        thinned_expected_count = raw_total * p_mag_thin * p_spatial_thin

        strike_rad = np.empty(n_draws, dtype=np.float64)
        if np.any(is_bg_all):
            strike_rad[is_bg_all] = rng.uniform(-0.5 * math.pi, 0.5 * math.pi, int(is_bg_all.sum()))
        if np.any(~is_bg_all):
            strike_rad[~is_bg_all] = theta[comp[~is_bg_all]]

        return {
            "lon": lons,
            "lat": lats,
            "depth_km": deps,
            "mag": mags,
            "comp": comp,
            "strike_rad": strike_rad,
            "iw_scenario": iw,
            "iw_loc": iw_loc,
            "loc_z1": loc_z1,
            "loc_z2": loc_z2,
            "expected_count": thinned_expected_count,
            "raw_statewide_count": raw_total,
            "p_mag_thin": p_mag_thin,
            "p_spatial_thin": p_spatial_thin,
            # Export exact target & proposal parameters for 16-D Cornuet DM-AMIS (A27 + F13 fix)
            "w_p_cond": w_p_cond,
            "w_q_cond": w_q_cond,
            "beta_p": beta_p,
            "beta_q": beta_q,
            "m_lower": m_lower,
            "mmax": mmax,
            "focus_active": focus_active,
            "d_par": d_par,
            "d_perp": d_perp,
            "tau_k": tau_k,
            "Z_p": Z_p,
            "Z_q": Z_q,
            "def_loc_eps": def_loc_eps,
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


def pair_difference_correlation(z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    """EO-JEPA (arXiv:2611.41220) Pair-Difference Correlation across contrasting regimes.

    Measures cosine alignment between all pairwise predicted differences ``z_pred[i] - z_pred[j]``
    and target differences ``z_tgt[i] - z_tgt[j]``. Collapsing toward a constant mean vector
    drives ``PDC -> 0``, whereas preserving quiet-vs-triggered trajectory separation gives ``PDC -> 1``.
    """
    n = z_pred.shape[0]
    if n < 2:
        return z_pred.new_ones(())
    iu, ju = torch.triu_indices(n, n, offset=1, device=z_pred.device)
    dp = z_pred[iu] - z_pred[ju]
    dt = z_tgt[iu] - z_tgt[ju]
    num = (dp * dt).sum()
    den = torch.sqrt(dp.pow(2).sum().clamp_min(1e-10) * dt.pow(2).sum().clamp_min(1e-10))
    return (num / den).clamp(-1.0, 1.0)


def pair_difference_correlation_loss(z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    """Differentiable anti-regression regularizer ``1 - PDC(z_pred, z_tgt)``."""
    if z_pred.shape[0] < 2:
        return z_pred.new_zeros(())
    return 1.0 - pair_difference_correlation(z_pred, z_tgt)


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


class AsymmetricTemporalPredictor(nn.Module):
    """T-JEPA (arXiv:2610.05731) & EO-JEPA (arXiv:2611.41220) asymmetric latent transition predictor.

    Injects elapsed time-gap ``Delta_t``, detached slow tectonic context ``sg[z_slow]``,
    Helmstetter STAI completeness shift ``Delta M_c(t)``, and exogenous physical forcing
    ``u_t`` ONLY into the predictor (never into the EMA target encoder), eliminating
    slow-history copy shortcuts while stabilizing multi-step rollouts via a horizon-gated residual.
    """

    def __init__(self, dim_fast: int, dim_slow: int, exo_dim: int = 4, horizon_dim: int = 16):
        super().__init__()
        self.dim = dim_fast
        self.exo_dim = exo_dim
        self.meta_emb = nn.Sequential(
            nn.Linear(2 + exo_dim, horizon_dim),
            nn.GELU(),
            nn.Linear(horizon_dim, horizon_dim),
        )
        self.net = nn.Sequential(
            nn.Linear(dim_fast + dim_slow + horizon_dim, 2 * dim_fast),
            nn.GELU(),
            nn.LayerNorm(2 * dim_fast),
            nn.Linear(2 * dim_fast, 2 * dim_fast),
        )
        self.step_gate = nn.Sequential(
            nn.Linear(horizon_dim, dim_fast),
            nn.Sigmoid(),
        )

    def forward(
        self,
        z_fast: torch.Tensor,
        z_slow_detached: torch.Tensor,
        horizon_days: torch.Tensor,
        delta_mc: torch.Tensor | None = None,
        exogenous_u: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = z_fast.shape[0]
        if delta_mc is None:
            dmc = z_fast.new_zeros((B, 1))
        else:
            dmc = delta_mc.view(B, 1)
        if exogenous_u is None:
            exo = z_fast.new_zeros((B, self.exo_dim))
        else:
            exo = exogenous_u
        log_h = torch.log(horizon_days.clamp_min(1e-3)).view(B, 1)
        m_feat = self.meta_emb(torch.cat([log_h, dmc, exo], dim=-1))
        out = self.net(torch.cat([z_fast, z_slow_detached, m_feat], dim=-1))
        delta_mu, raw_ls = out[:, :self.dim], out[:, self.dim:]
        gate = self.step_gate(m_feat)
        mu = (1.0 - 0.45 * gate) * z_fast + gate * delta_mu
        log_sigma = raw_ls.clamp(-3.5, 1.5)
        return mu, log_sigma

    def gaussian_nll(
        self,
        z_fast: torch.Tensor,
        z_slow_detached: torch.Tensor,
        z_target: torch.Tensor,
        horizon_days: torch.Tensor,
        delta_mc: torch.Tensor | None = None,
        exogenous_u: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_sigma = self.forward(z_fast, z_slow_detached, horizon_days, delta_mc=delta_mc, exogenous_u=exogenous_u)
        inv_var = torch.exp(-2.0 * log_sigma)
        nll = 0.5 * ((z_target - mu).pow(2) * inv_var + 2.0 * log_sigma).mean()
        return nll, mu, log_sigma


class ExogenousSlowPredictor(nn.Module):
    """EO-JEPA exogenous-conditioned slow tectonic latent transition predictor."""

    def __init__(self, dim_slow: int, exo_dim: int = 4, horizon_dim: int = 16):
        super().__init__()
        self.dim = dim_slow
        self.exo_dim = exo_dim
        self.h_emb = nn.Sequential(
            nn.Linear(1 + exo_dim, horizon_dim),
            nn.GELU(),
            nn.Linear(horizon_dim, horizon_dim),
        )
        self.net = nn.Sequential(
            nn.Linear(dim_slow + horizon_dim, 2 * dim_slow),
            nn.GELU(),
            nn.LayerNorm(2 * dim_slow),
            nn.Linear(2 * dim_slow, 2 * dim_slow),
        )

    def forward(
        self,
        z_slow: torch.Tensor,
        horizon_days: torch.Tensor,
        exogenous_u: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = z_slow.shape[0]
        exo = z_slow.new_zeros((B, self.exo_dim)) if exogenous_u is None else exogenous_u
        log_h = torch.log(horizon_days.clamp_min(1e-3)).view(B, 1)
        h = self.h_emb(torch.cat([log_h, exo], dim=-1))
        out = self.net(torch.cat([z_slow, h], dim=-1))
        delta_mu, raw_ls = out[:, :self.dim], out[:, self.dim:]
        # Slow latent changes gradually over multi-day windows
        step_scale = torch.clamp(horizon_days.view(B, 1) / 90.0, 0.02, 1.0)
        mu = z_slow + step_scale * delta_mu
        log_sigma = raw_ls.clamp(-3.5, 1.5)
        return mu, log_sigma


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
    use_tjepa_asymmetric: bool = False
    exogenous_dim: int = 4
    pdc_weight: float = 0.25
    horizon_consistency_weight: float = 0.15
    pp: AnisotropicPPConfig = None  # type: ignore[assignment]
    jepa_loss_weight: float = 1.0
    balance_jepa_pp_grads: bool = True
    target_jepa_pp_grad_ratio: float = 0.35
    jepa_grad_scale_min: float = 0.5
    jepa_grad_scale_max: float = 250.0
    jepa_grad_ema: float = 0.50
    dropout: float = 0.0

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
            cfg.dim_fast,
            cfg.heads,
            2 * cfg.dim_fast,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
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
            mod.eval()

        self.pred_slow = StochasticHorizonPredictor(cfg.dim_slow)
        self.pred_fast = StochasticHorizonPredictor(cfg.dim_fast)
        self.pp_head = AnisotropicPointProcessHead(cfg.pp)
        self.register_buffer(
            "jepa_grad_scale", torch.tensor(1.0, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_jepa_grad_scale_calibrated", torch.tensor(False, dtype=torch.bool), persistent=False
        )

        self.pure_fast_proj: nn.Sequential | None = None
        self.tgt_pure_fast_proj: nn.Sequential | None = None
        self.pure_to_fuse: nn.Sequential | None = None
        self.asym_pred_fast: AsymmetricTemporalPredictor | None = None
        self.exo_pred_slow: ExogenousSlowPredictor | None = None
        if cfg.use_tjepa_asymmetric:
            self.enable_tjepa_asymmetric()

    def enable_tjepa_asymmetric(self) -> None:
        """Attach T-JEPA / EO-JEPA asymmetric predictors without breaking legacy ``state_dict`` loading."""
        self.cfg.use_tjepa_asymmetric = True
        if self.pure_fast_proj is not None:
            return
        _saved_rng = torch.get_rng_state()
        K = self.cfg.pp.n_components
        self.pure_fast_proj = nn.Sequential(
            nn.Linear(self.cfg.dim_fast + K, self.cfg.dim_fast),
            nn.GELU(),
            nn.Linear(self.cfg.dim_fast, self.cfg.dim_fast),
            nn.LayerNorm(self.cfg.dim_fast, elementwise_affine=False),
        )
        self.tgt_pure_fast_proj = copy.deepcopy(self.pure_fast_proj)
        self.tgt_pure_fast_proj.requires_grad_(False)
        self.tgt_pure_fast_proj.eval()
        self.pure_to_fuse = nn.Sequential(
            nn.Linear(self.cfg.dim_fast + self.cfg.dim_slow, self.cfg.dim_fast),
            nn.GELU(),
            nn.Linear(self.cfg.dim_fast, self.cfg.dim_fast),
            nn.LayerNorm(self.cfg.dim_fast, elementwise_affine=False),
        )
        self.asym_pred_fast = AsymmetricTemporalPredictor(
            self.cfg.dim_fast, self.cfg.dim_slow, exo_dim=self.cfg.exogenous_dim
        )
        self.exo_pred_slow = ExogenousSlowPredictor(
            self.cfg.dim_slow, exo_dim=self.cfg.exogenous_dim
        )
        torch.set_rng_state(_saved_rng)

    def train(self, mode: bool = True) -> "TwoScaleHJEPA":
        """Keep frozen EMA target encoders in deterministic ``eval()`` mode (no dropout noise on targets)."""
        super().train(mode)
        for mod in (
            self.tgt_slow_enc,
            self.tgt_slow_norm,
            self.tgt_ev_emb,
            self.tgt_ev_transformer,
            self.tgt_fast_fuse,
        ):
            mod.eval()
        if self.tgt_pure_fast_proj is not None:
            self.tgt_pure_fast_proj.eval()
        return self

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

    def encode_fast_pure(
        self,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        target: bool = False,
    ) -> torch.Tensor:
        """T-JEPA pure-sequence fast representation with zero ``z_slow`` or ``excitation`` leakage.

        Eliminates the 99.8%-overlapping 120-month slow-history shortcut and zero-padded
        excitation distribution mismatch when computing EMA targets in ``loss()``.
        """
        B = events.shape[0]
        if self.pure_fast_proj is None or self.tgt_pure_fast_proj is None:
            self.enable_tjepa_asymmetric()
        assert self.pure_fast_proj is not None and self.tgt_pure_fast_proj is not None
        mu_lon_anc = self.pp_head.mu_lon_param.detach()[None, :].expand(B, -1)
        mu_lat_anc = self.pp_head.mu_lat_param.detach()[None, :].expand(B, -1)
        comp_act = torch.log1p(self.pp_head.compute_component_excitation(events, event_mask, mu_lon_anc, mu_lat_anc))
        if target:
            seq_vec = self._safe_transformer(self.tgt_ev_transformer, self.tgt_ev_emb, events, event_mask)
            return self.tgt_pure_fast_proj(torch.cat([seq_vec, comp_act], dim=-1))
        seq_vec = self._safe_transformer(self.ev_transformer, self.ev_emb, events, event_mask)
        return self.pure_fast_proj(torch.cat([seq_vec, comp_act], dim=-1))

    @torch.no_grad()
    def update_target_ema(self) -> None:
        tau = self.cfg.ema_tau
        pairs: list[tuple[nn.Module, nn.Module]] = [
            (self.slow_enc, self.tgt_slow_enc),
            (self.ev_emb, self.tgt_ev_emb),
            (self.ev_transformer, self.tgt_ev_transformer),
            (self.fast_fuse, self.tgt_fast_fuse),
        ]
        if self.pure_fast_proj is not None and self.tgt_pure_fast_proj is not None:
            pairs.append((self.pure_fast_proj, self.tgt_pure_fast_proj))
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

    def _shared_encoder_params(self) -> list[nn.Parameter]:
        """Online encoder parameters shared between point-process and JEPA objectives."""
        return [
            p
            for mod in (self.slow_enc, self.ev_emb, self.ev_transformer, self.fast_fuse)
            for p in mod.parameters()
            if p.requires_grad
        ]

    def _compute_jepa_grad_scale(
        self,
        loss_pp: torch.Tensor,
        loss_jepa_obj: torch.Tensor,
    ) -> tuple[float, float]:
        """Calibrate bounded JEPA loss scale against point-process encoder gradient norm.

        Calibrates on the first grad-enabled training call (including pre-loop ``loss_0``
        evaluations) and updates smoothly via bounded EMA thereafter. Safely skips
        ``torch.autograd.grad`` under ``torch.no_grad()``, ``eval()``, or detached losses.
        """
        jepa_w = float(self.cfg.jepa_loss_weight)
        if jepa_w <= 0.0:
            return 0.0, 0.0
        if not self.cfg.balance_jepa_pp_grads:
            return jepa_w, 0.0

        s_min = float(self.cfg.jepa_grad_scale_min)
        s_max = float(self.cfg.jepa_grad_scale_max)
        calibrated = bool(self._jepa_grad_scale_calibrated.item())

        if (
            self.training
            and torch.is_grad_enabled()
            and loss_pp.requires_grad
            and loss_jepa_obj.requires_grad
        ):
            enc_params = self._shared_encoder_params()
            if enc_params:
                grads_pp = torch.autograd.grad(
                    loss_pp.float(), enc_params, retain_graph=True, allow_unused=True
                )
                grads_jepa = torch.autograd.grad(
                    (jepa_w * loss_jepa_obj).float(),
                    enc_params,
                    retain_graph=True,
                    allow_unused=True,
                )
                norm_pp_sq = sum(
                    float(g.detach().float().pow(2).sum().item())
                    for g in grads_pp
                    if g is not None
                )
                norm_jepa_sq = sum(
                    float(g.detach().float().pow(2).sum().item())
                    for g in grads_jepa
                    if g is not None
                )
                norm_pp = math.sqrt(max(norm_pp_sq, 0.0))
                norm_jepa = math.sqrt(max(norm_jepa_sq, 0.0))
                if (
                    math.isfinite(norm_pp)
                    and math.isfinite(norm_jepa)
                    and norm_pp > 1e-8
                    and norm_jepa > 1e-8
                ):
                    raw_scale = (float(self.cfg.target_jepa_pp_grad_ratio) * norm_pp) / norm_jepa
                    raw_scale = max(s_min, min(s_max, raw_scale))
                    with torch.no_grad():
                        if not calibrated:
                            self.jepa_grad_scale.fill_(raw_scale)
                            self._jepa_grad_scale_calibrated.fill_(True)
                        else:
                            ema = float(self.cfg.jepa_grad_ema)
                            prev = float(self.jepa_grad_scale.item())
                            updated = ema * prev + (1.0 - ema) * raw_scale
                            updated = max(s_min, min(s_max, updated))
                            self.jepa_grad_scale.fill_(updated)
                    cur_scale = float(self.jepa_grad_scale.item())
                    ratio = (cur_scale * norm_jepa) / norm_pp
                    return cur_scale * jepa_w, ratio

        cur_scale = max(s_min, min(s_max, float(self.jepa_grad_scale.item())))
        return cur_scale * jepa_w, 0.0

    def loss(
        self,
        batch: dict[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self.cfg.use_tjepa_asymmetric and "multi_horizons" in batch:
            return self.multi_scale_loss(batch, generator=generator)

        h = batch["horizon_days"]
        exc = batch.get("excitation")
        exo_u = batch.get("exogenous_u")
        z_slow, z_fast = self.encode(
            batch["events"], batch["event_mask"], batch["long_history"], exc
        )

        pdc_val = 0.0
        loss_pdc = z_fast.new_zeros(())
        if self.cfg.use_tjepa_asymmetric:
            if self.asym_pred_fast is None or self.exo_pred_slow is None or self.pure_to_fuse is None:
                self.enable_tjepa_asymmetric()
            assert self.asym_pred_fast is not None and self.exo_pred_slow is not None and self.pure_to_fuse is not None
            delta_mc = exc[:, 8:9] if (exc is not None and exc.shape[-1] >= 9) else None
            z_pure_ctx = self.encode_fast_pure(batch["events"], batch["event_mask"], target=False)
            bridge_ctx = self.pure_to_fuse(torch.cat([z_pure_ctx, z_slow.detach()], dim=-1))
            loss_bridge_0 = F.mse_loss(bridge_ctx, z_fast.detach())
            # One-way detached bridge + distributional future alignment so fast_fuse (z_fast)
            # receives genuine JEPA gradient without leaking loss_pp or z_slow into z_pure_ctx.
            loss_fuse_align = F.mse_loss(z_fast, bridge_ctx.detach())
            with torch.no_grad():
                # A3 + F3/D2 fix: evaluate pure-sequence EMA target on backward-age [t0+Delta-30d, t0+Delta) window
                # (zero future_long_history leakage -> 0.0000 slow shortcut, while preserving true backward Omori ages!)
                if "target_events" in batch and "target_mask" in batch:
                    tgt_ev = batch["target_events"]
                    tgt_mk = batch["target_mask"]
                else:
                    tgt_ev = batch["future_events"][:, :48, :]
                    tgt_mk = batch["future_mask"][:, :48]
                tgt_exc = batch.get("future_excitation")
                tgt_slow = self.tgt_slow_norm(self.tgt_slow_enc(batch["future_long_history"]))
                tgt_fast = self.encode_fast_pure(tgt_ev, tgt_mk, target=True)
                _, tgt_fast_fused = self.encode(
                    tgt_ev, tgt_mk, batch["future_long_history"], excitation=tgt_exc, target=True
                )
            mu_s, ls_s = self.exo_pred_slow(z_slow, h, exogenous_u=exo_u)
            nll_slow = 0.5 * ((tgt_slow - mu_s).pow(2) * torch.exp(-2.0 * ls_s) + 2.0 * ls_s).mean()
            nll_fast, mu_f, _ = self.asym_pred_fast.gaussian_nll(
                z_pure_ctx, z_slow.detach(), tgt_fast, h, delta_mc=delta_mc, exogenous_u=exo_u
            )
            nll_fast_fused = self.pred_fast.gaussian_nll(z_fast, tgt_fast_fused.detach(), h)
            # D2 fix: supervise pure_to_fuse on rollout-normalized future predictions as well as issue-time online latents
            z_pure_pred_ln = F.layer_norm(mu_f.detach(), (self.cfg.dim_fast,))
            z_slow_pred_ln = F.layer_norm(mu_s.detach(), (self.cfg.dim_slow,))
            loss_bridge_fut = F.mse_loss(
                self.pure_to_fuse(torch.cat([z_pure_pred_ln, z_slow_pred_ln], dim=-1)),
                tgt_fast_fused.detach(),
            )
            loss_bridge = 0.5 * (loss_bridge_0 + loss_bridge_fut)
            loss_jepa = (
                nll_slow
                + nll_fast
                + 0.5 * loss_bridge
                + 0.25 * nll_fast_fused
                + 0.25 * loss_fuse_align
            )
            if z_fast.shape[0] >= 2:
                pdc_t = pair_difference_correlation(mu_f, tgt_fast)
                pdc_val = float(pdc_t.detach())
                loss_pdc = 1.0 - pdc_t
        else:
            with torch.no_grad():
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
        m0_full_rate = self.pp_head.implied_moment_rate_nm_yr(par, h)
        bg_frac = (par["daily_bg"] * h / par["total"].clamp_min(1e-6)).clamp(0.0, 1.0)
        m0_bg_rate = (m0_full_rate * bg_frac).mean()
        target_m0 = self.cfg.pp.target_moment_rate_nm_yr
        log_ratio_bg = torch.log(m0_bg_rate.clamp_min(1e12) / target_m0)
        loss_moment = F.relu(math.log(0.5) - log_ratio_bg).pow(2) + F.relu(log_ratio_bg - math.log(1.6)).pow(2)
        m0_rate = m0_full_rate

        # Backbone anti-collapse: VICReg covariance decorrelation + LeJEPA SIGReg
        loss_vicreg = vicreg_anti_collapse_loss(z_fast) + 0.5 * vicreg_anti_collapse_loss(z_slow)
        if self.cfg.use_tjepa_asymmetric:
            z_pure_online = self.encode_fast_pure(batch["events"], batch["event_mask"], target=False)
            loss_vicreg = loss_vicreg + 0.5 * vicreg_anti_collapse_loss(z_pure_online)
        if z_fast.shape[0] >= 4 and self.cfg.sigreg_weight > 0:
            zf_c = z_fast - z_fast.mean(0, keepdim=True)
            zs_c = z_slow - z_slow.mean(0, keepdim=True)
            loss_sigreg = 0.5 * (
                sigreg_epps_pulley(zf_c, n_dirs=48, generator=generator)
                + sigreg_epps_pulley(zs_c, n_dirs=32, generator=generator)
            )
        else:
            loss_sigreg = z_fast.new_zeros(())

        alpha_jepa, grad_ratio = self._compute_jepa_grad_scale(loss_pp, loss_jepa)
        total = (
            loss_pp
            + alpha_jepa * loss_jepa
            + (self.cfg.pdc_weight * loss_pdc if self.cfg.use_tjepa_asymmetric else 0.0)
            + self.cfg.moment_budget_weight * loss_moment
            + self.cfg.vicreg_weight * loss_vicreg
            + self.cfg.sigreg_weight * loss_sigreg
        )
        metrics = {
            "loss": float(total.detach()),
            "pp_nll": float((-ll.mean()).detach()),
            "jepa_nll": float(loss_jepa.detach()),
            "jepa_grad_scale": float(alpha_jepa),
            "jepa_pp_grad_ratio": float(grad_ratio),
            "pdc": pdc_val,
            "moment_pen": float(loss_moment.detach()),
            "vicreg": float(loss_vicreg.detach()),
            "sigreg": float(loss_sigreg.detach()),
            "mean_pred_count": float(par["total"].mean().detach()),
            "mean_r_disp": float(par["r_disp"].mean().detach()),
            "median_m0_rate": float(m0_rate.median().detach()),
        }
        return total, metrics

    def multi_scale_loss(
        self,
        batch: dict[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """T-JEPA (arXiv:2610.05731) simultaneous multi-horizon direct temporal supervision.

        Encodes ``(z_slow, z_fast)`` once at issue time ``t_0`` and directly supervises
        latent transitions + point-process likelihoods across all configured horizons
        (e.g., ``1d, 7d, 30d``), enforcing cross-horizon temporal rate consistency (Invariant I2).
        """
        exc = batch.get("excitation")
        exo_u = batch.get("exogenous_u")
        if self.asym_pred_fast is None or self.exo_pred_slow is None or self.pure_to_fuse is None:
            self.enable_tjepa_asymmetric()
        assert self.asym_pred_fast is not None and self.exo_pred_slow is not None and self.pure_to_fuse is not None
        delta_mc = exc[:, 8:9] if (exc is not None and exc.shape[-1] >= 9) else None

        z_slow, z_fast = self.encode(
            batch["events"], batch["event_mask"], batch["long_history"], exc
        )
        z_pure_online = self.encode_fast_pure(batch["events"], batch["event_mask"], target=False)
        bridge_ctx = self.pure_to_fuse(torch.cat([z_pure_online, z_slow.detach()], dim=-1))
        loss_bridge_0 = F.mse_loss(bridge_ctx, z_fast.detach())
        loss_fuse_align = F.mse_loss(z_fast, bridge_ctx.detach())

        mh_grid = batch["multi_horizons"]
        if mh_grid.ndim == 2:
            horizons_1d = mh_grid[0]
        else:
            horizons_1d = mh_grid
        B = z_slow.shape[0]
        n_mh = int(horizons_1d.shape[0])

        loss_pp_sum = z_fast.new_zeros(())
        loss_jepa_sum = z_fast.new_zeros(())
        loss_bridge_fut_sum = z_fast.new_zeros(())
        loss_pdc_sum = z_fast.new_zeros(())
        loss_mom_sum = z_fast.new_zeros(())
        pdc_vals: list[float] = []
        pred_totals: list[torch.Tensor] = []
        pred_mu_fast_by_h: list[torch.Tensor] = []
        pred_mu_slow_by_h: list[torch.Tensor] = []
        has_mh_tgt = "multi_target_events" in batch and "multi_target_mask" in batch
        has_mh_ht = "multi_ht_scale" in batch
        has_mh_exc = "multi_future_excitation" in batch

        for m_idx in range(n_mh):
            h_val = float(horizons_1d[m_idx])
            h_vec = torch.full((B,), h_val, dtype=z_fast.dtype, device=z_fast.device)
            fut_m = batch["multi_future_events"][:, m_idx]
            mask_m = batch["multi_future_mask"][:, m_idx]
            cnt_m = batch["multi_future_count"][:, m_idx]
            ht_m = batch["multi_ht_scale"][:, m_idx] if has_mh_ht else None
            lh_m = batch["multi_future_long_history"][:, m_idx]
            tgt_ev_m = batch["multi_target_events"][:, m_idx] if has_mh_tgt else fut_m[:, :48, :]
            tgt_mk_m = batch["multi_target_mask"][:, m_idx] if has_mh_tgt else mask_m[:, :48]
            tgt_exc_m = batch["multi_future_excitation"][:, m_idx] if has_mh_exc else None

            with torch.no_grad():
                tgt_slow_m = self.tgt_slow_norm(self.tgt_slow_enc(lh_m))
                tgt_fast_m = self.encode_fast_pure(tgt_ev_m, tgt_mk_m, target=True)
                _, tgt_fast_fused_m = self.encode(
                    tgt_ev_m, tgt_mk_m, lh_m, excitation=tgt_exc_m, target=True
                )

            mu_s, ls_s = self.exo_pred_slow(z_slow, h_vec, exogenous_u=exo_u)
            nll_s = 0.5 * ((tgt_slow_m - mu_s).pow(2) * torch.exp(-2.0 * ls_s) + 2.0 * ls_s).mean()
            nll_f, mu_f, _ = self.asym_pred_fast.gaussian_nll(
                z_pure_online, z_slow.detach(), tgt_fast_m, h_vec, delta_mc=delta_mc, exogenous_u=exo_u
            )
            nll_f_fused = self.pred_fast.gaussian_nll(z_fast, tgt_fast_fused_m.detach(), h_vec)
            loss_jepa_sum = loss_jepa_sum + (nll_s + nll_f + 0.25 * nll_f_fused)
            pred_mu_fast_by_h.append(mu_f)
            pred_mu_slow_by_h.append(mu_s)

            # D2 fix: align pure_to_fuse on LayerNormed multi-horizon rollout predictions -> future fused state
            loss_bridge_fut_sum = loss_bridge_fut_sum + F.mse_loss(
                self.pure_to_fuse(
                    torch.cat(
                        [
                            F.layer_norm(mu_f.detach(), (self.cfg.dim_fast,)),
                            F.layer_norm(mu_s.detach(), (self.cfg.dim_slow,)),
                        ],
                        dim=-1,
                    )
                ),
                tgt_fast_fused_m.detach(),
            )

            if B >= 2:
                pdc_m = pair_difference_correlation(mu_f, tgt_fast_m)
                pdc_vals.append(float(pdc_m.detach()))
                loss_pdc_sum = loss_pdc_sum + (1.0 - pdc_m)

            par_m = self.pp_head(z_slow, z_fast, h_vec, events=batch["events"], event_mask=batch["event_mask"])
            pred_totals.append(par_m["total"])
            ll_m = self.pp_head.log_likelihood(
                par_m,
                lon=fut_m[..., 2],
                lat=fut_m[..., 1],
                dep=fut_m[..., 3],
                mag=fut_m[..., 4],
                mask=mask_m,
                horizon_days=h_vec,
                future_count=cnt_m,
                ht_scale=ht_m,
            )
            loss_pp_sum = loss_pp_sum + (-ll_m.mean() / (12.0 * math.sqrt(max(h_val / 7.0, 0.25))))
            # A4: Background-only Kostrov hinge [0.5, 1.6]
            m0_m = self.pp_head.implied_moment_rate_nm_yr(par_m, h_vec)
            bg_frac_m = (par_m["daily_bg"] * h_vec / par_m["total"].clamp_min(1e-6)).clamp(0.0, 1.0)
            m0_bg_m = (m0_m * bg_frac_m).mean()
            lr_bg_m = torch.log(m0_bg_m.clamp_min(1e12) / self.cfg.pp.target_moment_rate_nm_yr)
            loss_mom_sum = loss_mom_sum + (
                F.relu(math.log(0.5) - lr_bg_m).pow(2) + F.relu(lr_bg_m - math.log(1.6)).pow(2)
            )

        loss_bridge = 0.5 * (loss_bridge_0 + loss_bridge_fut_sum / n_mh)
        loss_pp = loss_pp_sum / n_mh
        loss_jepa = (loss_jepa_sum / n_mh) + 0.5 * loss_bridge + 0.25 * loss_fuse_align
        loss_pdc = loss_pdc_sum / n_mh
        loss_moment = loss_mom_sum / n_mh

        # Cross-horizon temporal additivity & EO-JEPA 2-step autoregressive latent rollout consistency
        loss_cons = z_fast.new_zeros(())
        loss_roll_jepa = z_fast.new_zeros(())
        if n_mh >= 2 and float(horizons_1d[-1]) > float(horizons_1d[0]) + 0.25:
            # Pick intermediate horizon (~7d if available, else index 0) for 2-stage rollout 0 -> h_mid -> h_last
            mid_idx = 1 if (n_mh >= 3 and float(horizons_1d[-1]) > float(horizons_1d[1]) + 0.25) else 0
            h_mid = float(horizons_1d[mid_idx])
            h_last = float(horizons_1d[-1])
            h_rem_vec = torch.full((B,), h_last - h_mid, dtype=z_fast.dtype, device=z_fast.device)
            mu_lon_anc = self.pp_head.mu_lon_param.detach()[None, :].expand(B, -1)
            mu_lat_anc = self.pp_head.mu_lat_param.detach()[None, :].expand(B, -1)
            # Exact continuous-time causal excitation of known pre-t0 events at t0 + h_mid
            ev_shifted_mid = batch["events"].clone()
            ev_shifted_mid[..., 0] = ev_shifted_mid[..., 0] + h_mid
            exc_k_mid = self.pp_head.compute_component_excitation(
                ev_shifted_mid, batch["event_mask"], mu_lon_anc, mu_lat_anc
            )
            # D3 fix: match Helmstetter 0.75 STAI relaxation slope used in rollout_latent_horizons!
            cascade_decay = (0.25 / (h_mid + 0.25)) ** 0.75
            z_pure_mid = F.layer_norm(pred_mu_fast_by_h[mid_idx], (self.cfg.dim_fast,))
            z_slow_mid = F.layer_norm(pred_mu_slow_by_h[mid_idx], (self.cfg.dim_slow,))
            z_fast_mid = self.pure_to_fuse(torch.cat([z_pure_mid, z_slow_mid], dim=-1))
            par_rem = self.pp_head(
                z_slow_mid,
                z_fast_mid,
                h_rem_vec,
                precomputed_exc_k=exc_k_mid,
            )
            sum_two_stage = (pred_totals[mid_idx] + par_rem["total"]).clamp_min(1e-4)
            direct_long = pred_totals[-1].clamp_min(1e-4)
            loss_cons = (torch.log(direct_long) - torch.log(sum_two_stage)).pow(2).mean()

            # EO-JEPA 2-step autoregressive latent rollout supervision + PDC anti-collapse at h_last
            with torch.no_grad():
                tgt_ev_last = batch["multi_target_events"][:, -1] if has_mh_tgt else batch["multi_future_events"][:, -1, :48, :]
                tgt_mk_last = batch["multi_target_mask"][:, -1] if has_mh_tgt else batch["multi_future_mask"][:, -1, :48]
                tgt_fast_last = self.encode_fast_pure(tgt_ev_last, tgt_mk_last, target=True)
            dmc_mid = (delta_mc * cascade_decay) if delta_mc is not None else None
            # D3 fix: causally relax exogenous_u at t0 + h_mid consistently with rollout_latent_horizons
            if exc is not None and exc.shape[-1] >= 8 and "issue_days" in batch:
                t_mid_phase = 2.0 * math.pi * ((batch["issue_days"].to(torch.float64) + h_mid) % 365.25) / 365.25
                e_05_mid = torch.log1p(torch.expm1(exc[:, 4].clamp_min(0.0)) * math.exp(-h_mid / 0.5))
                e_30_mid = torch.log1p(torch.expm1(exc[:, 7].clamp_min(0.0)) * math.exp(-h_mid / 30.0))
                exo_mid = torch.stack(
                    [
                        t_mid_phase.sin().to(z_fast.dtype),
                        t_mid_phase.cos().to(z_fast.dtype),
                        torch.tanh(0.25 * e_05_mid).to(z_fast.dtype),
                        torch.tanh(0.25 * e_30_mid).to(z_fast.dtype),
                    ],
                    dim=-1,
                )
            else:
                exo_mid = exo_u
            nll_roll2, mu_roll2, _ = self.asym_pred_fast.gaussian_nll(
                z_pure_mid, z_slow_mid.detach(), tgt_fast_last, h_rem_vec, delta_mc=dmc_mid, exogenous_u=exo_mid
            )
            loss_roll_jepa = 0.5 * nll_roll2 + (
                0.5 * pair_difference_correlation_loss(mu_roll2, tgt_fast_last) if B >= 2 else 0.0
            )

        loss_vicreg = (
            vicreg_anti_collapse_loss(z_fast)
            + 0.5 * vicreg_anti_collapse_loss(z_slow)
            + 0.5 * vicreg_anti_collapse_loss(z_pure_online)
        )
        if B >= 4 and self.cfg.sigreg_weight > 0:
            zf_c = z_fast - z_fast.mean(0, keepdim=True)
            zs_c = z_slow - z_slow.mean(0, keepdim=True)
            loss_sigreg = 0.5 * (
                sigreg_epps_pulley(zf_c, n_dirs=48, generator=generator)
                + sigreg_epps_pulley(zs_c, n_dirs=32, generator=generator)
            )
        else:
            loss_sigreg = z_fast.new_zeros(())

        loss_jepa_obj = loss_jepa + loss_roll_jepa
        alpha_jepa, grad_ratio = self._compute_jepa_grad_scale(loss_pp, loss_jepa_obj)
        total = (
            loss_pp
            + alpha_jepa * loss_jepa_obj
            + self.cfg.pdc_weight * loss_pdc
            + self.cfg.horizon_consistency_weight * loss_cons
            + self.cfg.moment_budget_weight * loss_moment
            + self.cfg.vicreg_weight * loss_vicreg
            + self.cfg.sigreg_weight * loss_sigreg
        )
        metrics = {
            "loss": float(total.detach()),
            "pp_nll": float(loss_pp.detach() * 12.0),
            "jepa_nll": float(loss_jepa.detach()),
            "jepa_grad_scale": float(alpha_jepa),
            "jepa_pp_grad_ratio": float(grad_ratio),
            "pdc": float(np.mean(pdc_vals)) if pdc_vals else 0.0,
            "horizon_consistency_pen": float(loss_cons.detach()),
            "moment_pen": float(loss_moment.detach()),
            "vicreg": float(loss_vicreg.detach()),
            "sigreg": float(loss_sigreg.detach()),
            "mean_pred_count": float(pred_totals[0].mean().detach()),
        }
        return total, metrics

    @torch.no_grad()
    def rollout_latent_horizons(
        self,
        batch: dict[str, torch.Tensor],
        step_horizons_days: list[float] | tuple[float, ...],
        exogenous_u_seq: list[torch.Tensor] | None = None,
        propagate_variance: bool = True,
    ) -> list[dict[str, torch.Tensor]]:
        """EO-JEPA (arXiv:2611.41220) exogenous-conditioned multi-step latent world-model rollout.

        Evolves ``(z_slow_k, z_fast_k)`` purely in latent space across ``k = 0 .. H-1``
        without generating noisy intermediate synthetic catalogs, decoding physical
        point-process intensities ``(total, r_disp, logw, beta)`` only at query steps,
        and propagating cumulative latent innovation variance into effective Negative-Binomial
        dispersion ``r_eff_k <= r_disp_k`` (arXiv:2609.36227 distributional rollout correction).
        """
        if not step_horizons_days:
            raise ValueError("step_horizons_days must be non-empty")
        was_training = self.training
        self.eval()
        try:
            exc = batch.get("excitation")
            z_slow, z_fast = self.encode(
                batch["events"], batch["event_mask"], batch["long_history"], exc
            )
            use_asym_roll = (
                self.cfg.use_tjepa_asymmetric
                and self.exo_pred_slow is not None
                and self.asym_pred_fast is not None
                and self.pure_to_fuse is not None
            )
            z_pure = (
                self.encode_fast_pure(batch["events"], batch["event_mask"], target=False)
                if use_asym_roll
                else z_fast
            )
            B = z_slow.shape[0]
            mu_lon_anc = self.pp_head.mu_lon_param.detach()[None, :].expand(B, -1)
            mu_lat_anc = self.pp_head.mu_lat_param.detach()[None, :].expand(B, -1)
            exc_k_0 = self.pp_head.compute_component_excitation(
                batch["events"], batch["event_mask"], mu_lon_anc, mu_lat_anc
            )
            delta_mc_0 = exc[:, 8:9] if (exc is not None and exc.shape[-1] >= 9) else z_fast.new_zeros((B, 1))
            issue_days = batch.get("issue_days")
            t_curr = (
                issue_days.to(torch.float64)
                if issue_days is not None
                else torch.zeros(B, dtype=torch.float64, device=z_fast.device)
            )

            cum_var_fast = z_fast.new_zeros((B, self.cfg.dim_fast))
            cum_var_slow = z_slow.new_zeros((B, self.cfg.dim_slow))
            elapsed_days = 0.0
            rollout_steps: list[dict[str, torch.Tensor]] = []

            for k_idx, dt_step in enumerate(step_horizons_days):
                dt_f = max(float(dt_step), 1e-3)
                h_vec = torch.full((B,), dt_f, dtype=z_fast.dtype, device=z_fast.device)
                # Exact continuous-time causal relaxation of pre-t0 event history at t0 + elapsed_days
                if elapsed_days > 0.0:
                    ev_shifted = batch["events"].clone()
                    ev_shifted[..., 0] = ev_shifted[..., 0] + elapsed_days
                    exc_k_curr = self.pp_head.compute_component_excitation(
                        ev_shifted, batch["event_mask"], mu_lon_anc, mu_lat_anc
                    )
                else:
                    exc_k_curr = exc_k_0

                par_k = dict(
                    self.pp_head(
                        z_slow,
                        z_fast,
                        h_vec,
                        precomputed_exc_k=exc_k_curr,
                    )
                )
                mean_lat_var = 0.5 * (cum_var_fast.mean(dim=-1) + cum_var_slow.mean(dim=-1))
                if propagate_variance and k_idx > 0:
                    # Gamma-Poisson / lognormal moment matching: latent innovation variance widens count tail (lowers r_eff)
                    r_base = par_k["r_disp"]
                    extra_rel_var = 0.35 * mean_lat_var.clamp(0.0, 4.0)
                    r_eff = (1.0 / ((1.0 / r_base) + extra_rel_var)).clamp(0.15, 250.0)
                    par_k["r_disp_nominal"] = r_base
                    par_k["r_disp"] = r_eff
                else:
                    par_k["r_disp_nominal"] = par_k["r_disp"]

                par_k["z_slow"] = z_slow
                par_k["z_fast"] = z_fast
                par_k["z_fast_pure"] = z_pure
                par_k["latent_epistemic_var"] = mean_lat_var
                par_k["step_index"] = torch.tensor(k_idx, device=z_fast.device)
                par_k["elapsed_days"] = torch.tensor(elapsed_days, dtype=torch.float32, device=z_fast.device)
                par_k["horizon_days"] = h_vec
                rollout_steps.append(par_k)

                # Advance latent state to step k_idx + 1 using exogenous forcing u_k (strictly exogenous, Invariant I1!)
                if k_idx + 1 < len(step_horizons_days):
                    if exogenous_u_seq is not None and k_idx < len(exogenous_u_seq):
                        exo_k = exogenous_u_seq[k_idx]
                    elif k_idx == 0 and "exogenous_u" in batch:
                        # D3 fix: use exact batch["exogenous_u"] at k=0 and causally decay excitation[:, [4, 7]] for k >= 1
                        exo_k = batch["exogenous_u"]
                    else:
                        phase = 2.0 * math.pi * ((t_curr + elapsed_days) % 365.25) / 365.25
                        if exc is not None and exc.shape[-1] >= 8:
                            e_05 = torch.log1p(torch.expm1(exc[:, 4].clamp_min(0.0)) * math.exp(-elapsed_days / 0.5))
                            e_30 = torch.log1p(torch.expm1(exc[:, 7].clamp_min(0.0)) * math.exp(-elapsed_days / 30.0))
                            s_imp = torch.tanh(0.25 * e_05)
                            l_imp = torch.tanh(0.25 * e_30)
                        else:
                            s_imp = torch.tanh(0.12 * torch.log1p(exc_k_curr.sum(dim=-1)))
                            l_imp = torch.tanh(0.08 * torch.log1p(exc_k_0.sum(dim=-1)) * ((30.0 / (elapsed_days + 30.0)) ** 0.5))
                        exo_k = torch.stack(
                            [
                                phase.sin().to(z_fast.dtype),
                                phase.cos().to(z_fast.dtype),
                                s_imp.to(z_fast.dtype),
                                l_imp.to(z_fast.dtype),
                            ],
                            dim=-1,
                        )
                    dmc_k = delta_mc_0 * (0.25 / (elapsed_days + 0.25)) ** 0.75
                    if use_asym_roll:
                        assert self.exo_pred_slow is not None and self.asym_pred_fast is not None and self.pure_to_fuse is not None
                        z_slow_next, ls_s = self.exo_pred_slow(z_slow, h_vec, exogenous_u=exo_k)
                        z_pure_next, ls_f = self.asym_pred_fast(
                            z_pure, z_slow.detach(), h_vec, delta_mc=dmc_k, exogenous_u=exo_k
                        )
                        z_slow = F.layer_norm(z_slow_next, (self.cfg.dim_slow,))
                        z_pure = F.layer_norm(z_pure_next, (self.cfg.dim_fast,))
                        z_fast = self.pure_to_fuse(torch.cat([z_pure, z_slow], dim=-1))
                    else:
                        z_slow_next, ls_s = self.pred_slow(z_slow, h_vec)
                        z_fast_next, ls_f = self.pred_fast(z_fast, h_vec)
                        z_slow = F.layer_norm(z_slow_next, (self.cfg.dim_slow,))
                        z_fast = F.layer_norm(z_fast_next, (self.cfg.dim_fast,))
                        z_pure = z_fast
                    cum_var_slow = 0.85 * cum_var_slow + torch.exp(2.0 * ls_s)
                    cum_var_fast = 0.85 * cum_var_fast + torch.exp(2.0 * ls_f)
                    elapsed_days += dt_f

            return rollout_steps
        finally:
            if was_training:
                self.train()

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
        was_training = self.training
        try:
            self.eval()
            tr_idx = np.asarray(train_indices, dtype=int)
            n_tr = len(tr_idx)
            d_s, d_f = self.cfg.dim_slow, self.cfg.dim_fast
            oof_mu = np.zeros(n_tr, dtype=np.float32)
            # A7 + F11 fix: strictly out-of-fold (oof_z, oof_exc) aligned into self's deployment coordinate basis
            # via block-orthogonal Procrustes rotations R_slow in O(d_slow), R_fast in O(d_fast) fit ONLY on trn_pos!
            oof_z = np.zeros((n_tr, d_s + d_f), dtype=np.float32)
            oof_exc = np.zeros(n_tr, dtype=np.float32)
            oof_y = np.array([float(cached_items[int(i)]["future_count"]) for i in tr_idx], dtype=np.float32)

            # Precompute self's reference latents on train_indices (never touches test set; each fold only reads trn_pos!)
            self_zs_chunks, self_zf_chunks = [], []
            with torch.no_grad():
                for batch_ref in DataLoader(
                    [{k: v for k, v in cached_items[int(i)].items() if not k.startswith("multi_")} for i in tr_idx],
                    batch_size=64,
                    shuffle=False,
                ):
                    par_ref = self.decode_intensity(batch_ref)
                    self_zs_chunks.append(par_ref["z_slow"].cpu().numpy().astype(np.float64))
                    self_zf_chunks.append(par_ref["z_fast"].cpu().numpy().astype(np.float64))
            self_zs_all = np.concatenate(self_zs_chunks, axis=0)
            self_zf_all = np.concatenate(self_zf_chunks, axis=0)

            def _orthogonal_procrustes(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
                u_mat, _, vt_mat = np.linalg.svd(src.T @ dst, full_matrices=False)
                return u_mat @ vt_mat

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
                trn_items_clean = [
                    {k: v for k, v in cached_items[i].items() if not k.startswith("multi_")}
                    for i in trn_sub_idx
                ]
                fold_loader = DataLoader(trn_items_clean, batch_size=32, shuffle=True)
                for _ in range(oof_epochs):
                    for batch in fold_loader:
                        loss_f, _ = fold_model.loss(batch)
                        opt_f.zero_grad()
                        loss_f.backward()
                        torch.nn.utils.clip_grad_norm_(fold_model.parameters(), 2.0)
                        opt_f.step()
                        fold_model.update_target_ema()

                fold_model.eval()
                fold_zs_trn, fold_zf_trn = [], []
                with torch.no_grad():
                    for batch_ft in DataLoader(trn_items_clean, batch_size=64, shuffle=False):
                        par_ft = fold_model.decode_intensity(batch_ft)
                        fold_zs_trn.append(par_ft["z_slow"].cpu().numpy().astype(np.float64))
                        fold_zf_trn.append(par_ft["z_fast"].cpu().numpy().astype(np.float64))
                R_slow = _orthogonal_procrustes(np.concatenate(fold_zs_trn, axis=0), self_zs_all[trn_pos])
                R_fast = _orthogonal_procrustes(np.concatenate(fold_zf_trn, axis=0), self_zf_all[trn_pos])

                preds_val, zs_val_list, zf_val_list, exc_val_list = [], [], [], []
                val_items_clean = [
                    {k: v for k, v in cached_items[i].items() if not k.startswith("multi_")}
                    for i in val_sub_idx
                ]
                with torch.no_grad():
                    for batch_v in DataLoader(val_items_clean, batch_size=64, shuffle=False):
                        par_v = fold_model.decode_intensity(batch_v)
                        preds_val.extend(par_v["total"].cpu().numpy().tolist())
                        zs_val_list.append(par_v["z_slow"].cpu().numpy().astype(np.float64) @ R_slow)
                        zf_val_list.append(par_v["z_fast"].cpu().numpy().astype(np.float64) @ R_fast)
                        exc_val_list.append(par_v["exc_k"].sum(dim=-1).cpu().numpy())
                oof_mu[val_pos] = np.asarray(preds_val, dtype=np.float32)
                oof_z[val_pos, :d_s] = np.concatenate(zs_val_list, axis=0).astype(np.float32)
                oof_z[val_pos, d_s:] = np.concatenate(zf_val_list, axis=0).astype(np.float32)
                oof_exc[val_pos] = np.concatenate(exc_val_list, axis=0).astype(np.float32)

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
            "procrustes_basis_aligned": True,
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
