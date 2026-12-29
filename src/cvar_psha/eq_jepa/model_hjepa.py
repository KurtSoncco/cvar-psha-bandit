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
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from cvar_psha.eq_jepa.catalog import EarthquakeEvent, RegionBounds
from cvar_psha.eq_jepa.model import EQJEPAConfig
from cvar_psha.eq_jepa.data import select_triggering_history
from cvar_psha.eq_jepa.model_pp import MmaxFloorMixin, _trunc_norm_logpdf, truncated_gr_logpdf, SQRT2
from cvar_psha.eq_jepa.model_v2 import (
    EventFeatureEmbedding,
    LongHistoryEncoderV2,
    sigreg_epps_pulley,
)

EPOCH_REF = datetime(2000, 1, 1, tzinfo=timezone.utc)
LN10 = math.log(10.0)
GAMMA_MOMENT = 1.5 * LN10  # M0(m) = 10^(1.5*m + 9.1) N*m


def _omori_pdf(s: torch.Tensor, c: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Normalized Omori-Utsu temporal density omega(s; c, p) = (p-1) c^(p-1) / (s+c)^p on s >= 0."""
    q = p - 1.0
    s_pos = s.clamp_min(0.0)
    return (q / c) * torch.exp(-p * torch.log1p(s_pos / c))


def _omori_cdf(s: torch.Tensor, c: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Exact Omori-Utsu CDF Omega(s; c, p) = 1 - (1 + s/c)^(-(p-1)) without cancellation."""
    q = p - 1.0
    s_pos = s.clamp_min(0.0)
    return -torch.expm1(-q * torch.log1p(s_pos / c))


def _omori_panel_moments(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form Omori moments on [a, b] (b >= a >= 0) with zero catastrophic cancellation.

    Returns
    -------
    i0 : int_a^b omega(s) ds = Omega(b) - Omega(a)
    i1_frac : int_a^b ((s - a) / (b - a)) omega(s) ds in [0, i0]
    """
    q = p - 1.0
    a_pos = a.clamp_min(0.0)
    b_pos = torch.maximum(b, a_pos)
    delta = b_pos - a_pos
    A = a_pos + c
    r = delta / A
    log1p_r = torch.log1p(r)
    pref = torch.exp(-q * torch.log(A / c))  # (c / (a + c))^(p - 1)

    i0 = pref * (-torch.expm1(-q * log1p_r))

    # Exact J(a, b) - A * I_0(a, b) = int_a^b (s - a) omega(s) ds
    # For small r < 1e-3, use exact 4-term Taylor expansion so (i1_rel / delta) never cancels!
    # int_0^r xi (1 + xi)^(-(q+1)) dxi = r^2 * (1/2 - (q+1)/3 r + (q+1)(q+2)/8 r^2 - (q+1)(q+2)(q+3)/30 r^3)
    # Wait: (s-a)/(b-a) * omega(s) ds = q * pref / r * [xi (1+xi)^(-(q+1)) dxi]
    # = q * pref * r * (1/2 - (q+1)/3 r + (q+1)(q+2)/8 r^2 - (q+1)(q+2)(q+3)/30 r^3)
    q1 = q + 1.0
    i1_frac_small = q * pref * r * (
        0.5
        - (q1 / 3.0) * r
        + (q1 * (q + 2.0) / 8.0) * r.pow(2)
        - (q1 * (q + 2.0) * (q + 3.0) / 30.0) * r.pow(3)
    )

    one_minus_q = 1.0 - q
    near_two = one_minus_q.abs() < 1e-4
    safe_omq = torch.where(near_two, torch.ones_like(one_minus_q), one_minus_q)
    # int_0^r (1 + xi)^(-q) dxi = expm1((1-q) log1p(r)) / (1-q)
    int_u_mq = torch.where(
        near_two,
        log1p_r * (1.0 + 0.5 * one_minus_q * log1p_r + (1.0 / 6.0) * (one_minus_q * log1p_r).pow(2)),
        torch.expm1(safe_omq * log1p_r) / safe_omq,
    )
    # J(a, b) = q * A * pref * int_u_mq; i1_rel / delta = (q * pref * int_u_mq - i0) / r
    safe_r = torch.where(r > 1e-3, r, torch.ones_like(r))
    i1_frac_large = (q * pref * int_u_mq - i0) / safe_r
    i1_frac = torch.where(r > 1e-3, i1_frac_large, i1_frac_small)
    i1_frac = torch.clamp(i1_frac, min=torch.zeros_like(i0), max=i0)
    return i0, i1_frac


def _solve_volterra_cascade_grid(
    n_branch: torch.Tensor,
    c: torch.Tensor,
    p: torch.Tensor,
    t_max: float,
    n_grid: int = 48,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve W(tau) = 1 + int_0^tau W(tau - u) * n * omega(u; c, p) du via product integration.

    Computes W(tau) = 1 + int_0^tau R_bar(v) dv on a log-spaced grid 0 = tau_0 < ... < tau_M = t_max
    using exact closed-form Omori moments (I_0, I_1) in float64 with full autograd support.
    """
    dev = n_branch.device
    n64 = n_branch.to(torch.float64)
    c64 = c.to(torch.float64)
    p64 = p.to(torch.float64)
    t_hi = max(float(t_max), 1.0)
    t_lo = min(5e-4, float(c64.detach().item()) * 0.05)
    t_lo = max(t_lo, 1e-6)
    n_pts = max(int(n_grid), 8)
    log_pts = torch.logspace(math.log10(t_lo), math.log10(t_hi), steps=n_pts, device=dev, dtype=torch.float64)
    tau = torch.cat([torch.zeros(1, device=dev, dtype=torch.float64), log_pts], dim=0)  # (M+1,)
    M = tau.shape[0] - 1

    # Solve strictly lower-triangular linear system W_i = 1 + sum_{k=1}^i (w_{k-1} a_{i,k} + w_k b_{i,k})
    # Change of variables v in [tau_{k-1}, tau_k] => s = tau_i - v in [tau_i - tau_k, tau_i - tau_{k-1}] = [A, B]
    # W(v) = W_{k-1} * (s - A)/h_k + W_k * (1 - (s - A)/h_k)
    W_list: list[torch.Tensor] = [torch.ones((), device=dev, dtype=torch.float64)]
    for i in range(1, M + 1):
        t_i = tau[i]
        a_vec = t_i - tau[1 : i + 1]   # (i,) >= 0
        b_vec = t_i - tau[0:i]         # (i,) > a_vec
        i0_vec, i1f_vec = _omori_panel_moments(a_vec, b_vec, c64, p64)
        # Coeff on W_{k-1} is n * i1f_vec; coeff on W_k is n * (i0_vec - i1f_vec)
        coef_lo = n64 * i1f_vec
        coef_hi = n64 * (i0_vec - i1f_vec)
        w_prev = torch.stack(W_list, dim=0)  # (i,) = [W_0, ..., W_{i-1}]
        rhs = 1.0 + (coef_lo * w_prev).sum()
        if i > 1:
            rhs = rhs + (coef_hi[:-1] * w_prev[1:]).sum()
        diag = (1.0 - coef_hi[-1]).clamp_min(1e-6)
        W_list.append(rhs / diag)

    W = torch.stack(W_list, dim=0)  # (M+1,)
    R_slope = (W[1:] - W[:-1]) / (tau[1:] - tau[:-1]).clamp_min(1e-12)  # (M,) exact piecewise-constant W'(v)
    return tau, W, R_slope


def _eval_W_at(s: torch.Tensor, tau: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Evaluate piecewise-linear W(s) on grid tau (exact inside [0, tau[-1]])."""
    s64 = s.to(torch.float64).clamp(min=0.0, max=float(tau[-1].item()))
    idx = torch.searchsorted(tau, s64, right=True) - 1
    idx = idx.clamp(0, tau.shape[0] - 2)
    t0 = tau[idx]
    t1 = tau[idx + 1]
    frac = (s64 - t0) / (t1 - t0).clamp_min(1e-12)
    return W[idx] + frac * (W[idx + 1] - W[idx])


def _eval_volterra_bg_integral(delta: torch.Tensor, tau: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Exact integral int_0^delta W(v) dv for piecewise-linear W on grid tau. Shape: delta (B,) -> (B,)."""
    d64 = delta.to(torch.float64).clamp(min=0.0, max=float(tau[-1].item()))
    # Panel integrals over [tau_k, tau_{k+1}]
    t0 = tau[:-1][None, :]  # (1, M)
    t1 = tau[1:][None, :]   # (1, M)
    w0 = W[:-1][None, :]
    w1 = W[1:][None, :]
    hi = torch.minimum(d64[:, None], t1)
    lo = torch.minimum(d64[:, None], t0)
    dh = (hi - lo).clamp_min(0.0)
    full_h = (t1 - t0).clamp_min(1e-12)
    w_hi = w0 + (w1 - w0) * (dh / full_h)
    return (0.5 * (w0 + w_hi) * dh).sum(dim=-1)


def _eval_volterra_psi(
    ages: torch.Tensor,
    delta: torch.Tensor,
    tau: torch.Tensor,
    W: torch.Tensor,
    c: torch.Tensor,
    p: torch.Tensor,
) -> torch.Tensor:
    """Exact integral Psi(a, delta) = int_0^delta W(v) omega(a + delta - v; c, p) dv.

    Integrates the Omori kernel analytically over each panel of piecewise-linear W(v).
    Shapes: ages (B, E), delta (B,) -> (B, E) in float64.
    """
    a64 = ages.to(torch.float64).clamp_min(0.0)
    d64 = delta.to(torch.float64).clamp(min=0.0, max=float(tau[-1].item()))
    c64 = c.to(torch.float64)
    p64 = p.to(torch.float64)

    # Panel endpoints [v0, v1] clipped to [0, delta]: shape (B, M)
    t0 = tau[:-1][None, :]          # (1, M)
    t1 = tau[1:][None, :]           # (1, M)
    w0 = W[:-1][None, :]            # (1, M)
    w1 = W[1:][None, :]             # (1, M)
    v_lo = torch.minimum(d64[:, None], t0)  # (B, M)
    v_hi = torch.minimum(d64[:, None], t1)  # (B, M)
    active = (v_hi > v_lo)                  # (B, M)
    dh = (v_hi - v_lo).clamp_min(0.0)
    full_h = (t1 - t0).clamp_min(1e-12)
    w_hi = w0 + (w1 - w0) * (dh / full_h)   # (B, M) exact W(v_hi)

    # For each (b, e, m): s = a + delta - v in [A, B] = [a + delta - v_hi, a + delta - v_lo]
    # Note: v = v_lo => s = B; v = v_hi => s = A.
    # Linear W(v) = w0 * (s - A)/(B - A) + w_hi * (1 - (s - A)/(B - A))
    A = a64[:, :, None] + (d64[:, None] - v_hi)[:, None, :]   # (B, E, M)
    B_end = a64[:, :, None] + (d64[:, None] - v_lo)[:, None, :]
    i0, i1f = _omori_panel_moments(A, B_end, c64, p64)
    panel_val = w0[:, None, :] * i1f + w_hi[:, None, :] * (i0 - i1f)
    panel_val = torch.where(active[:, None, :], panel_val, torch.zeros_like(panel_val))
    return panel_val.sum(dim=-1)  # (B, E)


def _eval_volterra_dpsi_ds(
    ages: torch.Tensor,
    s_eval: torch.Tensor,
    tau: torch.Tensor,
    R_slope: torch.Tensor,
    c: torch.Tensor,
    p: torch.Tensor,
) -> torch.Tensor:
    """Exact derivative d/ds Psi(a, s) = omega(a + s) + int_0^s W'(v) omega(a + s - v) dv.

    Exact to machine precision with respect to _eval_volterra_psi (Fundamental Theorem of Calculus).
    Shapes: ages (B, E), s_eval (B, S) -> (B, S, E) in float64.
    """
    a64 = ages.to(torch.float64).clamp_min(0.0)       # (B, E)
    s64 = s_eval.to(torch.float64).clamp(min=0.0, max=float(tau[-1].item()))  # (B, S)
    c64 = c.to(torch.float64)
    p64 = p.to(torch.float64)

    # Direct term: omega(a_j + s) -> (B, S, E)
    direct = _omori_pdf(a64[:, None, :] + s64[:, :, None], c64, p64)

    # Cascade term: sum_m R_m * [Omega(a + s - v_lo) - Omega(a + s - v_hi)]
    t0 = tau[:-1][None, None, :]  # (1, 1, M)
    t1 = tau[1:][None, None, :]   # (1, 1, M)
    v_lo = torch.minimum(s64[:, :, None], t0)  # (B, S, M)
    v_hi = torch.minimum(s64[:, :, None], t1)  # (B, S, M)
    active = v_hi > v_lo

    # Evaluate (B, S, E, M) in compact memory chunks over S if needed
    A = a64[:, None, :, None] + (s64[:, :, None] - v_hi)[:, :, None, :]
    B_end = a64[:, None, :, None] + (s64[:, :, None] - v_lo)[:, :, None, :]
    # Exact Omega(B) - Omega(A) without cancellation
    q = p64 - 1.0
    A_c = A.clamp_min(0.0) + c64
    r = (B_end - A).clamp_min(0.0) / A_c
    i0 = torch.exp(-q * torch.log(A_c / c64)) * (-torch.expm1(-q * torch.log1p(r)))
    cascade = (R_slope[None, None, None, :] * torch.where(active[:, :, None, :], i0, torch.zeros_like(i0))).sum(dim=-1)
    return direct + cascade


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


def _torch_pl_quadrant_mass(x: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Exact HKJ06 Eq. 17 power-law spatial kernel quadrant antiderivative in float64."""
    denom = (d * torch.sqrt(x * x + y * y + d * d)).clamp_min(1e-18)
    return (torch.sign(x) * torch.sign(y) / (2.0 * math.pi)) * torch.atan((x.abs() * y.abs()) / denom)


def _torch_pl_rect_mass(
    x1: torch.Tensor,
    x2: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Exact integral of HKJ06 power-law density f(r; d) over rectangle [x1, x2] x [y1, y2] (km)."""
    return (
        _torch_pl_quadrant_mass(x2, y2, d)
        - _torch_pl_quadrant_mass(x1, y2, d)
        - _torch_pl_quadrant_mass(x2, y1, d)
        + _torch_pl_quadrant_mass(x1, y1, d)
    ).clamp_min(0.0)


def _hkj06_d_km(mag: torch.Tensor, d0_km: float = 0.5, f_d: float = 0.006) -> torch.Tensor:
    """HKJ06 Eq. 19 rupture-scaled spatial regularization distance d(m) = d0 + f_d * 0.01 * 10^(0.5 m) km."""
    return d0_km + f_d * 0.01 * (10.0 ** (0.5 * mag))


class MultiScaleCatalogDataset(Dataset):
    """Leakage-safe multi-timescale dataset for undeclustered short-horizon forecasting."""

    EXCITATION_TAUS = (0.5, 2.0, 7.0, 30.0)
    EXCITATION_ALPHAS = (0.0, 0.6)
    REGIME_SCALES_DAYS = (3.0, 10.0, 30.0, 60.0, 120.0, 240.0)
    REGIME_N_LAT = 4
    REGIME_N_LON = 4
    REGIME_TARGET_DAYS = 28.0
    CELL_FIELD_DIM = 10
    CELL_TARGET_DIM = 4
    SEQ_CONTEXT_DIM = 6
    SEQ_TARGET_DIM = 3
    DISJOINT_MACRO_DAYS = 60.0
    DISJOINT_MACRO_K = 12
    DISJOINT_MACRO_DIM = 4
    DISJOINT_MESO_DAYS = 28.0
    DISJOINT_MESO_K = 13
    DISJOINT_MESO_DIM = 8
    DISJOINT_FAST_DAYS = 7.0
    DISJOINT_FAST_K = 6
    DISJOINT_FAST_DIM = 6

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
        parent_history_days: float = 365.0,
        max_parents: int = 2048,
        context_mag_min: float | None = None,
        enable_spatial_field_jepa: bool = False,
        enable_sequence_jepa: bool = False,
        n_grid_lat: int = 20,
        n_grid_lon: int = 22,
        true_ema_jepa_targets: bool = False,
        train_end_time: datetime | None = None,
        ssl_block_geometry: str = "legacy",
        causal_rolling_thin_days: float | None = None,
        ssl_target_mode: str = "raw_counts",
        backbone_etas: Any | None = None,
        catalog_start_time: datetime | None = None,
    ):
        if ssl_target_mode not in ("raw_counts", "backbone_residual"):
            raise ValueError(
                f"ssl_target_mode must be 'raw_counts' or 'backbone_residual', got {ssl_target_mode!r}"
            )
        self.ssl_target_mode = str(ssl_target_mode)
        self.backbone_etas = backbone_etas
        self.catalog_start_time = catalog_start_time
        self.catalog_start_days: float | None = (
            _dt_to_days(catalog_start_time) if catalog_start_time is not None else None
        )

        sorted_events = sorted(events, key=lambda ev: ev.time)
        if catalog_start_time is not None:
            sorted_events = [e for e in sorted_events if e.time >= catalog_start_time]
        self._backbone_events: list[EarthquakeEvent] = list(sorted_events)
        filtered = [
            e for e in sorted_events
            if (min_lat <= e.latitude <= max_lat
                and min_lon <= e.longitude <= max_lon
                and e.magnitude >= mag_min
                and -5.0 <= e.depth_km <= max_depth)
        ]
        self.n_total = len(filtered)
        self.min_lat = float(min_lat)
        self.max_lat = float(max_lat)
        self.min_lon = float(min_lon)
        self.max_lon = float(max_lon)
        self.max_depth = float(max_depth)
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
        self.parent_history_days = float(max(parent_history_days, history_days))
        self.max_parents = int(max(max_parents, max_events))

        self.enable_spatial_field_jepa = bool(enable_spatial_field_jepa)
        self.enable_sequence_jepa = bool(enable_sequence_jepa)
        self.true_ema_jepa_targets = bool(true_ema_jepa_targets)
        if ssl_block_geometry not in ("legacy", "disjoint_block_stack"):
            raise ValueError(f"ssl_block_geometry must be 'legacy' or 'disjoint_block_stack', got {ssl_block_geometry!r}")
        self.ssl_block_geometry = ssl_block_geometry
        # Accepted for API parity with ETASLiteBaseline; note disjoint_block_stack computes
        # within-block Empirical-Bayes gamma_blk strictly inside each [t_lo, t_hi) interval
        # rather than a multi-month external window so 0.0% cross-block overlap holds identically.
        self.causal_rolling_thin_days = (
            None if causal_rolling_thin_days is None else float(causal_rolling_thin_days)
        )
        self.train_end_days: float | None = (
            _dt_to_days(train_end_time) if train_end_time is not None else None
        )
        self.n_grid_lat = int(n_grid_lat)
        self.n_grid_lon = int(n_grid_lon)
        self.n_cells = self.n_grid_lat * self.n_grid_lon
        self.context_mag_min = (
            float(mag_min) if context_mag_min is None else min(float(context_mag_min), float(mag_min))
        )

        # Precompute strictly causal HKJ06 background innovation responsibilities phi_i in (0, 1]
        # and 4x4 coarse spatial zone indices so regime representations isolate non-ETAS immigration
        # and swarm shifts across 3-240 day timescales without aftershock contamination.
        self.zone_idx, self.bg_resp = self._precompute_causal_hkj06_innovations()

        self._disjoint_block_cache: dict[tuple[str, int, int], np.ndarray] = {}
        self._backbone_block_exp_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        if self.enable_spatial_field_jepa or self.enable_sequence_jepa or self.ssl_block_geometry == "disjoint_block_stack":
            self._init_multiscale_context_stream(sorted_events)
        if self.ssl_block_geometry == "disjoint_block_stack":
            lat_span = max(self.max_lat - self.min_lat, 1e-6)
            lon_span = max(self.max_lon - self.min_lon, 1e-6)
            if self.ctx_t.size > 0:
                iz_la = np.clip(
                    ((self.ctx_lat.astype(np.float64) - self.min_lat) / lat_span * self.REGIME_N_LAT).astype(np.int32),
                    0,
                    self.REGIME_N_LAT - 1,
                )
                iz_lo = np.clip(
                    ((self.ctx_lon.astype(np.float64) - self.min_lon) / lon_span * self.REGIME_N_LON).astype(np.int32),
                    0,
                    self.REGIME_N_LON - 1,
                )
                self._ctx_zone_idx = (iz_la * self.REGIME_N_LON + iz_lo).astype(np.int32)
            else:
                self._ctx_zone_idx = np.zeros(0, dtype=np.int32)
            cz_la = np.clip(
                ((self._cell_cy - self.min_lat) / lat_span * self.REGIME_N_LAT).astype(np.int32),
                0,
                self.REGIME_N_LAT - 1,
            )
            cz_lo = np.clip(
                ((self._cell_cx - self.min_lon) / lon_span * self.REGIME_N_LON).astype(np.int32),
                0,
                self.REGIME_N_LON - 1,
            )
            self._cell_zone_idx = (cz_la * self.REGIME_N_LON + cz_lo).astype(np.int32)
            dx_cc = (self._cell_cx[None, :] - self._cell_cx[:, None]) * (111.32 * self._cos_mid)
            dy_cc = (self._cell_cy[None, :] - self._cell_cy[:, None]) * 110.57
            r2_cc = dx_cc * dx_cc + dy_cc * dy_cc
            w_cc = np.where((r2_cc <= 28.0 ** 2) & (r2_cc >= 0.16), np.exp(-0.5 * r2_cc / (14.0 ** 2)), 0.0)
            self._q_w_cc = w_cc.astype(np.float64)
            self._q_wxx_cc = (w_cc * dx_cc * dx_cc).astype(np.float64)
            self._q_wyy_cc = (w_cc * dy_cc * dy_cc).astype(np.float64)
            self._q_wxy_cc = (w_cc * dx_cc * dy_cc).astype(np.float64)
            if self.backbone_etas is not None and getattr(self.backbone_etas, "mu_s", None) is not None:
                pm_b = np.asarray(self.backbone_etas.magnitude_bin_probs(), dtype=np.float64)
                self._backbone_bg_tgt_cell_day = (
                    float(self.backbone_etas.mu_s)
                    * np.asarray(self.backbone_etas.mu0, dtype=np.float64)
                    * float(pm_b.sum())
                )
                beta_b = float(self.backbone_etas.b) * LN10
                span_b = max(float(self.backbone_etas.m_max) - self.context_mag_min, 0.2)
                self._backbone_exp_dm = float(
                    (1.0 / max(beta_b, 1e-6)) - span_b / max(math.expm1(beta_b * span_b), 1e-12)
                )
            else:
                self._backbone_bg_tgt_cell_day = np.zeros(self.n_cells, dtype=np.float64)
                self._backbone_exp_dm = 0.434

    def _precompute_causal_hkj06_innovations(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.n_total
        n_zones = self.REGIME_N_LAT * self.REGIME_N_LON
        if n == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

        lat_span = max(self.max_lat - self.min_lat, 1e-6)
        lon_span = max(self.max_lon - self.min_lon, 1e-6)
        iz_lat = np.clip(
            ((self.lats.astype(np.float64) - self.min_lat) / lat_span * self.REGIME_N_LAT).astype(np.int32),
            0,
            self.REGIME_N_LAT - 1,
        )
        iz_lon = np.clip(
            ((self.lons.astype(np.float64) - self.min_lon) / lon_span * self.REGIME_N_LON).astype(np.int32),
            0,
            self.REGIME_N_LON - 1,
        )
        zone_idx = (iz_lat * self.REGIME_N_LON + iz_lon).astype(np.int32)

        mid_lat = 0.5 * (self.min_lat + self.max_lat)
        box_area_km2 = max(
            lon_span * 111.32 * math.cos(math.radians(mid_lat)) * lat_span * 110.57,
            100.0,
        )
        # Literature HKJ06 Table 1 constants (zero train/test parameter leakage)
        u_ref = 1.0 / box_area_km2
        k_ref = 0.10
        c0 = 0.0035
        p0 = 1.18
        q0 = p0 - 1.0

        t = self.t_days
        lat64 = self.lats.astype(np.float64)
        lon64 = self.lons.astype(np.float64)
        cos_lat = np.cos(np.radians(lat64))
        mag64 = self.mags.astype(np.float64)
        rho = 10.0 ** (0.8 * np.maximum(mag64 - self.mag_min, 0.0))
        d_par = 0.5 + 0.006 * 0.01 * (10.0 ** (0.5 * mag64))

        bg_resp = np.ones(n, dtype=np.float32)
        chunk = 512
        max_lookback_ev = 1024
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            p_start = int(np.searchsorted(t, t[s0] - 365.0, side="left"))
            if s1 - 1 <= p_start:
                continue
            pre_n = s0 - p_start
            if pre_n > max_lookback_ev:
                scores = mag64[p_start:s0] - 0.5 * np.log10(np.maximum(t[s0] - t[p_start:s0], 1e-3))
                keep_pre = np.sort(np.argpartition(scores, -max_lookback_ev)[-max_lookback_ev:]) + p_start
                par_idx = np.concatenate([keep_pre, np.arange(s0, s1, dtype=np.int64)])
            else:
                par_idx = np.arange(p_start, s1, dtype=np.int64)

            dt = t[s0:s1, None] - t[par_idx][None, :]  # (C, P)
            valid = (dt > 0.0) & (dt <= 365.0)
            if not np.any(valid):
                continue
            dt_safe = np.where(valid, dt, 1.0)
            om = np.where(valid, q0 * (c0 ** q0) / ((dt_safe + c0) ** p0), 0.0)
            dx = (lon64[s0:s1, None] - lon64[par_idx][None, :]) * 111.32 * cos_lat[par_idx][None, :]
            dy = (lat64[s0:s1, None] - lat64[par_idx][None, :]) * 110.57
            dp = d_par[par_idx][None, :]
            pl = dp / (2.0 * math.pi * ((dx * dx + dy * dy + dp * dp) ** 1.5))
            S_chunk = (rho[par_idx][None, :] * om * pl).sum(axis=1)
            bg_resp[s0:s1] = (u_ref / (u_ref + k_ref * S_chunk)).astype(np.float32)

        assert n_zones == 16
        return zone_idx, bg_resp

    def _compute_regime_slice(self, t_lo: float, t_hi: float) -> np.ndarray:
        """Compute 16-zone x 3-channel declustered background & triggered summary on [t_lo, t_hi)."""
        n_zones = self.REGIME_N_LAT * self.REGIME_N_LON
        out = np.zeros((n_zones, 3), dtype=np.float32)
        out[:, 1] = 0.0  # centered uniform share (1/16 - 1/16)
        a = int(np.searchsorted(self.t_days, t_lo, side="left"))
        b = int(np.searchsorted(self.t_days, t_hi, side="left"))
        dur = max(float(t_hi - t_lo), 1.0)
        if b <= a:
            return out
        z_sl = self.zone_idx[a:b]
        phi_sl = self.bg_resp[a:b].astype(np.float64)
        bg_g = np.bincount(z_sl, weights=phi_sl, minlength=n_zones)
        tr_g = np.bincount(z_sl, weights=1.0 - phi_sl, minlength=n_zones)
        out[:, 0] = np.log1p(n_zones * bg_g / dur).astype(np.float32)
        out[:, 1] = ((bg_g + 0.25) / (bg_g.sum() + 0.25 * n_zones) - (1.0 / n_zones)).astype(np.float32)
        out[:, 2] = np.log1p(n_zones * tr_g / dur).astype(np.float32)
        return out

    def _init_multiscale_context_stream(self, sorted_events: list[EarthquakeEvent]) -> None:
        """Build completeness-safe sub-threshold + target context stream and 24 km fault-corridor kernels."""
        ctx_ev = [
            e for e in sorted_events
            if (self.min_lat <= e.latitude <= self.max_lat
                and self.min_lon <= e.longitude <= self.max_lon
                and e.magnitude >= self.context_mag_min
                and -5.0 <= e.depth_km <= self.max_depth)
        ]
        self.ctx_t = np.array([_dt_to_days(e.time) for e in ctx_ev], dtype=np.float64)
        self.ctx_lat = np.array([e.latitude for e in ctx_ev], dtype=np.float32)
        self.ctx_lon = np.array([e.longitude for e in ctx_ev], dtype=np.float32)
        self.ctx_mag = np.array([e.magnitude for e in ctx_ev], dtype=np.float32)
        self.ctx_is_sub = self.ctx_mag < (self.mag_min - 1e-6)

        lat_span = max(self.max_lat - self.min_lat, 1e-6)
        lon_span = max(self.max_lon - self.min_lon, 1e-6)
        if len(ctx_ev) > 0:
            ila = np.clip(
                ((self.ctx_lat.astype(np.float64) - self.min_lat) / lat_span * self.n_grid_lat).astype(np.int32),
                0,
                self.n_grid_lat - 1,
            )
            ilo = np.clip(
                ((self.ctx_lon.astype(np.float64) - self.min_lon) / lon_span * self.n_grid_lon).astype(np.int32),
                0,
                self.n_grid_lon - 1,
            )
            self.ctx_cell = (ila * self.n_grid_lon + ilo).astype(np.int32)
        else:
            self.ctx_cell = np.zeros(0, dtype=np.int32)

        lat_e = np.linspace(self.min_lat, self.max_lat, self.n_grid_lat + 1)
        lon_e = np.linspace(self.min_lon, self.max_lon, self.n_grid_lon + 1)
        cy, cx = np.meshgrid(0.5 * (lat_e[:-1] + lat_e[1:]), 0.5 * (lon_e[:-1] + lon_e[1:]), indexing="ij")
        self._cell_cy = cy.ravel().astype(np.float64)
        self._cell_cx = cx.ravel().astype(np.float64)
        mid_lat = 0.5 * (self.min_lat + self.max_lat)
        self._cos_mid = math.cos(math.radians(mid_lat))
        dxc = (self._cell_cx[:, None] - self._cell_cx[None, :]) * (111.32 * self._cos_mid)
        dyc = (self._cell_cy[:, None] - self._cell_cy[None, :]) * 110.57
        r2c = dxc * dxc + dyc * dyc
        k24 = np.exp(-0.5 * r2c / (24.0 ** 2))
        self._K24 = (k24 / np.maximum(k24.sum(axis=1, keepdims=True), 1e-12)).astype(np.float64)
        k14 = np.exp(-0.5 * r2c / (14.0 ** 2))
        self._K14 = (k14 / np.maximum(k14.sum(axis=1, keepdims=True), 1e-12)).astype(np.float64)
        pl_sub = 1.0 / ((r2c + 1.44) ** 1.5)
        self._K_sub_pl = (pl_sub / np.maximum(pl_sub.sum(axis=0, keepdims=True), 1e-12)).astype(np.float64)

        # Map M >= mag_min declustered responsibilities into ctx stream; sub-threshold events use nearest M>=2.8 excitation
        self.ctx_bg_resp = np.ones(len(ctx_ev), dtype=np.float32)
        if self.n_total > 0 and len(ctx_ev) > 0:
            tgt_mask = ~self.ctx_is_sub
            if int(tgt_mask.sum()) == self.n_total:
                self.ctx_bg_resp[tgt_mask] = self.bg_resp
            if np.any(self.ctx_is_sub):
                sub_idx = np.flatnonzero(self.ctx_is_sub)
                # Fast causal check: suppress sub-threshold responsibility within 7d and same cell of M>=3.6 mainshock
                big_m = self.mags >= 3.6
                if np.any(big_m):
                    bt = self.t_days[big_m]
                    blat = self.lats[big_m].astype(np.float64)
                    blon = self.lons[big_m].astype(np.float64)
                    bmag = self.mags[big_m].astype(np.float64)
                    for s0 in range(0, sub_idx.size, 2048):
                        jj = sub_idx[s0 : s0 + 2048]
                        ts = self.ctx_t[jj]
                        p_hi = int(np.searchsorted(bt, ts[-1], side="right"))
                        p_lo = int(np.searchsorted(bt, ts[0] - 60.0, side="left"))
                        if p_hi <= p_lo:
                            continue
                        dt = ts[:, None] - bt[p_lo:p_hi][None, :]
                        val = (dt > 0.0) & (dt <= 60.0)
                        if not np.any(val):
                            continue
                        dx = (self.ctx_lon[jj][:, None] - blon[p_lo:p_hi][None, :]) * (111.32 * self._cos_mid)
                        dy = (self.ctx_lat[jj][:, None] - blat[p_lo:p_hi][None, :]) * 110.57
                        r2 = dx * dx + dy * dy
                        rad2 = (2.0 + 0.02 * (10.0 ** (0.5 * bmag[p_lo:p_hi])))[None, :] ** 2
                        in_as = val & (r2 <= 4.0 * rad2)
                        self.ctx_bg_resp[jj] = np.where(np.any(in_as, axis=1), 0.15, 1.0).astype(np.float32)

    def _compute_cell_field_and_sub_trig(
        self,
        t0: float,
        horizon: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute strictly causal (< t0) 20x22x10 cell field, post-t0 20x22x4 target, and exact sub-M2.8 Omori mass."""
        nc = self.n_cells
        ctx_feat = np.zeros((nc, self.CELL_FIELD_DIM), dtype=np.float32)
        tgt_feat = np.zeros((nc, self.CELL_TARGET_DIM), dtype=np.float32)
        sub_mass = np.zeros(nc, dtype=np.float32)
        if self.ctx_t.size == 0:
            return ctx_feat, tgt_feat, sub_mass

        i_t0 = int(np.searchsorted(self.ctx_t, t0, side="left"))
        inv_nc = 1.0 / float(nc)

        def _window_counts(days_back: float, sub_only: bool = False, declust: bool = False) -> tuple[np.ndarray, float]:
            i_lo = int(np.searchsorted(self.ctx_t, t0 - days_back, side="left"))
            if i_t0 <= i_lo:
                return np.zeros(nc, dtype=np.float64), max(days_back, 1.0)
            cs = self.ctx_cell[i_lo:i_t0]
            if sub_only:
                mk = self.ctx_is_sub[i_lo:i_t0]
                if not np.any(mk):
                    return np.zeros(nc, dtype=np.float64), max(days_back, 1.0)
                w = self.ctx_bg_resp[i_lo:i_t0][mk].astype(np.float64) if declust else None
                return np.bincount(cs[mk], weights=w, minlength=nc).astype(np.float64), max(days_back, 1.0)
            w = self.ctx_bg_resp[i_lo:i_t0].astype(np.float64) if declust else None
            return np.bincount(cs, weights=w, minlength=nc).astype(np.float64), max(days_back, 1.0)

        c_3y, d_3y = _window_counts(1095.0)
        c_90, d_90 = _window_counts(90.0)
        c_45_bg, d_45 = _window_counts(45.0, declust=True)
        c_120_bg, _ = _window_counts(120.0, declust=True)

        r_3y = self._K24 @ (c_3y / d_3y)
        r_90 = self._K24 @ (c_90 / d_90)
        r_45_bg = self._K24 @ (c_45_bg / d_45)

        sh_3y = self._K24 @ ((c_3y + 0.15) / (c_3y.sum() + 0.15 * nc))
        sh_90 = self._K24 @ ((c_90 + 0.08) / (c_90.sum() + 0.08 * nc))
        sh_120_bg = self._K24 @ ((c_120_bg + 0.10) / (c_120_bg.sum() + 0.10 * nc))

        ctx_feat[:, 0] = np.log1p(nc * r_3y).astype(np.float32)
        ctx_feat[:, 1] = (sh_3y - inv_nc).astype(np.float32)
        ctx_feat[:, 2] = np.log1p(nc * r_90).astype(np.float32)
        ctx_feat[:, 3] = (sh_90 - inv_nc).astype(np.float32)
        ctx_feat[:, 4] = np.log1p(nc * r_45_bg).astype(np.float32)
        ctx_feat[:, 5] = (sh_120_bg - inv_nc).astype(np.float32)

        # Sub-threshold channels (identically 0 when context_mag_min == mag_min, preserving C2-/C2+ exactness!)
        if self.context_mag_min < self.mag_min - 1e-6:
            c_sub_14, _ = _window_counts(14.0, sub_only=True)
            c_sub_3y, _ = _window_counts(1095.0, sub_only=True)
            r_sub_14 = self._K14 @ (c_sub_14 / 14.0)
            r_sub_3y = self._K24 @ (c_sub_3y / 1095.0)
            ctx_feat[:, 6] = np.log1p(np.maximum(r_sub_14 - 1.15 * r_sub_3y, 0.0) / (r_sub_3y + 0.003)).astype(np.float32)

            i_s60 = int(np.searchsorted(self.ctx_t, t0 - 60.0, side="left"))
            if i_t0 > i_s60:
                mk_s = self.ctx_is_sub[i_s60:i_t0]
                if np.any(mk_s):
                    ages_s = np.maximum(t0 - self.ctx_t[i_s60:i_t0][mk_s], 1e-5)
                    ms_s = self.ctx_mag[i_s60:i_t0][mk_s].astype(np.float64)
                    cs_s = self.ctx_cell[i_s60:i_t0][mk_s]
                    c0, q0 = 0.012, 0.16
                    pref = (c0 / (ages_s + c0)) ** q0
                    kap_s = 10.0 ** (0.78 * (ms_s - self.mag_min))
                    om_1d = pref * (1.0 - ((ages_s + c0) / (ages_s + 1.0 + c0)) ** q0)
                    om_7d = pref * (1.0 - ((ages_s + c0) / (ages_s + 7.0 + c0)) ** q0)
                    om_h = pref * (1.0 - ((ages_s + c0) / (ages_s + max(horizon, 1e-4) + c0)) ** q0)
                    b_1d = np.bincount(cs_s, weights=kap_s * om_1d, minlength=nc)
                    b_7d = np.bincount(cs_s, weights=kap_s * om_7d, minlength=nc)
                    b_h = np.bincount(cs_s, weights=kap_s * om_h, minlength=nc)
                    pot_1d = self._K_sub_pl @ b_1d
                    pot_7d = self._K_sub_pl @ b_7d
                    pot_h = self._K_sub_pl @ b_h
                    ctx_feat[:, 7] = np.log1p(12.0 * pot_1d).astype(np.float32)
                    ctx_feat[:, 8] = np.log1p(4.0 * pot_7d).astype(np.float32)
                    sub_mass = pot_h.astype(np.float32)

        # Causal 30-day local magnitude-excess shift (b-value / stress indicator)
        i_30 = int(np.searchsorted(self.ctx_t, t0 - 30.0, side="left"))
        if i_t0 > i_30:
            cs_30 = self.ctx_cell[i_30:i_t0]
            dm_30 = (self.ctx_mag[i_30:i_t0] - self.context_mag_min).astype(np.float64)
            cnt_30 = np.bincount(cs_30, minlength=nc).astype(np.float64)
            sum_30 = np.bincount(cs_30, weights=dm_30, minlength=nc).astype(np.float64)
            mean_global = float(dm_30.mean()) if dm_30.size > 0 else 0.434
            dm_shift = (sum_30 - cnt_30 * mean_global) / (cnt_30 + 4.0)
            ctx_feat[:, 9] = np.tanh(self._K24 @ dm_shift).astype(np.float32)

        # Strictly post-t0 [t0, t0 + span) self-supervised cell target (0% overlap with < t0!)
        j_7 = int(np.searchsorted(self.ctx_t, t0 + 7.0, side="left"))
        j_28 = int(np.searchsorted(self.ctx_t, t0 + max(horizon, 28.0), side="left"))
        dur_28 = max(horizon, 28.0)
        if j_7 > i_t0:
            cs_f7 = self.ctx_cell[i_t0:j_7]
            c_f7 = np.bincount(cs_f7, minlength=nc).astype(np.float64)
            tgt_feat[:, 0] = np.log1p(nc * (self._K24 @ (c_f7 / 7.0))).astype(np.float32)
            mk_t7 = ~self.ctx_is_sub[i_t0:j_7]
            if np.any(mk_t7):
                c_t7 = np.bincount(cs_f7[mk_t7], minlength=nc).astype(np.float64)
                tgt_feat[:, 3] = np.log1p(10.0 * (self._K14 @ (c_t7 / 7.0))).astype(np.float32)
        if j_28 > i_t0:
            cs_f28 = self.ctx_cell[i_t0:j_28]
            c_f28 = np.bincount(cs_f28, minlength=nc).astype(np.float64)
            w_bg28 = self.ctx_bg_resp[i_t0:j_28].astype(np.float64)
            c_bg28 = np.bincount(cs_f28, weights=w_bg28, minlength=nc).astype(np.float64)
            sh_f28 = self._K24 @ ((c_f28 + 0.10) / (c_f28.sum() + 0.10 * nc))
            sh_bg28 = self._K24 @ ((c_bg28 + 0.10) / (c_bg28.sum() + 0.10 * nc))
            tgt_feat[:, 1] = (sh_f28 - inv_nc).astype(np.float32)
            tgt_feat[:, 2] = (sh_bg28 - inv_nc).astype(np.float32)
            if j_7 <= i_t0:
                tgt_feat[:, 0] = np.log1p(nc * (self._K24 @ (c_f28 / dur_28))).astype(np.float32)
        return ctx_feat, tgt_feat, sub_mass

    def _compute_parent_sequence_features(
        self,
        t0: float,
        horizon: float,
        parent_tokens: np.ndarray,
        parent_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute strictly causal (< t0) sequence vitality & fault-strike quadrupole tokens + post-t0 SSL targets."""
        max_p = parent_tokens.shape[0]
        seq_ctx = np.zeros((max_p, self.SEQ_CONTEXT_DIM), dtype=np.float32)
        seq_tgt = np.zeros((max_p, self.SEQ_TARGET_DIM), dtype=np.float32)
        n_par = int(parent_mask.sum())
        if n_par == 0 or self.ctx_t.size == 0:
            return seq_ctx, seq_tgt

        # Focus on up to 96 most active/recent parents (sorted by triggering importance in parent_tokens)
        ages = parent_tokens[:n_par, 0].astype(np.float64)
        mags = parent_tokens[:n_par, 4].astype(np.float64)
        imp = mags - 1.15 * np.log10(ages + 0.02)
        if n_par > 96:
            act_idx = np.sort(np.argpartition(imp, -96)[-96:])
        else:
            act_idx = np.arange(n_par, dtype=np.int64)

        p_age = ages[act_idx]
        p_t = t0 - p_age
        p_lat = parent_tokens[act_idx, 1].astype(np.float64)
        p_lon = parent_tokens[act_idx, 2].astype(np.float64)
        p_mag = mags[act_idx]
        cos_p = np.cos(np.radians(p_lat))

        i_t0 = int(np.searchsorted(self.ctx_t, t0, side="left"))
        # 1) Recent 90-day causal context window for sequence vitality, migration, and active strike
        i_90 = int(np.searchsorted(self.ctx_t, t0 - 90.0, side="left"))
        # Also include up to 1024 recent 3-year local fault-trace events for pre-existing corridor strike alignment
        i_3y = max(int(np.searchsorted(self.ctx_t, t0 - 1095.0, side="left")), max(0, i_t0 - 2500))
        if i_t0 > i_3y:
            ct = self.ctx_t[i_3y:i_t0]
            clat = self.ctx_lat[i_3y:i_t0].astype(np.float64)
            clon = self.ctx_lon[i_3y:i_t0].astype(np.float64)
            csub = self.ctx_is_sub[i_3y:i_t0]

            dx = (clon[None, :] - p_lon[:, None]) * (111.32 * cos_p[:, None])  # (A, C)
            dy = (clat[None, :] - p_lat[:, None]) * 110.57
            r2 = dx * dx + dy * dy

            # Post-parent causal offspring within 22 km: t_parent < t_ctx < t0
            is_after_p = (ct[None, :] > p_t[:, None] + 1e-7) & (r2 <= 22.0 ** 2)
            n_obs_off = is_after_p.sum(axis=1).astype(np.float64)
            c0, q0 = 0.008, 0.16
            om_exp = 1.0 - (c0 / (np.maximum(p_age, 1e-5) + c0)) ** q0
            scale_sub = 10.0 ** (0.85 * max(self.mag_min - self.context_mag_min, 0.0))
            n_exp_off = 0.13 * scale_sub * (10.0 ** (0.78 * np.maximum(p_mag - self.mag_min, 0.0))) * om_exp
            eb_shrink = n_obs_off / (n_obs_off + 3.5)
            vital = eb_shrink * np.tanh(0.55 * (np.log1p(n_obs_off) - np.log1p(n_exp_off)))
            seq_ctx[act_idx, 0] = vital.astype(np.float32)

            if np.any(csub):
                rec_sub = (ct[None, :] >= t0 - 3.0) & csub[None, :] & (r2 <= 18.0 ** 2)
                seq_ctx[act_idx, 1] = np.log1p(rec_sub.sum(axis=1) / 3.0).astype(np.float32)

            # Fault-corridor & cluster quadrupole strike tensor (Q1 = conf*cos(2*theta), Q2 = conf*sin(2*theta))
            near_30 = (r2 <= 28.0 ** 2) & (r2 >= 0.25)
            w_str = np.where(near_30, np.exp(-0.5 * r2 / (14.0 ** 2)) * np.where(ct[None, :] >= t0 - 30.0, 3.0, 1.0), 0.0)
            w_sum = w_str.sum(axis=1)
            cxx = (w_str * dx * dx).sum(axis=1)
            cyy = (w_str * dy * dy).sum(axis=1)
            cxy = (w_str * dx * dy).sum(axis=1)
            tr_c = cxx + cyy + 6.0
            conf = np.where(w_sum >= 3.0, w_sum / (w_sum + 8.0), 0.0)
            seq_ctx[act_idx, 2] = (conf * (cxx - cyy) / tr_c).astype(np.float32)
            seq_ctx[act_idx, 3] = (conf * (2.0 * cxy) / tr_c).astype(np.float32)

            # Causal cluster centroid migration dipole
            w_mig = np.where(is_after_p, np.exp(-np.maximum(t0 - ct[None, :], 0.0) / 7.0), 0.0)
            wm_s = w_mig.sum(axis=1)
            sh_m = np.where(wm_s >= 2.0, wm_s / (wm_s + 4.0), 0.0)
            seq_ctx[act_idx, 4] = (sh_m * np.tanh(((w_mig * dx).sum(axis=1) / np.maximum(wm_s, 1.0)) / 10.0)).astype(np.float32)
            seq_ctx[act_idx, 5] = (sh_m * np.tanh(((w_mig * dy).sum(axis=1) / np.maximum(wm_s, 1.0)) / 10.0)).astype(np.float32)

        # 2) Post-t0 [t0, t0 + max(horizon, 7d)) sequence SSL target (strictly >= t0, zero leakage!)
        j_end = int(np.searchsorted(self.ctx_t, t0 + max(horizon, 7.0), side="left"))
        if j_end > i_t0:
            ft = self.ctx_t[i_t0:j_end]
            flat_f = self.ctx_lat[i_t0:j_end].astype(np.float64)
            flon_f = self.ctx_lon[i_t0:j_end].astype(np.float64)
            dxf = (flon_f[None, :] - p_lon[:, None]) * (111.32 * cos_p[:, None])
            dyf = (flat_f[None, :] - p_lat[:, None]) * 110.57
            r2f = dxf * dxf + dyf * dyf
            near_f = (r2f <= 28.0 ** 2)
            nf = near_f.sum(axis=1).astype(np.float64)
            seq_tgt[act_idx, 0] = np.log1p(nf).astype(np.float32)
            wf = np.where(near_f & (r2f >= 0.25), np.exp(-0.5 * r2f / (14.0 ** 2)), 0.0)
            wfs = wf.sum(axis=1)
            fxx = (wf * dxf * dxf).sum(axis=1)
            fyy = (wf * dyf * dyf).sum(axis=1)
            fxy = (wf * dxf * dyf).sum(axis=1)
            ftr = fxx + fyy + 6.0
            fconf = np.where(wfs >= 2.0, wfs / (wfs + 5.0), 0.0)
            seq_tgt[act_idx, 1] = (fconf * (fxx - fyy) / ftr).astype(np.float32)
            seq_tgt[act_idx, 2] = (fconf * (2.0 * fxy) / ftr).astype(np.float32)
        return seq_ctx, seq_tgt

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
        # Audit F04: over-budget histories keep the events with the largest expected
        # triggering contribution (mainshocks + most recent), not just the most recent.
        past_idx = i0 + select_triggering_history(t0 - self.t_days[i0:i1], self.mags[i0:i1], horizon, self.max_events)
        n_past = past_idx.size

        tokens = np.zeros((self.max_events, 5), dtype=np.float32)
        mask = np.zeros(self.max_events, dtype=bool)
        if n_past > 0:
            tokens[:n_past, 0] = (t0 - self.t_days[past_idx]).astype(np.float32)
            tokens[:n_past, 1] = self.lats[past_idx]
            tokens[:n_past, 2] = self.lons[past_idx]
            tokens[:n_past, 3] = self.depths[past_idx]
            tokens[:n_past, 4] = self.mags[past_idx]
            mask[:n_past] = True

        # Audit L0 F04 / §6.6: separate long-lookback parent buffer for Hawkes triggering sums
        # so the compact neural token budget (max_events=96/256) never truncates 55-70% of
        # triggered seismicity during large aftershock sequences.
        p0 = int(np.searchsorted(self.t_days, t0 - self.parent_history_days, side="left"))
        parent_idx = p0 + select_triggering_history(
            t0 - self.t_days[p0:i1], self.mags[p0:i1], horizon, self.max_parents
        )
        n_par = parent_idx.size
        parent_tokens = np.zeros((self.max_parents, 5), dtype=np.float32)
        parent_mask = np.zeros(self.max_parents, dtype=bool)
        if n_par > 0:
            parent_tokens[:n_par, 0] = (t0 - self.t_days[parent_idx]).astype(np.float32)
            parent_tokens[:n_par, 1] = self.lats[parent_idx]
            parent_tokens[:n_par, 2] = self.lons[parent_idx]
            parent_tokens[:n_par, 3] = self.depths[parent_idx]
            parent_tokens[:n_par, 4] = self.mags[parent_idx]
            parent_mask[:n_par] = True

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
                rng_sub = np.random.default_rng(abs(int(round(t0 * 1000.0)) + 17 * index + 1))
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
        tgt_idx = ti0 + select_triggering_history(t_tgt - self.t_days[ti0:ti1], self.mags[ti0:ti1], horizon, self.max_events)
        n_tgt = tgt_idx.size
        tgt_tokens = np.zeros((self.max_events, 5), dtype=np.float32)
        tgt_mask = np.zeros(self.max_events, dtype=bool)
        if n_tgt > 0:
            tgt_tokens[:n_tgt, 0] = (t_tgt - self.t_days[tgt_idx]).astype(np.float32)
            tgt_tokens[:n_tgt, 1] = self.lats[tgt_idx]
            tgt_tokens[:n_tgt, 2] = self.lons[tgt_idx]
            tgt_tokens[:n_tgt, 3] = self.depths[tgt_idx]
            tgt_tokens[:n_tgt, 4] = self.mags[tgt_idx]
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
        regime_context = np.stack(
            [self._compute_regime_slice(t0 - w, t0) for w in self.REGIME_SCALES_DAYS],
            axis=0,
        )  # (6, 16, 3), strictly causal < t0
        fut_reg_span = max(horizon, self.REGIME_TARGET_DAYS)
        regime_target = self._compute_regime_slice(t0, t0 + fut_reg_span)  # (16, 3), strictly >= t0 (0% overlap!)
        ht_scale = float(n_fut_true / max(n_fut, 1)) if n_fut_true > 0 else 1.0

        item_out = {
            "events": torch.from_numpy(tokens),
            "event_mask": torch.from_numpy(mask),
            "parent_events": torch.from_numpy(parent_tokens),
            "parent_mask": torch.from_numpy(parent_mask),
            "long_history": torch.from_numpy(long_hist),
            "excitation": torch.from_numpy(excitation),
            "regime_context": torch.from_numpy(regime_context),
            "regime_target": torch.from_numpy(regime_target),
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
        if self.enable_spatial_field_jepa:
            cf_ctx, cf_tgt, sub_m = self._compute_cell_field_and_sub_trig(t0, horizon)
            item_out["cell_field_context"] = torch.from_numpy(cf_ctx)
            item_out["cell_field_target"] = torch.from_numpy(cf_tgt)
            item_out["sub_trig_mass"] = torch.from_numpy(sub_m)
        if self.enable_sequence_jepa:
            sq_ctx, sq_tgt = self._compute_parent_sequence_features(t0, horizon, parent_tokens, mask_p := parent_mask)
            item_out["parent_seq_context"] = torch.from_numpy(sq_ctx)
            item_out["parent_seq_target"] = torch.from_numpy(sq_tgt)
        if self.true_ema_jepa_targets:
            t_reg_shift = t0 + max(horizon, self.REGIME_TARGET_DAYS)
            t_fast_shift = t0 + max(horizon, 7.0)
            valid_base = True if self.train_end_days is None else (t_tgt <= self.train_end_days + 1e-9)
            valid_reg = True if self.train_end_days is None else (t_reg_shift <= self.train_end_days + 1e-9)
            valid_fast = True if self.train_end_days is None else (t_fast_shift <= self.train_end_days + 1e-9)

            if not valid_base:
                item_out["target_events"] = torch.zeros_like(item_out["target_events"])
                item_out["target_mask"] = torch.zeros_like(item_out["target_mask"])
                item_out["future_long_history"] = torch.zeros_like(item_out["future_long_history"])
                item_out["future_excitation"] = torch.zeros_like(item_out["future_excitation"])

            if valid_reg:
                fut_reg_ctx = np.stack(
                    [self._compute_regime_slice(t_reg_shift - w, t_reg_shift) for w in self.REGIME_SCALES_DAYS],
                    axis=0,
                )
            else:
                fut_reg_ctx = np.zeros_like(regime_context)
            item_out["future_regime_context"] = torch.from_numpy(fut_reg_ctx)
            item_out["ssl_valid_base"] = torch.tensor(1.0 if valid_base else 0.0, dtype=torch.float32)
            item_out["ssl_valid_reg"] = torch.tensor(1.0 if valid_reg else 0.0, dtype=torch.float32)
            item_out["ssl_valid_fast"] = torch.tensor(1.0 if valid_fast else 0.0, dtype=torch.float32)

            if self.enable_spatial_field_jepa:
                if valid_fast:
                    fut_cf_ctx, _, _ = self._compute_cell_field_and_sub_trig(t_fast_shift, horizon)
                else:
                    fut_cf_ctx = np.zeros((self.n_cells, self.CELL_FIELD_DIM), dtype=np.float32)
                item_out["future_cell_field_context"] = torch.from_numpy(fut_cf_ctx)
                item_out.pop("cell_field_target", None)

            if self.enable_sequence_jepa:
                if valid_fast:
                    shifted_parents = parent_tokens.copy()
                    if n_par > 0:
                        shifted_parents[:n_par, 0] = shifted_parents[:n_par, 0] + float(t_fast_shift - t0)
                    fut_sq_ctx, _ = self._compute_parent_sequence_features(
                        t_fast_shift, horizon, shifted_parents, parent_mask
                    )
                else:
                    fut_sq_ctx = np.zeros((self.max_parents, self.SEQ_CONTEXT_DIM), dtype=np.float32)
                item_out["future_parent_seq_context"] = torch.from_numpy(fut_sq_ctx)
                item_out.pop("parent_seq_target", None)
            item_out.pop("regime_target", None)
        if self.ssl_block_geometry == "disjoint_block_stack":
            item_out.update(self.get_disjoint_window_item(index))
        return item_out

    def _within_block_m28_bg_resp(self, t_sl: np.ndarray, lat_sl: np.ndarray, lon_sl: np.ndarray, mag_sl: np.ndarray) -> np.ndarray:
        """Compute HKJ06 background responsibilities strictly from pairs INSIDE ``[t_lo, t_hi)``.

        Guarantees 0.0% dependence on any event outside ``[t_lo, t_hi)``.
        """
        n_m = t_sl.size
        if n_m <= 1:
            return np.ones(n_m, dtype=np.float64)
        lat_span = max(self.max_lat - self.min_lat, 1e-6)
        lon_span = max(self.max_lon - self.min_lon, 1e-6)
        box_area_km2 = max(lon_span * 111.32 * self._cos_mid * lat_span * 110.57, 100.0)
        u_ref = 1.0 / box_area_km2
        k_ref, c0, p0, q0 = 0.10, 0.0035, 1.18, 0.18
        rho = 10.0 ** (0.8 * np.maximum(mag_sl - self.mag_min, 0.0))
        d_par = 0.5 + 0.006 * 0.01 * (10.0 ** (0.5 * mag_sl))
        cos_l = np.cos(np.radians(lat_sl))
        phi = np.ones(n_m, dtype=np.float64)
        chunk = 256
        for s0 in range(0, n_m, chunk):
            s1 = min(n_m, s0 + chunk)
            if s1 <= 1:
                continue
            dt = t_sl[s0:s1, None] - t_sl[None, :s1]
            valid = dt > 0.0
            if not np.any(valid):
                continue
            dt_s = np.where(valid, dt, 1.0)
            om = np.where(valid, q0 * (c0 ** q0) / ((dt_s + c0) ** p0), 0.0)
            dx = (lon_sl[s0:s1, None] - lon_sl[None, :s1]) * (111.32 * cos_l[None, :s1])
            dy = (lat_sl[s0:s1, None] - lat_sl[None, :s1]) * 110.57
            dp = d_par[None, :s1]
            pl = dp / (2.0 * math.pi * ((dx * dx + dy * dy + dp * dp) ** 1.5))
            s_ch = (rho[None, :s1] * om * pl).sum(axis=1)
            phi[s0:s1] = u_ref / (u_ref + k_ref * s_ch)
        return phi

    def _cell_quadrupole_and_dipole_in_block(
        self,
        t_sl: np.ndarray,
        lat_sl: np.ndarray,
        lon_sl: np.ndarray,
        t_lo: float,
        t_hi: float,
        compute_dipole: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Compute local 28 km fault-strike quadrupole ``(Q1, Q2)`` and optional migration dipole strictly inside ``[t_lo, t_hi)``."""
        nc = self.n_cells
        q1 = np.zeros(nc, dtype=np.float32)
        q2 = np.zeros(nc, dtype=np.float32)
        mx = np.zeros(nc, dtype=np.float32) if compute_dipole else None
        my = np.zeros(nc, dtype=np.float32) if compute_dipole else None
        n_ev = t_sl.size
        if n_ev < 2:
            return q1, q2, mx, my
        if n_ev > 1200:
            stride = max(1, n_ev // 1200)
            t_sl = t_sl[::stride]
            lat_sl = lat_sl[::stride]
            lon_sl = lon_sl[::stride]
        dx = (lon_sl[None, :] - self._cell_cx[:, None]) * (111.32 * self._cos_mid)  # (nc, E)
        dy = (lat_sl[None, :] - self._cell_cy[:, None]) * 110.57
        r2 = dx * dx + dy * dy
        near = (r2 <= 28.0 ** 2) & (r2 >= 0.16)
        w = np.where(near, np.exp(-0.5 * r2 / (14.0 ** 2)), 0.0)
        ws = w.sum(axis=1)
        cxx = (w * dx * dx).sum(axis=1)
        cyy = (w * dy * dy).sum(axis=1)
        cxy = (w * dx * dy).sum(axis=1)
        tr = cxx + cyy + 6.0
        conf = np.where(ws >= 2.0, ws / (ws + 6.0), 0.0)
        q1 = (conf * (cxx - cyy) / tr).astype(np.float32)
        q2 = (conf * (2.0 * cxy) / tr).astype(np.float32)
        if compute_dipole and mx is not None and my is not None:
            mid_t = 0.5 * (t_lo + t_hi)
            is_late = (t_sl >= mid_t)[None, :]
            w_early = np.where(near & (~is_late), w, 0.0)
            w_late = np.where(near & is_late, w, 0.0)
            se = w_early.sum(axis=1)
            sl = w_late.sum(axis=1)
            both = (se >= 1.0) & (sl >= 1.0)
            xe = (w_early * dx).sum(axis=1) / np.maximum(se, 1.0)
            ye = (w_early * dy).sum(axis=1) / np.maximum(se, 1.0)
            xl = (w_late * dx).sum(axis=1) / np.maximum(sl, 1.0)
            yl = (w_late * dy).sum(axis=1) / np.maximum(sl, 1.0)
            m_conf = np.where(both, np.minimum(se, sl) / (np.minimum(se, sl) + 3.0), 0.0)
            mx = (m_conf * np.tanh((xl - xe) / 10.0)).astype(np.float32)
            my = (m_conf * np.tanh((yl - ye) / 10.0)).astype(np.float32)
        return q1, q2, mx, my

    def _expected_field_quadrupole(self, exp_tot_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute local 28 km quadrupole induced by isotropic backbone cell expectations ``exp_tot_c``."""
        ws = self._q_w_cc @ exp_tot_c
        cxx = self._q_wxx_cc @ exp_tot_c
        cyy = self._q_wyy_cc @ exp_tot_c
        cxy = self._q_wxy_cc @ exp_tot_c
        tr = cxx + cyy + 6.0
        conf = np.where(ws >= 2.0, ws / (ws + 6.0), 0.0)
        q1_e = (conf * (cxx - cyy) / tr).astype(np.float32)
        q2_e = (conf * (2.0 * cxy) / tr).astype(np.float32)
        return q1_e, q2_e

    def _ensure_backbone_block_expectations(self, indices: list[int] | None = None) -> None:
        """Batch-precompute causal backbone cell expectations for all unique disjoint block intervals."""
        if self.ssl_target_mode != "backbone_residual" or self.backbone_etas is None:
            return
        idxs = list(range(len(self))) if indices is None else [int(i) for i in indices]
        if not idxs:
            return
        specs = (
            ("macro", self.DISJOINT_MACRO_DAYS, self.DISJOINT_MACRO_K),
            ("meso", self.DISJOINT_MESO_DAYS, self.DISJOINT_MESO_K),
            ("fast", self.DISJOINT_FAST_DAYS, self.DISJOINT_FAST_K),
        )
        for scale, dur, k_blk in specs:
            missing: dict[int, float] = {}
            for idx in idxs:
                t0 = float(self.issue_days[idx])
                for k in range(k_blk):
                    t_lo = t0 - (k_blk - k) * dur
                    if self.catalog_start_days is not None and t_lo < self.catalog_start_days - 1e-9:
                        continue
                    k_lo = int(round(t_lo * 1e6))
                    if (scale, k_lo) not in self._backbone_block_exp_cache and k_lo not in missing:
                        missing[k_lo] = t_lo
                val_t = True if self.train_end_days is None else ((t0 + dur) <= self.train_end_days + 1e-9)
                if val_t and (self.catalog_start_days is None or t0 >= self.catalog_start_days - 1e-9):
                    k_t0 = int(round(t0 * 1e6))
                    if (scale, k_t0) not in self._backbone_block_exp_cache and k_t0 not in missing:
                        missing[k_t0] = t0
            if not missing:
                continue
            keys_sorted = sorted(missing.keys())
            t_arr = np.array([missing[k_i] for k_i in keys_sorted], dtype=np.float64)
            exp_tgt, exp_sub = self.backbone_etas.predict_block_expectations_fast(
                self._backbone_events,
                block_start_days=t_arr,
                block_dur_days=float(dur),
                t_ref=EPOCH_REF,
            )
            for row_m, k_i in enumerate(keys_sorted):
                self._backbone_block_exp_cache[(scale, k_i)] = (
                    np.asarray(exp_tgt[row_m], dtype=np.float64),
                    np.asarray(exp_sub[row_m], dtype=np.float64),
                )

    def _get_backbone_block_expectation(self, scale: str, t_lo: float, dur: float) -> tuple[np.ndarray, np.ndarray]:
        k_lo = int(round(t_lo * 1e6))
        hit = self._backbone_block_exp_cache.get((scale, k_lo))
        if hit is not None:
            return hit
        assert self.backbone_etas is not None
        exp_tgt, exp_sub = self.backbone_etas.predict_block_expectations_fast(
            self._backbone_events,
            block_start_days=np.array([t_lo], dtype=np.float64),
            block_dur_days=float(dur),
            t_ref=EPOCH_REF,
        )
        pair = (np.asarray(exp_tgt[0], dtype=np.float64), np.asarray(exp_sub[0], dtype=np.float64))
        self._backbone_block_exp_cache[(scale, k_lo)] = pair
        return pair

    def _extract_disjoint_block(self, scale: str, t_lo: float, t_hi: float) -> np.ndarray:
        """Extract single-block features strictly from events inside ``[t_lo, t_hi)`` (0.0% external overlap)."""
        nc = self.n_cells
        n_zones = self.REGIME_N_LAT * self.REGIME_N_LON
        if self.catalog_start_days is not None and t_lo < self.catalog_start_days - 1e-9:
            if scale == "macro":
                return np.zeros((n_zones, self.DISJOINT_MACRO_DIM), dtype=np.float32)
            if scale == "meso":
                return np.zeros((nc, self.DISJOINT_MESO_DIM), dtype=np.float32)
            if scale == "fast":
                return np.zeros((nc, self.DISJOINT_FAST_DIM), dtype=np.float32)
            raise ValueError(f"Unknown disjoint block scale {scale!r}")

        key = (scale, int(round(t_lo * 1e6)), int(round(t_hi * 1e6)))
        cached = self._disjoint_block_cache.get(key)
        if cached is not None:
            return cached

        dur = max(float(t_hi - t_lo), 1.0)
        inv_nc = 1.0 / float(nc)
        inv_nz = 1.0 / float(n_zones)

        i_lo = int(np.searchsorted(self.ctx_t, t_lo, side="left")) if self.ctx_t.size > 0 else 0
        i_hi = int(np.searchsorted(self.ctx_t, t_hi, side="left")) if self.ctx_t.size > 0 else 0

        if self.ssl_target_mode == "backbone_residual" and self.backbone_etas is not None:
            exp_tgt_c, exp_sub_c = self._get_backbone_block_expectation(scale, t_lo, dur)
            has_sub = self.context_mag_min < self.mag_min - 1e-6
            exp_tot_c = exp_tgt_c + (exp_sub_c if has_sub else 0.0)
            exp_bg_c = np.minimum(self._backbone_bg_tgt_cell_day * dur, exp_tgt_c)

            if scale == "macro":
                out = np.zeros((n_zones, self.DISJOINT_MACRO_DIM), dtype=np.float32)
                exp_tgt_z = np.bincount(self._cell_zone_idx, weights=exp_tgt_c, minlength=n_zones)
                exp_sub_z = np.bincount(self._cell_zone_idx, weights=exp_sub_c, minlength=n_zones)
                exp_bg_z = np.bincount(self._cell_zone_idx, weights=exp_bg_c, minlength=n_zones)
                exp_tr_z = np.maximum(exp_tgt_z - exp_bg_z, 0.0)
                obs_tgt_z = np.zeros(n_zones, dtype=np.float64)
                obs_tr_z = np.zeros(n_zones, dtype=np.float64)
                obs_sub_z = np.zeros(n_zones, dtype=np.float64)
                if i_hi > i_lo:
                    t_sl = self.ctx_t[i_lo:i_hi]
                    la_sl = self.ctx_lat[i_lo:i_hi].astype(np.float64)
                    lo_sl = self.ctx_lon[i_lo:i_hi].astype(np.float64)
                    mg_sl = self.ctx_mag[i_lo:i_hi].astype(np.float64)
                    sub_sl = self.ctx_is_sub[i_lo:i_hi]
                    z_sl = self._ctx_zone_idx[i_lo:i_hi]
                    m28_mk = ~sub_sl
                    if np.any(m28_mk):
                        phi_m28 = self._within_block_m28_bg_resp(
                            t_sl[m28_mk], la_sl[m28_mk], lo_sl[m28_mk], mg_sl[m28_mk]
                        )
                        z_m28 = z_sl[m28_mk]
                        obs_tgt_z = np.bincount(z_m28, minlength=n_zones).astype(np.float64)
                        obs_tr_z = np.bincount(z_m28, weights=1.0 - phi_m28, minlength=n_zones)
                    if np.any(sub_sl):
                        obs_sub_z = np.bincount(z_sl[sub_sl], minlength=n_zones).astype(np.float64)
                out[:, 0] = np.log((obs_tgt_z + 0.25) / (exp_tgt_z + 0.25)).astype(np.float32)
                sh_obs = (obs_tgt_z + 0.25) / (obs_tgt_z.sum() + 0.25 * n_zones)
                sh_exp = (exp_tgt_z + 0.25) / (exp_tgt_z.sum() + 0.25 * n_zones)
                out[:, 1] = (sh_obs - sh_exp).astype(np.float32)
                out[:, 2] = np.log((obs_tr_z + 0.25) / (exp_tr_z + 0.25)).astype(np.float32)
                if has_sub:
                    out[:, 3] = np.log((obs_sub_z + 0.50) / (exp_sub_z + 0.50)).astype(np.float32)
                else:
                    out[:, 3] = (2.0 * (np.sqrt(obs_tgt_z + 0.375) - np.sqrt(exp_tgt_z + 0.375))).astype(np.float32)
                self._disjoint_block_cache[key] = out
                return out

            if scale == "meso":
                out = np.zeros((nc, self.DISJOINT_MESO_DIM), dtype=np.float32)
                c_m28 = np.zeros(nc, dtype=np.float64)
                c_sub = np.zeros(nc, dtype=np.float64)
                c_bg = np.zeros(nc, dtype=np.float64)
                cnt_all = np.zeros(nc, dtype=np.float64)
                sum_dm = np.zeros(nc, dtype=np.float64)
                q1 = np.zeros(nc, dtype=np.float32)
                q2 = np.zeros(nc, dtype=np.float32)
                if i_hi > i_lo:
                    t_sl = self.ctx_t[i_lo:i_hi]
                    la_sl = self.ctx_lat[i_lo:i_hi].astype(np.float64)
                    lo_sl = self.ctx_lon[i_lo:i_hi].astype(np.float64)
                    mg_sl = self.ctx_mag[i_lo:i_hi].astype(np.float64)
                    sub_sl = self.ctx_is_sub[i_lo:i_hi]
                    c_sl = self.ctx_cell[i_lo:i_hi]
                    m28_mk = ~sub_sl
                    if np.any(m28_mk):
                        c_m28 = np.bincount(c_sl[m28_mk], minlength=nc).astype(np.float64)
                        phi_m28 = self._within_block_m28_bg_resp(
                            t_sl[m28_mk], la_sl[m28_mk], lo_sl[m28_mk], mg_sl[m28_mk]
                        )
                        c_bg = np.bincount(c_sl[m28_mk], weights=phi_m28, minlength=nc).astype(np.float64)
                    if np.any(sub_sl):
                        c_sub = np.bincount(c_sl[sub_sl], minlength=nc).astype(np.float64)
                    dm_all = mg_sl - self.context_mag_min
                    cnt_all = np.bincount(c_sl, minlength=nc).astype(np.float64)
                    sum_dm = np.bincount(c_sl, weights=dm_all, minlength=nc).astype(np.float64)
                    q1, q2, _, _ = self._cell_quadrupole_and_dipole_in_block(
                        t_sl, la_sl, lo_sl, t_lo, t_hi, compute_dipole=False
                    )
                c_tot = c_m28 + (c_sub if has_sub else 0.0)
                r_obs_24 = self._K24 @ c_tot
                r_exp_24 = self._K24 @ exp_tot_c
                out[:, 0] = np.log((r_obs_24 + 0.15) / (r_exp_24 + 0.15)).astype(np.float32)
                sh_diff = (c_tot + 0.10) / (c_tot.sum() + 0.10 * nc) - (exp_tot_c + 0.10) / (exp_tot_c.sum() + 0.10 * nc)
                out[:, 1] = (self._K24 @ sh_diff).astype(np.float32)
                out[:, 2] = np.log(((self._K24 @ c_bg) + 0.10) / ((self._K24 @ exp_bg_c) + 0.10)).astype(np.float32)
                out[:, 3] = np.log(((self._K14 @ c_m28) + 0.08) / ((self._K14 @ exp_tgt_c) + 0.08)).astype(np.float32)
                if has_sub:
                    out[:, 4] = np.log(((self._K14 @ c_sub) + 0.15) / ((self._K14 @ exp_sub_c) + 0.15)).astype(np.float32)
                out[:, 5] = np.tanh(self._K24 @ ((sum_dm - cnt_all * self._backbone_exp_dm) / (cnt_all + 4.0))).astype(
                    np.float32
                )
                q1_e, q2_e = self._expected_field_quadrupole(exp_tot_c)
                out[:, 6] = q1 - q1_e
                out[:, 7] = q2 - q2_e
                self._disjoint_block_cache[key] = out
                return out

            if scale == "fast":
                out = np.zeros((nc, self.DISJOINT_FAST_DIM), dtype=np.float32)
                c_m28 = np.zeros(nc, dtype=np.float64)
                c_sub = np.zeros(nc, dtype=np.float64)
                q1 = np.zeros(nc, dtype=np.float32)
                q2 = np.zeros(nc, dtype=np.float32)
                mx = np.zeros(nc, dtype=np.float32)
                my = np.zeros(nc, dtype=np.float32)
                if i_hi > i_lo:
                    t_sl = self.ctx_t[i_lo:i_hi]
                    la_sl = self.ctx_lat[i_lo:i_hi].astype(np.float64)
                    lo_sl = self.ctx_lon[i_lo:i_hi].astype(np.float64)
                    sub_sl = self.ctx_is_sub[i_lo:i_hi]
                    c_sl = self.ctx_cell[i_lo:i_hi]
                    m28_mk = ~sub_sl
                    if np.any(m28_mk):
                        c_m28 = np.bincount(c_sl[m28_mk], minlength=nc).astype(np.float64)
                    if np.any(sub_sl):
                        c_sub = np.bincount(c_sl[sub_sl], minlength=nc).astype(np.float64)
                    q1, q2, mx_o, my_o = self._cell_quadrupole_and_dipole_in_block(
                        t_sl, la_sl, lo_sl, t_lo, t_hi, compute_dipole=True
                    )
                    if mx_o is not None and my_o is not None:
                        mx, my = mx_o, my_o
                c_tot = c_m28 + (c_sub if has_sub else 0.0)
                r_obs_14 = self._K14 @ c_tot
                r_exp_14 = self._K14 @ exp_tot_c
                out[:, 0] = np.log((r_obs_14 + 0.08) / (r_exp_14 + 0.08)).astype(np.float32)
                if has_sub:
                    out[:, 1] = np.log(((self._K14 @ c_sub) + 0.10) / ((self._K14 @ exp_sub_c) + 0.10)).astype(np.float32)
                else:
                    out[:, 1] = (2.0 * (np.sqrt(r_obs_14 + 0.375) - np.sqrt(r_exp_14 + 0.375))).astype(np.float32)
                q1_e, q2_e = self._expected_field_quadrupole(exp_tot_c)
                out[:, 2] = q1 - q1_e
                out[:, 3] = q2 - q2_e
                out[:, 4] = mx
                out[:, 5] = my
                self._disjoint_block_cache[key] = out
                return out

            raise ValueError(f"Unknown disjoint block scale {scale!r}")

        if scale == "macro":
            out = np.zeros((n_zones, self.DISJOINT_MACRO_DIM), dtype=np.float32)
            if i_hi > i_lo:
                t_sl = self.ctx_t[i_lo:i_hi]
                la_sl = self.ctx_lat[i_lo:i_hi].astype(np.float64)
                lo_sl = self.ctx_lon[i_lo:i_hi].astype(np.float64)
                mg_sl = self.ctx_mag[i_lo:i_hi].astype(np.float64)
                sub_sl = self.ctx_is_sub[i_lo:i_hi]
                z_sl = self._ctx_zone_idx[i_lo:i_hi]
                m28_mk = ~sub_sl
                n_all = float(i_hi - i_lo)
                n_m28 = float(np.sum(m28_mk))
                r0 = 10.0 ** (-0.80 * max(self.mag_min - self.context_mag_min, 0.0))
                if self.context_mag_min < self.mag_min - 1e-6:
                    r_blk = np.clip((n_m28 + 12.0 * r0) / (n_all + 12.0), 1e-4, 1.0 - 1e-4)
                    gamma_blk = float(np.clip((r_blk * (1.0 - r0)) / (r0 * (1.0 - r_blk)), 0.20, 5.0))
                else:
                    gamma_blk = 1.0
                if np.any(m28_mk):
                    phi_m28 = self._within_block_m28_bg_resp(t_sl[m28_mk], la_sl[m28_mk], lo_sl[m28_mk], mg_sl[m28_mk])
                    z_m28 = z_sl[m28_mk]
                    bg_z = np.bincount(z_m28, weights=phi_m28, minlength=n_zones)
                    tr_z = np.bincount(z_m28, weights=1.0 - phi_m28, minlength=n_zones)
                    out[:, 0] = np.log1p(n_zones * bg_z / dur).astype(np.float32)
                    out[:, 1] = ((bg_z + 0.25) / (bg_z.sum() + 0.25 * n_zones) - inv_nz).astype(np.float32)
                    out[:, 2] = np.log1p(n_zones * tr_z / dur).astype(np.float32)
                if np.any(sub_sl):
                    sub_z = np.bincount(z_sl[sub_sl], minlength=n_zones).astype(np.float64)
                    out[:, 3] = np.log1p(n_zones * gamma_blk * sub_z / dur).astype(np.float32)
            self._disjoint_block_cache[key] = out
            return out

        if scale == "meso":
            out = np.zeros((nc, self.DISJOINT_MESO_DIM), dtype=np.float32)
            if i_hi > i_lo:
                t_sl = self.ctx_t[i_lo:i_hi]
                la_sl = self.ctx_lat[i_lo:i_hi].astype(np.float64)
                lo_sl = self.ctx_lon[i_lo:i_hi].astype(np.float64)
                mg_sl = self.ctx_mag[i_lo:i_hi].astype(np.float64)
                sub_sl = self.ctx_is_sub[i_lo:i_hi]
                c_sl = self.ctx_cell[i_lo:i_hi]
                m28_mk = ~sub_sl
                n_all = float(i_hi - i_lo)
                n_m28 = float(np.sum(m28_mk))
                if self.context_mag_min < self.mag_min - 1e-6:
                    r0 = 10.0 ** (-0.80 * max(self.mag_min - self.context_mag_min, 0.0))
                    r_blk = np.clip((n_m28 + 12.0 * r0) / (n_all + 12.0), 1e-4, 1.0 - 1e-4)
                    gamma_blk = float(np.clip((r_blk * (1.0 - r0)) / (r0 * (1.0 - r_blk)), 0.20, 5.0))
                else:
                    gamma_blk = 1.0
                c_m28 = np.bincount(c_sl[m28_mk], minlength=nc).astype(np.float64) if np.any(m28_mk) else np.zeros(nc, dtype=np.float64)
                c_sub = np.bincount(c_sl[sub_sl], minlength=nc).astype(np.float64) if np.any(sub_sl) else np.zeros(nc, dtype=np.float64)
                c_stab = c_m28 + gamma_blk * c_sub
                out[:, 0] = np.log1p(nc * (self._K24 @ (c_stab / dur))).astype(np.float32)
                out[:, 1] = ((self._K24 @ ((c_stab + 0.10) / (c_stab.sum() + 0.10 * nc))) - inv_nc).astype(np.float32)
                if np.any(m28_mk):
                    phi_m28 = self._within_block_m28_bg_resp(t_sl[m28_mk], la_sl[m28_mk], lo_sl[m28_mk], mg_sl[m28_mk])
                    c_bg = np.bincount(c_sl[m28_mk], weights=phi_m28, minlength=nc)
                    out[:, 2] = np.log1p(nc * (self._K24 @ (c_bg / dur))).astype(np.float32)
                    out[:, 3] = np.log1p(10.0 * (self._K14 @ (c_m28 / dur))).astype(np.float32)
                if np.any(sub_sl):
                    out[:, 4] = ((self._K14 @ ((c_sub + 0.08) / (c_sub.sum() + 0.08 * nc))) - inv_nc).astype(np.float32)
                dm_all = mg_sl - self.context_mag_min
                cnt_all = np.bincount(c_sl, minlength=nc).astype(np.float64)
                sum_dm = np.bincount(c_sl, weights=dm_all, minlength=nc).astype(np.float64)
                mean_dm = float(dm_all.mean()) if dm_all.size > 0 else 0.434
                out[:, 5] = np.tanh(self._K24 @ ((sum_dm - cnt_all * mean_dm) / (cnt_all + 4.0))).astype(np.float32)
                q1, q2, _, _ = self._cell_quadrupole_and_dipole_in_block(t_sl, la_sl, lo_sl, t_lo, t_hi, compute_dipole=False)
                out[:, 6] = q1
                out[:, 7] = q2
            self._disjoint_block_cache[key] = out
            return out

        if scale == "fast":
            out = np.zeros((nc, self.DISJOINT_FAST_DIM), dtype=np.float32)
            if i_hi > i_lo:
                t_sl = self.ctx_t[i_lo:i_hi]
                la_sl = self.ctx_lat[i_lo:i_hi].astype(np.float64)
                lo_sl = self.ctx_lon[i_lo:i_hi].astype(np.float64)
                sub_sl = self.ctx_is_sub[i_lo:i_hi]
                c_sl = self.ctx_cell[i_lo:i_hi]
                m28_mk = ~sub_sl
                n_all = float(i_hi - i_lo)
                n_m28 = float(np.sum(m28_mk))
                if self.context_mag_min < self.mag_min - 1e-6:
                    r0 = 10.0 ** (-0.80 * max(self.mag_min - self.context_mag_min, 0.0))
                    r_blk = np.clip((n_m28 + 12.0 * r0) / (n_all + 12.0), 1e-4, 1.0 - 1e-4)
                    gamma_blk = float(np.clip((r_blk * (1.0 - r0)) / (r0 * (1.0 - r_blk)), 0.20, 5.0))
                else:
                    gamma_blk = 1.0
                c_m28 = np.bincount(c_sl[m28_mk], minlength=nc).astype(np.float64) if np.any(m28_mk) else np.zeros(nc, dtype=np.float64)
                c_sub = np.bincount(c_sl[sub_sl], minlength=nc).astype(np.float64) if np.any(sub_sl) else np.zeros(nc, dtype=np.float64)
                c_stab = c_m28 + gamma_blk * c_sub
                out[:, 0] = np.log1p(nc * (self._K14 @ (c_stab / dur))).astype(np.float32)
                if np.any(sub_sl):
                    out[:, 1] = ((self._K14 @ ((c_sub + 0.05) / (c_sub.sum() + 0.05 * nc))) - inv_nc).astype(np.float32)
                q1, q2, mx, my = self._cell_quadrupole_and_dipole_in_block(t_sl, la_sl, lo_sl, t_lo, t_hi, compute_dipole=True)
                out[:, 2] = q1
                out[:, 3] = q2
                if mx is not None and my is not None:
                    out[:, 4] = mx
                    out[:, 5] = my
            self._disjoint_block_cache[key] = out
            return out

        raise ValueError(f"Unknown disjoint block scale {scale!r}")

    def get_disjoint_window_item(self, index: int) -> dict[str, torch.Tensor]:
        """Extract horizon-independent Disjoint-Block Causal Temporal JEPA tensors at ``issue_days[index]``.

        All ``K_l`` past blocks satisfy ``t < t0``, and each post-``t0`` EMA target block covers
        ``[t0, t0 + Delta_l)`` (0.0% temporal overlap with ``< t0``), masked to exact zeros whenever
        ``t0 + Delta_l > train_end_days``.
        """
        t0 = float(self.issue_days[index])
        d_mac, k_mac = self.DISJOINT_MACRO_DAYS, self.DISJOINT_MACRO_K
        d_mes, k_mes = self.DISJOINT_MESO_DAYS, self.DISJOINT_MESO_K
        d_fas, k_fas = self.DISJOINT_FAST_DAYS, self.DISJOINT_FAST_K

        mac_obs = np.array(
            [
                1.0 if (self.catalog_start_days is None or (t0 - (k_mac - k) * d_mac) >= self.catalog_start_days - 1e-9) else 0.0
                for k in range(k_mac)
            ],
            dtype=np.float32,
        )
        mes_obs = np.array(
            [
                1.0 if (self.catalog_start_days is None or (t0 - (k_mes - k) * d_mes) >= self.catalog_start_days - 1e-9) else 0.0
                for k in range(k_mes)
            ],
            dtype=np.float32,
        )
        fas_obs = np.array(
            [
                1.0 if (self.catalog_start_days is None or (t0 - (k_fas - k) * d_fas) >= self.catalog_start_days - 1e-9) else 0.0
                for k in range(k_fas)
            ],
            dtype=np.float32,
        )

        mac_past = np.stack(
            [self._extract_disjoint_block("macro", t0 - (k_mac - k) * d_mac, t0 - (k_mac - 1 - k) * d_mac) for k in range(k_mac)],
            axis=0,
        )
        mes_past = np.stack(
            [self._extract_disjoint_block("meso", t0 - (k_mes - k) * d_mes, t0 - (k_mes - 1 - k) * d_mes) for k in range(k_mes)],
            axis=0,
        )
        fas_past = np.stack(
            [self._extract_disjoint_block("fast", t0 - (k_fas - k) * d_fas, t0 - (k_fas - 1 - k) * d_fas) for k in range(k_fas)],
            axis=0,
        )

        val_mac = (
            (True if self.train_end_days is None else ((t0 + d_mac) <= self.train_end_days + 1e-9))
            and (self.catalog_start_days is None or t0 >= self.catalog_start_days - 1e-9)
        )
        val_mes = (
            (True if self.train_end_days is None else ((t0 + d_mes) <= self.train_end_days + 1e-9))
            and (self.catalog_start_days is None or t0 >= self.catalog_start_days - 1e-9)
        )
        val_fas = (
            (True if self.train_end_days is None else ((t0 + d_fas) <= self.train_end_days + 1e-9))
            and (self.catalog_start_days is None or t0 >= self.catalog_start_days - 1e-9)
        )

        mac_tgt = (
            self._extract_disjoint_block("macro", t0, t0 + d_mac)
            if val_mac
            else np.zeros((self.REGIME_N_LAT * self.REGIME_N_LON, self.DISJOINT_MACRO_DIM), dtype=np.float32)
        )
        mes_tgt = (
            self._extract_disjoint_block("meso", t0, t0 + d_mes)
            if val_mes
            else np.zeros((self.n_cells, self.DISJOINT_MESO_DIM), dtype=np.float32)
        )
        fas_tgt = (
            self._extract_disjoint_block("fast", t0, t0 + d_fas)
            if val_fas
            else np.zeros((self.n_cells, self.DISJOINT_FAST_DIM), dtype=np.float32)
        )
        return {
            "disjoint_macro_past": torch.from_numpy(mac_past),
            "disjoint_macro_obs_mask": torch.from_numpy(mac_obs),
            "disjoint_macro_target": torch.from_numpy(mac_tgt),
            "ssl_valid_macro": torch.tensor(1.0 if val_mac else 0.0, dtype=torch.float32),
            "disjoint_meso_past": torch.from_numpy(mes_past),
            "disjoint_meso_obs_mask": torch.from_numpy(mes_obs),
            "disjoint_meso_target": torch.from_numpy(mes_tgt),
            "ssl_valid_meso": torch.tensor(1.0 if val_mes else 0.0, dtype=torch.float32),
            "disjoint_fast_past": torch.from_numpy(fas_past),
            "disjoint_fast_obs_mask": torch.from_numpy(fas_obs),
            "disjoint_fast_target": torch.from_numpy(fas_tgt),
            "ssl_valid_fast": torch.tensor(1.0 if val_fas else 0.0, dtype=torch.float32),
            "issue_days": torch.tensor(t0, dtype=torch.float64),
        }

    def build_disjoint_ssl_tensors(self, indices: list[int] | None = None) -> dict[str, torch.Tensor]:
        """Pre-stack horizon-independent disjoint-block tensors once across ``indices`` for fast GPU reuse."""
        idxs = list(range(len(self))) if indices is None else [int(i) for i in indices]
        if not idxs:
            return {}
        self._ensure_backbone_block_expectations(idxs)
        rows = [self.get_disjoint_window_item(i) for i in idxs]
        return {k: torch.stack([r[k] for r in rows], dim=0) for k in rows[0]}


def observed_moment_rate_nm_yr(magnitudes, duration_years: float) -> float:
    """Observed seismic moment release rate sum 10^(1.5 M + 9.1) / duration (N m / yr)
    (Havskov 2010 Eq. 6.20, "Books/Seismology/2010 - Havskov - Routine Data Processing in
    Earthquake Seismology - With Sample Data, Exercises and Software.md#L1678-L1680").
    Pass the training-period magnitudes only (audit F25)."""
    m = np.asarray(magnitudes, dtype=np.float64)
    return float(np.sum(10.0 ** (1.5 * m + 9.1)) / float(duration_years))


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
    regime_dim: int = 4
    n_regime_zones: int = 16
    tectonic_floor_additive: bool = True
    enable_spatial_field_jepa: bool = False
    fast_sequence_jepa: bool = False
    stationary_sub_trig: bool = False
    s_bg_cap_override: float | None = None
    cell_jepa_dim: int = 6
    seq_jepa_dim: int = 4
    hkj06_d0_km: float = 0.5
    hkj06_fd: float = 0.006
    cascade_d_extra_km: float = 0.65
    # Audit F25: observed moment release of the *training* period only (2006-2018 of the
    # benchmark split, experiments/agentic_psha/config.yaml): sum 10^(1.5 M + 9.1) N m / 13 yr
    # over results/l0_l3/data/california_catalog_declustered_vetted.csv (M >= 2.8, this box,
    # undeclustered) = 7.70e18. The old 1.26e19 was a full-catalogue (2000-2024) figure that
    # includes the 2019-2024 test windows. Recompute with observed_moment_rate_nm_yr.
    target_moment_rate_nm_yr: float = 7.70e18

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


class AnisotropicPointProcessHead(MmaxFloorMixin, nn.Module):
    """Rotated full-covariance 2D Gaussian fault catalog + H-JEPA neural activation + truncated GR.

    Finetuned structural separation:
      - Fault geometry ``(mu_lon, mu_lat, log_sigma_maj, log_sigma_min, strike_theta, mu_dep, ls_dep)``
        represents stationary physical California fault segments (learned end-to-end by MLE
        without drifting out-of-distribution on extreme sequences; cell masses and the
        domain normaliser are integrated once per step, exactly in lon and with sub-sigma
        Gauss-Legendre panels in lat, see ``_rotated_cell_masses``).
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
        # Additive Hawkes/ETAS unified kernel parameters:
        #   - local_trig_gain -> explicit subcritical branching ratio n = 0.95 * sigmoid(local_trig_gain)
        #   - raw_alpha_etas  -> productivity exponent alpha in (0.45, 1.05)
        #   - raw_log_c       -> Omori time offset c in [0.005, 0.50] days (init ~0.05 d)
        #   - raw_p_omori     -> Omori decay exponent p in (1.05, 1.60) (init ~1.15)
        self.local_trig_gain = nn.Parameter(torch.tensor(-0.40))
        self.raw_alpha_etas = nn.Parameter(torch.tensor(-0.55))
        self.raw_log_c = nn.Parameter(torch.tensor(-1.35))
        self.raw_p_omori = nn.Parameter(torch.tensor(-1.50))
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
        self.register_buffer("mmax_obs", torch.tensor(self.MMAX_PRIOR_LO))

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

        # Cell masses of the rotated Gaussians (audit V10/F02). The longitude integral is
        # done in closed form (conditional normal CDF); the latitude integral uses
        # composite Gauss-Legendre with panels no wider than twice the smallest allowed
        # kernel width, so every feature of the integrand is resolved (see _rotated_cell_masses).
        n_pan = max(1, int(math.ceil(dlat / self.CELL_PANEL_DEG - 1e-9)))
        gl4_x, gl4_w = np.polynomial.legendre.leggauss(self.CELL_GL_ORDER)
        pan_edges = lat_edges[:-1, None] + dlat * np.arange(n_pan + 1)[None, :] / n_pan   # (n_lat, n_pan+1)
        pan_c = 0.5 * (pan_edges[:, :-1] + pan_edges[:, 1:])
        pan_h = 0.5 * dlat / n_pan
        y_nodes = (pan_c[:, :, None] + pan_h * gl4_x[None, None, :]).reshape(cfg.n_grid_lat, -1)
        y_w = np.broadcast_to(pan_h * gl4_w[None, None, :], (cfg.n_grid_lat, n_pan, len(gl4_w))).reshape(cfg.n_grid_lat, -1)
        self.register_buffer("cell_y_nodes", torch.tensor(y_nodes, dtype=torch.float64), persistent=False)
        self.register_buffer("cell_y_weights", torch.tensor(np.ascontiguousarray(y_w), dtype=torch.float64), persistent=False)
        self.register_buffer("cell_lon_edges", torch.tensor(lon_edges, dtype=torch.float64), persistent=False)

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

        # Decomposed Hawkes-Volterra + Low-Rank Bottlenecked Regime Modulation (H9 Fix).
        # Preserves exact RNG stream & legacy checkpoint compatibility when etas_decomposed_active=False.
        _rng_decomp = torch.get_rng_state()
        self.register_buffer("etas_decomposed_active", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("etas_mu_s0", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("etas_b0", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("etas_fg_blend", torch.tensor(0.06, dtype=torch.float32))
        self.register_buffer("cell_lat_edges", torch.tensor(lat_edges, dtype=torch.float64), persistent=False)

        # Smooth 4x4 Gaussian spatial basis over the (n_grid_lat x n_grid_lon) cells
        z_lat_c = np.linspace(cfg.min_lat + 0.125 * (cfg.max_lat - cfg.min_lat),
                              cfg.max_lat - 0.125 * (cfg.max_lat - cfg.min_lat), 4)
        z_lon_c = np.linspace(cfg.min_lon + 0.125 * (cfg.max_lon - cfg.min_lon),
                              cfg.max_lon - 0.125 * (cfg.max_lon - cfg.min_lon), 4)
        cy_grid, cx_grid = np.meshgrid(lat_c, lon_c, indexing="ij")
        cy_flat = cy_grid.reshape(-1)
        cx_flat = cx_grid.reshape(-1)
        zy_grid, zx_grid = np.meshgrid(z_lat_c, z_lon_c, indexing="ij")
        zy_flat = zy_grid.reshape(-1)
        zx_flat = zx_grid.reshape(-1)
        sig_lat = 0.28 * max(cfg.max_lat - cfg.min_lat, 1e-3)
        sig_lon = 0.28 * max(cfg.max_lon - cfg.min_lon, 1e-3)
        basis_raw = np.exp(
            -0.5 * (((cy_flat[:, None] - zy_flat[None, :]) / sig_lat) ** 2
                    + ((cx_flat[:, None] - zx_flat[None, :]) / sig_lon) ** 2)
        )
        basis_norm = basis_raw / np.maximum(basis_raw.sum(axis=1, keepdims=True), 1e-8)
        self.register_buffer("zone_basis", torch.tensor(basis_norm, dtype=torch.float32), persistent=False)
        self.register_buffer("cell_cy", torch.tensor(cy_flat, dtype=torch.float32), persistent=False)
        self.register_buffer("cell_cx", torch.tensor(cx_flat, dtype=torch.float32), persistent=False)
        # Fast 8-quantile x 12-azimuth polar quadrature nodes for continuous HKJ06 anisotropic normalizer Z_i
        u_q = (np.arange(8, dtype=np.float64) + 0.5) / 8.0
        r_mult_q = np.sqrt(1.0 / ((1.0 - u_q) ** 2) - 1.0)
        ang_q = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        rm_g, an_g = np.meshgrid(r_mult_q, ang_q, indexing="ij")
        self.register_buffer("polar_r_mult", torch.tensor(rm_g.ravel(), dtype=torch.float32), persistent=False)
        self.register_buffer("polar_cos", torch.tensor(np.cos(an_g).ravel(), dtype=torch.float32), persistent=False)
        self.register_buffer("polar_sin", torch.tensor(np.sin(an_g).ravel(), dtype=torch.float32), persistent=False)

        r_dim = cfg.regime_dim
        # Explicit stationary offsets (shared identically by full H-JEPA and constant-latent kernel)
        self.stat_bg_rate = nn.Parameter(torch.zeros(()))
        self.stat_seq_gain = nn.Parameter(torch.zeros(()))
        self.stat_bval = nn.Parameter(torch.zeros(()))
        self.stat_zone_logits = nn.Parameter(torch.zeros(cfg.n_regime_zones))
        self.stat_sub_trig_gain = nn.Parameter(torch.zeros(()))

        # Low-rank time-varying regime readout reading ONLY the dedicated un-inflated z_reg = z_slow[:, -r_dim:]
        self.regime_proj = nn.Linear(r_dim, r_dim, bias=False)
        self.bg_rate_res = nn.Linear(r_dim, 1, bias=False)
        self.bg_zone_res = nn.Linear(r_dim, cfg.n_regime_zones, bias=False)
        self.trig_gain_res = nn.Linear(r_dim, 1, bias=False)
        self.bval_res = nn.Linear(r_dim, 1, bias=False)

        # Next-Gen Track 1 (24 km Spatial-Field JEPA) & Track 2 (Sequence-Vitality + Strike-Anisotropy JEPA) readouts
        dc_dim = cfg.cell_jepa_dim
        ds_dim = cfg.seq_jepa_dim
        self.cell_proj = nn.Linear(dc_dim, dc_dim, bias=False)
        self.cell_bg_prop_res = nn.Linear(dc_dim, 1, bias=False)
        self.cell_bg_nuc_res = nn.Linear(dc_dim, 1, bias=False)
        self.cell_sub_trig_res = nn.Linear(dc_dim, 1, bias=False)
        self.cell_bval_res = nn.Linear(dc_dim, 1, bias=False)

        self.seq_proj = nn.Linear(ds_dim, ds_dim, bias=False)
        self.seq_vital_res = nn.Linear(ds_dim, 1, bias=False)
        self.seq_aniso_res = nn.Linear(ds_dim, 5, bias=False)

        with torch.no_grad():
            nn.init.eye_(self.regime_proj.weight)
            self.regime_proj.weight.mul_(0.5)
            nn.init.eye_(self.cell_proj.weight)
            self.cell_proj.weight.mul_(0.5)
            nn.init.eye_(self.seq_proj.weight)
            self.seq_proj.weight.mul_(0.5)
            for lin_mod in (
                self.bg_rate_res,
                self.bg_zone_res,
                self.trig_gain_res,
                self.bval_res,
                self.cell_bg_prop_res,
                self.cell_bg_nuc_res,
                self.cell_sub_trig_res,
                self.cell_bval_res,
                self.seq_vital_res,
                self.seq_aniso_res,
            ):
                lin_mod.weight.zero_()
        torch.set_rng_state(_rng_decomp)
        self._register_load_state_dict_pre_hook(self._fill_missing_decomposed_state)

    def _fill_missing_decomposed_state(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        own = self.state_dict()
        for k, v in own.items():
            fk = prefix + k
            if fk not in state_dict and (
                k.startswith("etas_")
                or k.startswith("stat_")
                or k.startswith("regime_proj.")
                or k.startswith("regime_bottleneck.")
                or k.startswith("bg_rate_res.")
                or k.startswith("bg_zone_res.")
                or k.startswith("trig_gain_res.")
                or k.startswith("bval_res.")
                or k.startswith("cell_proj.")
                or k.startswith("cell_bg_")
                or k.startswith("cell_sub_")
                or k.startswith("cell_bval_")
                or k.startswith("seq_proj.")
                or k.startswith("seq_vital_")
                or k.startswith("seq_aniso_")
            ):
                state_dict[fk] = v.clone()

    # mmax = max(6.8, observed max) + 1.5 * sigmoid(mmax_raw); see MmaxFloorMixin (audit V15/F05)
    MMAX_PRIOR_LO = 6.8
    MMAX_SPAN = 1.5
    SIGMA_MIN_DEG = 0.025  # smallest kernel width allowed by the ls_min clamp in forward()
    # Latitude panels of width <= 2 * SIGMA_MIN_DEG with 4-point GL: normaliser error
    # <= 2e-5 vs scipy's bivariate-normal CDF for sigma_min = 0.025 deg (tests/test_audit_fixes.py).
    CELL_PANEL_DEG = 2.0 * SIGMA_MIN_DEG
    CELL_GL_ORDER = 4

    def _rotated_cell_masses(
        self,
        mu_x: torch.Tensor,
        mu_y: torch.Tensor,
        ls_maj: torch.Tensor,
        ls_min: torch.Tensor,
        theta: torch.Tensor,
    ) -> torch.Tensor:
        """Probability mass of each rotated Gaussian (K,) in each grid cell -> (n_cells, K).

        With Sigma = R diag(s_maj^2, s_min^2) R^T, the mass of cell [x0,x1]x[y0,y1] is
            int_{y0}^{y1} N(y; mu_y, S_yy) [Phi((x1 - m(y))/s) - Phi((x0 - m(y))/s)] dy,
        m(y) = mu_x + S_xy/S_yy (y - mu_y), s^2 = s_maj^2 s_min^2 / S_yy (conditional
        normal). The inner integral is exact; every y-feature has width >= s_min, which
        the composite GL panels (width <= CELL_PANEL_DEG) resolve. Summed over the cells
        this is the exact domain normaliser required by Ogata 2006 Eq. 8 (int_A lambda).
        Computed in float64 with tail-safe CDF differences.
        """
        dt = torch.float64
        mx, my = mu_x.to(dt), mu_y.to(dt)
        v_maj, v_min = torch.exp(2.0 * ls_maj.to(dt)), torch.exp(2.0 * ls_min.to(dt))
        c, s = torch.cos(theta.to(dt)), torch.sin(theta.to(dt))
        s_yy = s * s * v_maj + c * c * v_min
        s_xy = c * s * (v_maj - v_min)
        slope = s_xy / s_yy
        s_cond = torch.sqrt(v_maj * v_min / s_yy)
        sd_y = torch.sqrt(s_yy)

        n_lat, n_lon = self.cfg.n_grid_lat, self.cfg.n_grid_lon
        y = self.cell_y_nodes.reshape(-1)                                   # (Y,)
        dy = y[:, None] - my[None, :]                                       # (Y, K)
        pdf_y = torch.exp(-0.5 * (dy / sd_y) ** 2) / (math.sqrt(2.0 * math.pi) * sd_y)
        m_cond = mx[None, :] + slope[None, :] * dy                          # (Y, K)
        t = (self.cell_lon_edges[None, :, None] - m_cond[:, None, :]) / s_cond  # (Y, E, K)
        e_pos = torch.special.erfc(t / SQRT2)    # 2 * (1 - Phi(t))
        e_neg = torch.special.erfc(-t / SQRT2)   # 2 * Phi(t)
        a_pos, b_pos = e_pos[:, :-1], e_pos[:, 1:]
        a_neg, b_neg = e_neg[:, :-1], e_neg[:, 1:]
        a_t, b_t = t[:, :-1], t[:, 1:]
        p_int = torch.where(
            a_t >= 0.0, 0.5 * (a_pos - b_pos),
            torch.where(b_t <= 0.0, 0.5 * (b_neg - a_neg), 1.0 - 0.5 * (b_pos + a_neg)),
        ).clamp_min(0.0)                                                    # (Y, n_lon, K)
        wy = (self.cell_y_weights.reshape(-1)[:, None] * pdf_y)             # (Y, K)
        contrib = p_int * wy[:, None, :]
        cells = contrib.view(n_lat, -1, n_lon, contrib.shape[-1]).sum(dim=1)  # (n_lat, n_lon, K)
        return cells.reshape(n_lat * n_lon, -1)

    def hawkes_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return unified subcritical Hawkes/ETAS kernel parameters ``(n_branch, alpha_etas, c_days, p_omori)``."""
        n_branch = 0.95 * torch.sigmoid(self.local_trig_gain)
        alpha_etas = 0.45 + 0.60 * torch.sigmoid(self.raw_alpha_etas)
        c_days = 0.001 + 0.499 * torch.sigmoid(self.raw_log_c)
        p_omori = 1.05 + 0.55 * torch.sigmoid(self.raw_p_omori)
        return n_branch, alpha_etas, c_days, p_omori

    @staticmethod
    def _psi_pos(x: torch.Tensor) -> torch.Tensor:
        """Zero-preserving non-negative activation: psi_+(0) == 0, psi_+(x) >= 0 everywhere, non-zero gradient for all x != 0."""
        return torch.where(x >= 0.0, x, torch.zeros_like(x)) + 0.04 * torch.log1p(x * x)

    @staticmethod
    def _aniso_tilt_factor(
        dx_km: torch.Tensor,
        dy_km: torch.Tensor,
        q1: torch.Tensor,
        q2: torch.Tensor,
        mx: torch.Tensor,
        my: torch.Tensor,
        r0_sq: float = 36.0,
    ) -> torch.Tensor:
        """Singularity-free quadrupole strike + migration dipole spatial tilt (exact 1.0 when q1=q2=mx=my=0)."""
        r2 = dx_km * dx_km + dy_km * dy_km + r0_sq
        rs = torch.sqrt(r2)
        quad = q1 * (dx_km * dx_km - dy_km * dy_km) / r2 + q2 * (2.0 * dx_km * dy_km) / r2
        dip = (mx * dx_km + my * dy_km) / rs
        return torch.exp((quad + dip).clamp(-3.5, 3.5))

    def _aniso_polar_normalizer(
        self,
        d_km: torch.Tensor,
        q12: torch.Tensor,
        mxy: torch.Tensor,
    ) -> torch.Tensor:
        """Fast 96-node inverse-CDF polar integral E_{HKJ06(d)}[Phi(dx, dy)] -> (B, E) (exact 1.0 at q12=mxy=0)."""
        r_pts = d_km[..., None] * self.polar_r_mult[None, None, :]  # (B, E, 96)
        dx_p = r_pts * self.polar_cos[None, None, :]
        dy_p = r_pts * self.polar_sin[None, None, :]
        phi_p = self._aniso_tilt_factor(
            dx_p, dy_p, q12[..., 0:1], q12[..., 1:2], mxy[..., 0:1], mxy[..., 1:2]
        )
        return phi_p.mean(dim=-1).clamp_min(1e-6)

    def _hkj06_parent_cell_masses(
        self,
        lat_p: torch.Tensor,
        lon_p: torch.Tensor,
        mag_p: torch.Tensor,
        mask_p: torch.Tensor,
        extra_d_km: float = 0.0,
        q12: torch.Tensor | None = None,
        mxy: torch.Tensor | None = None,
        ext_blend: torch.Tensor | None = None,
        return_norm: bool = False,
        precomputed_iso: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Exact HKJ06 Eq. 17/19 power-law cell probabilities F_i(c) -> (B, E, n_cells) with optional mass-conserving strike anisotropy."""
        dt = torch.float64
        B, E = lat_p.shape
        n_cells = self.cfg.n_grid_lat * self.cfg.n_grid_lon
        if B == 0 or E == 0:
            z_cells = lat_p.new_zeros((B, E, n_cells))
            return (z_cells, lat_p.new_ones((B, E))) if return_norm else z_cells
        if precomputed_iso is not None:
            iso_in = precomputed_iso[:, :E]
            if q12 is None or mxy is None:
                return (iso_in, lat_p.new_ones((B, E))) if return_norm else iso_in
            cos_la = torch.cos(torch.deg2rad(lat_p))
            dxc = (self.cell_cx[None, None, :] - lon_p[:, :, None]) * (111.32 * cos_la[:, :, None])
            dyc = (self.cell_cy[None, None, :] - lat_p[:, :, None]) * 110.57
            iso_sum = iso_in.sum(dim=-1, keepdim=True)
            if ext_blend is not None:
                eb = ext_blend[:, :E, None]
                d_ext = (9.0 + 0.032 * (10.0 ** (0.5 * mag_p.clamp_min(2.8))))[..., None] + float(extra_d_km)
                pl_ext = 1.0 / (((dxc * dxc + dyc * dyc) / (d_ext * d_ext) + 1.0) ** 1.5)
                pl_ext = pl_ext * (iso_sum / pl_ext.sum(dim=-1, keepdim=True).clamp_min(1e-12))
                base_mix = (1.0 - eb) * iso_in + eb * pl_ext
            else:
                base_mix = iso_in
            phi = self._aniso_tilt_factor(
                dxc, dyc, q12[:, :E, 0:1], q12[:, :E, 1:2], mxy[:, :E, 0:1], mxy[:, :E, 1:2]
            )
            tilted = base_mix * phi
            tilt_sum = tilted.sum(dim=-1, keepdim=True)
            z_norm = torch.where(iso_sum > 1e-12, tilt_sum / iso_sum.clamp_min(1e-12), torch.ones_like(iso_sum)).clamp_min(1e-6)
            out_fast = tilted / z_norm
            return (out_fast, z_norm.squeeze(-1)) if return_norm else out_fast
        chunks: list[torch.Tensor] = []
        norm_chunks: list[torch.Tensor] = []
        cx64 = self.cell_cx.to(dt)
        cy64 = self.cell_cy.to(dt)
        for b0 in range(0, B, 8):
            b1 = min(B, b0 + 8)
            la = lat_p[b0:b1].to(dt)
            lo = lon_p[b0:b1].to(dt)
            mg = mag_p[b0:b1].to(dt)
            mk = mask_p[b0:b1].to(dt)
            d = _hkj06_d_km(mg, self.cfg.hkj06_d0_km, self.cfg.hkj06_fd) + float(extra_d_km)
            cos_la = torch.cos(torch.deg2rad(la))
            xe = (self.cell_lon_edges[None, None, :] - lo[:, :, None]) * (111.32 * cos_la[:, :, None])
            ye = (self.cell_lat_edges[None, None, :] - la[:, :, None]) * 110.57
            G = _torch_pl_quadrant_mass(xe[:, :, None, :], ye[:, :, :, None], d[:, :, None, None])
            cells = (G[:, :, 1:, 1:] - G[:, :, :-1, 1:] - G[:, :, 1:, :-1] + G[:, :, :-1, :-1]).clamp_min(0.0)
            cells_flat = cells.reshape(b1 - b0, E, -1) * mk[..., None]
            if q12 is not None and mxy is not None:
                q_b = q12[b0:b1].to(dt)
                m_b = mxy[b0:b1].to(dt)
                iso_sum = cells_flat.sum(dim=-1, keepdim=True)
                dxc = (cx64[None, None, :] - lo[:, :, None]) * (111.32 * cos_la[:, :, None])
                dyc = (cy64[None, None, :] - la[:, :, None]) * 110.57
                if ext_blend is not None:
                    eb = ext_blend[b0:b1].to(dt)[..., None]  # (b, E, 1) in [0, 0.90], == 0 at u_seq = 0
                    d_ext = (9.0 + 0.032 * (10.0 ** (0.5 * mg.clamp_min(2.8))))[..., None] + float(extra_d_km)
                    pl_ext = 1.0 / (((dxc * dxc + dyc * dyc) / (d_ext * d_ext) + 1.0) ** 1.5)
                    pl_ext = pl_ext * (iso_sum / pl_ext.sum(dim=-1, keepdim=True).clamp_min(1e-15))
                    base_mix = (1.0 - eb) * cells_flat + eb * pl_ext
                else:
                    base_mix = cells_flat
                phi = self._aniso_tilt_factor(
                    dxc, dyc, q_b[..., 0:1], q_b[..., 1:2], m_b[..., 0:1], m_b[..., 1:2]
                )
                tilted = base_mix * phi
                tilt_sum = tilted.sum(dim=-1, keepdim=True)
                z_norm = torch.where(iso_sum > 1e-15, tilt_sum / iso_sum.clamp_min(1e-15), torch.ones_like(iso_sum)).clamp_min(1e-6)
                cells_flat = tilted / z_norm
                norm_chunks.append(z_norm.squeeze(-1).to(lat_p.dtype))
            else:
                norm_chunks.append(lat_p.new_ones((b1 - b0, E)))
            chunks.append(cells_flat.to(lat_p.dtype))
        out_cells = torch.cat(chunks, dim=0)
        if return_norm:
            return out_cells, torch.cat(norm_chunks, dim=0)
        return out_cells

    def _hkj06_parent_box_mass(
        self,
        lat_p: torch.Tensor,
        lon_p: torch.Tensor,
        mag_p: torch.Tensor,
        mask_p: torch.Tensor,
    ) -> torch.Tensor:
        """Exact 4-corner integral F_i(A) of HKJ06 spatial kernel over regional domain A -> (B, E)."""
        dt = torch.float64
        la = lat_p.to(dt)
        lo = lon_p.to(dt)
        mg = mag_p.to(dt)
        d = _hkj06_d_km(mg, self.cfg.hkj06_d0_km, self.cfg.hkj06_fd)
        cos_la = torch.cos(torch.deg2rad(la))
        x1 = (self.cfg.min_lon - lo) * (111.32 * cos_la)
        x2 = (self.cfg.max_lon - lo) * (111.32 * cos_la)
        y1 = (self.cfg.min_lat - la) * 110.57
        y2 = (self.cfg.max_lat - la) * 110.57
        box_m = _torch_pl_rect_mass(x1, x2, y1, y2, d) * mask_p.to(dt)
        return box_m.to(lat_p.dtype)

    @torch.no_grad()
    def fit_etas_anchor(
        self,
        cached_items: list[dict[str, torch.Tensor]],
        train_indices: list[int] | np.ndarray,
        smoothing: float = 0.10,
        force_isotropic: bool = False,
    ) -> dict[str, float]:
        """Fit training-only Zhuang-Ogata-HKJ06 stochastic-declustering EM anchor (zero test leakage).

        Recovers deduplicated training catalog events strictly from ``train_indices``, estimates
        stationary declustered background rate ``mu_s``, declustered cell map ``mu0_em``, GR ``b0``,
        and branching productivity ``k``, warm-starts the unified Hawkes-Volterra kernel at HKJ06,
        and enables ``etas_decomposed_active`` with zero-initialized residual regime gates.
        """
        c = self.cfg
        tr_idx = [int(i) for i in train_indices]
        if not tr_idx:
            return {}

        t_issues = np.array([float(cached_items[i]["issue_days"]) for i in tr_idx], dtype=np.float64)
        h_issues = np.array([float(cached_items[i]["horizon_days"]) for i in tr_idx], dtype=np.float64)
        t_min_tr = float(t_issues.min())
        t_max_tr = float((t_issues + h_issues).max())

        seen: dict[tuple[int, int, int, int], tuple[float, float, float, float]] = {}
        for idx in tr_idx:
            it = cached_items[idx]
            t0 = float(it["issue_days"])
            p_key = "parent_events" if "parent_events" in it else "events"
            m_key = "parent_mask" if "parent_mask" in it else "event_mask"
            pev = it[p_key].numpy()
            pmk = it[m_key].numpy()
            if pmk.any():
                for row in pev[pmk]:
                    ta = t0 - float(row[0])
                    la, lo, mg = float(row[1]), float(row[2]), float(row[4])
                    key = (int(round(ta * 8640.0)), int(round(la * 2000)), int(round(lo * 2000)), int(round(mg * 100)))
                    if key not in seen:
                        seen[key] = (ta, la, lo, mg)
            fev = it["future_events"].numpy()
            fmk = it["future_mask"].numpy()
            if fmk.any():
                for row in fev[fmk]:
                    ta = t0 + float(row[0])
                    if ta >= t_max_tr + 1e-9:
                        continue
                    la, lo, mg = float(row[1]), float(row[2]), float(row[4])
                    key = (int(round(ta * 8640.0)), int(round(la * 2000)), int(round(lo * 2000)), int(round(mg * 100)))
                    if key not in seen:
                        seen[key] = (ta, la, lo, mg)

        if len(seen) < 5:
            return {}

        arr = np.array(sorted(seen.values(), key=lambda x: x[0]), dtype=np.float64)
        t_all, lat_all, lon_all, mag_all = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        in_box = (
            (lat_all >= c.min_lat) & (lat_all <= c.max_lat)
            & (lon_all >= c.min_lon) & (lon_all <= c.max_lon)
            & (mag_all >= c.mag_min)
        )
        t_all, lat_all, lon_all, mag_all = t_all[in_box], lat_all[in_box], lon_all[in_box], mag_all[in_box]
        if t_all.size < 5:
            return {}
        tgt = (t_all >= t_min_tr) & (t_all < t_max_tr)
        idx_t = np.flatnonzero(tgt)
        if idx_t.size < 15:
            # Small-window fallback: include trailing pre-t_max_tr parent history strictly < t_max_tr
            t_min_tr = float(t_all.min())
            tgt = (t_all >= t_min_tr) & (t_all < t_max_tr)
            idx_t = np.flatnonzero(tgt)
            if idx_t.size < 5:
                return {}

        T_span = max(t_max_tr - t_min_tr, 1.0)
        n_cells = c.n_grid_lat * c.n_grid_lon
        i_la = np.clip(((lat_all - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).astype(int), 0, c.n_grid_lat - 1)
        i_lo = np.clip(((lon_all - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).astype(int), 0, c.n_grid_lon - 1)
        cell_all = i_la * c.n_grid_lon + i_lo

        lon_e = np.linspace(c.min_lon, c.max_lon, c.n_grid_lon + 1)
        lat_e = np.linspace(c.min_lat, c.max_lat, c.n_grid_lat + 1)
        ci_la, ci_lo = np.divmod(np.arange(n_cells), c.n_grid_lon)
        lat_c = 0.5 * (lat_e[ci_la] + lat_e[ci_la + 1])
        area_km2 = (lon_e[1] - lon_e[0]) * 111.32 * np.cos(np.radians(lat_c)) * (lat_e[1] - lat_e[0]) * 110.57

        alpha0, c0, p0 = 0.80, 0.0035, 1.18
        q0 = p0 - 1.0
        rho = 10.0 ** (alpha0 * np.maximum(mag_all - c.mag_min, 0.0))
        dd = c.hkj06_d0_km + c.hkj06_fd * 0.01 * (10.0 ** (0.5 * mag_all))
        cos_all = np.cos(np.radians(lat_all))

        S_tgt = np.zeros(idx_t.size, dtype=np.float64)
        for s0 in range(0, idx_t.size, 256):
            jj = idx_t[s0 : s0 + 256]
            p_hi = int(np.searchsorted(t_all, t_all[jj[-1]], side="left"))
            p_lo = int(np.searchsorted(t_all, t_all[jj[0]] - 365.0, side="left"))
            if p_hi <= p_lo:
                continue
            dt = t_all[jj][:, None] - t_all[p_lo:p_hi][None, :]
            valid = (dt > 0.0) & (dt <= 365.0)
            dt_s = np.where(valid, dt, 1.0)
            om = np.where(valid, q0 * (c0 ** q0) / ((dt_s + c0) ** p0), 0.0)
            dx = (lon_all[jj][:, None] - lon_all[p_lo:p_hi][None, :]) * 111.32 * cos_all[p_lo:p_hi][None, :]
            dy = (lat_all[jj][:, None] - lat_all[p_lo:p_hi][None, :]) * 110.57
            dp = dd[p_lo:p_hi][None, :]
            pl = dp / (2.0 * math.pi * ((dx * dx + dy * dy + dp * dp) ** 1.5))
            S_tgt[s0 : s0 + len(jj)] = (rho[p_lo:p_hi][None, :] * om * pl).sum(axis=1)

        # Exact 4-corner box mass F_i(A) and Omori window integral on [t_min_tr, t_max_tr)
        x1 = (c.min_lon - lon_all) * 111.32 * cos_all
        x2 = (c.max_lon - lon_all) * 111.32 * cos_all
        y1 = (c.min_lat - lat_all) * 110.57
        y2 = (c.max_lat - lat_all) * 110.57

        def _np_qd(xx, yy, d_v):
            return (np.sign(xx) * np.sign(yy) / (2.0 * math.pi)) * np.arctan(
                (np.abs(xx) * np.abs(yy)) / np.maximum(d_v * np.sqrt(xx * xx + yy * yy + d_v * d_v), 1e-18)
            )

        F_box = np.clip(_np_qd(x2, y2, dd) - _np_qd(x1, y2, dd) - _np_qd(x2, y1, dd) + _np_qd(x1, y1, dd), 0.0, 1.0)
        om_hi = 1.0 - (c0 / (np.maximum(t_max_tr - t_all, 0.0) + c0)) ** q0
        om_lo = 1.0 - (c0 / (np.maximum(t_min_tr - t_all, 0.0) + c0)) ** q0
        comp_k = max(float(np.sum(rho * np.maximum(om_hi - om_lo, 0.0) * F_box)), 1e-8)

        cell_t = cell_all[idx_t]
        mu0 = (np.bincount(cell_t, minlength=n_cells).astype(np.float64) + smoothing)
        mu0 /= mu0.sum()
        n_t = float(idx_t.size)
        mu_s = 0.5 * n_t / T_span
        k_hat = 0.5 * n_t / comp_k

        for _ in range(25):
            u_ev = mu0[cell_t] / area_km2[cell_t]
            bg_i = mu_s * u_ev
            tr_i = k_hat * S_tgt
            phi = bg_i / np.maximum(bg_i + tr_i, 1e-30)
            mu_s = max(float(phi.sum()) / T_span, 1e-4)
            k_hat = max(float(n_t - phi.sum()) / comp_k, 1e-5)
            # Stochastic-declustering EM update of background map mu0 (removes one-off sequence spikes!)
            mu0_em = np.bincount(cell_t, weights=phi, minlength=n_cells).astype(np.float64) + smoothing
            mu0 = mu0_em / mu0_em.sum()

        m_tgt = mag_all[idx_t]
        self.observe_magnitudes(torch.from_numpy(mag_all.astype(np.float32)), torch.ones(len(mag_all), dtype=torch.bool))
        mean_dm = max(float(m_tgt.mean() - c.mag_min), 0.15)
        b_hat = float(np.clip(math.log10(math.e) / mean_dm, 0.72, 1.25))
        mmax_curr = float(self.mmax().detach().cpu().item())
        beta_curr = torch.tensor([b_hat * LN10], dtype=torch.float32, device=self.local_trig_gain.device)
        kappa_bar = float(
            self.mean_productivity(
                torch.tensor(alpha0, device=beta_curr.device),
                beta_curr,
                torch.tensor(mmax_curr, device=beta_curr.device),
            ).item()
        )
        n_est = float(np.clip(k_hat * kappa_bar, 0.03, 0.90))

        def _inv_sig(y_val: float) -> float:
            yv = float(np.clip(y_val, 1e-4, 1.0 - 1e-4))
            return math.log(yv / (1.0 - yv))

        dev = self.local_trig_gain.device
        self.bg_cell_probs.copy_(torch.tensor(mu0, dtype=torch.float32, device=dev))
        self.etas_mu_s0.fill_(float(mu_s))
        self.etas_b0.fill_(float(b_hat))
        self.etas_fg_blend.fill_(0.45 if force_isotropic else 0.04)
        self.etas_decomposed_active.fill_(True)

        self.local_trig_gain.fill_(_inv_sig(n_est / 0.95))
        self.raw_alpha_etas.fill_(_inv_sig((alpha0 - 0.45) / 0.60))
        self.raw_log_c.fill_(_inv_sig((c0 - 0.001) / 0.499))
        self.raw_p_omori.fill_(_inv_sig((p0 - 1.05) / 0.55))

        self.stat_bg_rate.zero_()
        self.stat_seq_gain.zero_()
        self.stat_bval.zero_()
        self.stat_zone_logits.zero_()
        nn.init.eye_(self.regime_proj.weight)
        self.regime_proj.weight.mul_(0.5)
        for lin_mod in (self.bg_rate_res, self.bg_zone_res, self.trig_gain_res, self.bval_res):
            lin_mod.weight.zero_()

        return {
            "mu_s0": float(mu_s),
            "k_hat": float(k_hat),
            "n_branch": n_est,
            "b_hat": b_hat,
            "n_train_events": int(idx_t.size),
            "T_days": float(T_span),
        }

    def mean_productivity(
        self,
        alpha_etas: torch.Tensor,
        beta: torch.Tensor,
        mmax: torch.Tensor,
    ) -> torch.Tensor:
        """Exact truncated Gutenberg-Richter mean productivity ``E[10^(alpha*(M - m0))]`` (T1-1).

        Handles the ``alpha * ln(10) >= beta`` regime cleanly via the upper truncation ``mmax``
        so the branching ratio ``n = K_eff * E[kappa(M)]`` stays strictly subcritical (< 0.95).
        """
        m0 = self.cfg.mag_min
        dm = (mmax - m0).clamp_min(0.1)
        norm = (1.0 - torch.exp(-beta * dm)).clamp_min(1e-8)
        d = alpha_etas * LN10 - beta
        z = d * dm
        small = z.abs() < 1e-4
        safe_d = torch.where(small, torch.ones_like(d), d)
        integral = torch.where(
            small,
            dm * (1.0 + 0.5 * z + (1.0 / 6.0) * z.pow(2)),
            torch.expm1(z.clamp(-60.0, 60.0)) / safe_d,
        )
        return (beta / norm) * integral.clamp_min(1e-8)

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
        if event_mask.ndim == 2 and event_mask.shape[1] > 1:
            m_act = max(1, int(event_mask.sum(dim=-1).max().item()))
            if m_act < event_mask.shape[1]:
                events = events[:, :m_act]
                event_mask = event_mask[:, :m_act]
        dt = events[..., 0].clamp_min(0.0)                         # (B, E) days ago
        lat = events[..., 1]
        lon = events[..., 2]
        mag = events[..., 4]
        # Unified Omori-Utsu temporal density * productivity 10^(alpha*(M - m0)) * Gaussian spatial kernel (~35 km)
        _, alpha_etas, c_days, p_omori = self.hawkes_params()
        dm_max = float((self.mmax().detach() - self.cfg.mag_min).clamp_min(0.5).item())
        temp_prod = (10.0 ** (alpha_etas * (mag - self.cfg.mag_min).clamp(0.0, dm_max))) * _omori_pdf(dt, c_days, p_omori)
        temp_prod = temp_prod * event_mask.float()                 # (B, E)
        d2_deg = (lon[..., None] - mu_lon[:, None, :]).pow(2) * 0.68 + (lat[..., None] - mu_lat[:, None, :]).pow(2)
        spatial_k = torch.exp(-0.5 * d2_deg / (0.32 ** 2))         # (B, E, K)
        exc_k = (temp_prod[..., None] * spatial_k).sum(dim=1)      # (B, K)
        return exc_k

    def _compute_volterra_counts(
        self,
        mu_bg: torch.Tensor,
        horizon_days: torch.Tensor,
        beta: torch.Tensor,
        events: torch.Tensor | None,
        event_mask: torch.Tensor | None,
        n_volterra_grid: int = 48,
        t_max_override: float | None = None,
        seq_gain: torch.Tensor | None = None,
        skip_volterra_psi: bool = False,
        seq_mult: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact Hawkes/ETAS Volterra renewal marginal forecast F_t(Delta) = int_0^Delta m_t(s) ds.

        Uses one unified kernel g(tau; M) = (n / kappa_bar) * 10^(alpha*(M-m0)) * omega(tau; c, p)
        and solves W(tau) = 1 + int_0^tau W(tau-u) * n * omega(u) du by product integration on a log grid.
        """
        B = mu_bg.shape[0]
        dtype = mu_bg.dtype
        n_branch, alpha_etas, c_days, p_omori = self.hawkes_params()
        mmax_val = self.mmax()
        kappa_bar = self.mean_productivity(alpha_etas, beta, mmax_val)  # (B,)
        k_eff = n_branch / kappa_bar.clamp_min(1e-8)                    # (B,)
        if seq_gain is not None:
            k_eff_trig = k_eff * seq_gain
        else:
            k_eff_trig = k_eff

        t_hi = max(float(horizon_days.detach().max().item()) * 1.05, 7.0)
        if t_max_override is not None:
            t_hi = max(t_hi, float(t_max_override))
        tau_grid, W_grid, R_slope = _solve_volterra_cascade_grid(
            n_branch, c_days, p_omori, t_max=t_hi, n_grid=n_volterra_grid
        )

        # Background immigration + all its future cascades on [0, Delta]: mu_bg * int_0^Delta W(v) dv
        bg_int_W = _eval_volterra_bg_integral(horizon_days, tau_grid, W_grid).to(dtype)
        bg_count = mu_bg * bg_int_W

        # Past-event triggered counts (both full Volterra cascade and 1st-generation diagnostic)
        if events is not None and event_mask is not None and bool(event_mask.any()):
            if event_mask.ndim == 2 and event_mask.shape[1] > 1:
                m_act = max(1, int(event_mask.sum(dim=-1).max().item()))
                if m_act < event_mask.shape[1]:
                    events = events[:, :m_act]
                    event_mask = event_mask[:, :m_act]
            ages = events[..., 0].clamp_min(0.0)
            mag = events[..., 4]
            dm_max = float((mmax_val.detach() - self.cfg.mag_min).clamp_min(0.5).item())
            kappa_ev = (10.0 ** (alpha_etas * (mag - self.cfg.mag_min).clamp(0.0, dm_max))) * event_mask.to(dtype)
            if seq_mult is not None:
                kappa_ev = kappa_ev * seq_mult[:, : kappa_ev.shape[1]].to(dtype)
            prod_w = k_eff_trig[:, None] * kappa_ev  # (B, E)

            # First-generation per-event Omori antiderivative (exact for n -> 0)
            i0_1st_64, _ = _omori_panel_moments(ages, ages + horizon_days[:, None], c_days, p_omori)
            i0_1st = i0_1st_64.to(dtype)
            first_gen_trig = (prod_w * i0_1st).sum(dim=-1)
            trig_w_1st = prod_w * i0_1st
            if skip_volterra_psi:
                trig_count = first_gen_trig / (1.0 - n_branch).clamp_min(0.05)
                trig_w_casc = torch.zeros_like(trig_w_1st)
            else:
                psi_ev = _eval_volterra_psi(ages, horizon_days, tau_grid, W_grid, c_days, p_omori).to(dtype)
                trig_count = (prod_w * psi_ev).sum(dim=-1)
                trig_w_casc = prod_w * (psi_ev - i0_1st).clamp_min(0.0)
            act_ev = events
            act_mk = event_mask
        else:
            trig_count = mu_bg.new_zeros((B,))
            first_gen_trig = mu_bg.new_zeros((B,))
            prod_w = None
            trig_w_1st = None
            trig_w_casc = None
            act_ev = None
            act_mk = None

        return {
            "bg_count": bg_count,
            "trig_count": trig_count,
            "first_gen_trig": first_gen_trig,
            "n_branch": n_branch,
            "alpha_etas": alpha_etas,
            "c_days": c_days,
            "p_omori": p_omori,
            "kappa_bar": kappa_bar,
            "k_eff": k_eff,
            "k_eff_trig": k_eff_trig,
            "tau_grid": tau_grid,
            "W_grid": W_grid,
            "R_slope": R_slope,
            "prod_w": prod_w,
            "trig_w_1st": trig_w_1st,
            "trig_w_casc": trig_w_casc,
            "act_events": act_ev,
            "act_mask": act_mk,
        }

    def forward(
        self,
        z_slow: torch.Tensor,
        z_fast: torch.Tensor,
        horizon_days: torch.Tensor,
        events: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        n_volterra_grid: int = 48,
        t_max_override: float | None = None,
        skip_volterra_psi: bool = False,
        cell_latents: torch.Tensor | None = None,
        sub_trig_mass: torch.Tensor | None = None,
        seq_latents: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        c, K = self.cfg, self.cfg.n_components
        B = z_slow.shape[0]
        if events is not None and event_mask is not None and event_mask.ndim == 2 and event_mask.shape[1] > 1:
            p_act = max(1, int(event_mask.sum(dim=-1).max().item()))
            if p_act < event_mask.shape[1]:
                events = events[:, :p_act]
                event_mask = event_mask[:, :p_act]
                if seq_latents is not None and seq_latents.shape[1] > p_act:
                    seq_latents = seq_latents[:, :p_act]
        if self.training and events is not None and event_mask is not None:
            self.observe_magnitudes(events[..., 4], event_mask)  # conditioning data bound mmax
        z = torch.cat([z_slow, z_fast], dim=-1)
        h = self.horizon_emb(torch.log(horizon_days.clamp_min(1e-6))[:, None])

        mu_lon_1 = self.mu_lon_param.clamp(c.min_lon + 0.08, c.max_lon - 0.08)[None, :]
        mu_lat_1 = self.mu_lat_param.clamp(c.min_lat + 0.08, c.max_lat - 0.08)[None, :]
        ls_maj_1 = self.ls_maj_param.clamp(math.log(0.05), math.log(2.5))[None, :]
        ls_min_1 = self.ls_min_param.clamp(math.log(self.SIGMA_MIN_DEG), math.log(1.8))[None, :]
        theta_1 = (0.5 * math.pi * torch.tanh(self.raw_theta_param))[None, :]
        mu_dep_1 = self.mu_dep_param.clamp(c.min_depth, c.max_depth)[None, :]
        ls_dep_1 = self.ls_dep_param.clamp(math.log(0.8), math.log(25.0))[None, :]

        # Cell masses and domain normaliser computed ONCE across the batch (geometry is global).
        cell_k_64 = self._rotated_cell_masses(
            mu_lon_1[0], mu_lat_1[0], ls_maj_1[0], ls_min_1[0], theta_1[0]
        )[None]                                            # (1, n_cells, K), float64
        norm_k_64 = cell_k_64.sum(dim=1).clamp_min(1e-12)  # (1, K)
        cell_k_norm_1 = (cell_k_64 / norm_k_64[:, None, :]).to(mu_lon_1.dtype)
        norm_k_1 = norm_k_64.to(mu_lon_1.dtype)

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
        r_disp = F.softplus(self.disp_r(z)).squeeze(-1).clamp(0.15, 250.0)

        use_decomp = bool(self.etas_decomposed_active.item())
        sub_trig_cells: torch.Tensor | None = None
        d_bval_cell: torch.Tensor | None = None
        pos_c_prop: torch.Tensor | None = None
        pos_c_nuc: torch.Tensor | None = None
        pos_c_sub: torch.Tensor | None = None
        d_k_seq: torch.Tensor | None = None
        seq_mult: torch.Tensor | None = None
        seq_q12: torch.Tensor | None = None
        seq_mxy: torch.Tensor | None = None
        seq_ext: torch.Tensor | None = None

        if use_decomp:
            r_dim = c.regime_dim
            if z_slow.shape[-1] >= r_dim:
                z_reg_in = z_slow[:, -r_dim:]
            else:
                z_reg_in = F.pad(z_slow, (0, r_dim - z_slow.shape[-1]))
            u_reg = torch.tanh(self.regime_proj(z_reg_in))  # (B, r_dim) in [-1, 1]

            s_bg_cap = (
                float(c.s_bg_cap_override)
                if c.s_bg_cap_override is not None
                else (1.25 if c.enable_spatial_field_jepa else 0.85)
            )
            s_bg = s_bg_cap * torch.tanh(self.stat_bg_rate)
            s_seq = 0.55 * torch.tanh(self.stat_seq_gain)
            s_bv = 0.22 * torch.tanh(self.stat_bval)
            sz_raw = 1.60 * torch.tanh(self.stat_zone_logits)
            s_zone_16 = sz_raw - sz_raw.mean()

            # Stationary fault mixture weights (without excitation leakage into background map)
            logw = F.log_softmax(self.mix.bias[None, :].expand(B, -1), dim=-1)
            fg_cell = torch.einsum("bk,bck->bc", logw.exp(), cell_k)
            rho_fg = float(self.etas_fg_blend.item())
            bg_base_cell = ((1.0 - rho_fg) * self.bg_cell_probs[None, :] + rho_fg * fg_cell).clamp_min(1e-12)

            if c.tectonic_floor_additive:
                # Path B (Kagan & Jackson 1991 / UCERF3-ETAS tectonic strain continuity):
                # Irreducible secular tectonic floor mu_sec_c + non-negative swarm/aseismic superposition >= 0.
                # Right-differentiable ReLU_{>=0} guarantees phi_+(0) == 0, phi_+(x) >= 0 for all x, and phi_+'(0) > 0.
                mu_sec = (self.etas_mu_s0 * torch.exp(s_bg)).expand(B)  # (B,)
                stat_zone_cell = (s_zone_16[None, :] @ self.zone_basis.T).expand(B, -1)
                pi_sec_cell = F.softmax(torch.log(bg_base_cell) + stat_zone_cell, dim=-1)  # (B, n_cells)
                mu_sec_cells = mu_sec[:, None] * pi_sec_cell                               # (B, n_cells)

                raw_bg = self.bg_rate_res(u_reg).squeeze(-1)
                raw_zone = self.bg_zone_res(u_reg)
                raw_seq = self.trig_gain_res(u_reg).squeeze(-1)

                pos_bg = 1.20 * torch.tanh(torch.where(raw_bg >= 0.0, raw_bg, torch.zeros_like(raw_bg)))       # (B,) >= 0
                pos_zone = 2.50 * torch.tanh(torch.where(raw_zone >= 0.0, raw_zone, torch.zeros_like(raw_zone)))  # (B, 16) >= 0
                d_ln_seq = 0.40 * torch.tanh(torch.where(raw_seq >= 0.0, raw_seq, torch.zeros_like(raw_seq)))  # (B,) >= 0
                d_bval = 0.08 * torch.tanh(self.bval_res(u_reg).squeeze(-1))

                g_cell = pos_bg[:, None] + (pos_zone @ self.zone_basis.T)  # (B, n_cells) >= 0, == 0 at u_reg = 0
                n_cells_f = float(bg_base_cell.shape[-1])
                swarm_carrier = 0.85 * mu_sec_cells + 0.15 * (mu_sec[:, None] / n_cells_f)
                delta_mu_swarm = swarm_carrier * g_cell                    # (B, n_cells) >= 0
                mu_bg_cells = mu_sec_cells + delta_mu_swarm                # (B, n_cells) >= mu_sec_cells cell-by-cell!

                daily_bg = mu_bg_cells.sum(dim=-1).clamp_min(1e-12)
                mu_bg = daily_bg
                bg_cell_dist = (mu_bg_cells / daily_bg[:, None]).clamp_min(1e-12)
                seq_gain = torch.exp(s_seq + d_ln_seq)
                b_val = (self.etas_b0 + s_bv + d_bval).clamp(0.60, 1.42)
                beta = b_val * LN10
                d_ln_bg = pos_bg
                d_zone_dyn = pos_zone
            else:
                # Look #1 two-sided log-rate + softmax spatial tilt (preserved for exact Look #1 reproducibility)
                d_ln_bg = 0.85 * torch.tanh(self.bg_rate_res(u_reg).squeeze(-1))
                d_ln_seq = 0.45 * torch.tanh(self.trig_gain_res(u_reg).squeeze(-1))
                d_bval = 0.15 * torch.tanh(self.bval_res(u_reg).squeeze(-1))
                dz_raw = 1.25 * torch.tanh(self.bg_zone_res(u_reg))
                d_zone_16 = dz_raw - dz_raw.mean(dim=-1, keepdim=True)
                d_zone = (s_zone_16[None, :] + d_zone_16) @ self.zone_basis.T  # (B, n_cells)

                mu_sec = (self.etas_mu_s0 * torch.exp(s_bg)).expand(B)
                daily_bg = self.etas_mu_s0 * torch.exp(s_bg + d_ln_bg)
                mu_bg = daily_bg
                seq_gain = torch.exp(s_seq + d_ln_seq)
                b_val = (self.etas_b0 + s_bv + d_bval).clamp(0.60, 1.42)
                beta = b_val * LN10
                bg_cell_dist = F.softmax(torch.log(bg_base_cell) + d_zone, dim=-1)
                mu_sec_cells = mu_sec[:, None] * F.softmax(torch.log(bg_base_cell) + (s_zone_16[None, :] @ self.zone_basis.T), dim=-1)
                mu_bg_cells = daily_bg[:, None] * bg_cell_dist
                d_zone_dyn = d_zone_16

            # Stationary M 2.0-2.8 sub-threshold Omori baseline (active at z_cell = 0 when stationary_sub_trig=True,
            # guaranteeing exact nesting between (c_m20) and (a_ssl)/(a_0) across HP-1 and HP-3!)
            stat_sub_w = (
                2.20 * torch.tanh(self._psi_pos(self.stat_sub_trig_gain))
                if c.stationary_sub_trig
                else mu_bg.new_zeros(())
            )
            # Track 1: 24 km Spatial-Field JEPA non-negative fault-corridor & sub-M2.8 micro-triggering readout
            if c.enable_spatial_field_jepa and cell_latents is not None:
                u_cell = torch.tanh(self.cell_proj(cell_latents))  # (B, n_cells, d_cell), == 0 at cell_latents == 0
                raw_cp = self.cell_bg_prop_res(u_cell).squeeze(-1)
                raw_cn = self.cell_bg_nuc_res(u_cell).squeeze(-1)
                raw_cs = self.cell_sub_trig_res(u_cell).squeeze(-1)

                psi_cp = self._psi_pos(raw_cp)
                psi_cn = self._psi_pos(raw_cn)
                psi_cs = self._psi_pos(raw_cs)
                pos_c_prop = 5.0 * torch.tanh(psi_cp)
                # Direct localized corridor swarm nucleation up to ~0.35 * mu_sec per active swarm cell (== 0 at u_cell == 0!)
                pos_c_nuc = 0.35 * torch.tanh(0.5 * psi_cn + 0.35 * psi_cn * psi_cn)
                pos_c_sub = 2.20 * torch.tanh(psi_cs)
                d_bval_cell = 0.14 * torch.tanh(self.cell_bval_res(u_cell).squeeze(-1))

                delta_field = mu_sec_cells * pos_c_prop + mu_sec[:, None] * pos_c_nuc
                mu_bg_cells = mu_bg_cells + delta_field
                daily_bg = mu_bg_cells.sum(dim=-1).clamp_min(1e-12)
                mu_bg = daily_bg
                bg_cell_dist = (mu_bg_cells / daily_bg[:, None]).clamp_min(1e-12)
                if sub_trig_mass is not None:
                    sub_trig_cells = sub_trig_mass.to(mu_bg.dtype).clamp_min(0.0) * (stat_sub_w + pos_c_sub)
            elif c.stationary_sub_trig and sub_trig_mass is not None:
                sub_trig_cells = sub_trig_mass.to(mu_bg.dtype).clamp_min(0.0) * stat_sub_w

            # Track 2: Per-parent Sequence-Vitality & Fault-Strike Anisotropy JEPA readout
            if c.fast_sequence_jepa and seq_latents is not None and events is not None and event_mask is not None:
                e_len = events.shape[1]
                sl_act = seq_latents[:, :e_len]
                u_seq = torch.tanh(self.seq_proj(sl_act)) * event_mask.to(z_slow.dtype)[..., None]
                d_k_seq = 0.85 * torch.tanh(self.seq_vital_res(u_seq).squeeze(-1))
                seq_mult = torch.exp(d_k_seq)
                aniso_raw = self.seq_aniso_res(u_seq)
                seq_q12 = 1.65 * torch.tanh(aniso_raw[..., :2])
                seq_mxy = 0.65 * torch.tanh(aniso_raw[..., 2:4])
                seq_ext = 0.88 * torch.tanh(self._psi_pos(aniso_raw[..., 4])) * event_mask.to(z_slow.dtype)
        else:
            u_reg = z.new_zeros((B, c.regime_dim))
            d_ln_bg = z.new_zeros((B,))
            d_ln_seq = z.new_zeros((B,))
            d_bval = z.new_zeros((B,))
            d_zone_dyn = z.new_zeros((B, c.n_regime_zones))
            seq_gain = None

            b_val = 0.60 + 0.82 * torch.sigmoid(self.bval(z).squeeze(-1))
            beta = b_val * LN10
            daily_bg = F.softplus(self.base_rate(z_slow)).squeeze(-1) + 0.05
            h_zero = torch.zeros_like(h)
            neural_gain = 0.35 + 1.65 * torch.sigmoid(self.fast_gain(torch.cat([z, h_zero], dim=-1)).squeeze(-1))
            mu_bg = daily_bg * neural_gain
            mu_sec = mu_bg
            mix_logits = self.mix(z) + F.softplus(self.local_mix_gain) * torch.log1p(exc_k)
            logw = F.log_softmax(mix_logits, dim=-1)
            fg_cell = torch.einsum("bk,bck->bc", logw.exp(), cell_k)
            bg_base_cell = ((1.0 - c.bg_uniform_eps) * fg_cell + c.bg_uniform_eps * self.bg_cell_probs[None, :]).clamp_min(1e-12)
            bg_cell_dist = bg_base_cell
            mu_sec_cells = mu_sec[:, None] * bg_cell_dist
            mu_bg_cells = mu_bg[:, None] * bg_cell_dist

        volt = self._compute_volterra_counts(
            mu_bg,
            horizon_days,
            beta,
            events=events,
            event_mask=event_mask,
            n_volterra_grid=n_volterra_grid,
            t_max_override=t_max_override,
            seq_gain=seq_gain,
            skip_volterra_psi=skip_volterra_psi,
            seq_mult=seq_mult,
        )
        bg_count = volt["bg_count"]
        sub_trig_total = sub_trig_cells.sum(dim=-1) if sub_trig_cells is not None else bg_count.new_zeros((B,))
        trig_count = volt["trig_count"] + sub_trig_total
        total = (bg_count + trig_count).clamp_min(1e-6)

        out_par: dict[str, torch.Tensor] = {
            "total": total,
            "r_disp": r_disp,
            "daily_bg": daily_bg,
            "mu_bg": mu_bg,
            "bg_count": bg_count,
            "trig_count": trig_count,
            "first_gen_trig": volt["first_gen_trig"],
            "branching_ratio": volt["n_branch"],
            "alpha_etas": volt["alpha_etas"],
            "omori_c": volt["c_days"],
            "omori_p": volt["p_omori"],
            "kappa_bar": volt["kappa_bar"],
            "k_eff": volt["k_eff"],
            "k_eff_trig": volt["k_eff_trig"],
            "volterra_tau": volt["tau_grid"],
            "volterra_W": volt["W_grid"],
            "volterra_R_slope": volt["R_slope"],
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
            "bg_base_cell": bg_base_cell,
            "bg_cell_dist": bg_cell_dist,
            "mu_sec": mu_sec,
            "mu_sec_cells": mu_sec_cells,
            "mu_bg_cells": mu_bg_cells,
            "d_ln_bg": d_ln_bg,
            "d_ln_seq": d_ln_seq,
            "d_bval": d_bval,
            "d_zone": d_zone_dyn,
        }
        if seq_gain is not None:
            out_par["seq_gain"] = seq_gain
        if sub_trig_cells is not None:
            out_par["sub_trig_cells"] = sub_trig_cells
        if d_bval_cell is not None:
            out_par["d_bval_cell"] = d_bval_cell
        if pos_c_prop is not None:
            out_par["pos_c_prop"] = pos_c_prop
            out_par["pos_c_nuc"] = pos_c_nuc
            out_par["pos_c_sub"] = pos_c_sub
        if d_k_seq is not None:
            out_par["d_k_seq"] = d_k_seq
            out_par["seq_mult"] = seq_mult
            out_par["seq_q12"] = seq_q12
            out_par["seq_mxy"] = seq_mxy
            out_par["seq_ext"] = seq_ext
        if volt["act_events"] is not None and volt["act_mask"] is not None:
            out_par["trig_events"] = volt["act_events"]
            out_par["trig_mask"] = volt["act_mask"]
            out_par["trig_w_1st"] = volt["trig_w_1st"]
            out_par["trig_w_casc"] = volt["trig_w_casc"]
        return out_par

    def conditional_mean_intensity(
        self,
        par: dict[str, torch.Tensor],
        s_days: torch.Tensor,
        events: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate exact conditional mean intensity ``m_t(s) = d/ds F_t(s) = E[lambda(t+s) | H_t]``.

        Parameters
        ----------
        par : dict returned by ``forward(...)`` (containing Volterra grid ``volterra_tau/W/R_slope``)
        s_days : ``(B, S)`` or ``(S,)`` elapsed times in days after issue time ``t``
        events, event_mask : past catalog tokens at issue time ``t``
        """
        mu_bg = par["mu_bg"]
        B = mu_bg.shape[0]
        dtype = mu_bg.dtype
        s_t = s_days.to(device=mu_bg.device, dtype=torch.float64)
        if s_t.ndim == 1:
            s_t = s_t[None, :].expand(B, -1)

        tau = par["volterra_tau"]
        W = par["volterra_W"]
        R_slope = par["volterra_R_slope"]
        c_days = par["omori_c"]
        p_omori = par["omori_p"]
        alpha_etas = par["alpha_etas"]
        k_eff = par.get("k_eff_trig", par["k_eff"])
        mmax_val = par["mmax"]

        # Background + cascades: mu_bg * W(s)
        m_vals = mu_bg.to(torch.float64)[:, None] * _eval_W_at(s_t, tau, W)  # (B, S)
        if events is not None and event_mask is not None and bool(event_mask.any()):
            ages = events[..., 0].clamp_min(0.0)
            mag = events[..., 4]
            dm_max = float((mmax_val.detach() - self.cfg.mag_min).clamp_min(0.5).item())
            kappa_ev = (10.0 ** (alpha_etas.to(torch.float64) * (mag.to(torch.float64) - self.cfg.mag_min).clamp(0.0, dm_max)))
            prod_w = k_eff.to(torch.float64)[:, None] * kappa_ev * event_mask.to(torch.float64)  # (B, E)
            dpsi = _eval_volterra_dpsi_ds(ages, s_t, tau, R_slope, c_days, p_omori)  # (B, S, E)
            m_vals = m_vals + (dpsi * prod_w[:, None, :]).sum(dim=-1)
        return m_vals.to(dtype).clamp_min(1e-12)

    def interval_expected_count(
        self,
        z_slow: torch.Tensor,
        z_fast: torch.Tensor,
        t_start_days: torch.Tensor,
        t_end_days: torch.Tensor,
        events: torch.Tensor | None = None,
        event_mask: torch.Tensor | None = None,
        n_volterra_grid: int = 48,
        t_max_override: float | None = None,
    ) -> torch.Tensor:
        """Exact conditional expected count ``Lambda_t([t + t_start, t + t_end]) = F_t(t_end) - F_t(t_start)``.

        Uses a single shared Volterra grid (``t_max >= max(t_end)``) so interval additivity
        ``Lambda_t([0, d1]) + Lambda_t([d1, d1+d2]) == Lambda_t([0, d1+d2])`` holds identically.
        """
        t_hi = max(float(t_end_days.detach().max().item()) * 1.05, 7.0)
        if t_max_override is not None:
            t_hi = max(t_hi, float(t_max_override))
        par_end = self.forward(
            z_slow, z_fast, t_end_days, events=events, event_mask=event_mask,
            n_volterra_grid=n_volterra_grid, t_max_override=t_hi,
        )
        if float(t_start_days.detach().max().item()) <= 0.0:
            return par_end["bg_count"] + par_end["trig_count"]
        par_start = self.forward(
            z_slow, z_fast, t_start_days, events=events, event_mask=event_mask,
            n_volterra_grid=n_volterra_grid, t_max_override=t_hi,
        )
        return ((par_end["bg_count"] + par_end["trig_count"]) - (par_start["bg_count"] + par_start["trig_count"])).clamp_min(0.0)

    @torch.no_grad()
    def simulate_hawkes_window(
        self,
        par: dict[str, torch.Tensor],
        horizon_days: float,
        batch_idx: int = 0,
        past_events: torch.Tensor | None = None,
        past_mask: torch.Tensor | None = None,
        n_sim: int = 1,
        seed: int = 0,
        max_generations: int = 32,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Exact branching-cluster simulation of the temporal-magnitude Hawkes/ETAS process on ``[0, Delta]``.

        Uses exact inverse-CDF sampling of the truncated Omori-Utsu kernel and truncated
        Gutenberg-Richter magnitude law. Returns a list of ``n_sim`` pairs ``(u_times, mags)``
        where ``u_times in [0, horizon_days]`` are sorted arrival offsets after issue time ``t``.
        """
        rng = np.random.default_rng(seed)
        mu_bg = float(par["mu_bg"][batch_idx].detach().cpu())
        k_eff = float(par["k_eff"][batch_idx].detach().cpu())
        alpha_etas = float(par["alpha_etas"].detach().cpu())
        c_d = float(par["omori_c"].detach().cpu())
        p_o = float(par["omori_p"].detach().cpu())
        q = p_o - 1.0
        beta = float(par["beta"][batch_idx].detach().cpu())
        m0 = float(self.cfg.mag_min)
        mmax = float(par["mmax"].detach().cpu())
        dm_max = max(mmax - m0, 0.1)
        norm_m = max(1.0 - math.exp(-beta * dm_max), 1e-12)
        Delta = float(horizon_days)

        p_ages = np.empty(0, dtype=np.float64)
        p_lam = np.empty(0, dtype=np.float64)
        p_om_span = np.empty(0, dtype=np.float64)
        if past_events is not None and past_mask is not None:
            mk = past_mask[batch_idx].detach().cpu().numpy().astype(bool)
            if np.any(mk):
                pe = past_events[batch_idx].detach().cpu().numpy()[mk].astype(np.float64)
                p_ages = np.maximum(pe[:, 0], 0.0)
                p_mags = pe[:, 4]
                A = p_ages + c_d
                om_span = -np.expm1(-q * np.log1p(Delta / A))
                pref = (c_d / A) ** q
                i0 = pref * om_span
                kappa = 10.0 ** (alpha_etas * np.clip(p_mags - m0, 0.0, dm_max))
                p_lam = k_eff * kappa * i0
                p_om_span = om_span

        def _sample_mags(n_ev: int) -> np.ndarray:
            u = rng.random(n_ev)
            return m0 - np.log1p(-u * norm_m) / beta

        results: list[tuple[np.ndarray, np.ndarray]] = []
        for _ in range(int(n_sim)):
            all_u: list[np.ndarray] = []
            all_m: list[np.ndarray] = []

            n_bg = int(rng.poisson(max(mu_bg * Delta, 0.0)))
            gen_u_list: list[np.ndarray] = []
            if n_bg > 0:
                gen_u_list.append(rng.uniform(0.0, Delta, size=n_bg))

            if p_ages.size > 0:
                n_ch = rng.poisson(np.maximum(p_lam, 0.0))
                tot_ch = int(n_ch.sum())
                if tot_ch > 0:
                    par_idx = np.repeat(np.arange(p_ages.size), n_ch)
                    A_par = p_ages[par_idx] + c_d
                    u_rand = rng.random(tot_ch)
                    s_off = A_par * (np.power(1.0 - u_rand * p_om_span[par_idx], -1.0 / q) - 1.0)
                    gen_u_list.append(np.clip(s_off, 0.0, Delta))

            if gen_u_list:
                cur_u = np.concatenate(gen_u_list)
                cur_m = _sample_mags(cur_u.size)
            else:
                cur_u = np.empty(0, dtype=np.float64)
                cur_m = np.empty(0, dtype=np.float64)

            gen = 0
            while cur_u.size > 0 and gen < max_generations:
                all_u.append(cur_u)
                all_m.append(cur_m)
                rem = np.maximum(Delta - cur_u, 0.0)
                om_rem = -np.expm1(-q * np.log1p(rem / c_d))
                lam_c = k_eff * (10.0 ** (alpha_etas * np.clip(cur_m - m0, 0.0, dm_max))) * om_rem
                n_off = rng.poisson(np.maximum(lam_c, 0.0))
                tot_off = int(n_off.sum())
                if tot_off == 0:
                    break
                p_idx = np.repeat(np.arange(cur_u.size), n_off)
                u_r = rng.random(tot_off)
                tau_c = c_d * (np.power(1.0 - u_r * om_rem[p_idx], -1.0 / q) - 1.0)
                cur_u = np.clip(cur_u[p_idx] + tau_c, 0.0, Delta)
                cur_m = _sample_mags(tot_off)
                gen += 1

            if all_u:
                u_cat = np.concatenate(all_u)
                m_cat = np.concatenate(all_m)
                order = np.argsort(u_cat)
                results.append((u_cat[order], m_cat[order]))
            else:
                results.append((np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)))
        return results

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

    def _log_bg_space_depth(
        self,
        par: dict[str, torch.Tensor],
        lon: torch.Tensor,
        lat: torch.Tensor,
        dep: torch.Tensor,
    ) -> torch.Tensor:
        """Measure-consistent continuous background log-density on (lon, lat, dep) [deg^-2 km^-1]."""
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
        cell_area = ((c.max_lon - c.min_lon) / c.n_grid_lon) * ((c.max_lat - c.min_lat) / c.n_grid_lat)
        depth_span = c.max_depth - c.min_depth
        i_lat = ((lat - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).long().clamp(0, c.n_grid_lat - 1)
        i_lon = ((lon - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).long().clamp(0, c.n_grid_lon - 1)
        cell_idx = i_lat * c.n_grid_lon + i_lon

        if bool(self.etas_decomposed_active.item()) and "bg_cell_dist" in par and "bg_base_cell" in par:
            rho_fg = float(self.etas_fg_blend.item())
            bg_p = self.bg_cell_probs[cell_idx].clamp_min(1e-12)
            log_bg = torch.log(((1.0 - rho_fg) * bg_p / (cell_area * depth_span)).clamp_min(1e-30))
            if rho_fg > 0.0:
                base_lp = torch.logaddexp(math.log(rho_fg) + log_mix, log_bg)
            else:
                base_lp = log_bg
            b_idx = torch.arange(lon.shape[0], device=lon.device)[:, None].expand_as(cell_idx)
            p_tilted = par["bg_cell_dist"][b_idx, cell_idx].clamp_min(1e-12)
            p_base = par["bg_base_cell"][b_idx, cell_idx].clamp_min(1e-12)
            return base_lp + torch.log(p_tilted) - torch.log(p_base)

        eps_bg = c.bg_uniform_eps
        if eps_bg <= 0.0:
            return log_mix
        bg_p = self.bg_cell_probs[cell_idx].clamp_min(1e-12)
        log_bg = torch.log(eps_bg * bg_p / (cell_area * depth_span))
        log_fg = math.log(1.0 - eps_bg) + log_mix
        return torch.logaddexp(log_fg, log_bg)

    def log_space_depth(
        self,
        par: dict[str, torch.Tensor],
        lon: torch.Tensor,
        lat: torch.Tensor,
        dep: torch.Tensor,
    ) -> torch.Tensor:
        bg_lp = self._log_bg_space_depth(par, lon, lat, dep)
        if not bool(self.etas_decomposed_active.item()) or "trig_events" not in par:
            return bg_lp
        # Marginal window spatial-depth mixture density: (bg_count * p_bg + sum_i w_i * f_PL_i / depth_span) / total_in_box
        c = self.cfg
        depth_span = max(c.max_depth - c.min_depth, 1e-6)
        pev = par["trig_events"]
        pmk = par["trig_mask"]
        w1 = par["trig_w_1st"]
        wc = par["trig_w_casc"]
        la_p, lo_p, mg_p = pev[..., 1], pev[..., 2], pev[..., 4]
        cos_p = torch.cos(torch.deg2rad(la_p))
        jac_deg = 111.32 * cos_p * 110.57  # km^2 / deg^2
        dx = (lon[:, :, None] - lo_p[:, None, :]) * (111.32 * cos_p[:, None, :])
        dy = (lat[:, :, None] - la_p[:, None, :]) * 110.57
        r2 = dx * dx + dy * dy
        d1 = _hkj06_d_km(mg_p, c.hkj06_d0_km, c.hkj06_fd)[:, None, :]
        dc = d1 + c.cascade_d_extra_km
        f1 = (jac_deg[:, None, :] / depth_span) * d1 / (2.0 * math.pi * ((r2 + d1 * d1) ** 1.5))
        fc = (jac_deg[:, None, :] / depth_span) * dc / (2.0 * math.pi * ((r2 + dc * dc) ** 1.5))
        if "seq_q12" in par and "seq_mxy" in par:
            q12 = par["seq_q12"][:, : pev.shape[1]]
            mxy = par["seq_mxy"][:, : pev.shape[1]]
            eb = par["seq_ext"][:, None, : pev.shape[1]] if "seq_ext" in par else None
            d1_pe = d1.squeeze(1)
            if eb is not None:
                d_ext = (9.0 + 0.032 * (10.0 ** (0.5 * mg_p.clamp_min(2.8))))[:, None, :]
                f1_ext = (jac_deg[:, None, :] / depth_span) * d_ext / (2.0 * math.pi * ((r2 + d_ext * d_ext) ** 1.5))
                fc_ext = (jac_deg[:, None, :] / depth_span) * (d_ext + c.cascade_d_extra_km) / (2.0 * math.pi * ((r2 + (d_ext + c.cascade_d_extra_km) ** 2) ** 1.5))
                f1 = (1.0 - eb) * f1 + eb * f1_ext
                fc = (1.0 - eb) * fc + eb * fc_ext
                d_eff_1 = (1.0 - eb.squeeze(1)) * d1_pe + eb.squeeze(1) * d_ext.squeeze(1)
            else:
                d_eff_1 = d1_pe
            z_n1 = self._aniso_polar_normalizer(d_eff_1, q12, mxy)
            z_nc = self._aniso_polar_normalizer(d_eff_1 + c.cascade_d_extra_km, q12, mxy)
            phi_ev = self._aniso_tilt_factor(
                dx, dy, q12[:, None, :, 0], q12[:, None, :, 1], mxy[:, None, :, 0], mxy[:, None, :, 1]
            )
            f1 = f1 * (phi_ev / z_n1[:, None, :])
            fc = fc * (phi_ev / z_nc[:, None, :])
        trig_dens = ((w1[:, None, :] * f1 + wc[:, None, :] * fc) * pmk.to(lon.dtype)[:, None, :]).sum(dim=-1)
        f_box_1 = self._hkj06_parent_box_mass(la_p, lo_p, mg_p, pmk)
        sub_tot = par["sub_trig_cells"].sum(dim=-1) if "sub_trig_cells" in par else 0.0
        if "sub_trig_cells" in par:
            cell_area = ((c.max_lon - c.min_lon) / c.n_grid_lon) * ((c.max_lat - c.min_lat) / c.n_grid_lat)
            i_lat = ((lat - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).long().clamp(0, c.n_grid_lat - 1)
            i_lon = ((lon - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).long().clamp(0, c.n_grid_lon - 1)
            c_idx = i_lat * c.n_grid_lon + i_lon
            b_idx = torch.arange(lon.shape[0], device=lon.device)[:, None].expand_as(c_idx)
            trig_dens = trig_dens + par["sub_trig_cells"][b_idx, c_idx] / (cell_area * depth_span)
        tot_box = (par["bg_count"] + ((w1 + wc) * f_box_1).sum(dim=-1) + sub_tot).clamp_min(1e-12)
        bg_dens = par["bg_count"][:, None] * torch.exp(bg_lp.clamp(-60.0, 40.0))
        return torch.log((bg_dens + trig_dens).clamp_min(1e-30)) - torch.log(tot_box)[:, None]

    def log_magnitude(
        self,
        par: dict[str, torch.Tensor],
        mag: torch.Tensor,
        lon: torch.Tensor | None = None,
        lat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Baker 2022 Eq. 3.19 incl. the support indicator m <= mmax (-inf above mmax).
        mmax = torch.maximum(par["mmax"], self.mmax_obs)
        if "d_bval_cell" in par and lon is not None and lat is not None:
            c = self.cfg
            i_lat = ((lat - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).long().clamp(0, c.n_grid_lat - 1)
            i_lon = ((lon - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).long().clamp(0, c.n_grid_lon - 1)
            c_idx = i_lat * c.n_grid_lon + i_lon
            b_idx = torch.arange(lon.shape[0], device=lon.device)[:, None].expand_as(c_idx)
            b_loc = (par["b_val"][:, None] + par["d_bval_cell"][b_idx, c_idx]).clamp(0.55, 1.48)
            return truncated_gr_logpdf(mag, b_loc * LN10, self.cfg.mag_min, mmax)
        return truncated_gr_logpdf(mag, par["beta"][:, None], self.cfg.mag_min, mmax)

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
        fut_dt: torch.Tensor | None = None,
        past_events: torch.Tensor | None = None,
        past_mask: torch.Tensor | None = None,
        teacher_forced_hawkes: bool = False,
    ) -> torch.Tensor:
        if mask.ndim == 2 and mask.shape[1] > 1:
            m_act = max(1, int(mask.sum(dim=-1).max().item()))
            if m_act < mask.shape[1]:
                lon = lon[:, :m_act]
                lat = lat[:, :m_act]
                dep = dep[:, :m_act]
                mag = mag[:, :m_act]
                mask = mask[:, :m_act]
                if fut_dt is not None:
                    fut_dt = fut_dt[:, :m_act]

        if self.training:
            # truncated GR: mmax may not fall below any training/conditioning magnitude
            self.observe_magnitudes(mag, mask)
            if past_events is not None and past_mask is not None:
                self.observe_magnitudes(past_events[..., 4], past_mask)

        mask_f = mask.float()
        n_sub = mask_f.sum(dim=-1)
        if ht_scale is not None:
            ht = ht_scale.to(par["total"].dtype)
        elif future_count is not None:
            n_true = future_count.to(par["total"].dtype)
            ht = torch.where(n_sub > 0, n_true / n_sub.clamp_min(1.0), torch.ones_like(n_sub))
        else:
            ht = torch.ones_like(n_sub)

        # T1-1 Role 1: Exact teacher-forced continuous-time Hawkes/ETAS log-likelihood
        # lambda(tau_i | H_{t + tau_i}) = mu_bg + sum_{past} g(a_j + tau_i; M_j) + sum_{tau_k < tau_i} g(tau_i - tau_k; M_k)
        # Compensator Lambda_tf = mu_bg * Delta + sum_{past} K_eff kappa_j [Omega(a_j + Delta) - Omega(a_j)]
        #                         + ht * sum_{i} K_eff kappa_i Omega(Delta - tau_i)
        if teacher_forced_hawkes and fut_dt is not None and not use_nb_dispersion:
            dtype = par["total"].dtype
            tau_ev = fut_dt.to(dtype).clamp_min(0.0)
            tau_ev = torch.minimum(tau_ev, horizon_days[:, None].to(dtype))
            mu_bg = par["mu_bg"]
            c_days = par["omori_c"]
            p_omori = par["omori_p"]
            alpha_etas = par["alpha_etas"]
            k_eff = par.get("k_eff_trig", par["k_eff"])
            mmax_val = par["mmax"]
            dm_max = float((mmax_val.detach() - self.cfg.mag_min).clamp_min(0.5).item())

            if bool(self.etas_decomposed_active.item()):
                # Exact non-separable Ogata (1988) / HKJ06 Eq. 9 space-time-depth-magnitude log-likelihood:
                # lambda(tau_j, r_j) = mu_bg * p_bg(r_j) + sum_{parents} g_i(tau_j) * f_PL_deg(r_j | r_i, M_i) / depth_span
                c = self.cfg
                depth_span = max(c.max_depth - c.min_depth, 1e-6)
                bg_lp_3d = self._log_bg_space_depth(par, lon, lat, dep)
                lam_3d = mu_bg[:, None] * torch.exp(bg_lp_3d.clamp(-60.0, 40.0))  # [day^-1 deg^-2 km^-1]
                comp_tf = mu_bg * horizon_days.to(dtype)
                if "sub_trig_cells" in par:
                    cell_area = ((c.max_lon - c.min_lon) / c.n_grid_lon) * ((c.max_lat - c.min_lat) / c.n_grid_lat)
                    i_lat = ((lat - c.min_lat) / (c.max_lat - c.min_lat) * c.n_grid_lat).long().clamp(0, c.n_grid_lat - 1)
                    i_lon = ((lon - c.min_lon) / (c.max_lon - c.min_lon) * c.n_grid_lon).long().clamp(0, c.n_grid_lon - 1)
                    c_idx = i_lat * c.n_grid_lon + i_lon
                    b_idx = torch.arange(lon.shape[0], device=lon.device)[:, None].expand_as(c_idx)
                    h_safe = horizon_days.to(dtype).clamp_min(1e-4)[:, None]
                    lam_3d = lam_3d + par["sub_trig_cells"][b_idx, c_idx] / (h_safe * cell_area * depth_span)
                    comp_tf = comp_tf + par["sub_trig_cells"].sum(dim=-1)

                if past_events is not None and past_mask is not None and bool(past_mask.any()):
                    if past_mask.ndim == 2 and past_mask.shape[1] > 1:
                        p_act = max(1, int(past_mask.sum(dim=-1).max().item()))
                        if p_act < past_mask.shape[1]:
                            past_events = past_events[:, :p_act]
                            past_mask = past_mask[:, :p_act]
                    p_ages = past_events[..., 0].to(dtype).clamp_min(0.0)
                    p_lat = past_events[..., 1].to(dtype)
                    p_lon = past_events[..., 2].to(dtype)
                    p_mag = past_events[..., 4].to(dtype)
                    p_prod = k_eff[:, None] * (10.0 ** (alpha_etas * (p_mag - c.mag_min).clamp(0.0, dm_max))) * past_mask.to(dtype)
                    if "seq_mult" in par:
                        p_prod = p_prod * par["seq_mult"][:, : p_prod.shape[1]].to(dtype)
                    dt_pe = p_ages[:, None, :] + tau_ev[:, :, None]  # (B, M, E_past)
                    om_pe = _omori_pdf(dt_pe, c_days, p_omori)

                    cos_p = torch.cos(torch.deg2rad(p_lat))
                    jac_p = (111.32 * cos_p * 110.57) / depth_span
                    dx_pe = (lon[:, :, None] - p_lon[:, None, :]) * (111.32 * cos_p[:, None, :])
                    dy_pe = (lat[:, :, None] - p_lat[:, None, :]) * 110.57
                    d_pe = _hkj06_d_km(p_mag, c.hkj06_d0_km, c.hkj06_fd)[:, None, :]
                    pl_pe = jac_p[:, None, :] * d_pe / (2.0 * math.pi * ((dx_pe * dx_pe + dy_pe * dy_pe + d_pe * d_pe) ** 1.5))
                    if "seq_q12" in par and "seq_mxy" in par:
                        q12 = par["seq_q12"][:, : p_lat.shape[1]]
                        mxy = par["seq_mxy"][:, : p_lat.shape[1]]
                        eb_p = par["seq_ext"][:, None, : p_lat.shape[1]] if "seq_ext" in par else None
                        if eb_p is not None:
                            d_ext_p = (9.0 + 0.032 * (10.0 ** (0.5 * p_mag.clamp_min(2.8))))[:, None, :]
                            pl_ext_p = jac_p[:, None, :] * d_ext_p / (2.0 * math.pi * ((dx_pe * dx_pe + dy_pe * dy_pe + d_ext_p * d_ext_p) ** 1.5))
                            pl_pe = (1.0 - eb_p) * pl_pe + eb_p * pl_ext_p
                            d_eff_p = (1.0 - eb_p.squeeze(1)) * d_pe.squeeze(1) + eb_p.squeeze(1) * d_ext_p.squeeze(1)
                        else:
                            d_eff_p = d_pe.squeeze(1)
                        z_np = self._aniso_polar_normalizer(d_eff_p, q12, mxy)
                        phi_pe = self._aniso_tilt_factor(
                            dx_pe, dy_pe, q12[:, None, :, 0], q12[:, None, :, 1], mxy[:, None, :, 0], mxy[:, None, :, 1]
                        )
                        pl_pe = pl_pe * (phi_pe / z_np[:, None, :])
                    lam_3d = lam_3d + (p_prod[:, None, :] * om_pe * pl_pe).sum(dim=-1)

                    i0_past, _ = _omori_panel_moments(p_ages, p_ages + horizon_days[:, None].to(dtype), c_days, p_omori)
                    f_box_p = self._hkj06_parent_box_mass(p_lat, p_lon, p_mag, past_mask)
                    comp_tf = comp_tf + (p_prod * i0_past.to(dtype) * f_box_p).sum(dim=-1)

                f_prod = k_eff[:, None] * (10.0 ** (alpha_etas * (mag.to(dtype) - c.mag_min).clamp(0.0, dm_max))) * mask_f
                diff_in = tau_ev[:, :, None] - tau_ev[:, None, :]  # (B, M, M): tau_j - tau_k
                causal_in = (diff_in > 1e-7) & mask[:, None, :]
                om_in = torch.where(causal_in, _omori_pdf(diff_in.clamp_min(0.0), c_days, p_omori), torch.zeros_like(diff_in))
                cos_f = torch.cos(torch.deg2rad(lat))
                jac_f = (111.32 * cos_f * 110.57) / depth_span
                dx_in = (lon[:, :, None] - lon[:, None, :]) * (111.32 * cos_f[:, None, :])
                dy_in = (lat[:, :, None] - lat[:, None, :]) * 110.57
                d_in_k = _hkj06_d_km(mag.to(dtype), c.hkj06_d0_km, c.hkj06_fd)[:, None, :]
                pl_in = jac_f[:, None, :] * d_in_k / (2.0 * math.pi * ((dx_in * dx_in + dy_in * dy_in + d_in_k * d_in_k) ** 1.5))
                lam_3d = lam_3d + ht[:, None] * (om_in * pl_in * f_prod[:, None, :]).sum(dim=-1)

                f_box_in = self._hkj06_parent_box_mass(lat, lon, mag.to(dtype), mask)
                comp_tf = comp_tf + ht * (f_prod * _omori_cdf((horizon_days[:, None].to(dtype) - tau_ev).clamp_min(0.0), c_days, p_omori) * f_box_in).sum(dim=-1)

                ll_ev_tf = torch.log(lam_3d.clamp_min(1e-30)) + self.log_magnitude(par, mag, lon=lon, lat=lat)
                return ht * (ll_ev_tf * mask_f).sum(dim=-1) - comp_tf

            lam_ev = mu_bg[:, None].expand_as(tau_ev)  # (B, M)
            comp_tf = mu_bg * horizon_days.to(dtype)

            # Contribution of pre-window past events (exact age-aware Omori!)
            if past_events is not None and past_mask is not None and bool(past_mask.any()):
                if past_mask.ndim == 2 and past_mask.shape[1] > 1:
                    p_act = max(1, int(past_mask.sum(dim=-1).max().item()))
                    if p_act < past_mask.shape[1]:
                        past_events = past_events[:, :p_act]
                        past_mask = past_mask[:, :p_act]
                p_ages = past_events[..., 0].to(dtype).clamp_min(0.0)
                p_mag = past_events[..., 4].to(dtype)
                p_prod = k_eff[:, None] * (10.0 ** (alpha_etas * (p_mag - self.cfg.mag_min).clamp(0.0, dm_max))) * past_mask.to(dtype)
                dt_pe = p_ages[:, None, :] + tau_ev[:, :, None]  # (B, M, E_past)
                lam_ev = lam_ev + (p_prod[:, None, :] * _omori_pdf(dt_pe, c_days, p_omori)).sum(dim=-1)
                i0_past, _ = _omori_panel_moments(p_ages, p_ages + horizon_days[:, None].to(dtype), c_days, p_omori)
                comp_tf = comp_tf + (p_prod * i0_past.to(dtype)).sum(dim=-1)

            # Causal in-window self-triggering (tau_k < tau_i, scaled by HT factor if subsampled)
            f_prod = k_eff[:, None] * (10.0 ** (alpha_etas * (mag.to(dtype) - self.cfg.mag_min).clamp(0.0, dm_max))) * mask_f
            diff_in = tau_ev[:, :, None] - tau_ev[:, None, :]  # (B, M, M): tau_i - tau_k
            causal_in = (diff_in > 1e-7) & mask[:, None, :]
            om_in = torch.where(causal_in, _omori_pdf(diff_in.clamp_min(0.0), c_days, p_omori), torch.zeros_like(diff_in))
            lam_ev = lam_ev + ht[:, None] * (om_in * f_prod[:, None, :]).sum(dim=-1)
            comp_tf = comp_tf + ht * (f_prod * _omori_cdf((horizon_days[:, None].to(dtype) - tau_ev).clamp_min(0.0), c_days, p_omori)).sum(dim=-1)

            ll_ev_tf = (
                self.log_space_depth(par, lon, lat, dep)
                + self.log_magnitude(par, mag)
                + torch.log(lam_ev.clamp_min(1e-12))
            )
            return ht * (ll_ev_tf * mask_f).sum(dim=-1) - comp_tf

        # T1-1 Role 2: Marginal issued-forecast scoring using exact Volterra time density m_t(tau)/F_t(Delta)
        # (falls back cleanly to uniform -log(Delta) when fut_dt is not supplied by legacy callers).
        if fut_dt is not None and "volterra_tau" in par:
            m_ev = self.conditional_mean_intensity(par, fut_dt, events=past_events, event_mask=past_mask)
            log_time_density = torch.log(m_ev.clamp_min(1e-12)) - torch.log(par["total"].clamp_min(1e-12))[:, None]
        else:
            log_time_density = -torch.log(horizon_days.clamp_min(1e-6))[:, None].expand_as(mag)

        if use_nb_dispersion and "r_disp" in par:
            n_ev = n_sub if future_count is None else future_count.to(par["total"].dtype)
            ll_marks = (
                self.log_space_depth(par, lon, lat, dep)
                + self.log_magnitude(par, mag, lon=lon, lat=lat)
                + log_time_density
            )
            # A1+A2: Horvitz-Thompson unbiased mark sum consistent with uncapped n_ev!
            return ht * (ll_marks * mask_f).sum(dim=-1) + self.nb_count_log_janossy(n_ev, par["total"], par["r_disp"])

        ll_ev = (
            self.log_space_depth(par, lon, lat, dep)
            + self.log_magnitude(par, mag, lon=lon, lat=lat)
            + torch.log(par["total"].clamp_min(1e-12))[:, None]
            + log_time_density
        )
        return ht * (ll_ev * mask_f).sum(dim=-1) - par["total"]

    def _mean_event_moment_nm(self, par: dict[str, torch.Tensor]) -> torch.Tensor:
        """Closed-form truncated Gutenberg-Richter mean seismic moment E[M_0] (N*m)."""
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
        return m0_min * (beta / norm) * integral

    def implied_moment_rate_nm_yr(
        self,
        par: dict[str, torch.Tensor],
        horizon_days: torch.Tensor,
    ) -> torch.Tensor:
        annual_count = par["total"] * (365.25 / horizon_days.clamp_min(1e-6))
        return annual_count * self._mean_event_moment_nm(par)

    def secular_moment_rate_nm_yr(self, par: dict[str, torch.Tensor]) -> torch.Tensor:
        """Long-run stationary Hawkes secular moment rate ``(mu_sec / (1 - n)) * 365.25 * E[M_0]`` (A4/T1-1)."""
        mu_ref = par["mu_bg"] if self.cfg.enable_spatial_field_jepa else par.get("mu_sec", par["mu_bg"])
        n_b = par["branching_ratio"].clamp(0.0, 0.95)
        secular_annual_count = (mu_ref / (1.0 - n_b)) * 365.25
        return secular_annual_count * self._mean_event_moment_nm(par)

    def _decomposed_cell_rates(
        self,
        par: dict[str, torch.Tensor],
        precomputed_iso: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Expected counts per spatial cell ``(B, n_cells)``: background + sub-M2.8 micro-triggering + per-parent HKJ06/Volterra."""
        bg_cells = par["bg_count"][:, None] * par["bg_cell_dist"]
        if "sub_trig_cells" in par:
            bg_cells = bg_cells + par["sub_trig_cells"]
        if "trig_events" not in par or "trig_mask" not in par:
            return bg_cells
        pev = par["trig_events"]
        pmk = par["trig_mask"]
        w1 = par["trig_w_1st"]
        wc = par["trig_w_casc"]
        la_p, lo_p, mg_p = pev[..., 1], pev[..., 2], pev[..., 4]
        q12 = par["seq_q12"][:, : pev.shape[1]] if "seq_q12" in par else None
        mxy = par["seq_mxy"][:, : pev.shape[1]] if "seq_mxy" in par else None
        eb = par["seq_ext"][:, : pev.shape[1]] if "seq_ext" in par else None
        p_iso1 = precomputed_iso[0] if precomputed_iso is not None else None
        p_isoc = precomputed_iso[1] if precomputed_iso is not None else None
        f1_cells = self._hkj06_parent_cell_masses(
            la_p, lo_p, mg_p, pmk, extra_d_km=0.0, q12=q12, mxy=mxy, ext_blend=eb, precomputed_iso=p_iso1
        )
        fc_cells = self._hkj06_parent_cell_masses(
            la_p, lo_p, mg_p, pmk, extra_d_km=self.cfg.cascade_d_extra_km, q12=q12, mxy=mxy, ext_blend=eb, precomputed_iso=p_isoc
        )
        trig_cells = torch.einsum("be,bec->bc", w1, f1_cells) + torch.einsum("be,bec->bc", wc, fc_cells)
        return bg_cells + trig_cells

    def regime_modulation_penalty(self, par: dict[str, torch.Tensor]) -> torch.Tensor:
        """Sparsity (L1) + Frobenius/output L2 shrinkage keeping uninformative deviations at exact 0."""
        if not bool(self.etas_decomposed_active.item()) or "d_ln_bg" not in par:
            return par["total"].new_zeros(())
        db = par["d_ln_bg"]
        ds = par["d_ln_seq"]
        dv = par["d_bval"]
        dz = par["d_zone"]
        out_l2 = db.pow(2).mean() + 0.5 * dz.pow(2).mean() + 1.5 * ds.pow(2).mean() + 2.5 * dv.pow(2).mean()
        w_l2 = (
            self.bg_rate_res.weight.pow(2).sum()
            + 0.35 * self.bg_zone_res.weight.pow(2).sum()
            + 1.2 * self.trig_gain_res.weight.pow(2).sum()
            + 2.0 * self.bval_res.weight.pow(2).sum()
        )
        pen = (
            0.018 * (db.abs().mean() + 0.45 * dz.abs().mean() + ds.abs().mean()) + 0.035 * out_l2 + 0.015 * w_l2
            if self.cfg.tectonic_floor_additive
            else 0.04 * out_l2 + 0.015 * w_l2
        )
        if "pos_c_prop" in par:
            cp = par["pos_c_prop"]
            cn = par["pos_c_nuc"]
            cs = par["pos_c_sub"]
            cb = par["d_bval_cell"]
            pen = pen + (
                0.010 * (cp.abs().mean() + 0.6 * cn.abs().mean() + 0.4 * cs.abs().mean())
                + 0.015 * (cp.pow(2).mean() + 0.4 * cn.pow(2).mean() + 0.3 * cs.pow(2).mean() + 2.0 * cb.pow(2).mean())
                + 0.008 * (
                    self.cell_bg_prop_res.weight.pow(2).sum()
                    + self.cell_bg_nuc_res.weight.pow(2).sum()
                    + self.cell_sub_trig_res.weight.pow(2).sum()
                    + 2.0 * self.cell_bval_res.weight.pow(2).sum()
                )
            )
        if "d_k_seq" in par:
            dk = par["d_k_seq"]
            sq = par["seq_q12"]
            sm = par["seq_mxy"]
            pen = pen + (
                0.016 * (dk.pow(2).mean() + 0.45 * sq.pow(2).mean() + 0.6 * sm.pow(2).mean())
                + 0.008 * (self.seq_vital_res.weight.pow(2).sum() + 0.5 * self.seq_aniso_res.weight.pow(2).sum())
            )
        return pen

    def spatial_cell_probs(self, par: dict[str, torch.Tensor]) -> torch.Tensor:
        """Normalized spatial cell probabilities ``(B, n_cells)`` including background floor."""
        if bool(self.etas_decomposed_active.item()) and "bg_cell_dist" in par:
            cell_rates = self._decomposed_cell_rates(par)
            return cell_rates / cell_rates.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        c = self.cfg
        w = par["logw"].exp()
        fg = torch.einsum("bk,bck->bc", w, par["cell_k"])
        return (1.0 - c.bg_uniform_eps) * fg + c.bg_uniform_eps * self.bg_cell_probs[None, :]

    def grid_rates(
        self,
        par: dict[str, torch.Tensor],
        mag_edges: torch.Tensor,
        precomputed_iso: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        mmax = torch.maximum(par["mmax"], self.mmax_obs)
        m0 = self.cfg.mag_min
        if bool(self.etas_decomposed_active.item()) and "bg_cell_dist" in par:
            cell_rates = self._decomposed_cell_rates(par, precomputed_iso=precomputed_iso)
            if "d_bval_cell" in par:
                b_cell = (par["b_val"][:, None] + par["d_bval_cell"]).clamp(0.55, 1.48)
                beta_c = (b_cell * LN10)[:, :, None]  # (B, n_cells, 1)
                c_edges = mag_edges.to(device=beta_c.device, dtype=beta_c.dtype)[None, None, :].clamp(
                    min=m0, max=float(mmax.detach())
                )
                denom_c = (1.0 - torch.exp(-beta_c * (mmax - m0))).clamp_min(1e-8)
                cdf_c = (1.0 - torch.exp(-beta_c * (c_edges - m0))) / denom_c
                pm_c = (cdf_c[:, :, 1:] - cdf_c[:, :, :-1]).clamp_min(0.0)
                pm_c = pm_c / pm_c.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                return cell_rates[:, :, None] * pm_c
            beta = par["beta"][:, None]
            clamped_edges = mag_edges.to(device=beta.device, dtype=beta.dtype)[None, :].clamp(min=m0, max=float(mmax.detach()))
            denom = (1.0 - torch.exp(-beta * (mmax - m0))).clamp_min(1e-8)
            cdf = (1.0 - torch.exp(-beta * (clamped_edges - m0))) / denom
            pm = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
            pm = pm / pm.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return cell_rates[:, :, None] * pm[:, None, :]
        beta = par["beta"][:, None]
        clamped_edges = mag_edges.to(device=beta.device, dtype=beta.dtype)[None, :].clamp(min=m0, max=float(mmax.detach()))
        denom = (1.0 - torch.exp(-beta * (mmax - m0))).clamp_min(1e-8)
        cdf = (1.0 - torch.exp(-beta * (clamped_edges - m0))) / denom
        pm = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
        pm = pm / pm.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        spatial_cell = self.spatial_cell_probs(par)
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

        # Audit V10 in sample_scenarios (§6.6): compute exact in-disc component probability
        # masses via conditional-normal 1D integration along latitude over (domain ∩ disc),
        # divided by the exact domain normalizer par["norm_k"] from _rotated_cell_masses.
        # Replaces coarse 3x3 Gauss-Legendre nodes which erred on narrow fault lineaments.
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
        wk_q = np.exp(-np.clip(quad_arg + log_norm_q, -60.0, 60.0)) * qa_np[:, None]  # fallback only

        if site_lat is not None and site_lon is not None and local_radius_km is not None:
            cos_lat = math.cos(math.radians(site_lat))
            r_km_q = np.hypot((qx_np - site_lon) * 111.32 * cos_lat, (qy_np - site_lat) * 110.57)
            in_disc_q = r_km_q <= local_radius_km

            if "norm_k" in par:
                norm_k_exact = par["norm_k"][b].detach().cpu().numpy().astype(np.float64)
            else:
                # Caller passed a manually constructed par dict without precomputed norm_k:
                # compute exact domain normalizer via conditional-normal cell quadrature.
                cell_m = self._rotated_cell_masses(
                    par["mu_lon"][b],
                    par["mu_lat"][b],
                    par["ls_maj"][b],
                    par["ls_min"][b],
                    par["theta"][b],
                )
                norm_k_exact = cell_m.sum(dim=0).detach().cpu().numpy().astype(np.float64)
            norm_k_exact = np.maximum(norm_k_exact, 1e-12)
            p_in_disc = np.zeros(K + 1, dtype=np.float64)

            gl_x, gl_w = np.polynomial.legendre.leggauss(64)
            lat_disc_lo = max(c.min_lat, site_lat - local_radius_km / 110.57)
            lat_disc_hi = min(c.max_lat, site_lat + local_radius_km / 110.57)

            if lat_disc_hi > lat_disc_lo + 1e-12:
                ct_k = np.cos(theta)
                st_k = np.sin(theta)
                sxx = (s_maj * ct_k) ** 2 + (s_min * st_k) ** 2
                syy = (s_maj * st_k) ** 2 + (s_min * ct_k) ** 2
                sxy = (s_maj ** 2 - s_min ** 2) * ct_k * st_k
                sy = np.sqrt(np.maximum(syy, 1e-12))
                sx_cond = np.sqrt(np.maximum(sxx - (sxy ** 2) / np.maximum(syy, 1e-12), 1e-12))
                inv_rt2 = 1.0 / math.sqrt(2.0)

                for k_i in range(K):
                    y_lo_k = max(lat_disc_lo, float(mu_lat[k_i] - 7.0 * sy[k_i]))
                    y_hi_k = min(lat_disc_hi, float(mu_lat[k_i] + 7.0 * sy[k_i]))
                    if y_hi_k <= y_lo_k + 1e-12:
                        p_in_disc[k_i] = 0.0
                        continue
                    y_pts = 0.5 * (y_hi_k - y_lo_k) * gl_x + 0.5 * (y_hi_k + y_lo_k)
                    wy = 0.5 * (y_hi_k - y_lo_k) * gl_w
                    dy_km = (y_pts - site_lat) * 110.57
                    rem_km = np.sqrt(np.maximum(local_radius_km ** 2 - dy_km ** 2, 0.0))
                    dx_deg = rem_km / max(111.32 * cos_lat, 1e-6)
                    x_lo = np.maximum(c.min_lon, site_lon - dx_deg)
                    x_hi = np.minimum(c.max_lon, site_lon + dx_deg)
                    valid_y = x_hi > x_lo + 1e-12
                    if not np.any(valid_y):
                        p_in_disc[k_i] = 0.0
                        continue
                    y_v = y_pts[valid_y]
                    wy_v = wy[valid_y]
                    mu_xc = mu_lon[k_i] + (sxy[k_i] / max(syy[k_i], 1e-12)) * (y_v - mu_lat[k_i])
                    p_x = 0.5 * (
                        scipy_erf_np((x_hi[valid_y] - mu_xc) / (sx_cond[k_i] * math.sqrt(2.0)))
                        - scipy_erf_np((x_lo[valid_y] - mu_xc) / (sx_cond[k_i] * math.sqrt(2.0)))
                    )
                    phi_y = np.exp(-0.5 * ((y_v - mu_lat[k_i]) / sy[k_i]) ** 2) / (math.sqrt(2.0 * math.pi) * sy[k_i])
                    mass_in_disc = float(np.sum(wy_v * phi_y * np.maximum(p_x, 0.0)))
                    p_in_disc[k_i] = float(np.clip(mass_in_disc / norm_k_exact[k_i], 0.0, 1.0))

                # Exact cell-disc intersection fraction for background component K
                lon_edges_bg = np.linspace(c.min_lon, c.max_lon, c.n_grid_lon + 1)
                lat_edges_bg = np.linspace(c.min_lat, c.max_lat, c.n_grid_lat + 1)
                dlon_b = (c.max_lon - c.min_lon) / c.n_grid_lon
                dlat_b = (c.max_lat - c.min_lat) / c.n_grid_lat
                cell_area_b = dlon_b * dlat_b
                bg_cell_np = self.bg_cell_probs.detach().cpu().numpy().astype(np.float64)
                gl16_x, gl16_w = np.polynomial.legendre.leggauss(16)
                bg_disc_mass = 0.0
                for idx_c in range(bg_cell_np.size):
                    i_la, i_lo = divmod(idx_c, c.n_grid_lon)
                    cy0 = max(lat_edges_bg[i_la], lat_disc_lo)
                    cy1 = min(lat_edges_bg[i_la + 1], lat_disc_hi)
                    if cy1 <= cy0 + 1e-12:
                        continue
                    ys_c = 0.5 * (cy1 - cy0) * gl16_x + 0.5 * (cy1 + cy0)
                    wy_c = 0.5 * (cy1 - cy0) * gl16_w
                    rem_c = np.sqrt(np.maximum(local_radius_km ** 2 - ((ys_c - site_lat) * 110.57) ** 2, 0.0))
                    dx_c = rem_c / max(111.32 * cos_lat, 1e-6)
                    cx0 = np.maximum(lon_edges_bg[i_lo], site_lon - dx_c)
                    cx1 = np.minimum(lon_edges_bg[i_lo + 1], site_lon + dx_c)
                    area_inter = float(np.sum(wy_c * np.maximum(cx1 - cx0, 0.0)))
                    bg_disc_mass += bg_cell_np[idx_c] * (area_inter / max(cell_area_b, 1e-15))
                p_in_disc[K] = float(np.clip(bg_disc_mass, 0.0, 1.0))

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
        use_disc = site_lat is not None and site_lon is not None and local_radius_km is not None

        # Audit F22: the background component's target density is the one in
        # log_space_depth, eps * bg_cell_probs[cell(x)] / cell_area (non-uniform once
        # set_historical_spatial_prior is called), restricted to the disc; its weight
        # w_p_cond[K] / w_q_cond[K] assumes the proposal draws from that same
        # conditional density. The old code drew uniformly in the disc (or region), so
        # w = p/q was wrong for every background draw. Draw a cell with probability
        # proportional to bg_cell_probs among the cells that meet the disc, a point
        # uniformly inside it, and reject points outside the disc: accepted points have
        # density proportional to bg_cell_probs[cell(x)] 1{x in disc}, exactly the target.
        lon_edges_np = np.linspace(c.min_lon, c.max_lon, c.n_grid_lon + 1)
        lat_edges_np = np.linspace(c.min_lat, c.max_lat, c.n_grid_lat + 1)
        dlon_bg = (c.max_lon - c.min_lon) / c.n_grid_lon
        dlat_bg = (c.max_lat - c.min_lat) / c.n_grid_lat
        bg_p_np = self.bg_cell_probs.detach().cpu().numpy().astype(np.float64)
        bg_cells = np.arange(bg_p_np.size)
        if use_disc:
            ii_lat, ii_lon = np.divmod(bg_cells, c.n_grid_lon)
            near_x = np.clip(site_lon, lon_edges_np[ii_lon], lon_edges_np[ii_lon + 1])
            near_y = np.clip(site_lat, lat_edges_np[ii_lat], lat_edges_np[ii_lat + 1])
            meets = np.hypot((near_x - site_lon) * 111.32 * cos_lat, (near_y - site_lat) * 110.57) <= local_radius_km
            bg_cells = bg_cells[meets]
        bg_cand_p = bg_p_np[bg_cells]
        if bg_cells.size > 0 and bg_cand_p.sum() > 0:
            bg_cand_p = bg_cand_p / bg_cand_p.sum()
        else:  # background has no mass here; w_p_cond[K] = 0 so it is never drawn
            bg_cells, bg_cand_p = np.arange(bg_p_np.size), np.full(bg_p_np.size, 1.0 / bg_p_np.size)

        def _propose(kk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            """One candidate per entry of kk from component kk's unrestricted density, and
            whether it lies in the sampling domain (region, and disc if any)."""
            x_try = np.empty(len(kk), dtype=np.float64)
            y_try = np.empty(len(kk), dtype=np.float64)
            is_bg = kk == K
            if np.any(is_bg):
                n_bg = int(is_bg.sum())
                cell = bg_cells[rng.choice(bg_cells.size, size=n_bg, p=bg_cand_p)]
                i_la, i_lo = np.divmod(cell, c.n_grid_lon)
                x_try[is_bg] = lon_edges_np[i_lo] + dlon_bg * rng.random(n_bg)
                y_try[is_bg] = lat_edges_np[i_la] + dlat_bg * rng.random(n_bg)
            fg_m = ~is_bg
            if np.any(fg_m):
                kf = kk[fg_m]
                u_par = rng.normal(0.0, s_maj[kf])
                u_perp = rng.normal(0.0, s_min[kf])
                ct, st = np.cos(theta[kf]), np.sin(theta[kf])
                x_try[fg_m] = mu_lon[kf] + u_par * ct - u_perp * st
                y_try[fg_m] = mu_lat[kf] + u_par * st + u_perp * ct
            ok = (x_try >= c.min_lon) & (x_try <= c.max_lon) & (y_try >= c.min_lat) & (y_try <= c.max_lat)
            if use_disc:
                r_try = np.hypot((x_try - site_lon) * 111.32 * cos_lat, (y_try - site_lat) * 110.57)
                ok &= r_try <= local_radius_km
            return x_try, y_try, ok

        todo = np.arange(n_draws)
        for _ in range(40):
            if todo.size == 0:
                break
            x_try, y_try, ok = _propose(comp[todo])
            lons[todo[ok]] = x_try[ok]
            lats[todo[ok]] = y_try[ok]
            todo = todo[~ok]

        # Audit F22: keep rejecting (vectorised) for components with a small in-domain
        # mass before falling back; the quadrature-node fallback below is not a draw
        # from f_k restricted to the disc, so its weights are only approximate.
        still = []
        for idx_rem in todo:
            kk_rep = np.full(20000, comp[idx_rem])
            for _ in range(50):
                x_try, y_try, ok = _propose(kk_rep)
                if ok.any():
                    j = int(np.flatnonzero(ok)[0])
                    lons[idx_rem], lats[idx_rem] = x_try[j], y_try[j]
                    break
            else:
                still.append(idx_rem)
        todo = np.asarray(still, dtype=int)
        n_approx_fallback = int(todo.size)

        if todo.size > 0:
            # Approximate last resort (quadrature node + jitter, not f_c restricted to the
            # disc); only reached after 1e6 rejected candidates, counted in n_approx_fallback.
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
            "n_approx_fallback": n_approx_fallback,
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
    """Explicit variance-hinge + off-diagonal covariance decorrelation on backbone z.

    Audit JEPA F10: when batch size ``n <= d`` (rank-deficient empirical covariance),
    applies shrinkage scaling ``min(1, (n - 1) / d)`` to the off-diagonal covariance
    penalty so sampling noise from small batches cannot spuriously collapse valid modes.
    """
    n, d = z.shape
    if n < 4:
        return z.new_zeros(())
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(target_std - std).mean()
    cov = (zc.T @ zc) / (n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    shrink = min(1.0, float(n - 1) / max(float(d), 1.0))
    cov_loss = shrink * (off_diag.pow(2).sum()) / d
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


class _MacroSingleBlockEncoder(nn.Module):
    """Shared single-block encoder for a disjoint ``(16, 4)`` 60-day macro innovation block."""

    def __init__(self, n_zones: int = 16, in_dim: int = 4, out_dim: int = 12):
        super().__init__()
        self.n_zones = int(n_zones)
        self.zone_mlp = nn.Sequential(
            nn.Linear(in_dim, 12),
            nn.GELU(),
            nn.Linear(12, 8),
        )
        self.head = nn.Sequential(
            nn.Linear(self.n_zones * 8, out_dim),
            nn.LayerNorm(out_dim, elementwise_affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., n_zones, in_dim)
        lead = x.shape[:-2]
        hz = self.zone_mlp(x).reshape(*lead, self.n_zones * 8)
        return self.head(hz)


class _CausalBlockAggregator1D(nn.Module):
    """Causal temporal aggregator pooling ``K`` disjoint ``< t0`` single-block embeddings into ``z_l(t0)``."""

    def __init__(self, k_blocks: int, dim: int):
        super().__init__()
        self.k_blocks = int(k_blocks)
        self.dim = int(dim)
        self.pos_emb = nn.Parameter(torch.randn(1, self.k_blocks, self.dim) * 0.04)
        self.attn = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.GELU(),
            nn.Linear(self.dim, 1),
        )
        self.fuse = nn.Sequential(
            nn.Linear(2 * self.dim, 2 * self.dim),
            nn.GELU(),
            nn.Linear(2 * self.dim, self.dim),
            nn.LayerNorm(self.dim, elementwise_affine=False),
        )

    def forward(self, h_seq: torch.Tensor, block_obs_mask: torch.Tensor | None = None) -> torch.Tensor:
        # h_seq: (N, K, D), ordered oldest (0) -> most recent (K-1) strictly < t0
        if block_obs_mask is None:
            hp = h_seq + self.pos_emb[:, : h_seq.shape[1], :]
            w = torch.softmax(self.attn(hp), dim=1)  # (N, K, 1)
            pooled = (w * hp).sum(dim=1)
            recent = hp[:, -1, :]
            return self.fuse(torch.cat([recent, pooled], dim=-1))

        mk = (block_obs_mask > 0.5).to(h_seq.dtype)  # (N, K)
        if bool((mk > 0.5).all()):
            hp = h_seq + self.pos_emb[:, : h_seq.shape[1], :]
            w = torch.softmax(self.attn(hp), dim=1)
            pooled = (w * hp).sum(dim=1)
            recent = hp[:, -1, :]
            return self.fuse(torch.cat([recent, pooled], dim=-1))

        has_any = mk.sum(dim=1, keepdim=True) > 0.5  # (N, 1)
        hp = (h_seq + self.pos_emb[:, : h_seq.shape[1], :]) * mk[:, :, None]
        logits = self.attn(hp).masked_fill(mk[:, :, None] <= 0.5, -1e9)
        w = torch.where(has_any[:, :, None], torch.softmax(logits, dim=1), torch.zeros_like(logits))
        pooled = (w * hp).sum(dim=1)
        recent = hp[:, -1, :]
        out = self.fuse(torch.cat([recent, pooled], dim=-1))
        return torch.where(has_any, out, torch.zeros_like(out))


class B1NestedAnisotropicHead(nn.Module):
    """Float64-exact B1-nested anisotropic & multi-scale point-process readout (PLAN_GATE_C_AMENDMENT.md §1).

    Implements:
        lambda_w(c, m) = lambda^bg_{B1,w}(c, m) * exp(u_bg(z_reg, z_cell))
                       + lambda^rem_{B1,w}(c, m)
                       + sum_{i in P_w} exp(d_{k,i}) [w^(1)_{B1,w,i} f_aniso(c | x_i, Q_i)
                                                    + w^(casc)_{B1,w,i} f_aniso,casc(c | x_i, Q_i)]
                         * P_{B1}(m | d_{b,c}, m_max=8.0)

    All linear multipliers are ``bias=False`` and zero-initialized (``nn.init.zeros_``), with
    additive ReLU floors and moment-rate floors disabled, so at initialization and at ``z == center``
    (or ``constant_latent=True`` / ``z == 0``) the model reproduces ``B1_ml`` to ``< 1e-12`` in ``float64``.
    """

    def __init__(
        self,
        cfg: AnisotropicPPConfig,
        d_macro: int = 12,
        d_cell: int = 6,
        d_fast: int = 6,
        max_aniso_parents: int = 96,
        active_scales: tuple[str, ...] = ("macro", "meso", "fast"),
    ):
        super().__init__()
        self.cfg = cfg
        self.d_macro = int(d_macro)
        self.d_cell = int(d_cell)
        self.d_fast = int(d_fast)
        self.max_aniso_parents = int(max_aniso_parents)
        self.active_scales = tuple(active_scales)
        n_cells = cfg.n_grid_lat * cfg.n_grid_lon
        self.n_cells = n_cells

        lon_edges = np.linspace(cfg.min_lon, cfg.max_lon, cfg.n_grid_lon + 1)
        lat_edges = np.linspace(cfg.min_lat, cfg.max_lat, cfg.n_grid_lat + 1)
        lon_c = 0.5 * (lon_edges[:-1] + lon_edges[1:])
        lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
        cy_g, cx_g = np.meshgrid(lat_c, lon_c, indexing="ij")
        cy_f = cy_g.reshape(-1)
        cx_f = cx_g.reshape(-1)

        z_lat_c = np.linspace(
            cfg.min_lat + 0.125 * (cfg.max_lat - cfg.min_lat),
            cfg.max_lat - 0.125 * (cfg.max_lat - cfg.min_lat),
            4,
        )
        z_lon_c = np.linspace(
            cfg.min_lon + 0.125 * (cfg.max_lon - cfg.min_lon),
            cfg.max_lon - 0.125 * (cfg.max_lon - cfg.min_lon),
            4,
        )
        zy_g, zx_g = np.meshgrid(z_lat_c, z_lon_c, indexing="ij")
        sig_lat = 0.28 * max(cfg.max_lat - cfg.min_lat, 1e-3)
        sig_lon = 0.28 * max(cfg.max_lon - cfg.min_lon, 1e-3)
        basis_raw = np.exp(
            -0.5
            * (
                ((cy_f[:, None] - zy_g.reshape(1, -1)) / sig_lat) ** 2
                + ((cx_f[:, None] - zx_g.reshape(1, -1)) / sig_lon) ** 2
            )
        )
        basis_norm = basis_raw / np.maximum(basis_raw.sum(axis=1, keepdims=True), 1e-12)

        self.register_buffer("zone_basis_64", torch.tensor(basis_norm, dtype=torch.float64), persistent=False)
        self.register_buffer("cell_cy_64", torch.tensor(cy_f, dtype=torch.float64), persistent=False)
        self.register_buffer("cell_cx_64", torch.tensor(cx_f, dtype=torch.float64), persistent=False)

        self.register_buffer("z_macro_center", torch.zeros((1, self.d_macro), dtype=torch.float64))
        self.register_buffer("z_cell_center", torch.zeros((1, 1, self.d_cell), dtype=torch.float64))
        self.register_buffer("z_fast_center", torch.zeros((1, 1, self.d_fast), dtype=torch.float64))

        d_cf = self.d_cell + self.d_fast
        self.bg_reg_lin = nn.Linear(self.d_macro, 1, bias=False, dtype=torch.float64)
        self.bg_zone_lin = nn.Linear(self.d_macro, cfg.n_regime_zones, bias=False, dtype=torch.float64)
        self.bg_cell_lin = nn.Linear(d_cf, 1, bias=False, dtype=torch.float64)
        self.prod_reg_lin = nn.Linear(self.d_macro, 1, bias=False, dtype=torch.float64)
        self.prod_seq_lin = nn.Linear(d_cf, 1, bias=False, dtype=torch.float64)
        self.aniso_seq_lin = nn.Linear(d_cf, 4, bias=False, dtype=torch.float64)
        self.bval_reg_lin = nn.Linear(self.d_macro, 1, bias=False, dtype=torch.float64)
        self.bval_cell_lin = nn.Linear(d_cf, 1, bias=False, dtype=torch.float64)
        self.reset_to_zero()

    @torch.no_grad()
    def reset_to_zero(self) -> None:
        for mod in (
            self.bg_reg_lin,
            self.bg_zone_lin,
            self.bg_cell_lin,
            self.prod_reg_lin,
            self.prod_seq_lin,
            self.aniso_seq_lin,
            self.bval_reg_lin,
            self.bval_cell_lin,
        ):
            nn.init.zeros_(mod.weight)

    @torch.no_grad()
    def init_small_symmetry_break(self, std: float = 0.008, seed: int = 404) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        for mod in (
            self.bg_reg_lin,
            self.bg_zone_lin,
            self.bg_cell_lin,
            self.prod_reg_lin,
            self.prod_seq_lin,
            self.aniso_seq_lin,
            self.bval_reg_lin,
            self.bval_cell_lin,
        ):
            w_cpu = float(std) * torch.randn(mod.weight.shape, generator=gen, dtype=torch.float64)
            mod.weight.copy_(w_cpu.to(mod.weight.device))

    @torch.no_grad()
    def set_latent_centers(
        self,
        z_macro_tr: torch.Tensor,
        z_cell_tr: torch.Tensor,
        z_fast_tr: torch.Tensor,
    ) -> None:
        self.z_macro_center.copy_(z_macro_tr.to(torch.float64).mean(dim=0, keepdim=True))
        self.z_cell_center.copy_(z_cell_tr.to(torch.float64).mean(dim=(0, 1), keepdim=True))
        self.z_fast_center.copy_(z_fast_tr.to(torch.float64).mean(dim=(0, 1), keepdim=True))

    @torch.no_grad()
    def update_latent_centers_ema(
        self,
        z_macro_b: torch.Tensor,
        z_cell_b: torch.Tensor,
        z_fast_b: torch.Tensor,
        momentum: float = 0.90,
    ) -> None:
        m = float(momentum)
        self.z_macro_center.mul_(m).add_(z_macro_b.detach().to(torch.float64).mean(dim=0, keepdim=True), alpha=1.0 - m)
        self.z_cell_center.mul_(m).add_(z_cell_b.detach().to(torch.float64).mean(dim=(0, 1), keepdim=True), alpha=1.0 - m)
        self.z_fast_center.mul_(m).add_(z_fast_b.detach().to(torch.float64).mean(dim=(0, 1), keepdim=True), alpha=1.0 - m)

    @staticmethod
    def prepare_device_decomposition(
        decomp: dict,
        mag_edges: tuple[float, ...] | list[float],
        device: torch.device,
    ) -> dict[str, Any]:
        """Upload compact B1 parent decomposition arrays once per split in ``torch.float64``."""
        m0_tgt = float(decomp["m0_tgt"])
        m_max = float(decomp["m_max"])
        edges_clamped = np.clip(np.asarray(mag_edges, dtype=np.float64), m0_tgt, m_max)
        n_win = int(np.asarray(decomp["lambda_bg_cells_64"]).shape[0])
        n_mag = int(len(edges_clamped) - 1)
        w_det = (
            np.asarray(decomp["win_bin_detect_64"], dtype=np.float64)
            if "win_bin_detect_64" in decomp
            else np.ones((n_win, n_mag), dtype=np.float64)
        )
        return {
            "lambda_bg_cells_64": torch.from_numpy(np.asarray(decomp["lambda_bg_cells_64"], dtype=np.float64)).to(device),
            "lambda_rem_cells_64": torch.from_numpy(np.asarray(decomp["lambda_rem_cells_64"], dtype=np.float64)).to(device),
            "pm_rel_64": torch.from_numpy(np.asarray(decomp["pm_rel_64"], dtype=np.float64)).to(device),
            "win_bin_detect_64": torch.from_numpy(w_det).to(device),
            "w1_m28_64": torch.from_numpy(np.asarray(decomp["w1_m28_64"], dtype=np.float64)).to(device),
            "wc_m28_64": torch.from_numpy(np.asarray(decomp["wc_m28_64"], dtype=np.float64)).to(device),
            "parent_mask": torch.from_numpy(np.asarray(decomp["parent_mask"], dtype=bool)).to(device),
            "parent_uid_idx": torch.from_numpy(np.asarray(decomp["parent_uid_idx"], dtype=np.int64)).to(device),
            "parent_cell_idx": torch.from_numpy(np.asarray(decomp["parent_cell_idx"], dtype=np.int64)).to(device),
            "unique_f1_iso_64": torch.from_numpy(np.asarray(decomp["unique_f1_iso_64"], dtype=np.float64)).to(device),
            "unique_fc_iso_64": torch.from_numpy(np.asarray(decomp["unique_fc_iso_64"], dtype=np.float64)).to(device),
            "unique_lat_64": torch.from_numpy(np.asarray(decomp["unique_lat_64"], dtype=np.float64)).to(device),
            "unique_lon_64": torch.from_numpy(np.asarray(decomp["unique_lon_64"], dtype=np.float64)).to(device),
            "unique_d1_km_64": torch.from_numpy(np.asarray(decomp["unique_d1_km_64"], dtype=np.float64)).to(device),
            "mag_edges_clamped_64": torch.from_numpy(edges_clamped).to(device),
            "b_B1": float(decomp["b_B1"]),
            "m_max": m_max,
            "m0_tgt": m0_tgt,
            "d_extra": float(decomp["d_extra"]),
        }

    def _apply_clamping(
        self,
        z_macro: torch.Tensor,
        z_cell: torch.Tensor,
        z_fast: torch.Tensor,
        constant_latent: bool,
        clamp_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = z_macro.shape[0]
        if constant_latent or clamp_mode == "all_zero":
            return (
                torch.zeros((B, self.d_macro), dtype=torch.float64, device=z_macro.device),
                torch.zeros((B, self.n_cells, self.d_cell), dtype=torch.float64, device=z_macro.device),
                torch.zeros((B, self.n_cells, self.d_fast), dtype=torch.float64, device=z_macro.device),
            )
        zm = z_macro.to(torch.float64) - self.z_macro_center
        zc = z_cell.to(torch.float64) - self.z_cell_center
        zf = z_fast.to(torch.float64) - self.z_fast_center
        if "macro" not in self.active_scales:
            zm = torch.zeros_like(zm)
        if "meso" not in self.active_scales:
            zc = torch.zeros_like(zc)
        if "fast" not in self.active_scales:
            zf = torch.zeros_like(zf)
        if clamp_mode in ("only_slow", "only_macro"):
            zc = torch.zeros_like(zc)
            zf = torch.zeros_like(zf)
        elif clamp_mode in ("only_meso", "only_cell"):
            zm = torch.zeros_like(zm)
            zf = torch.zeros_like(zf)
        elif clamp_mode in ("only_fast", "only_seq"):
            zm = torch.zeros_like(zm)
            zc = torch.zeros_like(zc)
        elif clamp_mode in ("slow_plus_cell", "macro_plus_meso", "clamp_seq", "clamp_fast"):
            zf = torch.zeros_like(zf)
        elif clamp_mode in ("clamp_slow", "clamp_macro"):
            zm = torch.zeros_like(zm)
        elif clamp_mode in ("clamp_cell", "clamp_meso"):
            zc = torch.zeros_like(zc)
        return zm, zc, zf

    def forward_rates_64(
        self,
        z_macro: torch.Tensor,
        z_cell: torch.Tensor,
        z_fast_field: torch.Tensor,
        dev_decomp: dict[str, Any],
        window_indices: torch.Tensor,
        constant_latent: bool = False,
        clamp_mode: str = "none",
        gamma_damping: float = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate ``(B, n_cells, n_mag)`` grid rates in exact ``torch.float64``."""
        g_damp = float(gamma_damping)
        if constant_latent or g_damp == 0.0:
            zm, zc, zf = self._apply_clamping(z_macro, z_cell, z_fast_field, True, "all_zero")
            g_damp = 0.0
        else:
            zm, zc, zf = self._apply_clamping(z_macro, z_cell, z_fast_field, False, clamp_mode)
        B = zm.shape[0]
        z_cf = torch.cat([zc, zf], dim=-1)  # (B, n_cells, d_cell + d_fast)

        u_bg_reg = 0.40 * torch.tanh(self.bg_reg_lin(zm))  # (B, 1)
        uz_raw = 0.50 * torch.tanh(self.bg_zone_lin(zm))   # (B, 16)
        u_bg_zone = (uz_raw - uz_raw.mean(dim=-1, keepdim=True)) @ self.zone_basis_64.T  # (B, n_cells)
        u_bg_cell = 0.70 * torch.tanh(self.bg_cell_lin(z_cf).squeeze(-1))                # (B, n_cells)
        u_bg = g_damp * (u_bg_reg + u_bg_zone + u_bg_cell)
        bg_mult = torch.exp(u_bg)

        d_b_reg = 0.08 * torch.tanh(self.bval_reg_lin(zm))                               # (B, 1)
        d_b_cell_loc = 0.12 * torch.tanh(self.bval_cell_lin(z_cf).squeeze(-1))           # (B, n_cells)
        d_b_tot = g_damp * (d_b_reg + d_b_cell_loc)

        b_B1 = float(dev_decomp["b_B1"])
        m0_tgt = float(dev_decomp["m0_tgt"])
        m_max = float(dev_decomp["m_max"])
        e_64 = dev_decomp["mag_edges_clamped_64"][None, None, :]  # (1, 1, n_mag+1)
        b_lo_clamp = min(0.30, b_B1)
        b_hi_clamp = max(2.40, b_B1)
        b_wc = (b_B1 + d_b_tot).clamp(b_lo_clamp, b_hi_clamp)     # (B, n_cells)
        sf = torch.pow(10.0, -b_wc[:, :, None] * (e_64 - m0_tgt))
        denom_64 = (1.0 - torch.pow(10.0, -b_wc[:, :, None] * (m_max - m0_tgt))).clamp_min(1e-12)
        pm_wc_64 = (sf[..., :-1] - sf[..., 1:]) / denom_64        # (B, n_cells, n_mag)
        pm_rel_b1 = dev_decomp["pm_rel_64"][None, None, :]        # (1, 1, n_mag)
        w_det_b = (
            dev_decomp["win_bin_detect_64"][window_indices][:, None, :]
            if "win_bin_detect_64" in dev_decomp
            else torch.ones_like(pm_rel_b1)
        )
        pm_rel_win = pm_rel_b1 * w_det_b
        pm_wc_win = pm_wc_64 * w_det_b

        lam_bg_c = dev_decomp["lambda_bg_cells_64"][window_indices]   # (B, n_cells)
        lam_rem_c = dev_decomp["lambda_rem_cells_64"][window_indices] # (B, n_cells)

        pmk_b = dev_decomp["parent_mask"][window_indices]             # (B, P_max)
        p_act = max(1, int(pmk_b.sum(dim=-1).max().item())) if pmk_b.numel() > 0 else 1
        pmk_b = pmk_b[:, :p_act]
        pmk_64 = pmk_b.to(torch.float64)
        w1_b = dev_decomp["w1_m28_64"][window_indices, :p_act]
        wc_b = dev_decomp["wc_m28_64"][window_indices, :p_act]
        uids_b = dev_decomp["parent_uid_idx"][window_indices, :p_act]
        pcells_b = dev_decomp["parent_cell_idx"][window_indices, :p_act]

        b_arange = torch.arange(B, device=zm.device)[:, None].expand(B, p_act)
        z_par = z_cf[b_arange, pcells_b]  # (B, p_act, d_cf)
        d_k_par = g_damp * (
            0.35 * torch.tanh(self.prod_reg_lin(zm))
            + 0.65 * torch.tanh(self.prod_seq_lin(z_par).squeeze(-1))
        ) * pmk_64
        prod_mult = torch.exp(d_k_par)
        w1_eff = w1_b * prod_mult
        wc_eff = wc_b * prod_mult

        p_aniso = min(p_act, self.max_aniso_parents)
        aniso_raw = self.aniso_seq_lin(z_par[:, :p_aniso]) * pmk_64[:, :p_aniso, None]
        q12 = (g_damp * 1.45) * torch.tanh(aniso_raw[..., :2])  # (B, p_aniso, 2)
        mxy = (g_damp * 0.55) * torch.tanh(aniso_raw[..., 2:4])  # (B, p_aniso, 2)

        uids_a = uids_b[:, :p_aniso]
        f1_iso_a = dev_decomp["unique_f1_iso_64"][uids_a]  # (B, p_aniso, n_cells)
        fc_iso_a = dev_decomp["unique_fc_iso_64"][uids_a]

        # Directional quadrupole + dipole modulation preserving exact parent box mass & exact identity at Q == 0
        plat_a = dev_decomp["unique_lat_64"][uids_a]  # (B, p_aniso)
        plon_a = dev_decomp["unique_lon_64"][uids_a]
        pd1_a = dev_decomp["unique_d1_km_64"][uids_a]
        d_ext = float(dev_decomp["d_extra"])
        cos_pa = torch.cos(torch.deg2rad(plat_a))
        dx_a = (self.cell_cx_64[None, None, :] - plon_a[:, :, None]) * (111.32 * cos_pa[:, :, None])
        dy_a = (self.cell_cy_64[None, None, :] - plat_a[:, :, None]) * 110.57
        r2_a = dx_a * dx_a + dy_a * dy_a
        dx2_minus_dy2 = dx_a * dx_a - dy_a * dy_a
        two_dx_dy = 2.0 * dx_a * dy_a

        u1 = r2_a + (pd1_a * pd1_a)[:, :, None]
        eta1 = (
            q12[:, :, [0]] * (dx2_minus_dy2 / u1)
            + q12[:, :, [1]] * (two_dx_dy / u1)
            + mxy[:, :, [0]] * (dx_a / torch.sqrt(u1))
            + mxy[:, :, [1]] * (dy_a / torch.sqrt(u1))
        )
        f1_t = f1_iso_a * torch.exp(eta1)
        f1_sum_orig = f1_iso_a.sum(dim=-1, keepdim=True)
        f1_aniso = torch.where(
            f1_sum_orig > 1e-30,
            f1_t * (f1_sum_orig / f1_t.sum(dim=-1, keepdim=True).clamp_min(1e-30)),
            f1_iso_a,
        )

        pdc_a = pd1_a + d_ext
        uc = r2_a + (pdc_a * pdc_a)[:, :, None]
        etac = (
            q12[:, :, [0]] * (dx2_minus_dy2 / uc)
            + q12[:, :, [1]] * (two_dx_dy / uc)
            + mxy[:, :, [0]] * (dx_a / torch.sqrt(uc))
            + mxy[:, :, [1]] * (dy_a / torch.sqrt(uc))
        )
        fc_t = fc_iso_a * torch.exp(etac)
        fc_sum_orig = fc_iso_a.sum(dim=-1, keepdim=True)
        fc_aniso = torch.where(
            fc_sum_orig > 1e-30,
            fc_t * (fc_sum_orig / fc_t.sum(dim=-1, keepdim=True).clamp_min(1e-30)),
            fc_iso_a,
        )

        trig_cells_64 = (
            torch.einsum("bp,bpc->bc", w1_eff[:, :p_aniso], f1_aniso)
            + torch.einsum("bp,bpc->bc", wc_eff[:, :p_aniso], fc_aniso)
        )
        if p_act > p_aniso:
            uids_tail = uids_b[:, p_aniso:]
            f1_tail = dev_decomp["unique_f1_iso_64"][uids_tail]
            fc_tail = dev_decomp["unique_fc_iso_64"][uids_tail]
            trig_cells_64 = trig_cells_64 + (
                torch.einsum("bp,bpc->bc", w1_eff[:, p_aniso:], f1_tail)
                + torch.einsum("bp,bpc->bc", wc_eff[:, p_aniso:], fc_tail)
            )

        rates_64 = (
            (lam_bg_c * bg_mult)[:, :, None] * pm_rel_win
            + lam_rem_c[:, :, None] * pm_rel_win
            + trig_cells_64[:, :, None] * pm_wc_win
        )
        aux = {
            "u_bg": u_bg,
            "bg_mult": bg_mult,
            "d_k_par": d_k_par,
            "prod_mult": prod_mult,
            "q12": q12,
            "mxy": mxy,
            "d_b_tot": d_b_tot,
        }
        return rates_64, aux

    def regularization_penalty(self, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        """L2 shrinkage keeping uninformative multiplier deviations anchored strictly to ``B1_ml``."""
        out_l2 = (
            aux["u_bg"].pow(2).mean()
            + 1.2 * aux["d_k_par"].pow(2).mean()
            + 0.6 * aux["q12"].pow(2).mean()
            + 0.8 * aux["mxy"].pow(2).mean()
            + 3.0 * aux["d_b_tot"].pow(2).mean()
        )
        w_l2 = sum(
            mod.weight.pow(2).sum()
            for mod in (
                self.bg_reg_lin,
                self.bg_zone_lin,
                self.bg_cell_lin,
                self.prod_reg_lin,
                self.prod_seq_lin,
                self.aniso_seq_lin,
                self.bval_reg_lin,
                self.bval_cell_lin,
            )
        )
        return 0.06 * out_l2 + 0.025 * w_l2

    @torch.no_grad()
    def extract_window_multipliers_np(
        self,
        z_macro_1: torch.Tensor,
        z_cell_1: torch.Tensor,
        z_fast_1: torch.Tensor,
        dev_decomp: dict[str, Any],
        window_idx: int,
        constant_latent: bool = False,
        clamp_mode: str = "none",
    ) -> dict[str, np.ndarray]:
        """Export per-window NumPy multiplier arrays for ``ETASLiteBaseline.sample_continuous_parent_ruptures``."""
        w_t = torch.tensor([int(window_idx)], dtype=torch.long, device=z_macro_1.device)
        _, aux = self.forward_rates_64(
            z_macro_1, z_cell_1, z_fast_1, dev_decomp, w_t, constant_latent=constant_latent, clamp_mode=clamp_mode
        )
        p_full = int(dev_decomp["parent_mask"].shape[1])
        pm_1 = aux["prod_mult"][0].detach().cpu().numpy()
        q12_1 = aux["q12"][0].detach().cpu().numpy()
        mxy_1 = aux["mxy"][0].detach().cpu().numpy()

        prod_full = np.ones(p_full, dtype=np.float64)
        prod_full[: len(pm_1)] = pm_1
        q12_full = np.zeros((p_full, 2), dtype=np.float64)
        q12_full[: len(q12_1)] = q12_1
        mxy_full = np.zeros((p_full, 2), dtype=np.float64)
        mxy_full[: len(mxy_1)] = mxy_1
        return {
            "bg_cell_mult": aux["bg_mult"][0].detach().cpu().numpy(),
            "parent_prod_mult": prod_full,
            "parent_q12": q12_full,
            "parent_mxy": mxy_full,
            "b_cell_delta": aux["d_b_tot"][0].detach().cpu().numpy(),
        }


def select_1se_oof_damping_gamma(
    oof_window_ll_by_gamma: dict[float, np.ndarray],
    gamma_grid: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0),
    se_threshold: float = 1.0,
    block_size: int = 4,
) -> dict[str, Any]:
    """Select scalar OOF damping ``gamma_star`` under the Stage 4 Track A ``> 1.0 SE`` gate (§4).

    Damping opens (``gamma_star > 0``) **if and only if** the best ``gamma > 0`` beats ``gamma = 0``
    by strictly more than ``se_threshold`` (default ``1.0``) 4-window block standard errors of the
    summed out-of-fold log-likelihood difference; otherwise ``gamma_star = 0.0`` and the model
    collapses identically to the ETAS backbone.
    """
    ll_zero = np.asarray(oof_window_ll_by_gamma[0.0], dtype=np.float64).ravel()
    m_oof = int(ll_zero.size)
    pos_gammas = [float(g) for g in gamma_grid if float(g) > 0.0 and float(g) in oof_window_ll_by_gamma]
    if m_oof < 2 or not pos_gammas:
        return {
            "gamma_star": 0.0,
            "gamma_best_positive": 0.0,
            "opened": False,
            "m_oof_windows": m_oof,
            "delta_ll_total": 0.0,
            "se_block4_total": 0.0,
            "t_stat": 0.0,
            "oof_ll_totals": {str(float(g)): float(np.sum(oof_window_ll_by_gamma.get(float(g), 0.0))) for g in gamma_grid},
        }

    totals = {g: float(np.sum(oof_window_ll_by_gamma[g])) for g in [0.0, *pos_gammas]}
    gamma_best = max(pos_gammas, key=lambda g: totals[g])
    delta_w = np.asarray(oof_window_ll_by_gamma[gamma_best], dtype=np.float64).ravel() - ll_zero
    total_delta = float(np.sum(delta_w))
    b_sz = max(1, int(block_size))
    b_sums = np.array([float(np.sum(delta_w[s : s + b_sz])) for s in range(0, m_oof, b_sz)], dtype=np.float64)
    b_lens = np.array([float(min(b_sz, m_oof - s)) for s in range(0, m_oof, b_sz)], dtype=np.float64)
    k_blk = int(b_sums.size)
    if k_blk >= 2:
        mu_per_win = total_delta / float(m_oof)
        resid_b = b_sums - mu_per_win * b_lens
        var_tot = (float(k_blk) / float(k_blk - 1)) * float(np.sum(resid_b * resid_b))
        se_tot = math.sqrt(max(var_tot, 0.0))
    else:
        se_tot = float("inf")

    opened = bool(total_delta > 0.0 and math.isfinite(se_tot) and (total_delta > float(se_threshold) * max(se_tot, 1e-12)))
    t_stat = (total_delta / se_tot) if (math.isfinite(se_tot) and se_tot > 1e-15) else 0.0
    return {
        "gamma_star": float(gamma_best if opened else 0.0),
        "gamma_best_positive": float(gamma_best),
        "opened": opened,
        "m_oof_windows": m_oof,
        "n_blocks": k_blk,
        "delta_ll_total": total_delta,
        "delta_ll_per_window": total_delta / float(m_oof),
        "se_block4_total": float(se_tot) if math.isfinite(se_tot) else None,
        "t_stat": float(t_stat),
        "se_threshold": float(se_threshold),
        "oof_ll_totals": {f"{g:.2f}": float(totals[g]) for g in [0.0, *pos_gammas]},
    }


class AnchoredProximalShrinkage:
    """Unified Stage 4 Track A end-to-end fine-tuner with proximal encoder anchor & ``> 1.0 SE`` OOF damping (§4).

    Applies identical regularisation to every fine-tuned arm (``a_jepa_arm_i``, ``a0_sim_ft``,
    ``a0_real_ft``, ``a_jepa_single``, ``a_jepa_multi``, and attribution arms):
      - ``lr_head = 3e-3``, ``lr_enc = 3e-4``, ``weight_decay = 1e-4``,
      - readout penalty ``0.06 * out_l2 + 0.025 * w_l2`` (``B1NestedAnisotropicHead.regularization_penalty``),
      - proximal encoder anchor ``0.05 * 0.5 * sum ||theta_enc - theta_enc,0||_2^2``,
      - 3-fold expanding causal OOF scalar damping over ``gamma in {0, 0.25, 0.5, 0.75, 1}``
        opening **only if** ``Delta LL_OOF > 1.0 * SE_block4`` (otherwise ``gamma_star = 0``,
        reproducing the backbone to ``< 1e-12`` in ``float64``).
    """

    GAMMA_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)
    DISJOINT_ENC_PREFIXES: tuple[str, ...] = (
        "macro_block_enc.",
        "macro_temp_agg.",
        "meso_block_enc.",
        "meso_temp_agg.",
        "fast_block_enc.",
        "fast_temp_agg.",
    )

    def __init__(
        self,
        lr_head: float = 3e-3,
        lr_enc: float = 3e-4,
        weight_decay: float = 1e-4,
        prox_anchor_weight: float = 0.05,
        se_threshold: float = 1.0,
        n_oof_splits: int = 3,
        block_size: int = 4,
    ):
        self.lr_head = float(lr_head)
        self.lr_enc = float(lr_enc)
        self.weight_decay = float(weight_decay)
        self.prox_anchor_weight = float(prox_anchor_weight)
        self.se_threshold = float(se_threshold)
        self.n_oof_splits = max(1, int(n_oof_splits))
        self.block_size = max(1, int(block_size))

    @staticmethod
    def _slice_td(td: dict[str, torch.Tensor], idx: torch.Tensor, device: torch.device) -> dict[str, torch.Tensor]:
        return {k: v[idx].to(device, non_blocking=True) for k, v in td.items()}

    @classmethod
    @torch.no_grad()
    def encode_all(
        cls,
        model: "TwoScaleHJEPA",
        ssl_tensors: dict[str, torch.Tensor],
        device: torch.device,
        indices: np.ndarray | None = None,
        batch_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model.eval()
        if indices is None:
            idx_all = torch.arange(int(ssl_tensors["disjoint_macro_past"].shape[0]), dtype=torch.long)
        else:
            idx_all = torch.as_tensor(indices, dtype=torch.long)
        zm_l, zc_l, zf_l = [], [], []
        for s0 in range(0, int(idx_all.numel()), batch_size):
            sl = idx_all[s0 : s0 + batch_size]
            b = cls._slice_td(ssl_tensors, sl, device)
            zm, zc, zf, _ = model.encode_disjoint_scales(b)
            zm_l.append(zm)
            zc_l.append(zc)
            zf_l.append(zf)
        return torch.cat(zm_l, dim=0), torch.cat(zc_l, dim=0), torch.cat(zf_l, dim=0)

    def _active_enc_params(self, model: "TwoScaleHJEPA") -> list[nn.Parameter]:
        act = set(model.cfg.active_scales)
        allowed_pref: list[str] = []
        if "macro" in act:
            allowed_pref.extend(["macro_block_enc.", "macro_temp_agg."])
        if "meso" in act:
            allowed_pref.extend(["meso_block_enc.", "meso_temp_agg."])
        if "fast" in act:
            allowed_pref.extend(["fast_block_enc.", "fast_temp_agg."])
        pref_tup = tuple(allowed_pref)
        return [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(pref_tup)]

    def _fit_on_indices(
        self,
        init_model: "TwoScaleHJEPA",
        ssl_tr: dict[str, torch.Tensor],
        dev_decomp_tr: dict[str, Any],
        obs_tr_64: torch.Tensor,
        train_idx: np.ndarray,
        horizon_days: float,
        epochs: int,
        batch_size: int,
        seed: int,
        device: torch.device,
    ) -> tuple["TwoScaleHJEPA", B1NestedAnisotropicHead]:
        m_ft = copy.deepcopy(init_model).to(device)
        head = B1NestedAnisotropicHead(
            m_ft.cfg.pp,
            d_macro=m_ft.cfg.disjoint_macro_dim,
            d_cell=m_ft.cfg.pp.cell_jepa_dim,
            d_fast=m_ft.cfg.disjoint_fast_dim,
            active_scales=m_ft.cfg.active_scales,
        ).to(device)
        head.reset_to_zero()
        zm0, zc0, zf0 = self.encode_all(m_ft, ssl_tr, device, indices=train_idx, batch_size=max(batch_size, 64))
        head.set_latent_centers(zm0, zc0, zf0)

        p_enc = self._active_enc_params(m_ft)
        anchor_w = [p.detach().clone() for p in p_enc]
        p_head = list(head.parameters())
        param_groups: list[dict[str, Any]] = [{"params": p_head, "lr": self.lr_head}]
        if p_enc and self.lr_enc > 0.0:
            param_groups.append({"params": p_enc, "lr": self.lr_enc})
        opt = torch.optim.AdamW(param_groups, weight_decay=self.weight_decay)

        idx_cpu = torch.as_tensor(train_idx, dtype=torch.long)
        n_sub = int(idx_cpu.numel())
        perm_gen = torch.Generator().manual_seed(int(seed))
        all_params = p_head + p_enc
        h_norm = max(float(horizon_days), 1.0)

        for _ in range(max(1, int(epochs))):
            m_ft.train()
            head.train()
            perm = torch.randperm(n_sub, generator=perm_gen)
            for s0 in range(0, n_sub, batch_size):
                win_cpu = idx_cpu[perm[s0 : s0 + batch_size]]
                win_dev = win_cpu.to(device)
                b_sub = self._slice_td(ssl_tr, win_cpu, device)
                zm_b, zc_b, zf_b, _ = m_ft.encode_disjoint_scales(b_sub)
                head.update_latent_centers_ema(zm_b, zc_b, zf_b, momentum=0.90)
                r64, aux = head.forward_rates_64(zm_b, zc_b, zf_b, dev_decomp_tr, win_dev, gamma_damping=1.0)
                r_safe = r64.clamp_min(1e-12)
                yb = obs_tr_64[win_dev]
                nll = -(yb * torch.log(r_safe) - r_safe).sum(dim=(1, 2)).mean() / h_norm
                if p_enc:
                    prox = 0.5 * sum((p - p0).pow(2).sum() for p, p0 in zip(p_enc, anchor_w))
                else:
                    prox = r64.new_zeros(())
                loss = nll + head.regularization_penalty(aux) + self.prox_anchor_weight * prox
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 2.0)
                opt.step()
        m_ft.eval()
        head.eval()
        return m_ft, head

    def fit_and_predict(
        self,
        init_model: "TwoScaleHJEPA",
        ssl_train_tensors: dict[str, torch.Tensor],
        ssl_eval_tensors: dict[str, torch.Tensor],
        dev_decomp_tr: dict[str, Any],
        dev_decomp_te: dict[str, Any],
        obs_tr_64: torch.Tensor,
        horizon_days: float,
        epochs: int = 16,
        oof_epochs: int | None = None,
        batch_size: int = 32,
        seed: int = 0,
        device: torch.device | None = None,
    ) -> dict[str, Any]:
        """Run expanding causal OOF ``> 1.0 SE`` damping selection + full-split fit and return eval rates."""
        dev = next(init_model.parameters()).device if device is None else device
        n_tr = int(ssl_train_tensors["disjoint_macro_past"].shape[0])
        issue_days = ssl_train_tensors["issue_days"].detach().cpu().numpy().astype(np.float64)
        ep_oof = max(1, int(epochs if oof_epochs is None else oof_epochs))

        chunks = np.array_split(np.arange(n_tr, dtype=np.int64), self.n_oof_splits + 1)
        oof_ll_lists: dict[float, list[np.ndarray]] = {g: [] for g in self.GAMMA_GRID}

        for f_i in range(1, len(chunks)):
            val_idx = chunks[f_i]
            if val_idx.size == 0:
                continue
            t_val0 = float(issue_days[val_idx[0]])
            pre_idx = np.concatenate(chunks[:f_i])
            trn_idx = pre_idx[(issue_days[pre_idx] + float(horizon_days)) <= (t_val0 + 1e-9)]
            if trn_idx.size < 4:
                continue

            m_f, h_f = self._fit_on_indices(
                init_model=init_model,
                ssl_tr=ssl_train_tensors,
                dev_decomp_tr=dev_decomp_tr,
                obs_tr_64=obs_tr_64,
                train_idx=trn_idx,
                horizon_days=horizon_days,
                epochs=ep_oof,
                batch_size=batch_size,
                seed=int(seed) + 137 * f_i,
                device=dev,
            )
            zm_v, zc_v, zf_v = self.encode_all(m_f, ssl_train_tensors, dev, indices=val_idx, batch_size=64)
            val_dev = torch.as_tensor(val_idx, dtype=torch.long, device=dev)
            yv = obs_tr_64[val_dev]
            with torch.no_grad():
                for g in self.GAMMA_GRID:
                    rg, _ = h_f.forward_rates_64(zm_v, zc_v, zf_v, dev_decomp_tr, val_dev, gamma_damping=g)
                    rg_s = rg.clamp_min(1e-15)
                    ll_w = (yv * torch.log(rg_s) - rg_s).sum(dim=(1, 2)).detach().cpu().numpy()
                    oof_ll_lists[g].append(ll_w)

        if oof_ll_lists[0.0]:
            oof_by_g = {g: np.concatenate(oof_ll_lists[g], axis=0) for g in self.GAMMA_GRID}
        else:
            oof_by_g = {g: np.zeros(0, dtype=np.float64) for g in self.GAMMA_GRID}
        damp_info = select_1se_oof_damping_gamma(
            oof_by_g,
            gamma_grid=self.GAMMA_GRID,
            se_threshold=self.se_threshold,
            block_size=self.block_size,
        )
        gamma_star = float(damp_info["gamma_star"])

        all_tr_idx = np.arange(n_tr, dtype=np.int64)
        m_full, h_full = self._fit_on_indices(
            init_model=init_model,
            ssl_tr=ssl_train_tensors,
            dev_decomp_tr=dev_decomp_tr,
            obs_tr_64=obs_tr_64,
            train_idx=all_tr_idx,
            horizon_days=horizon_days,
            epochs=max(1, int(epochs)),
            batch_size=batch_size,
            seed=int(seed) + 991,
            device=dev,
        )
        zm_te, zc_te, zf_te = self.encode_all(m_full, ssl_eval_tensors, dev, batch_size=64)
        n_te = int(zm_te.shape[0])
        out_rates = []
        out_backbone_check = []
        with torch.no_grad():
            for s0 in range(0, n_te, 64):
                s1 = min(n_te, s0 + 64)
                w_idx = torch.arange(s0, s1, dtype=torch.long, device=dev)
                r_g, _ = h_full.forward_rates_64(
                    zm_te[s0:s1], zc_te[s0:s1], zf_te[s0:s1], dev_decomp_te, w_idx, gamma_damping=gamma_star
                )
                r_0, _ = h_full.forward_rates_64(
                    zm_te[s0:s1], zc_te[s0:s1], zf_te[s0:s1], dev_decomp_te, w_idx, constant_latent=True
                )
                out_rates.append(r_g.detach().cpu().numpy())
                out_backbone_check.append(r_0.detach().cpu().numpy())
        rates_eval = np.concatenate(out_rates, axis=0)
        rates_zero = np.concatenate(out_backbone_check, axis=0)
        return {
            "rates_eval_64": rates_eval,
            "rates_constant_latent_64": rates_zero,
            "gamma_star": gamma_star,
            "damping_diagnostics": damp_info,
            "model": m_full,
            "head": h_full,
        }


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
    jepa_loss_weight: float = 0.35
    regime_jepa_weight: float = 1.50
    cell_jepa_weight: float = 1.60
    seq_jepa_weight: float = 0.90
    true_ema_jepa_targets: bool = False
    ema_force_active_schedule: bool = False
    ssl_block_geometry: str = "legacy"
    use_b1_nested_head: bool = False
    disjoint_macro_dim: int = 12
    disjoint_fast_dim: int = 6
    active_scales: tuple[str, ...] = ("macro", "meso", "fast")
    pp: AnisotropicPPConfig = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.ssl_block_geometry not in ("legacy", "disjoint_block_stack"):
            raise ValueError(f"ssl_block_geometry must be 'legacy' or 'disjoint_block_stack', got {self.ssl_block_geometry!r}")
        valid_sc = {"macro", "meso", "fast"}
        self.active_scales = tuple(self.active_scales)
        if not self.active_scales or any(s not in valid_sc for s in self.active_scales):
            raise ValueError(f"active_scales must be a non-empty subset of {sorted(valid_sc)}, got {self.active_scales!r}")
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
        # Audit F12: the target branch's excitation features (fault anchors, Hawkes kernel)
        # come from an EMA copy of the head, so the target is a pure EMA function of the
        # online weights (BYOL #L52-L54). Checkpoints without it load via the pre-hook.
        self.tgt_pp_head = copy.deepcopy(self.pp_head)
        self.tgt_pp_head.requires_grad_(False)

        # Multi-scale 16-zone ETAS-innovation VIB regime encoder & non-collapsing spatial-harmonic target
        # Review 2026-12-18 (audit/H9_REVIEW.md): despite the name, z_reg is not a variational information
        # bottleneck. reg_head is a deterministic nn.Linear (no stochastic encoder, no KL rate term); z_reg is
        # limited only by its dimension (regime_dim), the L2 penalty 0.06 * z_reg^2 in loss(), tanh in the head
        # and regime_modulation_penalty.
        _rng_reg = torch.get_rng_state()
        n_reg_scales = len(MultiScaleCatalogDataset.REGIME_SCALES_DAYS)
        n_zones = cfg.pp.n_regime_zones
        r_dim = min(cfg.pp.regime_dim, max(2, cfg.dim_slow // 2))
        self._r_dim = r_dim
        self.reg_zone_temporal = nn.Sequential(
            nn.Linear(n_reg_scales * 3, 8),
            nn.GELU(),
            nn.Linear(8, 6),
        )
        self.reg_head = nn.Linear(n_zones * 6, r_dim)
        self.tgt_reg_zone_temporal = copy.deepcopy(self.reg_zone_temporal)
        self.tgt_reg_head = copy.deepcopy(self.reg_head)
        self.tgt_reg_zone_temporal.requires_grad_(False)
        self.tgt_reg_head.requires_grad_(False)

        # Orthonormal 4-harmonic spatial anchor on (16, 3) post-t0 innovation target (global rate, N-S, E-W, quadrupole)
        anch = np.zeros((n_zones, 3, max(r_dim, 4)), dtype=np.float64)
        gy, gx = np.meshgrid(np.linspace(-1.0, 1.0, 4), np.linspace(-1.0, 1.0, 4), indexing="ij")
        gy_f, gx_f = gy.reshape(-1), gx.reshape(-1)
        anch[:, 0, 0] = 1.0
        anch[:, 1, 1] = gy_f
        anch[:, 1, 2] = gx_f
        anch[:, 1, 3] = gy_f * gx_f
        if r_dim > 4:
            rng_a = np.random.default_rng(202604)
            anch[:, :, 4:] = rng_a.standard_normal((n_zones, 3, r_dim - 4))
        q_orth, _ = np.linalg.qr(anch.reshape(n_zones * 3, -1)[:, :r_dim])
        self.register_buffer("reg_tgt_anchor", torch.tensor(q_orth, dtype=torch.float32), persistent=False)

        self.onl_reg_tgt_mlp = nn.Sequential(
            nn.Linear(n_zones * 3, 16),
            nn.GELU(),
            nn.Linear(16, r_dim),
        )
        self.tgt_reg_tgt_mlp = copy.deepcopy(self.onl_reg_tgt_mlp)
        self.tgt_reg_tgt_mlp.requires_grad_(False)
        self.pred_reg_head = nn.Sequential(
            nn.Linear(r_dim + 1, 16),
            nn.GELU(),
            nn.Linear(16, r_dim),
        )

        # Next-Gen Track 1: 2D Spatial-Corridor Field JEPA (translation-equivariant across all n_lat x n_lon cells)
        dc_dim = cfg.pp.cell_jepa_dim
        self._dc_dim = dc_dim
        self.cell_enc = nn.Sequential(
            nn.Conv2d(MultiScaleCatalogDataset.CELL_FIELD_DIM, 16, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=4, bias=False),
            nn.GELU(),
            nn.Conv2d(16, dc_dim, kernel_size=1, bias=False),
        )
        self.tgt_cell_enc = copy.deepcopy(self.cell_enc)
        self.tgt_cell_enc.requires_grad_(False)
        rng_c = np.random.default_rng(202607)
        c_anch = np.zeros((MultiScaleCatalogDataset.CELL_TARGET_DIM, max(dc_dim, 4)), dtype=np.float64)
        for j_a in range(min(MultiScaleCatalogDataset.CELL_TARGET_DIM, dc_dim)):
            c_anch[j_a, j_a] = 1.0
        if dc_dim > MultiScaleCatalogDataset.CELL_TARGET_DIM:
            c_anch[:, MultiScaleCatalogDataset.CELL_TARGET_DIM :] = rng_c.standard_normal(
                (MultiScaleCatalogDataset.CELL_TARGET_DIM, dc_dim - MultiScaleCatalogDataset.CELL_TARGET_DIM)
            ) * 0.5
        self.register_buffer("cell_tgt_anchor", torch.tensor(c_anch[:, :dc_dim], dtype=torch.float32), persistent=False)
        self.onl_cell_tgt_mlp = nn.Sequential(
            nn.Linear(MultiScaleCatalogDataset.CELL_TARGET_DIM, 12, bias=False),
            nn.GELU(),
            nn.Linear(12, dc_dim, bias=False),
        )
        self.tgt_cell_tgt_mlp = copy.deepcopy(self.onl_cell_tgt_mlp)
        self.tgt_cell_tgt_mlp.requires_grad_(False)
        self.pred_cell_net = nn.Sequential(
            nn.Conv2d(dc_dim + 1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, dc_dim, kernel_size=1),
        )

        # Next-Gen Track 2: Per-Parent Sequence Vitality & Fault-Strike Anisotropy Fast-JEPA
        ds_dim = cfg.pp.seq_jepa_dim
        self._ds_dim = ds_dim
        self.seq_enc = nn.Sequential(
            nn.Linear(MultiScaleCatalogDataset.SEQ_CONTEXT_DIM, 12, bias=False),
            nn.GELU(),
            nn.Linear(12, ds_dim, bias=False),
        )
        self.tgt_seq_enc = copy.deepcopy(self.seq_enc)
        self.tgt_seq_enc.requires_grad_(False)
        s_anch = np.zeros((MultiScaleCatalogDataset.SEQ_TARGET_DIM, max(ds_dim, 3)), dtype=np.float64)
        for j_s in range(min(MultiScaleCatalogDataset.SEQ_TARGET_DIM, ds_dim)):
            s_anch[j_s, j_s] = 1.0
        if ds_dim > MultiScaleCatalogDataset.SEQ_TARGET_DIM:
            s_anch[:, MultiScaleCatalogDataset.SEQ_TARGET_DIM :] = rng_c.standard_normal(
                (MultiScaleCatalogDataset.SEQ_TARGET_DIM, ds_dim - MultiScaleCatalogDataset.SEQ_TARGET_DIM)
            ) * 0.5
        self.register_buffer("seq_tgt_anchor", torch.tensor(s_anch[:, :ds_dim], dtype=torch.float32), persistent=False)
        self.onl_seq_tgt_mlp = nn.Sequential(
            nn.Linear(MultiScaleCatalogDataset.SEQ_TARGET_DIM, 10, bias=False),
            nn.GELU(),
            nn.Linear(10, ds_dim, bias=False),
        )
        self.tgt_seq_tgt_mlp = copy.deepcopy(self.onl_seq_tgt_mlp)
        self.tgt_seq_tgt_mlp.requires_grad_(False)
        self.pred_seq_net = nn.Sequential(
            nn.Linear(ds_dim + 1, 12),
            nn.GELU(),
            nn.Linear(12, ds_dim),
        )
        torch.set_rng_state(_rng_reg)

        self.b1_nested_head: B1NestedAnisotropicHead | None = None
        if cfg.ssl_block_geometry == "disjoint_block_stack":
            d_mac = int(cfg.disjoint_macro_dim)
            d_mes = int(dc_dim)
            d_fas = int(cfg.disjoint_fast_dim)
            self._d_disj_macro = d_mac
            self._d_disj_meso = d_mes
            self._d_disj_fast = d_fas

            self.macro_block_enc = _MacroSingleBlockEncoder(
                n_zones=n_zones, in_dim=MultiScaleCatalogDataset.DISJOINT_MACRO_DIM, out_dim=d_mac
            )
            self.tgt_macro_block_enc = copy.deepcopy(self.macro_block_enc)
            self.tgt_macro_block_enc.requires_grad_(False)
            self.macro_temp_agg = _CausalBlockAggregator1D(MultiScaleCatalogDataset.DISJOINT_MACRO_K, d_mac)
            self.pred_macro_block = nn.Sequential(
                nn.Linear(d_mac, 2 * d_mac),
                nn.GELU(),
                nn.Linear(2 * d_mac, d_mac),
            )

            self.meso_block_enc = nn.Sequential(
                nn.Conv2d(MultiScaleCatalogDataset.DISJOINT_MESO_DIM, 16, kernel_size=1, bias=False),
                nn.GELU(),
                nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=4, bias=False),
                nn.GELU(),
                nn.Conv2d(16, d_mes, kernel_size=1, bias=False),
            )
            self.tgt_meso_block_enc = copy.deepcopy(self.meso_block_enc)
            self.tgt_meso_block_enc.requires_grad_(False)
            self.meso_temp_agg = _CausalBlockAggregator1D(MultiScaleCatalogDataset.DISJOINT_MESO_K, d_mes)
            self.pred_meso_block = nn.Sequential(
                nn.Conv2d(d_mes, 16, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, d_mes, kernel_size=1),
            )

            self.fast_block_enc = nn.Sequential(
                nn.Conv2d(MultiScaleCatalogDataset.DISJOINT_FAST_DIM, 16, kernel_size=1, bias=False),
                nn.GELU(),
                nn.Conv2d(16, 16, kernel_size=3, padding=1, groups=4, bias=False),
                nn.GELU(),
                nn.Conv2d(16, d_fas, kernel_size=1, bias=False),
            )
            self.tgt_fast_block_enc = copy.deepcopy(self.fast_block_enc)
            self.tgt_fast_block_enc.requires_grad_(False)
            self.fast_temp_agg = _CausalBlockAggregator1D(MultiScaleCatalogDataset.DISJOINT_FAST_K, d_fas)
            self.pred_fast_block = nn.Sequential(
                nn.Conv2d(d_fas, 16, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, d_fas, kernel_size=1),
            )

        if cfg.use_b1_nested_head:
            self.b1_nested_head = B1NestedAnisotropicHead(
                cfg.pp,
                d_macro=int(cfg.disjoint_macro_dim),
                d_cell=int(dc_dim),
                d_fast=int(cfg.disjoint_fast_dim),
                active_scales=cfg.active_scales,
            )

        self._register_load_state_dict_pre_hook(self._fill_missing_target_head)

    def _fill_missing_target_head(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if not any(k.startswith(prefix + "tgt_pp_head.") for k in state_dict):
            for k in [k for k in state_dict if k.startswith(prefix + "pp_head.")]:
                state_dict[prefix + "tgt_pp_head." + k[len(prefix + "pp_head."):]] = state_dict[k].clone()
        own = self.state_dict()
        for k, v in own.items():
            fk = prefix + k
            if fk not in state_dict and (
                k.startswith("reg_")
                or k.startswith("tgt_reg_")
                or k.startswith("onl_reg_")
                or k.startswith("pred_reg")
                or k.startswith("cell_enc.")
                or k.startswith("tgt_cell_")
                or k.startswith("onl_cell_")
                or k.startswith("pred_cell_")
                or k.startswith("seq_enc.")
                or k.startswith("tgt_seq_")
                or k.startswith("onl_seq_")
                or k.startswith("pred_seq_")
                or k.startswith("macro_block_")
                or k.startswith("tgt_macro_block_")
                or k.startswith("macro_temp_agg.")
                or k.startswith("pred_macro_block.")
                or k.startswith("meso_block_")
                or k.startswith("tgt_meso_block_")
                or k.startswith("meso_temp_agg.")
                or k.startswith("pred_meso_block.")
                or k.startswith("fast_block_")
                or k.startswith("tgt_fast_block_")
                or k.startswith("fast_temp_agg.")
                or k.startswith("pred_fast_block.")
                or k.startswith("b1_nested_head.")
            ):
                state_dict[fk] = v.clone()

    def _safe_transformer(
        self,
        tr: nn.TransformerEncoder,
        emb: EventFeatureEmbedding,
        events: torch.Tensor,
        event_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Trim all-padded trailing token columns so O(L^2) self-attention scales with active sequence length
        if event_mask.ndim == 2 and event_mask.shape[1] > 1:
            e_act = max(1, int(event_mask.sum(dim=1).max().item()))
            if e_act < event_mask.shape[1]:
                events = events[:, :e_act]
                event_mask = event_mask[:, :e_act]
        # Ensure at least token 0 is unmasked during attention so empty windows never divide by 0
        safe_mask = event_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if bool(empty_rows.any()):
            safe_mask[empty_rows, 0] = True
        h = tr(emb(events), src_key_padding_mask=~safe_mask)
        denom = event_mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (h * event_mask[..., None]).sum(dim=1) / denom
        return torch.where(event_mask.any(dim=1, keepdim=True), pooled, self.empty_token.expand_as(pooled))

    def encode_future_regime_target(self, regime_target: torch.Tensor) -> torch.Tensor:
        """Non-collapsing spatial-harmonic + EMA target embedding of post-t0 innovation slice (no LayerNorm noise inflation).

        Review 2026-12-18: the target is mainly a FIXED linear map (reg_tgt_anchor, a QR basis of global-rate,
        N-S, E-W and quadrupole harmonics) of hand-built future counts (16 zones x [log background rate,
        background share, log triggered rate] on [t0, t0 + max(H, 28 d))), plus 0.2 x a small EMA MLP. Fitting
        it is supervised forecasting of future zone counts, not prediction of a learned EMA-encoder latent as in
        I-JEPA/BYOL; the EMA copies of the context regime encoder never enter this target.
        """
        self.tgt_reg_tgt_mlp.train(False)
        flat = regime_target.reshape(regime_target.shape[0], -1)
        return flat @ self.reg_tgt_anchor + 0.20 * self.tgt_reg_tgt_mlp(flat)

    def encode_spatial_and_sequence(
        self,
        batch: dict[str, torch.Tensor],
        target: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Encode 24 km spatial-field JEPA latents ``(B, n_cells, d_cell)`` and per-parent sequence latents ``(B, E, d_seq)``."""
        z_cell: torch.Tensor | None = None
        z_seq: torch.Tensor | None = None
        c_pp = self.cfg.pp
        if c_pp.enable_spatial_field_jepa and "cell_field_context" in batch:
            cf = batch["cell_field_context"]  # (B, n_cells, F_c)
            B, nc, fc = cf.shape
            n_la, n_lo = c_pp.n_grid_lat, c_pp.n_grid_lon
            grid_in = cf.permute(0, 2, 1).reshape(B, fc, n_la, n_lo)
            enc_c = self.tgt_cell_enc if target else self.cell_enc
            if target:
                enc_c.train(False)
            z_c_map = enc_c(grid_in)  # (B, d_cell, n_la, n_lo)
            z_cell = z_c_map.reshape(B, self._dc_dim, nc).permute(0, 2, 1)

        if c_pp.fast_sequence_jepa and "parent_seq_context" in batch:
            sq = batch["parent_seq_context"]
            p_mk = batch.get("parent_mask")
            if p_mk is not None and p_mk.ndim == 2 and p_mk.shape[1] > 1:
                p_act = max(1, int(p_mk.sum(dim=-1).max().item()))
                if p_act < sq.shape[1]:
                    sq = sq[:, :p_act]
            enc_s = self.tgt_seq_enc if target else self.seq_enc
            if target:
                enc_s.train(False)
            z_seq = enc_s(sq)
        return z_cell, z_seq

    def encode_future_cell_target(self, cell_field_target: torch.Tensor) -> torch.Tensor:
        """Full-rank anchored EMA target embedding for post-t0 20x22 cell innovation field.

        Review 2026-12-18 (AGENTS.md §0): like ``encode_future_regime_target``, this target is mainly a FIXED
        linear projection (``cell_tgt_anchor``) of hand-built post-t0 cell count summaries on [t0, t0 + 7d/28d)
        (including post-t0 M >= 2.8 cell counts in channel 3), plus 0.20 x a small EMA MLP. ``tgt_cell_enc`` is
        not used to form this target, so Stage 1 (``fc_w = 0``) is anchored future-summary auxiliary pretraining
        rather than label-free EMA-encoder I-JEPA.
        """
        self.tgt_cell_tgt_mlp.train(False)
        return cell_field_target @ self.cell_tgt_anchor + 0.20 * self.tgt_cell_tgt_mlp(cell_field_target)

    def encode_future_seq_target(self, parent_seq_target: torch.Tensor) -> torch.Tensor:
        """Full-rank anchored EMA target embedding for post-t0 active sequence evolution & strike elongation.

        Review 2026-12-18 (AGENTS.md §0): like ``encode_future_regime_target``, this target is mainly a FIXED
        linear projection (``seq_tgt_anchor``) of hand-built post-t0 local offspring count and quadrupole-strike
        summaries on [t0, t0 + max(H, 7d)), plus 0.20 x a small EMA MLP, rather than an EMA copy of ``seq_enc``.
        """
        self.tgt_seq_tgt_mlp.train(False)
        return parent_seq_target @ self.seq_tgt_anchor + 0.20 * self.tgt_seq_tgt_mlp(parent_seq_target)

    def _encode_regime_context(self, regime_context: torch.Tensor, target: bool = False) -> torch.Tensor:
        B, S, Z, F_in = regime_context.shape
        zt = self.tgt_reg_zone_temporal if target else self.reg_zone_temporal
        rh = self.tgt_reg_head if target else self.reg_head
        per_zone = regime_context.permute(0, 2, 1, 3).reshape(B, Z, S * F_in)
        h_z = zt(per_zone).reshape(B, Z * 6)
        return rh(h_z)

    def encode(
        self,
        events: torch.Tensor,
        event_mask: torch.Tensor,
        long_history: torch.Tensor,
        excitation: torch.Tensor | None = None,
        target: bool = False,
        regime_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = events.shape[0]
        if excitation is None:
            excitation = events.new_zeros((B, self.cfg.excitation_dim))

        # Spatial fault-anchor activity feature (gives multi-dimensional spatial diversity across windows!)
        head = self.tgt_pp_head if target else self.pp_head  # audit F12
        mu_lon_anc = head.mu_lon_param.detach()[None, :].expand(B, -1)
        mu_lat_anc = head.mu_lat_param.detach()[None, :].expand(B, -1)
        comp_act = torch.log1p(head.compute_component_excitation(events, event_mask, mu_lon_anc, mu_lat_anc))
        r_dim = self._r_dim

        if target:
            # audit F12: deterministic EMA target (no dropout), as in BYOL / I-JEPA
            for mod in (self.tgt_slow_enc, self.tgt_slow_norm, self.tgt_ev_emb, self.tgt_ev_transformer,
                        self.tgt_fast_fuse, self.tgt_pp_head, self.tgt_reg_zone_temporal, self.tgt_reg_head):
                mod.train(False)
            z_slow_core = self.tgt_slow_norm(self.tgt_slow_enc(long_history))
            z_reg = (
                self._encode_regime_context(regime_context, target=True)
                if regime_context is not None
                else z_slow_core.new_zeros((B, r_dim))
            )
            z_slow = torch.cat([z_slow_core[:, :-r_dim], z_reg], dim=-1)
            seq_vec = self._safe_transformer(self.tgt_ev_transformer, self.tgt_ev_emb, events, event_mask)
            z_fast = self.tgt_fast_fuse(torch.cat([seq_vec, z_slow_core, excitation, comp_act], dim=-1))
        else:
            z_slow_core = self.slow_norm(self.slow_enc(long_history))
            z_reg = (
                self._encode_regime_context(regime_context, target=False)
                if regime_context is not None
                else z_slow_core.new_zeros((B, r_dim))
            )
            z_slow = torch.cat([z_slow_core[:, :-r_dim], z_reg], dim=-1)
            seq_vec = self._safe_transformer(self.ev_transformer, self.ev_emb, events, event_mask)
            z_fast = self.fast_fuse(torch.cat([seq_vec, z_slow_core, excitation, comp_act], dim=-1))
        return z_slow, z_fast

    @torch.no_grad()
    def update_target_ema(self, step: int | None = None, total_steps: int | None = None) -> None:
        """EMA update; with ``step``/``total_steps`` tau follows the BYOL cosine ramp to 1 (audit F12).

        Scales ``tau_base`` to ``min(cfg.ema_tau, max(0.85, 1 - 10 / total_steps))`` in small-sample
        regimes so ``prod_{k=1}^K tau_k <= exp(-5) < 0.007`` (<0.7% initial random weights remaining,
        fixing small-sample target stagnation where tau_base=0.992 over ~300 steps left >50% random init).

        Review 2026-12-18: the rule only changes tau_base when total_steps < 1250 (1 - 10/K < 0.992). The H9
        Look #1/#2 runs (K = 1596) and the JEPA ablations (K = 1456) keep tau_base = 0.992, so the rule has no
        effect there (the "naive fixed EMA" ablation reproduces the full model exactly). With the cosine ramp,
        tau_base = 0.992 and K = 308 give prod tau_k = 0.29 (0.084 for constant tau), not 0.54; and the target
        starts as a copy of the online network, so the product measures memory of the initial weights, not
        "random init remaining".
        """
        from cvar_psha.eq_jepa.model import ema_momentum

        tau_base_eff = float(self.cfg.ema_tau)
        if total_steps is not None and total_steps > 0:
            if (
                self.cfg.true_ema_jepa_targets
                or self.cfg.ema_force_active_schedule
                or self.cfg.ssl_block_geometry == "disjoint_block_stack"
            ):
                tau_base_eff = max(0.85, min(0.996, 1.0 - 8.0 / float(total_steps)))
            else:
                tau_base_eff = min(tau_base_eff, max(0.85, 1.0 - 10.0 / float(total_steps)))
        tau = ema_momentum(tau_base_eff, step, total_steps)
        pairs: list[tuple[nn.Module, nn.Module]] = [
            (self.slow_enc, self.tgt_slow_enc),
            (self.ev_emb, self.tgt_ev_emb),
            (self.ev_transformer, self.tgt_ev_transformer),
            (self.fast_fuse, self.tgt_fast_fuse),
            (self.pp_head, self.tgt_pp_head),
            (self.reg_zone_temporal, self.tgt_reg_zone_temporal),
            (self.reg_head, self.tgt_reg_head),
            (self.onl_reg_tgt_mlp, self.tgt_reg_tgt_mlp),
            (self.cell_enc, self.tgt_cell_enc),
            (self.onl_cell_tgt_mlp, self.tgt_cell_tgt_mlp),
            (self.seq_enc, self.tgt_seq_enc),
            (self.onl_seq_tgt_mlp, self.tgt_seq_tgt_mlp),
        ]
        if self.cfg.ssl_block_geometry == "disjoint_block_stack":
            pairs.extend(
                [
                    (self.macro_block_enc, self.tgt_macro_block_enc),
                    (self.meso_block_enc, self.tgt_meso_block_enc),
                    (self.fast_block_enc, self.tgt_fast_block_enc),
                ]
            )
        for online, tgt in pairs:
            for p, q in zip(online.parameters(), tgt.parameters()):
                q.mul_(tau).add_(p, alpha=1.0 - tau)
        for b_on, b_tg in zip(self.pp_head.buffers(), self.tgt_pp_head.buffers()):
            b_tg.copy_(b_on)  # observed-M_max floor, grids: not learned, copied

    def _encode_spatial_block_stack(
        self,
        block_enc: nn.Module,
        temp_agg: _CausalBlockAggregator1D,
        past_blocks: torch.Tensor,
        out_dim: int,
        obs_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(B, K, n_cells, F)`` disjoint spatial blocks and aggregate causally to ``(B, n_cells, D)``."""
        B, K_b, nc, f_in = past_blocks.shape
        n_la, n_lo = self.cfg.pp.n_grid_lat, self.cfg.pp.n_grid_lon
        grid_bk = past_blocks.permute(0, 1, 3, 2).reshape(B * K_b, f_in, n_la, n_lo)
        h_map = block_enc(grid_bk)  # (B*K, D, n_la, n_lo)
        h_seq = h_map.reshape(B, K_b, out_dim, nc).permute(0, 3, 1, 2)  # (B, nc, K, D)
        exp_mask = (
            obs_mask[:, None, :].expand(B, nc, K_b).reshape(B * nc, K_b)
            if obs_mask is not None
            else None
        )
        z_agg = temp_agg(h_seq.reshape(B * nc, K_b, out_dim), block_obs_mask=exp_mask).reshape(B, nc, out_dim)
        h_last = h_seq[:, :, -1, :]
        if obs_mask is not None:
            h_last = h_last * (obs_mask[:, -1:] > 0.5).to(h_last.dtype)[:, :, None]
        return z_agg, h_last

    def encode_disjoint_scales(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Encode causal ``< t0`` disjoint block stacks across active Macro (60d), Meso (28d), and Fast (7d) scales."""
        act_sc = self.cfg.active_scales
        mac_past = batch["disjoint_macro_past"]  # (B, 12, 16, 4)
        B = mac_past.shape[0]
        nc = self.cfg.pp.n_grid_lat * self.cfg.pp.n_grid_lon
        dev = mac_past.device
        dt = mac_past.dtype

        if "macro" in act_sc:
            mac_mk = batch.get("disjoint_macro_obs_mask")
            h_mac_seq = self.macro_block_enc(mac_past)  # (B, 12, d_mac)
            z_macro = self.macro_temp_agg(h_mac_seq, block_obs_mask=mac_mk)
            h_mac_last = h_mac_seq[:, -1, :]
            if mac_mk is not None:
                h_mac_last = h_mac_last * (mac_mk[:, -1:] > 0.5).to(dt)
        else:
            z_macro = torch.zeros((B, self._d_disj_macro), device=dev, dtype=dt)
            h_mac_last = z_macro

        if "meso" in act_sc:
            z_cell, h_mes_last = self._encode_spatial_block_stack(
                self.meso_block_enc,
                self.meso_temp_agg,
                batch["disjoint_meso_past"],
                self._d_disj_meso,
                obs_mask=batch.get("disjoint_meso_obs_mask"),
            )
        else:
            z_cell = torch.zeros((B, nc, self._d_disj_meso), device=dev, dtype=dt)
            h_mes_last = z_cell

        if "fast" in act_sc:
            z_fast_field, h_fas_last = self._encode_spatial_block_stack(
                self.fast_block_enc,
                self.fast_temp_agg,
                batch["disjoint_fast_past"],
                self._d_disj_fast,
                obs_mask=batch.get("disjoint_fast_obs_mask"),
            )
        else:
            z_fast_field = torch.zeros((B, nc, self._d_disj_fast), device=dev, dtype=dt)
            h_fas_last = z_fast_field

        return z_macro, z_cell, z_fast_field, {
            "h_mac_last": h_mac_last,
            "h_mes_last": h_mes_last,
            "h_fas_last": h_fas_last,
        }

    @torch.no_grad()
    def encode_disjoint_targets(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode single strictly post-``t0`` ``[t0, t0 + Delta_l)`` blocks via stop-gradient EMA target encoders."""
        self.tgt_macro_block_enc.train(False)
        self.tgt_meso_block_enc.train(False)
        self.tgt_fast_block_enc.train(False)

        tgt_mac = self.tgt_macro_block_enc(batch["disjoint_macro_target"])  # (B, d_mac)

        n_la, n_lo = self.cfg.pp.n_grid_lat, self.cfg.pp.n_grid_lon
        mes_t = batch["disjoint_meso_target"]  # (B, nc, F_mes)
        B, nc, f_m = mes_t.shape
        tgt_mes = (
            self.tgt_meso_block_enc(mes_t.permute(0, 2, 1).reshape(B, f_m, n_la, n_lo))
            .reshape(B, self._d_disj_meso, nc)
            .permute(0, 2, 1)
        )
        fas_t = batch["disjoint_fast_target"]  # (B, nc, F_fas)
        f_f = fas_t.shape[-1]
        tgt_fas = (
            self.tgt_fast_block_enc(fas_t.permute(0, 2, 1).reshape(B, f_f, n_la, n_lo))
            .reshape(B, self._d_disj_fast, nc)
            .permute(0, 2, 1)
        )
        return tgt_mac, tgt_mes, tgt_fas

    def disjoint_ssl_loss(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Horizon-independent Stage-1 Disjoint-Block Causal Temporal JEPA loss (zero target count labels)."""
        act_sc = self.cfg.active_scales
        z_mac, z_mes, z_fas, h_last = self.encode_disjoint_scales(batch)
        with torch.no_grad():
            tgt_mac, tgt_mes, tgt_fas = self.encode_disjoint_targets(batch)

        B, nc, _ = z_mes.shape
        n_la, n_lo = self.cfg.pp.n_grid_lat, self.cfg.pp.n_grid_lon
        stride_c = max(1, (B * nc) // 512)
        zero_s = z_mac.new_zeros(())

        if "macro" in act_sc:
            pred_mac = self.pred_macro_block(z_mac)
            vm = batch.get("ssl_valid_macro", torch.ones(B, device=z_mac.device)).to(z_mac.dtype)
            if "disjoint_macro_obs_mask" in batch:
                vm = vm * (batch["disjoint_macro_obs_mask"].sum(dim=-1) > 0.5).to(z_mac.dtype)
            mse_mac = ((pred_mac - tgt_mac).pow(2).mean(dim=-1) * vm).sum() / vm.sum().clamp_min(1.0)
            vic_mac = 0.5 * (
                vicreg_anti_collapse_loss(z_mac, target_std=0.55)
                + vicreg_anti_collapse_loss(h_last["h_mac_last"], target_std=0.55)
            )
            loss_mac = mse_mac + 0.35 * vic_mac + 0.02 * z_mac.pow(2).mean()
        else:
            mse_mac, loss_mac = zero_s, zero_s

        if "meso" in act_sc:
            pred_mes = (
                self.pred_meso_block(z_mes.permute(0, 2, 1).reshape(B, self._d_disj_meso, n_la, n_lo))
                .reshape(B, self._d_disj_meso, nc)
                .permute(0, 2, 1)
            )
            vc = batch.get("ssl_valid_meso", torch.ones(B, device=z_mes.device)).to(z_mes.dtype)
            if "disjoint_meso_obs_mask" in batch:
                vc = vc * (batch["disjoint_meso_obs_mask"].sum(dim=-1) > 0.5).to(z_mes.dtype)
            act_m = 1.0 + 2.5 * (batch["disjoint_meso_past"][..., 0].abs().amax(dim=1) > 0.05).to(z_mes.dtype)
            per_w_mes = ((pred_mes - tgt_mes).pow(2).mean(dim=-1) * act_m).mean(dim=-1)
            mse_mes = (per_w_mes * vc).sum() / vc.sum().clamp_min(1.0)
            vic_mes = 0.5 * (
                vicreg_anti_collapse_loss(z_mes.reshape(-1, self._d_disj_meso)[::stride_c], target_std=0.50)
                + vicreg_anti_collapse_loss(h_last["h_mes_last"].reshape(-1, self._d_disj_meso)[::stride_c], target_std=0.50)
            )
            loss_mes = mse_mes + 0.35 * vic_mes + 0.02 * z_mes.pow(2).mean()
        else:
            mse_mes, loss_mes = zero_s, zero_s

        if "fast" in act_sc:
            pred_fas = (
                self.pred_fast_block(z_fas.permute(0, 2, 1).reshape(B, self._d_disj_fast, n_la, n_lo))
                .reshape(B, self._d_disj_fast, nc)
                .permute(0, 2, 1)
            )
            vf = batch.get("ssl_valid_fast", torch.ones(B, device=z_fas.device)).to(z_fas.dtype)
            if "disjoint_fast_obs_mask" in batch:
                vf = vf * (batch["disjoint_fast_obs_mask"].sum(dim=-1) > 0.5).to(z_fas.dtype)
            act_f = 1.0 + 3.0 * (batch["disjoint_fast_past"][..., 0].abs().amax(dim=1) > 0.05).to(z_fas.dtype)
            per_w_fas = ((pred_fas - tgt_fas).pow(2).mean(dim=-1) * act_f).mean(dim=-1)
            mse_fas = (per_w_fas * vf).sum() / vf.sum().clamp_min(1.0)
            vic_fas = 0.5 * (
                vicreg_anti_collapse_loss(z_fas.reshape(-1, self._d_disj_fast)[::stride_c], target_std=0.50)
                + vicreg_anti_collapse_loss(h_last["h_fas_last"].reshape(-1, self._d_disj_fast)[::stride_c], target_std=0.50)
            )
            loss_fas = mse_fas + 0.35 * vic_fas + 0.02 * z_fas.pow(2).mean()
        else:
            mse_fas, loss_fas = zero_s, zero_s

        tot = (
            (self.cfg.regime_jepa_weight * loss_mac if "macro" in act_sc else zero_s)
            + (self.cfg.cell_jepa_weight * loss_mes if "meso" in act_sc else zero_s)
            + (self.cfg.seq_jepa_weight * loss_fas if "fast" in act_sc else zero_s)
        )
        return tot, {
            "loss": float(tot.detach()),
            "jepa_macro_nll": float(loss_mac.detach()),
            "jepa_meso_nll": float(loss_mes.detach()),
            "jepa_fast_nll": float(loss_fas.detach()),
            "mse_macro": float(mse_mac.detach()),
            "mse_meso": float(mse_mes.detach()),
            "mse_fast": float(mse_fas.detach()),
        }

    def decode_intensity(
        self,
        batch: dict[str, torch.Tensor],
        horizon_days: torch.Tensor | None = None,
        n_volterra_grid: int = 48,
        t_max_override: float | None = None,
    ) -> dict[str, torch.Tensor]:
        z_slow, z_fast = self.encode(
            batch["events"],
            batch["event_mask"],
            batch["long_history"],
            batch.get("excitation"),
            regime_context=batch.get("regime_context"),
        )
        z_cell, z_seq = self.encode_spatial_and_sequence(batch, target=False)
        h = batch["horizon_days"] if horizon_days is None else horizon_days
        # Audit L0 F04: use long-lookback parent buffer for Hawkes triggering when present.
        p_ev = batch.get("parent_events", batch["events"])
        p_mk = batch.get("parent_mask", batch["event_mask"])
        par = self.pp_head(
            z_slow,
            z_fast,
            h,
            events=p_ev,
            event_mask=p_mk,
            n_volterra_grid=n_volterra_grid,
            t_max_override=t_max_override,
            cell_latents=z_cell,
            sub_trig_mass=batch.get("sub_trig_mass"),
            seq_latents=z_seq,
        )
        par["z_slow"] = z_slow
        par["z_fast"] = z_fast
        if z_cell is not None:
            par["z_cell"] = z_cell
        if z_seq is not None:
            par["z_seq"] = z_seq
        return par

    def loss(
        self,
        batch: dict[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if (
            self.cfg.ssl_block_geometry == "disjoint_block_stack"
            and float(getattr(self, "_fc_w", 0.0)) <= 0.0
            and "disjoint_macro_past" in batch
        ):
            return self.disjoint_ssl_loss(batch)
        h = batch["horizon_days"]
        z_slow, z_fast = self.encode(
            batch["events"],
            batch["event_mask"],
            batch["long_history"],
            batch.get("excitation"),
            regime_context=batch.get("regime_context"),
        )
        z_cell, z_seq = self.encode_spatial_and_sequence(batch, target=False)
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
                regime_context=batch.get("future_regime_context") if self.cfg.true_ema_jepa_targets else None,
            )
            if self.cfg.true_ema_jepa_targets:
                tgt_reg = (
                    self._encode_regime_context(batch["future_regime_context"], target=True)
                    if "future_regime_context" in batch
                    else None
                )
                fut_ssl_batch: dict[str, torch.Tensor] = {}
                if "future_cell_field_context" in batch:
                    fut_ssl_batch["cell_field_context"] = batch["future_cell_field_context"]
                if "future_parent_seq_context" in batch:
                    fut_ssl_batch["parent_seq_context"] = batch["future_parent_seq_context"]
                if "parent_mask" in batch:
                    fut_ssl_batch["parent_mask"] = batch["parent_mask"]
                tgt_cell_ema, tgt_seq_ema = (
                    self.encode_spatial_and_sequence(fut_ssl_batch, target=True)
                    if fut_ssl_batch
                    else (None, None)
                )
                tgt_cell = tgt_cell_ema if z_cell is not None else None
                tgt_seq = (
                    tgt_seq_ema[:, : z_seq.shape[1]]
                    if (z_seq is not None and tgt_seq_ema is not None)
                    else None
                )
            else:
                tgt_reg = (
                    self.encode_future_regime_target(batch["regime_target"])
                    if "regime_target" in batch
                    else None
                )
                tgt_cell = (
                    self.encode_future_cell_target(batch["cell_field_target"])
                    if (z_cell is not None and "cell_field_target" in batch)
                    else None
                )
                tgt_seq = (
                    self.encode_future_seq_target(batch["parent_seq_target"][:, : z_seq.shape[1]])
                    if (z_seq is not None and "parent_seq_target" in batch)
                    else None
                )

        r_dim = self._r_dim
        z_slow_pad = F.pad(z_slow[:, :-r_dim], (0, r_dim))
        tgt_slow_pad = F.pad(tgt_slow[:, :-r_dim], (0, r_dim))
        if self.cfg.true_ema_jepa_targets and "ssl_valid_base" in batch:
            vb = batch["ssl_valid_base"].to(z_slow.dtype)
            vb_den = vb.sum().clamp_min(1.0)
            mu_s, ls_s = self.pred_slow(z_slow_pad, h)
            nll_s = 0.5 * ((tgt_slow_pad - mu_s).pow(2) * torch.exp(-2.0 * ls_s) + 2.0 * ls_s).mean(dim=-1)
            mu_f, ls_f = self.pred_fast(z_fast, h)
            nll_f = 0.5 * ((tgt_fast - mu_f).pow(2) * torch.exp(-2.0 * ls_f) + 2.0 * ls_f).mean(dim=-1)
            loss_jepa_base = ((nll_s + nll_f) * vb).sum() / vb_den
        else:
            loss_jepa_base = self.pred_slow.gaussian_nll(z_slow_pad, tgt_slow_pad, h) + self.pred_fast.gaussian_nll(
                z_fast, tgt_fast, h
            )
        if tgt_reg is not None:
            z_reg = z_slow[:, -r_dim:]
            h_log = torch.log(h.clamp_min(1e-6))[:, None]
            pred_r = self.pred_reg_head(torch.cat([z_reg, h_log], dim=-1))
            if self.cfg.true_ema_jepa_targets:
                vr = batch.get("ssl_valid_reg", torch.ones(z_reg.shape[0], device=z_reg.device)).to(z_reg.dtype)
                vr_den = vr.sum().clamp_min(1.0)
                mse_r = ((pred_r - tgt_reg).pow(2).mean(dim=-1) * vr).sum() / vr_den
                loss_jepa_reg = (
                    mse_r
                    + 0.25 * vicreg_anti_collapse_loss(z_reg, target_std=0.45)
                    + 0.04 * z_reg.pow(2).mean()
                )
            else:
                # Train online target residual weakly toward self-consistency so EMA tgt_reg_tgt_mlp evolves smoothly
                flat_rt = batch["regime_target"].reshape(batch["regime_target"].shape[0], -1)
                onl_tgt = flat_rt @ self.reg_tgt_anchor + 0.20 * self.onl_reg_tgt_mlp(flat_rt)
                loss_jepa_reg = (
                    F.mse_loss(pred_r, tgt_reg)
                    + 0.10 * F.mse_loss(onl_tgt, pred_r.detach())
                    + 0.06 * z_reg.pow(2).mean()  # L2 shrinkage of a deterministic output (not a VIB/KL term)
                )
            loss_jepa = 0.35 * loss_jepa_base + self.cfg.regime_jepa_weight * loss_jepa_reg
        else:
            loss_jepa_reg = z_slow.new_zeros(())
            loss_jepa = loss_jepa_base

        loss_jepa_cell = z_slow.new_zeros(())
        if z_cell is not None and tgt_cell is not None:
            B_c, nc_c, dc_c = z_cell.shape
            n_la, n_lo = self.cfg.pp.n_grid_lat, self.cfg.pp.n_grid_lon
            z_map = z_cell.permute(0, 2, 1).reshape(B_c, dc_c, n_la, n_lo)
            h_map = torch.log(h.clamp_min(1e-6))[:, None, None, None].expand(B_c, 1, n_la, n_lo)
            pred_c = self.pred_cell_net(torch.cat([z_map, h_map], dim=1)).reshape(B_c, dc_c, nc_c).permute(0, 2, 1)
            if self.cfg.true_ema_jepa_targets:
                vf = batch.get("ssl_valid_fast", torch.ones(B_c, device=z_cell.device)).to(z_cell.dtype)
                vf_den = vf.sum().clamp_min(1.0)
                cf_fut = batch["future_cell_field_context"]
                act_w = 1.0 + 2.5 * (cf_fut[..., 2] > 0.05).to(z_cell.dtype)
                per_win_c = ((pred_c - tgt_cell).pow(2).mean(dim=-1) * act_w).mean(dim=-1)
                mse_c = (per_win_c * vf).sum() / vf_den
                # Subsample active + random cell embeddings for VICReg variance/covariance anti-collapse
                z_c_flat = z_cell.reshape(-1, dc_c)
                if z_c_flat.shape[0] > 512:
                    stride_c = max(1, z_c_flat.shape[0] // 512)
                    z_c_sub = z_c_flat[::stride_c]
                else:
                    z_c_sub = z_c_flat
                loss_jepa_cell = (
                    mse_c
                    + 0.30 * vicreg_anti_collapse_loss(z_c_sub, target_std=0.45)
                    + 0.03 * z_cell.pow(2).mean()
                )
            else:
                cft = batch["cell_field_target"]
                onl_c_tgt = cft @ self.cell_tgt_anchor + 0.20 * self.onl_cell_tgt_mlp(cft)
                act_w = 1.0 + 3.0 * (cft[..., 0] > 0.05).to(z_cell.dtype)
                mse_c = ((pred_c - tgt_cell).pow(2).mean(dim=-1) * act_w).mean()
                loss_jepa_cell = mse_c + 0.10 * F.mse_loss(onl_c_tgt, pred_c.detach()) + 0.04 * z_cell.pow(2).mean()
            loss_jepa = loss_jepa + self.cfg.cell_jepa_weight * loss_jepa_cell

        loss_jepa_seq = z_slow.new_zeros(())
        if z_seq is not None and tgt_seq is not None:
            p_mk_s = batch.get("parent_mask", batch["event_mask"])[:, : z_seq.shape[1]].to(z_seq.dtype)
            h_seq = torch.log(h.clamp_min(1e-6))[:, None, None].expand(z_seq.shape[0], z_seq.shape[1], 1)
            pred_s = self.pred_seq_net(torch.cat([z_seq, h_seq], dim=-1))
            if self.cfg.true_ema_jepa_targets:
                vf_s = batch.get("ssl_valid_fast", torch.ones(z_seq.shape[0], device=z_seq.device)).to(z_seq.dtype)[:, None]
                eff_mk_s = p_mk_s * vf_s
                denom_s = eff_mk_s.sum().clamp_min(1.0)
                mse_s = ((pred_s - tgt_seq).pow(2).mean(dim=-1) * eff_mk_s).sum() / denom_s
                act_s_bool = (p_mk_s > 0.5)
                z_s_act = z_seq[act_s_bool]
                if z_s_act.shape[0] > 512:
                    z_s_act = z_s_act[:: max(1, z_s_act.shape[0] // 512)]
                vic_s = (
                    0.30 * vicreg_anti_collapse_loss(z_s_act, target_std=0.45)
                    if z_s_act.shape[0] >= 8
                    else z_seq.new_zeros(())
                )
                vib_s = (z_seq.pow(2).mean(dim=-1) * p_mk_s).sum() / p_mk_s.sum().clamp_min(1.0)
                loss_jepa_seq = mse_s + vic_s + 0.03 * vib_s
            else:
                pst = batch["parent_seq_target"][:, : z_seq.shape[1]]
                onl_s_tgt = pst @ self.seq_tgt_anchor + 0.20 * self.onl_seq_tgt_mlp(pst)
                denom_s = p_mk_s.sum().clamp_min(1.0)
                mse_s = ((pred_s - tgt_seq).pow(2).mean(dim=-1) * p_mk_s).sum() / denom_s
                mse_s_onl = ((onl_s_tgt - pred_s.detach()).pow(2).mean(dim=-1) * p_mk_s).sum() / denom_s
                vib_s = (z_seq.pow(2).mean(dim=-1) * p_mk_s).sum() / denom_s  # L2 shrinkage, not a VIB/KL term
                loss_jepa_seq = mse_s + 0.10 * mse_s_onl + 0.04 * vib_s
            loss_jepa = loss_jepa + self.cfg.seq_jepa_weight * loss_jepa_seq

        fc_w = float(getattr(self, "_fc_w", 1.0))
        jepa_w = float(getattr(self, "_jepa_w", self.cfg.jepa_loss_weight))
        if fc_w > 0.0:
            p_ev = batch.get("parent_events", batch["events"])
            p_mk = batch.get("parent_mask", batch["event_mask"])
            par = self.pp_head(
                z_slow,
                z_fast,
                h,
                events=p_ev,
                event_mask=p_mk,
                skip_volterra_psi=True,
                cell_latents=z_cell,
                sub_trig_mass=batch.get("sub_trig_mass"),
                seq_latents=z_seq,
            )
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
                fut_dt=fut[..., 0],
                past_events=p_ev,
                past_mask=p_mk,
                teacher_forced_hawkes=True,
            )
            reg_pen = self.pp_head.regime_modulation_penalty(par)
            loss_pp = -ll.mean() / 12.0 + reg_pen

            m0_full_rate = self.pp_head.implied_moment_rate_nm_yr(par, h)
            m0_sec_rate = self.pp_head.secular_moment_rate_nm_yr(par).mean()
            target_m0 = self.cfg.pp.target_moment_rate_nm_yr
            log_ratio_sec = torch.log(m0_sec_rate.clamp_min(1e12) / target_m0)
            loss_moment = F.relu(math.log(0.5) - log_ratio_sec).pow(2) + F.relu(log_ratio_sec - math.log(1.6)).pow(2)
            m0_rate = m0_full_rate
            mean_pred_c = float(par["total"].mean().detach())
            mean_r_d = float(par["r_disp"].mean().detach())
            med_m0 = float(m0_rate.median().detach())
            pp_nll_val = float((-ll.mean()).detach())
        else:
            loss_pp = z_slow.new_zeros(())
            reg_pen = z_slow.new_zeros(())
            loss_moment = z_slow.new_zeros(())
            mean_pred_c = 0.0
            mean_r_d = 1.0
            med_m0 = float(self.cfg.pp.target_moment_rate_nm_yr)
            pp_nll_val = 0.0

        # Backbone anti-collapse: VICReg covariance decorrelation + LeJEPA SIGReg on core representations
        # (NEVER apply variance-floor inflation to z_reg = z_slow[:, -r_dim:], so z_reg shrinks to 0 when no regime exists!)
        zs_core = z_slow[:, :-r_dim]
        loss_vicreg = vicreg_anti_collapse_loss(z_fast) + 0.5 * vicreg_anti_collapse_loss(zs_core)
        if z_fast.shape[0] >= 4 and self.cfg.sigreg_weight > 0:
            zf_c = z_fast - z_fast.mean(0, keepdim=True)
            zs_c = zs_core - zs_core.mean(0, keepdim=True)
            loss_sigreg = 0.5 * (
                sigreg_epps_pulley(zf_c, n_dirs=48, generator=generator)
                + sigreg_epps_pulley(zs_c, n_dirs=32, generator=generator)
            )
        else:
            loss_sigreg = z_fast.new_zeros(())

        self._terms = (loss_pp, loss_jepa)
        total = (
            fc_w * loss_pp
            + jepa_w * loss_jepa
            + self.cfg.moment_budget_weight * loss_moment
            + self.cfg.vicreg_weight * loss_vicreg
            + self.cfg.sigreg_weight * loss_sigreg
        )
        metrics = {
            "loss": float(total.detach()),
            "pp_nll": pp_nll_val,
            "jepa_nll": float(loss_jepa.detach()),
            "jepa_reg_nll": float(loss_jepa_reg.detach()),
            "jepa_cell_nll": float(loss_jepa_cell.detach()),
            "jepa_seq_nll": float(loss_jepa_seq.detach()),
            "regime_pen": float(reg_pen.detach()),
            "moment_pen": float(loss_moment.detach()),
            "vicreg": float(loss_vicreg.detach()),
            "sigreg": float(loss_sigreg.detach()),
            "mean_pred_count": mean_pred_c,
            "mean_r_disp": mean_r_d,
            "median_m0_rate": med_m0,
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
        mono_weight: float = 0.0,
        fit_scalar: bool = False,
    ) -> dict[str, float]:
        """Calibrate ``disp_r`` (``r(z_t) = softplus(W_r z_t)``) via pre-test OOF NB MLE.

        Audit L0 F06 / JEPA F9: out-of-fold rate predictions ``mu_oof`` come from time-blocked
        fold models (avoiding in-sample rate overfitting), while the covariate latents ``z_tr``
        are extracted from THIS main model's own frozen encoder so ``W_r`` lives strictly in
        the main model's latent coordinate system (fixing cross-fold latent rotation mismatch).
        The ad-hoc correlation prior is disabled by default (``mono_weight=0.0``), and
        ``fit_scalar=True`` fits a single constant NB dispersion parameter.
        """
        from torch.utils.data import DataLoader

        saved_torch_rng = torch.get_rng_state()
        saved_np_rng = np.random.get_state()
        try:
            tr_idx = np.asarray(train_indices, dtype=int)
            n_tr = len(tr_idx)
            oof_mu = np.zeros(n_tr, dtype=np.float32)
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
                preds_val = []
                with torch.no_grad():
                    for batch_v in DataLoader([cached_items[i] for i in val_sub_idx], batch_size=64, shuffle=False):
                        par_v = fold_model.decode_intensity(batch_v)
                        preds_val.extend(par_v["total"].cpu().numpy().tolist())
                oof_mu[val_pos] = np.asarray(preds_val, dtype=np.float32)

            was_training = self.training
            self.eval()
            # Extract latents from THIS main model's frozen encoder (aligned latent space!)
            z_main_list, exc_main_list = [], []
            with torch.no_grad():
                for batch_m in DataLoader([cached_items[int(i)] for i in tr_idx], batch_size=64, shuffle=False):
                    par_m = self.decode_intensity(batch_m)
                    z_main_list.append(torch.cat([par_m["z_slow"], par_m["z_fast"]], dim=-1).cpu().numpy())
                    exc_main_list.append(par_m["exc_k"].sum(dim=-1).cpu().numpy())
            z_tr = torch.from_numpy(np.concatenate(z_main_list, axis=0).astype(np.float32))
            exc_tr = torch.from_numpy(np.concatenate(exc_main_list, axis=0).astype(np.float32))
            mu_t = torch.from_numpy(oof_mu)
            y_t = torch.from_numpy(oof_y)

            exc_norm = (torch.log1p(exc_tr) - torch.log1p(exc_tr).mean()) / (torch.log1p(exc_tr).std() + 1e-6)

            with torch.no_grad():
                self.pp_head.disp_r.weight.zero_()
                self.pp_head.disp_r.bias.fill_(2.5)

            params_r = [self.pp_head.disp_r.bias] if fit_scalar else list(self.pp_head.disp_r.parameters())
            opt_r = torch.optim.AdamW(params_r, lr=0.03, weight_decay=0.0)
            for _ in range(300):
                lin_r = self.pp_head.disp_r(z_tr).squeeze(-1)
                r_pred = F.softplus(lin_r).clamp(0.15, 250.0)
                nll_nb = -self.pp_head.nb_count_log_pmf(y_t, mu_t, r_pred).mean()
                reg = l2_reg * self.pp_head.disp_r.weight.pow(2).sum()
                if mono_weight > 0.0:
                    corr_cov = (lin_r - lin_r.mean()) * exc_norm
                    reg = reg + mono_weight * F.relu(corr_cov.mean() + 0.35)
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
    """Backbone participation ratio, PC1 share and two pairwise-cosine statistics.

    ``mean_cosine`` is the mean pairwise cosine of the raw (uncentred) latents, the statistic
    quoted in design note §10.2; ``mean_abs_centered_cosine`` is the mean |cosine| after
    removing the batch mean (about sqrt(2 / (pi d)) for isotropic data). Audit F24: the two
    branches used to return different keys and only the centred |cos| was computed.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.shape[0] < 3:
        nan = float("nan")
        return {"participation_ratio": nan, "pc1_share": nan, "mean_abs_centered_cosine": nan, "mean_cosine": nan}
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
    zr = z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-12, None)
    mean_cos = float((zr @ zr.T)[iu].mean()) if iu[0].size > 0 else 1.0
    return {
        "participation_ratio": pr,
        "pc1_share": pc1,
        "mean_abs_centered_cosine": mean_abs_cos,
        "mean_cosine": mean_cos,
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


def _zechar_poisson_s_stat(cell_counts: np.ndarray, lam_cell: np.ndarray) -> np.ndarray:
    """Exact Zechar et al. (2010, Eqs. 12, 20-21) Poisson S-test joint log-likelihood.

    L(omega | lambda) = sum_c [-lambda_c + omega_c log(lambda_c) - log(omega_c!)].
    Audit L0 F09: retains the ``-sum_c log(omega_c!)`` combinatorial penalty so clustered
    cell counts are scored identically to pyCSEP.
    """
    from scipy.special import gammaln

    counts = np.asarray(cell_counts, dtype=np.float64)
    lam = np.maximum(np.asarray(lam_cell, dtype=np.float64), 1e-15)
    return np.sum(-lam + counts * np.log(lam) - gammaln(counts + 1.0), axis=-1)


def csep_iid_s_quantiles(
    expected_cell_probs: np.ndarray,
    future_events_list: list[np.ndarray],
    cfg: AnisotropicPPConfig,
    n_sim: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Conditionally i.i.d. multinomial CSEP S-test quantile baseline (Zechar et al. 2010).

    Audit L0 F09: uses the exact Zechar (2010) Poisson log-likelihood statistic including
    ``-sum_c log(omega_c!)`` with ``lambda_c = N_obs * p_c`` and simulated catalogs drawn
    directly from the forecast spatial distribution ``p_c``.
    """
    rng = np.random.default_rng(seed)
    n_cells_cfg = cfg.n_grid_lat * cfg.n_grid_lon
    quantiles = []
    for w_idx, evs in enumerate(future_events_list):
        n_obs = len(evs)
        if n_obs < 1:
            continue
        p_cell = np.maximum(expected_cell_probs[w_idx].ravel(), 1e-12)
        p_cell = p_cell / p_cell.sum()
        lam_cell = n_obs * p_cell
        lats, lons = evs[:, 1], evs[:, 2]
        i_lat = np.clip(((lats - cfg.min_lat) / (cfg.max_lat - cfg.min_lat) * cfg.n_grid_lat).astype(int), 0, cfg.n_grid_lat - 1)
        i_lon = np.clip(((lons - cfg.min_lon) / (cfg.max_lon - cfg.min_lon) * cfg.n_grid_lon).astype(int), 0, cfg.n_grid_lon - 1)
        obs_cells = i_lat * cfg.n_grid_lon + i_lon
        obs_counts = np.bincount(obs_cells, minlength=n_cells_cfg)
        obs_ll = float(_zechar_poisson_s_stat(obs_counts, lam_cell))
        sim_counts = rng.multinomial(n_obs, p_cell, size=n_sim)
        sim_lls = _zechar_poisson_s_stat(sim_counts, lam_cell[None, :])
        quantiles.append(float(np.mean(sim_lls <= obs_ll + 1e-9)))
    return np.asarray(quantiles, dtype=np.float64)


def csep_forecast_s_quantiles(
    pp_head: AnisotropicPointProcessHead,
    par_list: list[dict[str, torch.Tensor]],
    future_events_list: list[np.ndarray],
    horizons_days: float | list[float] = 7.0,
    n_sim: int = 250,
    seed: int = 0,
) -> np.ndarray:
    """Forecast-consistent CSEP S-test (audit L0 F01 / F09): simulates null catalogs directly
    from the forecast model's own spatial distribution ``spatial_cell_probs(par)`` and scores
    with the exact Zechar (2010) Poisson log-likelihood statistic ``L(omega | N_obs * p_cell)``.
    """
    probs = np.stack(
        [pp_head.spatial_cell_probs(par)[0].detach().cpu().numpy().astype(np.float64) for par in par_list],
        axis=0,
    )
    return csep_iid_s_quantiles(probs, future_events_list, pp_head.cfg, n_sim=n_sim, seed=seed)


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

    Uses the exact Zechar (2010) Poisson log-likelihood statistic (audit L0 F09) while
    modeling within-window spatial clustering around parent seeds drawn from ``p_cell``.
    Note (audit L0 F01): for strict forecast-consistent CSEP testing against the model's
    own spatial density without external clustering assumptions, use ``csep_forecast_s_quantiles``.
    """
    rng = np.random.default_rng(seed)
    n_lat, n_lon = cfg.n_grid_lat, cfg.n_grid_lon
    n_cells = n_lat * n_lon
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
        lam_cell = n_obs * p_cell

        lats, lons = evs[:, 1], evs[:, 2]
        i_lat = np.clip(((lats - cfg.min_lat) / (cfg.max_lat - cfg.min_lat) * n_lat).astype(int), 0, n_lat - 1)
        i_lon = np.clip(((lons - cfg.min_lon) / (cfg.max_lon - cfg.min_lon) * n_lon).astype(int), 0, n_lon - 1)
        obs_cells = i_lat * n_lon + i_lon
        obs_counts = np.bincount(obs_cells, minlength=n_cells)
        obs_ll = float(_zechar_poisson_s_stat(obs_counts, lam_cell))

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
            sim_counts = np.bincount(si_lat * n_lon + si_lon, minlength=n_cells)
            sim_lls[s] = float(_zechar_poisson_s_stat(sim_counts, lam_cell))

        quantiles.append(float(np.mean(sim_lls <= obs_ll + 1e-9)))
    return np.asarray(quantiles, dtype=np.float64)
