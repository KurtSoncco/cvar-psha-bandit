"""Leakage-safe multi-resolution catalogue tensors for EQ-JEPA."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import numpy as np
import torch
from torch.utils.data import Dataset
from cvar_psha.eq_jepa.catalog import EarthquakeEvent

# Reference ETAS kernel used ONLY to rank past events when the history exceeds the token
# budget (audit L0 F04). HKJ06 = Helmstetter, Kagan & Jackson 2006 (Hazards/Seismic Hazard
# and Risk/2006 - Helmstetter - Comparison of Short-Term and Time-Independent Earthquake
# Forecast Models for Southern California.md): alpha = 0.8, p = 1.18 (Table 1 model 3, L259),
# c = 0.0035 d (L129).
REF_ETAS_ALPHA = 0.8
REF_ETAS_P = 1.18
REF_ETAS_C_DAYS = 0.0035


def seismic_moment_e18(magnitude) -> np.ndarray:
    """Seismic moment in units of 1e18 N*m: M0 = 10^(1.5 M + 9.1) N*m.

    Hanks & Kanamori / IASPEI Mw = (2/3) log10 M0 - 6.07 (Havskov 2010 Eq. 6.20,
    Books/Seismology/2010 - Havskov - Routine Data Processing in Earthquake
    Seismology.md#L1678-L1682). 1e18 N*m is about Mw 5.94, so monthly sums are O(0.01-100),
    the same scale as the monthly counts they sit next to (MultiScaleCatalogDataset uses the
    same units, ``m0_e18``).
    """
    return 10.0 ** (1.5 * np.asarray(magnitude, dtype=np.float64) + 9.1 - 18.0)


def select_triggering_history(ages_days, mags, horizon_days: float, max_events: int) -> np.ndarray:
    """Indices (ascending) of at most ``max_events`` past events to keep as history tokens.

    Truncating to the most recent events drops the mainshock during a sequence, although
    its productivity dominates the triggered rate (ETAS sums over all past events, HKJ06
    Eq. 9, L113-L115). Instead each event is scored by its expected number of direct
    offspring in the forecast window under the reference kernel,
        rho(m) * int_a^{a+Delta} psi = 10^{alpha m} (c/A)^q [1 - (1 + Delta/A)^{-q}],
    A = a + c, q = p - 1 (HKJ06 Eqs. 11-12), and the top ``max_events`` are kept. This keeps
    large events of any age within the window and the most recent small ones. When there
    are no more than ``max_events`` events, all are kept (identical to before).
    """
    ages = np.maximum(np.asarray(ages_days, dtype=np.float64), 0.0)
    n = ages.size
    if n <= max_events:
        return np.arange(n)
    m = np.asarray(mags, dtype=np.float64)
    q = REF_ETAS_P - 1.0
    A = ages + REF_ETAS_C_DAYS
    log_i0 = q * np.log(REF_ETAS_C_DAYS / A) + np.log(-np.expm1(-q * np.log1p(max(float(horizon_days), 1e-6) / A)))
    score = REF_ETAS_ALPHA * math.log(10.0) * m + log_i0
    keep = np.argsort(-score, kind="stable")[:max_events]
    return np.sort(keep)


@dataclass(frozen=True)
class RegionGrid:
    min_lat: float; max_lat: float; min_lon: float; max_lon: float
    n_lat: int = 8; n_lon: int = 8; magnitude_edges: tuple[float, ...] = (3.0, 4.0, 5.0, 6.0, 10.0)
    @property
    def n_cells(self) -> int: return self.n_lat * self.n_lon
    @property
    def n_mag(self) -> int: return len(self.magnitude_edges) - 1
    def cell_index(self, event: EarthquakeEvent) -> int | None:
        if not (self.min_lat <= event.latitude <= self.max_lat and self.min_lon <= event.longitude <= self.max_lon): return None
        i = min(self.n_lat - 1, int((event.latitude-self.min_lat)/(self.max_lat-self.min_lat)*self.n_lat))
        j = min(self.n_lon - 1, int((event.longitude-self.min_lon)/(self.max_lon-self.min_lon)*self.n_lon))
        return i * self.n_lon + j
    def mag_index(self, magnitude: float) -> int | None:
        idx = int(np.searchsorted(self.magnitude_edges, magnitude, side="right") - 1)
        return idx if 0 <= idx < self.n_mag else None


class CatalogWindowDataset(Dataset):
    """Each sample uses events strictly before ``issue_time``; target is future count tensor."""
    def __init__(self, events: list[EarthquakeEvent], grid: RegionGrid, issue_times: list[datetime],
                 history_days: int = 30, long_months: int = 120, horizon_days: int = 1, max_events: int = 256):
        self.events = sorted(events, key=lambda e: e.time)
        self.grid, self.issue_times = grid, issue_times
        self.history_days, self.long_months, self.horizon_days, self.max_events = history_days, long_months, horizon_days, max_events

    def __len__(self) -> int: return len(self.issue_times)
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        t = self.issue_times[index]
        if t.tzinfo is None: t = t.replace(tzinfo=timezone.utc)
        past = [e for e in self.events if t-timedelta(days=self.history_days) <= e.time < t]
        # keep the events that matter most for triggering, not just the most recent (audit F04)
        sel = select_triggering_history([(t-e.time).total_seconds()/86400 for e in past],
                                        [e.magnitude for e in past], self.horizon_days, self.max_events)
        past = [past[i] for i in sel]
        future = [e for e in self.events if t <= e.time < t+timedelta(days=self.horizon_days)]
        tokens = np.zeros((self.max_events, 5), np.float32); mask = np.zeros(self.max_events, bool)
        for k, e in enumerate(past):
            tokens[k] = [(t-e.time).total_seconds()/86400, e.latitude, e.longitude, e.depth_km, e.magnitude]; mask[k] = True
        # oldest-to-newest monthly rate/moment summaries; no future information
        long = np.zeros((self.long_months, 2), np.float32)
        for m in range(self.long_months):
            end = t - timedelta(days=30*(self.long_months-m-1)); start = end-timedelta(days=30)
            es = [e for e in self.events if start <= e.time < end]
            # moment in 1e18 N*m (was 10**(1.5M)/1e18, missing 10**9.1: audit V5)
            long[m] = [len(es), float(seismic_moment_e18([e.magnitude for e in es]).sum())]
        counts = np.zeros((self.grid.n_cells, self.grid.n_mag), np.float32)
        for e in future:
            c, mag = self.grid.cell_index(e), self.grid.mag_index(e.magnitude)
            if c is not None and mag is not None: counts[c, mag] += 1
        future_tokens = np.zeros((self.max_events, 5), np.float32); future_mask = np.zeros(self.max_events, bool)
        for k, e in enumerate(future[-self.max_events:]):
            future_tokens[k] = [(e.time-t).total_seconds()/86400, e.latitude, e.longitude, e.depth_km, e.magnitude]; future_mask[k] = True
        # The target branch sees only the held-out future window. Its last
        # summary token makes a non-event window distinguishable from padding.
        future_long = np.zeros_like(long)
        future_long[-1] = [len(future), float(seismic_moment_e18([e.magnitude for e in future]).sum())]
        return {"events": torch.from_numpy(tokens), "event_mask": torch.from_numpy(mask), "long_history": torch.from_numpy(long),
                "future_events": torch.from_numpy(future_tokens), "future_mask": torch.from_numpy(future_mask),
                "future_long_history": torch.from_numpy(future_long), "counts": torch.from_numpy(counts),
                "horizon_days": torch.tensor(float(self.horizon_days))}
