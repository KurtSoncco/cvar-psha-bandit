"""Catalog adapters. Network access is explicit; no client polls continuously."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


@dataclass(frozen=True)
class RegionBounds:
    """Geographic and completeness specification for a seismic monitoring region."""

    name: str
    min_latitude: float
    max_latitude: float
    min_longitude: float
    max_longitude: float
    min_magnitude: float = 2.8
    max_depth_km: float = 60.0
    target_moment_rate_nm_yr: float = 1.26e19


CALIFORNIA_REGION = RegionBounds(
    name="california",
    min_latitude=32.0,
    max_latitude=42.0,
    min_longitude=-125.0,
    max_longitude=-114.0,
    min_magnitude=2.8,
    max_depth_km=60.0,
    target_moment_rate_nm_yr=1.26e19,
)

CASCADIA_REGION = RegionBounds(
    name="cascadia",
    min_latitude=40.0,
    max_latitude=50.5,
    min_longitude=-128.5,
    max_longitude=-120.0,
    min_magnitude=2.8,
    max_depth_km=80.0,
    target_moment_rate_nm_yr=2.40e19,
)

JAPAN_REGION = RegionBounds(
    name="japan",
    min_latitude=30.0,
    max_latitude=46.0,
    min_longitude=128.0,
    max_longitude=148.0,
    min_magnitude=3.5,
    max_depth_km=120.0,
    target_moment_rate_nm_yr=1.80e20,
)

ITALY_REGION = RegionBounds(
    name="italy",
    min_latitude=36.0,
    max_latitude=47.5,
    min_longitude=6.5,
    max_longitude=19.0,
    min_magnitude=2.8,
    max_depth_km=60.0,
    target_moment_rate_nm_yr=4.50e18,
)

NEW_ZEALAND_REGION = RegionBounds(
    name="new_zealand",
    min_latitude=-48.0,
    max_latitude=-34.0,
    min_longitude=165.0,
    max_longitude=179.5,
    min_magnitude=3.0,
    max_depth_km=100.0,
    target_moment_rate_nm_yr=3.20e19,
)

REGION_PRESETS: dict[str, RegionBounds] = {
    "california": CALIFORNIA_REGION,
    "cascadia": CASCADIA_REGION,
    "japan": JAPAN_REGION,
    "italy": ITALY_REGION,
    "new_zealand": NEW_ZEALAND_REGION,
}


@dataclass(frozen=True)
class EarthquakeEvent:
    time: datetime
    latitude: float
    longitude: float
    depth_km: float
    magnitude: float
    event_id: str = ""


@dataclass(frozen=True)
class CatalogQuery:
    start_time: datetime
    end_time: datetime
    min_latitude: float
    max_latitude: float
    min_longitude: float
    max_longitude: float
    min_magnitude: float = 2.5
    max_depth_km: float = 700.0
    limit: int = 20_000

    def fdsn_params(self) -> dict[str, str | int | float]:
        return {
            "format": "text", "starttime": self.start_time.isoformat(), "endtime": self.end_time.isoformat(),
            "minlatitude": self.min_latitude, "maxlatitude": self.max_latitude,
            "minlongitude": self.min_longitude, "maxlongitude": self.max_longitude,
            "minmagnitude": self.min_magnitude, "maxdepth": self.max_depth_km,
            "orderby": "time-asc", "limit": self.limit,
        }


class FDSNEventClient:
    """Minimal standard FDSN event client; returns only canonical event fields."""
    def __init__(self, endpoint: str, timeout_s: int = 60):
        self.endpoint = endpoint.rstrip("/")
        self.timeout_s = timeout_s

    def fetch(self, query: CatalogQuery) -> list[EarthquakeEvent]:
        url = f"{self.endpoint}/query?{urlencode(query.fdsn_params())}"
        with urlopen(url, timeout=self.timeout_s) as response:  # nosec B310: caller selects known catalog endpoint
            text = response.read().decode("utf-8")
        return _parse_fdsn_text(text)


class CSVCatalogClient:
    """Shared CSV-loading logic for catalog sources with no live FDSN feed.

    Subclasses only differ in the error message / doc string, since the
    required standardized column set (``time, latitude, longitude, depth_km,
    magnitude`` plus an optional ``event_id``) is the same either way.
    """
    required = {"time", "latitude", "longitude", "depth_km", "magnitude"}
    label = "CSV"

    def fetch_csv(self, source: str | Path) -> list[EarthquakeEvent]:
        source = str(source)
        if source.startswith(("https://", "http://")):
            with urlopen(source, timeout=60) as response:  # nosec B310: explicit user URL
                raw = response.read().decode("utf-8")
        else:
            raw = Path(source).read_text(encoding="utf-8")
        rows = csv.DictReader(io.StringIO(raw))
        if not rows.fieldnames or not self.required.issubset(set(rows.fieldnames)):
            raise ValueError(f"{self.label} CSV needs columns {sorted(self.required)}")
        return [
            EarthquakeEvent(_parse_time(r["time"]), float(r["latitude"]), float(r["longitude"]),
                            float(r["depth_km"]), float(r["magnitude"]), r.get("event_id", ""))
            for r in rows
        ]


class KikNetCatalogClient(CSVCatalogClient):
    """KiK-net/K-NET catalogue adapter for an exported CSV or approved URL.

    NIED's waveform archive has access/usage rules and no stable public FDSN event
    endpoint. This adapter deliberately does not scrape it: provide an exported
    event CSV (or a project-approved CSV URL) with the documented columns.
    """
    label = "KiK-net"


class LocalCatalogClient(CSVCatalogClient):
    """Adapter for a previously-fetched, standardized-column catalog CSV.

    Use this to retrain/rerun deterministically against a frozen snapshot of a
    live source (e.g. the USGS pull cached for this project) without re-issuing
    network queries on every run. The CSV must already be in the standardized
    ``time, latitude, longitude, depth_km, magnitude[, event_id]`` schema --
    see ``write_standard_csv`` for producing one from a list of events.
    """
    label = "local catalog"


def write_standard_csv(events: list[EarthquakeEvent], path: str | Path) -> None:
    """Write events to the standardized CSV schema ``LocalCatalogClient`` reads back."""
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "latitude", "longitude", "depth_km", "magnitude", "event_id"])
        for e in events:
            w.writerow([e.time.isoformat(), e.latitude, e.longitude, e.depth_km, e.magnitude, e.event_id])


def get_catalog_client(name: str) -> FDSNEventClient | KikNetCatalogClient | LocalCatalogClient:
    """Return the named supported source adapter.

    ``usgs`` uses the USGS ComCat FDSN event service (global, includes the ANSS
    composite catalog used for California); ``epos`` uses the EMSC FDSN endpoint
    integrated with EPOS (Europe-Mediterranean). ``kiknet`` expects a
    user-supplied exported CSV. ``local`` expects a previously-cached,
    standardized-schema CSV (see ``write_standard_csv``/``LocalCatalogClient``).

    NOTE: EarthScope/IRIS retired ``service.iris.edu/fdsnws/event`` (returns
    HTTP 410 Gone as of 2023); the former ``iris`` adapter has been removed.
    Use ``usgs`` for a global/California catalog instead.
    """
    key = name.lower()
    if key == "usgs":
        return FDSNEventClient("https://earthquake.usgs.gov/fdsnws/event/1")
    if key == "epos":
        return FDSNEventClient("https://www.seismicportal.eu/fdsnws/event/1")
    if key in {"kiknet", "k-net", "knet"}:
        return KikNetCatalogClient()
    if key in {"local", "cached"}:
        return LocalCatalogClient()
    raise ValueError("source must be usgs, epos, kiknet, or local")


def _parse_time(value: str) -> datetime:
    value = value.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _parse_fdsn_text(text: str) -> list[EarthquakeEvent]:
    events = []
    for row in csv.reader(io.StringIO(text), delimiter="|"):
        if not row or row[0] == "EventID" or len(row) < 11:
            continue
        try:
            events.append(EarthquakeEvent(_parse_time(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[10]), row[0]))
        except (ValueError, IndexError):
            continue
    return events


class USGSComCatStreamer:
    """Stateful incremental catalog streamer over FDSN / USGS ComCat for any ``RegionBounds``.

    Maintains a time-ordered, deduplicated event buffer for operational short-horizon
    forecasting. Network calls are explicit (``backfill`` / ``poll_once``) and never
    spawn background threads implicitly.
    """

    def __init__(
        self,
        region: RegionBounds = CALIFORNIA_REGION,
        client: FDSNEventClient | None = None,
        lookback_days: float = 180.0,
    ):
        self.region = region
        self.client = client or FDSNEventClient("https://earthquake.usgs.gov/fdsnws/event/1")
        self.lookback_days = float(lookback_days)
        self._events_by_key: dict[str, EarthquakeEvent] = {}
        self.last_polled_utc: datetime | None = None

    @staticmethod
    def _event_key(ev: EarthquakeEvent) -> str:
        if ev.event_id:
            return ev.event_id
        return f"{ev.time.isoformat()}_{ev.latitude:.4f}_{ev.longitude:.4f}_{ev.magnitude:.2f}"

    def ingest(self, events: list[EarthquakeEvent]) -> int:
        """Merge events into the deduplicated buffer, returning count of new events."""
        added = 0
        for ev in events:
            if not (
                self.region.min_latitude <= ev.latitude <= self.region.max_latitude
                and self.region.min_longitude <= ev.longitude <= self.region.max_longitude
                and ev.magnitude >= self.region.min_magnitude
                and -5.0 <= ev.depth_km <= self.region.max_depth_km
            ):
                continue
            key = self._event_key(ev)
            if key not in self._events_by_key:
                added += 1
            self._events_by_key[key] = ev
        return added

    @property
    def events(self) -> list[EarthquakeEvent]:
        return sorted(self._events_by_key.values(), key=lambda e: e.time)

    def backfill(self, start_time: datetime, end_time: datetime, chunk_days: float = 90.0) -> int:
        """Fetch historical events in chunks to respect FDSN 20k-event query limits."""
        t0 = start_time if start_time.tzinfo else start_time.replace(tzinfo=timezone.utc)
        t1 = end_time if end_time.tzinfo else end_time.replace(tzinfo=timezone.utc)
        added = 0
        cur = t0
        while cur < t1:
            nxt = min(t1, cur + timedelta(days=chunk_days))
            q = CatalogQuery(
                start_time=cur,
                end_time=nxt,
                min_latitude=self.region.min_latitude,
                max_latitude=self.region.max_latitude,
                min_longitude=self.region.min_longitude,
                max_longitude=self.region.max_longitude,
                min_magnitude=self.region.min_magnitude,
                max_depth_km=self.region.max_depth_km,
            )
            added += self.ingest(self.client.fetch(q))
            cur = nxt
        self.last_polled_utc = t1
        return added

    def poll_once(self, now_utc: datetime | None = None, overlap_minutes: float = 15.0) -> int:
        """Fetch newly reported events since the last poll (with revision overlap)."""
        t_end = now_utc or datetime.now(timezone.utc)
        if t_end.tzinfo is None:
            t_end = t_end.replace(tzinfo=timezone.utc)
        if self.last_polled_utc is None:
            t_start = t_end - timedelta(days=self.lookback_days)
        else:
            t_start = self.last_polled_utc - timedelta(minutes=overlap_minutes)
        q = CatalogQuery(
            start_time=t_start,
            end_time=t_end,
            min_latitude=self.region.min_latitude,
            max_latitude=self.region.max_latitude,
            min_longitude=self.region.min_longitude,
            max_longitude=self.region.max_longitude,
            min_magnitude=self.region.min_magnitude,
            max_depth_km=self.region.max_depth_km,
        )
        added = self.ingest(self.client.fetch(q))
        self.last_polled_utc = t_end
        return added

    def save_snapshot(self, path: str | Path) -> None:
        write_standard_csv(self.events, path)
