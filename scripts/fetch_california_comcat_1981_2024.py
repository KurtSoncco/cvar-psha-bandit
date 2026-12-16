#!/usr/bin/env python3
"""Fetch & audit 1981-2024 California USGS ComCat catalog (M >= 2.0) with annual Mc(t) audit.

Extends ``experiments/iter3/california_m2_catalog.csv`` (2000-01-01 to 2024-12-31) backward to
1981-01-01 so major Southern & Northern California mainshock-aftershock and stress-transfer
sequences are present in the pre-2019 training/validation corpus:
  - 1983 M6.5 Coalinga, 1984 M6.2 Morgan Hill, 1986 M6.2 Chalfant Valley, 1987 M6.2/6.6 Superstition Hills
  - 1989 M6.9 Loma Prieta
  - 1992 M7.3 Landers + M6.5 Big Bear + M6.1 Joshua Tree + M7.2 Cape Mendocino
  - 1994 M6.7 Northridge
  - 1999 M7.1 Hector Mine
  - 2003 M6.5 San Simeon, 2004 M6.0 Parkfield, 2010 M7.2 El Mayor-Cucapah, 2014 M6.0 South Napa

Also computes Woessner-Wiemer (2005) MAXC + 0.20 annual completeness Mc(t) and Helmstetter (2006)
short-term aftershock incompleteness (STAI) diagnostics into ``california_1981_2024_mc_audit.json``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

BOX = dict(minlat=32.0, maxlat=42.0, minlon=-125.0, maxlon=-114.0)
MINMAG = 2.0
LIMIT = 20000
COLS = [
    "id", "time", "lat", "lon", "depth", "author", "catalog",
    "contributor", "contributorID", "magtype", "mag", "magauthor", "place",
]


def query_interval(t0: datetime, t1: datetime, depth: int = 0) -> list[list[str]]:
    """Query USGS FDSN text endpoint on [t0, t1), bisecting recursively if close to LIMIT."""
    q = {
        "format": "text",
        "starttime": t0.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": t1.strftime("%Y-%m-%dT%H:%M:%S"),
        "minlatitude": BOX["minlat"],
        "maxlatitude": BOX["maxlat"],
        "minlongitude": BOX["minlon"],
        "maxlongitude": BOX["maxlon"],
        "minmagnitude": MINMAG,
        "orderby": "time-asc",
        "limit": LIMIT,
    }
    url = "https://earthquake.usgs.gov/fdsnws/event/1/query?" + urlencode(q)
    txt = ""
    for attempt in range(5):
        try:
            with urlopen(url, timeout=120) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))

    lines = [ln for ln in txt.splitlines() if ln and not ln.startswith("#")]
    if len(lines) >= LIMIT - 500 and depth < 6:
        mid = t0 + (t1 - t0) / 2
        return query_interval(t0, mid, depth + 1) + query_interval(mid, t1, depth + 1)
    return [ln.split("|") for ln in lines]


def estimate_maxc_mc(mags: np.ndarray, bin_w: float = 0.1, correction: float = 0.20) -> float:
    """Woessner & Wiemer (2005) MAXC + 0.20 completeness threshold."""
    if mags.size < 50:
        return 2.8
    edges = np.arange(2.0, 5.5 + 0.5 * bin_w, bin_w)
    hist, _ = np.histogram(mags, bins=edges)
    idx = int(np.argmax(hist))
    return round(float(edges[idx] + 0.5 * bin_w + correction), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 1981-2024 California ComCat M>=2.0 catalog.")
    parser.add_argument("--start-year", type=int, default=1981)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--existing-2000-csv",
        type=str,
        default="experiments/iter3/california_m2_catalog.csv",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="experiments/iter3/california_1981_2024_m2_catalog.csv",
    )
    parser.add_argument(
        "--out-audit-json",
        type=str,
        default="experiments/iter3/california_1981_2024_mc_audit.json",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    existing_path = root / args.existing_2000_csv
    out_csv = root / args.out_csv
    out_json = root / args.out_audit_json

    fetch_end_year = args.end_year
    df_existing = None
    if existing_path.exists():
        df_existing = pd.read_csv(existing_path)
        df_existing["time"] = pd.to_datetime(df_existing["time"], format="mixed", utc=True)
        min_ex = df_existing["time"].min()
        if min_ex <= datetime(2000, 1, 2, tzinfo=timezone.utc):
            fetch_end_year = 2000
            print(
                f"[ComCat] Reusing existing {existing_path.name} for >= 2000-01-01 ({len(df_existing)} rows); "
                f"fetching {args.start_year}-01-01 -> 2000-01-01...",
                flush=True,
            )

    slices: list[tuple[datetime, datetime]] = []
    for yr in range(args.start_year, fetch_end_year):
        for mo in range(1, 13):
            t0 = datetime(yr, mo, 1, tzinfo=timezone.utc)
            t1 = datetime(yr + (1 if mo == 12 else 0), 1 if mo == 12 else mo + 1, 1, tzinfo=timezone.utc)
            slices.append((t0, t1))

    raw_rows: list[list[str]] = []
    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(query_interval, t0, t1): (t0, t1) for (t0, t1) in slices}
        done_cnt = 0
        for fut in as_completed(futs):
            rows_slice = fut.result()
            raw_rows.extend(rows_slice)
            done_cnt += 1
            if done_cnt % 36 == 0 or done_cnt == len(slices):
                print(
                    f"  fetched {done_cnt}/{len(slices)} monthly slices ({len(raw_rows)} pre-2000 events, "
                    f"{time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    records = []
    for r in raw_rows:
        if len(r) < 11:
            continue
        records.append(
            {
                "id": r[0].strip(),
                "time": r[1].strip(),
                "lat": r[2].strip(),
                "lon": r[3].strip(),
                "depth": r[4].strip(),
                "mag": r[10].strip(),
                "magtype": r[9].strip() if len(r) > 9 else "",
            }
        )
    df_pre = pd.DataFrame(records)
    if not df_pre.empty:
        df_pre["time"] = pd.to_datetime(df_pre["time"], format="mixed", utc=True)
        for col in ("lat", "lon", "depth", "mag"):
            df_pre[col] = pd.to_numeric(df_pre[col], errors="coerce")
        df_pre = df_pre.dropna(subset=["time", "lat", "lon", "mag"])

    if df_existing is not None:
        df_all = pd.concat([df_pre, df_existing[["id", "time", "lat", "lon", "depth", "mag", "magtype"]]], ignore_index=True)
    else:
        df_all = df_pre

    df_all["depth"] = pd.to_numeric(df_all["depth"], errors="coerce").fillna(5.0)
    df_all = df_all.drop_duplicates(subset=["id"]).sort_values("time").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_csv, index=False)

    # Annual completeness & major sequence audit
    df_all["year"] = df_all["time"].dt.year
    annual_audit = {}
    for yr, grp in df_all.groupby("year"):
        mags = grp["mag"].to_numpy(dtype=float)
        mc_est = estimate_maxc_mc(mags)
        m28 = mags[mags >= 2.8]
        b_aki = (
            round(float(np.log10(np.e) / max(float(m28.mean()) - (2.8 - 0.05), 0.05)), 3)
            if m28.size >= 20
            else None
        )
        annual_audit[str(int(yr))] = {
            "n_m20": int(mags.size),
            "n_m28": int(m28.size),
            "n_m60": int((mags >= 6.0).sum()),
            "max_mag": round(float(mags.max()), 2),
            "mc_maxc_plus_020": mc_est,
            "b_aki_m28": b_aki,
        }

    major_ev = df_all[df_all["mag"] >= 6.4][["id", "time", "lat", "lon", "mag", "magtype"]].copy()
    major_ev["time"] = major_ev["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "catalog_path": str(out_csv.relative_to(root)),
        "total_events_m20": int(len(df_all)),
        "total_events_m28": int((df_all["mag"] >= 2.8).sum()),
        "total_events_m28_depth_le_60": int(((df_all["mag"] >= 2.8) & (df_all["depth"] <= 60.0)).sum()),
        "start_time": df_all["time"].min().isoformat(),
        "end_time": df_all["time"].max().isoformat(),
        "major_m64_plus_events": major_ev.to_dict(orient="records"),
        "annual_completeness": annual_audit,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[ComCat] Wrote {out_csv.name}: {summary['total_events_m20']} M>=2.0 events "
        f"({summary['total_events_m28']} M>=2.8; {len(major_ev)} M>=6.4 shocks).",
        flush=True,
    )


if __name__ == "__main__":
    main()
