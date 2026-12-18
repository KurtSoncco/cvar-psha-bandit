"""Fetch and SHA-256-seal untouched prospective blind earthquake catalogues for Gate C.

IMPORTANT PRE-REGISTRATION GUARD:
Do NOT execute this script until Gate A, Gate B (CA 1984-2015 -> 2016-2018), and Track 3 (L4)
have passed and ``docs/agentic_psha/PREREGISTRATION_BLIND_GATE_C.md`` has been committed to git.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREREG_DOC = ROOT / "docs" / "agentic_psha" / "PREREGISTRATION_BLIND_GATE_C.md"
OUT_DIR = ROOT / "experiments" / "blind_2026"


def _fetch_fdsn_csv(base_url: str, start_iso: str, end_iso: str, min_lat: float, max_lat: float,
                    min_lon: float, max_lon: float, min_mag: float, max_depth_km: float = 70.0) -> pd.DataFrame:
    params = {
        "starttime": start_iso,
        "endtime": end_iso,
        "minlatitude": f"{min_lat:.4f}",
        "maxlatitude": f"{max_lat:.4f}",
        "minlongitude": f"{min_lon:.4f}",
        "maxlongitude": f"{max_lon:.4f}",
        "minmagnitude": f"{min_mag:.2f}",
        "maxdepth": f"{max_depth_km:.1f}",
        "orderby": "time-asc",
        "format": "text",
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "eqjepa-csep-blind-audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            if getattr(resp, "status", 200) == 204:
                return pd.DataFrame(columns=["id", "time", "lat", "lon", "depth", "mag", "magtype"])
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 204:
            return pd.DataFrame(columns=["id", "time", "lat", "lon", "depth", "mag", "magtype"])
        raise
    raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    header_line = None
    data_lines = []
    for ln in raw_lines:
        if ln.startswith("#"):
            low = ln.lstrip("#").strip().lower()
            if "latitude" in low and "longitude" in low and "|" in low:
                header_line = ln.lstrip("#").strip()
        elif "|" in ln:
            data_lines.append(ln)
    if header_line is None or not data_lines:
        return pd.DataFrame(columns=["id", "time", "lat", "lon", "depth", "mag", "magtype"])
    header = [h.strip().lower() for h in header_line.split("|")]
    rows = [ln.split("|")[: len(header)] for ln in data_lines]
    df_raw = pd.DataFrame(rows, columns=header)
    col_map = {
        "eventid": "id",
        "#eventid": "id",
        "time": "time",
        "latitude": "lat",
        "longitude": "lon",
        "depth/km": "depth",
        "depth": "depth",
        "magnitude": "mag",
        "magtype": "magtype",
        "magauthor": "magtype",
    }
    mapped = {}
    for c in df_raw.columns:
        k = c.lstrip("#").strip().lower()
        if k in col_map and col_map[k] not in mapped:
            mapped[col_map[k]] = df_raw[c]
    out = pd.DataFrame(mapped)
    if "magtype" not in out.columns:
        out["magtype"] = "ml"
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out["depth"] = pd.to_numeric(out["depth"], errors="coerce").fillna(5.0).clip(lower=0.0)
    out["mag"] = pd.to_numeric(out["mag"], errors="coerce")
    out = out.dropna(subset=["time", "lat", "lon", "mag"]).copy()
    out["time"] = pd.to_datetime(out["time"], format="mixed", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return out[["id", "time", "lat", "lon", "depth", "mag", "magtype"]]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _maxc_completeness_estimate(mags: np.ndarray, bin_w: float = 0.1) -> float:
    """Woessner & Wiemer (2005) MAXC + 0.2 conservative completeness threshold check."""
    if mags.size < 50:
        return float("nan")
    bins = np.arange(np.floor(mags.min() * 10) / 10.0, np.ceil(mags.max() * 10) / 10.0 + bin_w, bin_w)
    hist, edges = np.histogram(mags, bins=bins)
    mode_m = float(0.5 * (edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1]))
    return round(mode_m + 0.20, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-prereg-doc", action="store_true", default=True)
    args = ap.parse_args()

    if args.require_prereg_doc and not PREREG_DOC.exists():
        raise RuntimeError(
            f"Refusing to download blind test catalogues before {PREREG_DOC} exists and is git-committed!"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Prospective California ComCat (2021-01-01 -> 2026-04-01: 3yr trailing context for 2024-04-01 -> 2026-03-31 blind test)
    usgs_url = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    ca_chunks = []
    ca_windows = [
        ("2021-01-01T00:00:00", "2022-07-01T00:00:00"),
        ("2022-07-01T00:00:00", "2024-01-01T00:00:00"),
        ("2024-01-01T00:00:00", "2025-04-01T00:00:00"),
        ("2025-04-01T00:00:00", "2026-04-08T00:00:00"),
    ]
    for s_t, e_t in ca_windows:
        print(f"[USGS CA] Fetching {s_t} -> {e_t} ...", flush=True)
        ca_chunks.append(_fetch_fdsn_csv(usgs_url, s_t, e_t, 32.0, 42.0, -125.0, -114.0, 1.8, 65.0))
    df_ca_new = pd.concat(ca_chunks, ignore_index=True).drop_duplicates(subset=["id"]).sort_values("time")
    ca_path = OUT_DIR / "california_2021_2026_m18_prospective_blind.csv"
    df_ca_new.to_csv(ca_path, index=False)

    # 2. Out-of-Region CSEP Italy (INGV FDSN 2005-01-01 -> 2025-12-31, M >= 1.8 context, M >= 2.8 CSEP target)
    ingv_url = "https://webservices.ingv.it/fdsnws/event/1/query"
    it_chunks = []
    for yr in range(2005, 2026):
        for s_md, e_md in (("01-01", "05-01"), ("05-01", "09-01"), ("09-01", "01-01")):
            s_t = f"{yr}-{s_md}T00:00:00"
            e_t = f"{yr + 1}-{e_md}T00:00:00" if e_md == "01-01" else f"{yr}-{e_md}T00:00:00"
            print(f"[INGV Italy] Fetching {s_t} -> {e_t} ...", flush=True)
            it_chunks.append(_fetch_fdsn_csv(ingv_url, s_t, e_t, 36.0, 47.0, 6.0, 19.0, 1.8, 65.0))
    df_it = pd.concat(it_chunks, ignore_index=True).drop_duplicates(subset=["id"]).sort_values("time")
    it_path = OUT_DIR / "italy_ingv_2005_2025_m18_blind.csv"
    df_it.to_csv(it_path, index=False)

    ca_test_mags = df_ca_new[df_ca_new["time"] >= "2024-04-01"]["mag"].to_numpy(dtype=float)
    it_test_mags = df_it[df_it["time"] >= "2018-01-01"]["mag"].to_numpy(dtype=float)

    manifest = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "california_prospective": {
            "path": str(ca_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _sha256_file(ca_path),
            "n_rows_m18_2021_2026": int(len(df_ca_new)),
            "n_blind_test_m28_2024_04_to_2026_03": int(np.sum((df_ca_new["time"] >= "2024-04-01") & (df_ca_new["time"] < "2026-04-01") & (df_ca_new["mag"] >= 2.8))),
            "max_mag_blind_window": float(np.max(ca_test_mags)) if ca_test_mags.size > 0 else float("nan"),
            "maxc_plus_02_mc_est": _maxc_completeness_estimate(ca_test_mags),
        },
        "italy_ingv_csep": {
            "path": str(it_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _sha256_file(it_path),
            "n_rows_m18_2005_2025": int(len(df_it)),
            "n_train_m28_2005_2017": int(np.sum((df_it["time"] < "2018-01-01") & (df_it["mag"] >= 2.8))),
            "n_blind_test_m28_2018_2025": int(np.sum((df_it["time"] >= "2018-01-01") & (df_it["time"] < "2026-01-01") & (df_it["mag"] >= 2.8))),
            "max_mag_blind_window": float(np.max(it_test_mags)) if it_test_mags.size > 0 else float("nan"),
            "maxc_plus_02_mc_est": _maxc_completeness_estimate(it_test_mags),
        },
    }
    man_path = OUT_DIR / "manifest_sha256.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
