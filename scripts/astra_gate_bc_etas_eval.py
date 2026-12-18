"""ASTRA v0.1 Recipe: Gate B (2016-2018 CA) & Blind Gate C (2024-2026 CA, 2018-2025 Italy) ETAS Multiverse Evaluation.

Evaluates stored Next-Gen EQ-JEPA Gate B and Blind Gate C models against an
ETASLiteBaseline configured strictly via ASTRA CLI decision flags. Enforces
exact legacy harness reproduction (< 1e-6) against stored ``d_etas_ig``.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cvar_psha.eq_jepa.baselines import ETASLiteBaseline, HistoricalRateBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid

CA_BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
ITALY_BOX = dict(min_lat=36.0, max_lat=47.0, min_lon=6.0, max_lon=19.0)
MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)


def _sha1_short(path: Path, n: int = 12) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _rolling_dates(t_start: datetime, t_end: datetime, stride_days: float) -> list[datetime]:
    out: list[datetime] = []
    t = t_start
    while t <= t_end:
        out.append(t)
        t += timedelta(days=stride_days)
    return out


def _load_csv_events(csv_path: Path, min_mag: float, box: dict[str, float]) -> list[EarthquakeEvent]:
    df = pd.read_csv(csv_path)
    col_t = "time" if "time" in df.columns else "Time"
    col_la = "lat" if "lat" in df.columns else "Latitude"
    col_lo = "lon" if "lon" in df.columns else "Longitude"
    col_dp = "depth" if "depth" in df.columns else "Depth/km"
    col_mg = "mag" if "mag" in df.columns else "Magnitude"
    col_id = "id" if "id" in df.columns else "EventID"
    df = df[
        (df[col_mg] >= min_mag)
        & (df[col_la] >= box["min_lat"])
        & (df[col_la] <= box["max_lat"])
        & (df[col_lo] >= box["min_lon"])
        & (df[col_lo] <= box["max_lon"])
        & (df[col_dp] <= 60.0)
    ].copy()
    df[col_t] = pd.to_datetime(df[col_t], format="mixed", utc=True)
    df = df.sort_values(col_t, kind="mergesort")
    return [
        EarthquakeEvent(t.to_pydatetime(), float(la), float(lo), max(float(dp), 0.0), float(mg), str(eid))
        for t, la, lo, dp, mg, eid in zip(df[col_t], df[col_la], df[col_lo], df[col_dp], df[col_mg], df[col_id])
    ]


def _pois_ll(n: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu_s = np.clip(mu, 1e-12, None)
    return n * np.log(mu_s) - mu_s - gammaln(n + 1.0)


def _obs_grid_counts(events_m28: list[EarthquakeEvent], grid: RegionGrid, issue_times: list[datetime], horizon_days: float) -> np.ndarray:
    tt = np.array([e.time.timestamp() for e in events_m28], dtype=np.float64)
    out = np.zeros((len(issue_times), grid.n_cells, grid.n_mag), dtype=np.float64)
    for w, t0 in enumerate(issue_times):
        a = int(np.searchsorted(tt, t0.timestamp(), side="left"))
        b = int(np.searchsorted(tt, (t0 + timedelta(days=horizon_days)).timestamp(), side="left"))
        for e in events_m28[a:b]:
            ci, mi = grid.cell_index(e), grid.mag_index(e.magnitude)
            if ci is not None and mi is not None:
                out[w, ci, mi] += 1.0
    return out


def _score_forecast(rates: np.ndarray, obs: np.ndarray, base: np.ndarray) -> dict[str, Any]:
    N = max(float(obs.sum()), 1.0)
    ll_w = _pois_ll(obs, rates).sum(axis=(1, 2))
    llb_w = _pois_ll(obs, base[None]).sum(axis=(1, 2))
    n_w = obs.sum(axis=(1, 2))
    return {
        "ll_w": ll_w,
        "llb_w": llb_w,
        "n_w": n_w,
        "ig_per_event": float((ll_w.sum() - llb_w.sum()) / N),
        "n_events": float(obs.sum()),
        "mean_pred": float(rates.sum(axis=(1, 2)).mean()),
        "mean_obs": float(n_w.mean()),
    }


def _interval_compare(X: np.ndarray, Y: np.ndarray, N: np.ndarray, mode: str, proper_score: str) -> dict[str, Any]:
    if proper_score != "event_pooled_poisson_ig":
        raise ValueError(f"Unsupported or excluded proper_score={proper_score!r}")
    X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
    Y2 = np.broadcast_to(np.asarray(Y, dtype=np.float64), X2.shape)
    nw = np.asarray(N, dtype=np.float64)
    n_win = len(nw)
    point = float(((X2 - Y2).sum(axis=1) / max(float(nw.sum()), 1.0)).mean())
    if mode == "window_seed_block_bootstrap":
        rng = np.random.default_rng(20261218)
        L = 4
        reps = 10000
        nb = int(math.ceil(n_win / L))
        starts = np.arange(max(n_win - L + 1, 1))
        d_mat = X2 - Y2
        bs = np.empty(reps, dtype=np.float64)
        for i in range(reps):
            st = rng.choice(starts, nb)
            idx = (st[:, None] + np.arange(L)[None]).ravel()[:n_win]
            ss = rng.integers(0, X2.shape[0], X2.shape[0])
            bs[i] = (d_mat[ss][:, idx].sum(axis=1) / max(float(nw[idx].sum()), 1.0)).mean()
        lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    elif mode == "window_only_block_bootstrap":
        rng = np.random.default_rng(2026)
        L = 6
        reps = 2000
        nb = int(math.ceil(n_win / L))
        starts = rng.integers(0, max(n_win - L + 1, 1), size=(reps, nb))
        idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(reps, -1)[:, :n_win]
        diff_mean = (X2 - Y2).mean(axis=0)
        bs = diff_mean[idx].sum(axis=1) / np.maximum(nw[idx].sum(axis=1), 1.0)
        lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    else:
        raise ValueError(f"Unsupported or excluded uncertainty_interval={mode!r}")
    verdict = "BETTER" if lo > 0.0 else ("WORSE" if hi < 0.0 else "not resolved")
    return {"mean": point, "ci95": [lo, hi], "verdict": verdict}


def _build_etas(grid: RegionGrid, cascade_mode: str, bg_spread: str, parent_cutoff: str) -> tuple[ETASLiteBaseline, float]:
    if cascade_mode == "complete":
        in_cas, dec_bg = True, True
    elif cascade_mode == "cascade_only":
        in_cas, dec_bg = True, False
    elif cascade_mode == "legacy_first_gen":
        in_cas, dec_bg = False, False
    else:
        raise ValueError(f"Unknown etas_cascade_mode={cascade_mode!r}")

    if parent_cutoff == "m28_target_matched":
        m_d = 2.8
    elif parent_cutoff == "m20_subthreshold_matched":
        m_d = 2.0
    else:
        raise ValueError(f"Unknown etas_parent_cutoff={parent_cutoff!r}")

    return (
        ETASLiteBaseline(
            grid,
            in_window_cascade=in_cas,
            decluster_background=dec_bg,
            m_d=m_d,
            bg_cascade_spread=bg_spread,
        ),
        m_d,
    )


def _load_gate_b_perwindow(path: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    out: dict[str, dict[str, list[dict[str, Any]]]] = {"H1": {}, "H7": {}}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        tag = str(row["tag"])
        h_tag = "H1" if tag.startswith("H1_") else "H7"
        arm = tag[3:]
        out[h_tag].setdefault(arm, []).append(row["res"])
    for h_tag in out:
        for arm in out[h_tag]:
            out[h_tag][arm] = sorted(out[h_tag][arm], key=lambda r: r["seed"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ca-catalog", required=True)
    ap.add_argument("--ca-blind", required=True)
    ap.add_argument("--italy-blind", required=True)
    ap.add_argument("--gate-b-summary", required=True)
    ap.add_argument("--gate-b-perwindow", required=True)
    ap.add_argument("--gate-c-summary", required=True)
    ap.add_argument("--etas-cascade-mode", required=True)
    ap.add_argument("--bg-cascade-spread", required=True)
    ap.add_argument("--parent-cutoff", required=True)
    ap.add_argument("--uncertainty-interval", required=True)
    ap.add_argument("--proper-score", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    gate_b_sum = json.loads(Path(args.gate_b_summary).read_text(encoding="utf-8"))
    gate_b_pw = _load_gate_b_perwindow(Path(args.gate_b_perwindow))
    gate_c_sum = json.loads(Path(args.gate_c_summary).read_text(encoding="utf-8"))

    m_d = 2.8 if args.parent_cutoff == "m28_target_matched" else 2.0
    ev_ca_pre2024 = _load_csv_events(Path(args.ca_catalog), min_mag=m_d, box=CA_BOX)
    ev_ca_pre2019 = [e for e in ev_ca_pre2024 if e.time < datetime(2019, 1, 1, tzinfo=timezone.utc)]

    ev_hist_ca = [e for e in ev_ca_pre2024 if e.time < datetime(2021, 1, 1, tzinfo=timezone.utc)]
    ev_new_ca = _load_csv_events(Path(args.ca_blind), min_mag=m_d, box=CA_BOX)
    ev_ca_prospective = sorted(ev_hist_ca + ev_new_ca, key=lambda e: e.time)
    ev_italy = _load_csv_events(Path(args.italy_blind), min_mag=m_d, box=ITALY_BOX)

    suites = [
        (
            "gate_b_ca_2016_2018",
            ev_ca_pre2019,
            CA_BOX,
            datetime(1984, 1, 1, tzinfo=timezone.utc),
            datetime(2015, 11, 20, tzinfo=timezone.utc),
            datetime(2016, 1, 1, tzinfo=timezone.utc),
            datetime(2018, 11, 20, tzinfo=timezone.utc),
        ),
        (
            "prospective_california_2024_2026",
            ev_ca_prospective,
            CA_BOX,
            datetime(1984, 1, 1, tzinfo=timezone.utc),
            datetime(2024, 3, 24, tzinfo=timezone.utc),
            datetime(2024, 4, 1, tzinfo=timezone.utc),
            datetime(2026, 3, 30, tzinfo=timezone.utc),
        ),
        (
            "csep_italy_ingv_2018_2025",
            ev_italy,
            ITALY_BOX,
            datetime(2005, 1, 1, tzinfo=timezone.utc),
            datetime(2017, 12, 20, tzinfo=timezone.utc),
            datetime(2018, 1, 1, tzinfo=timezone.utc),
            datetime(2025, 12, 20, tzinfo=timezone.utc),
        ),
    ]

    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""

    report: dict[str, Any] = {
        "decisions": {
            "etas_cascade_mode": args.etas_cascade_mode,
            "etas_background_cascade_spread": args.bg_cascade_spread,
            "etas_parent_cutoff": args.parent_cutoff,
            "uncertainty_interval": args.uncertainty_interval,
            "primary_proper_score": args.proper_score,
        },
        "provenance": {
            "git_commit": commit,
            "ca_catalog_sha1": _sha1_short(Path(args.ca_catalog)),
            "ca_blind_sha1": _sha1_short(Path(args.ca_blind)),
            "italy_blind_sha1": _sha1_short(Path(args.italy_blind)),
        },
        "suites": {},
    }

    is_exact_legacy = (
        args.etas_cascade_mode == "legacy_first_gen"
        and args.parent_cutoff == "m28_target_matched"
        and args.bg_cascade_spread == "in_cell_local"
    )

    for s_name, ev_fit, box, tr0, tr1, te0, te1 in suites:
        grid = RegionGrid(**box, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
        tr_dates = _rolling_dates(tr0, tr1, 14.0)
        te0_anchor = _rolling_dates(te0, te1, 3.5)[0]

        et, _ = _build_etas(grid, args.etas_cascade_mode, args.bg_cascade_spread, args.parent_cutoff)
        fit_info = et.fit(ev_fit, tr_dates[0], te0_anchor)
        fit_clean = {k: v for k, v in fit_info.items() if not hasattr(v, "__len__")}
        fit_valid = bool(fit_info.get("converged", True)) and float(fit_info["branching_ratio"]) < 1.0

        ev_m28 = [e for e in ev_fit if e.magnitude >= 2.8] if m_d < 2.8 else ev_fit
        ev_tr_m28 = [e for e in ev_m28 if tr_dates[0] <= e.time < te0_anchor]
        ts_fit = [e.time for e in ev_fit]

        suite_out: dict[str, Any] = {"etas_fit": fit_clean, "horizons": {}}
        for h_tag, h_days, te_stride in (("H1", 1.0, 3.5), ("H7", 7.0, 7.0)):
            te_dates = _rolling_dates(te0, te1, te_stride)
            obs = _obs_grid_counts(ev_m28, grid, te_dates, h_days)
            base = HistoricalRateBaseline(grid, 0.1).fit_predict(ev_tr_m28, h_days, issue_time=te_dates[0], history_start=tr_dates[0])

            if s_name == "gate_b_ca_2016_2018":
                stored = gate_b_sum["horizons"][h_tag]["full_m20_2stage_frozen_ssl_marginal_csep_jepa"]
            else:
                stored = gate_c_sum["blind_first_look_results"][s_name][h_tag]

            if not fit_valid and args.etas_cascade_mode != "legacy_first_gen":
                suite_out["horizons"][h_tag] = {
                    "status": "no_verdict",
                    "reason": f"converged={fit_info.get('converged')}, branching_ratio={fit_info['branching_ratio']:.4f}",
                }
                continue

            rates = np.stack([et.fit_predict(ev_fit[: bisect_left(ts_fit, t)], h_days, issue_time=t) for t in te_dates])
            sc = _score_forecast(rates, obs, base)

            harness_chk: dict[str, Any] = {
                "n_events_equal": abs(sc["n_events"] - float(stored["n_events"])) < 1e-6,
            }
            if is_exact_legacy:
                harness_chk["legacy_ig_abs_diff"] = abs(sc["ig_per_event"] - float(stored["d_etas_ig"]))
                harness_chk["passed"] = bool(harness_chk["n_events_equal"] and harness_chk["legacy_ig_abs_diff"] < 1e-6)
            else:
                harness_chk["passed"] = bool(harness_chk["n_events_equal"])

            if not harness_chk["passed"]:
                raise RuntimeError(f"{s_name} {h_tag} harness check failed: {harness_chk}")

            a_ig = float(stored["a_ig_mean"])
            c_ig = float(stored["c_ig_mean"])
            d_ig_univ = float(sc["ig_per_event"])
            a_minus_d = a_ig - d_ig_univ
            c_minus_d = c_ig - d_ig_univ
            a_minus_c = float(stored["a_minus_c_mean"])
            share_univ = float(a_minus_c / a_minus_d) if a_minus_d > 1e-6 else None

            h_payload: dict[str, Any] = {
                "harness_check": harness_chk,
                "n_events": sc["n_events"],
                "n_windows": len(te_dates),
                "stored_a_ig_mean": a_ig,
                "stored_c_ig_mean": c_ig,
                "stored_legacy_d_etas_ig": float(stored["d_etas_ig"]),
                "etas_universe_ig": d_ig_univ,
                "etas_universe_mean_pred": sc["mean_pred"],
                "stored_mean_pred_a": float(stored["mean_pred_a"]),
                "mean_obs": sc["mean_obs"],
                "a_minus_c_mean": a_minus_c,
                "a_minus_c_stored_block_ci95": stored["a_minus_c_block_ci95"],
                "a_minus_etas_universe_mean": a_minus_d,
                "c_minus_etas_universe_mean": c_minus_d,
                "etas_gain_over_legacy": d_ig_univ - float(stored["d_etas_ig"]),
                "latent_gain_share_over_etas_universe": share_univ,
            }

            if s_name == "gate_b_ca_2016_2018":
                rows_gb = gate_b_pw[h_tag]["ssl_marginal"]
                A_sw = np.asarray([r["a"]["ll_w"] for r in rows_gb], dtype=np.float64)
                C_sw = np.asarray([r["c"]["ll_w"] for r in rows_gb], dtype=np.float64)
                D_w = sc["ll_w"]
                N_w = sc["n_w"]
                h_payload["a_minus_c_interval"] = _interval_compare(A_sw, C_sw, N_w, args.uncertainty_interval, args.proper_score)
                h_payload["a_minus_etas_interval"] = _interval_compare(A_sw, D_w, N_w, args.uncertainty_interval, args.proper_score)
                h_payload["c_minus_etas_interval"] = _interval_compare(C_sw, D_w, N_w, args.uncertainty_interval, args.proper_score)

            suite_out["horizons"][h_tag] = h_payload
        report["suites"][s_name] = suite_out

    report["runtime_s"] = round(time.time() - t0_wall, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
