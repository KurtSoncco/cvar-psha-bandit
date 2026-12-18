"""ASTRA v0.1 Recipe: H9 (2019-2024 California) ETAS Multiverse Re-Test.

Evaluates stored H9 models (Look #1, Look #2, and both 2006-start runs) against
an ETASLiteBaseline configured strictly via ASTRA CLI decision flags (zero
hardcoded decision options). Writes a single JSON output to ``--out``.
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
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from cvar_psha.eq_jepa.baselines import ETASLiteBaseline, HistoricalRateBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid

CA_BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)


def _sha1_short(path: Path, n: int = 12) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _rolling_h9(y0: int, y1: int, stride_days: float) -> list[datetime]:
    t = datetime(y0, 1, 1, tzinfo=timezone.utc)
    end = datetime(y1, 11, 20, tzinfo=timezone.utc)
    out: list[datetime] = []
    while t <= end:
        out.append(t)
        t += timedelta(days=stride_days)
    return out


def _load_events(path: Path, min_mag: float) -> list[EarthquakeEvent]:
    df = pd.read_csv(path)
    df = df[(df["mag"] >= min_mag) & (df["depth"] <= 60.0)].copy()
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    df = df.sort_values("time", kind="mergesort")
    return [
        EarthquakeEvent(t.to_pydatetime(), float(la), float(lo), max(float(dp), 0.0), float(mg), str(eid))
        for t, la, lo, dp, mg, eid in zip(df["time"], df["lat"], df["lon"], df["depth"], df["mag"], df["id"])
    ]


def _pois_ll(n: np.ndarray, mu: np.ndarray) -> np.ndarray:
    mu_c = np.clip(mu, 1e-12, None)
    return n * np.log(mu_c) - mu_c - gammaln(n + 1.0)


def _obs_counts(ev_m28: list[EarthquakeEvent], grid: RegionGrid, windows: list[datetime], h_days: float) -> np.ndarray:
    out = np.zeros((len(windows), grid.n_cells, grid.n_mag), dtype=np.float64)
    tt = np.array([e.time.timestamp() for e in ev_m28], dtype=np.float64)
    for w, t0 in enumerate(windows):
        a = int(np.searchsorted(tt, t0.timestamp(), side="left"))
        b = int(np.searchsorted(tt, (t0 + timedelta(days=h_days)).timestamp(), side="left"))
        for e in ev_m28[a:b]:
            c, m = grid.cell_index(e), grid.mag_index(e.magnitude)
            if c is not None and m is not None:
                out[w, c, m] += 1.0
    return out


def _score_rates(rates: np.ndarray, obs: np.ndarray, base: np.ndarray) -> dict[str, Any]:
    ll_w = _pois_ll(obs, rates).sum(axis=(1, 2))
    llb_w = _pois_ll(obs, base[None]).sum(axis=(1, 2))
    n_w = obs.sum(axis=(1, 2))
    return {
        "ll_w": ll_w.tolist(),
        "llb_w": llb_w.tolist(),
        "n_w": n_w.tolist(),
        "ig_per_event": float((ll_w.sum() - llb_w.sum()) / max(float(n_w.sum()), 1.0)),
        "mean_pred": float(rates.sum(axis=(1, 2)).mean()),
        "mean_obs": float(n_w.mean()),
    }


def _interval_compare(
    X: np.ndarray,
    Y: np.ndarray,
    N: np.ndarray,
    mode: str,
    proper_score: str,
) -> dict[str, Any]:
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

    diff_w = (X2 - Y2).mean(axis=0)
    nz = diff_w[np.abs(diff_w) > 1e-12]
    p_two = float(wilcoxon(nz, alternative="two-sided")[1]) if nz.size >= 8 else 1.0
    verdict = "BETTER" if lo > 0.0 else ("WORSE" if hi < 0.0 else "not resolved")
    return {
        "mean": point,
        "ci95": [lo, hi],
        "verdict": verdict,
        "per_window_wins": int((diff_w > 0.0).sum()),
        "n_windows": int(n_win),
        "per_window_wilcoxon_p_two_sided": p_two,
    }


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

    et = ETASLiteBaseline(
        grid,
        in_window_cascade=in_cas,
        decluster_background=dec_bg,
        m_d=m_d,
        bg_cascade_spread=bg_spread,
    )
    return et, m_d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--look1", required=True)
    ap.add_argument("--look2", required=True)
    ap.add_argument("--locked2006", required=True)
    ap.add_argument("--repo2006", required=True)
    ap.add_argument("--etas-cascade-mode", required=True)
    ap.add_argument("--bg-cascade-spread", required=True)
    ap.add_argument("--parent-cutoff", required=True)
    ap.add_argument("--uncertainty-interval", required=True)
    ap.add_argument("--proper-score", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    et, m_d = _build_etas(grid, args.etas_cascade_mode, args.bg_cascade_spread, args.parent_cutoff)

    cat_path = Path(args.catalog)
    ev_fit = _load_events(cat_path, min_mag=m_d)
    ev_m28 = [e for e in ev_fit if e.magnitude >= 2.8] if m_d < 2.8 else ev_fit
    ts_fit = [e.time for e in ev_fit]

    train0 = datetime(1984, 1, 1, tzinfo=timezone.utc)
    windows = _rolling_h9(2019, 2024, 14.0)
    test0 = windows[0]

    fit_info = et.fit(ev_fit, train0, test0)
    fit_clean = {k: v for k, v in fit_info.items() if not hasattr(v, "__len__")}
    fit_valid = bool(fit_info.get("converged", True)) and float(fit_info["branching_ratio"]) < 1.0

    runs_files = {
        "look1_1984": Path(args.look1),
        "look2_tectonic_floor_1984": Path(args.look2),
        "locked_2006": Path(args.locked2006),
        "repo2006_w020": Path(args.repo2006),
    }
    parsed_runs = {
        k: [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for k, p in runs_files.items()
    }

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
            "catalog_file": cat_path.name,
            "catalog_sha1": _sha1_short(cat_path),
            "train_period": [str(train0), str(test0)],
            "n_windows": len(windows),
        },
        "etas_fit": fit_clean,
        "horizons": {},
    }

    ev_tr_m28 = [e for e in ev_m28 if train0 <= e.time < test0]
    for H in (1.0, 7.0):
        obs = _obs_counts(ev_m28, grid, windows, H)
        base = HistoricalRateBaseline(grid, 0.1).fit_predict(ev_tr_m28, H, issue_time=test0, history_start=train0)

        d_stored = [r for r in parsed_runs["look1_1984"] if r.get("H") == H and "d" in r][0]["d"]
        N = obs.sum(axis=(1, 2))
        llb_w = _pois_ll(obs, base[None]).sum(axis=(1, 2))
        harness_chk: dict[str, Any] = {
            "n_w_equal": bool(np.array_equal(N, np.asarray(d_stored["n_w"], dtype=np.float64))),
            "llb_w_max_abs_diff": float(np.max(np.abs(llb_w - np.asarray(d_stored["llb_w"], dtype=np.float64)))),
        }

        if not fit_valid and args.etas_cascade_mode != "legacy_first_gen":
            report["horizons"][f"H{H:g}"] = {
                "status": "no_verdict",
                "reason": f"converged={fit_info.get('converged')}, branching_ratio={fit_info['branching_ratio']:.4f}",
                "harness_check": harness_chk,
            }
            continue

        rates = np.stack([et.fit_predict(ev_fit[: bisect_left(ts_fit, t)], H, issue_time=t) for t in windows])
        etas_sc = _score_rates(rates, obs, base)

        if (
            args.etas_cascade_mode == "legacy_first_gen"
            and args.parent_cutoff == "m28_target_matched"
            and args.bg_cascade_spread == "in_cell_local"
        ):
            harness_chk["legacy_ll_w_max_abs_diff"] = float(
                np.max(np.abs(np.asarray(etas_sc["ll_w"]) - np.asarray(d_stored["ll_w"])))
            )
            harness_chk["passed"] = bool(
                harness_chk["n_w_equal"]
                and harness_chk["llb_w_max_abs_diff"] < 1e-6
                and harness_chk["legacy_ll_w_max_abs_diff"] < 1e-4
            )
        else:
            harness_chk["passed"] = bool(harness_chk["n_w_equal"] and harness_chk["llb_w_max_abs_diff"] < 1e-6)

        if not harness_chk["passed"]:
            raise RuntimeError(f"H={H:g} H9 harness check failed: {harness_chk}")

        D_w = np.asarray(etas_sc["ll_w"], dtype=np.float64)
        comparisons: dict[str, Any] = {}
        for r_key, rows in parsed_runs.items():
            R = sorted([r for r in rows if r.get("H") == H and "a" in r], key=lambda r: r["seed"])
            A_sw = np.asarray([r["a"]["ll_w"] for r in R], dtype=np.float64)
            C_sw = np.asarray([r["c"]["ll_w"] for r in R], dtype=np.float64)
            # Note: 2006-start runs use a 2006-2018 reference rate llb_w, while ll_w differences (A-C) and (A-D) cancel llb_w identically!
            comparisons[r_key] = {
                "n_seeds": len(R),
                "a_ig_vs_1984_ref": float(((A_sw.mean(axis=0) - llb_w).sum()) / max(float(N.sum()), 1.0)),
                "c_ig_vs_1984_ref": float(((C_sw.mean(axis=0) - llb_w).sum()) / max(float(N.sum()), 1.0)),
                "mean_pred_a": float(np.mean([r["a"]["mean_pred"] for r in R])),
                "mean_pred_c": float(np.mean([r["c"]["mean_pred"] for r in R])),
                "a_minus_c": _interval_compare(A_sw, C_sw, N, args.uncertainty_interval, args.proper_score),
                "a_minus_etas": _interval_compare(A_sw, D_w, N, args.uncertainty_interval, args.proper_score),
                "c_minus_etas": _interval_compare(C_sw, D_w, N, args.uncertainty_interval, args.proper_score),
            }

        report["horizons"][f"H{H:g}"] = {
            "harness_check": harness_chk,
            "stored_legacy_etas_ig": float(d_stored["ig_per_event"]),
            "etas_universe": {
                "ig_per_event": etas_sc["ig_per_event"],
                "mean_pred": etas_sc["mean_pred"],
                "mean_obs": etas_sc["mean_obs"],
                "pred_over_obs": etas_sc["mean_pred"] / max(etas_sc["mean_obs"], 1e-9),
            },
            "comparisons": comparisons,
        }

    report["runtime_s"] = round(time.time() - t0_wall, 2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
