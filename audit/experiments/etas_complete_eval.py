"""Complete ETASLite vs the stored H9 models (review 2026-12-18; pre-registration in audit/H9_REVIEW.md).

Modes (from the repository root, MKL_THREADING_LAYER=SEQUENTIAL):
  python audit/experiments/etas_complete_eval.py synthetic   # positive/negative controls on simulated catalogues
  python audit/experiments/etas_complete_eval.py test        # the single pre-registered look at 2019-2024

ETASLite variants (src/cvar_psha/eq_jepa/baselines.py):
  legacy        in_window_cascade=False, decluster_background=False  (the stored H9 "ETASLite" (d))
  cascade_only  in_window_cascade=True,  decluster_background=False
  complete      in_window_cascade=True,  decluster_background=True   (primary)

Scoring is re-implemented here and must reproduce the stored H9 numbers: the windows' observed counts n_w and
the reference Poisson log-likelihoods llb_w exactly, and the legacy ETASLite per-window log-likelihoods ll_w.
Models (a) and (c) are not retrained: their stored per-window log-likelihoods are compared with the new
baselines on identical windows and cells. Intervals: 95% percentile block bootstrap over test windows (blocks
of 4) that also resamples seeds, 10,000 replicates, rng 20261218 (as in analyze.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cvar_psha.eq_jepa.baselines import ETASLiteBaseline, HistoricalRateBaseline  # noqa: E402
from cvar_psha.eq_jepa.catalog import EarthquakeEvent  # noqa: E402
from cvar_psha.eq_jepa.data import RegionGrid  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.5)
G = RegionGrid(**BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
MODES = {"legacy": (False, False), "cascade_only": (True, False), "complete": (True, True)}
CAT_REAL = ROOT / "experiments/iter3/california_1981_2024_m2_catalog.csv"
LOOK1 = "h9_decomposed_1984_s7_lam085_2019_2024.jsonl"
LOOK2 = "h9_tectonic_floor_1984_s7_2019_2024.jsonl"


def rolling(y0, y1, stride):
    t = datetime(y0, 1, 1, tzinfo=timezone.utc); end = datetime(y1, 11, 20, tzinfo=timezone.utc); out = []
    while t <= end:
        out.append(t); t = t + timedelta(days=stride)
    return out


def load_events(path, min_mag=2.8):
    df = pd.read_csv(path)
    df = df[df.mag >= min_mag].copy()
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    df = df.sort_values("time")
    return [EarthquakeEvent(t.to_pydatetime(), float(a), float(b), max(float(d), 0.0), float(m), str(i))
            for t, a, b, d, m, i in zip(df.time, df.lat, df.lon, df.depth, df.mag, df.id)]


def pois_ll(n, mu):
    mu = np.clip(mu, 1e-12, None)
    return n * np.log(mu) - mu - gammaln(n + 1.0)


def obs_counts(ev, times, H):
    out = np.zeros((len(times), G.n_cells, G.n_mag))
    tt = np.array([e.time.timestamp() for e in ev])
    for w, t in enumerate(times):
        a, b = np.searchsorted(tt, t.timestamp()), np.searchsorted(tt, (t + timedelta(days=H)).timestamp())
        for e in ev[a:b]:
            if e.depth_km > 60.0:
                continue
            c, m = G.cell_index(e), G.mag_index(e.magnitude)
            if c is not None and m is not None:
                out[w, c, m] += 1
    return out


def scores(rates, obs, base):
    ll_w = pois_ll(obs, rates).sum((1, 2)); llb_w = pois_ll(obs, base[None]).sum((1, 2)); n_w = obs.sum((1, 2))
    return dict(ll_w=ll_w.tolist(), llb_w=llb_w.tolist(), n_w=n_w.tolist(),
                ig_per_event=float((ll_w.sum() - llb_w.sum()) / n_w.sum()),
                mean_pred=float(rates.sum((1, 2)).mean()), mean_obs=float(n_w.mean()))


def block_boot(X, Y, N, rng, L=4, reps=10000):
    """Mean over seeds of (sum_w X - sum_w Y) / sum_w N with a 95% block-bootstrap interval (windows and seeds)."""
    X = np.atleast_2d(X); Y = np.broadcast_to(Y, X.shape)
    n_win = len(N); nb = int(np.ceil(n_win / L)); starts = np.arange(n_win - L + 1); bs = []
    for _ in range(reps):
        st = rng.choice(starts, nb); idx = (st[:, None] + np.arange(L)[None]).ravel()[:n_win]
        ss = rng.integers(0, X.shape[0], X.shape[0])
        bs.append(((X[ss][:, idx] - Y[ss][:, idx]).sum(1) / N[idx].sum()).mean())
    point = float(((X - Y).sum(1) / N.sum()).mean())
    lo, hi = (float(v) for v in np.percentile(bs, [2.5, 97.5]))
    return dict(mean=point, ci95=[lo, hi], verdict="BETTER" if lo > 0 else ("WORSE" if hi < 0 else "not resolved"))


def etas_forecasts(ev60, train0, test0, windows, H, mode):
    cas, dec = MODES[mode]
    et = ETASLiteBaseline(G, in_window_cascade=cas, decluster_background=dec)
    info = et.fit(ev60, train0, test0)
    rates = np.stack([et.fit_predict([e for e in ev60 if e.time < t], H, issue_time=t) for t in windows])
    info = {k: v for k, v in info.items() if not hasattr(v, "__len__")}
    info["background_map_mu0"] = [float(x) for x in et.mu0]
    return rates, info


def _sha1(path):
    h = hashlib.sha1(Path(path).read_bytes()); return h.hexdigest()[:12]


# ----------------------------------------------------------------------------------------- synthetic controls
def synthetic(seeds=(11, 12, 13)):
    """Positive control: stationary ETES catalogues (sim_etas.py, regime off, K = 0.10, n ~ 0.45): the complete
    ETASLite must beat the legacy one. Negative control: the same generator with K = 0 (Poisson): fitted n ~ 0
    and no difference between the variants. Train 1996-2018, score the 2019-2024 H9 windows."""
    import sim_etas
    import tempfile
    windows = rolling(2019, 2024, 14.0); train0, test0 = datetime(1996, 1, 1, tzinfo=timezone.utc), windows[0]
    report = {}
    for control, K in (("positive_etas", 0.10), ("negative_poisson", 0.0)):
        sim_etas.K = K
        rows = []
        for seed in seeds:
            ev_raw, _ = sim_etas.simulate(seed, regime_on=False)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "cat.csv"; sim_etas.write(str(p), ev_raw, seed); ev = load_events(p)
            for H in (1.0, 7.0):
                obs = obs_counts(ev, windows, H)
                base = HistoricalRateBaseline(G, 0.1).fit_predict([e for e in ev if train0 <= e.time < test0], H,
                                                                  issue_time=test0, history_start=train0)
                out = {"seed": seed, "H": H}
                for mode in ("legacy", "complete"):
                    r, info = etas_forecasts(ev, train0, test0, windows, H, mode)
                    out[mode] = scores(r, obs, base); out[mode]["fit"] = info
                rows.append(out)
                print(control, seed, H, {m: round(out[m]["ig_per_event"], 4) for m in ("legacy", "complete")},
                      "pred/obs", {m: round(out[m]["mean_pred"] / max(out[m]["mean_obs"], 1e-9), 3) for m in ("legacy", "complete")},
                      "n", round(out["complete"]["fit"]["branching_ratio"], 3), flush=True)
        summ = {}
        for H in (1.0, 7.0):
            R = [r for r in rows if r["H"] == H]
            diff = [((np.array(r["complete"]["ll_w"]) - np.array(r["legacy"]["ll_w"])).sum() / np.sum(r["complete"]["n_w"])) for r in R]
            ratio = [r["complete"]["mean_pred"] / r["complete"]["mean_obs"] for r in R]
            ratio_l = [r["legacy"]["mean_pred"] / r["legacy"]["mean_obs"] for r in R]
            boots = [block_boot(np.array([r["complete"]["ll_w"]]), np.array(r["legacy"]["ll_w"]), np.array(r["complete"]["n_w"]),
                                np.random.default_rng(20261218)) for r in R]
            summ[f"H{H:g}"] = dict(complete_minus_legacy_per_seed=diff, block_bootstrap_per_seed=boots,
                                   pred_over_obs_complete=ratio, pred_over_obs_legacy=ratio_l,
                                   branching_ratio_complete=[r["complete"]["fit"]["branching_ratio"] for r in R])
        report[control] = dict(K=K, summary=summ, rows=rows)
    sim_etas.K = 0.10
    (RES / "etas_complete_synthetic_controls.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for control in report:
        for H, s in report[control]["summary"].items():
            print(control, H, "complete-legacy", [round(x, 4) for x in s["complete_minus_legacy_per_seed"]],
                  [b["verdict"] for b in s["block_bootstrap_per_seed"]],
                  "pred/obs complete", [round(x, 3) for x in s["pred_over_obs_complete"]],
                  "legacy", [round(x, 3) for x in s["pred_over_obs_legacy"]])


# ----------------------------------------------------------------------------------------- the test look
def test():
    t0 = time.time()
    ev = load_events(CAT_REAL); ev60 = [e for e in ev if e.depth_km <= 60]
    train0 = datetime(1984, 1, 1, tzinfo=timezone.utc); windows = rolling(2019, 2024, 14.0); test0 = windows[0]
    look1 = [json.loads(x) for x in open(RES / LOOK1, encoding="utf-8") if x.strip()]
    look2 = [json.loads(x) for x in open(RES / LOOK2, encoding="utf-8") if x.strip()]
    import subprocess
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    report = {"catalogue": CAT_REAL.name, "catalogue_sha1": _sha1(CAT_REAL), "train": [str(train0), str(test0)],
              "n_windows": len(windows), "horizons": {},
              "provenance": {"commit": commit, "script": "audit/experiments/etas_complete_eval.py test",
                             "bootstrap": {"block_len_windows": 4, "reps": 10000, "rng": 20261218, "resample_seeds": True}}}
    for H in (1.0, 7.0):
        obs = obs_counts(ev, windows, H)
        base = HistoricalRateBaseline(G, 0.1).fit_predict([e for e in ev60 if train0 <= e.time < test0], H,
                                                          issue_time=test0, history_start=train0)
        R1 = sorted([r for r in look1 if r.get("H") == H and "a" in r], key=lambda r: r["seed"])
        R2 = sorted([r for r in look2 if r.get("H") == H and "a" in r], key=lambda r: r["seed"])
        d_stored = [r for r in look1 if r.get("H") == H and "d" in r][0]["d"]
        out = {"stored_legacy_d_ig": d_stored["ig_per_event"]}
        valid = {}
        for mode in ("legacy", "cascade_only", "complete"):
            try:  # pre-registered: a supercritical fit (n >= 1) or a non-converged EM gets no verdict
                r, info = etas_forecasts(ev60, train0, test0, windows, H, mode)
            except ValueError as err:
                out[mode] = {"error": str(err)}; valid[mode] = False
                print(f"H={H:g} {mode}: NO VERDICT ({err})", flush=True)
                continue
            out[mode] = scores(r, obs, base); out[mode]["fit"] = info
            valid[mode] = bool(info.get("converged", True))
            print(f"H={H:g} {mode}: IG {out[mode]['ig_per_event']:.4f}, pred/obs {out[mode]['mean_pred']:.2f}/{out[mode]['mean_obs']:.2f}, "
                  f"n={info['branching_ratio']:.3f}, EM converged={info.get('converged')} ({time.time() - t0:.0f}s)", flush=True)
        # harness check: the re-implemented scoring and the legacy ETASLite must reproduce the stored H9 values
        if not valid.get("legacy"):
            raise SystemExit("legacy ETASLite failed: harness check impossible, no verdict")
        N = np.array(out["legacy"]["n_w"])
        chk = dict(n_w_equal=bool(np.array_equal(N, np.array(d_stored["n_w"]))),
                   llb_w_max_abs_diff=float(np.abs(np.array(out["legacy"]["llb_w"]) - np.array(d_stored["llb_w"])).max()),
                   legacy_ll_w_max_abs_diff=float(np.abs(np.array(out["legacy"]["ll_w"]) - np.array(d_stored["ll_w"])).max()),
                   legacy_ig_diff=float(out["legacy"]["ig_per_event"] - d_stored["ig_per_event"]),
                   a_c_n_w_equal=bool(all(np.array_equal(np.array(r[m]["n_w"]), N) for r in R1 + R2 for m in ("a", "c"))))
        chk["passed"] = bool(chk["n_w_equal"] and chk["a_c_n_w_equal"] and chk["llb_w_max_abs_diff"] < 1e-6
                             and chk["legacy_ll_w_max_abs_diff"] < 1e-4)
        out["harness_check"] = chk
        print(f"H={H:g} harness check: {chk}", flush=True)
        comps = {}
        if chk["passed"]:
            A1 = np.array([r["a"]["ll_w"] for r in R1]); C1 = np.array([r["c"]["ll_w"] for r in R1])
            A2 = np.array([r["a"]["ll_w"] for r in R2])
            for dname in ("complete", "cascade_only", "legacy"):
                if not valid.get(dname):
                    comps[f"{dname}_no_verdict"] = out[dname].get("error", "EM did not converge")
                    continue
                D = np.array(out[dname]["ll_w"])
                for xname, X in (("look1_a", A1), ("look1_c", C1), ("look2_a", A2)):
                    comps[f"{xname}_minus_{dname}"] = block_boot(X, D, N, np.random.default_rng(20261218))
            for k, v in comps.items():
                if isinstance(v, str):
                    print(f"  H={H:g} {k}: {v}", flush=True); continue
                tag = "PRIMARY" if k == "look1_a_minus_complete" else "secondary"
                print(f"  H={H:g} [{tag}] {k}: {v['mean']:+.4f} 95% [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] -> {v['verdict']}", flush=True)
            out["look1_mean_pred_a"] = float(np.mean([r["a"]["mean_pred"] for r in R1]))
            out["look1_mean_pred_c"] = float(np.mean([r["c"]["mean_pred"] for r in R1]))
        out["comparisons"] = comps
        report["horizons"][f"H{H:g}"] = out
    (RES / "etas_complete_2019_2024.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"saved {RES / 'etas_complete_2019_2024.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    {"synthetic": synthetic, "test": test}[sys.argv[1]]()
