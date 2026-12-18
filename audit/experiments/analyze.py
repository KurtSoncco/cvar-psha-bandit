"""Recompute every pre-registered verdict of the JEPA exploration from the committed results.

Usage (from the repo root): python audit/experiments/analyze.py
Decision rules are those written in audit/EXPLORATION.md before each run:
"better" if the 95% interval of the difference lies above 0, "worse" if below 0, otherwise "not resolved".
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parent / "results"


def load(name):
    return [json.loads(line) for line in open(RES / name, encoding="utf-8") if line.strip()]


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def paired(a, c, label):
    d = a - c
    t = stats.t.ppf(0.975, len(d) - 1)
    m, lo, hi = d.mean(), d.mean() - t * se(d), d.mean() + t * se(d)
    verdict = "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "not resolved")
    print(f"  {label}: {m:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}], ahead in {int((d > 0).sum())}/{len(d)} -> {verdict}")


def block_boot(X, Y, N, rng, L=4, reps=10000):
    """(sum_w X - sum_w Y) / sum_w N averaged over seeds, with a 95% percentile interval from a block
    bootstrap over test windows (blocks of L consecutive windows) that also resamples seeds.
    Unlike the t-interval over seeds, it includes the sampling uncertainty of the test catalogue.
    X: (seeds, windows); Y: (seeds, windows) or (windows,)."""
    Y = np.broadcast_to(Y, X.shape)
    n_win = len(N); nb = int(np.ceil(n_win / L)); starts = np.arange(n_win - L + 1); bs = []
    for _ in range(reps):
        st = rng.choice(starts, nb); idx = (st[:, None] + np.arange(L)[None]).ravel()[:n_win]
        ss = rng.integers(0, X.shape[0], X.shape[0])
        bs.append(((X[ss][:, idx] - Y[ss][:, idx]).sum(1) / N[idx].sum()).mean())
    point = ((X - Y).sum(1) / N.sum()).mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return point, lo, hi, ("BETTER" if lo > 0 else ("WORSE" if hi < 0 else "not resolved"))


def lam_of(r):
    w = r["weights"]
    return w["lam"] if w["form"] == "lambda" else w["w"] / (1 + w["w"])


print("E1  validation IG (fit 2006-2015, score 2016-2018), mean over seeds:")
val = {}
for r in load("validation_lambda.jsonl"):
    if r["weights"]["form"] == "lambda":
        val.setdefault(r["weights"]["lam"], []).append(r["a"]["ig_per_event"])
for lam in sorted(val):
    print(f"  lambda {lam:<5}: {np.mean(val[lam]):.3f} ({len(val[lam])} seeds)")

print("E2b tuned JEPA (lambda 0.95) vs its ETAS kernel, 7 days, 2019-2024:")
R = sorted(load("e2b_test_lambda095.jsonl"), key=lambda r: r["seed"])
paired(np.array([r["a"]["ig_per_event"] for r in R]), np.array([r["c"]["ig_per_event"] for r in R]), "JEPA - kernel")

for name, label in (("c1_real_repo_weight.jsonl", "C1  current JEPA (repo weight 0.20), fresh seeds 8-15"),
                    ("c2_synthetic_positive.jsonl", "C2  synthetic, hidden regime present (positive control)"),
                    ("c2_synthetic_negative.jsonl", "C2  synthetic, no hidden regime (negative control)")):
    print(label + ":")
    rows = load(name)
    for H in sorted({r["H"] for r in rows if "a" in r}):
        R = sorted([r for r in rows if r.get("H") == H and "a" in r], key=lambda r: r["seed"])
        paired(np.array([r["a"]["ig_per_event"] for r in R]), np.array([r["c"]["ig_per_event"] for r in R]), f"{H:g} d, JEPA - kernel")
        d = [r["d"]["ig_per_event"] for r in rows if r.get("H") == H and "d" in r]
        if d:
            print(f"    fitted ETASLite IG {d[0]:.3f} vs JEPA mean {np.mean([r['a']['ig_per_event'] for r in R]):.3f}")

print("C3  tuned JEPA (lambda 0.95): vs kernel (paired seeds) and vs fitted ETASLite (block bootstrap):")
rows = load("c3_tuned_perwindow.jsonl")
rng = np.random.default_rng(20261216)
for H in (7.0, 1.0):
    R = sorted([r for r in rows if r.get("H") == H and "a" in r], key=lambda r: r["seed"])
    et = [r for r in rows if r.get("H") == H and "d" in r][0]["d"]
    A = np.array([r["a"]["ll_w"] for r in R]); D = np.array(et["ll_w"]); N = np.array(et["n_w"]); n_win = len(N)
    paired(np.array([r["a"]["ig_per_event"] for r in R]), np.array([r["c"]["ig_per_event"] for r in R]), f"{H:g} d, JEPA - kernel")
    point = ((A - D[None]).sum(1) / N.sum()).mean()
    L = 4; nb = int(np.ceil(n_win / L)); starts = np.arange(n_win - L + 1); bs = []
    for _ in range(10000):   # blocks of 4 consecutive windows (about 8 weeks), seeds resampled too
        st = rng.choice(starts, nb); idx = (st[:, None] + np.arange(L)[None]).ravel()[:n_win]
        ss = rng.integers(0, len(R), len(R))
        bs.append(((A[ss][:, idx] - D[idx][None]).sum(1) / N[idx].sum()).mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    verdict = "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "not resolved")
    print(f"  {H:g} d, JEPA - ETASLite: {point:+.3f}, block-bootstrap 95% [{lo:+.3f}, {hi:+.3f}] -> {verdict}")

# ---- Post-Diagnosis Decomposed Hawkes-Volterra + VIB Innovation-JEPA Pre-Registered Suite ----
if (RES / "c2_synthetic_positive_decomposed.jsonl").exists():
    print("\n=== POST-DIAGNOSIS DECOMPOSED HAWKES-VOLTERRA + VIB INNOVATION-JEPA ===")
    for name, label in (
        ("c2_synthetic_positive_decomposed.jsonl", "Look #1 Gate A C2+ synthetic, hidden regime ON (VIB z_reg + step-invariant EMA)"),
        ("c2_synthetic_negative_decomposed.jsonl", "Look #1 Gate A C2- synthetic, hidden regime OFF (overfitting tax check)"),
        ("c2_tectonic_floor_positive.jsonl", "Look #2 Gate A C2+ synthetic, Additive Tectonic Floor + Swarm Superposition"),
        ("c2_tectonic_floor_negative.jsonl", "Look #2 Gate A C2- synthetic, Additive Tectonic Floor (exact zero tax check)"),
    ):
        if not (RES / name).exists():
            continue
        print(label + ":")
        rows_d = load(name)
        R = sorted([r for r in rows_d if "a" in r], key=lambda r: r["seed"])
        paired(np.array([r["a"]["ig_per_event"] for r in R]), np.array([r["c"]["ig_per_event"] for r in R]), "7 d, JEPA - kernel")
        d = [r["d"]["ig_per_event"] for r in rows_d if "d" in r]
        if d:
            print(f"    fitted ETASLite IG {d[0]:.4f} vs JEPA mean {np.mean([r['a']['ig_per_event'] for r in R]):.4f}")

for fname, title in (
    ("h9_decomposed_1984_s7_lam085_2019_2024.jsonl", "Look #1 Gate C Primary Locked Winner (1984-2018 ComCat, s=7d, lam=0.85, Two-Sided Softmax) on 2019-2024"),
    ("h9_decomposed_locked_2019_2024.jsonl", "Look #1 Gate C 2006-Split Tuned Ablation (2006-2018, s=14d, lam=0.85) on 2019-2024"),
    ("h9_decomposed_repo2006_w020_2019_2024.jsonl", "Look #1 Gate C 2006-Split Repo-Weight Ablation (2006-2018, s=14d, w=0.20) on 2019-2024"),
    ("h9_tectonic_floor_1984_s7_2019_2024.jsonl", "Look #2 Gate C Single Locked Winner (1984-2018 ComCat, s=7d, lam=0.85, Additive Tectonic Floor) on 2019-2024"),
):
    if not (RES / fname).exists():
        continue
    print("\n" + title + ":")
    rows_c = load(fname)
    rng_c = np.random.default_rng(20261216)
    for H in (1.0, 7.0):
        R = sorted([r for r in rows_c if r.get("H") == H and "a" in r], key=lambda r: r["seed"])
        et = [r for r in rows_c if r.get("H") == H and "d" in r][0]["d"]
        A = np.array([r["a"]["ll_w"] for r in R]); D = np.array(et["ll_w"]); N = np.array(et["n_w"]); n_win = len(N)
        paired(np.array([r["a"]["ig_per_event"] for r in R]), np.array([r["c"]["ig_per_event"] for r in R]),
               f"{H:g} d, JEPA - kernel (t-interval over seeds only; test windows held fixed)")
        Cw = np.array([r["c"]["ll_w"] for r in R])
        pk, lk, hk, vk = block_boot(A, Cw, N, np.random.default_rng(20261218))
        print(f"  {H:g} d, JEPA - kernel, block-bootstrap over windows and seeds (review 2026-12-18): "
              f"{pk:+.4f}, 95% [{lk:+.4f}, {hk:+.4f}] -> {vk}")
        point = ((A - D[None]).sum(1) / N.sum()).mean()
        L = 4; nb = int(np.ceil(n_win / L)); starts = np.arange(n_win - L + 1); bs = []
        for _ in range(10000):
            st = rng_c.choice(starts, nb); idx = (st[:, None] + np.arange(L)[None]).ravel()[:n_win]
            ss = rng_c.integers(0, len(R), len(R))
            bs.append(((A[ss][:, idx] - D[idx][None]).sum(1) / N[idx].sum()).mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        verdict = "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "not resolved")
        print(f"  {H:g} d, JEPA - ETASLite: {point:+.4f} (JEPA {np.mean([r['a']['ig_per_event'] for r in R]):.4f} vs ETAS {et['ig_per_event']:.4f}), block-bootstrap 95% [{lo:+.4f}, {hi:+.4f}] -> {verdict}")
