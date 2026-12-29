"""Independent Rule 5 (§10) Per-Window Bootstrap & Verdict Recomputer for Stage 4 Track A.

Reads raw per-window JSONL logs produced by ``scripts/run_stage4_track_a_benchmark.py``
(``<summary>_per_window.jsonl``) without importing the runner's bootstrap routine,
independently recomputes every pooled point estimate and 10,000-replicate joint across-Y
4-window block (+ outer-catalogue for Step A5) 95% confidence interval, and checks exact
numerical agreement and §7 verdict / Rule 9 naming compliance.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def independent_joint_y_bootstrap(
    unit_names: list[str],
    ll_a: dict[tuple[str, int], np.ndarray],
    ll_b: dict[tuple[str, int], np.ndarray],
    obs_counts: dict[str, np.ndarray],
    y_pool: tuple[int, ...] = (2, 4, 8),
    block_len: int = 4,
    n_rep: int = 10000,
    outer_resample: bool = False,
    rng_seed: int = 20260401,
) -> dict[str, Any]:
    """Standalone NumPy implementation of §6 joint across-Y 4-window block bootstrap."""
    num_pt = 0.0
    den_pt = 0.0
    unit_diffs: list[np.ndarray] = []
    unit_cnts: list[np.ndarray] = []

    for u in unit_names:
        c_w = np.asarray(obs_counts[u], dtype=np.float64).ravel()
        w_n = int(c_w.size)
        s_n = max(
            max(np.asarray(ll_a[(u, y)]).reshape(-1, w_n).shape[0] for y in y_pool),
            max(np.asarray(ll_b[(u, y)]).reshape(-1, w_n).shape[0] for y in y_pool),
        )
        per_y = []
        for y in y_pool:
            a_arr = np.broadcast_to(np.asarray(ll_a[(u, y)], dtype=np.float64).reshape(-1, w_n), (s_n, w_n))
            b_arr = np.broadcast_to(np.asarray(ll_b[(u, y)], dtype=np.float64).reshape(-1, w_n), (s_n, w_n))
            d = a_arr - b_arr
            per_y.append(d)
            num_pt += float(d.mean(axis=0).sum())
            den_pt += float(c_w.sum())
        unit_diffs.append(np.stack(per_y, axis=0))
        unit_cnts.append(c_w)

    pt = num_pt / max(den_pt, 1.0)
    rng = np.random.default_rng(int(rng_seed))
    n_u = len(unit_names)
    n_y = len(y_pool)
    draws = np.empty(int(n_rep), dtype=np.float64)

    for r in range(int(n_rep)):
        u_picks = rng.integers(0, n_u, size=n_u) if outer_resample else range(n_u)
        num_r = 0.0
        den_r = 0.0
        for ui in u_picks:
            du = unit_diffs[int(ui)]
            cu = unit_cnts[int(ui)]
            _, s_u, w_u = du.shape
            if w_u <= block_len:
                w_idx = np.arange(w_u, dtype=np.int64)
            else:
                n_blk = int(math.ceil(w_u / float(block_len)))
                st = rng.integers(0, w_u - block_len + 1, size=n_blk)
                w_idx = (st[:, None] + np.arange(block_len, dtype=np.int64)[None, :]).ravel()[:w_u]
            s_idx = rng.integers(0, s_u, size=s_u) if s_u > 1 else np.zeros(1, dtype=np.int64)
            num_r += float(du[:, s_idx, :][:, :, w_idx].mean(axis=1).sum())
            den_r += float(n_y) * float(cu[w_idx].sum())
        draws[r] = num_r / max(den_r, 1.0)

    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": float(pt), "ci95": [float(lo), float(hi)], "se": float(np.std(draws, ddof=1))}


def load_per_window_jsonl(jsonl_path: Path, horizon: str = "h7") -> tuple[list[str], dict[str, dict[tuple[str, int], np.ndarray]], dict[str, np.ndarray]]:
    units_seen: list[str] = []
    seed_rows: dict[str, dict[tuple[str, int], list[tuple[int, np.ndarray]]]] = defaultdict(lambda: defaultdict(list))
    base_rows: dict[str, dict[tuple[str, int], np.ndarray]] = defaultdict(dict)
    obs_counts: dict[str, np.ndarray] = {}

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("horizon") != horizon:
                continue
            u = str(rec["unit"])
            if u not in units_seen:
                units_seen.append(u)
            y = int(rec["y_years"])
            if rec["arm"] == "obs_counts_and_baselines":
                obs_counts[u] = np.asarray(rec["obs_window_counts"], dtype=np.float64)
                for b_key, col in (
                    ("B1_ml", "B1_ml_window_ll"),
                    ("B1_fixed", "B1_fixed_window_ll"),
                    ("B0_ml", "B0_ml_window_ll"),
                    ("backbone", "backbone_window_ll"),
                ):
                    base_rows[b_key][(u, y)] = np.asarray(rec[col], dtype=np.float64)[None, :]
            else:
                seed_rows[str(rec["arm"])][(u, y)].append(
                    (int(rec["seed"]), np.asarray(rec["window_ll"], dtype=np.float64))
                )

    arms_out: dict[str, dict[tuple[str, int], np.ndarray]] = dict(base_rows)
    for arm_name, by_uy in seed_rows.items():
        arms_out[arm_name] = {}
        for uy, pairs in by_uy.items():
            pairs_sorted = sorted(pairs, key=lambda x: x[0])
            arms_out[arm_name][uy] = np.stack([p[1] for p in pairs_sorted], axis=0)
    return units_seen, arms_out, obs_counts


def _expected_retro_label(ci95: list[float]) -> str:
    if float(ci95[0]) > 0.0:
        return "consistent in California"
    if float(ci95[1]) < 0.0:
        return "worse"
    return "not resolved"


def audit_stage4_outputs(summary_path: Path, jsonl_path: Path, point_tol: float = 1e-10, ci_tol: float = 1e-10) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    units, arms, obs = load_per_window_jsonl(jsonl_path, horizon="h7")
    stage = summary.get("stage")
    checks: list[dict[str, Any]] = []
    verdict_checks: dict[str, bool] = {}

    if stage == "step_a4_ca_1998_2009":
        assert summary.get("governance_label") == "retrospective_validation", "Step A4 must NEVER be labelled blind/confirmed!"
        pairs = [
            ("claim_A1_jepa_vs_a0_sim_ft", "a_jepa_arm_i", "a0_sim_ft"),
            ("claim_A2_vs_B1_ml", "a_jepa_arm_i", "B1_ml"),
            ("claim_A2_vs_B1_fixed", "a_jepa_arm_i", "B1_fixed"),
            ("claim_A3_multi_vs_single", "a_jepa_multi", "a_jepa_single"),
        ]
        for key, a_n, b_n in pairs:
            rec = independent_joint_y_bootstrap(units, arms[a_n], arms[b_n], obs, outer_resample=False)
            stored = summary["primary_7d_pooled_y_2_4_8"][key]
            err_pt = abs(float(rec["point"]) - float(stored["point"]))
            err_ci = float(np.max(np.abs(np.asarray(rec["ci95"], dtype=np.float64) - np.asarray(stored["ci95"], dtype=np.float64))))
            if "retrospective_label" in stored:
                lbl_ok = stored["retrospective_label"] == _expected_retro_label(rec["ci95"])
            else:
                lbl_ok = bool(stored.get("point_ge_zero_for_A3")) == bool(rec["point"] >= 0.0)
            checks.append(
                {
                    "contrast": key,
                    "point_recomputed": rec["point"],
                    "point_stored": stored["point"],
                    "abs_err_point": err_pt,
                    "ci95_recomputed": rec["ci95"],
                    "ci95_stored": stored["ci95"],
                    "max_abs_err_ci95": err_ci,
                    "label_verified": lbl_ok,
                    "passed": bool(err_pt <= point_tol and err_ci <= ci_tol and lbl_ok),
                }
            )
        verdict_checks["retrospective_labels_verified"] = all(c["label_verified"] for c in checks)

    elif stage == "step_a5_external_sim":
        recomp_by_key: dict[str, dict[str, Any]] = {}
        for prefix, json_key, a_n, b_n in [
            ("positive_", "positive_A1_jepa_vs_a0_sim_ft", "a_jepa_arm_i", "a0_sim_ft"),
            ("positive_", "positive_A2_vs_B1_ml", "a_jepa_arm_i", "B1_ml"),
            ("positive_", "positive_A2_vs_B1_fixed", "a_jepa_arm_i", "B1_fixed"),
            ("positive_", "positive_A3_multi_vs_single", "a_jepa_multi", "a_jepa_single"),
            ("negative_etas_", "negative_etas_vs_backbone", "a_jepa_arm_i", "backbone"),
            ("completeness_drift_", "completeness_drift_vs_backbone", "a_jepa_arm_i", "backbone"),
        ]:
            sub_u = [u for u in units if u.startswith(prefix)]
            rec = independent_joint_y_bootstrap(sub_u, arms[a_n], arms[b_n], obs, outer_resample=True)
            recomp_by_key[json_key] = rec
            stored = summary["primary_7d_pooled_y_2_4_8"][json_key]
            err_pt = abs(float(rec["point"]) - float(stored["point"]))
            err_ci = float(np.max(np.abs(np.asarray(rec["ci95"], dtype=np.float64) - np.asarray(stored["ci95"], dtype=np.float64))))
            checks.append(
                {
                    "contrast": json_key,
                    "point_recomputed": rec["point"],
                    "point_stored": stored["point"],
                    "abs_err_point": err_pt,
                    "ci95_recomputed": rec["ci95"],
                    "ci95_stored": stored["ci95"],
                    "max_abs_err_ci95": err_ci,
                    "passed": bool(err_pt <= point_tol and err_ci <= ci_tol),
                }
            )

        # Independently verify §7 verdicts and Rule 9 binding method name
        v_stored = summary["verdicts"]
        neg_ci = recomp_by_key["negative_etas_vs_backbone"]["ci95"]
        drf_ci = recomp_by_key["completeness_drift_vs_backbone"]["ci95"]
        neg_in = bool(neg_ci[0] >= -0.005 and neg_ci[1] <= 0.005)
        drf_in = bool(drf_ci[0] >= -0.005 and drf_ci[1] <= 0.005)
        a1_ok = bool(recomp_by_key["positive_A1_jepa_vs_a0_sim_ft"]["ci95"][0] > 0.0)
        a2_ok = bool(
            recomp_by_key["positive_A2_vs_B1_ml"]["ci95"][0] > 0.0
            and recomp_by_key["positive_A2_vs_B1_fixed"]["ci95"][0] > 0.0
            and neg_in
            and drf_in
        )
        a4_nonneg = bool(v_stored.get("a4_multi_vs_single_point_ge_zero", False))
        a3_ok = bool(recomp_by_key["positive_A3_multi_vs_single"]["ci95"][0] > 0.0 and a4_nonneg)
        if a1_ok and a3_ok:
            exp_name = "ETAS-nested H-JEPA"
        elif a1_ok and not a3_ok:
            exp_name = "ETAS-JEPA"
        elif a2_ok and not a1_ok:
            exp_name = "ETAS-nested neural readout (self-supervision gave no measurable benefit)"
        else:
            exp_name = "negative result"

        verdict_checks = {
            "negative_whole_ci_inside_pm_0p005_match": bool(
                summary["primary_7d_pooled_y_2_4_8"]["negative_etas_vs_backbone"]["whole_ci_inside_pm_0p005"] == neg_in
            ),
            "drift_whole_ci_inside_pm_0p005_match": bool(
                summary["primary_7d_pooled_y_2_4_8"]["completeness_drift_vs_backbone"]["whole_ci_inside_pm_0p005"] == drf_in
            ),
            "claim_A1_verdict_match": bool(v_stored["claim_A1_confirmed_in_simulation"] == a1_ok),
            "claim_A2_verdict_match": bool(v_stored["claim_A2_confirmed_in_simulation"] == a2_ok),
            "claim_A3_verdict_match": bool(v_stored["claim_A3_confirmed_in_simulation"] == a3_ok),
            "binding_rule9_name_match": bool(v_stored["binding_rule9_method_name"] == exp_name),
        }
    else:
        raise ValueError(f"Unsupported stage for per-window recomputation: {stage!r}")

    all_ok = all(c["passed"] for c in checks) and all(verdict_checks.values())
    return {
        "stage": stage,
        "all_point_estimates_verified": all_ok,
        "all_ci95_and_verdicts_verified": all_ok,
        "verdict_checks": verdict_checks,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Independent Rule 5 Stage 4 Track A Recomputer")
    p.add_argument("--summary", required=True, type=str)
    p.add_argument("--per-window-jsonl", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args(argv)

    s_path = Path(args.summary)
    j_path = Path(args.per_window_jsonl) if args.per_window_jsonl else s_path.with_name(f"{s_path.stem}_per_window.jsonl")
    report = audit_stage4_outputs(s_path, j_path)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_point_estimates_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
