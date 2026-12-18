"""ASTRA v0.1 Built-Once Cross-Universe Summary Recipe.

Reads pinned per-universe outputs across all 6 declared universes and emits a
single flat comparison CSV table to ``--out`` for inspection and verification.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _fmt_ci(ci: list[float] | None) -> str:
    if not ci or len(ci) != 2:
        return ""
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    for u in ("baseline", "legacy_etaslite", "cascade_only_undeclustered", "cauchy_bg_cascade", "m20_info_matched_etas", "window_only_ci"):
        flag = u.replace("_", "-")
        ap.add_argument(f"--h9-{flag}", required=True)
        ap.add_argument(f"--gbc-{flag}", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    universes = (
        "baseline",
        "legacy_etaslite",
        "cascade_only_undeclustered",
        "cauchy_bg_cascade",
        "m20_info_matched_etas",
        "window_only_ci",
    )

    rows_out: list[dict[str, Any]] = []
    for u in universes:
        h9 = json.loads(Path(getattr(args, f"h9_{u}")).read_text(encoding="utf-8"))
        gbc = json.loads(Path(getattr(args, f"gbc_{u}")).read_text(encoding="utf-8"))
        dec = h9["decisions"]

        for h_key in ("H1", "H7"):
            hr = h9["horizons"][h_key]
            if hr.get("status") == "no_verdict":
                rows_out.append({
                    "universe": u,
                    "suite": "h9_california_2019_2024_look1",
                    "horizon": h_key,
                    "cascade_mode": dec["etas_cascade_mode"],
                    "bg_spread": dec["etas_background_cascade_spread"],
                    "parent_cutoff": dec["etas_parent_cutoff"],
                    "interval_mode": dec["uncertainty_interval"],
                    "a_ig": "",
                    "c_ig": "",
                    "etas_ig": "",
                    "a_minus_c": "",
                    "a_minus_c_ci95": "",
                    "a_minus_etas": "",
                    "a_minus_etas_ci95": "",
                    "verdict_a_vs_etas": f"no_verdict ({hr.get('reason')})",
                    "etas_pred_over_obs": "",
                })
                continue
            comp = hr["comparisons"]["look1_1984"]
            rows_out.append({
                "universe": u,
                "suite": "h9_california_2019_2024_look1",
                "horizon": h_key,
                "cascade_mode": dec["etas_cascade_mode"],
                "bg_spread": dec["etas_background_cascade_spread"],
                "parent_cutoff": dec["etas_parent_cutoff"],
                "interval_mode": dec["uncertainty_interval"],
                "a_ig": f"{comp['a_ig_vs_1984_ref']:.4f}",
                "c_ig": f"{comp['c_ig_vs_1984_ref']:.4f}",
                "etas_ig": f"{hr['etas_universe']['ig_per_event']:.4f}",
                "a_minus_c": f"{comp['a_minus_c']['mean']:+.4f}",
                "a_minus_c_ci95": _fmt_ci(comp["a_minus_c"]["ci95"]),
                "a_minus_etas": f"{comp['a_minus_etas']['mean']:+.4f}",
                "a_minus_etas_ci95": _fmt_ci(comp["a_minus_etas"]["ci95"]),
                "verdict_a_vs_etas": comp["a_minus_etas"]["verdict"],
                "etas_pred_over_obs": f"{hr['etas_universe']['pred_over_obs']:.3f}",
            })

        for s_name in ("gate_b_ca_2016_2018", "prospective_california_2024_2026", "csep_italy_ingv_2018_2025"):
            sr = gbc["suites"][s_name]
            for h_key in ("H1", "H7"):
                hr = sr["horizons"][h_key]
                if hr.get("status") == "no_verdict":
                    rows_out.append({
                        "universe": u,
                        "suite": s_name,
                        "horizon": h_key,
                        "cascade_mode": dec["etas_cascade_mode"],
                        "bg_spread": dec["etas_background_cascade_spread"],
                        "parent_cutoff": dec["etas_parent_cutoff"],
                        "interval_mode": dec["uncertainty_interval"],
                        "a_ig": "",
                        "c_ig": "",
                        "etas_ig": "",
                        "a_minus_c": "",
                        "a_minus_c_ci95": "",
                        "a_minus_etas": "",
                        "a_minus_etas_ci95": "",
                        "verdict_a_vs_etas": f"no_verdict ({hr.get('reason')})",
                        "etas_pred_over_obs": "",
                    })
                    continue
                has_iv = "a_minus_c_interval" in hr
                ac_ci = hr["a_minus_c_interval"]["ci95"] if has_iv else hr["a_minus_c_stored_block_ci95"]
                ad_ci = hr["a_minus_etas_interval"]["ci95"] if "a_minus_etas_interval" in hr else None
                eff_iv_mode = dec["uncertainty_interval"] if has_iv else "stored_6win_window_only_no_ll_w"
                ad_verdict = (
                    hr["a_minus_etas_interval"]["verdict"]
                    if "a_minus_etas_interval" in hr
                    else ("point_only_no_stored_ll_w")
                )
                rows_out.append({
                    "universe": u,
                    "suite": s_name,
                    "horizon": h_key,
                    "cascade_mode": dec["etas_cascade_mode"],
                    "bg_spread": dec["etas_background_cascade_spread"],
                    "parent_cutoff": dec["etas_parent_cutoff"],
                    "interval_mode": eff_iv_mode,
                    "a_ig": f"{hr['stored_a_ig_mean']:.4f}",
                    "c_ig": f"{hr['stored_c_ig_mean']:.4f}",
                    "etas_ig": f"{hr['etas_universe_ig']:.4f}",
                    "a_minus_c": f"{hr['a_minus_c_mean']:+.4f}",
                    "a_minus_c_ci95": _fmt_ci(ac_ci),
                    "a_minus_etas": f"{hr['a_minus_etas_universe_mean']:+.4f}",
                    "a_minus_etas_ci95": _fmt_ci(ad_ci),
                    "verdict_a_vs_etas": ad_verdict,
                    "etas_pred_over_obs": f"{hr['etas_universe_mean_pred'] / max(hr['mean_obs'], 1e-9):.3f}",
                })

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "universe",
        "suite",
        "horizon",
        "cascade_mode",
        "bg_spread",
        "parent_cutoff",
        "interval_mode",
        "a_ig",
        "c_ig",
        "etas_ig",
        "a_minus_c",
        "a_minus_c_ci95",
        "a_minus_etas",
        "a_minus_etas_ci95",
        "verdict_a_vs_etas",
        "etas_pred_over_obs",
    ]
    with out_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)


if __name__ == "__main__":
    main()
