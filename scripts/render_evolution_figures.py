"""Render publication-grade figures (fig15, fig16 & fig17) for Finite-Fault Audit, Pareto Evolution & Rollout MPC."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_evolution_figures(out_dir: Path = Path("results/agentic_psha")) -> list[Path]:
    summary_path = out_dir / "evolution_benchmark_summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "figure.dpi": 165,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    saved: list[Path] = []
    ref_cvar = float(
        data.get(
            "reference_cvar_099_ridgecrest_jul5_finite_fault",
            data.get("reference_cvar_099_ridgecrest_jul5", 0.70),
        )
    )
    l4 = data["l4_california_oos"]
    evo_tr = data["l4_evolution_trace"]

    # =========================================================================
    # FIGURE 15: L4 3-Role Pareto Evolutionary Agent (California Finite-Fault)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))

    methods = ["flat_amis_mfis", "hjepa_4level_mfis_baseline", "hjepa_4level_mfis_evolved"]
    labels = ["Flat AMIS\n(FF MFIS)", "H-JEPA 4-Level\n(FF Baseline)", "H-JEPA 4-Level\n(Pareto Evolved)"]
    colors = ["#e67e22", "#2980b9", "#27ae60"]

    ax = axes[0]
    means = [l4[m]["mean_cvar"] for m in methods]
    rmses = [l4[m]["rmse_cvar"] for m in methods]
    bars = ax.bar(labels, means, yerr=rmses, capsize=5, color=colors, alpha=0.88, width=0.56)
    ax.axhline(ref_cvar, color="#111111", linestyle="--", linewidth=1.5, label=f"Ref FF CVaR$_{{0.99}}$ = {ref_cvar:.4f}")
    for bar, m_key in zip(bars, methods):
        rm = l4[m_key]["rmse_cvar"]
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            0.05,
            f"RMSE={rm:.3f}",
            ha="center",
            va="bottom",
            color="white",
            fontweight="bold",
            fontsize=8.3,
        )
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Estimated CVaR$_{0.99}$ ($\\pm$ RMSE)")
    ax.set_title("(a) 10-Seed OOS Tail Accuracy (Zero RMSE Inflation)")
    ax.legend(loc="upper left", fontsize=8.3)

    ax = axes[1]
    wmse = [l4[m]["work_mse"] for m in methods]
    costs = [l4[m]["mean_cost"] for m in methods]
    vrfs = [l4[m]["vrf_vs_flat_amis_mfis"] for m in methods]
    bars_w = ax.bar(labels, wmse, color=colors, alpha=0.88, width=0.56)
    for bar, wm, c_val, vrf_val in zip(bars_w, wmse, costs, vrfs):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            wm + max(wmse) * 0.025,
            f"{wm:.1f} ({c_val:.0f}u)\n{vrf_val:.2f}× VRF",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_ylim(0.0, max(wmse) * 1.28)
    ax.set_ylabel("Work $\\times$ MSE (lower is better)")
    ax.set_title("(b) Pareto Dominance in Work-Normalized Variance")

    ax = axes[2]
    x = np.arange(len(methods))
    w = 0.34
    k_vals = [l4[m]["max_psis_k_hat"] for m in methods]
    ess_vals = [l4[m]["min_ess_ratio"] for m in methods]
    b1 = ax.bar(x - w / 2, k_vals, width=w, color="#8e44ad", alpha=0.85, label="Max PSIS $\\hat{k}$ ($\\leq 0.50$)")
    b2 = ax.bar(x + w / 2, ess_vals, width=w, color="#16a085", alpha=0.85, label="Min ESS/N ($\\geq 0.15$)")
    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.3, label="PSIS $\\hat{k}=0.50$ Gate")
    ax.axhline(0.15, color="#16a085", linestyle=":", linewidth=1.3, label="ESS/N$=0.15$ Gate")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", fontsize=8)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 0.62)
    ax.set_ylabel("Diagnostic Ratio / Tail Index")
    ax.set_title(f"(c) Invariant-I5 Tail Gates ({evo_tr['promoted_source']})")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    p15 = fig_dir / "fig15_L4_gated_evolution_california.png"
    fig.savefig(p15, bbox_inches="tight")
    plt.close(fig)
    saved.append(p15)

    # =========================================================================
    # FIGURE 16: L5 Lead-Time Foresight Rollout & Rollout-Enabled 10-Site DDMAC
    # =========================================================================
    l5 = data["l5_california_lifecycle"]
    ddmac = data["ddmac_california_10site"]

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.6))
    pol_keys = [
        "two_timescale_rollout_mpc",
        "two_timescale_myopic_mpc",
        "single_timescale_meso_only",
        "risk_neutral_mpc",
        "static_calendar",
    ]
    pol_labels = [
        "2-Scale\nRollout (H=4)",
        "2-Scale\nMyopic (H=1)",
        "1-Scale\nMeso Only",
        "Risk-Neutral\nMPC",
        "Static\nCalendar",
    ]

    ax = axes[0]
    xp = np.arange(len(pol_keys))
    wp = 0.36
    m_cost = [l5[k]["mean_lifecycle_cost"] for k in pol_keys]
    c95_cost = [l5[k]["cvar95_lifecycle_cost"] for k in pol_keys]
    ax.bar(xp - wp / 2, m_cost, width=wp, color="#2c3e50", label="Mean Lifecycle Cost")
    ax.bar(xp + wp / 2, c95_cost, width=wp, color="#d35400", label="CVaR$_{0.95}$ Lifecycle Cost")
    ax.set_xticks(xp)
    ax.set_xticklabels(pol_labels, fontsize=8.3)
    ax.set_ylabel("Normalized 12-Step Cost")
    ax.set_title("(a) Lead-Time Lifecycle Cost & Tail Risk (50 Ep.)")
    ax.legend(loc="upper left", fontsize=8.2)

    ax = axes[1]
    viols = [100.0 * l5[k]["safety_violation_rate"] for k in pol_keys]
    v_cols = ["#27ae60", "#e67e22", "#3498db", "#c0392b", "#7f8c8d"]
    vb = ax.bar(pol_labels, viols, color=v_cols, width=0.56)
    for b, v in zip(vb, viols):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=8.5)
    ax.set_ylim(0.0, max(42.0, max(viols) * 1.18))
    ax.set_ylabel("CVaR$_{0.99}$ Safety Violation Rate (%)")
    ax.set_title("(b) Foresight Separation Under 1-Step Retrofit Lead")
    ax.tick_params(axis="x", labelsize=8.3)

    ax = axes[2]
    allocs = ddmac["allocations"]
    top_allocs = sorted(allocs, key=lambda d: d["noop_cvar"], reverse=True)[:5]
    s_names = [
        a["site"].split("_")[0] + "\n(" + a["action"].replace("inspect_", "").replace("temporary_", "temp_") + ")"
        for a in top_allocs
    ]
    xs = np.arange(len(top_allocs))
    noop_cv = [a["noop_cvar"] for a in top_allocs]
    post_cv = [a["post_action_cvar"] for a in top_allocs]
    ax.bar(xs - wp / 2, noop_cv, width=wp, color="#c0392b", alpha=0.85, label="Pre-Action Noop CVaR$_{0.99}$")
    ax.bar(xs + wp / 2, post_cv, width=wp, color="#27ae60", alpha=0.88, label="Post-Rollout DDMAC CVaR$_{0.99}$")
    ax.axhline(0.12, color="#2c3e50", linestyle="--", linewidth=1.2, label="Site Cap (0.12)")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_names, fontsize=7.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Site Window CVaR$_{0.99}$")
    ax.set_title(f"(c) Rollout 10-Site DDMAC (Spend {ddmac['total_spend']:.3f} $\\leq$ {ddmac['total_budget']:.3f})")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    p16 = fig_dir / "fig16_L5_rollout_and_ddmac_california.png"
    fig.savefig(p16, bbox_inches="tight")
    plt.close(fig)
    saved.append(p16)

    # =========================================================================
    # FIGURE 17: Finite-Fault Distance (R_rup/R_JB) & STAI Completeness Audit
    # =========================================================================
    if "distance_and_nature_critique_audit" in data:
        aud = data["distance_and_nature_critique_audit"]
        fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6))

        # (a) Ridgecrest CVaR_0.99 across 5 Distance Formulations
        ax = axes[0]
        d_tab = aud["ridgecrest_distance_formulations"]
        d_keys = list(d_tab.keys())
        d_lbls = ["R$_{epi}$\n(z=0)", "R$_{hyp}$\n(Point)", "R$_{JB}$\n(Finite)", "R$_{rup}$+Z$_{tor}$\n+R$_x$ (FF)", "Full FF +\nDisc Buffer"]
        w_cv = [d_tab[k]["window_7d_cvar99"] for k in d_keys]
        c_cv = [d_tab[k]["conditional_event_cvar99"] for k in d_keys]
        xd = np.arange(len(d_keys))
        ax.bar(xd - wp / 2, c_cv, width=wp, color="#2980b9", label="Cond. Event CVaR$_{0.99}$")
        ax.bar(xd + wp / 2, w_cv, width=wp, color="#8e44ad", label="7-Day Window CVaR$_{0.99}$")
        ax.set_xticks(xd)
        ax.set_xticklabels(d_lbls, fontsize=8.0)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Tail Loss CVaR$_{0.99}$")
        ax.set_title("(a) Distance Metric Sensitivity (Ridgecrest M7.1)")
        ax.legend(loc="upper left", fontsize=8.0)

        # (b) Station CI.CCC Smoking-Gun Reconciliation & 3-Comp Portfolio Correlation
        ax = axes[1]
        ccc = aud["ci_ccc_ridgecrest_case_study"]
        c_names = [
            f"Point R$_{{hyp}}$\n({ccc['r_hyp_km']:.2f} km)",
            f"Finite R$_{{rup}}$/R$_{{JB}}$\n({ccc['r_rup_km']:.2f} km)",
            "Observed\nCI.CCC",
        ]
        c_vals = [ccc["median_pga_point_rhyp_g"], ccc["median_pga_finite_fault_g"], ccc["observed_pga_g"]]
        b_ccc = ax.bar(c_names, c_vals, color=["#95a5a6", "#27ae60", "#c0392b"], width=0.52)
        for b, v in zip(b_ccc, c_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f} g", ha="center", fontweight="bold", fontsize=8.5)
        ax.set_ylim(0.0, max(c_vals) * 1.22)
        ax.set_ylabel("Peak Ground Acceleration PGA (g)")
        ax.set_title(f"(b) Station CI.CCC M7.1 Audit ({ccc['amplification_ratio']:.1f}× FF Gain)")

        # (c) Helmstetter (2006) Post-Mainshock STAI Completeness M_c(t)
        ax = axes[2]
        stai = aud["stai_completeness_mc_trajectory"]
        s_lbls = ["Jun 25\nQuiet", "Jul 4\n+0.5h M6.4", "Jul 6\n+0.7h M7.1", "Jul 7\n+21h", "Jul 14\n+8d"]
        s_vals = list(stai.values())
        ax.plot(range(len(s_vals)), s_vals, "o-", color="#d35400", linewidth=2.2, markersize=7, label="Helmstetter $M_c(t)$")
        ax.axhline(2.8, color="#2c3e50", linestyle="--", linewidth=1.3, label="Nominal Catalog $M_c = 2.8$")
        for i, v in enumerate(s_vals):
            ax.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=8.3, fontweight="bold")
        ax.set_xticks(range(len(s_lbls)))
        ax.set_xticklabels(s_lbls, fontsize=8.0)
        ax.set_ylim(2.5, max(s_vals) + 0.45)
        ax.set_ylabel("Effective Completeness Magnitude $M_c(t)$")
        sym_gain = aud["symmetric_rate_calibrated_comparison"]["hjepa_minus_etas_nats_per_ev"]
        ax.set_title(f"(c) Ridgecrest STAI $M_c(t)$ & Sym-ETAS ({sym_gain:+.2f} nats/ev)")
        ax.legend(loc="upper right", fontsize=8.0)

        fig.tight_layout()
        p17 = fig_dir / "fig17_distance_metrics_and_stai_audit.png"
        fig.savefig(p17, bbox_inches="tight")
        plt.close(fig)
        saved.append(p17)

    return saved


if __name__ == "__main__":
    paths = render_evolution_figures()
    for p in paths:
        print(f"Saved {p}")
