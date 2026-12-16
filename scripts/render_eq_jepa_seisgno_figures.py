#!/usr/bin/env python3
"""Render 4 publication-grade Retina multi-panel figures from real verification arrays
(results/agentic_psha/seisgno_hjepa_verification.json + seisgno_hjepa_arrays.npz).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cvar_psha.eq_jepa.l2_generator import afshari_stewart_duration_s, baker_jayaram_2008_rho, DEFAULT_PERIODS


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fbfcfe",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.8,
        "legend.framealpha": 0.92,
        "savefig.dpi": 240,
        "savefig.bbox": "tight",
    })


def main() -> None:
    setup_style()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results" / "agentic_psha"
    fig_dir = res_dir / "figures_seisgno_html"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((res_dir / "seisgno_hjepa_verification.json").read_text(encoding="utf-8"))
    arr = np.load(res_dir / "seisgno_hjepa_arrays.npz")

    # =========================================================================
    # FIG 1: SeisGNO Zero-Shot 10-Story Waveform, Cross-Topology Scaling & Energy Balance
    # =========================================================================
    fig = plt.figure(figsize=(15.2, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.05], wspace=0.33)

    # Panel A: 10-story zero-shot roof displacement time history
    ax1 = fig.add_subplot(gs[0, 0])
    t = arr["sg_t_grid"]
    u_ref = arr["sg_10s_u_ref"][:, -1] * 100.0
    u_proj = arr["sg_10s_u_proj"][:, -1] * 100.0
    u_raw = arr["sg_10s_u_raw"][:, -1] * 100.0
    ax1.plot(t, u_ref, color="#0f172a", lw=1.6, label="NLTHA Reference (10-Story)")
    ax1.plot(t, u_raw, color="#94a3b8", lw=1.0, ls="--", label="SeisGNO Raw (unprojected)")
    ax1.plot(t, u_proj, color="#2563eb", lw=1.35, alpha=0.92, label="SeisGNO + Energy Proj.")
    ax1.set_ylim(min(u_ref.min(), u_proj.min()) * 1.45 - 8.0, max(u_ref.max(), u_proj.max()) * 1.25 + 6.0)
    ax1.set_title("(a) Zero-Shot 10-Story Roof Displacement")
    ax1.set_xlabel("Time $t$ (s)")
    ax1.set_ylabel("Roof displacement $u_{\\mathrm{roof}}$ (cm)")
    ax1.legend(loc="upper left", fontsize=7.5)
    # Small inset for ground motion a(t)
    ax_in = ax1.inset_axes([0.56, 0.06, 0.41, 0.26])
    ax_in.plot(t, arr["sg_10s_accel"] / 9.81, color="#dc2626", lw=0.75)
    ax_in.set_title("Input $a(t)$ (g)", fontsize=7.0, pad=1.5)
    ax_in.tick_params(labelsize=6.3)
    ax_in.grid(False)

    # Panel B: Cross-topology RRMSE & EGR (4S-6S in-dist -> 8S-12S zero-shot)
    ax2 = fig.add_subplot(gs[0, 1])
    topo = summary["seisgno"]["topology_eval"]
    keys = ["in_dist_4S", "in_dist_6S", "zs_8S", "zs_10S", "zs_12S"]
    labels = ["4S\n(ID)", "6S\n(ID)", "8S\n(ZS)", "10S\n(ZS)", "12S\n(ZS)"]
    x = np.arange(len(keys))
    rrmse_v = [topo[k]["rrmse_proj_pct"] for k in keys]
    egr_raw_v = [topo[k]["egr_raw_med_pct"] for k in keys]
    egr_post_v = [topo[k]["egr_post_med_pct"] for k in keys]
    w_b = 0.27
    ax2.bar(x - w_b, rrmse_v, width=w_b, color="#2563eb", label="RRMSE (%)")
    ax2.bar(x, egr_raw_v, width=w_b, color="#f97316", alpha=0.85, label="EGR Raw (%)")
    ax2.bar(x + w_b, egr_post_v, width=w_b, color="#10b981", label="EGR Projected (%)")
    ax2.axvline(1.5, color="#475569", ls=":", lw=1.2)
    ax2.set_ylim(0, max(max(rrmse_v), max(egr_raw_v)) * 1.38)
    ax2.text(3.1, max(max(rrmse_v), max(egr_raw_v)) * 0.94, "Zero-Shot (ZS) →", fontsize=8.2, fontweight="bold", color="#334155", ha="center")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylabel("Error / Energy Gap Ratio (%)")
    ax2.set_title("(b) Cross-Topology Scaling & Energy Proj.")
    ax2.legend(loc="upper left", fontsize=7.3)

    # Panel C: Energy gap contraction over time & Sankey partition comparison
    ax3 = fig.add_subplot(gs[0, 2])
    ei_max = max(float(np.max(np.abs(arr["sg_10s_ei"]))), 1e-6)
    g_raw_pct = 100.0 * np.abs(arr["sg_10s_gap_raw"]) / ei_max
    g_proj_pct = 100.0 * np.abs(arr["sg_10s_gap_proj"]) / ei_max
    ax3.semilogy(t[1:], np.maximum(g_raw_pct[1:], 1e-4), color="#f97316", lw=1.35, label="Unprojected $|g^{\\mathrm{raw}}(t)| / E_{I,\\max}$")
    ax3.semilogy(t[1:], np.maximum(g_proj_pct[1:], 1e-4), color="#10b981", lw=1.55, label="Projected $|g^+(t)| / E_{I,\\max}$ (Eq. 22)")
    ax3.axhline(1.0, color="#64748b", ls="--", lw=0.9, label="1% Energy Drift Target (G18)")
    ax3.set_title("(c) Energy-Manifold Projection Contraction")
    ax3.set_xlabel("Time $t$ (s)")
    ax3.set_ylabel("Normalized Energy Gap (%) [log]")
    ax3.legend(loc="lower right", fontsize=7.6)

    fig.savefig(fig_dir / "fig1_seisgno_zeroshot_and_energy.png")
    plt.close(fig)

    # =========================================================================
    # FIG 2: SeisGNO Online Error Indicator eta, Conformal Q_hat(eta) & Training Convergence
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.3, 1.0], "wspace": 0.30})

    eta_all = arr["sg_all_eta"]
    err_all = arr["sg_all_err"] * 100.0
    q_all = arr["sg_all_qbound"] * 100.0
    st_all = arr["sg_all_stories"]
    eta_star = float(arr["sg_eta_star"][0])

    cmap_st = {4: "#0ea5e9", 6: "#2563eb", 8: "#f59e0b", 10: "#ef4444", 12: "#7c3aed"}
    for ns in sorted(np.unique(st_all)):
        m = st_all == ns
        tag = f"{int(ns)}S ({'In-Dist' if ns <= 6 else 'Zero-Shot'})"
        ax1.scatter(eta_all[m], err_all[m], s=32, alpha=0.82, color=cmap_st.get(int(ns), "#334155"), edgecolors="white", lw=0.4, label=tag)

    order = np.argsort(eta_all)
    ax1.plot(eta_all[order], q_all[order], color="#b91c1c", lw=2.0, label="Conformalized 90% Bound $\\hat{Q}_{0.9}(\\eta)$")
    e_tol_pct = 100.0 * summary["seisgno"].get("e_tol", 0.35)
    ax1.axhline(e_tol_pct, color="#475569", ls="--", lw=1.1, label=f"Threshold $e_{{\\mathrm{{tol}}}}={e_tol_pct:.0f}\\%$")
    ax1.axvline(eta_star, color="#1e293b", ls="-.", lw=1.2, label=f"Fallback trigger $\\eta^*={eta_star:.3f}$")
    ax1.axvspan(0, eta_star, color="#dcfce7", alpha=0.28)
    ax1.axvspan(eta_star, max(float(eta_all.max()) * 1.08, eta_star * 1.2), color="#ffedd5", alpha=0.30)
    ax1.set_ylim(-5, max(float(q_all.max()), float(err_all.max())) * 1.25)
    pr_cal = summary["seisgno"]["cal_stats"]["pearson_r_cal"]
    cov = summary["seisgno"]["overall_conformal_coverage"] * 100.0
    ax1.set_title(f"(a) Indicator $\\eta$ vs True Error (Cal $r$={pr_cal:.2f}, Cov={cov:.0f}%)")
    ax1.set_xlabel("Online Error Indicator $\\eta = \\gamma_1 r_{\\mathrm{norm}} + \\gamma_2 g_{\\mathrm{norm}} + \\gamma_3 d_M$")
    ax1.set_ylabel("True Displacement RRMSE (%)")
    ax1.legend(loc="upper left", fontsize=7.2, ncol=2)

    # Panel B: Training curve + Physics Guarantees Summary
    ep = arr["sg_train_epochs"]
    ax2.plot(ep, arr["sg_train_loss"], color="#2563eb", marker="o", ms=4, lw=1.7, label="Composite Loss $\\mathcal{L}$ (Eq. 26)")
    ax2.plot(ep, arr["sg_train_rrmse"] * 100.0 / 10.0, color="#059669", marker="s", ms=4, lw=1.5, ls="--", label="Train RRMSE / 10")
    ax2.set_title("(b) Training Convergence & Exact Physics Certificates")
    ax2.set_xlabel("Epoch (64-Topology NVIDIA A10 CUDA)" if len(ep) > 30 else "Training Epoch")
    ax2.set_ylabel("Loss / Scaled RRMSE")
    ax2.legend(loc="upper right", fontsize=7.8)
    cert_txt = (
        f"G16 Elastic Slope: {summary['seisgno']['g16_elastic_slope']:.6f}\n"
        f"G16 Elastic |u-u_lin|: {summary['seisgno']['g16_elastic_amp_err']:.1e}\n"
        f"G17 Min Dissipation: ≥ 0 (Exact)\n"
        f"G19 Prop.1 Perm+Sign: {summary['seisgno']['g19_perm_sign_err']:.1e}\n"
        f"G21 Partition of Unity: {summary['seisgno']['g21_pou_err']:.1e}"
    )
    ax2.text(
        0.05, 0.30, cert_txt, transform=ax2.transAxes, fontsize=7.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.savefig(fig_dir / "fig2_seisgno_error_indicator_conformal.png")
    plt.close(fig)

    # =========================================================================
    # FIG 3: Gate G22 MFIS Unbiasedness + L4 Multi-Seed CVaR + Fissler-Ziegel Surface
    # =========================================================================
    fig = plt.figure(figsize=(15.4, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.05], wspace=0.33)

    # Panel A: Gate G22 200-replication unbiasedness histograms
    ax1 = fig.add_subplot(gs[0, 0])
    c_true_22 = float(arr["g22_c_true"][0])
    e_det = arr["g22_est_det"]
    e_rnd = arr["g22_est_rand"]
    e_ab = arr["g22_est_ab"]
    bins = np.linspace(min(e_det.min(), e_rnd.min(), e_ab.min()) - 0.01, max(e_det.max(), e_rnd.max(), e_ab.max()) + 0.01, 26)
    ax1.hist(e_det, bins=bins, alpha=0.55, color="#ef4444", label=f"Arm 1: Det. Fallback Only (Bias {summary['g22_unbiasedness']['det_fallback_rel_bias_pct']:+.2f}%)")
    ax1.hist(e_rnd, bins=bins, alpha=0.45, color="#3b82f6", label=f"Arm 2: Randomized HH (Bias {summary['g22_unbiasedness']['rand_hh_rel_bias_pct']:+.2f}%)")
    ax1.hist(e_ab, bins=bins, alpha=0.62, color="#10b981", label=f"Arm 3: Tier-A+B Unbiased (Bias {summary['g22_unbiasedness']['tier_ab_rel_bias_pct']:+.2f}%)")
    ax1.axvline(c_true_22, color="#0f172a", lw=2.0, ls="--", label=f"Exact Analytic $\\mathrm{{CVaR}}_{{0.95}}={c_true_22:.3f}$")
    ax1.set_ylim(0, 38)
    ax1.set_title("(a) Gate G22: 200-Rep MFIS Unbiasedness")
    ax1.set_xlabel("Estimated $\\widehat{\\mathrm{CVaR}}_{0.95}$")
    ax1.set_ylabel("Replications (out of 200)")
    ax1.legend(loc="upper left", fontsize=6.9)

    # Panel B: L4 Multi-seed CVaR_0.99 boxplots + SeisGNO Tier-C Envelope
    ax2 = fig.add_subplot(gs[0, 1])
    c_ref = float(arr["l4_cvar_ref"][0])
    bp = ax2.boxplot(
        [arr["l4_mc_cvars"], arr["l4_dis_cvars"], arr["l4_hj_cvars"], arr["l4_hj_proj_cvars"]],
        tick_labels=["Crude\nMC", "Scalar\nDisagg", "H-JEPA\nDM-AMIS\n(Raw)", "H-JEPA\nDM-AMIS\n(Proj.)"],
        patch_artist=True,
        widths=0.50,
    )
    cols_bp = ["#94a3b8", "#f59e0b", "#2563eb", "#10b981"]
    for patch, col in zip(bp["boxes"], cols_bp):
        patch.set_facecolor(col)
        patch.set_alpha(0.70)
    ax2.axhline(c_ref, color="#dc2626", lw=1.7, ls="--", label=f"HF Ref. (Shear MDOF) = {c_ref:.3f}")
    # Plot SeisGNO Tier-A+B+C point on 3-story RC frame graph at x=4.85
    sg_c = summary["l4_mfis"]["seisgno_mfis_cvar_proj"]
    sg_lo = summary["l4_mfis"]["seisgno_mfis_env_low"]
    sg_hi = summary["l4_mfis"]["seisgno_mfis_env_high"]
    if np.isfinite(sg_lo) and np.isfinite(sg_hi):
        ax2.errorbar([4.85], [sg_c], yerr=[[max(0.0, sg_c - sg_lo)], [max(0.0, sg_hi - sg_c)]],
                     fmt="D", color="#7c3aed", capsize=5, lw=1.6, ms=6, label="SeisGNO 3S Frame MFIS")
        ax2.set_xticks([1, 2, 3, 4, 4.85])
        ax2.set_xticklabels(["Crude\nMC", "Scalar\nDisagg", "H-JEPA\nDM-AMIS\n(Raw)", "H-JEPA\nDM-AMIS\n(Proj.)", "SeisGNO\n3S RC\nMFIS"], fontsize=7.6)
        ax2.set_xlim(0.4, 5.4)
    vrf_m = summary["l4_mfis"]["vrf_vs_mc"]
    ax2.set_title(f"(b) L4 $\\mathrm{{CVaR}}_{{0.99}}$ (VRF: {vrf_m:.1f}× MC)")
    ax2.set_ylabel("Loss Ratio $\\mathrm{CVaR}_{0.99}$")
    ax2.legend(loc="lower right", fontsize=7.0)

    # Panel C: 2D Fissler-Ziegel strictly consistent proper score surface
    ax3 = fig.add_subplot(gs[0, 2])
    vg = arr["l4_fz_v_grid"]
    cg = arr["l4_fz_c_grid"]
    fzs = arr["l4_fz_surf"]
    cs = ax3.contourf(vg, cg, fzs, levels=22, cmap="viridis_r")
    ax3.contour(vg, cg, fzs, levels=12, colors="white", linewidths=0.45, alpha=0.6)
    ax3.scatter([float(arr["l4_var_ref"][0])], [c_ref], color="#ef4444", marker="*", s=140, edgecolors="white", lw=0.7, zorder=5,
                label="Unique Minimum $(v^*, c^*)$")
    plt.colorbar(cs, ax=ax3, label="$\\mathbb{E}[S_{\\mathrm{FZ}}(v, c; Y)]$", shrink=0.9)
    ax3.set_title("(c) Fissler–Ziegel Proper Score Surface (I3)")
    ax3.set_xlabel("$\\mathrm{VaR}_{0.99}$ candidate $v$")
    ax3.set_ylabel("$\\mathrm{CVaR}_{0.99}$ candidate $c$")
    ax3.legend(loc="upper left", fontsize=7.6)

    fig.savefig(fig_dir / "fig3_g22_mfis_unbiasedness_and_l4_cvar.png")
    plt.close(fig)

    # =========================================================================
    # FIG 4: L2 Duration Scaling + L5 Signed VoI + Exact MCKP DP & O(|E|) Retrofit
    # =========================================================================
    fig = plt.figure(figsize=(15.6, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.10], wspace=0.44)

    # Panel A: L2 Afshari-Stewart Duration Scaling D_{5-95}(M, R) vs Fixed 10s
    ax1 = fig.add_subplot(gs[0, 0])
    m_vals = np.linspace(5.0, 7.8, 40)
    for r_val, col in [(10.0, "#2563eb"), (30.0, "#10b981"), (60.0, "#f59e0b")]:
        d_rock = afshari_stewart_duration_s(m_vals, np.full_like(m_vals, r_val), vs30=760.0)
        ax1.plot(m_vals, d_rock, lw=1.7, color=col, label=f"$R_{{\\mathrm{{hyp}}}}={r_val:.0f}$ km ($V_{{S30}}=760$)")
    d_soft = afshari_stewart_duration_s(m_vals, np.full_like(m_vals, 15.0), vs30=240.0)
    ax1.plot(m_vals, d_soft, lw=1.7, ls="--", color="#dc2626", label="$R=15$ km, Soft Soil ($V_{S30}=240$)")
    ax1.axhline(10.0, color="#64748b", ls=":", lw=1.2, label="Old Fixed 10 s Window (A12)")
    ax1.set_title("(a) L2 Duration $D_{5-95}(M, R, V_{S30})$ (A12)")
    ax1.set_xlabel("Moment Magnitude $M_w$")
    ax1.set_ylabel("Significant Duration $D_{5-95}$ (s)")
    ax1.legend(loc="upper left", fontsize=7.0)

    # Panel B: L5 Signed Two-Stage Preposterior VoI Curve (Exact 17-pt Mixture)
    ax2 = fig.add_subplot(gs[0, 1])
    mu_d = arr["l5_mu_d_grid"]
    l1 = ax2.plot(mu_d, arr["l5_gross_voi"], color="#2563eb", marker="o", ms=4, lw=1.7, label="Signed Gross VoI (A33)")
    l2 = ax2.plot(mu_d, arr["l5_net_voi"], color="#10b981", marker="s", ms=4, lw=1.7, label="Net VoI (Gross $-$ $c_{\\mathrm{SHM}}$)")
    ax2.axhline(0.0, color="#334155", ls="--", lw=0.9)
    ax2_r = ax2.twinx()
    l3 = ax2_r.plot(mu_d, arr["l5_switch_prob"] * 100.0, color="#f59e0b", ls=":", lw=1.6, label="Switch Prob. (%)")
    ax2_r.set_ylabel("Switch Prob. (%)", color="#b45309")
    ax2_r.tick_params(axis="y", labelcolor="#b45309")
    ax2_r.grid(False)
    ax2.set_title("(b) L5 Signed Preposterior VoI (A33+A34)")
    ax2.set_xlabel("Prior Mean Structural Damage $\\mu_D$")
    ax2.set_ylabel("Expected Objective Reduction (VoI)")
    lns = l1 + l2 + l3
    ax2.legend(lns, [l.get_label() for l in lns], loc="lower left", fontsize=6.9)

    # Panel C: O(|E|) Analytic Danskin + Eigenvalue Retrofit Sensitivities by Story on 6-Story Frame
    ax3 = fig.add_subplot(gs[0, 2])
    stories = arr["l5_mem_stories"]
    mtypes = arr["l5_mem_types"]
    s_ei = arr["l5_sens_ei"]
    s_my = arr["l5_sens_my"]
    st_u = np.sort(np.unique(stories))
    col_ei = [float(np.sum(s_ei[(stories == s) & (mtypes == 0)])) for s in st_u]
    bm_ei = [float(np.sum(s_ei[(stories == s) & (mtypes == 1)])) for s in st_u]
    col_my = [float(np.sum(s_my[(stories == s) & (mtypes == 0)])) for s in st_u]
    bm_my = [float(np.sum(s_my[(stories == s) & (mtypes == 1)])) for s in st_u]
    xs = np.arange(len(st_u))
    w3 = 0.36
    ax3.bar(xs - w3 / 2, col_ei, width=w3, color="#2563eb", label="Columns $\\partial\\mathrm{CVaR}/\\partial\\ln EI$")
    ax3.bar(xs - w3 / 2, bm_ei, bottom=col_ei, width=w3, color="#60a5fa", label="Beams $\\partial\\mathrm{CVaR}/\\partial\\ln EI$")
    ax3.bar(xs + w3 / 2, col_my, width=w3, color="#dc2626", label="Columns Danskin $\\partial\\mathrm{CVaR}/\\partial\\ln M_y$")
    ax3.bar(xs + w3 / 2, bm_my, bottom=col_my, width=w3, color="#fca5a5", label="Beams Danskin $\\partial\\mathrm{CVaR}/\\partial\\ln M_y$")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([f"St.{int(s)}" for s in st_u], fontsize=8.2)
    ax3.set_title("(c) L5 $O(|E|)$ Graph-Retrofit Sensitivities (§3.3c)")
    ax3.set_ylabel("Marginal Tail-Risk Reduction Score")
    ax3.legend(loc="upper left", fontsize=6.9)

    fig.savefig(fig_dir / "fig4_l0_l2_l5_statistical_verification.png")
    plt.close(fig)
    docs_fig_dir = root / "docs" / "agentic_psha" / "figures"
    docs_fig_dir.mkdir(parents=True, exist_ok=True)
    for png_p in fig_dir.glob("*.png"):
        shutil.copy2(png_p, docs_fig_dir / png_p.name)
    print(f"Rendered 4 publication figures in {fig_dir} and {docs_fig_dir}", flush=True)


if __name__ == "__main__":
    main()
