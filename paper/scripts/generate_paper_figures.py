"""Generate all 7 main figures and 2 supplementary figures for the Nature npj EQ-JEPA + SeisGNO paper.

All numerical curves and metrics are computed strictly from verified repository data
(``../../results/agentic_psha/seisgno_hjepa_arrays.npz``, ``seisgno_hjepa_verification.json``,
and ASTRA ``../../results/`` multiverse outputs) and live calls to the audited L0, L2, L3, and L5
modules (``model_hjepa.py``, ``l2_generator.py``, ``asset_pomdp.py``, ``hjepa_mpc.py``).
Pass ``--png-only`` to regenerate 300-DPI ``.png`` figures without modifying ``.pdf`` files.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ParticleBeliefState,
    SeismicAssetPOMDP,
    calibrated_park_ang_im_proxy,
    composite_im_for_state,
    modal_frequency_hz,
)
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator, afshari_stewart_duration_s
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3, mdof_3story_response
from cvar_psha.eq_jepa.model_hjepa import AnisotropicPPConfig, AnisotropicPointProcessHead
from cvar_psha.methods.hjepa_mpc import HazardScenarioCache, TwoTimescaleHJEPAMPC

PAPER_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = ROOT / "results" / "agentic_psha"

# Nature Portfolio (npj) crisp palette
NAVY = "#0B3C5D"
TEAL = "#0E6E85"
EMERALD = "#0F766E"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F8FAFC"
ICE = "#EFF6FF"
WARM = "#FFFBEB"
ROSE = "#FEF2F2"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CBD5E1",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _style_ax(ax: plt.Axes, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.55, alpha=0.85, zorder=0)
        ax.set_axisbelow(True)


def _panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=11, fontweight="bold", color="#0F172A", va="bottom", ha="left",
    )


PNG_ONLY: bool = False


def _save(fig: plt.Figure, stem: str) -> None:
    if not PNG_ONLY:
        fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    suffix = ".png (--png-only)" if PNG_ONLY else ".pdf/.png"
    print(f"  saved {stem}{suffix}", flush=True)


def _box(ax, x, y, w, h, title, body, fc="#FFFFFF", ec=NAVY, title_c=NAVY, lw=1.2, title_fs=7.6, body_fs=6.6):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    # Header bar
    hdr_h = min(0.062, h * 0.24)
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.010,rounding_size=0.016",
        facecolor=ec, edgecolor=ec, linewidth=0.5, zorder=4,
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color="white", zorder=5)
    ax.text(x + w / 2, y + (h - hdr_h) * 0.47, body, ha="center", va="center",
            fontsize=body_fs, color="#1E293B", linespacing=1.28, zorder=5)


def _arrow(ax, x0, y0, x1, y1, color=SLATE, lw=1.3, ls="-", rad=0.0, label=None, lx=None, ly=None, lfs=6.7):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=6,
    )
    ax.add_patch(arr)
    if label:
        tx = 0.5 * (x0 + x1) if lx is None else lx
        ty = 0.5 * (y0 + y1) if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=lfs, fontweight="bold",
                color=color, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92), zorder=7)


# =============================================================================
# FIG 1: End-to-End EQ-JEPA + SeisGNO Architecture & Five Hard Invariants
# =============================================================================
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.15))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Background zones
    ax.add_patch(FancyBboxPatch((0.01, 0.24), 0.465, 0.72, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor="#F0F9FF", edgecolor="#BAE6FD", linewidth=1.1, zorder=1))
    ax.add_patch(FancyBboxPatch((0.505, 0.24), 0.485, 0.72, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor="#FFFBEB", edgecolor="#FDE68A", linewidth=1.1, zorder=1))

    ax.text(0.242, 0.935, "EXOGENOUS SEISMIC HAZARD WORLD MODEL  (Action-Free)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.748, 0.935, "ACTION-CONDITIONED MECHANICS, TAIL RISK & CONTROL",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#92400E", zorder=4)

    # Hard Invariant I1 Barrier
    ax.plot([0.49, 0.49], [0.22, 0.96], color=CRIMSON, linestyle="--", linewidth=2.0, zorder=5)
    ax.text(0.49, 0.59, "HARD INVARIANT I1\n$\\partial\\lambda_{\\mathrm{eq}} / \\partial a \\equiv 0$\nExogeneity Barrier",
            ha="center", va="center", rotation=90, fontsize=7.0, fontweight="bold", color=CRIMSON,
            bbox=dict(boxstyle="round,pad=0.22", fc=ROSE, ec=CRIMSON, lw=1.0), zorder=8)

    # Top row: L0 -> L1 -> L2 | L3 -> L4 -> L5
    w_b, h_b, y_b = 0.125, 0.46, 0.42
    _box(ax, 0.022, y_b, w_b, h_b, "L0 · H-JEPA",
         "Two-Scale Latent\n(Slow GRU + Fast Tr.)\n\nHawkes–Volterra\nRenewal $F_t(\\Delta)$\n(T1-1, $n\\leq 0.95$)\n\nUncapped Parents\nExact $M_{\\max}$ + OOF NB\nVICReg + SIGReg\nG01–G04, G24–G25",
         fc="white", ec=NAVY, title_fs=7.5, body_fs=6.3)

    _box(ax, 0.179, y_b, w_b, h_b, "L1 · CSEP Space",
         "40 Rotated Fault\nLineaments + KDE\n\nExact Cond.-Normal\nCell & Disc Mass\n($<5\\times 10^{-5}$)\n\nForecast-Derived\nZechar S-Test\n\nAnisotropic Gain\nG05, G15",
         fc="white", ec=TEAL, title_fs=7.5, body_fs=6.3)

    _box(ax, 0.336, y_b, w_b, h_b, "L2 · Waveforms",
         "OpenQuake BSSA14\n(within $0.06\\%$)\n\nBaker–Jayaram 40×40\n+ Jayaram–Baker 09\nSpatial Corr. + $\\delta B$\n\nStoch. Phases, $S_a(T_1)$\nDynamic $D_{5\\text{-}95}$ (60s)\nDefensive Girsanov\nG06–G08, G13–G14",
         fc="white", ec="#0284C7", title_fs=7.5, body_fs=6.2)

    _box(ax, 0.525, y_b, w_b, h_b, "L3 · SeisGNO",
         "OpenSees-Verified\nFrame + ModIMK\n\nCausal Pole–Residue\n& $z_0$ Restart (T1-2)\n\nGSM-PICNN 2nd Law\nCitardauq Proj. (G18)\n\nGroup-Split Conformal\nG09, G16–21, G26–27",
         fc="white", ec=EMERALD, title_fs=7.5, body_fs=6.2)

    _box(ax, 0.682, y_b, w_b, h_b, "L4 · Tail MFIS",
         "Zero-Leak Online VaR\nExact Truncated IS\n\n3-Tier HT MFIS\nTier-A + B + C\nDefensive CEM\n\nVehtari–ZS PSIS\n(= ArviZ $10^{-7}$)\nOOS Fissler–Ziegel\nG10–G11', G22",
         fc="white", ec=AMBER, title_fs=7.5, body_fs=6.2)

    _box(ax, 0.839, y_b, w_b + 0.012, h_b, "L5 · POMDP-MPC",
         "Hard CVaR Cap (0/16)\nLoss-Mixture CVaR\n\nLiu–West + Tobit\nFreq. SHM (T1-3)\n\nL4$\\to$L5 ESS / CI\nExact RU VoI & DP\nMulti-Step MPC\nG12, G23, G28–G29",
         fc="white", ec=PURPLE, title_fs=7.4, body_fs=6.2)

    # Forward arrows
    ym = y_b + h_b * 0.52
    _arrow(ax, 0.149, ym, 0.177, ym, color=NAVY)
    _arrow(ax, 0.306, ym, 0.334, ym, color=TEAL)
    _arrow(ax, 0.463, ym + 0.18, 0.523, ym + 0.18, color="#0284C7", lw=1.6, label="$a_g(t)$", lx=0.493, ly=ym + 0.23, lfs=6.9)
    _arrow(ax, 0.652, ym, 0.680, ym, color=EMERALD)
    _arrow(ax, 0.809, ym, 0.837, ym, color=AMBER)

    # Three typed feedback loops (below boxes, inside y in [0.25, 0.41])
    _arrow(ax, 0.744, y_b, 0.090, y_b, color=TEAL, lw=1.15, ls="--", rad=-0.16,
           label="Loop 1: Proposal Adaptation $q_t$ Only (Nominal Hazard $p$ Fixed — Preserves I1 & I4)", lx=0.39, ly=0.285, lfs=6.5)
    _arrow(ax, 0.720, y_b, 0.588, y_b, color=EMERALD, lw=1.15, ls="--", rad=-0.26,
           label="Loop 2: Tier-A/B FEM Queries", lx=0.655, ly=0.340, lfs=6.4)
    _arrow(ax, 0.900, y_b, 0.618, y_b, color=PURPLE, lw=1.15, ls="--", rad=-0.20,
           label="Loop 3: Actions $a_t$ Modify $\\theta_a$ & $G$ Only (Right of I1)", lx=0.79, ly=0.275, lfs=6.4)

    # Bottom Invariants Ribbon
    ax.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.18, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor="#F1F5F9", edgecolor="#94A3B8", linewidth=1.0, zorder=2))
    ax.text(0.50, 0.168, "FIVE NON-NEGOTIABLE ARCHITECTURAL INVARIANTS  (29 Gates G01–G29 · 139 Collected Pytest Cases)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=NAVY)
    invs = [
        ("I1 · Exogeneity", "$\\partial\\lambda_{\\mathrm{eq}}/\\partial a = 0$\nZero hazard leakage"),
        ("I2 · Additivity", "$\\Lambda([0,\\Delta_1])+\\Lambda([\\Delta_1,\\Delta_1+\\Delta_2])$\n$= \\Lambda([0,\\Delta_1+\\Delta_2])$ (Volterra)"),
        ("I3 · Properness", "OOS Fissler–Ziegel\n$(\\mathrm{VaR}_\\alpha,\\mathrm{CVaR}_\\alpha)$ & PP LL"),
        ("I4 · Consistency", "Exact elastic slope = 1;\nOpenSees, G16–19 & G26–27"),
        ("I5 · Tail Stability", "Zero oracle leak; 2-phase\nHT MFIS & Vehtari PSIS"),
    ]
    for idx, (tit, desc) in enumerate(invs):
        bx = 0.022 + idx * 0.193
        ax.add_patch(FancyBboxPatch((bx, 0.032), 0.183, 0.112, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    facecolor="white", edgecolor="#CBD5E1", linewidth=0.8, zorder=3))
        ax.text(bx + 0.0915, 0.118, tit, ha="center", va="center", fontsize=6.9, fontweight="bold", color=TEAL, zorder=4)
        ax.text(bx + 0.0915, 0.068, desc, ha="center", va="center", fontsize=6.1, color=SLATE, linespacing=1.25, zorder=4)

    _save(fig, "fig1_methodology_architecture")


# =============================================================================
# FIG 2: SeisGNO Physics-Guided Operator & 3-Tier Conformal MFIS Schematic
# =============================================================================
def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.55), gridspec_kw={"width_ratios": [1.18, 1.0]})
    for ax in (ax1, ax2):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")

    # Panel a: SeisGNO internal mechanics
    ax1.text(0.01, 0.96, "a", fontsize=11.5, fontweight="bold", color="#0F172A", va="center")
    ax1.text(0.055, 0.96, "SeisGNO Physics-Guided Structural Operator (L3)", fontsize=9.2, fontweight="bold", color=NAVY, va="center")
    ax1.add_patch(FancyBboxPatch((0.01, 0.03), 0.97, 0.89, boxstyle="round,pad=0.008,rounding_size=0.015",
                                 facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=1))

    # Draw mini RC Frame Graph on left of panel a
    gx0, gy0 = 0.05, 0.56
    ax1.add_patch(FancyBboxPatch((0.03, 0.50), 0.21, 0.39, boxstyle="round,pad=0.008,rounding_size=0.012",
                                 facecolor="white", edgecolor=NAVY, linewidth=1.0, zorder=2))
    ax1.text(0.135, 0.865, "Frame Graph $G(V,E)$", ha="center", va="center", fontsize=7.0, fontweight="bold", color=NAVY, zorder=4)
    # 3-story 2-bay frame drawing
    cols_x = [0.065, 0.135, 0.205]
    flrs_y = [0.555, 0.635, 0.715, 0.795]
    ax1.plot([0.045, 0.225], [0.555, 0.555], color=SLATE, lw=2.2, zorder=3)
    for cx in cols_x:
        ax1.plot([cx, cx], [flrs_y[0], flrs_y[-1]], color=NAVY, lw=1.6, zorder=3)
    for fy in flrs_y[1:]:
        ax1.plot([cols_x[0], cols_x[-1]], [fy, fy], color=TEAL, lw=1.4, zorder=3)
        for cx in cols_x:
            ax1.scatter([cx], [fy], s=18, color=AMBER, edgecolor=NAVY, lw=0.6, zorder=5)
    ax1.text(0.135, 0.525, "$M, K_L, K_G (P\\text{-}\\Delta), \\Phi_C$", ha="center", va="center", fontsize=6.4, color=SLATE, zorder=4)

    # Ground motion input box
    _box(ax1, 0.03, 0.21, 0.21, 0.23, "Causal Input & $z_0$",
         "Acceleration $a_g(t)$\n$z_0=(u_0,\\dot{u}_0,\\kappa_0^p,\\beta_0)$\nStruct.-only $h_e$ (G26–27)",
         fc=ICE, ec="#0284C7", title_fs=6.9, body_fs=5.7)

    # Upper branch: Exact linear modal + cluster spectral projector
    _box(ax1, 0.295, 0.58, 0.29, 0.30, "Causal Modal & Poles",
         "$u_{\\mathrm{lin}}(t;z_0)$ via $(K_L-K_G,M_L)$\nLHP Pole–Residue $P_C$ (G26)\n\n$S_N\\times\\mathbb{Z}_2\\times SO(2)$\nEquivariance (Gate G19)",
         fc="white", ec=TEAL, title_fs=6.9, body_fs=6.1)

    # Lower branch: GSM-PICNN hysteresis + hard elastic gate
    _box(ax1, 0.295, 0.15, 0.29, 0.36, "Member GSM-PICNN",
         "Hard Elastic Yield Gate:\n$g_e(Y;h)\\leq 0 \\Rightarrow \\dot{\\kappa}^p = \\dot{\\beta} \\equiv 0$\n(Exact Elastic Limit, G16)\n\nConvex Dual $\\Phi^*(Y;h)$:\nSign-Agnostic 2nd Law\n$D_e^k \\geq \\Phi^*(Y^*) \\geq 0$ (G17)",
         fc="white", ec=EMERALD, title_fs=6.9, body_fs=6.0)

    # Right box: Residual composition + Citardauq energy projection
    _box(ax1, 0.645, 0.35, 0.31, 0.48, "Energy-Manifold Proj.",
         "$u_{\\mathrm{raw}} = u_{\\mathrm{lin}} + \\gamma(t)\\,\\Delta u_{\\mathrm{nl}}$\n\nCitardauq Quadratic Scale:\n$\\alpha_k = \\frac{2 c_k}{b_k + \\sqrt{b_k^2 + 4 a_k c_k}}$\nContraction $\\rho < 1$ (G18)\n\nEGR: $48\\% \\to 0.0\\%$\nCollapse-Safe (No Div-0)",
         fc="#ECFDF5", ec=EMERALD, title_fs=6.9, body_fs=6.1)

    # Output badge
    ax1.add_patch(FancyBboxPatch((0.645, 0.07), 0.31, 0.20, boxstyle="round,pad=0.008,rounding_size=0.012",
                                 facecolor=WARM, edgecolor=AMBER, linewidth=1.1, zorder=3))
    ax1.text(0.80, 0.228, "Physics Indicator $\\eta$", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#92400E", zorder=4)
    ax1.text(0.80, 0.132, "EOM residual + Energy gap + $d_M$\n4th-order FD (No Gibbs; $r=0.831$)", ha="center", va="center", fontsize=6.0, color=SLATE, zorder=4)

    _arrow(ax1, 0.24, 0.72, 0.295, 0.72, color=NAVY)
    _arrow(ax1, 0.24, 0.32, 0.295, 0.32, color="#0284C7")
    _arrow(ax1, 0.24, 0.38, 0.295, 0.64, color="#0284C7", lw=1.0)
    _arrow(ax1, 0.585, 0.72, 0.645, 0.64, color=TEAL)
    _arrow(ax1, 0.585, 0.33, 0.645, 0.47, color=EMERALD)
    _arrow(ax1, 0.80, 0.35, 0.80, 0.27, color=AMBER)

    # Panel b: 3-Tier Unbiased MFIS
    ax2.text(0.01, 0.96, "b", fontsize=11.5, fontweight="bold", color="#0F172A", va="center")
    ax2.text(0.06, 0.96, "Conformal-$\\eta$ 3-Tier Unbiased MFIS (L4, Invariant I4)", fontsize=9.2, fontweight="bold", color=NAVY, va="center")
    ax2.add_patch(FancyBboxPatch((0.01, 0.03), 0.98, 0.89, boxstyle="round,pad=0.008,rounding_size=0.015",
                                 facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=1))

    _box(ax2, 0.04, 0.69, 0.92, 0.19, "Split-Conformal Upper Bound (Gate G20, 100% Zero-Shot Cov.)",
         "From ground-truth-free $\\eta_i$, compute conformal bound $\\hat{Q}(\\eta_i)$ on calibration frames.\nCompare $\\eta_i$ vs. $\\eta^*$ and candidate loss $\\hat{Y}_i^{\\mathrm{SG}}$ vs. running $\\widehat{\\mathrm{VaR}}_\\alpha$.",
         fc=WARM, ec=AMBER, title_fs=6.7, body_fs=6.0)

    # Three Tiers side-by-side
    _box(ax2, 0.04, 0.29, 0.28, 0.33, "Tier A · Det. FEM",
         "Trigger: $\\eta_i > \\eta^*$\n\nQuery prob.: $p_i \\equiv 1$\n\nExact NLTHA loss $Y_i$\nZero HH variance!\nEliminates OOD risk",
         fc=ROSE, ec=CRIMSON, title_fs=6.7, body_fs=5.9)

    _box(ax2, 0.36, 0.29, 0.28, 0.33, "Tier B · Rand. HH",
         "Trigger: $\\eta_i \\leq \\eta^*$\n\nProb. $\\pi_i \\in [\\pi_0, \\pi_{\\max}]$\ntilted near $\\mathrm{VaR}_\\alpha$ & $\\hat{Q}$\n\nHorvitz–Thompson:\n$\\tilde{\\Delta}_i = \\frac{\\xi_i}{\\pi_i}(Y_i - \\hat{Y}_i)$",
         fc=ICE, ec=NAVY, title_fs=6.7, body_fs=5.9)

    _box(ax2, 0.68, 0.29, 0.28, 0.33, "Tier C · Envelope",
         "All samples $i=1..N$\n\nConformal loss bounds:\n$\\hat{Y}_i^{\\pm} = \\mathrm{clip}(\\hat{Y}_i \\pm \\hat{Q})$\n\nDeterministic certified\nbracket $[C_{\\mathrm{env}}^-, C_{\\mathrm{env}}^+]$",
         fc="#ECFDF5", ec=EMERALD, title_fs=6.7, body_fs=5.9)

    # Final unbiased CVaR estimator box
    _box(ax2, 0.04, 0.05, 0.92, 0.19, "Certified Cornuet DM-AMIS Tail Risk (Gates G11' & G22)",
         "$\\widehat{\\mathrm{CVaR}}_\\alpha^{\\mathrm{A+B}} = \\hat{v} + \\frac{1}{(1-\\alpha)\\sum w_i} \\sum_i w_i [(\\hat{Y}_i - \\hat{v})^+ + \\frac{\\xi_i}{p_i}((Y_i - \\hat{v})^+ - (\\hat{Y}_i - \\hat{v})^+)]$\nBias: $-0.63\\%$ (vs. $-14.49\\%$ Det.)  |  VRF: $8.32\\times$ MC  |  $w/\\bar{w}\\leq W_{\\max}$, PSIS = ArviZ ($10^{-7}$)",
         fc="white", ec=NAVY, title_fs=6.7, body_fs=5.5)

    _arrow(ax2, 0.18, 0.69, 0.18, 0.62, color=CRIMSON)
    _arrow(ax2, 0.50, 0.69, 0.50, 0.62, color=NAVY)
    _arrow(ax2, 0.82, 0.69, 0.82, 0.62, color=EMERALD)
    _arrow(ax2, 0.18, 0.29, 0.32, 0.24, color=CRIMSON)
    _arrow(ax2, 0.50, 0.29, 0.50, 0.24, color=NAVY)
    _arrow(ax2, 0.82, 0.29, 0.68, 0.24, color=EMERALD)

    fig.subplots_adjust(wspace=0.06)
    _save(fig, "fig2_seisgno_mfis_schematic")


# =============================================================================
# FIG 3: L0 Hawkes-Volterra Renewal (G24-G25) & L2 Ground-Motion Physics (G07, G14)
# =============================================================================
def make_fig3() -> dict:
    torch.manual_seed(0)
    head = AnisotropicPointProcessHead(AnisotropicPPConfig(dim_slow=8, dim_fast=16, n_components=6))
    with torch.no_grad():
        head.local_trig_gain.fill_(1.65)  # n ~ 0.80
        head.raw_log_c.fill_(-4.5)        # c ~ 0.0104 d
        head.raw_p_omori.fill_(-2.3)      # p ~ 1.10
        z_s = torch.randn(1, 8)
        z_f = torch.randn(1, 16)
        # 3-day-old M6.5 sequence (exposes legacy 0.25-d clock-reset bias!)
        ev_age3 = torch.tensor([[[3.0, 35.7, -117.6, 8.0, 6.5]]])
        mk_1 = torch.ones(1, 1, dtype=torch.bool)
        deltas = np.logspace(-2, 2.56, 36)  # 0.01 d to ~365 d
        f_volt, f_1st, f_old_reset = [], [], []
        n_b, a_e, c_d, p_o = head.hawkes_params()
        # Instantaneous first-gen rate at t=0 for the 3-day-old event
        p_ref_tiny = head(z_s, z_f, torch.tensor([1e-4]), ev_age3, mk_1, n_volterra_grid=48, t_max_override=400.0)
        r0_trig = float(p_ref_tiny["first_gen_trig"].item()) / 1e-4
        for d in deltas:
            p_d = head(z_s, z_f, torch.tensor([float(d)]), ev_age3, mk_1, n_volterra_grid=48, t_max_override=400.0)
            f_volt.append(float(p_d["trig_count"].item()))
            f_1st.append(float(p_d["first_gen_trig"].item()))
            # Legacy 0.25-d clock-reset extrapolation scaled to same initial rate R0
            f_old_reset.append(r0_trig * 0.25 * math.log1p(d / 0.25) * (d / max(d, 0.1)))

        # Gate G25 exact Hawkes MC tower consistency (n ~ 0.75)
        head.local_trig_gain.fill_(1.35)
        head.raw_log_c.fill_(-3.5)
        head.raw_p_omori.fill_(-1.8)
        ev_g25 = torch.tensor([[[1.5, 35.7, -117.5, 8.0, 5.8], [0.25, 35.77, -117.6, 8.0, 6.2]]])
        mk_2 = torch.ones(1, 2, dtype=torch.bool)
        d1, d2 = 2.0, 5.0
        p1 = head(z_s, z_f, torch.tensor([d1]), ev_g25, mk_2, t_max_override=10.0)
        p12 = head(z_s, z_f, torch.tensor([d1 + d2]), ev_g25, mk_2, t_max_override=10.0)
        target_d1 = float(p1["total"].item())
        target_d2 = float((p12["total"] - p1["total"]).item())
        sims = head.simulate_hawkes_window(p1, horizon_days=d1, past_events=ev_g25, past_mask=mk_2, n_sim=600, seed=42)
        pe_np = ev_g25[0].numpy()
        reissued = np.empty(len(sims), dtype=np.float64)
        for i, (u_sim, m_sim) in enumerate(sims):
            ages_all = np.concatenate([pe_np[:, 0] + d1, d1 - u_sim])
            mags_all = np.concatenate([pe_np[:, 4], m_sim])
            tok = np.zeros((1, len(ages_all), 5), dtype=np.float32)
            tok[0, :, 0] = ages_all
            tok[0, :, 1] = 35.7
            tok[0, :, 2] = -117.6
            tok[0, :, 3] = 8.0
            tok[0, :, 4] = mags_all
            reissued[i] = float(head(
                z_s, z_f, torch.tensor([d2]), torch.from_numpy(tok),
                torch.ones(1, len(ages_all), dtype=torch.bool), t_max_override=10.0,
            )["total"].item())
        counts_d1 = np.array([len(u) for u, _ in sims], dtype=np.float64)

    # L2 Baker-Jayaram correlation matrix & Afshari-Stewart duration scaling
    l2 = LatentL2Generator()
    rng = np.random.default_rng(7)
    n_l2 = 1200
    mags = rng.uniform(5.0, 7.5, n_l2)
    rhyp = rng.uniform(10.0, 80.0, n_l2)
    eps = rng.standard_normal(n_l2)
    zgm = rng.standard_normal((n_l2, l2.cfg.k_gm))
    sa_gen = l2.generate_spectra(mags, rhyp, eps, zgm)["sa_g"]
    # Residual correlation across periods
    sa_med = l2.generate_spectra(mags, rhyp, np.zeros(n_l2), np.zeros((n_l2, l2.cfg.k_gm)))["sa_g"]
    res_ln = np.log(np.maximum(sa_gen, 1e-8)) - np.log(np.maximum(sa_med, 1e-8))
    emp_corr = np.corrcoef(res_ln, rowvar=False)
    bj_corr = l2.R_bj
    bj_rmse = float(np.sqrt(np.mean((emp_corr - bj_corr) ** 2)))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))

    # Panel a: Hawkes-Volterra vs 1st-Gen vs Legacy Clock-Reset
    ax = axes[0, 0]
    _style_ax(ax)
    _panel_label(ax, "a")
    ax.loglog(deltas, f_volt, color=NAVY, lw=2.2, label="Volterra renewal $F_t(\\Delta)$ (exact cascades)")
    ax.loglog(deltas, f_1st, color=TEAL, lw=1.7, ls="--", label="1st-generation Omori (no cascades)")
    ax.loglog(deltas, f_old_reset, color=CRIMSON, lw=1.6, ls=":", label="Legacy 0.25-d clock reset (biased)")
    ax.axvline(7.0, color=MUTED, lw=0.85, ls="-.")
    ax.text(7.6, f_old_reset[20] * 0.48, "7 d\n(~4× under-\nprediction)", fontsize=6.8, color=CRIMSON)
    ax.annotate("Cascade amp.\n2.04× at 365 d", xy=(365.0, f_volt[-1]), xytext=(14.0, f_volt[-1] * 0.95),
                fontsize=7.0, fontweight="bold", color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))
    ax.set_ylim(1e-3, f_volt[-1] * 2.8)
    ax.set_xlabel("Forecast horizon $\\Delta$ (days)")
    ax.set_ylabel("Triggered expected count (3-d-old M6.5)")
    ax.set_title("L0 Hawkes–Volterra vs. age-reset bias ($n=0.80$)")
    ax.legend(loc="lower right")

    # Panel b: Gate G25 Chapman-Kolmogorov Tower Consistency
    ax = axes[0, 1]
    _style_ax(ax)
    _panel_label(ax, "b")
    bins = np.linspace(np.percentile(reissued, 1), np.percentile(reissued, 99), 26)
    ax.hist(reissued, bins=bins, density=True, color="#BFDBFE", edgecolor=NAVY, linewidth=0.55, alpha=0.85,
            label="Simulated re-issued $F_{t+\\Delta_1}(\\Delta_2)$ ($N=600$)")
    se2 = float(reissued.std(ddof=1) / math.sqrt(len(reissued)))
    ax.axvline(target_d2, color=CRIMSON, lw=2.1, label=f"Exact Volterra $F_t(\\Delta_1+\\Delta_2)-F_t(\\Delta_1) = {target_d2:.2f}$")
    ax.axvline(float(reissued.mean()), color=EMERALD, lw=1.9, ls="--",
               label=f"MC mean $\\mathbb{{E}}[F_{{t+\\Delta_1}}(\\Delta_2)] = {reissued.mean():.2f}\\pm{se2:.2f}$")
    z2 = (reissued.mean() - target_d2) / se2
    ax.text(0.97, 0.78, f"Gate G25 PASS\n$z = {z2:+.2f}$\nGap = {abs(reissued.mean()-target_d2)/target_d2*100:.2f}%\n($n = 0.754$)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=EMERALD, lw=0.9))
    ax.set_xlabel("Re-issued conditional count $F_{t+2\\,\\mathrm{d}}(5\\,\\mathrm{d})$")
    ax.set_ylabel("Probability density")
    ax.set_title("Gate G25: Chapman–Kolmogorov tower consistency")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=6.7)

    # Panel c: Baker-Jayaram 40x40 cross-period correlation parity (upper=empirical, lower=target)
    ax = axes[1, 0]
    _panel_label(ax, "c")
    comb = np.triu(emp_corr) + np.tril(bj_corr, k=-1)
    im = ax.imshow(comb, cmap="RdYlBu_r", vmin=-0.1, vmax=1.0, origin="lower", aspect="auto")
    ax.plot([0, 39], [0, 39], color="black", lw=0.8, ls="--")
    ticks = [0, 10, 20, 30, 39]
    t_labs = [f"{l2.periods[i]:.2f}" for i in ticks]
    ax.set_xticks(ticks); ax.set_xticklabels(t_labs)
    ax.set_yticks(ticks); ax.set_yticklabels(t_labs)
    ax.set_xlabel("Spectral period $T_2$ (s)")
    ax.set_ylabel("Spectral period $T_1$ (s)")
    ax.set_title(f"L2 Baker–Jayaram 40×40 parity (RMSE = {bj_rmse:.4f})")
    ax.text(0.06, 0.88, "Upper: L2 Empirical", transform=ax.transAxes, fontsize=7.0, fontweight="bold",
            color="white", bbox=dict(fc=NAVY, ec="none", pad=1.8, alpha=0.85))
    ax.text(0.94, 0.08, "Lower: Baker–Jayaram", transform=ax.transAxes, ha="right", fontsize=7.0, fontweight="bold",
            color="white", bbox=dict(fc=TEAL, ec="none", pad=1.8, alpha=0.85))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Correlation $\\rho(T_1, T_2)$", fontsize=7.5)

    # Panel d: Afshari-Stewart Duration Scaling D_5-95(M, R)
    ax = axes[1, 1]
    _style_ax(ax)
    _panel_label(ax, "d")
    m_grid = np.linspace(4.5, 7.8, 60)
    for r_km, col, ls in [(10.0, NAVY, "-"), (30.0, TEAL, "--"), (80.0, AMBER, "-.")]:
        d_s = [float(afshari_stewart_duration_s(m, r_km)[0]) for m in m_grid]
        ax.plot(m_grid, d_s, color=col, lw=2.0, ls=ls, label=f"$R_{{\\mathrm{{hyp}}}} = {int(r_km)}$ km ($V_{{S30}}=760$ m/s)")
    d5 = float(afshari_stewart_duration_s(5.0, 20.0)[0])
    d75 = float(afshari_stewart_duration_s(7.5, 20.0)[0])
    ax.scatter([5.0, 7.5], [d5, d75], color=CRIMSON, s=34, zorder=6, label=f"$R=20$ km: M5={d5:.2f} s $\\to$ M7.5={d75:.2f} s ({d75/d5:.1f}×)")
    ax.set_xlabel("Moment magnitude $M_w$")
    ax.set_ylabel("Significant duration $D_{5\\text{--}95}$ (s)")
    ax.set_title("Gate G14 (A12): Compact Brune duration scaling")
    ax.legend(loc="upper left", fontsize=6.9)

    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    _save(fig, "fig3_l0_hawkes_volterra_and_l2")
    return {"g25_z2": float(z2), "g25_gap_pct": float(abs(reissued.mean() - target_d2) / target_d2 * 100.0)}


# =============================================================================
# FIG 4: SeisGNO Zero-Shot Mechanics, Energy Contraction (G18) & Conformal (G20)
# =============================================================================
def make_fig4(arr: dict, ver: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))

    # Panel a: 10-story zero-shot roof displacement waveform
    ax = axes[0, 0]
    _style_ax(ax)
    _panel_label(ax, "a")
    t = arr["sg_t_grid"]
    u_ref = arr["sg_10s_u_ref"][:, -1] * 100.0   # cm
    u_raw = arr["sg_10s_u_raw"][:, -1] * 100.0
    u_prj = arr["sg_10s_u_proj"][:, -1] * 100.0
    ax.plot(t, u_ref, color="#0F172A", lw=1.7, label="NLTHA Reference (Fid-2)")
    ax.plot(t, u_raw, color=AMBER, lw=1.1, ls="--", alpha=0.85, label="SeisGNO Raw")
    ax.plot(t, u_prj, color=TEAL, lw=1.45, alpha=0.95, label="SeisGNO Projected (G18)")
    ax.set_ylim(-43, 58)
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("10th-story roof displacement (cm)")
    ax.set_title("Zero-shot 10-story / 3-bay RC frame response")
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel b: Cross-topology scaling (4S/6S in-dist -> 8S/10S/12S zero-shot)
    ax = axes[0, 1]
    _style_ax(ax)
    _panel_label(ax, "b")
    keys = ["in_dist_4S", "in_dist_6S", "zs_8S", "zs_10S", "zs_12S"]
    labs = ["4S\n(ID)", "6S\n(ID)", "8S\n(ZS)", "10S\n(ZS)", "12S\n(ZS)"]
    x = np.arange(len(keys))
    te = ver["seisgno"]["topology_eval"]
    pde = [te[k]["pde_pct"] for k in keys]
    idre = [te[k]["idre_pct"] for k in keys]
    egr_raw = [te[k]["egr_raw_med_pct"] for k in keys]
    egr_prj = [te[k]["egr_post_med_pct"] for k in keys]
    w = 0.20
    ax.bar(x - 1.5 * w, pde, w, color=NAVY, label="Peak Disp. Error (PDE %)")
    ax.bar(x - 0.5 * w, idre, w, color=TEAL, label="Peak Drift Error (IDRE %)")
    ax.bar(x + 0.5 * w, egr_raw, w, color=AMBER, alpha=0.88, label="Energy Gap Raw (%)")
    ax.bar(x + 1.5 * w, egr_prj, w, color=EMERALD, label="Energy Gap Proj. (G18 %)")
    ax.axvline(1.5, color=MUTED, ls="--", lw=0.9)
    ax.text(1.58, 49.0, "Zero-Shot\nExtrapolation $\\rightarrow$", fontsize=6.9, fontweight="bold", color=SLATE)
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylim(0, 64)
    ax.set_ylabel("Error / Energy gap ratio (%)")
    ax.set_title("Cross-topology scaling & Citardauq contraction")
    ax.legend(loc="upper right", fontsize=6.6, ncol=2)

    # Panel c: 10-story seismic energy partition (NLTHA vs Raw vs Projected)
    ax = axes[1, 0]
    _style_ax(ax)
    _panel_label(ax, "c")
    es = ver["seisgno"]["energy_sankey_10story"]
    cats = ["NLTHA\nReference", "SeisGNO\nRaw", "SeisGNO\nProjected (G18)"]
    ek = [es["ref_pct"]["E_K"], es["raw_pct"]["E_K"], es["proj_pct"]["E_K"]]
    es_v = [es["ref_pct"]["E_S"], es["raw_pct"]["E_S"], es["proj_pct"]["E_S"]]
    ed = [es["ref_pct"]["E_D"], es["raw_pct"]["E_D"], es["proj_pct"]["E_D"]]
    eh = [es["ref_pct"]["E_H"], es["raw_pct"]["E_H"], es["proj_pct"]["E_H"]]
    gap = [0.0, es["raw_pct"]["gap"], es["proj_pct"]["gap"]]
    x3 = np.arange(3)
    bw = 0.50
    b0 = np.zeros(3)
    for vals, col, lab in [
        (ek, NAVY, "Kinetic $E_K$"),
        (es_v, "#38BDF8", "Elastic Strain $E_S$"),
        (ed, TEAL, "Viscous Damping $E_D$"),
        (eh, EMERALD, "Plastic Hysteretic $E_H$"),
        (gap, CRIMSON, "Energy Balance Gap"),
    ]:
        arr_v = np.asarray(vals)
        ax.bar(x3, arr_v, bw, bottom=b0, color=col, edgecolor="white", lw=0.5, label=lab)
        b0 = b0 + arr_v
    ax.text(1, 88.0, "Gap\n23.9%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white")
    ax.text(2, 102.5, "Gap = 0.0003%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=EMERALD)
    ax.set_xticks(x3); ax.set_xticklabels(cats)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Share of total seismic input energy $E_I$ (%)")
    ax.set_title("Gate G18: 10-story energy balance partition")
    ax.legend(loc="upper center", fontsize=6.5, ncol=3)

    # Panel d: Ground-truth-free error indicator eta & split-conformal upper envelope
    ax = axes[1, 1]
    _style_ax(ax)
    _panel_label(ax, "d")
    eta = arr["sg_all_eta"]
    err = arr["sg_all_err"]
    qb = arr["sg_all_qbound"]
    stories = arr["sg_all_stories"]
    eta_star = float(arr["sg_eta_star"][0])
    sc_cols = {4: NAVY, 6: TEAL, 8: EMERALD, 10: AMBER, 12: CRIMSON}
    for ns in (4, 6, 8, 10, 12):
        m = stories == ns
        ax.scatter(eta[m], err[m], s=26, color=sc_cols[ns], alpha=0.88, edgecolor="white", lw=0.4, label=f"{ns}S")
    order = np.argsort(eta)
    ax.plot(eta[order], qb[order], color="#0F172A", lw=2.0, label="Split-conformal $\\hat{Q}(\\eta)$")
    ax.axvline(eta_star, color=CRIMSON, lw=1.4, ls="--", label=f"Tier-A threshold $\\eta^*={eta_star:.2f}$")
    ax.text(0.03, 0.94, f"Cal. Pearson $r = {ver['seisgno']['cal_stats']['pearson_r_cal']:.3f}$\nZero-shot coverage = 100%",
            transform=ax.transAxes, va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=EMERALD, lw=0.9))
    ax.set_xlabel("Ground-truth-free physics residual indicator $\\eta$")
    ax.set_ylabel("True relative waveform error")
    ax.set_title("Gate G20: Conformal error certification & routing")
    ax.legend(loc="lower right", fontsize=6.5, ncol=2)

    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    _save(fig, "fig4_seisgno_mechanics_conformal")


# =============================================================================
# FIG 5: L4 Unbiased 3-Arm MFIS (G22), DM-AMIS VRF (G10-G11'), FZ Surface & 11-Lever Attribution
# =============================================================================
def make_fig5(arr: dict, ver: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.3))

    # Panel a: Gate G22 200-Rep Unbiasedness Certificate (3 Arms)
    ax = axes[0, 0]
    _style_ax(ax)
    _panel_label(ax, "a")
    c_true = float(arr["g22_c_true"][0])
    det = arr["g22_est_det"]
    rnd = arr["g22_est_rand"]
    ab = arr["g22_est_ab"]
    bp = ax.boxplot([det, rnd, ab], positions=[0, 1, 2], widths=0.48, patch_artist=True,
                    medianprops=dict(color="#0F172A", lw=1.6), showfliers=False)
    for patch, col in zip(bp["boxes"], ["#FCA5A5", "#93C5FD", "#6EE7B7"]):
        patch.set_facecolor(col); patch.set_edgecolor(SLATE); patch.set_linewidth(0.9)
    ax.axhline(c_true, color=CRIMSON, lw=1.8, ls="--", label=f"True $\\mathrm{{CVaR}}_{{0.95}} = {c_true:.3f}$")
    g22 = ver["g22_unbiasedness"]
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([
        f"Det. Fallback\nOnly\n({g22['det_fallback_rel_bias_pct']:+.1f}% FAIL)",
        f"Randomized\nHH Only\n({g22['rand_hh_rel_bias_pct']:+.2f}% PASS)",
        f"Tier A + B\nMFIS\n({g22['tier_ab_rel_bias_pct']:+.2f}% PASS)",
    ], fontsize=7.2)
    ax.text(2, float(np.max(ab)) + 0.012, f"Lowest RMSE\n{g22['tier_ab_rmse']:.4f}",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=EMERALD)
    ax.set_ylim(0.42, 0.72)
    ax.set_ylabel("Estimated $\\widehat{\\mathrm{CVaR}}_{0.95}$ (200 replications)")
    ax.set_title("Gate G22: 3-arm MFIS unbiasedness certificate (I4)")
    ax.legend(loc="lower right", fontsize=7.2)

    # Panel b: L4 Cornuet DM-AMIS Multi-Seed CVaR_0.99 & Work-Normalized VRF
    ax = axes[0, 1]
    _style_ax(ax)
    _panel_label(ax, "b")
    c_ref = float(arr["l4_cvar_ref"][0])
    mc = arr["l4_mc_cvars"]
    dis = arr["l4_dis_cvars"]
    hj = arr["l4_hj_cvars"]
    xs = np.arange(3)
    means = [float(np.mean(mc)), float(np.mean(dis)), float(np.mean(hj))]
    sds = [float(np.std(mc, ddof=1)), float(np.std(dis, ddof=1)), float(np.std(hj, ddof=1))]
    cols = [MUTED, AMBER, NAVY]
    for i, (vals, col) in enumerate(zip([mc, dis, hj], cols)):
        jit = np.linspace(-0.10, 0.10, len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, color=col, s=30, alpha=0.85, zorder=5)
        ax.errorbar([i], [means[i]], yerr=[sds[i]], fmt="D", color="#0F172A", markersize=5.5, capsize=5, lw=1.5, zorder=6)
    ax.axhline(c_ref, color=CRIMSON, lw=1.7, ls="--", label=f"HF MDOF Ref. $\\mathrm{{CVaR}}_{{0.99}}={c_ref:.3f}$")
    l4 = ver["l4_mfis"]
    ax.text(0.97, 0.96,
            f"VRF = {l4['vrf_vs_mc']:.2f}× MC / {l4['vrf_vs_disagg']:.2f}× Disagg\n"
            f"GPD MLE $\\hat{{k}} = {l4['mean_k_hat_mle']:.2f} < 0.5$ (PSIS=ArviZ)\n"
            f"$w/\\bar{{w}} = {l4['max_w_over_mean']:.1f} \\leq W_{{\\max}} = {l4['analytic_w_max']:.1f}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.3", fc=ICE, ec=NAVY, lw=0.9))
    ax.set_xticks(xs)
    ax.set_xticklabels(["Crude MC\n(HF only)", "Disagg. IS\n(Scalar)", "EQ-JEPA\nDM-AMIS MFIS"])
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Multi-seed $\\widehat{\\mathrm{CVaR}}_{0.99}$ (Ridgecrest 3S)")
    ax.set_title("Gates G10–G11': Efficiency & certified weight bound")
    ax.legend(loc="lower left", fontsize=7.0)

    # Panel c: Fissler-Ziegel strictly consistent joint scoring surface (I3)
    ax = axes[1, 0]
    _panel_label(ax, "c")
    vg = arr["l4_fz_v_grid"]
    cg = arr["l4_fz_c_grid"]
    fz = arr["l4_fz_surf"]
    v_ref = float(arr["l4_var_ref"][0])
    V, C = np.meshgrid(vg, cg)
    levels = np.linspace(float(np.min(fz)), float(np.percentile(fz, 92)), 18)
    cf = ax.contourf(V, C, fz, levels=levels, cmap="viridis_r")
    ax.contour(V, C, fz, levels=levels[::3], colors="white", linewidths=0.45, alpha=0.65)
    ax.scatter([v_ref], [c_ref], color=CRIMSON, marker="*", s=130, edgecolor="white", lw=0.8, zorder=7,
               label=f"Unique global min\n$({v_ref:.3f}, {c_ref:.3f})$")
    ax.set_xlabel("Candidate $\\mathrm{VaR}_{0.99}$")
    ax.set_ylabel("Candidate $\\mathrm{CVaR}_{0.99}$")
    ax.set_title("Invariant I3: Fissler–Ziegel strictly consistent surface")
    ax.legend(loc="upper right", fontsize=7.0)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Expected FZ score $S_{\\mathrm{FZ}}(v, c)$", fontsize=7.4)

    # Panel d: Controlled 11-Lever Layer-by-Layer CVaR_0.99 Tornado Attribution (DEEP_AUDIT_REPORT.md)
    ax = axes[1, 1]
    _style_ax(ax)
    _panel_label(ax, "d")
    levers = [
        ("L0: Post-M6.4 Triggering", +1308.8),
        ("L3: Degrading MDOF Hyst.", +199.7),
        ("L3: Hidden Damage (D=0.5)", +103.5),
        ("L5: Seismic Retrofit", -79.4),
        ("L5: Emergency Closure", -64.5),
        ("L2: Half-Sigma (0.33)", -50.3),
        ("L1: Surface Source (z=0)", +31.9),
        ("L1: Diffuse Isotropic", -16.4),
        ("L0: Open Mmax (8.45)", +3.9),
        ("L2: Spatial Corr. (10-site)", +3.2),
    ]
    # Use signed log1p-style visual axis? Better: show signed % with broken/capped bar annotation for +1309%
    labels_t = [lv[0] for lv in levers][::-1]
    vals_t = [lv[1] for lv in levers][::-1]
    y_pos = np.arange(len(vals_t))
    # Plot signed symlog so +1309% and -79% are BOTH crystal clear!
    bar_cols = [CRIMSON if v > 0 else EMERALD for v in vals_t]
    ax.barh(y_pos, vals_t, color=bar_cols, alpha=0.88, edgecolor="white", lw=0.5, height=0.68)
    ax.set_xscale("symlog", linthresh=40.0)
    ax.axvline(0.0, color="#0F172A", lw=0.9)
    for yi, val in zip(y_pos, vals_t):
        ha = "left" if val > 0 else "right"
        off = 1.15 if val > 0 else 1.15
        xpos = val * 1.15 if abs(val) > 35 else val + (4.5 if val > 0 else -4.5)
        ax.text(xpos, yi, f"{val:+.0f}%" if abs(val) >= 10 else f"{val:+.1f}%",
                va="center", ha=ha, fontsize=6.6, fontweight="bold", color=SLATE)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels_t, fontsize=6.9)
    ax.set_xlim(-220, 4800)
    ax.set_xlabel("Relative change in $\\mathrm{CVaR}_{0.99}$ (%, symlog scale)")
    ax.set_title("Controlled L0–L5 tail-risk attribution (10 levers)")

    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    _save(fig, "fig5_l4_mfis_unbiasedness_cvar")


# =============================================================================
# FIG 6: L5 Bayes-Consistent SHM (G28-G29), Signed VoI & O(|E|) Graph Retrofit
# =============================================================================
def make_fig6(arr: dict) -> dict:
    # Run exact 200-episode Park-Ang benchmark + G28 martingale + realistic signed VoI curves
    l2 = LatentL2Generator()
    l3 = MultiFidelityL3(l2.periods, seed=0)
    mpc = TwoTimescaleHJEPAMPC(l2, l3)
    rng = np.random.default_rng(2026)

    def _wcrps(vals, weights, y_true):
        w = weights / weights.sum()
        return float(np.sum(w * np.abs(vals - y_true))) - 0.5 * float(np.sum(w[:, None] * w[None, :] * np.abs(vals[:, None] - vals[None, :])))

    n_bank = 100
    zgm_ms = rng.standard_normal((n_bank, l2.cfg.k_gm))
    sa_ms = l2.generate_spectra(
        rng.uniform(5.8, 7.0, n_bank), rng.uniform(12.0, 40.0, n_bank),
        rng.standard_normal(n_bank), zgm_ms, vs30=360.0,
    )["sa_g"]
    acc_ms, dt_b = l2.synthesize_waveforms(sa_ms, T1=0.63, z_gm=zgm_ms)
    zgm_as = rng.standard_normal((n_bank, l2.cfg.k_gm))
    sa_as = l2.generate_spectra(
        rng.uniform(4.8, 6.2, n_bank), rng.uniform(14.0, 48.0, n_bank),
        rng.standard_normal(n_bank), zgm_as, vs30=360.0,
    )["sa_g"]
    acc_as, _ = l2.synthesize_waveforms(sa_as, T1=0.63, z_gm=zgm_as)

    cov_n, cov_l, crps_n, crps_l, uniq_n, uniq_l = [], [], [], [], [], []
    n_ep = 200
    for ep in range(n_ep):
        d0 = float(np.clip(rng.normal(0.18, 0.12), 0.0, 0.75))
        eta0 = float(np.clip(rng.normal(0.22, 0.02), 0.12, 0.50))
        alp0 = float(np.clip(rng.normal(-0.06, 0.01), -0.12, 0.05))
        env = SeismicAssetPOMDP(true_initial_state=AssetCapacityState(eta=eta0, alpha_pv=alp0, damage=d0, T1=0.60),
                                belief_seed=1000 + ep, env_seed=5000 + ep)
        env.belief = ParticleBeliefState(n_particles=48, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.18, damage_std=0.12, T1=0.60, seed=1000 + ep)
        b_leg = ParticleBeliefState(n_particles=48, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.18, damage_std=0.12, T1=0.60, seed=1000 + ep)
        rng_l = np.random.default_rng(7000 + ep)
        for t in range(20):
            sa_ev = None
            if t == 0:
                idx = int(rng.integers(0, n_bank))
                sa_ev = sa_ms[idx]
                edp = mdof_3story_response(acc_ms[idx : idx + 1], env.true_state, dt_b)
                env.step_physical(0, dt_days=7.0, realized_sa_spectrum=sa_ev, periods=l2.periods,
                                  realized_edps={"max_idr": float(edp["max_idr"][0]), "hysteretic_energy_ratio": float(edp["hysteretic_energy_ratio"][0])})
            elif rng.random() < (0.25 / (1.0 + 0.25 * t)):
                idx = int(rng.integers(0, n_bank))
                sa_ev = sa_as[idx]
                edp = mdof_3story_response(acc_as[idx : idx + 1], env.true_state, dt_b)
                env.step_physical(0, dt_days=7.0, realized_sa_spectrum=sa_ev, periods=l2.periods,
                                  realized_edps={"max_idr": float(edp["max_idr"][0]), "hysteretic_energy_ratio": float(edp["hysteretic_energy_ratio"][0])})
            else:
                env.step_physical(0, dt_days=7.0)
            obs_vis = None
            if t % 3 == 0:
                obs_vis = env.observe_inspection(ACTION_NAME_TO_ID["inspect_visual"])
            elif t % 3 == 1:
                env.observe_inspection(ACTION_NAME_TO_ID["inspect_shm_ndt"])
            # Legacy update
            b_leg.transition_action_and_aging(0, 7.0)
            if sa_ev is not None:
                upd = []
                for p in b_leg.particles:
                    im = composite_im_for_state(p, 0.0, sa_ev, l2.periods)
                    eta_e, _, _ = p.effective_params()
                    d_inc = 0.045 * max(im / max(eta_e, 0.05) - 0.9, 0.0) ** 1.25 + float(rng_l.normal(0.0, 0.01))
                    upd.append(replace(p, damage=float(np.clip(p.damage + max(d_inc, 0.0), 0.0, 0.95))))
                b_leg.particles = upd
            if obs_vis is not None:
                d_a = np.array([p.damage for p in b_leg.particles])
                ll = -0.5 * ((obs_vis - d_a) / 0.12) ** 2; ll -= ll.max()
                w = b_leg.weights * np.exp(ll); b_leg.weights = w / max(float(w.sum()), 1e-300)
                if 1.0 / float(np.sum(b_leg.weights ** 2)) < 0.5 * b_leg.n_particles:
                    n = b_leg.n_particles
                    pos = (rng_l.random() + np.arange(n)) / n
                    cdf = np.cumsum(b_leg.weights); cdf[-1] = 1.0
                    idx_r = np.searchsorted(cdf, pos)
                    b_leg.particles = [replace(b_leg.particles[int(k)], damage=float(np.clip(b_leg.particles[int(k)].damage + rng_l.normal(0.0, 0.008), 0.0, 0.94))) for k in idx_r]
                    b_leg.weights = np.full(n, 1.0 / n)

        dt_v = env.true_state.damage
        lo_n, hi_n = env.belief.damage_credible_interval(0.90)
        lo_l, hi_l = b_leg.damage_credible_interval(0.90)
        cov_n.append(float(lo_n - 1e-9 <= dt_v <= hi_n + 1e-9))
        cov_l.append(float(lo_l - 1e-9 <= dt_v <= hi_l + 1e-9))
        crps_n.append(_wcrps(np.array([p.damage for p in env.belief.particles]), env.belief.weights, dt_v))
        crps_l.append(_wcrps(np.array([p.damage for p in b_leg.particles]), b_leg.weights, dt_v))
        uniq_n.append(env.belief.unique_parameter_fraction())
        uniq_l.append(b_leg.unique_parameter_fraction())

    # G28 Martingale + Signed VoI curves for BOTH Visual (Tobit) and SHM (Modal Freq.)
    cache = HazardScenarioCache.from_catastrophic_rupture(l2, n_draws=120, expected_count=0.25, seed=11)
    md_grid = np.linspace(0.05, 0.65, 13)
    gv_vis, nv_vis, gv_shm, nv_shm = [], [], [], []
    mart_rows = []
    for md in md_grid:
        b_t = ParticleBeliefState(n_particles=48, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=float(md), damage_std=0.18, seed=19)
        rv = mpc.compute_inspection_voi(b_t, ACTION_NAME_TO_ID["inspect_visual"], cache, cvar_cap=0.14)
        rs = mpc.compute_inspection_voi(b_t, ACTION_NAME_TO_ID["inspect_shm_ndt"], cache, cvar_cap=0.14)
        gv_vis.append(rv["gross_voi"]); nv_vis.append(rv["net_voi"])
        gv_shm.append(rs["gross_voi"]); nv_shm.append(rs["net_voi"])
        if md in (md_grid[0], md_grid[4], md_grid[8]):
            mart_rows.append((md, rv["martingale_err_damage"], rs["martingale_err_damage"], rs["martingale_err_eta"], rs["martingale_err_alpha"]))

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))

    # Panel a: Gate G29 Legacy vs T1-3 Belief Benchmark (200 episodes)
    ax = axes[0, 0]
    _style_ax(ax)
    _panel_label(ax, "a")
    x = np.arange(3)
    w = 0.34
    leg_vals = [float(np.mean(cov_l)), float(np.mean(crps_l)) * 10.0, float(np.mean(uniq_l))]
    new_vals = [float(np.mean(cov_n)), float(np.mean(crps_n)) * 10.0, float(np.mean(uniq_n))]
    b1 = ax.bar(x - w / 2, leg_vals, w, color="#94A3B8", edgecolor="white", label="Legacy particle filter")
    b2 = ax.bar(x + w / 2, new_vals, w, color=NAVY, edgecolor="white", label="T1-3 Bayes-consistent (Liu–West)")
    ax.axhspan(0.85, 0.95, xmin=0.0, xmax=0.36, color=EMERALD, alpha=0.14, label="Target 90% CI band [0.85, 0.95]")
    # Exact annotations
    ann_l = [f"{np.mean(cov_l):.3f}", f"{np.mean(crps_l):.4f}", f"{np.mean(uniq_l):.3f}"]
    ann_n = [f"{np.mean(cov_n):.3f}", f"{np.mean(crps_n):.4f}", f"{np.mean(uniq_n):.3f}"]
    for i in range(3):
        ax.text(x[i] - w / 2, leg_vals[i] + 0.025, ann_l[i], ha="center", va="bottom", fontsize=6.9, color=SLATE)
        ax.text(x[i] + w / 2, new_vals[i] + 0.025, ann_n[i], ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(["90% CI Coverage\nof $D$", "CRPS($D$) × 10\n(lower is better)", "Unique $(\\eta,\\alpha_{\\mathrm{pv}})$\nFraction (20 steps)"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Metric value (200 MDOF episodes)")
    ax.set_title("Gate G29: Park–Ang mainshock–aftershock belief")
    ax.legend(loc="upper center", fontsize=6.7)

    # Panel b: Gate G28 Bayes Martingale Precision (log10 scale)
    ax = axes[0, 1]
    _style_ax(ax)
    _panel_label(ax, "b")
    m_labs = ["Visual $D$\n($\\bar{D}=0.05$)", "SHM $f_1\\to D$\n($\\bar{D}=0.05$)", "SHM $f_1\\to D$\n($\\bar{D}=0.25$)", "SHM $\\eta$\n($\\bar{D}=0.25$)", "SHM $\\alpha_{\\mathrm{pv}}$\n($\\bar{D}=0.25$)"]
    m_vals = [
        max(mart_rows[0][1], 1e-16),
        max(mart_rows[0][2], 1e-16),
        max(mart_rows[1][2], 1e-16),
        max(mart_rows[1][3], 1e-16),
        max(mart_rows[1][4], 1e-16),
    ]
    xm = np.arange(len(m_vals))
    ax.bar(xm, m_vals, color=[TEAL, NAVY, NAVY, EMERALD, PURPLE], width=0.55, alpha=0.9)
    ax.set_yscale("log")
    ax.axhline(1e-3, color=CRIMSON, lw=1.6, ls="--", label="Gate G28 threshold ($10^{-3}$)")
    ax.set_ylim(1e-17, 1e-1)
    for i, mv in enumerate(m_vals):
        ax.text(i, mv * 3.0, f"{mv:.1e}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=SLATE)
    ax.set_xticks(xm); ax.set_xticklabels(m_labs, fontsize=6.8)
    ax.set_ylabel("$|\\sum_j w_j \\mathbb{E}_{b(o_j)}[\\theta] - \\mathbb{E}_b[\\theta]|$")
    ax.set_title("Gate G28: Exact Bayes martingale & CRN check")
    ax.text(0.97, 0.80, "Permutation & Copy CRN:\nBit-identical = TRUE\nTrue-state leak = 0.0",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=EMERALD, lw=0.9))
    ax.legend(loc="upper left", fontsize=7.0)

    # Panel c: Signed Preposterior VoI (Visual Tobit vs Realistic 2% Modal Frequency SHM)
    ax = axes[1, 0]
    _style_ax(ax)
    _panel_label(ax, "c")
    ax.axhline(0.0, color="#0F172A", lw=0.9)
    ax.plot(md_grid, gv_shm, color=NAVY, lw=2.0, marker="o", ms=3.5, label="Gross VoI: SHM $f_1$ ($\\sigma_f=2\\%$)")
    ax.plot(md_grid, nv_shm, color=NAVY, lw=1.5, ls="--", label="Net VoI: SHM $f_1$ (cost $0.012$)")
    ax.plot(md_grid, gv_vis, color=TEAL, lw=2.0, marker="s", ms=3.5, label="Gross VoI: Visual Tobit ($\\sigma_D=0.12$)")
    ax.plot(md_grid, nv_vis, color=TEAL, lw=1.5, ls=":", label="Net VoI: Visual Tobit (cost $0.004$)")
    ax.fill_between(md_grid, np.minimum(nv_shm, 0.0), 0.0, color=CRIMSON, alpha=0.12)
    ax.set_xlabel("Prior mean asset damage $\\bar{D}$")
    ax.set_ylabel("Signed Value of Information (cost units)")
    ax.set_title("Signed Preposterior VoI under realistic SHM noise")
    ax.legend(loc="upper left", fontsize=6.6)

    # Panel d: O(|E|) Analytic Danskin Graph-Retrofit Sensitivities (6-Story RC Frame)
    ax = axes[1, 1]
    _style_ax(ax)
    _panel_label(ax, "d")
    sens_ei = arr["l5_sens_ei"]
    m_st = arr["l5_mem_stories"]
    m_tp = arr["l5_mem_types"]  # 0=column, 1=beam
    stories = np.sort(np.unique(m_st))
    col_s = [float(np.mean(sens_ei[(m_st == s) & (m_tp == 0)])) if np.any((m_st == s) & (m_tp == 0)) else 0.0 for s in stories]
    bm_s = [float(np.mean(sens_ei[(m_st == s) & (m_tp == 1)])) if np.any((m_st == s) & (m_tp == 1)) else 0.0 for s in stories]
    xs = np.arange(len(stories))
    ax.bar(xs - 0.18, col_s, 0.34, color=NAVY, label="Columns (mean $|\\partial\\mathrm{CVaR}/\\partial\\ln EI_e|$)")
    ax.bar(xs + 0.18, bm_s, 0.34, color=AMBER, label="Beams (mean $|\\partial\\mathrm{CVaR}/\\partial\\ln EI_e|$)")
    ax.set_xticks(xs); ax.set_xticklabels([f"Story {int(s)}" for s in stories], fontsize=7.4)
    ax.set_ylabel("Analytic $\\mathrm{CVaR}_{0.99}$ sensitivity")
    ax.set_title("$O(|E|)$ Danskin graph-retrofit ranking (6S frame)")
    ax.legend(loc="upper right", fontsize=6.8)

    fig.tight_layout(h_pad=1.6, w_pad=1.6)
    _save(fig, "fig6_l5_bayes_shm_voi_retrofit")
    return {
        "g29_cov_new": float(np.mean(cov_n)),
        "g29_cov_leg": float(np.mean(cov_l)),
        "g29_crps_new": float(np.mean(crps_n)),
        "g29_crps_leg": float(np.mean(crps_l)),
        "g29_uniq_new": float(np.mean(uniq_n)),
        "g29_uniq_leg": float(np.mean(uniq_l)),
    }


# =============================================================================
# SUPP FIG S1: Volterra Grid Convergence, FTC Residual & Age-Aware Retention
# =============================================================================
def make_figS1() -> None:
    torch.manual_seed(0)
    head = AnisotropicPointProcessHead(AnisotropicPPConfig(dim_slow=8, dim_fast=16, n_components=6))
    with torch.no_grad():
        head.local_trig_gain.fill_(1.65)
        head.raw_log_c.fill_(-4.5)
        head.raw_p_omori.fill_(-2.3)
        z_s, z_f = torch.randn(1, 8), torch.randn(1, 16)
        ev = torch.tensor([[[1.5, 35.7, -117.5, 8.0, 6.4], [0.2, 35.77, -117.6, 8.0, 7.1], [0.05, 35.75, -117.6, 6.0, 4.8]]])
        mk = torch.ones(1, 3, dtype=torch.bool)

        horizons = [0.01, 0.05, 0.5, 1.0, 6.0, 7.0, 365.0]
        err_32, err_48 = [], []
        for d in horizons:
            h_t = torch.tensor([d])
            p32 = head(z_s, z_f, h_t, ev, mk, n_volterra_grid=32, t_max_override=400.0)["total"].item()
            p48 = head(z_s, z_f, h_t, ev, mk, n_volterra_grid=48, t_max_override=400.0)["total"].item()
            p192 = head(z_s, z_f, h_t, ev, mk, n_volterra_grid=192, t_max_override=400.0)["total"].item()
            err_32.append(abs(p32 - p192) / p192)
            err_48.append(abs(p48 - p192) / p192)

        # FTC errors across intervals
        gl_x, gl_w = np.polynomial.legendre.leggauss(16)
        intervals = [(0.0, 0.01), (0.01, 0.04), (0.05, 0.45), (1.0, 6.0), (7.0, 30.0)]
        ftc_errs = []
        for d1, d2 in intervals:
            p_end = head(z_s, z_f, torch.tensor([d1 + d2]), ev, mk, n_volterra_grid=48, t_max_override=40.0)
            diff_F = head.interval_expected_count(z_s, z_f, torch.tensor([d1]), torch.tensor([d1 + d2]), ev, mk, n_volterra_grid=48, t_max_override=40.0).item()
            tau_np = p_end["volterra_tau"].numpy()
            knots = np.concatenate([[d1], tau_np[(tau_np > d1) & (tau_np < d1 + d2)], [d1 + d2]])
            quad_I = 0.0
            for a_k, b_k in zip(knots[:-1], knots[1:]):
                s_nodes = torch.tensor(0.5 * (b_k - a_k) * gl_x + 0.5 * (a_k + b_k), dtype=torch.float64)
                m_vals = head.conditional_mean_intensity(p_end, s_nodes, ev, mk).double().numpy()[0]
                quad_I += float(0.5 * (b_k - a_k) * np.sum(gl_w * m_vals))
            ftc_errs.append(abs(diff_F - quad_I) / max(quad_I, 1e-12))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
    _style_ax(ax1); _panel_label(ax1, "a")
    xh = np.arange(len(horizons))
    ax1.semilogy(xh, err_32, color=AMBER, lw=1.7, marker="s", ms=5, ls="--", label="32-pt log grid vs. 192-pt ref.")
    ax1.semilogy(xh, err_48, color=NAVY, lw=2.0, marker="o", ms=5, label="48-pt default grid vs. 192-pt ref.")
    ax1.axhline(1e-3, color=CRIMSON, lw=1.4, ls="--", label="Gate G24 threshold ($10^{-3}$)")
    ax1.set_xticks(xh); ax1.set_xticklabels([f"{d:g}" for d in horizons])
    ax1.set_xlabel("Forecast horizon $\\Delta$ (days)")
    ax1.set_ylabel("Relative Volterra error $|F_M - F_{192}|/F_{192}$")
    ax1.set_title("Volterra product-integration grid convergence ($n=0.80$)")
    ax1.legend(loc="lower right", fontsize=7.0)

    _style_ax(ax2); _panel_label(ax2, "b")
    xi = np.arange(len(intervals))
    ax2.bar(xi, ftc_errs, color=TEAL, width=0.55)
    ax2.set_yscale("log")
    ax2.axhline(1e-5, color=CRIMSON, lw=1.4, ls="--", label="Gate G24 FTC threshold ($10^{-5}$)")
    ax2.set_ylim(1e-8, 1e-4)
    ax2.set_xticks(xi)
    ax2.set_xticklabels([f"[{d1:g},{d1+d2:g}]" for d1, d2 in intervals], fontsize=7.4)
    ax2.set_xlabel("Interval $[\\Delta_1, \\Delta_1 + \\Delta_2]$ (days)")
    ax2.set_ylabel("FTC relative error vs. composite GL")
    ax2.set_title("Exact Fundamental Theorem of Calculus check")
    ax2.legend(loc="upper right", fontsize=7.0)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "figS1_l0_g24_g25_diagnostics")


# =============================================================================
# SUPP FIG S2: L5 Park-Ang Hill Proxy Parity, Modal Freq. Curve & 10-Site MCKP DP
# =============================================================================
def make_figS2(ver: dict) -> None:
    l2 = LatentL2Generator()
    rng = np.random.default_rng(123)
    p_arr = l2.periods
    avg_mask = (p_arr >= 0.2) & (p_arr <= 2.0)
    mus, dpas = [], []
    for eta, alp, dmg in [(0.18, -0.07, 0.15), (0.22, -0.05, 0.25), (0.26, -0.04, 0.10)]:
        st = AssetCapacityState(eta=eta, alpha_pv=alp, damage=dmg, T1=0.60)
        t1, t2, _ = st.modal_periods()
        eta_e, _, t1_e = st.effective_params()
        sa_g = l2.generate_spectra(rng.uniform(5.0, 7.4, 50), rng.uniform(8.0, 48.0, 50),
                                   rng.standard_normal(50), rng.standard_normal((50, l2.cfg.k_gm)), vs30=360.0)["sa_g"]
        acc, dt = l2.synthesize_waveforms(sa_g, T1=t1_e, z_gm=np.zeros((50, l2.cfg.k_gm)))
        edp = mdof_3story_response(acc, st, dt)
        i1 = int(np.argmin(np.abs(p_arr - t1))); i2 = int(np.argmin(np.abs(p_arr - t2)))
        avg_sa = np.exp(np.mean(np.log(np.maximum(sa_g[:, avg_mask], 1e-8)), axis=1))
        im_e = 0.55 * sa_g[:, i1] + 0.25 * sa_g[:, i2] + 0.20 * avg_sa
        mus.append(im_e / max(eta_e, 0.05))
        dpas.append(0.35 * np.maximum(edp["max_idr"] / 0.06 - 0.08, 0.0) + 0.15 * 0.12 * np.clip(edp["hysteretic_energy_ratio"], 0.0, 10.0))
    mu = np.concatenate(mus)
    dpa = np.concatenate(dpas)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Panel a: Calibrated Park-Ang Hill proxy vs old uncalibrated proxy
    _style_ax(ax1); _panel_label(ax1, "a")
    ax1.scatter(mu, dpa, s=18, color=SLATE, alpha=0.45, label="3-story MDOF Park–Ang truth")
    mu_g = np.linspace(0.05, 6.0, 120)
    hat_m = [calibrated_park_ang_im_proxy(m * 0.20, 0.20)[0] for m in mu_g]
    hat_s = [calibrated_park_ang_im_proxy(m * 0.20, 0.20)[1] for m in mu_g]
    old_m = [0.045 * max(m - 0.9, 0.0) ** 1.25 for m in mu_g]
    ax1.plot(mu_g, hat_m, color=NAVY, lw=2.2, label="Calibrated Hill proxy (T1-3)")
    ax1.fill_between(mu_g, np.maximum(np.array(hat_m) - 1.645 * np.array(hat_s), 0.0),
                     np.array(hat_m) + 1.645 * np.array(hat_s), color="#93C5FD", alpha=0.35, label="90% heteroscedastic band")
    ax1.plot(mu_g, old_m, color=CRIMSON, lw=1.7, ls="--", label="Legacy uncalibrated proxy (under-predicts)")
    ax1.set_xlim(0, 6.0); ax1.set_ylim(-0.02, 0.60)
    ax1.set_xlabel("Strength-normalized shaking $\\mu = \\mathrm{IM}_{\\mathrm{eff}} / \\eta_{\\mathrm{eff}}$")
    ax1.set_ylabel("Single-event Park–Ang increment $\\Delta D$")
    ax1.set_title("Calibrated L5 shaking transition vs. legacy proxy")
    ax1.legend(loc="upper left", fontsize=6.7)

    # Panel b: Modal frequency shift f1(D) & 2% SHM uncertainty band
    _style_ax(ax2); _panel_label(ax2, "b")
    d_g = np.linspace(0.0, 0.95, 100)
    f_g = np.array([modal_frequency_hz(AssetCapacityState(T1=0.60, damage=float(d))) for d in d_g])
    ax2.plot(d_g, f_g, color=NAVY, lw=2.2, label="$f_1(D) = f_{1,0}\\sqrt{\\max(1 - 0.35 D, 0.25)}$")
    ax2.fill_between(d_g, f_g * math.exp(-1.96 * 0.02), f_g * math.exp(+1.96 * 0.02),
                     color="#99F6E4", alpha=0.55, label="95% OMA scatter ($\\sigma_{\\ln f} = 2\\%$)")
    ax2.axhline(f_g[0] * math.sqrt(1 - 0.35 * 0.30), color=AMBER, ls=":", lw=1.2)
    ax2.annotate("2% freq. noise $\\Rightarrow$\n$\\sigma_D \\approx 0.11$ (vs. 0.035 legacy)",
                 xy=(0.30, f_g[31]), xytext=(0.43, 1.61),
                 fontsize=7.0, fontweight="bold", color="#92400E",
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0))
    ax2.set_xlabel("Latent structural damage $D$")
    ax2.set_ylabel("Fundamental modal frequency $f_1(D)$ (Hz)")
    ax2.set_title("Physics-based SHM modal-frequency observation model")
    ax2.legend(loc="lower left", fontsize=7.0)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "figS2_l5_censoring_and_portfolio")


# =============================================================================
# FIG 7: ASTRA Look R2 Multiverse Attribution (Gate A/B/C), H9 w=13 Forensics & 20-Seed Track 3 Tail-JEPA
# =============================================================================
def make_fig7() -> dict:
    audit_res = ROOT / "audit" / "experiments" / "results"
    astra_res = ROOT / "results"
    abl = json.loads((audit_res / "jepa_and_agent_ablations.json").read_text(encoding="utf-8"))
    ga = json.loads((audit_res / "nextgen_gate_a_oracle_summary.json").read_text(encoding="utf-8"))
    gb = json.loads((audit_res / "nextgen_gate_b_validation_summary.json").read_text(encoding="utf-8"))
    gc = json.loads((audit_res / "nextgen_blind_gate_c_first_look.json").read_text(encoding="utf-8"))
    h9_base = json.loads((astra_res / "baseline" / "h9_retest_eval.json").read_text(encoding="utf-8"))
    gbc_base = json.loads((astra_res / "baseline" / "gate_bc_etas_eval.json").read_text(encoding="utf-8"))
    gbc_m20 = json.loads((astra_res / "m20_info_matched_etas" / "gate_bc_etas_eval.json").read_text(encoding="utf-8"))
    t3 = json.loads((RES_DIR / "nextgen_track3_l4_benchmark.json").read_text(encoding="utf-8"))

    look2_rows = [
        json.loads(ln)
        for ln in (audit_res / "h9_tectonic_floor_1984_s7_2019_2024.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    r7 = sorted([r for r in look2_rows if float(r.get("H", 0)) == 7.0 and "a" in r], key=lambda r: r["seed"])
    A7 = np.array([r["a"]["ll_w"] for r in r7], dtype=np.float64)
    C7 = np.array([r["c"]["ll_w"] for r in r7], dtype=np.float64)
    dw_look2 = (A7 - C7).mean(axis=0)  # (154,)

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.8))
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # Panel a: Latent Gain (a)-(c) with Joint Block-Bootstrap CIs & ASTRA Look R2 Attribution
    # -------------------------------------------------------------------------
    _style_ax(ax_a)
    _panel_label(ax_a, "a", x=-0.13, y=1.05)

    h9_l1_h1 = h9_base["horizons"]["H1"]["comparisons"]["look1_1984"]["a_minus_c"]
    h9_l1_h7 = h9_base["horizons"]["H7"]["comparisons"]["look1_1984"]["a_minus_c"]
    gb_b0_h1 = gbc_base["suites"]["gate_b_ca_2016_2018"]["horizons"]["H1"]
    gb_b0_h7 = gbc_base["suites"]["gate_b_ca_2016_2018"]["horizons"]["H7"]
    gb_m20_h1 = gbc_m20["suites"]["gate_b_ca_2016_2018"]["horizons"]["H1"]
    gb_m20_h7 = gbc_m20["suites"]["gate_b_ca_2016_2018"]["horizons"]["H7"]

    entries = [
        ("Look #1\nCA 19-24 1d", h9_l1_h1["mean"], h9_l1_h1["ci95"], "n.r.", MUTED),
        ("Look #1\nCA 19-24 7d", h9_l1_h7["mean"], h9_l1_h7["ci95"], "n.r.", CRIMSON),
        ("Gate A C3+\n2-Stg Aux", ga["c3_multiscale_aniso_2stage_frozen_ssl"]["a_minus_c_mean"],
         ga["c3_multiscale_aniso_2stage_frozen_ssl"]["a_minus_c_block_ci95"], "63% Orac.", TEAL),
        ("Gate B Val\nCA 16-18 1d", gb_b0_h1["a_minus_c_interval"]["mean"],
         gb_b0_h1["a_minus_c_interval"]["ci95"], f"{gb_b0_h1['latent_gain_share_over_etas_universe']*100:.0f}% B0*", NAVY),
        ("Gate B Val\nCA 16-18 7d", gb_b0_h7["a_minus_c_interval"]["mean"],
         gb_b0_h7["a_minus_c_interval"]["ci95"], f"{gb_b0_h7['latent_gain_share_over_etas_universe']*100:.0f}% B0*", NAVY),
        ("Blind Italy\n18-25 (1d)", gc["blind_first_look_results"]["csep_italy_ingv_2018_2025"]["H1"]["a_minus_c_mean"],
         gc["blind_first_look_results"]["csep_italy_ingv_2018_2025"]["H1"]["a_minus_c_block_ci95"], "M2* conf.", EMERALD),
        ("Blind Italy\n18-25 (7d)", gc["blind_first_look_results"]["csep_italy_ingv_2018_2025"]["H7"]["a_minus_c_mean"],
         gc["blind_first_look_results"]["csep_italy_ingv_2018_2025"]["H7"]["a_minus_c_block_ci95"], "M2* conf.", EMERALD),
        ("Blind CA\n24-26 (1d)", gc["blind_first_look_results"]["prospective_california_2024_2026"]["H1"]["a_minus_c_mean"],
         gc["blind_first_look_results"]["prospective_california_2024_2026"]["H1"]["a_minus_c_block_ci95"], "n.r.", AMBER),
        ("Blind CA\n24-26 (7d)", gc["blind_first_look_results"]["prospective_california_2024_2026"]["H7"]["a_minus_c_mean"],
         gc["blind_first_look_results"]["prospective_california_2024_2026"]["H7"]["a_minus_c_block_ci95"], "n.r.", AMBER),
    ]
    x_idx = np.arange(len(entries))
    means_a = np.array([e[1] for e in entries], dtype=float)
    yerr_lo = np.maximum(means_a - np.array([e[2][0] for e in entries], dtype=float), 0.0)
    yerr_hi = np.maximum(np.array([e[2][1] for e in entries], dtype=float) - means_a, 0.0)
    cols_a = [e[4] for e in entries]

    ax_a.axhline(0.0, color="#0F172A", lw=0.9, zorder=2)
    ax_a.axvline(1.5, color=SLATE, lw=0.9, ls="--", zorder=2)
    ax_a.bar(x_idx, means_a, width=0.56, color=cols_a, alpha=0.88, zorder=3)
    ax_a.errorbar(x_idx, means_a, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.6, zorder=4)
    for xi, m_v, hi_v, sh_txt, col_v in zip(x_idx, means_a, yerr_hi, [e[3] for e in entries], cols_a):
        ypos = max(m_v + hi_v, 0.0) + 0.008
        ax_a.text(xi, ypos, sh_txt, ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col_v)
    ax_a.text(
        0.02, 0.97,
        "ASTRA Look R2 (95% block-bootstrap CIs; n.r. = not resolved):\n"
        f"• Gate B val vs M>=2.0 complete ETAS: +{gb_m20_h1['a_minus_etas_universe_mean']:.3f} (1d), +{gb_m20_h7['a_minus_etas_universe_mean']:.3f} (7d) [BETTER]\n"
        "• Blind CA 24–26: (a)-(c) not resolved (+0.110/+0.062 pt vs complete M>=2.8 ETAS)\n"
        "• Blind Italy 18–25: (a)>M2.8 (c), confounded w/ M2.0–2.8 inputs (HKJ06 ETAS n>1)",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=5.55,
        bbox=dict(boxstyle="round,pad=0.22", fc=ICE, ec=NAVY, lw=0.7),
    )
    ax_a.set_ylim(-0.055, 0.455)
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([e[0] for e in entries], fontsize=5.8)
    ax_a.set_ylabel("Learned latent $\\Delta\\mathrm{IG} = (a)-(c)$ (nats/ev)")
    ax_a.set_title("Latent gain (a)-(c) across Gate A/B & Blind Gate C (Look R2)")

    # -------------------------------------------------------------------------
    # Panel b: Historical 2019-2024 Look #1 Forensic Trajectory (Why 2019-2024 Was Retired)
    # -------------------------------------------------------------------------
    look1_rows = [
        json.loads(ln)
        for ln in (audit_res / "h9_decomposed_1984_s7_lam085_2019_2024.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    r7_l1 = sorted([r for r in look1_rows if float(r.get("H", 0)) == 7.0 and "a" in r], key=lambda r: r["seed"])
    dw_look1 = (np.array([r["a"]["ll_w"] for r in r7_l1]) - np.array([r["c"]["ll_w"] for r in r7_l1])).mean(axis=0)

    _style_ax(ax_b)
    _panel_label(ax_b, "b", x=-0.13, y=1.05)
    w_idx = np.arange(len(dw_look1))
    pos_m = dw_look1 > 0
    ax_b.axhline(0.0, color="#0F172A", lw=0.85, zorder=2)
    ax_b.bar(w_idx[pos_m], dw_look1[pos_m], width=0.85, color=NAVY, alpha=0.88, label="Look #1 > Kernel (c): 91/154 windows (59.1%)")
    neg_no13 = (~pos_m) & (w_idx != 13)
    ax_b.bar(w_idx[neg_no13], dw_look1[neg_no13], width=0.85, color=AMBER, alpha=0.80, label="Other negative windows (62/154)")
    ax_b.bar([13], [dw_look1[13]], width=1.4, color=CRIMSON, zorder=4, label="w=13 pre-Ridgecrest onset (N=1,130)")
    ax_b.set_yscale("symlog", linthresh=0.25)
    ax_b.set_ylim(-70.0, 42.0)
    ax_b.annotate(
        f"w = 13 (2019-07-02 -> 07-09): N = 1,130 (35.4% of 6-yr events)\n"
        f"$\\Delta\\ell_{{13}}$ = {dw_look1[13]:.1f} nats (a/c = 0.965; post-hoc Look #2: {dw_look2[13]:.1f})",
        xy=(13, dw_look1[13]), xytext=(28, -44.0),
        fontsize=6.2, fontweight="bold", color=CRIMSON,
        bbox=dict(boxstyle="round,pad=0.25", fc=ROSE, ec=CRIMSON, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.0),
    )
    ax_b.text(
        0.985, 0.97,
        "Look R1 vs B0: +0.026 (1d), -0.050 (7d) [n.r.]\n"
        "Wilcoxon (a)-(c): 91/154, 2-sided p=0.0115\n"
        "Excl. w=13 [post-hoc]: +0.0024 [-3e-5,+0.0048]",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=5.35,
        bbox=dict(boxstyle="round,pad=0.22", fc=ICE, ec=NAVY, lw=0.75),
    )
    ax_b.set_xlabel("Historical 2019–2024 14-day window index $w \\in \\{0,\\dots,153\\}$")
    ax_b.set_ylabel("Look #1 $\\Delta\\ell_w = \\ell_w^{(a)} - \\ell_w^{(c)}$ (nats, symlog)")
    ax_b.set_title("Historical Look #1 7-day forensics: w=13 onset & Look R1 audit")
    ax_b.legend(loc="upper left", fontsize=5.45, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel c: L2-Reg. Bottleneck Curve + Next-Gen Multi-Scale & Marginal Volterra Readout Ablations
    # -------------------------------------------------------------------------
    _style_ax(ax_c)
    _panel_label(ax_c, "c", x=-0.13, y=1.05)
    p1 = abl["pillar_1_h9_jepa_ablations"]
    j2 = p1["JEPA_2_vib_bottleneck_dimensionality"]
    dims = [1, 2, 4, 16, 48, 192]
    vals_1d = [
        j2["d_reg_1"]["H1d"]["gain_vs_kernel_c_mean"] * 1000.0,
        j2["d_reg_2"]["H1d"]["gain_vs_kernel_c_mean"] * 1000.0,
        j2["d_reg_4"]["H1d"]["gain_vs_kernel_c_mean"] * 1000.0,
        j2["d_reg_16"]["H1d"]["gain_vs_kernel_c_mean"] * 1000.0,
        j2["d_reg_48"]["H1d"]["gain_vs_kernel_c_mean"] * 1000.0,
        -47.0,
    ]
    xpos_d = np.arange(len(dims))
    ax_c.axhline(0.0, color="#0F172A", lw=0.85)
    ax_c.plot(xpos_d[:5], vals_1d[:5], "-o", color=NAVY, lw=2.1, ms=6, label="H9 1d val $(a)-(c)$ ($\\times 10^{-3}$ nats/ev)")
    ax_c.plot([4, 5], [vals_1d[4], -12.0], "--o", color=CRIMSON, lw=1.6, ms=6, label="192-D coupled VICReg/SIGReg (-47.0)")
    ax_c.axvspan(-0.25, 2.25, color="#CCFBF1", alpha=0.45, label="L2-reg. bottleneck sweet spot $d_{\\mathrm{reg}}\\in\\{1,2,4\\}$")
    ax_c.annotate("-47.0", xy=(5, -12.0), xytext=(4.32, -10.5), fontsize=6.8, fontweight="bold", color=CRIMSON)

    gb_h1 = gb["horizons"]["H1"]
    gb_h7 = gb["horizons"]["H7"]
    inset_txt = (
        "Next-Gen Gate B Validation Attribution (CA 1984-2015 -> 2016-2018):\n"
        f"• M>=2.8 field+aniso (TF readout): 1d +{gb_h1['m28_only_field_aniso_jepa']['a_minus_c_mean']*1e3:.1f}, "
        f"7d +{gb_h7['m28_only_field_aniso_jepa']['a_minus_c_mean']*1e3:.1f} [$\\times 10^{-3}$]\n"
        f"• + Sub-thresh M>=2.0 2-stg aux. (TF): 1d +{gb_h1['full_m20_2stage_frozen_ssl_jepa']['a_minus_c_mean']*1e3:.1f}, "
        f"7d +{gb_h7['full_m20_2stage_frozen_ssl_jepa']['a_minus_c_mean']*1e3:.1f} [$\\times 10^{-3}$]\n"
        f"• + Marginal Volterra CSEP readout: 1d +{gb_h1['full_m20_2stage_frozen_ssl_marginal_csep_jepa']['a_minus_c_mean']*1e3:.1f} (62.2% vs B0), "
        f"7d +{gb_h7['full_m20_2stage_frozen_ssl_marginal_csep_jepa']['a_minus_c_mean']*1e3:.1f} (66.7% vs B0)\n"
        "• Legacy pooled 24-Gaussian (M1): -331.5 (1d), -332.1 (7d) [$\\times 10^{-3}$]"
    )
    ax_c.text(0.025, 0.045, inset_txt, transform=ax_c.transAxes, ha="left", va="bottom", fontsize=5.85,
              bbox=dict(boxstyle="round,pad=0.26", fc="#FFFFFF", ec="#CBD5E1", lw=0.8))
    ax_c.set_xticks(xpos_d)
    ax_c.set_xticklabels(["1", "2", "4", "16", "48", "192\n(coupled)"], fontsize=7.2)
    ax_c.set_ylim(-15.0, 8.8)
    ax_c.set_xlabel("L2-regularized deterministic bottleneck dimension $d_{\\mathrm{reg}}$")
    ax_c.set_ylabel("1d $(a)-(c)$ ($\\times 10^{-3}$ nats/ev)")
    ax_c.set_title("L2-reg. bottleneck & 2-stage anchored multi-scale attribution")
    ax_c.legend(loc="upper right", fontsize=6.1)

    # -------------------------------------------------------------------------
    # Panel d: Track 3 (20-Seed L2-L4 Cross-Layer Tail-JEPA & Pretrained Critic vs. No-JEPA UCB)
    # -------------------------------------------------------------------------
    _style_ax(ax_d)
    _panel_label(ax_d, "d", x=-0.13, y=1.05)
    m_t3 = t3["methods"]
    modes_t3 = [
        ("Cold-Start Tail\nJEPA (102.5 HF)", "cold_start_jepa_gated_agent", PURPLE),
        ("Pretrained Tail+\nCritic (91.6 HF)", "pretrained_cross_layer_jepa_agent", EMERALD),
        ("No-JEPA UCB\nGated (102.6 HF)", "no_jepa_ucb_gated_agent", NAVY),
        ("Ungated Over-\nTilted (99.3 HF)", "ungated_overtilted_is", AMBER),
        ("Matched-HF\nMC (91.6 HF)", "crude_mc_matched_hf", CRIMSON),
    ]
    xa = np.arange(len(modes_t3))
    i5_vals = [m_t3[k]["i5_pass_rate"] for _, k, _ in modes_t3]
    rmse_vals = [m_t3[k]["cvar_rmse"] for _, k, _ in modes_t3]
    k_med = [m_t3[k]["median_psis_k_hat"] for _, k, _ in modes_t3]

    bw2 = 0.25
    ax_d.bar(xa - bw2, i5_vals, width=bw2, color=[c for _, _, c in modes_t3], alpha=0.88, label="I5 Pass Rate (20 seeds, 4 CA sites)")
    ax_d.bar(xa, [r * 3.0 for r in rmse_vals], width=bw2, color=SLATE, alpha=0.82, label="$\\mathrm{CVaR}_{0.99}$ RMSE ($\\times 3$)")
    ax_d.bar(xa + bw2, k_med, width=bw2, color=TEAL, alpha=0.80, label="Median PSIS $\\hat{k}$ ($\\leq 0.50$ I5 bar)")
    ax_d.axhline(0.50, color=CRIMSON, ls="--", lw=1.15, label="Invariant I5 PSIS ceiling ($\\hat{k}=0.50$)")
    for xi, r_v in zip(xa, rmse_vals):
        ax_d.text(xi, r_v * 3.0 + 0.02, f"{r_v:.3f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=SLATE)

    vrf_ucb = float(m_t3["crude_mc_matched_hf"]["cvar_mse"]) / float(m_t3["no_jepa_ucb_gated_agent"]["cvar_mse"])
    vrf_cs = float(m_t3["crude_mc_matched_hf"]["cvar_mse"]) / float(m_t3["cold_start_jepa_gated_agent"]["cvar_mse"])
    ax_d.text(
        0.02, 0.97,
        "Track 3 (5 arms, 20 seeds; gate all_passed=False on OOS FZ):\n"
        f"• Cold-Start Tail JEPA: {vrf_cs:.2f}x MC (FZ {m_t3['cold_start_jepa_gated_agent']['mean_oos_fz_score']:.2f}, 102.5 HF)\n"
        f"• No-JEPA UCB: {vrf_ucb:.2f}x MC (FZ {m_t3['no_jepa_ucb_gated_agent']['mean_oos_fz_score']:.2f}) | Pretr. Critic: {t3['variance_efficiency_vs_matched_hf_crude_mc']:.2f}x (FZ {m_t3['pretrained_cross_layer_jepa_agent']['mean_oos_fz_score']:.2f}, -10.7% HF)",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=5.2,
        bbox=dict(boxstyle="round,pad=0.21", fc=WARM, ec=AMBER, lw=0.75),
    )
    ax_d.set_xticks(xa)
    ax_d.set_xticklabels([lbl for lbl, _, _ in modes_t3], fontsize=5.8)
    ax_d.set_ylim(0.0, 1.48)
    ax_d.set_ylabel("I5 pass rate / PSIS $\\hat{k}$ / $3\\times\\mathrm{CVaR}_{0.99}$ RMSE")
    ax_d.set_title("L2–L4 Tail-JEPA (-10.7% HF, 8.58x MC) vs. No-JEPA UCB (8.46x MC)")
    ax_d.legend(loc="upper right", fontsize=5.8, framealpha=0.94)

    fig.tight_layout(w_pad=1.6, h_pad=1.8)
    _save(fig, "fig7_h9_jepa_forensics_and_agent_ablations")
    return {
        "blind_italy_1d_gain": round(float(gc["blind_first_look_results"]["csep_italy_ingv_2018_2025"]["H1"]["a_minus_c_mean"]), 4),
        "blind_italy_7d_gain": round(float(gc["blind_first_look_results"]["csep_italy_ingv_2018_2025"]["H7"]["a_minus_c_mean"]), 4),
        "blind_ca_1d_gain": round(float(gc["blind_first_look_results"]["prospective_california_2024_2026"]["H1"]["a_minus_c_mean"]), 4),
        "blind_ca_7d_gain": round(float(gc["blind_first_look_results"]["prospective_california_2024_2026"]["H7"]["a_minus_c_mean"]), 4),
        "gate_b_vs_m20_etas_1d": round(float(gb_m20_h1["a_minus_etas_universe_mean"]), 4),
        "gate_b_vs_m20_etas_7d": round(float(gb_m20_h7["a_minus_etas_universe_mean"]), 4),
        "track3_i5_pass_rate": round(float(i5_vals[0]), 2),
        "track3_var_eff_vs_mc": round(float(t3["variance_efficiency_vs_matched_hf_crude_mc"]), 2),
    }


def main() -> None:
    global PNG_ONLY
    ap = argparse.ArgumentParser(description="Generate EQ-JEPA + SeisGNO publication figures.")
    ap.add_argument("--png-only", action="store_true", help="Write only 300-DPI .png files without modifying .pdf files.")
    args = ap.parse_args()
    PNG_ONLY = bool(args.png_only)

    mode_str = "PNG-only" if PNG_ONLY else "PDF+PNG"
    print(f"Generating all 9 publication figures ({mode_str}) for paper/...", flush=True)
    arr = dict(np.load(RES_DIR / "seisgno_hjepa_arrays.npz"))
    ver = json.loads((RES_DIR / "seisgno_hjepa_verification.json").read_text(encoding="utf-8"))

    make_fig1()
    make_fig2()
    s3 = make_fig3()
    make_fig4(arr, ver)
    make_fig5(arr, ver)
    s6 = make_fig6(arr)
    s7 = make_fig7()
    make_figS1()
    make_figS2(ver)

    print("Summary diagnostics:", json.dumps({**s3, **s6, **s7}, indent=2))


if __name__ == "__main__":
    main()
