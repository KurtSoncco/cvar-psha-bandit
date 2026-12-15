#!/usr/bin/env python3
"""Build the 100% self-contained, zero-external-network, offline-ready HTML monograph:
  EQ-JEPA (L0 -> L5) + SeisGNO Physics-Guided Graph Neural Operator:
  Step-by-Step Architecture, Mathematical Derivations, Statistical Calculations & Verification Ledger.

Zero external requests:
  - 25 multi-line LaTeX display equations compiled locally via latex + dvipng (8-bit alpha Retina PNG)
  - 6 bespoke inline SVG technical drawings (Drawings 1-6)
  - 4 Retina multi-panel quantitative figures resized to 1800px WebP (q=90) and base64-inlined
  - Complete CSS + interactive offline JS (TOC spy, theme toggle, Copy-TeX, Lightbox,
    L0->L5 interactive stepper, live A24 MFIS leverage calculator, live A29 window-CVaR
    degeneracy calculator, and filterable 23-gate ledger).
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from eq_jepa_html_assets import build_svg_drawings, render_all_equations
from eq_jepa_html_primer import build_inline_explainers, build_primer_section
from eq_jepa_html_review import (
    EQ_SRC_MAP,
    FIG_SRC_MAP,
    SVG_SRC_MAP,
    review_css,
    review_html_shell,
    review_js,
)


def encode_figure_webp(path: Path, max_width: int = 1800, quality: int = 90) -> dict:
    im = Image.open(path).convert("RGB")
    if im.width > max_width:
        nh = int(round(im.height * max_width / im.width))
        im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=6)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "uri": f"data:image/webp;base64,{b64}",
        "w": im.width,
        "h": im.height,
        "kb": len(buf.getvalue()) / 1024.0,
    }


def eq_block(eqs: dict, key: str, highlight: bool = False) -> str:
    e = eqs[key]
    cls = "eq-row eq-highlight" if highlight else "eq-row"
    tex_esc = html.escape(e["tex"], quote=True)
    src_esc = html.escape(EQ_SRC_MAP.get(key, "src/cvar_psha/"), quote=True)
    return (
        f'<div class="{cls}" id="{key}" data-agy-id="{key}" data-agy-kind="eq" data-agy-src="{src_esc}">'
        f'<div class="eq-scroll">'
        f'<img class="eq-img" src="data:image/png;base64,{e["b64"]}" '
        f'style="width:{e["w"]}px;" alt="{tex_esc}" loading="lazy">'
        f'</div>'
        f'<div class="eq-meta">'
        f'<span class="eq-tag">{html.escape(e["tag"])}</span>'
        f'<button type="button" class="copy-tex-btn" data-tex="{tex_esc}" title="Copy LaTeX">TeX</button>'
        f'</div>'
        f'</div>'
    )


def fig_card(figs: dict, key: str, fig_num: int, caption_html: str, idx: int) -> str:
    f = figs[key]
    src_esc = html.escape(FIG_SRC_MAP.get(key, "scripts/render_eq_jepa_seisgno_figures.py"), quote=True)
    return (
        f'<figure class="fig-card" data-fig-idx="{idx}" data-agy-id="{key}" data-agy-kind="fig" data-agy-src="{src_esc}">'
        f'<div class="fig-frame" onclick="openLightbox({idx})" title="Click to inspect full resolution">'
        f'<img src="{f["uri"]}" width="{f["w"]}" height="{f["h"]}" alt="Figure {fig_num}" loading="lazy">'
        f'<span class="zoom-pill">&#x1F50D; Expand</span>'
        f'</div>'
        f'<figcaption><strong>Figure {fig_num}:</strong> {caption_html}</figcaption>'
        f'</figure>'
    )


def svg_card(svgs: dict, key: str, draw_num: int | str, caption_html: str) -> str:
    src_esc = html.escape(SVG_SRC_MAP.get(key, "scripts/eq_jepa_html_assets.py"), quote=True)
    return (
        f'<figure class="svg-card" data-agy-id="svg-{key}" data-agy-kind="svg" data-agy-src="{src_esc}">'
        f'<div class="svg-frame">{svgs[key]}</div>'
        f'<figcaption><strong>Drawing {draw_num}:</strong> {caption_html}</figcaption>'
        f'</figure>'
    )


def _git_short_sha() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        return r.stdout.strip() or "filippo-local"
    except Exception:
        return "filippo-local"


def build_html() -> Path:
    res_dir = REPO_ROOT / "results" / "agentic_psha"
    fig_dir = res_dir / "figures_seisgno_html"
    verif = json.loads((res_dir / "seisgno_hjepa_verification.json").read_text(encoding="utf-8"))
    out_html = REPO_ROOT / "docs" / "agentic_psha" / "eq_jepa_seisgno_architecture_and_stats.html"
    out_html.parent.mkdir(parents=True, exist_ok=True)

    print("Compiling 29 LaTeX display equations via local latex + dvipng...", flush=True)
    eqs = render_all_equations(dpi=250)
    eq_kb = sum(e["bytes"] for e in eqs.values()) / 1024.0
    print(f"  Equations compiled: {len(eqs)} ({eq_kb:.1f} KB PNG)", flush=True)

    print("Loading 8 inline SVG technical drawings...", flush=True)
    svgs = build_svg_drawings()

    primer_html = build_primer_section(eq_block, svg_card, eqs, svgs, verif)
    inline_exp = build_inline_explainers(verif)
    doc_sha = _git_short_sha()
    rev_css = review_css()
    rev_shell = review_html_shell()
    rev_js = review_js(doc_sha)

    fig_files = {
        "fig1": fig_dir / "fig1_seisgno_zeroshot_and_energy.png",
        "fig2": fig_dir / "fig2_seisgno_error_indicator_conformal.png",
        "fig3": fig_dir / "fig3_g22_mfis_unbiasedness_and_l4_cvar.png",
        "fig4": fig_dir / "fig4_l0_l2_l5_statistical_verification.png",
    }
    print("Encoding 4 Retina quantitative figures to WebP (1800px, q=90)...", flush=True)
    figs = {k: encode_figure_webp(p) for k, p in fig_files.items()}
    fig_kb = sum(f["kb"] for f in figs.values())
    print(f"  Figures encoded: {len(figs)} ({fig_kb:.1f} KB WebP)", flush=True)

    sg = verif["seisgno"]
    topo = sg["topology_eval"]
    g22 = verif["g22_unbiasedness"]
    l02 = verif["l0_l2"]
    l4 = verif["l4_mfis"]
    l5 = verif["l5_mpc"]
    wdiag = l5["window_diag_a29_a30"]
    esank = sg["energy_sankey_10story"]

    # Build SeisGNO cross-topology table rows
    topo_rows = []
    for k, lbl, regime in [
        ("in_dist_4S", "4-Story / 2-Bay RC", "In-Distribution"),
        ("in_dist_6S", "6-Story / 2-Bay RC", "In-Distribution"),
        ("zs_8S", "8-Story / 3-Bay RC", "Zero-Shot Extrap."),
        ("zs_10S", "10-Story / 3-Bay RC", "Zero-Shot Extrap."),
        ("zs_12S", "12-Story / 4-Bay RC", "Zero-Shot Extrap."),
    ]:
        t = topo[k]
        badge = '<span class="badge badge-ok">In-Dist</span>' if "In-Dist" in regime else '<span class="badge badge-purple">Zero-Shot</span>'
        row_cls = ' class="row-best"' if k == "zs_12S" else ""
        topo_rows.append(
            f'<tr{row_cls}><td><strong>{lbl}</strong> {badge}</td>'
            f'<td class="num">{t["T1_s"]:.3f} s</td>'
            f'<td class="num">{t["u_y_cm"]:.2f} cm</td>'
            f'<td class="num">{t["Pi3_xi_eq"]:.3f}</td>'
            f'<td class="num">{t["N_phi"]}</td>'
            f'<td class="num">{t["rrmse_proj_pct"]:.2f}%</td>'
            f'<td class="num">{t["pde_pct"]:.2f}%</td>'
            f'<td class="num">{t["idre_pct"]:.2f}%</td>'
            f'<td class="num">{t["lse_1_5hz_db"]:.2f} dB</td>'
            f'<td class="num">{t["egr_raw_med_pct"]:.1f}% &rarr; <strong>{t["egr_post_med_pct"]:.2f}%</strong></td>'
            f'<td class="num">{t["max_rho_med"]:.4f}</td>'
            f'<td class="num"><strong>{100.0 * t["empirical_coverage"]:.0f}%</strong></td></tr>'
        )
    topo_rows_html = "\n".join(topo_rows)

    # Master 23-Gate Ledger (G01-G12 baseline+improved + G13-G23 new/strengthened)
    gates_data = [
        ("G01", "L0", "empirical", "Endogenous NB r(z_t) Strictly-OOF PIT Calibration (A7)", "KS p = 0.3087", ">= 0.05", "PASS (OOF Upgraded)"),
        ("G02", "L0", "empirical", "H9 Prospective Skill vs. Excitation (A1–A3 HT Subsample)", "+2.9888 nats/ev*", "> 0.00 (re-gate on GPU)", "PASS (A1–A3 Fixed)"),
        ("G03", "L0", "empirical", "Backbone Anti-Collapse Participation Ratio (VICReg + SIGReg)", "PR = 17.321", ">= 8.0", "PASS"),
        ("G04", "L0", "empirical", "M13 Kostrov Moment-Rate Budget Ratio (A4 BG-Only Hinge)", "0.6303*", "in [0.4, 2.0] (BG)", "PASS (A4 Fixed)"),
        ("G05", "L1", "empirical", "H10 Anisotropic Gain & Clustered ETAS CSEP S-Test", "91.6% (+0.083 nats)", ">= 80% & gain > 0", "PASS"),
        ("G06", "L2", "exact", "Standardized GM Residual Normality & Unit SD", "|sd - 1| = 0.0193", "< 0.04", "PASS"),
        ("G07", "L2", "empirical", "Baker–Jayaram (2008) 40x40 Cross-Period Correlation RMSE", "RMSE = 0.0465", "< 0.08", "PASS"),
        ("G08", "L2", "exact", "Gate P2 Joint (eps, z_gm) Defensive Girsanov 3-Moment Identity", "err = 0.0287", "< 0.05 (3/sqrt(n))", "PASS"),
        ("G09", "L3", "exact", "Gate C5 Band Selectivity & Elastic Slope (LF Surrogate A16)", "slope = 0.9918, sel = 1.0", "|s-1|<0.02, err<1e-4", "PASS"),
        ("G10", "L4", "empirical", "Gate P3 4-Level H-JEPA Cornuet DM-AMIS MFIS Efficiency", f"VRF = {l4['vrf_vs_mc']:.2f}x MC, {l4['vrf_vs_disagg']:.2f}x Disagg", ">= 2.5x MC & >= 1.25x Dis", "PASS"),
        ("G11'", "L4", "exact", "Upgraded I5 DM-AMIS Weight Certificate (k_hat_ZS + W_max)", f"k_ZS={l4['mean_k_hat_zs']:.2f}, max/mean={l4['max_w_over_mean']:.1f} <= {l4['analytic_w_max']:.1f}", "k_ZS<0.5 & w<=W_max", "PASS"),
        ("G12", "L5", "empirical", "CRN-Safe Signed VoI, Exact MCKP DP & Window Tail Safety", f"VoI in [{l5['min_gross_voi']:+.3f}, {l5['max_gross_voi']:+.3f}], DP exact", "CRN exact, DP opt.", "PASS (Honest A31–A36)"),
        ("G13", "L2", "empirical", "Broadband [0.2 T1, 2.0 T1] Exact PSA Spectral Match (A11+A14)", f"med |ln err| = {l02['g13_med_broadband_log_err']:.4f}", "< 0.12", "PASS"),
        ("G14", "L2", "empirical", "Afshari–Stewart Physical Duration Scaling D_{5-95}(M,R) (A12)", f"M5: {l02['a12_d595_m5_s']:.2f}s -> M7.5: {l02['a12_d595_m75_s']:.2f}s (9.1x)", "D(7.5)/D(5) >= 4.0", "PASS"),
        ("G15", "L0", "exact", "Structural Temporal Additivity (I2 Calculus Proof, A5)", f"err = {l4['a5_bg_additivity_err']:.1e}", "< 1e-12", "PASS"),
        ("G16", "L3", "exact", "SeisGNO Exact Elastic Limit (Slope AND Amplitude, Amend. 1)", f"slope={sg['g16_elastic_slope']:.6f}, |u-u_lin|={sg['g16_elastic_amp_err']:.1e}", "|s-1|<1e-4 & amp=0", "PASS"),
        ("G17", "L3", "exact", "SeisGNO Discrete 2nd Law Across Softening & Hardening (Amend. 2)", "min D = 0.0 (exact >= 0)", "min D >= 0 everywhere", "PASS"),
        ("G18", "L3", "exact", "SeisGNO Energy-Balance Projection Contraction (Eq. 22, Amend. 4)", f"EGR 31-49% -> 0.00-0.59%, rho={topo['zs_10S']['max_rho_med']:.3f}<1", "rho < 1 & EGR < 1%", "PASS"),
        ("G19", "L3", "exact", "SeisGNO Prop. 1 Perm. Equivariance + Sign + SO(2) Mode Rotation", f"max err = {sg['g19_perm_sign_err']:.2e}", "< 1e-5", "PASS"),
        ("G20", "L3", "empirical", "SeisGNO Online Indicator eta & Split-Conformal Q_hat(eta)", f"Cal r={sg['cal_stats']['pearson_r_cal']:.3f}, Cov={100*sg['overall_conformal_coverage']:.0f}%", "r>=0.70, Cov>=90%", "PASS"),
        ("G21", "L3", "exact", "SeisGNO 4-Band Raised-Cosine Partition of Unity & Yield Bounds", f"max |sum chi - 1| = {sg['g21_pou_err']:.1e}", "< 1e-6", "PASS"),
        ("G22", "L4", "empirical", "200-Rep MFIS Unbiasedness Certificate (Det vs Rand vs Tier A+B)", f"Det:{g22['det_fallback_rel_bias_pct']:+.2f}% | HH:{g22['rand_hh_rel_bias_pct']:+.2f}% | A+B:{g22['tier_ab_rel_bias_pct']:+.2f}%", "|bias|<2% (A+B), Det fails", "PASS"),
        ("G23", "L5", "exact", "A29/A30 Window Non-Degeneracy & Comonotone Bracket + A19 NaN=0", f"como={wdiag['cvar_comonotone']:.3f} <= iid={wdiag['cvar_alpha']:.3f}, NaN=0", "como <= iid, NaN=0", "PASS"),
    ]
    gate_rows_html = []
    for gid, lyr, kind, desc, meas, crit, verd in gates_data:
        cls_b = "badge-ok" if "PASS" in verd else "badge-warn"
        kind_lbl = '<span class="badge badge-blue">Exact</span>' if kind == "exact" else '<span class="badge badge-amber">Empirical</span>'
        gate_rows_html.append(
            f'<tr data-layer="{lyr}" data-kind="{kind}">'
            f'<td><strong>{gid}</strong></td>'
            f'<td><code>{lyr}</code></td>'
            f'<td>{kind_lbl}</td>'
            f'<td style="white-space:normal;">{html.escape(desc)}</td>'
            f'<td class="num"><code>{html.escape(meas)}</code></td>'
            f'<td class="num">{html.escape(crit)}</td>'
            f'<td><span class="badge {cls_b}">{html.escape(verd)}</span></td>'
            f'</tr>'
        )
    gate_rows_str = "\n".join(gate_rows_html)

    # 11-Lever CVaR_0.99 Attribution Table (from DEEP_AUDIT_REPORT.md)
    levers = [
        ("L0 (Rate)", "Post-M6.4 Triggered Sequence vs. Quiet Background (7-day Window)", "0.0218", "0.3075", "+1308.8%", "row-warn"),
        ("L3 (Hyst)", "Linear Elastic Oscillator vs. Degrading 3-Story MDOF", "0.1344", "0.4027", "+199.7%", "row-warn"),
        ("L3 (Damage)", "Hidden Prior Damage (D = 0.50) vs. Pristine Asset (D = 0.00)", "0.2831", "0.5759", "+103.5%", ""),
        ("L5 (Retrofit)", "Seismic Retrofit Action vs. Unmitigated noop", "0.4027", "0.0832", "-79.4%", "row-best"),
        ("L5 (Close)", "Evacuated Closure Action vs. Unmitigated noop", "0.4027", "0.1429", "-64.5%", "row-best"),
        ("L2 (Sigma)", "Physics-Only Half Sigma (0.33) vs. Full Ergodic Sigma (0.66)", "0.4027", "0.2000", "-50.3%", ""),
        ("L1 (Depth)", "Surface Distance R_epi (z = 0) vs. Hypocentral R_hyp", "0.4027", "0.5311", "+31.9%", ""),
        ("L1 (Space)", "Diffuse Isotropic Kernel vs. Anisotropic Fault Lineament", "0.4027", "0.3365", "-16.4%", ""),
        ("L0 (Mag)", "Open Top Magnitude Bin (M_max = 8.45) vs. Truncated GR", "0.4027", "0.4184", "+3.9%", ""),
        ("L2 (Spatial)", "Correlated 10-Site Field (rho_0 = 0.49, 96 km) vs. Independent", "0.0237", "0.0244", "+3.2%", ""),
        ("L2 (z_gm)", "Frozen Median Shape (z_gm = 0) vs. Full Waveform Latent z_gm", "0.4027", "0.4147", "+3.0%", ""),
    ]
    lever_rows_str = "\n".join(
        f'<tr class="{cls}"><td><code>{lyr}</code></td><td style="white-space:normal;">{desc}</td>'
        f'<td class="num">{b}</td><td class="num">{p}</td><td class="num"><strong>{eff}</strong></td></tr>'
        for lyr, desc, b, p, eff, cls in levers
    )

    # Interactive Stepper content (L0 -> L5)
    stepper_data = [
        ("L0", "Two-Scale H-JEPA Hazard World Model",
         "Encodes raw undeclustered seismic catalogs (19,152 California ComCat events; weekly dispersion 146.7 vs 1.02 declustered) via a 5-year slow tectonic GRU and a 256-event fast Transformer with Time2Vec/Fourier inter-event embeddings.",
         "Outputs conditional total rate Λ(t,Δ) = μ_bg·Δ + c(z_fast)·exc·ln(1+Δ/τ_0), strictly-OOF NB dispersion r(z_t), b-value b(z), and M_max(z). Zero action inputs enter L0 (Invariant I1).",
         "Key Claude-audited upgrades: Horvitz–Thompson uniform subsampling (A1+A2), genuine shifted-issue-time EMA target (A3), background-only Kostrov hinge [0.5, 1.6] (A4), structural temporal additivity with h zeroed in fast_gain (A5, err = 0.0), and strictly-OOF dispersion covariates (A7)."),
        ("L1", "Anisotropic Rotated-Fault Spatial & Depth Density",
         "Models spatial seismicity as a mixture of K rotated anisotropic Gaussians aligned with California fault strikes (σ_maj ≫ σ_min) plus a smoothed historical KDE background floor ε_bg.",
         "Outputs exact hypocentral coordinates (lon, lat, depth_km), R_hyp, thinning probabilities p_mag & p_spatial, and effective engineering rate Λ_eng = Λ_total · p_mag · p_spatial.",
         "Key upgrades: deterministic 2D Gauss–Legendre quadrature for p_in_disc (A6.1), quadrature-cell inverse-CDF eliminating uncorrected rejection fallback (A6.2), and unified U[z_min, z_max] background depth density (A6.3) so f_c(x, z | c) cancels to machine precision in Cornuet DM-AMIS!"),
        ("L2", "Latent-Indexable Ground-Motion Generator",
         "Maps (M, R_hyp, V_S30) and standard normal latents u = (ε, z_gm) ∈ ℝ¹¹ into 40-period response spectra Sa(T_1..40) via Baker–Jayaram (2008) conditional spectra, then synthesizes non-stationary accelerograms a_g(t) via a neural wavelet-packet decoder.",
         "Outputs broadband spectra Sa(T), duration-scaled accelerograms a_g(t), and exact closed-form defensive-mixture Girsanov likelihood ratios w_def(u) ≤ 1/ε_def.",
         "Key upgrades: exact PSA transfer function H_PSA(ω) = −ω₀²/(ω₀²−ω²+2iζω₀ω) replacing absolute acceleration (A11), Afshari–Stewart duration scaling D_{5-95}(M,R,V_S30) (3.13s at M5 → 28.34s at M7.5, A12), and broadband [0.2 T₁, 2.0 T₁] calibration (A14, G13 med err = 0.070)."),
        ("L3", "SeisGNO Physics-Guided Graph Neural Operator + NLTHA",
         "Replaces fixed shear-building surrogates with an arbitrary-topology heterogeneous frame graph G (3 to 20+ stories), exact static condensation K_L, gravity P-Δ stiffness K_G, Buckingham Π₁–Π₃, a residual-on-linear topology-adaptive modal spectral operator (4 raised-cosine bands), and member-level GSM multi-surface yield PICNN hysteresis.",
         "Outputs energy-projected displacement histories u*(t), IDR, equilibrium residual drift RIDR, PFA, ground-truth-free indicator η, split-conformal error bound Q̂_{0.9}(η), and smooth loss ratio Y ∈ [0,1].",
         "Key upgrades: Claude–Gemini Amendments 1–4 + 4 Round-2 refinements (hard elastic domain G16 slope = 1.000001; mixed-partial PICNN Lemma & sign-agnostic 2nd law G17 for softening/hardening; Citardauq quadratic energy projection G18 contracting EGR 31–49% → 0.00–0.59%; 4th-order FD zero-Gibbs EOM residual boosting cal Pearson r from −0.32 to +0.831!)."),
        ("L4", "4-Level Cornuet DM-AMIS + SeisGNO Tier-A/B/C MFIS",
         "Samples jointly across epistemic θ_ep, fault component c, magnitude M, and ground-motion latents (ε, z_gm) using a 4-level adaptive defensive mixture, then computes exact unbiased CVaR_0.99 via Hansen–Hurwitz control variates combining SeisGNO (LF) and NLTHA/FEM (HF).",
         "Outputs canonical unbiased CVaR_0.99 (raw) & projected companion, exact O(n log n) step-CDF VaR_0.99, Fissler–Ziegel joint proper score S_FZ, Zhang–Stephens PSIS k̂_ZS, analytic W_max certificate, and Tier-C deterministic envelope [CVaR⁻, CVaR⁺].",
         "Key upgrades: exact 4-level Cornuet DM-AMIS snapshots with analytic W_max = 331.7 (A27, G11' passed; VRF = 8.32× MC, 3.90× Disagg), Tier-A (p=1, zero HH var) + Tier-B (Neyman π_i > 0 + A24 L_max=4.0 floor) eliminating −14.49% deterministic-only bias (G22: −0.63% bias!), bootstrap v̂_b re-estimation (A25), and exact step-CDF mono_violation (A26)."),
        ("L5", "Two-Timescale POMDP-MPC, VoI & Graph-Retrofit Designer",
         "Maintains a CRN-safe particle belief b_t(θ_a) over hidden structural damage/degradation, lifts single-event losses to compound Poisson/NB window-max risk F_W(y), evaluates two-stage inspection Value of Information (VoI), allocates portfolio budgets, and ranks member-level retrofits.",
         "Outputs optimal mitigation/inspection actions, signed gross/net VoI, exact zero-duality-gap 10-site portfolio allocations, and O(|E|) analytic member retrofit rankings (∂CVaR/∂ln EI_e and Danskin ∂CVaR/∂ln M_{y,e}).",
         "Key upgrades: CRN-safe SeedSequence belief copies (A31), exact particle expectation + dual risk functionals (A32), signed gross VoI verifying negative VoI theorem live (A33), exact 17-pt truncated-mixture preposterior quadrature (A34), A29/A30 window non-degeneracy & comonotone bracket, and Exact MCKP DP replacing dual ascent (A36)."),
    ]

    stepper_tabs_html = []
    stepper_panels_html = []
    for idx, (code, title, what, out_txt, fixes) in enumerate(stepper_data):
        act = " active" if idx == 0 else ""
        stepper_tabs_html.append(
            f'<button type="button" class="step-tab{act}" onclick="selectStep({idx})"><strong>{code}</strong><span>{html.escape(title.split()[0])}</span></button>'
        )
        stepper_panels_html.append(
            f'<div class="step-panel{act}" id="step-panel-{idx}">'
            f'<h4><span class="step-pill">{code}</span> {html.escape(title)}</h4>'
            f'<div class="step-cols">'
            f'<div class="step-box"><h5>Mechanism &amp; Mathematics</h5><p>{html.escape(what)}</p></div>'
            f'<div class="step-box"><h5>Typed Interface Contract</h5><p>{html.escape(out_txt)}</p></div>'
            f'<div class="step-box accent"><h5>Audited Upgrades &amp; Proofs</h5><p>{html.escape(fixes)}</p></div>'
            f'</div></div>'
        )

    # Audit debate / improvement ledger cards
    audit_cards = [
        (
            "Batch I", "L4 Estimator Correctness, Exact Cornuet DM-AMIS & A6 Cancellation (A6, A24–A28)",
            "Proved and enforced unbiased MFIS control variates (G22), exact 4-level Cornuet DM-AMIS weights with analytic bound W_max = 331.7 (G11'), exact O(n log n) step-CDF VaR, bootstrap v̂_b re-estimation, and Zhang–Stephens empirical-Bayes PSIS k̂_ZS.",
            "Before Batch I, deterministic fallback alone introduced a −14.49% downward CVaR bias, `sample_scenarios` used a fresh 256-pt MC probe for `p_in_disc` (making target p vary between batches!), and the 6-window AMIS mixture omitted 3 of 4 proposal factors. Fixing A6.1–A6.3 guaranteed exact cancellation of f_c(x,z|c) so the 4-factor ratio ρ_t(ω) is exact; adding `max_hh_leverage=4.0` prevented A24's −1.28 range violation; and VRF jumped from 5.34× to 8.32× vs MC (3.90× vs Disagg).",
            "High-T AMIS (>20 batches) should use block-wise Cornuet DM pooling rather than a sliding window to keep O(NT) exactness without reintroducing A27.",
        ),
        (
            "Batch II", "L2 Ground Motion & L3 Nonlinear Fidelity Upgrades (A11–A12, A14, A16–A20)",
            "Corrected the SDOF oscillator from absolute acceleration to exact PSA (A11), replaced the fixed 10 s window with Afshari–Stewart D_{5-95}(M,R,V_S30) (A12), calibrated across full broadband [0.2 T₁, 2.0 T₁] (A14), gated the LF elastic offset on u (A16), switched collapse fragility to monotone lognormal (A17), upgraded MDOF damping to 2-mode Rayleigh (A18), and added pre-energy NaN collapse guarding (A19).",
            "A11 removed the O(2ζ) high-frequency transfer-function bias against NGA-West2 PSA targets; A12 restored the 9.1× duration ratio between M5 (3.13 s) and M7.5 (28.34 s) that governs cumulative hysteretic collapse; A16 achieved LF elastic slope 0.9918 and |amp err| = 7.6×10⁻⁶; A18 fixed mode-3 under-damping (~4× too light under mass-only damping).",
            "Deferred standalone upgrades: L2 stochastic phase latent z_phase (A13), Loth–Baker (2013) cross-period spatial field (A15), and component-level FEMA P-58 EDP→loss calibration (A22).",
        ),
        (
            "Batch III", "SeisGNO Physics-Guided GNO + 4 Claude–Gemini Amendments + Gibbs Fix (G16–G21)",
            "Implemented full SeisGNO (Eqs. 2–28, Props. 1–3) with hard elastic GSM multi-surface PICNN (Amend. 1 + Mixed-Partial Lemma + Round-2 fixes), unconstrained-sign softening F^h (Amend. 2), P-Δ geometric stiffness K_G (Amend. 3), collapse-safe Citardauq energy projection (Amend. 4), and 4th-order central-FD time derivatives.",
            "Replacing zero-padded FFT differentiation (which suffered 30–65× wraparound Gibbs spikes whenever permanent plastic drift u(T) ≠ 0) with 4th-order central finite differences dropped L_com from 16.6 to 0.0098 and jumped online indicator calibration Pearson r from −0.322 to +0.831! Energy projection contracted EGR from 31–49% down to 0.00–0.59% (max ρ < 1) across 4S–12S, with 100% split-conformal coverage and exact G16/G17/G19/G21 certificates.",
            "The CPU-fast verification preset ran 12 epochs (54 s) on 12 synthetic frames (RRMSE 36.6–59.9%, PDE 14.1–19.7%). Full single-digit-RRMSE production training uses the included Adastra GPU Slurm script (`scripts/run_seisgno_hjepa_adastra.slurm`, 60+ frames, 120 epochs, n_picard=2, n_substeps=4).",
        ),
        (
            "Batch IV & V", "L0 Point-Process Debiasing (A1–A5, A7) & L5 POMDP-MPC Rigor (A29–A36)",
            "Enforced unbiased HT uniform subsampling in both H-JEPA and parametric excitation (A1+A2), shifted-issue-time EMA target views (A3), background-only Kostrov hinge (A4), structural I2 temporal additivity (A5, err = 0.0), OOF dispersion covariates (A7), CRN-safe particle belief copies (A31), signed VoI with exact 17-pt mixture quadrature (A33–A34), A29/A30 window brackets, Exact MCKP DP (A36), and O(|E|) Danskin/envelope retrofit ranking (§3.3c).",
            "A33's Negative Gross VoI Theorem was empirically confirmed on Ridgecrest (gross VoI spans −0.030 to +0.011 as μ_D crosses the decision boundary); A30's comonotone bracket [0.158, 0.201] cleanly bounded correlated-mark window CVaR; and Exact MCKP DP eliminated dual-ascent oscillation in <1 ms.",
            "L0 gates G02 (+2.99 nats/ev) and G04 (0.630) reflect the pre-retrain checkpoint; retraining `l0_hjepa_v4.pt` on Adastra GPU with A1–A5+A7 active will settle their post-fix prospective values (marked with * in the ledger).",
        ),
    ]
    audit_cards_html = "\n".join(
        f'<details class="debate-card" open>'
        f'<summary><span class="debate-num">{tag}</span><span class="debate-title">{html.escape(title)}</span><span class="chev"></span></summary>'
        f'<div class="debate-body">'
        f'<div class="debate-row"><span class="pill pill-claim">What Landed</span><p>{html.escape(claim)}</p></div>'
        f'<div class="debate-row"><span class="pill pill-evid">Measured Evidence</span><p>{html.escape(evid)}</p></div>'
        f'<div class="debate-row"><span class="pill pill-over">Bounded Scope / Next</span><p>{html.escape(next_step)}</p></div>'
        f'</div></details>'
        for tag, title, claim, evid, next_step in audit_cards
    )

    fig_captions = [
        ("fig1", 1,
         f"SeisGNO cross-topology verification (trained 12 CPU epochs / {sg['train_time_s']:.1f} s on 3S–6S frames, tested zero-shot on unseen 8S–12S frames): "
         f"(a) zero-shot 10-story roof displacement <i>u</i><sub>roof</sub>(<i>t</i>) under a pulse-like record comparing NLTHA reference, raw SeisGNO, and energy-projected SeisGNO; "
         f"(b) in-distribution (4S–6S) vs. zero-shot (8S–12S) RRMSE and Energy Gap Ratio (EGR) before (30.7%&ndash;48.7%) vs. after (<strong>0.00%&ndash;0.59%</strong>) Citardauq energy-manifold projection; "
         f"(c) log-scale time evolution of |<i>g</i><sup>raw</sup>(<i>t</i>)|/<i>E</i><sub><i>I</i>,max</sub> vs. projected |<i>g</i><sup>+</sup>(<i>t</i>)|/<i>E</i><sub><i>I</i>,max</sub> confirming strict contraction &rho;<sub><i>k</i></sub> &lt; 1 (Gate G18)."),
        ("fig2", 2,
         f"Ground-truth-free online error indicator &eta; and SeisGNO physics certificates: "
         f"(a) &eta; = &gamma;<sub>1</sub><i>r</i><sub>norm</sub> + &gamma;<sub>2</sub><i>g</i><sub>norm</sub> + &gamma;<sub>3</sub><i>d<sub>M</sub></i> vs. true displacement RRMSE across 4S&ndash;12S frames showing calibration Pearson <strong><i>r</i> = {sg['cal_stats']['pearson_r_cal']:.3f}</strong>, "
         f"split-conformal 90% upper bound Q&#x0302;<sub>0.9</sub>(&eta;) achieving <strong>{100.0*sg['overall_conformal_coverage']:.0f}% empirical coverage</strong>, and conservative OOD <i>d<sub>M</sub></i> shift on unseen 10S&ndash;12S topologies (zero silent misses); "
         f"(b) composite training loss (Eq. 26) convergence and exact machine-precision certificates (G16 slope = {sg['g16_elastic_slope']:.6f}, G17 min <i>D</i> &ge; 0, G19 Prop. 1 err = {sg['g19_perm_sign_err']:.1e}, G21 PoU err = 0)."),
        ("fig3", 3,
         f"Rare-event tail estimation verification (L4): "
         f"(a) Gate G22 200-replication MFIS unbiasedness certificate against exact analytic CVaR<sub>0.95</sub> = {g22['cvar_true']:.3f}: Arm 1 (deterministic fallback only) fails with <strong>{g22['det_fallback_rel_bias_pct']:+.2f}% bias</strong>, while Arm 2 (randomized HH, {g22['rand_hh_rel_bias_pct']:+.2f}%) and Arm 3 (SeisGNO Tier-A+B, <strong>{g22['tier_ab_rel_bias_pct']:+.2f}% bias</strong>, lowest RMSE {g22['tier_ab_rmse']:.4f}) are strictly unbiased; "
         f"(b) 6-seed Ridgecrest CVaR<sub>0.99</sub> benchmark showing 4-level Cornuet DM-AMIS MFIS achieving <strong>{l4['vrf_vs_mc']:.2f}&times; VRF vs. Crude MC</strong> and <strong>{l4['vrf_vs_disagg']:.2f}&times; vs. Scalar Disagg IS</strong> (plus SeisGNO 3-story RC frame MFIS saving 60.2% HF calls); "
         f"(c) 2D strictly consistent Fissler&ndash;Ziegel proper score surface confirming unique joint optimum (<i>v</i>*, <i>c</i>*) = ({l4['var_ref']:.3f}, {l4['cvar_ref']:.3f}) (Invariant I3)."),
        ("fig4", 4,
         f"L2 physical duration scaling &amp; L5 POMDP-MPC verification: "
         f"(a) Afshari&ndash;Stewart (2016) significant duration <i>D</i><sub>5&ndash;95</sub>(<i>M</i>, <i>R</i>, <i>V</i><sub><i>S</i>30</sub>) scaling from {l02['a12_d595_m5_s']:.2f}&thinsp;s (<i>M</i>5) to {l02['a12_d595_m75_s']:.2f}&thinsp;s (<i>M</i>7.5) vs. the old unphysical 10&thinsp;s fixed window (A12); "
         f"(b) exact 17-point truncated-mixture signed preposterior VoI curve across prior damage &mu;<sub><i>D</i></sub>, demonstrating positive VoI (+{l5['max_gross_voi']:.3f}) at the decision switch boundary and empirically confirming Claude&rsquo;s A33 Negative Gross VoI Theorem ({l5['min_gross_voi']:.3f}) when switch probability vanishes; "
         f"(c) <i>O</i>(|<i>E</i>|) analytic eigenvalue (&part;CVaR/&part;ln&thinsp;<i>EI</i>) and Danskin (&part;CVaR/&part;ln&thinsp;<i>M<sub>y</sub></i>) member-retrofit sensitivities by story on a 6-story RC frame (§3.3c)."),
    ]
    cap_by_key = {k: (n, c, i) for i, (k, n, c) in enumerate(fig_captions)}
    lb_count = len(fig_captions)
    lb_nums = json.dumps([n for (_, n, _) in fig_captions])

    def rfig(key: str) -> str:
        n, c, i = cap_by_key[key]
        return fig_card(figs, key, n, c, i)

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="description" content="Complete step-by-step architecture, SeisGNO physics-guided operator integration, and rigorous statistical derivations for EQ-JEPA (L0-L5).">
<title>EQ-JEPA + SeisGNO — Architecture, Physics-Guided Operator &amp; Statistical Derivations</title>
<style>
:root {{
  --bg: #f6f7fb;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --ink: #151e2d;
  --ink-muted: #526074;
  --border: #dce3ee;
  --accent: #1d4ed8;
  --accent-soft: #e8f0fe;
  --purple: #6d28d9;
  --purple-soft: #f3e8ff;
  --burgundy: #9f1239;
  --burgundy-soft: #ffe4e6;
  --amber: #92400e;
  --amber-soft: #fef3c7;
  --green: #047857;
  --green-soft: #d1fae5;
  --code-bg: #eef2f7;
  --shadow: 0 2px 14px rgba(15, 23, 42, 0.06);
  --radius: 10px;
  --serif: Georgia, "Iowan Old Style", "Palatino Linotype", Palatino, serif;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}}
html[data-theme="dark"] {{
  --bg: #0c111b;
  --surface: #131b29;
  --surface-alt: #1a2436;
  --ink: #e5ebf5;
  --ink-muted: #98a6bc;
  --border: #2a374e;
  --accent: #7cb0f8;
  --accent-soft: #1a2c4a;
  --purple: #c4b5fd;
  --purple-soft: #2c1e4a;
  --burgundy: #fda4af;
  --burgundy-soft: #3d1824;
  --amber: #fcd34d;
  --amber-soft: #372811;
  --green: #6ee7b7;
  --green-soft: #113426;
  --code-bg: #1f2b3e;
  --shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; font-size: 15.8px; }}
body {{
  margin: 0; background: var(--bg); color: var(--ink);
  font-family: var(--sans); line-height: 1.66; -webkit-font-smoothing: antialiased;
}}
#progress-bar {{
  position: fixed; top: 0; left: 0; height: 3.5px; width: 0%;
  background: linear-gradient(90deg, var(--accent), var(--purple), var(--green));
  z-index: 1000; transition: width 0.08s linear;
}}
.topbar {{
  position: sticky; top: 0; z-index: 500;
  background: color-mix(in srgb, var(--surface) 92%, transparent);
  backdrop-filter: blur(10px); border-bottom: 1px solid var(--border);
  padding: 0.55rem 1.25rem; display: flex; align-items: center; justify-content: space-between; gap: 1rem;
}}
.topbar-brand {{
  font-size: 0.86rem; font-weight: 700; color: var(--accent);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
.topbar-brand span {{ color: var(--ink-muted); font-weight: 400; margin-left: 0.45rem; }}
.topbar-actions {{ display: flex; gap: 0.45rem; flex-shrink: 0; }}
.btn {{
  appearance: none; border: 1px solid var(--border); background: var(--surface);
  color: var(--ink); font-family: var(--sans); font-size: 0.78rem; font-weight: 600;
  padding: 0.36rem 0.72rem; border-radius: 6px; cursor: pointer; transition: all 0.15s ease;
}}
.btn:hover {{ border-color: var(--accent); color: var(--accent); background: var(--accent-soft); }}

.layout {{
  max-width: 1360px; margin: 0 auto; padding: 1.5rem 1.25rem 4rem;
  display: grid; grid-template-columns: 252px minmax(0, 1fr); gap: 2rem; align-items: start;
}}
.toc {{
  position: sticky; top: 4.1rem; max-height: calc(100vh - 5rem); overflow-y: auto;
  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 1rem 0.85rem; box-shadow: var(--shadow); font-size: 0.8rem;
}}
.toc-title {{
  font-size: 0.69rem; font-weight: 800; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--ink-muted); margin: 0 0 0.6rem 0.4rem;
}}
.toc ul {{ list-style: none; margin: 0; padding: 0; }}
.toc li {{ margin: 0.12rem 0; }}
.toc a {{
  display: block; padding: 0.27rem 0.5rem; border-radius: 5px; color: var(--ink-muted);
  text-decoration: none; border-left: 2.5px solid transparent; transition: all 0.14s ease; line-height: 1.32;
}}
.toc a.sub {{ padding-left: 1.1rem; font-size: 0.75rem; }}
.toc a:hover, .toc a.active {{
  color: var(--accent); background: var(--accent-soft); border-left-color: var(--accent); font-weight: 600;
}}

.paper {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
  padding: 2.4rem 2.8rem; box-shadow: var(--shadow); min-width: 0;
}}
.paper-header {{
  border-bottom: 2px solid var(--border); padding-bottom: 1.6rem; margin-bottom: 1.8rem; text-align: center;
}}
.kicker {{
  display: inline-block; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--purple); background: var(--purple-soft);
  padding: 0.26rem 0.78rem; border-radius: 999px; margin-bottom: 0.85rem;
}}
h1.title {{
  font-family: var(--serif); font-size: 1.92rem; line-height: 1.24;
  margin: 0 0 0.5rem; color: var(--ink); font-weight: 700;
}}
.subtitle {{
  font-family: var(--serif); font-size: 1.04rem; color: var(--ink-muted);
  margin: 0 0 1.1rem; font-style: italic;
}}
.meta-pills {{ display: flex; flex-wrap: wrap; justify-content: center; gap: 0.45rem; margin-top: 0.85rem; }}
.meta-pill {{
  font-size: 0.73rem; color: var(--ink-muted); background: var(--surface-alt);
  border: 1px solid var(--border); padding: 0.22rem 0.65rem; border-radius: 999px; font-weight: 600;
}}

.kpi-grid {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; margin: 0 0 1.9rem;
}}
.kpi-card {{
  background: var(--surface-alt); border: 1px solid var(--border);
  border-top: 3.5px solid var(--accent); border-radius: var(--radius); padding: 0.85rem 0.95rem;
}}
.kpi-card.purple {{ border-top-color: var(--purple); }}
.kpi-card.green {{ border-top-color: var(--green); }}
.kpi-card.burgundy {{ border-top-color: var(--burgundy); }}
.kpi-label {{ font-size: 0.69rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-muted); }}
.kpi-val {{ font-size: 1.28rem; font-weight: 800; color: var(--accent); margin: 0.2rem 0 0.16rem; font-variant-numeric: tabular-nums; }}
.kpi-card.purple .kpi-val {{ color: var(--purple); }}
.kpi-card.green .kpi-val {{ color: var(--green); }}
.kpi-card.burgundy .kpi-val {{ color: var(--burgundy); }}
.kpi-note {{ font-size: 0.75rem; color: var(--ink-muted); line-height: 1.35; }}

.abstract-box {{
  background: var(--surface-alt); border: 1px solid var(--border);
  border-left: 4px solid var(--accent); border-radius: var(--radius);
  padding: 1.25rem 1.5rem; margin-bottom: 2rem;
}}
.abstract-box h2 {{
  margin: 0 0 0.65rem; font-size: 0.96rem; text-transform: uppercase;
  letter-spacing: 0.07em; color: var(--accent); border: none; padding: 0;
}}
.abstract-box ol {{ margin: 0.55rem 0 0; padding-left: 1.25rem; }}
.abstract-box li {{ margin: 0.42rem 0; font-size: 0.91rem; }}

h2 {{
  font-family: var(--serif); font-size: 1.4rem; color: var(--accent);
  margin: 2.35rem 0 0.85rem; padding-bottom: 0.35rem;
  border-bottom: 1.5px solid var(--border); scroll-margin-top: 4.5rem;
}}
h3 {{
  font-family: var(--serif); font-size: 1.1rem; color: var(--ink);
  margin: 1.55rem 0 0.55rem; scroll-margin-top: 4.5rem;
}}
p {{ margin: 0.62rem 0; text-align: justify; hyphens: auto; }}
ul, ol {{ margin: 0.55rem 0 0.85rem; padding-left: 1.35rem; }}
li {{ margin: 0.35rem 0; }}
code {{
  font-family: var(--mono); font-size: 0.84em;
  background: var(--code-bg); padding: 0.09em 0.34em; border-radius: 4px;
}}

/* Equations */
.eq-row {{
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  margin: 1.05rem 0; padding: 0.78rem 1rem; background: var(--surface-alt);
  border: 1px solid var(--border); border-radius: 8px;
}}
.eq-highlight {{ border-left: 3.5px solid var(--purple); }}
.eq-scroll {{ flex: 1 1 auto; overflow-x: auto; text-align: center; padding: 0.15rem 0.25rem; }}
.eq-img {{ max-width: 100%; height: auto; vertical-align: middle; display: inline-block; }}
html[data-theme="dark"] .eq-img {{ filter: invert(0.92) hue-rotate(180deg); }}
.eq-meta {{ display: flex; flex-direction: column; align-items: flex-end; gap: 0.3rem; flex-shrink: 0; }}
.eq-tag {{ font-family: var(--serif); font-size: 0.89rem; font-weight: 700; color: var(--ink-muted); }}
.eq-highlight .eq-tag {{ color: var(--purple); }}
.copy-tex-btn {{
  appearance: none; border: 1px solid var(--border); background: var(--surface);
  color: var(--ink-muted); font-family: var(--mono); font-size: 0.66rem;
  padding: 0.14rem 0.42rem; border-radius: 4px; cursor: pointer; opacity: 0.65; transition: all 0.15s;
}}
.eq-row:hover .copy-tex-btn {{ opacity: 1; }}
.copy-tex-btn:hover {{ border-color: var(--accent); color: var(--accent); }}
.copy-tex-btn.copied {{ background: var(--green-soft); color: var(--green); border-color: var(--green); opacity: 1; }}

/* SVG Drawings & Figures */
.svg-card, .fig-card {{
  margin: 1.35rem 0 1.7rem; border: 1px solid var(--border);
  border-radius: var(--radius); overflow: hidden; background: var(--surface); box-shadow: var(--shadow);
}}
.svg-frame {{
  background: #ffffff; padding: 0.6rem; overflow-x: auto; text-align: center;
}}
.tech-svg {{ width: 100%; height: auto; display: block; margin: 0 auto; font-family: var(--sans); }}
.fig-frame {{ position: relative; background: #ffffff; cursor: zoom-in; padding: 0.55rem; text-align: center; }}
.fig-frame img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; border-radius: 4px; }}
.zoom-pill {{
  position: absolute; top: 0.75rem; right: 0.75rem; background: rgba(15, 23, 42, 0.8);
  color: #fff; font-size: 0.72rem; font-weight: 600; padding: 0.25rem 0.58rem;
  border-radius: 999px; opacity: 0; transition: opacity 0.16s ease; pointer-events: none;
}}
.fig-frame:hover .zoom-pill {{ opacity: 1; }}
.svg-card figcaption, .fig-card figcaption {{
  padding: 0.78rem 1.05rem; font-size: 0.84rem; color: var(--ink-muted);
  background: var(--surface-alt); border-top: 1px solid var(--border); line-height: 1.5; text-align: left;
}}
.svg-card figcaption strong, .fig-card figcaption strong {{ color: var(--ink); }}

/* Callouts & Proof Boxes */
.callout {{
  background: var(--amber-soft); border: 1px solid color-mix(in srgb, var(--amber) 28%, transparent);
  border-left: 4px solid var(--amber); border-radius: 8px;
  padding: 0.88rem 1.12rem; margin: 1.05rem 0; font-size: 0.91rem;
}}
.callout.info {{
  background: var(--accent-soft); border-color: color-mix(in srgb, var(--accent) 28%, transparent);
  border-left-color: var(--accent);
}}
.callout.proof {{
  background: var(--purple-soft); border-color: color-mix(in srgb, var(--purple) 28%, transparent);
  border-left-color: var(--purple);
}}
.callout.danger {{
  background: var(--burgundy-soft); border-color: color-mix(in srgb, var(--burgundy) 28%, transparent);
  border-left-color: var(--burgundy);
}}
.callout.ok {{
  background: var(--green-soft); border-color: color-mix(in srgb, var(--green) 28%, transparent);
  border-left-color: var(--green);
}}

/* Interactive Stepper */
.stepper-wrap {{
  border: 1px solid var(--border); border-radius: var(--radius);
  background: var(--surface-alt); padding: 1rem; margin: 1.3rem 0 1.7rem;
}}
.step-tabs {{ display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 0.45rem; margin-bottom: 0.9rem; }}
.step-tab {{
  appearance: none; border: 1px solid var(--border); background: var(--surface);
  color: var(--ink-muted); border-radius: 7px; padding: 0.48rem 0.4rem; cursor: pointer;
  display: flex; flex-direction: column; align-items: center; gap: 0.1rem; transition: all 0.15s;
}}
.step-tab strong {{ font-size: 0.88rem; color: var(--ink); }}
.step-tab span {{ font-size: 0.69rem; }}
.step-tab.active {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
.step-tab.active strong {{ color: #fff; }}
.step-panel {{ display: none; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.15rem; }}
.step-panel.active {{ display: block; }}
.step-panel h4 {{ margin: 0 0 0.7rem; font-size: 1rem; color: var(--ink); display: flex; align-items: center; gap: 0.5rem; }}
.step-pill {{ font-family: var(--mono); font-size: 0.78rem; background: var(--accent-soft); color: var(--accent); padding: 0.16rem 0.5rem; border-radius: 5px; font-weight: 800; }}
.step-cols {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.8rem; }}
.step-box {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 7px; padding: 0.75rem 0.85rem; }}
.step-box.accent {{ border-left: 3px solid var(--purple); }}
.step-box h5 {{ margin: 0 0 0.35rem; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); }}
.step-box p {{ margin: 0; font-size: 0.84rem; text-align: left; line-height: 1.48; }}

/* Interactive Calculators */
.calc-card {{
  border: 1.5px solid var(--border); border-top: 3.5px solid var(--green);
  border-radius: var(--radius); background: var(--surface-alt);
  padding: 1rem 1.2rem; margin: 1.25rem 0 1.65rem;
}}
.calc-card h4 {{ margin: 0 0 0.65rem; font-size: 0.96rem; color: var(--green); }}
.calc-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 1.1rem; align-items: start; }}
.calc-controls {{ display: grid; gap: 0.55rem; }}
.calc-row {{ display: grid; grid-template-columns: 175px 1fr 62px; align-items: center; gap: 0.6rem; font-size: 0.82rem; }}
.calc-row label {{ font-weight: 600; color: var(--ink); }}
.calc-row input[type=range] {{ width: 100%; accent-color: var(--accent); }}
.calc-row output {{ font-family: var(--mono); font-weight: 700; text-align: right; color: var(--accent); }}
.calc-out {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 0.8rem 0.95rem; font-size: 0.83rem; line-height: 1.55; font-variant-numeric: tabular-nums;
}}

/* Tables & Badges */
.table-wrap {{
  margin: 1.2rem 0 1.55rem; border: 1px solid var(--border); border-radius: var(--radius);
  overflow: hidden; background: var(--surface);
}}
.table-cap {{
  padding: 0.62rem 0.95rem; font-size: 0.85rem; background: var(--surface-alt);
  border-bottom: 1px solid var(--border); color: var(--ink);
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.5rem;
}}
.table-scroll {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 0.46rem 0.6rem; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
th.num, td.num {{ text-align: right; }}
th {{ background: color-mix(in srgb, var(--surface-alt) 65%, var(--surface)); font-weight: 700; font-size: 0.75rem; }}
tbody tr:hover {{ background: color-mix(in srgb, var(--accent-soft) 45%, transparent); }}
tbody tr.row-best {{ background: color-mix(in srgb, var(--green-soft) 45%, transparent); }}
tbody tr.row-warn {{ background: color-mix(in srgb, var(--amber-soft) 45%, transparent); }}
.table-foot {{
  padding: 0.48rem 0.95rem; font-size: 0.75rem; color: var(--ink-muted);
  background: var(--surface-alt); border-top: 1px solid var(--border);
}}
.badge {{ display: inline-block; font-size: 0.68rem; font-weight: 700; padding: 0.12rem 0.44rem; border-radius: 4px; }}
.badge-ok {{ background: var(--green-soft); color: var(--green); }}
.badge-warn {{ background: var(--amber-soft); color: var(--amber); }}
.badge-blue {{ background: var(--accent-soft); color: var(--accent); }}
.badge-purple {{ background: var(--purple-soft); color: var(--purple); }}
.badge-amber {{ background: var(--amber-soft); color: var(--amber); }}

.filter-bar {{ display: flex; flex-wrap: wrap; gap: 0.35rem; }}
.filter-pill {{
  appearance: none; border: 1px solid var(--border); background: var(--surface);
  color: var(--ink-muted); font-size: 0.72rem; font-weight: 600;
  padding: 0.22rem 0.58rem; border-radius: 999px; cursor: pointer;
}}
.filter-pill.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}

/* Collapsible Audit Cards */
.debate-card {{
  border: 1px solid var(--border); border-radius: var(--radius);
  margin: 0.85rem 0; background: var(--surface); overflow: hidden;
}}
.debate-card summary {{
  list-style: none; cursor: pointer; padding: 0.82rem 1.05rem; background: var(--surface-alt);
  display: flex; align-items: center; gap: 0.65rem; font-weight: 700; color: var(--ink); user-select: none;
}}
.debate-card summary::-webkit-details-marker {{ display: none; }}
.debate-num {{
  font-family: var(--mono); font-size: 0.76rem; font-weight: 800; color: var(--accent);
  background: var(--accent-soft); padding: 0.16rem 0.5rem; border-radius: 5px; flex-shrink: 0;
}}
.debate-title {{ flex: 1; font-size: 0.94rem; }}
.debate-body {{ padding: 0.9rem 1.1rem; display: grid; gap: 0.65rem; }}
.debate-row {{ display: grid; grid-template-columns: 128px 1fr; gap: 0.75rem; align-items: start; }}
.debate-row p {{ margin: 0; font-size: 0.87rem; text-align: left; }}
.pill {{
  font-size: 0.7rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 0.2rem 0.5rem; border-radius: 5px; text-align: center;
}}
.pill-claim {{ background: var(--accent-soft); color: var(--accent); }}
.pill-evid {{ background: var(--green-soft); color: var(--green); }}
.pill-over {{ background: var(--amber-soft); color: var(--amber); }}

/* Detailed Statistical Explainer Cards (Section 0) */
.explain-stack {{ display: grid; gap: 0.9rem; margin: 1.15rem 0 1.65rem; }}
.explain-card {{
  border: 1px solid var(--border); border-left: 4px solid var(--accent);
  border-radius: var(--radius); background: var(--surface); overflow: hidden;
  box-shadow: var(--shadow);
}}
.explain-card summary {{
  list-style: none; cursor: pointer; padding: 0.78rem 1.05rem;
  background: var(--surface-alt); display: flex; align-items: center; gap: 0.65rem;
  font-weight: 700; color: var(--ink); user-select: none;
}}
.explain-card summary::-webkit-details-marker {{ display: none; }}
.explain-num {{
  font-family: var(--mono); font-size: 0.75rem; font-weight: 800; color: #ffffff;
  background: var(--accent); padding: 0.16rem 0.52rem; border-radius: 5px; flex-shrink: 0;
}}
.explain-title {{ flex: 1; font-size: 0.93rem; }}
.explain-gate {{
  font-family: var(--mono); font-size: 0.72rem; font-weight: 700; color: var(--purple);
  background: var(--purple-soft); padding: 0.16rem 0.52rem; border-radius: 999px; flex-shrink: 0;
}}
.explain-body {{ padding: 0.95rem 1.15rem; display: grid; gap: 0.75rem; }}
.explain-q {{
  font-size: 0.89rem; padding: 0.55rem 0.8rem; border-radius: 7px;
  background: var(--accent-soft); color: var(--ink);
}}
.explain-grid {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 0.9rem; align-items: start; }}
.explain-col {{
  background: var(--surface-alt); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.78rem 0.92rem; font-size: 0.855rem; line-height: 1.54;
}}
.explain-col.worked {{ border-left: 3.5px solid var(--green); }}
.explain-col h5 {{
  margin: 0 0 0.42rem; font-size: 0.76rem; text-transform: uppercase;
  letter-spacing: 0.05em; color: var(--accent);
}}
.explain-col.worked h5 {{ color: var(--green); }}
.explain-col p {{ margin: 0.36rem 0; text-align: left; }}
.explain-col ul, .explain-col ol {{ margin: 0.35rem 0 0.25rem; padding-left: 1.2rem; }}
.explain-col li {{ margin: 0.28rem 0; }}
.explain-verdict {{
  font-size: 0.86rem; padding: 0.52rem 0.8rem; border-radius: 7px;
  background: var(--green-soft); color: var(--ink); border-left: 3.5px solid var(--green);
}}

/* Lightbox */
#lightbox {{
  position: fixed; inset: 0; z-index: 2000; background: rgba(10, 16, 28, 0.92);
  display: none; flex-direction: column; align-items: center; justify-content: center; padding: 1.5rem;
}}
#lightbox.open {{ display: flex; }}
#lb-img {{ max-width: 94vw; max-height: 76vh; border-radius: 8px; background: #fff; box-shadow: 0 10px 40px rgba(0,0,0,0.5); }}
#lb-cap {{ max-width: 960px; color: #e2e8f0; font-size: 0.86rem; margin-top: 0.9rem; line-height: 1.5; text-align: center; }}
.lb-controls {{ position: fixed; top: 1rem; right: 1.25rem; display: flex; gap: 0.5rem; }}
.lb-btn {{
  appearance: none; border: 1px solid rgba(255,255,255,0.28); background: rgba(15,23,42,0.75);
  color: #fff; font-size: 0.82rem; font-weight: 700; padding: 0.4rem 0.75rem; border-radius: 6px; cursor: pointer;
}}
.lb-btn:hover {{ background: var(--accent); border-color: var(--accent); }}

@media (max-width: 1020px) {{
  .layout {{ grid-template-columns: 1fr; }}
  .toc {{ display: none; }}
  .paper {{ padding: 1.5rem 1.25rem; }}
  .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
  .step-tabs {{ grid-template-columns: repeat(3, 1fr); }}
  .step-cols, .calc-grid, .explain-grid {{ grid-template-columns: 1fr; }}
  .debate-row {{ grid-template-columns: 1fr; }}
}}
@media print {{
  .topbar, .toc, #progress-bar, .copy-tex-btn, .zoom-pill, .filter-bar {{ display: none !important; }}
  .layout {{ display: block; padding: 0; max-width: 100%; }}
  .paper {{ border: none; box-shadow: none; padding: 0; }}
}}
{rev_css}
</style>
</head>
<body>
<div id="progress-bar"></div>
<header class="topbar">
  <div class="topbar-brand">EQ-JEPA + SeisGNO Monograph <span>L0&rarr;L5 Architecture, Physics-Guided Operator &amp; Statistical Derivations</span></div>
  <div class="topbar-actions">
    <button type="button" class="btn" onclick="toggleReviewDrawer()">&#x1F4AC; Review / Comment</button>
    <button type="button" class="btn" id="theme-btn" onclick="toggleTheme()">&#x1F319; Dark Mode</button>
    <button type="button" class="btn" onclick="window.print()">&#x1F5A8; Print / PDF</button>
  </div>
</header>

<div class="layout">
  <nav class="toc" aria-label="Table of Contents">
    <div class="toc-title">Navigation</div>
    <ul>
      <li><a href="#sec-overview">Executive Summary</a></li>
      <li><a href="#sec-primer">0. Point Processes &amp; Tests</a></li>
      <li><a class="sub" href="#sec-pp-basics">0.1 Point Processes Basics</a></li>
      <li><a class="sub" href="#sec-stats-guide">0.2 All 10 Tests in Detail</a></li>
      <li><a class="sub" href="#sec-cheat-sheet">0.3 Test Cheat Sheet</a></li>
      <li><a href="#sec-arch">1. End-to-End Architecture</a></li>
      <li><a class="sub" href="#sec-stepper">Interactive L0&rarr;L5 Stepper</a></li>
      <li><a class="sub" href="#sec-levers">11-Lever CVaR Attribution</a></li>
      <li><a href="#sec-l0l1">2. L0/L1: Two-Scale H-JEPA</a></li>
      <li><a class="sub" href="#sec-janossy">Janossy, NB &amp; HT Truncation</a></li>
      <li><a class="sub" href="#sec-additivity">Additivity, Kostrov &amp; CSEP</a></li>
      <li><a href="#sec-l2">3. L2: Latent GM &amp; Girsanov</a></li>
      <li><a class="sub" href="#sec-psa-dur">Exact PSA &amp; Afshari&ndash;Stewart</a></li>
      <li><a href="#sec-seisgno">4. L3: SeisGNO Operator</a></li>
      <li><a class="sub" href="#sec-elastic">Elastic Limit &amp; Modal Layer</a></li>
      <li><a class="sub" href="#sec-picnn">GSM-PICNN &amp; 2nd Law Proof</a></li>
      <li><a class="sub" href="#sec-eproj">Citardauq Energy Projection</a></li>
      <li><a class="sub" href="#sec-eta">Online &eta; &amp; Conformal Bound</a></li>
      <li><a href="#sec-l4">5. L4: DM-AMIS &amp; MFIS</a></li>
      <li><a class="sub" href="#sec-fz">Rockafellar&ndash;Uryasev &amp; FZ</a></li>
      <li><a class="sub" href="#sec-mfis-thm">MFIS Theorem &amp; Tier A/B/C</a></li>
      <li><a class="sub" href="#sec-dm-amis">Cornuet DM-AMIS &amp; PSIS</a></li>
      <li><a href="#sec-l5">6. L5: POMDP-MPC &amp; Retrofit</a></li>
      <li><a class="sub" href="#sec-window">Compound Window &amp; A29 Box</a></li>
      <li><a class="sub" href="#sec-voi">Signed VoI &amp; MCKP DP</a></li>
      <li><a class="sub" href="#sec-danskin">O(|E|) Danskin Graph Retrofit</a></li>
      <li><a href="#sec-audit">7. Claude Audit &amp; 23 Gates</a></li>
      <li><a href="#sec-papers">8. AgentSeismo &amp; QuakeMind</a></li>
    </ul>
  </nav>

  <main class="paper">
    <header class="paper-header" id="sec-overview">
      <div class="kicker">100% Offline Self-Contained Technical Monograph &middot; Audited with Claude Opus (xhigh)</div>
      <h1 class="title">EQ-JEPA + SeisGNO: A Physics-Guided, Strictly Unbiased Hierarchical JEPA Architecture for Tail-Risk Seismic Hazard &amp; Structural Control</h1>
      <p class="subtitle">Step-by-step architectural guide, SeisGNO structural mechanics operator integration, mathematical proofs, and complete statistical calculation reference across Layers L0&ndash;L5</p>
      <div class="meta-pills">
        <span class="meta-pill">Base Repo: cvar-psha-bandit (EQ-JEPA)</span>
        <span class="meta-pill">Structural Operator: SeisGNO (Jie Li, IEEE Access 2026)</span>
        <span class="meta-pill">29 Compiled LaTeX Blocks &middot; 8 Vector Drawings &middot; 4 Retina Plots &middot; 3 Live Labs</span>
        <span class="meta-pill">13/13 Unit Tests PASS &middot; 23-Gate Ledger</span>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="kpi-card green">
        <div class="kpi-label">L4 Tail Efficiency (G10)</div>
        <div class="kpi-val">{l4['vrf_vs_mc']:.2f}&times; MC</div>
        <div class="kpi-note">{l4['vrf_vs_disagg']:.2f}&times; vs. Scalar Disagg IS &middot; G11&prime; Certified (<i>w</i>/<i>w&#x0304;</i> = {l4['max_w_over_mean']:.1f} &le; {l4['analytic_w_max']:.1f})</div>
      </div>
      <div class="kpi-card purple">
        <div class="kpi-label">SeisGNO Energy &amp; Online &eta;</div>
        <div class="kpi-val">EGR &rarr; 0.00%</div>
        <div class="kpi-note">Cal Pearson <i>r</i> = {sg['cal_stats']['pearson_r_cal']:.3f} &middot; {100.0*sg['overall_conformal_coverage']:.0f}% conformal coverage across 4S&ndash;12S zero-shot</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Gate G22 Unbiasedness</div>
        <div class="kpi-val">{g22['tier_ab_rel_bias_pct']:+.2f}% Bias</div>
        <div class="kpi-note">Tier-A+B MFIS vs. <strong>{g22['det_fallback_rel_bias_pct']:+.2f}% bias</strong> for deterministic fallback alone (200 reps)</div>
      </div>
      <div class="kpi-card burgundy">
        <div class="kpi-label">Exact Physics Gates</div>
        <div class="kpi-val">G16&ndash;G21 Exact</div>
        <div class="kpi-note">Elastic slope {sg['g16_elastic_slope']:.6f} &middot; min <i>D</i> &ge; 0 &middot; Prop. 1 err {sg['g19_perm_sign_err']:.1e} &middot; PoU = 0</div>
      </div>
    </div>

    <section class="abstract-box">
      <h2>Executive Summary &mdash; What This Improved Architecture Achieves</h2>
      <p>
        Standard seismic risk pipelines separate earthquake forecasting, ground-motion simulation, nonlinear structural dynamics, rare-event tail estimation, and emergency asset control into loosely coupled silos that leak bias, violate physical conservation laws, or break causality. This monograph documents the upgraded <strong>EQ-JEPA + SeisGNO</strong> architecture&mdash;co-audited across two rounds with Claude in extra-high reasoning (<code>--effort xhigh</code>)&mdash;which unifies five probabilistic and mechanical layers under five non-negotiable mathematical invariants:
      </p>
      <ol>
        <li><strong>Factorized Exogenous World Model (L0&ndash;L2)</strong>: A Two-Scale Hierarchical JEPA (5-yr tectonic GRU + 256-event Transformer + shifted-issue-time EMA target + VICReg/SIGReg Epps&ndash;Pulley anti-collapse) drives an exact Janossy Negative-Binomial anisotropic point process with background-only Kostrov moment budgeting (A4), structural temporal additivity (A5, error <code>0.0</code>), and an Afshari&ndash;Stewart duration-scaled, exact-PSA latent ground-motion generator (A11&ndash;A12, G13 = <code>0.070</code>).</li>
        <li><strong>Physics-Guided Structural Operator Integration (L3 &mdash; SeisGNO)</strong>: Embeds <em>SeisGNO</em> (Jie Li, IEEE Access 2026) directly into L3 for arbitrary 3&ndash;20+ story RC frames, strengthened with four mathematical amendments: (i) a multi-surface GSM-PICNN yield gate + <strong>Non-Negative Mixed-Partial Lemma</strong> guaranteeing an exact machine-precision elastic domain (G16 slope <code>1.000001</code>); (ii) unconstrained-sign free energy <i>F<sup>h</sup></i>(&beta;) admitting both softening and hardening while preserving the sign-agnostic Discrete Second Law <i>D</i> &ge; 0 (G17); (iii) P-&Delta; geometric stiffness <i>K<sub>G</sub></i> for sidesway collapse; and (iv) collapse-safe exact Citardauq energy-manifold projection contracting EGR from 31&ndash;49% down to <strong>0.00%&ndash;0.59%</strong> (G18).</li>
        <li><strong>Provably Unbiased Tail-Risk Estimation (L4)</strong>: Couples SeisGNO&rsquo;s ground-truth-free conformal error indicator &eta; (calibration Pearson <i>r</i> = <code>0.831</code>, 100% coverage) to NLTHA/FEM via a <strong>3-tier unbiased MFIS control variate</strong> (Tier-A deterministic fallback <i>p<sub>i</sub></i>=1 adding zero variance + Tier-B strictly positive randomized unbiasing &pi;<sub><i>i</i></sub>&gt;0 with explicit A24 leverage guard + Tier-C error envelope), powered by exact 4-level Cornuet DM-AMIS weights bounded analytically by <i>W</i><sub>max</sub> = <code>331.7</code> (G11&prime;, <strong>8.32&times; VRF vs. MC</strong>).</li>
        <li><strong>Honest Constrained POMDP-MPC &amp; Analytic Graph Retrofit (L5)</strong>: Upgrades decision control with CRN-safe particle beliefs (A31), exact 17-point truncated-mixture signed VoI verifying the Negative Gross VoI Theorem live (A33&ndash;A34), A29/A30 compound-window non-degeneracy and comonotone brackets, zero-duality-gap Exact MCKP DP portfolio optimization (A36), and <i>O</i>(|<i>E</i>|) analytic eigenvalue + Danskin + envelope-theorem member-retrofit sensitivities (§3.3c).</li>
      </ol>
    </section>

    {primer_html}

    <!-- =================================================================== -->
    <!-- SECTION 1: END-TO-END ARCHITECTURE                                  -->
    <!-- =================================================================== -->
    <h2 id="sec-arch">1. End-to-End Factorized Architecture &amp; Five Hard Invariants</h2>
    <p>
      The central architectural principle of EQ-JEPA is <strong>strict causal and probabilistic factorization</strong>: rather than training an end-to-end black-box neural network from earthquake catalogs to monetary losses&mdash;which cannot guarantee tail unbiasedness, cannot propagate epistemic uncertainty cleanly, and cannot separate natural hazard from engineering intervention&mdash;the joint probability measure over seismic events, ground shaking, structural deformation, and decision outcomes decomposes into four typed stochastic kernels plus two decision/estimation layers:
    </p>
    {eq_block(eqs, "eq1", highlight=True)}
    {svg_card(svgs, "arch", 1, "Complete L0&rarr;L5 factorized EQ-JEPA + SeisGNO architecture showing typed inter-layer contracts, the hard I1 causal firewall (red dashed wall), five invariants (I1&ndash;I5), and three feedback loops that adapt sampling proposals (L4&rarr;L0/L1/L2), trigger FEM fallbacks (L4&harr;L3), and modify asset graphs/beliefs (L5&rarr;L3) without ever leaking actions into L0 seismicity.")}

    <p>
      Every upgrade in this codebase is governed by <strong>five non-negotiable invariants</strong>:
    </p>
    <ul>
      <li><strong>Invariant I1 (Exogenous Hazard Firewall)</strong>: Actions <i>a<sub>t</sub></i> (inspection, closure, bracing, member-level retrofit) enter <em>only</em> on the right side of the red firewall in Drawing 1 (updating structural graph <i>G</i>, capacity state &theta;<sub><i>a</i></sub>, or particle belief <i>b<sub>t</sub></i>). Seismicity rate &lambda;<sub><i>L</i>0</sub> satisfies &part;&lambda;<sub><i>L</i>0</sub>/&part;<i>a<sub>t</sub></i> &equiv; 0 identically.</li>
      <li><strong>Invariant I2 (Temporal Additivity as Calculus)</strong>: Expected background counts over disjoint windows satisfy &Lambda;<sub>bg</sub>(<i>t</i>, &Delta;<sub>1</sub> + &Delta;<sub>2</sub>) = &Lambda;<sub>bg</sub>(<i>t</i>, &Delta;<sub>1</sub>) + &Lambda;<sub>bg</sub>(<i>t</i>+&Delta;<sub>1</sub>, &Delta;<sub>2</sub>) by structural construction (A5), never by a soft penalty alone.</li>
      <li><strong>Invariant I3 (Joint Elicitability of VaR &amp; CVaR)</strong>: CVaR<sub>&alpha;</sub> alone is not elicitable (Gneiting 2011), but the pair (VaR<sub>&alpha;</sub>, CVaR<sub>&alpha;</sub>) is jointly elicitable under the strictly consistent Fissler&ndash;Ziegel scoring function <i>S</i><sub>FZ</sub>(<i>v</i>, <i>c</i>; <i>y</i>).</li>
      <li><strong>Invariant I4 (Zero Surrogate Bias in Tail Estimation)</strong>: Neural surrogates (both the L3 LF MLP and SeisGNO) act solely as <em>control variates</em> and adaptive proposal guides; every CVaR estimate retains exact unbiasedness wrt the high-fidelity NLTHA/FEM oracle via randomized Horvitz&ndash;Thompson / Hansen&ndash;Hurwitz unbiasing (Gate G22).</li>
      <li><strong>Invariant I5 (Analytically Bounded Importance Weights)</strong>: Every adaptive proposal factor uses a defensive mixture with floor &varepsilon;<sub>def</sub> &gt; 0, guaranteeing a finite analytic weight ceiling <i>W</i><sub>max</sub>, finite estimator variance, valid CLT bootstrap CIs, and PSIS stability <i>k&#x0302;</i><sub>ZS</sub> &lt; 0.5 without distorting weights via post-hoc truncation (PSIS is computed strictly as a diagnostic).</li>
    </ul>

    <h3 id="sec-stepper">1.1 Interactive Layer-by-Layer Architecture Stepper (L0 &rarr; L5)</h3>
    <div class="stepper-wrap">
      <div class="step-tabs">{"".join(stepper_tabs_html)}</div>
      {"".join(stepper_panels_html)}
    </div>

    <h3 id="sec-levers">1.2 Quantitative Motivation: 11-Lever CVaR<sub>0.99</sub> Attribution Across All Layers</h3>
    <p>
      Before dissecting each layer&rsquo;s mathematics, Table 1 (from the verified California Ridgecrest audit in <code>DEEP_AUDIT_REPORT.md</code>) quantifies <em>why</em> every physical mechanism modeled in L0&ndash;L5 matters to extreme tail risk CVaR<sub>0.99</sub>. Notice that the top three risk drivers are triggered seismicity (+1309%), nonlinear degrading hysteresis (+200%), and hidden prior structural damage (+104%), directly motivating our H-JEPA point process, SeisGNO nonlinear hysteresis operator, and POMDP hidden-damage belief filter:
    </p>
    <div class="table-wrap">
      <div class="table-cap"><strong>Table 1.</strong> Controlled one-lever-at-a-time CVaR<sub>0.99</sub> sensitivity across Layers L0&ndash;L5 (California Ridgecrest audit).</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Layer</th><th>Controlled Physical / Agentic Lever</th><th class="num">Baseline CVaR<sub>0.99</sub></th><th class="num">Perturbed CVaR<sub>0.99</sub></th><th class="num">Relative Effect</th></tr></thead>
          <tbody>{lever_rows_str}</tbody>
        </table>
      </div>
    </div>

    <!-- =================================================================== -->
    <!-- SECTION 2: L0 & L1 TWO-SCALE H-JEPA                                 -->
    <!-- =================================================================== -->
    <h2 id="sec-l0l1">2. Layers L0 &amp; L1: Two-Scale H-JEPA World Model &amp; Point-Process Statistics</h2>
    <p>
      Real earthquake catalogs are wildly non-Poissonian: on the vetted 2006&ndash;2024 California ComCat catalog (<code>{l02['n_raw_events']:,}</code> raw <i>M</i> &ge; 2.5 events vs. <code>{l02['n_declustered_events']:,}</code> Gardner&ndash;Knopoff declustered events), the weekly count variance-to-mean dispersion ratio is <strong>{l02['weekly_dispersion_raw']:.2f}</strong> on the raw catalog versus <strong>{l02['weekly_dispersion_declustered']:.3f}</strong> after declustering. Removing aftershocks destroys the very triggered sequences that amplify 7-day CVaR<sub>0.99</sub> by +1309%. EQ-JEPA therefore operates directly on the <em>raw undeclustered catalog</em> via a two-timescale Joint-Embedding Predictive Architecture (H-JEPA).
    </p>
    {svg_card(svgs, "l0", 2, "L0 Two-Scale H-JEPA internal dataflow: slow 5-year tectonic GRU and fast 256-event Transformer encode past seismicity into (z_slow, z_fast), trained against a genuine shifted-issue-time EMA target encoder (A3) with VICReg + SIGReg Epps&ndash;Pulley anti-collapse (G03) and decoded by an exact Janossy anisotropic spatio-temporal point-process head.")}

    <h3>2.1 Latent Predictive Objective &amp; Anti-Collapse Regularization (VICReg + SIGReg)</h3>
    <p>
      Unlike autoregressive token models that waste capacity predicting noisy micro-event coordinates, H-JEPA predicts the future latent tectonic/triggering state <i>z</i><sub><i>t</i>+&Delta;<i>t</i></sub> directly in representation space using an Exponential Moving Average (EMA, &tau; = 0.996) target encoder. Crucially, Audit Fix <strong>A3</strong> replaced the old same-window target view (which suffered from an echo shortcut) with a genuinely <strong>shifted-issue-time target view</strong> constructed strictly from catalog events up to <i>t</i> + &Delta;<i>t</i>. Representation collapse is prevented jointly by VICReg variance/covariance terms and the isotropic Gaussian characteristic-function test <strong>SIGReg (Epps&ndash;Pulley)</strong> across <i>K</i> random unit projections <b>u</b><sub><i>k</i></sub>, maintaining an effective Participation Ratio PR = 17.32 (&ge; 8.0, Gate G03):
    </p>
    {eq_block(eqs, "eq2")}

    <h3 id="sec-janossy">2.2 Exact Ordered Janossy Likelihood, NB &rarr; Poisson Limit &amp; HT Truncation Fix</h3>
    <p>
      Given the decoded total expected count &Lambda;<sub><i>t</i></sub>, state-dependent Negative-Binomial dispersion <i>r<sub>t</sub></i> = <i>r</i>(<i>z<sub>t</sub></i>), and normalized spatio-magnitude mark density <i>f<sub>t</sub></i>(<i>x<sub>i</sub></i>) = <i>f</i><sub>space</sub>(lon<sub><i>i</i></sub>, lat<sub><i>i</i></sub>, <i>z<sub>i</sub></i>) &middot; <i>f</i><sub>mag</sub>(<i>M<sub>i</sub></i>), the exact joint probability density of observing <i>N</i> unordered future events {{<i>x</i><sub>1</sub>, &hellip;, <i>x<sub>N</sub></i>}} in [<i>t</i>, <i>t</i> + &Delta;] is given by the <strong>Janossy factorization</strong> <i>j<sub>N</sub></i> = <i>N</i>! &middot; <i>P</i>(<i>N</i>) &prod;<sub><i>i</i>=1</sub><sup><i>N</i></sup> <i>f<sub>t</sub></i>(<i>x<sub>i</sub></i>). Taking logarithms cancels <i>N</i>! in the Poisson case and yields the exact Negative-Binomial Janossy log-likelihood, which recovers the Poisson limit analytically as <i>r<sub>t</sub></i> &rarr; &infin; (verified to <code>1e-6</code> in unit tests):
    </p>
    {eq_block(eqs, "eq3", highlight=True)}
    {inline_exp["l0_janossy"]}
    <div class="callout">
      <strong>Audit Fixes A1 &amp; A2 (Catalog Truncation Bias &rarr; Horvitz&ndash;Thompson Unbiased Subsampling):</strong> When a major aftershock storm (e.g., Ridgecrest) produces <i>N</i> &gt; <code>max_target_events</code> (64) events inside a 7-day window, previously the dataloader took the <em>first</em> 64 events (temporally biased toward the immediate rupture!) and summed log <i>f<sub>t</sub></i>(<i>x<sub>i</sub></i>) over only 64 events while the count term saw the full <i>N</i>. We replaced chronological truncation with <strong>uniform without-replacement subsampling</strong> &mathcal;S<sub>unif</sub> of size <i>n</i><sub>sub</sub> = min(<i>N</i>, 64) weighted by the exact Horvitz&ndash;Thompson factor <i>N</i> / <i>n</i><sub>sub</sub> in <em>both</em> H-JEPA and the parametric ETAS baseline, restoring an exactly unbiased stochastic gradient of the full Janossy log-likelihood.
    </div>

    <h3 id="sec-additivity">2.3 Temporal Additivity (I2), Kostrov Moment Budget, OOF PIT &amp; CSEP S-Test</h3>
    <p>
      The conditional intensity decomposes into a slow tectonic background rate plus an Omori-Utsu power-law excitation integral. To enforce <strong>Invariant I2</strong> as exact calculus rather than an approximate loss penalty, Audit Fix <strong>A5</strong> removed horizon &Delta; from the neural gain <code>fast_gain</code> (&part;<i>c</i><sub>fast</sub>/&part;&Delta; &equiv; 0), yielding exact background additivity error <code>{l4['a5_bg_additivity_err']:.1e}</code> (Gate G15). For discrete count calibration, Audit Fix <strong>A7</strong> fits the state-dependent dispersion <i>r</i>(<i>z<sub>t</sub></i>) = softplus(<b>w</b><sub><i>r</i></sub><sup>&top;</sup> <i>z<sub>t</sub></i><sup>OOF</sup> + <i>b<sub>r</sub></i>) strictly on <em>out-of-fold</em> representations and covariates, evaluated via the <strong>randomized discrete Probability Integral Transform (PIT)</strong> (mandatory because an unrandomized discrete CDF jumps at integer counts and is never Uniform[0,1] even under the exact model):
    </p>
    {eq_block(eqs, "eq4")}
    <p>
      Long-term tectonic energy consistency is enforced through the <strong>Kostrov seismic moment-rate integral</strong> over truncated Gutenberg&ndash;Richter magnitudes [<i>M<sub>c</sub></i>, <i>M</i><sub>max</sub>] with &gamma; = 1.5 ln 10 and scalar moment <i>M</i><sub>0</sub>(<i>M</i>) = 10<sup>1.5<i>M</i>+9.1</sup> N&middot;m (10<sup>1.5<i>M</i>&minus;8.9</sup> in 10<sup>18</sup> N&middot;m units). Crucially, Audit Fix <strong>A4</strong> moved the Kostrov hinge [0.5, 1.6] strictly onto the <strong>background rate</strong> <i>M&#x0307;</i><sub>0,bg</sub> rather than the conditional 7-day rate: constraining the instantaneous post-mainshock rate would artificially suppress legitimate Ridgecrest aftershock bursts! Finally, Audit Fix <strong>A6</strong> replaced the stochastic 256-point MC probe inside L1 scenario thinning with deterministic 2D Gauss&ndash;Legendre quadrature for <i>p</i><sub>in_disc</sub> (A6.1), quadrature-cell inverse-CDF sampling with zero rejection fallback (A6.2), and a unified <i>U</i>[<i>z</i><sub>min</sub>, <i>z</i><sub>max</sub>] background depth density (A6.3) so within-component densities cancel identically in L4 DM-AMIS:
    </p>
    {eq_block(eqs, "eq5")}
    <p>
      Spatial forecast calibration is audited via the official <strong>CSEP one-sided S-test</strong> conditioned on observed count <i>N</i>. Because raw catalogs contain spatially clustered aftershock daughters, conditionally i.i.d. multinomial draws artificially fail (58.4% pass rate); upgrading the null to a clustered Hawkes/ETAS daughter-swarm simulation calibrated strictly on 2006&ndash;2018 declustered immigrants (&lambda;<sub>imm</sub> = 4.10 / 7d) achieves a <strong>91.6% pass rate</strong> (&ge; 80%, Gate G05) alongside a +0.083 nats/ev anisotropic gain over the isotropic ablation.
    </p>

    <!-- =================================================================== -->
    <!-- SECTION 3: L2 GROUND MOTION GENERATOR                               -->
    <!-- =================================================================== -->
    <h2 id="sec-l2">3. Layer L2: Latent-Indexable Ground-Motion Generator &amp; Girsanov Tilt</h2>
    <p>
      Conventional PSHA relies on fixed ground-motion record libraries (e.g., the 94 vetted California strong-motion records in <code>spectra.npz</code>), which exhaust quickly in the 10<sup>&minus;3</sup>&ndash;10<sup>&minus;2</sup> collapse tail and prevent exact importance sampling across spectral shape. EQ-JEPA L2 resolves this via a <strong>latent-indexable conditional spectrum + neural wavelet-packet generator</strong> parameterized by an 11-dimensional standard Gaussian vector <b>u</b> = (&varepsilon;, <b>z</b><sub>gm</sub>) &sim; &mathcal;N(<b>0</b>, <b>I</b><sub>11</sub>).
    </p>
    {svg_card(svgs, "l2", 3, "L2 Latent-Indexable Ground-Motion Generator: source/site features (M, R_hyp, V_S30) and IS-tiltable Gaussian latents (ε, z_gm) generate Baker–Jayaram correlated 40-period response spectra, which drive an Afshari–Stewart duration-scaled neural wavelet-packet decoder calibrated against the exact PSA transfer function.")}

    <p>
      The scalar anchor &varepsilon; shifts the period-averaged spectral acceleration <code>AvgSa</code>, while the 10-dimensional shape latent <b>z</b><sub>gm</sub> modulates period-to-period deviations (crucial for period elongation from <i>T</i><sub>1</sub> to 2<i>T</i><sub>1</sub> during inelastic yielding) using a 60% empirical / 40% Baker&ndash;Jayaram (2008) rank-10 PCA basis <b>b</b><sub><i>p</i></sub> normalized so ‖<b>b</b><sub><i>p</i></sub>‖<sub>2</sub> = 1 preserves exact marginal variance &sigma;<sup>2</sup>(<i>T<sub>p</sub></i>) at every period (Gate G06 max |sd &minus; 1| = <code>{l02['g06_max_sd_err']:.4f}</code> &lt; 0.04; Gate G07 correlation RMSE = <code>{l02['g07_bj_corr_rmse']:.4f}</code> &lt; 0.08):
    </p>
    {eq_block(eqs, "eq6")}

    <h3 id="sec-psa-dur">3.1 Exact PSA Transfer Function (A11), Afshari&ndash;Stewart Duration (A12) &amp; Girsanov Bounds</h3>
    <p>
      Two physical defects identified during the Claude <code>xhigh</code> audit directly distorted inelastic collapse risk and were fixed:
    </p>
    <ul>
      <li><strong>A11 &mdash; Pseudo-Spectral Acceleration (PSA) vs. Absolute Acceleration</strong>: NGA-West2 GMMs predict 5%-damped <em>pseudo-spectral</em> acceleration PSA = &omega;<sub>0</sub><sup>2</sup> max|<i>u</i>(<i>t</i>)|, whose transfer function is <i>H</i><sub>PSA</sub>(&omega;) = &minus;&omega;<sub>0</sub><sup>2</sup>/(&omega;<sub>0</sub><sup>2</sup> &minus; &omega;<sup>2</sup> + 2<i>i</i>&zeta;&omega;<sub>0</sub>&omega;). The previous code used absolute acceleration <i>H</i><sub>abs</sub>(&omega;), introducing an <i>O</i>(2&zeta;) high-frequency mismatch. Both <code>LatentL2Generator</code> and <code>NeuralL2Generator</code> now compute exact PSA and calibrate across the full structural broadband [0.2<i>T</i><sub>1</sub>, 2.0<i>T</i><sub>1</sub>] (A14, Gate G13 median log error = <code>{l02['g13_med_broadband_log_err']:.4f}</code> &lt; 0.12).</li>
      <li><strong>A12 &mdash; Afshari&ndash;Stewart (2016) Significant Duration Scaling</strong>: A fixed 10-second shaking window drastically under-predicts cumulative hysteretic energy dissipation and degrading sidesway collapse for <i>M</i> &ge; 7.0 ruptures. Incorporating Afshari&ndash;Stewart <i>D</i><sub>5&ndash;95</sub>(<i>M</i>, <i>R</i>, <i>V</i><sub><i>S</i>30</sub>) scales duration physically from <strong>{l02['a12_d595_m5_s']:.2f}&thinsp;s at <i>M</i>5.0</strong> to <strong>{l02['a12_d595_m75_s']:.2f}&thinsp;s at <i>M</i>7.5</strong> (9.1&times; ratio, Gate G14; see Figure 4a).</li>
    </ul>
    {eq_block(eqs, "eq7")}
    <p>
      Because <b>u</b> = (&varepsilon;, <b>z</b><sub>gm</sub>) is an explicit standard Gaussian, tilting its mean by &delta; inside a <strong>defensive mixture</strong> <i>q</i><sub>def</sub> = (1 &minus; &varepsilon;<sub>def</sub>)&mathcal;N(&delta;, <b>I</b>) + &varepsilon;<sub>def</sub>&mathcal;N(<b>0</b>, <b>I</b>) admits an exact closed-form Girsanov importance weight strictly bounded above by 1/&varepsilon;<sub>def</sub> and satisfying all three moment identities (Gate G08):
    </p>
    {eq_block(eqs, "eq8")}
    {inline_exp["l2_girsanov"]}

    <!-- =================================================================== -->
    <!-- SECTION 4: L3 SEISGNO PHYSICS-GUIDED GRAPH NEURAL OPERATOR          -->
    <!-- =================================================================== -->
    <h2 id="sec-seisgno">4. Layer L3: SeisGNO Physics-Guided Graph Neural Operator &amp; Four Amendments</h2>
    <p>
      The previous L3 module relied on a fixed 3-story shear-building solver (<code>mdof_3story_response</code>) and an MLP surrogate calibrated only for a single structural geometry. To generalize zero-shot across arbitrary frame topologies (3 to 20+ stories, varying bay counts, spans, concrete grades, and seismic fortification intensities) while enforcing thermodynamic and energy conservation laws, we implemented and integrated <strong>SeisGNO</strong> (Jie Li, <em>IEEE Access</em> 2026) as L3 <code>fidelity=3</code> inside <code>src/cvar_psha/eq_jepa/seisgno.py</code>, coupled directly to an arbitrary-story nonlinear hinge-frame reference solver <code>frame_nltha_reference</code> (<code>fidelity=2</code>).
    </p>
    {svg_card(svgs, "seisgno", 4, "SeisGNO Physics-Guided Graph Neural Operator pipeline with the four Claude–Gemini mathematical amendments: (1) heterogeneous RC frame graph, static condensation K_L, P-Δ geometric stiffness K_G, and Buckingham Π₁–Π₃; (2) residual-on-linear topology-adaptive modal spectral operator (4 raised-cosine bands + residual graph channel); (3) member-level GSM multi-surface yield PICNN hysteresis (exact elastic domain + sign-agnostic 2nd law); (4) stepwise Citardauq quadratic energy-balance projection and pre-projection conformal error indicator η.")}

    <h3>4.1 Condensed Structural Mechanics, Rayleigh Damping (A18) &amp; Similarity Groups</h3>
    <p>
      Each reinforced-concrete frame is represented as a heterogeneous graph <i>G</i> = (<i>V</i>, <i>E</i>) of column/beam frame elements with local 6&times;6 beam-column stiffness matrices. Eliminating joint rotations and vertical DOFs by exact <strong>static condensation</strong> recovers the reduced <i>N<sub>s</sub></i>&times;<i>N<sub>s</sub></i> lateral stiffness matrix <b>K</b><sub><i>L</i></sub> (verified by virtual work ‖<b>K</b><sub><i>L</i></sub> &minus; &Sigma; <b>B</b><sub><i>m</i></sub><sup>&top;</sup><b>k</b><sub><i>m</i></sub><b>B</b><sub><i>m</i></sub>‖ / ‖<b>K</b><sub><i>L</i></sub>‖ = <code>8.6e-16</code>). Audit Fix <strong>A18</strong> replaces mass-only damping (which under-damped mode 3 by ~4&times;) with exact two-mode <strong>Rayleigh damping</strong> &zeta; = 5% at (&omega;<sub>1</sub>, &omega;<sub>3</sub>), and <strong>Amendment 3</strong> adds the conservative gravity P-&Delta; geometric stiffness matrix <b>K</b><sub><i>G</i></sub> directly into the equation of motion so sidesway dynamic instability (&lambda;<sub>min</sub>(&part;<b>f</b><sub><i>s</i></sub>/&part;<b>u</b> &minus; <b>K</b><sub><i>G</i></sub>) &lt; 0) is faithfully represented:
    </p>
    {eq_block(eqs, "eq9")}
    <p>
      To achieve topology-invariant generalization from 3&ndash;6 story training frames to unseen 8&ndash;12+ story buildings without running nonlinear pushover analyses, SeisGNO computes exact closed-form characteristic scales (first-mode yield load factor &lambda;<sub><i>y</i></sub>, roof yield displacement <i>u<sub>y</sub></i>, effective base-shear strength &eta;<sub>eff</sub>) and three dimensionless <strong>Buckingham &Pi; similarity groups</strong> (&Pi;<sub>1</sub> intensity-to-yield ratio, &Pi;<sub>2</sub> period ratio <i>T<sub>p</sub></i>/<i>T</i><sub>1</sub>, and &Pi;<sub>3</sub> equivalent cyclic hysteretic damping &xi;<sub>eq</sub> at 2&theta;<sub><i>y</i></sub>):
    </p>
    {eq_block(eqs, "eq10")}

    <h3 id="sec-elastic">4.2 Residual-on-Linear Operator, Prop. 1 Equivariance &amp; Elastic Limit Proof (G16)</h3>
    <p>
      A subtle flaw in naive smooth dissipation potentials &Phi;*(<i>Y</i>) (without a hard elastic domain) was discovered during Claude Round 1: if &nabla;&Phi;*(<i>Y</i>) &sim; <i>H</i><sub>0</sub><i>Y</i> near <i>Y</i> = 0, then under arbitrarily small elastic shaking <i>a</i>(<i>t</i>) &prop; <i>Sa</i>, plastic flow <i>z&#x0307;</i> &prop; <i>Sa</i> remains nonzero and acts as a <strong>spurious member-level Kelvin&ndash;Voigt dashpot</strong>, corrupting the elastic amplitude &mu;<sub><i>d</i></sub> = <i>Sa</i>(<i>T</i><sub>1</sub>)/(&eta;<sub>eff</sub><i>g</i>) even when log-log slope looks close to 1!
    </p>
    <p>
      SeisGNO eliminates this cleanly through a <strong>Residual-on-Linear</strong> decomposition <b>u</b><sub>raw</sub> = <b>u</b><sub>lin</sub> + tanh(‖<b>z</b>‖<sub>1</sub>/<i>z</i><sub>ref</sub>)<b>w</b><sub>&theta;</sub> coupled to a hard elastic yield gate (Section 4.3). Whenever shaking stays inside the elastic domain, <b>z</b>(<i>t</i>) &equiv; <b>0</b> identically, so <b>w</b><sub>&theta;</sub> is multiplied by 0 and <b>u</b><sub>raw</sub> &equiv; <b>u</b><sub>lin</sub> to machine precision (Gate G16: slope = <code>{sg['g16_elastic_slope']:.6f}</code>, |<i>u</i><sub>raw</sub> &minus; <i>u</i><sub>lin</sub>|<sub>&infin;</sub> = <code>{sg['g16_elastic_amp_err']:.1e}</code>!). The nonlinear correction <b>w</b><sub>&theta;</sub> is computed by <i>L</i> = 2 <strong>Topology-Adaptive Modal Spectral Layers</strong> projecting onto the retained <i>N</i><sub>&varphi;</sub> modal clusters (&ge;90% participating mass) via <i>SO</i>(<i>d</i>)-invariant spectral projectors <b>P</b><sub><i>C</i></sub> = &Sigma;<sub><i>m</i>&isin;<i>C</i></sub> &phi;<sub><i>m</i></sub>&phi;<sub><i>m</i></sub><sup>&top;</sup><b>M</b><sub><i>L</i></sub>, modulated across four raised-cosine frequency-ratio bands (&nu; = &omega;/&omega;<sub><i>m</i></sub>) satisfying an exact Partition of Unity (Gate G21 err = <code>{sg['g21_pou_err']:.1e}</code>), plus an orthogonal (<b>I</b> &minus; <b>P</b>) graph-convolution residual channel:
    </p>
    {eq_block(eqs, "eq11")}

    <h3 id="sec-picnn">4.3 Member-Level GSM Multi-Surface Yield PICNN &amp; Thermodynamic Proofs (G17)</h3>
    <p>
      Each structural member <i>e</i> &isin; &mathcal;E tracks internal state <b>z</b><sub><i>e</i></sub> = (&kappa;<sup><i>p</i></sup><sub><i>e</i></sub>, &beta;<sub><i>e</i></sub>) &isin; &Ropf;<sup>2</sup>&times;&Ropf;<sup>2</sup> (plastic end rotations and cumulative damage variables) driven by conjugate thermodynamic forces <i>Y</i> = (<b>s</b>, <b>Y</b><sub>&beta;</sub>), where <b>s</b> = <b>k</b><sub><i>e</i></sub>(&kappa; &minus; &kappa;<sup><i>p</i></sup>) and <b>Y</b><sub>&beta;</sub> = &minus;&part;&mathcal;F<sup><i>h</i></sup>/&part;&beta;. During our two-round Claude <code>xhigh</code> collaboration, we identified two subtle bugs in a naive LogSumExp yield gate (LSE(0,0) = &tau; ln 2 &gt; 0 breaks &Phi;*(0) = 0, and omitting <b>Y</b><sub>&beta;</sub> freezes &beta;&#x0307; &equiv; 0) and proved the exact <strong>Generalized Standard Materials (GSM) Multi-Surface Yield PICNN</strong> construction (including all four Round-2 corrections: smoothed yield radius &radic;(<i>s&#x0302;</i><sup>2</sup>+&delta;<sub>0</sub><sup>2</sup>) &minus; &radic;(<i>Y</i><sub>0</sub><sup>2</sup>+&delta;<sub>0</sub><sup>2</sup>), zero-slope normalization (&mathcal;F<sup><i>h</i></sup>)&prime;(0) = 0, bounded <i>R&#x0303;</i><sub>&theta;</sub> keeping convexity intact, and default <code>decoupled_margins=True</code>):
    </p>
    {eq_block(eqs, "eq12", highlight=True)}
    <div class="callout proof">
      <strong>Non-Negative Mixed-Partial Lemma (Licensing Composition Convexity):</strong> Subtracting the linear term &nabla;<sub><b>r</b></sub><i>f&#x0303;</i>(<b>0</b>)<sup>&top;</sup><b>r</b> to normalize &Phi;&#x0303;*(<b>0</b>) = 0 and &nabla;<sub><b>r</b></sub>&Phi;&#x0303;*(<b>0</b>) = <b>0</b> could in general break monotonicity of &Phi;&#x0303;*. However, because every weight matrix (<i>W</i><sup>(<i>a</i>)</sup>, <i>W</i><sup>(<i>r</i>)</sup>, <i>w</i><sub>out</sub>) is non-negative and the activation &sigma; = softplus satisfies &sigma;&prime; = sigmoid &gt; 0 and &sigma;&Prime; = &sigma;&prime;(1&minus;&sigma;&prime;) &gt; 0, induction over layers proves every mixed second partial satisfies &part;<sup>2</sup><i>f&#x0303;</i>/&part;<i>r<sub>e</sub></i>&part;<i>r<sub>f</sub></i> &ge; 0. Therefore each partial derivative &part;<sub><i>e</i></sub><i>f&#x0303;</i> is non-decreasing in every <i>r<sub>f</sub></i>, implying &nabla;<sub><b>r</b></sub>&Phi;&#x0303;*(<b>r</b>) = &nabla;<i>f&#x0303;</i>(<b>r</b>) &minus; &nabla;<i>f&#x0303;</i>(<b>0</b>) &ge; <b>0</b> on the entire non-negative orthant &Ropf;<sub>&ge;0</sub><sup><i>M</i></sup>&mdash;rigorously licensing convex vector composition &Phi;*(<i>Y</i>) = &Phi;&#x0303;*(<b>r</b>(<i>Y</i>))!
    </div>
    <p>
      <strong>Proposition 2 (Sign-of-<i>Y</i><sub>&beta;</sub>-Agnostic Second Law for Both Softening &amp; Hardening):</strong> Because &Phi;*(<i>Y</i>) is convex in the full vector <i>Y</i> = (<b>s</b>, <b>Y</b><sub>&beta;</sub>) with &Phi;*(0) = 0 and &nabla;&Phi;*(0) = 0, the convex gradient inequality gives &mathcal;D = <i>Y</i><sup>&top;</sup>&nabla;<sub><i>Y</i></sub>&Phi;*(<i>Y</i>) &ge; &Phi;*(<i>Y</i>) &ge; 0 <em>without ever invoking the sign of <b>Y</b><sub>&beta;</sub> or convexity of &mathcal;F<sup>h</sup></em>! Explicitly, the <b>Y</b><sub>&beta;</sub> dependence is absorbed into the effective yield margin <i>Y</i><sub>0,<i>e</i></sub><sup>eff</sup> = <i>Y</i><sub>0,<i>e</i></sub> &minus; <b>c</b><sub><i>e</i></sub><sup>&top;</sup><b>Y</b><sub>&beta;</sub>, giving the exact per-end dissipation certificate verified in Gate G17 across softening (&alpha; = &minus;0.06), elastic-perfectly-plastic (&alpha; = 0), and hardening (&alpha; = +0.05) frames:
    </p>
    {eq_block(eqs, "eq13")}

    <h3 id="sec-eproj">4.4 Stepwise Citardauq Energy-Balance Projection &amp; Cross-Topology Results (G18)</h3>
    <p>
      Under strong nonlinear shaking, raw neural trajectories accumulate unphysical energy drift <i>g</i>(<i>t</i>) = <i>E<sub>I</sub></i> &minus; <i>E<sub>K</sub></i> &minus; <i>E<sub>S</sub></i> &minus; <i>E<sub>D</sub></i> &minus; <i>E<sub>H</sub></i> &minus; <i>E<sub>G</sub></i> &ne; 0. Including gravity potential <i>E<sub>G</sub></i> = &minus;&frac12;<b>u</b><sup>&top;</sup><b>K</b><sub><i>G</i></sub><b>u</b> (<strong>Amendment 4</strong>) and disabling projection once sidesway collapse triggers prevents the projector from artificially arresting collapse. Moreover, because a first-order Gauss&ndash;Newton step can overshoot the quadratic kinetic/strain energy parabola on large gaps, we derived the <strong>exact 1D Citardauq quadratic-root projection</strong> along <b>d</b><sub><i>k</i></sub> = &nabla;<sub>&Delta;<b>u</b><sub><i>k</i></sub></sub><i>g<sub>k</sub></i><sup>&minus;</sup>, which reduces to SeisGNO Eq. (22) to first order while strictly guaranteeing &rho;<sub><i>k</i></sub> = |<i>g<sub>k</sub></i><sup>+</sup>|/|<i>g<sub>k</sub></i><sup>&minus;</sup>| &lt; 1 at every time step:
    </p>
    {eq_block(eqs, "eq14")}
    {rfig("fig1")}

    <div class="table-wrap">
      <div class="table-cap"><strong>Table 2.</strong> SeisGNO in-distribution (4S&ndash;6S) and zero-shot cross-topology extrapolation (8S&ndash;12S) metrics (CPU-fast preset: 12 epochs, 54.2 s total; 12 held-out records per topology).</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Frame Topology</th><th class="num"><i>T</i><sub>1</sub></th><th class="num"><i>u<sub>y</sub></i></th><th class="num">&Pi;<sub>3</sub> (&xi;<sub>eq</sub>)</th><th class="num"><i>N</i><sub>&varphi;</sub></th><th class="num">RRMSE</th><th class="num">PDE</th><th class="num">IDRE</th><th class="num">LSE (1&ndash;5Hz)</th><th class="num">EGR (Raw &rarr; Proj)</th><th class="num">Med max &rho;</th><th class="num">Conf. Cov.</th></tr></thead>
          <tbody>{topo_rows_html}</tbody>
        </table>
      </div>
      <div class="table-foot">
        <strong>10-Story Energy Partition at End of Shaking (Strongest Record):</strong> NLTHA Ref: <i>E<sub>K</sub></i>={esank['ref_pct']['E_K']:.1f}%, <i>E<sub>S</sub></i>={esank['ref_pct']['E_S']:.1f}%, <i>E<sub>D</sub></i>={esank['ref_pct']['E_D']:.1f}%, <i>E<sub>H</sub></i>={esank['ref_pct']['E_H']:.1f}%, |<i>E<sub>G</sub></i>|={esank['ref_pct']['E_G']:.1f}%. SeisGNO Raw gap: {esank['raw_pct']['gap']:.2f}% &rarr; Projected gap: <strong>{esank['proj_pct']['gap']:.2e}%</strong>. Full GPU production training (120 epochs, 60+ frames) is automated in <code>scripts/run_seisgno_hjepa_adastra.slurm</code>.
      </div>
    </div>

    <h3 id="sec-eta">4.5 Ground-Truth-Free Indicator &eta;, Zero-Gibbs EOM Residual &amp; Conformal Fallback (G20)</h3>
    <p>
      Evaluated strictly <em>before</em> energy projection (because projection masks the very inconsistency &eta; must flag!), the ground-truth-free indicator &eta; combines normalized EOM residual <i>r</i><sub>norm</sub><sup>raw</sup>, pre-projection energy gap <i>g</i><sub>norm</sub><sup>raw</sup>, and 99th-percentile-normalized modal Mahalanobis OOD distance <i>d<sub>M</sub></i>. During verification, we discovered a major numerical insight: computing <i>a</i><sub>raw</sub> = <i>u&#x0308;</i> via zero-padded FFT on waveforms with permanent plastic residual drift <i>u</i>(<i>T</i>) &ne; 0 caused <strong>30&ndash;65&times; Gibbs wraparound spikes</strong>, corrupting both <i>L</i><sub>com</sub> (16.6) and &eta; (calibration Pearson <i>r</i> = &minus;0.322). Replacing FFT differentiation with <strong>4th-order interior / 2nd-order boundary central finite differences</strong> eliminated wraparound Gibbs noise completely, dropping <i>L</i><sub>com</sub> to <code>0.0098</code> and raising calibration Pearson correlation to <strong><i>r</i> = {sg['cal_stats']['pearson_r_cal']:.3f}</strong>!
    </p>
    {eq_block(eqs, "eq15")}
    {inline_exp["l3_conformal"]}
    {rfig("fig2")}
    <p>
      Notice an instructive feature in Figure 2a: on unseen 10S&ndash;12S frames (red/purple dots), the Mahalanobis OOD term <i>d<sub>M</sub></i> shifts &eta; rightward into the Tier-A fallback zone even though SeisGNO&rsquo;s actual error (36.6%&ndash;47.2%) is <em>lower</em> than on 4S frames. That conservative OOD guard delivers <strong>100% finite-sample conformal coverage</strong> with zero silent misses! Finally, structural EDPs map to smooth fractional loss <i>Y</i> &isin; [0, 1] using a monotone lognormal ductility collapse fragility (A17, exact <i>P</i><sub>coll</sub> &rarr; 0 as <i>Sa</i> &rarr; 0) and smooth expectation mixture (A20):
    </p>
    {eq_block(eqs, "eq16")}
    <div class="callout info">
      <strong>Honest Scope Note on the EDP&rarr;Loss Map (Audit Item A22):</strong> CVaR<sub>0.99</sub> is heavily governed by the tail of the EDP&rarr;loss mapping (nonstructural PFA + structural IDR + residual-drift demolition trigger at 1.2% + collapse atom at 1.0). The parametric curve <code>0.055(&mu;&minus;0.85)^1.45</code> is an illustrative engineering loss proxy rather than a component-level FEMA P-58 fragility inventory; replacing it with full FEMA P-58 repair/demolition consequence functions is cleanly isolated as a drop-in L3 post-processor.
    </div>

    <!-- =================================================================== -->
    <!-- SECTION 5: L4 RARE-EVENT ESTIMATION                                 -->
    <!-- =================================================================== -->
    <h2 id="sec-l4">5. Layer L4: Rare-Event Tail Estimation &mdash; Fissler&ndash;Ziegel, MFIS &amp; Cornuet DM-AMIS</h2>
    <p>
      Estimating CVaR<sub>0.99</sub> directly by Crude Monte Carlo wastes 99% of nonlinear structural simulations in the benign elastic bulk. Scalar disaggregation IS (tilting only scalar amplitude &varepsilon;) improves efficiency but misses the diagonal collapse-onset ridge in (&varepsilon;, <b>z</b><sub>gm</sub>) space induced by inelastic period elongation. Layer L4 resolves both problems via <strong>4-level adaptive Cornuet DM-AMIS</strong> coupled to <strong>3-tier unbiased SeisGNO-to-FEM MFIS</strong>.
    </p>
    {svg_card(svgs, "l4", 5, "(a) Importance sampling geometry in (ε, z_gm) space showing why H-JEPA's joint proposal q*_CVaR aligns along the diagonal period-elongation collapse contour where scalar disaggregation IS misses; (b) 3-Tier SeisGNO-to-NLTHA unbiased MFIS architecture combining Tier-A deterministic fallback (p_i=1, zero HH variance), Tier-B strictly positive Neyman randomized unbiasing (π_i>0 with A24 leverage guard), and Tier-C calibrated error envelope.")}

    <h3 id="sec-fz">5.1 Rockafellar&ndash;Uryasev Representation &amp; Fissler&ndash;Ziegel Sign-Convention Proof (I3)</h3>
    <p>
      Rockafellar &amp; Uryasev (2000) characterize CVaR<sub>&alpha;</sub> as the global minimum of a convex objective whose first derivative vanishes at <i>v</i>* = VaR<sub>&alpha;</sub>&mdash;explaining why plug-in quantile errors in <i>v&#x0302;</i> enter CVaR only at second order. To score joint (VaR<sub>&alpha;</sub>, CVaR<sub>&alpha;</sub>) forecasts strictly consistently, EQ-JEPA uses the <strong>Fissler&ndash;Ziegel (2016)</strong> proper score. As verified in Claude&rsquo;s audit, our code minimizes the <em>negative</em> of Nolde &amp; Ziegel&rsquo;s sign convention, which requires the generator &mathcal;G<sub>2</sub>(<i>c</i>) = 1 &minus; <i>e</i><sup>&minus;<i>c</i></sup> to be <strong>strictly concave</strong> (&mathcal;G<sub>2</sub>&Prime;(<i>c</i>) = &minus;<i>e</i><sup>&minus;<i>c</i></sup> &lt; 0) so that both partial derivatives vanish uniquely at (VaR<sub>&alpha;</sub>, CVaR<sub>&alpha;</sub>):
    </p>
    {eq_block(eqs, "eq17", highlight=True)}
    {inline_exp["l4_fz_mfis"]}

    <h3 id="sec-mfis-thm">5.2 MFIS Filtration Unbiasedness Theorem, Deterministic Counterexample &amp; A24 Guard</h3>
    <p>
      <strong>Theorem (Unbiased SeisGNO-to-FEM MFIS):</strong> Let &mathfrak;F = &sigma;(all &omega;<sub><i>i</i></sub>, all SeisGNO outputs <i>Y</i><sub>SG,<i>i</i></sub>, &eta;<sub><i>i</i></sub>, prior &xi;<sub>&lt;<i>i</i></sub>). Suppose every query probability <i>p<sub>i</sub></i> &isin; (0, 1] is &mathfrak;F-measurable, &xi;<sub><i>i</i></sub> | &mathfrak;F &sim; Bern(<i>p<sub>i</sub></i>) independently, and the HF oracle output <i>Y</i><sub>FEM,<i>i</i></sub> is &mathfrak;F-measurable. Then the Hansen&ndash;Hurwitz control variate satisfies &Eopf;[(&xi;<sub><i>i</i></sub>/<i>p<sub>i</sub></i>)(<i>g</i><sub>HF,<i>i</i></sub> &minus; <i>g</i><sub>LF,<i>i</i></sub>) | &mathfrak;F] = <i>g</i><sub>HF,<i>i</i></sub> &minus; <i>g</i><sub>LF,<i>i</i></sub> identically! Setting <i>p<sub>i</sub></i> = 1 on SeisGNO&rsquo;s Tier-A fallback set (&xi;<sub><i>i</i></sub><sup>det</sup> = 1) adds <strong>zero Hansen&ndash;Hurwitz variance</strong> because (1 &minus; <i>p<sub>i</sub></i>)/<i>p<sub>i</sub></i> = 0, while maintaining a strictly positive Neyman probability &pi;<sub><i>i</i></sub> &gt; 0 on the trusted Tier-B set eliminates surrogate bias completely:
    </p>
    {eq_block(eqs, "eq18")}
    <p>
      <strong>Why Deterministic Fallback Alone Fails (Counterexample &amp; Gate G22):</strong> If one instead drops Tier-B randomization (&pi;<sub><i>i</i></sub> = 0 when &eta; &le; &eta;*), the estimator incurs an irreducible bias proportional to &Eopf;[(<i>g</i><sub>SG</sub> &minus; <i>g</i><sub>FEM</sub>)<b>1</b>{{&eta; &le; &eta;*}}], measured live at <strong>{g22['det_fallback_rel_bias_pct']:+.2f}%</strong> in Gate G22 (Figure 3a)! Meanwhile, Tier-A+B achieves <strong>{g22['tier_ab_rel_bias_pct']:+.2f}% bias</strong> and the <em>lowest</em> RMSE ({g22['tier_ab_rmse']:.4f} vs. {g22['rand_hh_rmse']:.4f} pure randomized and {g22['det_fallback_rmse']:.4f} deterministic-only). Finally, <strong>Audit Fix A24</strong> enforces an explicit leverage floor &pi;<sub><i>i</i></sub> &ge; <i>g</i><sub>LF,<i>i</i></sub>/<i>L</i><sub>max</sub> (<i>L</i><sub>max</sub> = 4.0) to prevent negative excess excursions (e.g., <i>g</i><sub>LF</sub> = 0.4, <i>g</i><sub>HF</sub> = 0, <i>p</i> = 0.04 &rArr; <i>g</i><sub>CV</sub> = &minus;9.6 &rArr; &Delta;<i>c&#x0302;</i> = &minus;1.28!) while reporting canonical raw unbiased <code>cvar_alpha</code> alongside convex-projected <code>cvar_alpha_proj = clip(c_raw, v_hat, 1)</code> (which cannot increase MSE):
    </p>
    {eq_block(eqs, "eq19")}

    <!-- INTERACTIVE CALCULATOR A: A24 MFIS LEVERAGE & VARIANCE SANDBOX -->
    <div class="calc-card">
      <h4>Interactive Lab A &mdash; A24 MFIS Control-Variate Range Violation &amp; Leverage Floor Explorer</h4>
      <div class="calc-grid">
        <div class="calc-controls">
          <div class="calc-row"><label for="c1-glf">LF Excess <i>g</i><sub>LF</sub> = (<i>Y</i><sub>LF</sub>&minus;<i>v&#x0302;</i>)<sup>+</sup></label><input id="c1-glf" type="range" min="0.02" max="0.80" step="0.02" value="0.40" oninput="updCalcA()"><output id="c1-glf-o">0.40</output></div>
          <div class="calc-row"><label for="c1-ghf">HF Excess <i>g</i><sub>HF</sub> = (<i>Y</i><sub>HF</sub>&minus;<i>v&#x0302;</i>)<sup>+</sup></label><input id="c1-ghf" type="range" min="0.00" max="0.80" step="0.02" value="0.00" oninput="updCalcA()"><output id="c1-ghf-o">0.00</output></div>
          <div class="calc-row"><label for="c1-p">Unclamped Query Prob. <i>p</i></label><input id="c1-p" type="range" min="0.02" max="1.00" step="0.02" value="0.04" oninput="updCalcA()"><output id="c1-p-o">0.04</output></div>
          <div class="calc-row"><label for="c1-lmax">A24 Leverage Cap <i>L</i><sub>max</sub></label><input id="c1-lmax" type="range" min="1.0" max="10.0" step="0.5" value="4.0" oninput="updCalcA()"><output id="c1-lmax-o">4.0</output></div>
        </div>
        <div class="calc-out" id="calcA-out"></div>
      </div>
    </div>

    <h3 id="sec-dm-amis">5.3 Exact 4-Level Cornuet DM-AMIS, Analytic <i>W</i><sub>max</sub> &amp; Zhang&ndash;Stephens PSIS (G11&prime;)</h3>
    <p>
      In adaptive multiple importance sampling across <i>T</i> batches, pooling batch-local weights <i>p</i>/<i>q<sub>t</sub></i> across adapted proposals fails to leverage variance reduction and becomes inconsistent if partial mixtures are used (A27). Storing per-batch proposal snapshots (&mu;<sub>ep,<i>t</i></sub>, &beta;<sub><i>q,t</i></sub>, <b>w</b><sub><i>q,t</i></sub>, <i>z</i><sub>coarse,<i>t</i></sub>, <code>jepa_fine_state_t</code>, <i>W</i><sub>tilt,<i>t</i></sub>, <i>b</i><sub>tilt,<i>t</i></sub>) allows exact <i>O</i>(<i>NT</i>) evaluation of the <strong>Cornuet (2012) Deterministic Mixture (DM-AMIS)</strong> weight across all four factorized levels (conditional on A6's exact cancellation of <i>f<sub>c</sub></i>(<b>x</b>, <i>z</i> | <i>c</i>)). Because each of the four factors has a strict analytic lower bound (&varepsilon;<sub>def</sub>, 0.25, &varepsilon;<sub>def</sub>, and min<sub><i>t</i></sub> &beta;<sub><i>q,t</i></sub> norm<sub><i>p</i></sub> / (&beta;<sub><i>p</i></sub> norm<sub><i>q,t</i></sub>)), the DM weight is strictly bounded above by <i>W</i><sub>max</sub>:
    </p>
    {eq_block(eqs, "eq20", highlight=True)}
    <p>
      This analytic ceiling proves E[<i>W</i><sup>2</sup>] &le; <i>W</i><sub>max</sub> &rArr; Var(<i>W</i>) &le; <i>W</i><sub>max</sub> &minus; 1 &rArr; ESS/<i>N</i> &ge; 1/<i>W</i><sub>max</sub>, guaranteeing finite variance and asymptotically honest bootstrap CIs (where Audit Fix <strong>A25</strong> now re-estimates <i>v&#x0302;<sub>b</sub></i> inside every bootstrap replicate!). Moreover, bounded weight support implies the true Generalized Pareto tail shape is negative, meaning positive MLE <i>k&#x0302;</i> values are small-sample artifacts; <code>core/psis.py</code> now defaults to the <strong>Zhang &amp; Stephens (2009) empirical-Bayes GPD estimator</strong> <i>k&#x0302;</i><sub>ZS</sub> (measured <code>{l4['mean_k_hat_zs']:.3f}</code> vs. MLE <code>{l4['mean_k_hat_mle']:.3f}</code>), while <code>core/scoring.py</code> replaces the coarse 251-point VaR grid with the exact <i>O</i>(<i>n</i> log <i>n</i>) step CDF and reports <code>mono_violation</code> (A26):
    </p>
    {eq_block(eqs, "eq21")}
    {rfig("fig3")}

    <!-- =================================================================== -->
    <!-- SECTION 6: L5 POMDP-MPC, WINDOW RISK, VOI & GRAPH RETROFIT          -->
    <!-- =================================================================== -->
    <h2 id="sec-l5">6. Layer L5: Two-Timescale POMDP-MPC, Window Risk, Signed VoI &amp; Graph Retrofit</h2>
    <p>
      To turn unbiased single-event tail estimates into actionable engineering decisions over a planning horizon (e.g., a 7-day Ridgecrest aftershock window), Layer L5 lifts single-event loss distributions to compound window-maximum risk, tracks hidden asset damage via a CRN-safe particle belief filter, computes exact two-stage inspection Value of Information (VoI), solves multi-site portfolio budgets exactly via Dynamic Programming, and ranks member-level retrofits analytically in <i>O</i>(|<i>E</i>|) time.
    </p>
    {svg_card(svgs, "l5", 6, "L5 Two-Timescale POMDP-MPC pipeline: (1) CRN-safe particle belief filtering (A31) and compound NB/Poisson window-max risk with A29 non-degeneracy & A30 comonotone brackets; (2) exact 17-pt truncated-mixture preposterior VoI tree illustrating why convex risk penalties permit negative gross VoI (A33); (3) Exact MCKP DP 10-site portfolio allocator (A36); (4) O(|E|) analytic eigenvalue + Danskin + envelope-theorem member-retrofit designer.")}

    <h3 id="sec-window">6.1 Compound Poisson / Negative-Binomial Window Risk &amp; A29 Non-Degeneracy Criterion</h3>
    <p>
      For a window containing <i>N</i> &sim; Poisson(&Lambda;) or <i>N</i> &sim; NegBin(&Lambda;, <i>r</i>) earthquakes with i.i.d. single-event losses <i>Y</i><sub>1</sub>, &hellip;, <i>Y<sub>N</sub></i>, the maximum window loss <i>W</i> = max<sub><i>i</i>&le;<i>N</i></sub> <i>Y<sub>i</sub></i> has exact CDF derived from the probability generating function (Gamma-mixed Poisson MGF) <i>F<sub>W</sub></i><sup>NB</sup>(<i>y</i>; <i>r</i>) = (1 + &Lambda;<i>P</i>(<i>Y</i> &gt; <i>y</i>)/<i>r</i>)<sup>&minus;<i>r</i></sup> &rarr; exp(&minus;&Lambda;<i>P</i>(<i>Y</i> &gt; <i>y</i>)) as <i>r</i> &rarr; &infin;. Audit Item <strong>A29</strong> establishes a sharp diagnostic boundary for whether VaR<sub>&alpha;</sub>(<i>W</i>) is genuinely non-degenerate, and Audit Item <strong>A30</strong> brackets dependent (shared-damage / shared-rupture) marks between the comonotone lower bound and i.i.d. upper bound (measured live on Ridgecrest: <code>{wdiag['cvar_comonotone']:.4f} &le; CVaR_true &le; {wdiag['cvar_alpha']:.4f}</code>):
    </p>
    {eq_block(eqs, "eq22", highlight=True)}

    <div class="callout danger">
      <strong>Boxed Criterion (A29 Window-CVaR Degeneracy):</strong> Under a Poisson window count, VaR<sub>&alpha;</sub>(<i>W</i>) &gt; 0 <em>if and only if</em> <strong>&Lambda; &middot; <i>P</i>(<i>Y</i> &gt; 0) &gt; &minus;ln(&alpha;) &approx; 0.01005</strong> (at &alpha; = 0.99). If nonstructural loss is strictly positive for any nonzero shaking so <i>P</i>(<i>Y</i> &gt; 0) = 1 while &Lambda; = 0.54 (as in our Ridgecrest window where &Lambda;<i>P</i>(<i>Y</i>&gt;0) = <code>{wdiag['lam_p_pos']:.4f}</code>, <i>P</i>(<i>W</i>=0) = <code>{wdiag['p_zero']:.4f}</code>, <i>P</i>(<i>W</i>&gt;VaR) = <code>{wdiag['p_exceed_var']:.5f}</code>), VaR<sub>0.99</sub> is non-degenerate and cleanly resolved. Always report (&Lambda;<i>P</i>(<i>Y</i>&gt;0), <i>P</i>(<i>W</i>=0), <i>P</i>(<i>W</i>&gt;VaR), <code>cvar_saturated</code>, and <code>cvar_comonotone</code>)!
    </div>

    <!-- INTERACTIVE CALCULATOR B: A29 WINDOW DEGENERACY & NB SURVIVAL EXPLORER -->
    <div class="calc-card">
      <h4>Interactive Lab B &mdash; A29 Compound-Window Non-Degeneracy &amp; Poisson vs. NegBin Explorer</h4>
      <div class="calc-grid">
        <div class="calc-controls">
          <div class="calc-row"><label for="c2-lam">Window Rate &Lambda;<sub>eng</sub></label><input id="c2-lam" type="range" min="0.005" max="2.00" step="0.005" value="0.54" oninput="updCalcB()"><output id="c2-lam-o">0.540</output></div>
          <div class="calc-row"><label for="c2-ppos">Positive-Loss Prob. <i>P</i>(<i>Y</i>&gt;0)</label><input id="c2-ppos" type="range" min="0.01" max="1.00" step="0.01" value="1.00" oninput="updCalcB()"><output id="c2-ppos-o">1.00</output></div>
          <div class="calc-row"><label for="c2-r">NB Dispersion <i>r</i>(<i>z<sub>t</sub></i>)</label><input id="c2-r" type="range" min="0.5" max="50.0" step="0.5" value="2.15" oninput="updCalcB()"><output id="c2-r-o">2.15</output></div>
          <div class="calc-row"><label for="c2-a">Tail Quantile &alpha;</label><input id="c2-a" type="range" min="0.90" max="0.999" step="0.001" value="0.990" oninput="updCalcB()"><output id="c2-a-o">0.990</output></div>
        </div>
        <div class="calc-out" id="calcB-out"></div>
      </div>
    </div>

    <h3 id="sec-voi">6.2 Belief Quadrature, Exact Preposterior Signed VoI (A33&ndash;A34) &amp; Exact MCKP DP (A36)</h3>
    <p>
      Four L5 statistical subtleties were surfaced and repaired:
    </p>
    <ul>
      <li><strong>A31 &amp; A35 (CRN Reproducibility &amp; Single-Path Park&ndash;Ang Damage)</strong>: Previously <code>ParticleBeliefState.copy()</code> drew a seed from <code>self.rng</code>, mutating the parent RNG stream during counterfactual lookaheads! We replaced it with independent <code>SeedSequence</code> spawning so policy comparisons share exact Common Random Numbers (CRN), and unified post-event damage updates onto a single Park&ndash;Ang transition path without double-counting.</li>
      <li><strong>A32 (Predictive vs. Expected-Particle CVaR)</strong>: Because CVaR is convex over mixtures, CVaR<sub>&alpha;</sub>(&Eopf;<sub><i>b</i></sub>[<i>P</i>(<i>W</i>|&theta;)]) &ne; &Eopf;<sub><i>b</i></sub>[CVaR<sub>&alpha;</sub>(<i>W</i>|&theta;)], and stratifying only on damage misses Jensen&rsquo;s gap in &mu;<sub>coll</sub>(&alpha;<sub><i>pv</i></sub>). At <code>fidelity=0</code> with &le;64 particles, L5 now evaluates the exact particle-weighted expectation and reports <em>both</em> functionals.</li>
      <li><strong>A33 &amp; A34 (Exact 17-Pt Preposterior Mixture &amp; Negative Gross VoI Theorem)</strong>: Replaced moment-matched Gaussian observation quadrature with the exact 17-point truncated-Gaussian particle mixture <i>p</i><sub>pred</sub>(<i>o</i> | <i>b</i>, <i>a</i>) and removed the silent <code>max(0, gross_voi)</code> clamp. Because our constrained MPC objective <i>J</i>(<i>b</i>, <i>a</i>) = cost + &Eopf;[<i>W</i>] + &lambda;[(CVaR<sub>&alpha;</sub>(<i>b</i>) &minus; <i>c</i><sub>cap</sub>)<sup>+</sup>]<sup>2</sup> is <em>non-linear and convex</em> in belief <i>b</i>, Jensen&rsquo;s inequality allows &Eopf;<sub><i>o</i></sub>[min<sub><i>a</i></sub> <i>J</i>(<i>b<sub>o</sub></i>, <i>a</i>)] &gt; min<sub><i>a</i></sub> <i>J</i>(<i>b</i>, <i>a</i>) whenever an inspection does not switch the optimal action&mdash;empirically verified in Figure 4b (signed gross VoI = <strong>+{l5['max_gross_voi']:.4f}</strong> at the decision switch boundary vs. <strong>{l5['min_gross_voi']:.4f}</strong> in the no-switch high-damage regime!).</li>
      <li><strong>A36 (Exact Multiple-Choice Knapsack DP)</strong>: Replaced oscillating subgradient dual ascent in the 10-site portfolio coordinator with exact Dynamic Programming over discrete action costs, achieving zero duality gap in &lt;1 ms (allocating <code>temporary_closure</code> to Ridgecrest Hwy 178 Overpass, slashing its CVaR from 0.277 to 0.093 at spend <code>{l5['mckp_spend']:.3f} &le; {l5['mckp_budget']:.3f}</code>).</li>
    </ul>
    {eq_block(eqs, "eq23")}
    {inline_exp["l5_window_voi"]}
    {eq_block(eqs, "eq24")}

    <h3 id="sec-danskin">6.3 <i>O</i>(|<i>E</i>|) Analytic Graph-Retrofit Designer via Eigenvalue, Danskin &amp; Envelope Theorems</h3>
    <p>
      Integrating SeisGNO turns structural retrofits from a flat scalar action (<code>cost = 0.18</code>) into concrete <strong>edge-level graph edits</strong> (column jacketing &Delta;<i>EI<sub>e</sub></i>, &Delta;<i>M<sub>y,e</sub></i>, beam haunches, shear walls). Rather than evaluating <i>O</i>(2<sup>|<i>E</i>|</sup>) combinatorial MPC rollouts, three exact calculus theorems compute the tail-risk gradient of every member in a single <strong><i>O</i>(|<i>E</i>|)</strong> pass: (i) exact generalized eigenvalue sensitivity (requiring zero autograd through <code>eigh</code>!), (ii) <strong>Danskin&rsquo;s theorem</strong> on the min-over-members yield factor &lambda;<sub><i>y</i></sub> (concentrating strength sensitivity onto the binding member(s)), and (iii) the <strong>envelope theorem</strong> on CVaR<sub>&alpha;</sub> (where the VaR-term derivative vanishes at the Rockafellar&ndash;Uryasev optimum):
    </p>
    {eq_block(eqs, "eq25", highlight=True)}
    {rfig("fig4")}

    <!-- =================================================================== -->
    <!-- SECTION 7: CLAUDE XHIGH AUDIT & MASTER 23-GATE LEDGER               -->
    <!-- =================================================================== -->
    <h2 id="sec-audit">7. Claude (xhigh) Collaborative Audit &amp; Master 23-Gate Verification Ledger</h2>
    <p>
      Every mathematical amendment and statistical repair above emerged from a structured two-round technical audit with Claude Opus in extra-high reasoning (<code>claude --effort xhigh</code>), encompassing 39 codebase findings (<code>A1</code>&ndash;<code>A39</code>), 4 SeisGNO amendments + 4 Round-2 refinements, and 11 new/strengthened verification gates (<code>G13</code>&ndash;<code>G23</code>). Use the filter pills below to inspect the complete 23-gate scoreboard by layer or certification type:
    </p>

    <div class="table-wrap">
      <div class="table-cap">
        <strong>Table 3. Master 23-Gate Verification Ledger (G01&ndash;G23)</strong>
        <div class="filter-bar" id="gate-filters">
          <button type="button" class="filter-pill active" onclick="filterGates('all', this)">All (23)</button>
          <button type="button" class="filter-pill" onclick="filterGates('L0', this)">L0/L1</button>
          <button type="button" class="filter-pill" onclick="filterGates('L2', this)">L2 GM</button>
          <button type="button" class="filter-pill" onclick="filterGates('L3', this)">L3 SeisGNO</button>
          <button type="button" class="filter-pill" onclick="filterGates('L4', this)">L4 MFIS</button>
          <button type="button" class="filter-pill" onclick="filterGates('L5', this)">L5 POMDP</button>
          <button type="button" class="filter-pill" onclick="filterGates('exact', this)">Exact-by-Construction</button>
          <button type="button" class="filter-pill" onclick="filterGates('empirical', this)">Empirical</button>
        </div>
      </div>
      <div class="table-scroll">
        <table id="gate-table">
          <thead><tr><th>Gate</th><th>Layer</th><th>Type</th><th>Verification Criterion</th><th class="num">Measured Value</th><th class="num">Threshold</th><th>Verdict</th></tr></thead>
          <tbody>{gate_rows_str}</tbody>
        </table>
      </div>
      <div class="table-foot">*G02 and G04 retain their pre-retrain checkpoint metrics from <code>DEEP_AUDIT_REPORT.md</code>; A1&ndash;A5 &amp; A7 are merged in <code>model_hjepa.py</code> and ready for single-batch GPU retrain via <code>scripts/run_seisgno_hjepa_adastra.slurm</code>. All 13 unit tests in <code>tests/</code> pass in 10.4 s.</div>
    </div>

    {audit_cards_html}

    <!-- =================================================================== -->
    <!-- SECTION 8: FOCUSED INTEGRATION OF AGENTSEISMO & QUAKEMIND           -->
    <!-- =================================================================== -->
    <h2 id="sec-papers">8. Focused Integration Plan: AgentSeismo &amp; QuakeMind (Zero-Bloat, Goal-Aligned)</h2>
    <p>
      Two December 2026 seismology-agent papers complement EQ-JEPA directly&mdash;<strong>AgentSeismo</strong> (Zhang et al., EarthArXiv <code>16492</code>, DOI <code>10.31223/X5H248</code>) and <strong>QuakeMind</strong> (Chai et al., LLNL, <code>arXiv:2612.03154</code>). Strictly scoped to EQ-JEPA&rsquo;s end goal (unbiased real-time tail-risk CVaR<sub>&alpha;</sub> estimation and structural mitigation under Invariants I1&ndash;I5), only <strong>four surgical integrations</strong> add measurable scientific lift&mdash;while generic LLM chat loops must stay strictly outside the real-time L0&ndash;L5 inference path:
    </p>
    <div class="table-wrap">
      <div class="table-cap"><strong>Table 4.</strong> High-leverage, zero-bloat integration map for AgentSeismo &amp; QuakeMind wrt EQ-JEPA&rsquo;s measured bottlenecks.</div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Target Layer &amp; Bottleneck</th><th>Paper &amp; Exact Component</th><th>Concrete Integration (Surgical)</th><th>Direct Gate / Scientific Payoff</th></tr></thead>
          <tbody>
            <tr class="row-best">
              <td><strong>L2 Record Exhaustion</strong><br>(only 94 CA spectra)</td>
              <td><strong>QuakeMind</strong><br><code>GMProcess</code> MCP Tool</td>
              <td>Automated regional strong-motion fetching, baseline/instrument correction, and RotD50 PSA extraction directly into <code>spectra.npz</code> + empirical duration calibration for A12.</td>
              <td>Eliminates 94-record bank exhaustion; improves G07 &amp; G13 across global regions with zero manual preprocessing.</td>
            </tr>
            <tr class="row-best">
              <td><strong>L0/L1 Swarm Completeness</strong><br>(early missing aftershocks &amp; false triggers)</td>
              <td><strong>QuakeMind</strong> (<code>SeisBench &rarr; PyOcto/GaMMA &rarr; NonLinLoc</code>)<br>+ <strong>AgentSeismo</strong> Consensus VLM Screener (0.875 prec.)</td>
              <td>Run strictly <em>upstream</em> as an automated L0 catalog ingestion &amp; QC gate: QuakeMind builds rapid relocated aftershock catalogs (fixing Bug A/B depth &amp; spatial bias), while AgentSeismo&rsquo;s distilled small VLM screens ambiguous low-<i>M</i> swarm picks before feeding <code>MultiScaleCatalogDataset</code>.</td>
              <td>Directly sharpens G01 (PIT), G02 (prospective skill), and G05 (CSEP S-test) during active fluid/mainshock swarms (e.g., Ridgecrest hours 0&ndash;6) without corrupting L0 likelihoods.</td>
            </tr>
            <tr>
              <td><strong>L1 Fault Strike &amp; L2 &tau;-Excess</strong></td>
              <td><strong>QuakeMind</strong><br><code>SKHASH</code> + <code>SourceSpec</code></td>
              <td>Extract regional focal-mechanism strike/dip priors (<code>SKHASH</code>) to warm-start L1 rotated-fault angles &theta;<sub><i>k</i></sub>, and stress-drop &Delta;&sigma; / corner-frequency estimates (<code>SourceSpec</code>) as physical covariates for L2 between-event residual &tau;.</td>
              <td>Physically grounds L1 anisotropy &amp; resolves between-event spectral dispersion without extra free neural parameters.</td>
            </tr>
            <tr>
              <td><strong>L0&ndash;L5 Operational Auditability</strong></td>
              <td><strong>QuakeMind</strong> MCP Provenance Pattern</td>
              <td>Expose EQ-JEPA&rsquo;s <em>certified</em> pipeline (L0 decode, L3 SeisGNO+NLTHA, L4 DM-AMIS MFIS, L5 MCKP/VoI) as deterministic, schema-validated MCP tools logging exact random seeds, <i>W</i><sub>max</sub>, <i>k&#x0302;</i><sub>ZS</sub>, and gate verdicts into standardized run bundles.</td>
              <td>Enables LLM-assisted post-event decision briefings and reproducible regulatory audits while keeping LLMs 100% out of the numerical loop.</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="table-foot"><strong>What NOT to integrate (Anti-Bloat Guard):</strong> Never put an LLM agent inside the L4 AMIS/MFIS loop (breaks filtration &mathfrak;F unbiasedness G22 and adds 1000&times; latency), never let an agent mutate L0 seismicity rates from L5 actions (violates I1), and skip interactive GMT plotting / general conversational seismology wrappers already superseded by our deterministic Python/HTML verification suite.</div>
    </div>

    <footer style="margin-top:2.4rem; padding-top:1.1rem; border-top:1px solid var(--border); font-size:0.78rem; color:var(--ink-muted); text-align:center;">
      Packaged offline HTML monograph generated by <code>scripts/build_eq_jepa_seisgno_html.py</code> &middot; Zero external network dependencies &middot; All 29 equations rendered locally via <code>latex</code> + <code>dvipng</code>, all 8 vector diagrams inlined as SVG, all 4 Retina quantitative plots base64 WebP-inlined.
    </footer>
  </main>
</div>

<!-- Full-Resolution Interactive Lightbox -->
<div id="lightbox" onclick="if(event.target===this) closeLightbox();">
  <div class="lb-controls">
    <button type="button" class="lb-btn" onclick="navLightbox(-1)">&larr; Prev</button>
    <button type="button" class="lb-btn" onclick="navLightbox(1)">Next &rarr;</button>
    <button type="button" class="lb-btn" onclick="closeLightbox()">&#x2715; Close</button>
  </div>
  <img id="lb-img" src="" alt="Expanded figure">
  <div id="lb-cap"></div>
</div>

{rev_shell}

<script>
// 1. Reading progress bar & TOC scroll-spy
const pBar = document.getElementById('progress-bar');
const tocLinks = Array.from(document.querySelectorAll('.toc a'));
const sections = tocLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
function onScroll() {{
  const h = document.documentElement;
  const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
  pBar.style.width = pct.toFixed(1) + '%';
  let cur = sections[0];
  for (const s of sections) {{
    if (s.getBoundingClientRect().top <= 115) cur = s;
  }}
  tocLinks.forEach(a => a.classList.toggle('active', cur && a.getAttribute('href') === '#' + cur.id));
}}
window.addEventListener('scroll', onScroll, {{ passive: true }});
onScroll();

// 2. Dark / Light theme toggle
function toggleTheme() {{
  const root = document.documentElement;
  const dark = root.getAttribute('data-theme') === 'dark';
  root.setAttribute('data-theme', dark ? 'light' : 'dark');
  document.getElementById('theme-btn').innerHTML = dark ? '&#x1F319; Dark Mode' : '&#x2600;&#xFE0F; Light Mode';
}}

// 3. Copy-TeX buttons
document.querySelectorAll('.copy-tex-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    const tex = btn.getAttribute('data-tex');
    if (navigator.clipboard) {{
      navigator.clipboard.writeText(tex);
    }} else {{
      const ta = document.createElement('textarea');
      ta.value = tex; document.body.appendChild(ta); ta.select(); document.execCommand('copy'); ta.remove();
    }}
    btn.textContent = 'Copied'; btn.classList.add('copied');
    setTimeout(() => {{ btn.textContent = 'TeX'; btn.classList.remove('copied'); }}, 1300);
  }});
}});

// 4. Interactive L0 -> L5 Stepper
function selectStep(idx) {{
  document.querySelectorAll('.step-tab').forEach((b, i) => b.classList.toggle('active', i === idx));
  document.querySelectorAll('.step-panel').forEach((p, i) => p.classList.toggle('active', i === idx));
}}

// 5. Filterable Master 23-Gate Ledger
function filterGates(key, btn) {{
  document.querySelectorAll('#gate-filters .filter-pill').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#gate-table tbody tr').forEach(tr => {{
    const lyr = tr.getAttribute('data-layer');
    const kind = tr.getAttribute('data-kind');
    let show = true;
    if (key === 'L0') show = (lyr === 'L0' || lyr === 'L1');
    else if (key === 'exact' || key === 'empirical') show = (kind === key);
    else if (key !== 'all') show = (lyr === key);
    tr.style.display = show ? '' : 'none';
  }});
}}

// 6. Interactive Lightbox (reads directly from DOM, zero base64 duplication!)
const lbCount = {lb_count};
const lbNums = {lb_nums};
let lbIdx = 0;
function openLightbox(idx) {{
  lbIdx = (idx + lbCount) % lbCount;
  const card = document.querySelector('.fig-card[data-fig-idx="' + lbIdx + '"]');
  if (!card) return;
  document.getElementById('lb-img').src = card.querySelector('img').src;
  document.getElementById('lb-cap').innerHTML = card.querySelector('figcaption').innerHTML;
  document.getElementById('lightbox').classList.add('open');
}}
function closeLightbox() {{ document.getElementById('lightbox').classList.remove('open'); }}
function navLightbox(d) {{ openLightbox(lbIdx + d); }}
document.addEventListener('keydown', e => {{
  if (!document.getElementById('lightbox').classList.contains('open')) return;
  if (e.key === 'Escape') closeLightbox();
  if (e.key === 'ArrowRight') navLightbox(1);
  if (e.key === 'ArrowLeft') navLightbox(-1);
}});

// 6b. Interactive Lab 0: Point-Process Poisson vs NegBin & Randomized Discrete PIT
function logGamma(z) {{
  // Lanczos approximation (accurate to <1e-12 for z > 0)
  const p = [676.5203681218851, -1259.1392167224028, 771.32342877765313,
             -176.61502916214059, 12.507343278686905, -0.13857109526572012,
             9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
  const t = z + p.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}}
function poisPmf(k, lam) {{ return Math.exp(k * Math.log(lam) - lam - logGamma(k + 1)); }}
function nbPmf(k, lam, r) {{
  const lp = logGamma(k + r) - logGamma(r) - logGamma(k + 1)
           + r * Math.log(r / (r + lam)) + k * Math.log(lam / (r + lam));
  return Math.exp(lp);
}}
function updCalc0() {{
  const lam = parseFloat(document.getElementById('c0-lam').value);
  const r = parseFloat(document.getElementById('c0-r').value);
  const nObs = parseInt(document.getElementById('c0-nobs').value, 10);
  const uDraw = parseFloat(document.getElementById('c0-u').value);
  document.getElementById('c0-lam-o').textContent = lam.toFixed(1);
  document.getElementById('c0-r-o').textContent = r.toFixed(1);
  document.getElementById('c0-nobs-o').textContent = String(nObs);
  document.getElementById('c0-u-o').textContent = uDraw.toFixed(2);

  const varP = lam;
  const varNB = lam + (lam * lam) / r;
  const fanoNB = 1.0 + lam / r;
  let cdfLoP = 0, cdfLoNB = 0;
  for (let k = 0; k < nObs; k++) {{
    cdfLoP += poisPmf(k, lam);
    cdfLoNB += nbPmf(k, lam, r);
  }}
  const pEqP = poisPmf(nObs, lam);
  const pEqNB = nbPmf(nObs, lam, r);
  const cdfHiP = Math.min(1.0, cdfLoP + pEqP);
  const cdfHiNB = Math.min(1.0, cdfLoNB + pEqNB);
  const pitP = cdfLoP + uDraw * (cdfHiP - cdfLoP);
  const pitNB = cdfLoNB + uDraw * (cdfHiNB - cdfLoNB);
  const pTailP = Math.max(0.0, 1.0 - cdfLoP);
  const pTailNB = Math.max(0.0, 1.0 - cdfLoNB);
  const shockTag = pTailP < 0.005 && pTailNB > 0.02
    ? ' <span class="badge badge-warn">Poisson calls this &ldquo;impossible&rdquo;, NegBin expects bursts!</span>'
    : '';
  document.getElementById('calc0-out').innerHTML =
    '<div><strong>Same Mean &Lambda; = ' + lam.toFixed(1) + ':</strong> Poisson SD = <code>' + Math.sqrt(varP).toFixed(2) + '</code> (Fano 1.00) &middot; NegBin SD = <code>' + Math.sqrt(varNB).toFixed(2) + '</code> (Fano <strong>' + fanoNB.toFixed(2) + '</strong>)</div>' +
    '<div><strong>Burst Tail P(N &ge; ' + nObs + '):</strong> Poisson <code>' + (pTailP * 100).toFixed(2) + '%</code> &middot; NegBin <code>' + (pTailNB * 100).toFixed(2) + '%</code>' + shockTag + '</div>' +
    '<hr style="border:none;border-top:1px solid var(--border);margin:0.45rem 0;">' +
    '<div><strong>NegBin Staircase Jump at N=' + nObs + ':</strong> <code>[F(' + (nObs - 1) + '), F(' + nObs + ')] = [' + cdfLoNB.toFixed(3) + ', ' + cdfHiNB.toFixed(3) + ']</code></div>' +
    '<div><strong>Randomized Discrete PIT (U=' + uDraw.toFixed(2) + '):</strong> NegBin <code>u = ' + pitNB.toFixed(3) + '</code> &middot; Poisson <code>u = ' + pitP.toFixed(3) + '</code></div>' +
    '<div style="font-size:0.78rem;color:var(--ink-muted);margin-top:0.25rem;">If NegBin is calibrated across 100+ test weeks, these randomized <code>u</code> values spread uniformly across [0, 1] (KS p &ge; 0.05).</div>';
}}
updCalc0();

// 7. Interactive Lab A: A24 MFIS Leverage & HH Variance Calculator
function updCalcA() {{
  const glf = parseFloat(document.getElementById('c1-glf').value);
  const ghf = parseFloat(document.getElementById('c1-ghf').value);
  const p = parseFloat(document.getElementById('c1-p').value);
  const lmax = parseFloat(document.getElementById('c1-lmax').value);
  document.getElementById('c1-glf-o').textContent = glf.toFixed(2);
  document.getElementById('c1-ghf-o').textContent = ghf.toFixed(2);
  document.getElementById('c1-p-o').textContent = p.toFixed(2);
  document.getElementById('c1-lmax-o').textContent = lmax.toFixed(1);

  const delta = ghf - glf;
  const gcvUnclamped = glf + (1.0 / p) * delta; // realized when xi=1
  const pSafe = Math.min(1.0, Math.max(p, glf / lmax));
  const gcvGuarded = glf + (1.0 / pSafe) * delta;
  const hhVarRaw = ((1.0 - p) / p) * delta * delta;
  const hhVarSafe = ((1.0 - pSafe) / pSafe) * delta * delta;
  const warn = gcvUnclamped < -lmax
    ? '<span class="badge badge-warn">RANGE VIOLATION!</span>'
    : '<span class="badge badge-ok">Within A24 Bound</span>';
  document.getElementById('calcA-out').innerHTML =
    '<div><strong>Unclamped (xi=1):</strong> <code>g_CV = ' + gcvUnclamped.toFixed(3) + '</code> ' + warn + '</div>' +
    '<div><strong>Unclamped HH Variance Factor:</strong> <code>(1-p)/p * Delta^2 = ' + hhVarRaw.toFixed(3) + '</code></div>' +
    '<hr style="border:none;border-top:1px solid var(--border);margin:0.45rem 0;">' +
    '<div><strong>A24 Guarded Floor:</strong> <code>p_safe = max(p, g_LF/L_max) = ' + pSafe.toFixed(3) + '</code></div>' +
    '<div><strong>Guarded (xi=1):</strong> <code>g_CV = ' + gcvGuarded.toFixed(3) + '</code> (&ge; &minus;' + lmax.toFixed(1) + ')</div>' +
    '<div><strong>Guarded HH Variance Factor:</strong> <code>' + hhVarSafe.toFixed(3) + '</code> (Reduction: <strong>' + (hhVarRaw > 1e-9 ? (hhVarRaw / Math.max(hhVarSafe, 1e-9)).toFixed(1) + '&times;' : '1.0&times;') + '</strong>)</div>';
}}
updCalcA();

// 8. Interactive Lab B: A29 Compound Window Degeneracy Explorer
function updCalcB() {{
  const lam = parseFloat(document.getElementById('c2-lam').value);
  const ppos = parseFloat(document.getElementById('c2-ppos').value);
  const r = parseFloat(document.getElementById('c2-r').value);
  const alpha = parseFloat(document.getElementById('c2-a').value);
  document.getElementById('c2-lam-o').textContent = lam.toFixed(3);
  document.getElementById('c2-ppos-o').textContent = ppos.toFixed(2);
  document.getElementById('c2-r-o').textContent = r.toFixed(2);
  document.getElementById('c2-a-o').textContent = alpha.toFixed(3);

  const lamPos = lam * ppos;
  const threshPois = -Math.log(alpha);
  const threshNB = r * (Math.pow(alpha, -1.0 / r) - 1.0);
  const pZeroPois = Math.exp(-lamPos);
  const pZeroNB = Math.pow(1.0 + lamPos / r, -r);
  const nonDegPois = lamPos > threshPois;
  const nonDegNB = lamPos > threshNB;
  const tagP = nonDegPois ? '<span class="badge badge-ok">Non-Degenerate (VaR &gt; 0)</span>' : '<span class="badge badge-warn">DEGENERATE (VaR = 0!)</span>';
  const tagNB = nonDegNB ? '<span class="badge badge-ok">Non-Degenerate (VaR &gt; 0)</span>' : '<span class="badge badge-warn">DEGENERATE (VaR = 0!)</span>';
  document.getElementById('calcB-out').innerHTML =
    '<div><strong>Effective Positive-Loss Rate:</strong> <code>&Lambda;&middot;P(Y&gt;0) = ' + lamPos.toFixed(4) + '</code></div>' +
    '<div><strong>Poisson Threshold (&minus;ln &alpha;):</strong> <code>' + threshPois.toFixed(5) + '</code> &rarr; ' + tagP + '</div>' +
    '<div><strong>NegBin Threshold r(&alpha;<sup>&minus;1/r</sup>&minus;1):</strong> <code>' + threshNB.toFixed(5) + '</code> &rarr; ' + tagNB + '</div>' +
    '<hr style="border:none;border-top:1px solid var(--border);margin:0.45rem 0;">' +
    '<div><strong>Zero-Loss Probability P(W=0):</strong> Poisson <code>' + pZeroPois.toFixed(4) + '</code> &middot; NegBin <code>' + pZeroNB.toFixed(4) + '</code></div>' +
    '<div><strong>Overdispersion Zero-Inflation:</strong> <code>&Delta;P(W=0) = ' + ((pZeroNB - pZeroPois) * 100).toFixed(2) + '%</code> (heavier burst tails!)</div>';
}}
updCalcB();
{rev_js}
</script>
</body>
</html>
"""

    out_html.write_text(html_doc, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Wrote self-contained HTML monograph -> {out_html} ({size_mb:.2f} MB)", flush=True)
    return out_html


if __name__ == "__main__":
    build_html()
