# EQ-JEPA + SeisGNO Coauthor Briefing (Branch `filippo`)

- **Interactive Offline HTML Monograph (with In-Page Commenting & GitHub Sync)**:
  - Live preview: [`htmlpreview.github.io`](https://htmlpreview.github.io/?https://github.com/KurtSoncco/cvar-psha-bandit/blob/filippo/docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html)
  - Direct file: [`eq_jepa_seisgno_architecture_and_stats.html`](./eq_jepa_seisgno_architecture_and_stats.html) (click **Download raw file** to open offline)
  - **How to comment**: Click the `💬` icon next to any section, equation, SVG drawing, figure, or gate row right inside the HTML page, add your notes, then click **🚀 Submit All to GitHub** (creates a structured `coauthor-review` issue that Antigravity retrieves and executes automatically via `python scripts/fetch_coauthor_reviews.py`).
- **Full Audit Ledger**: [`results/agentic_psha/SEISGNO_AUDIT_REPORT.md`](../../results/agentic_psha/SEISGNO_AUDIT_REPORT.md)
- **Unit Tests**: **13 / 13 PASS** (`python -m unittest discover -s tests -v`)

## 1. End-to-End Factorized Architecture (L0 → L5 + SeisGNO)

```mermaid
flowchart LR
  subgraph EXO["Exogenous Hazard World Model (Hard Invariant I1: d lambda / d a = 0)"]
    L0["L0: Two-Scale H-JEPA\nSlow GRU + Fast Transformer\nHT Subsample (A1-A2) + I2 Additivity (A5)\nBG Kostrov (A4) + OOF NB r(z_t) (A7)"]
    L1["L1: Rotated-Fault Space\nK Anisotropic Gaussians + KDE Floor\nGauss-Legendre p_in_disc (A6)\nClustered ETAS S-Test (G05)"]
    L2["L2: Latent GM Generator\nBaker-Jayaram PCA (eps, z_gm)\nExact PSA H_psa (A11)\nAfshari-Stewart D_5-95 (A12)\nGirsanov Tilt w <= 1/eps_def"]
    L0 --> L1 --> L2
  end

  subgraph ACT["Action-Conditioned Structural Mechanics, Tail Estimation & Control"]
    L3["L3: SeisGNO (Fid 3) + NLTHA (Fid 2)\nFrame Graph G + P-Delta K_G\nResidual-on-Linear Modal Op (G16, G19)\nMember GSM-PICNN 2nd Law (G17)\nCitardauq Energy Proj (G18)\nConformal Indicator eta -> FEM (G20)"]
    L4["L4: 4-Level Cornuet DM-AMIS + MFIS\nAnalytic Weight Bound W_max (G11')\nTier-A (p=1) + Tier-B (pi>0) Unbiased (G22)\nTier-C Envelope + Fissler-Ziegel (I3)\nZhang-Stephens PSIS k_hat_ZS"]
    L5["L5: POMDP-MPC & Graph Retrofit\nCRN Particle Belief (A31)\nWindow A29/A30 Bracket (G23)\n17-Pt Mixture Signed VoI (A33-A34)\nExact MCKP DP (A36) + O(|E|) Danskin"]
    L3 --> L4 --> L5
  end

  L2 --> L3
  L4 -. "Proposal Adaptation q_t Only (p Fixed)" .-> L0
  L4 -. "Tier-A/B Oracle Queries" .-> L3
  L5 -. "Graph & Belief Updates Only (Right of I1)" .-> L3
```

## 2. Verification Figures

### Figure 1 — SeisGNO Zero-Shot 10-Story Waveform, Cross-Topology Scaling & Energy Contraction (`G18`)
![SeisGNO zero-shot 10-story displacement and energy contraction](./figures/fig1_seisgno_zeroshot_and_energy.png)

### Figure 2 — Ground-Truth-Free Indicator `eta`, Split-Conformal Bound (`r=0.831`, `100%` Cov.) & Exact Gates (`G16–G21`)
![SeisGNO online error indicator and conformal calibration](./figures/fig2_seisgno_error_indicator_conformal.png)

### Figure 3 — Gate `G22` 200-Rep Unbiasedness (`-0.63%` Tier-A+B vs `-14.49%` Det.-Only), L4 `8.32x` VRF & Fissler–Ziegel Surface
![Gate G22 unbiasedness, L4 CVaR VRF, and Fissler-Ziegel surface](./figures/fig3_g22_mfis_unbiasedness_and_l4_cvar.png)

### Figure 4 — L2 Afshari–Stewart Duration (`A12`), L5 Signed Preposterior VoI (`A33–A34`) & `O(|E|)` Graph-Retrofit Sensitivities
![L2 duration scaling, L5 signed VoI, and graph retrofit sensitivities](./figures/fig4_l0_l2_l5_statistical_verification.png)

## 3. Focused Integration Next Steps (Zero Bloat)
1. **GPU Production Retrain**: Run [`scripts/run_seisgno_hjepa_adastra.slurm`](../../scripts/run_seisgno_hjepa_adastra.slurm) to retrain `l0_hjepa_v4.pt` (`A1–A5+A7`) and train SeisGNO for 120 epochs on 60+ frames.
2. **QuakeMind + AgentSeismo (Strictly Upstream / Offline)**:
   - `GMProcess` (QuakeMind) → expand L2's 94-record `spectra.npz` bank (`G07`, `G13`, `A12`).
   - `SeisBench -> PyOcto/GaMMA -> NonLinLoc` + AgentSeismo distilled consensus VLM screener → strictly upstream catalog QC before `MultiScaleCatalogDataset` (zero LLM inside L3/L4 numerical loop!).
   - `SKHASH` + `SourceSpec` → warm-start L1 fault orientations & L2 stress-drop covariates.
3. **FEMA P-58 Consequence Map (`A22`)**: Drop-in replacement for the illustrative parametric EDP→loss proxy in L3.
