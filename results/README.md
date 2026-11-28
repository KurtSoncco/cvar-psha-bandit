# Results

Generated figures, JSON summaries, and markdown writeups from experiment and audit runs. **Markdown writeups are tracked; PNG/PDF/NPZ/checkpoint artifacts are gitignored** (except the curated `l0_l3/` subtree).

| Folder | Experiment / Pipeline | Key Artifacts |
|---|---|---|
| [`agentic_psha/`](agentic_psha/SUMMARY.md) | End-to-end L0→L5 H-JEPA PSHA | [`DEEP_AUDIT_REPORT.md`](agentic_psha/DEEP_AUDIT_REPORT.md), [`SUMMARY.md`](agentic_psha/SUMMARY.md), [`RECONCILIATION_SUMMARY.md`](agentic_psha/RECONCILIATION_SUMMARY.md), `deep_audit_summary.json`, `summary.json` |
| [`l0_l3/`](l0_l3/README.md) | Curated L0–L3 validation build | Vetted California catalog, `spectra.npz`, floatCSEP results |
| [`1node/`](1node/README.md) | GMM bandit | `learning_curves.png`, `cvar_convergence.png`, `ess_comparison.png`, `summary.json` |
| [`3node/`](3node/README.md) | Logic tree | same + `final_policies.png` |
| [`continuous/`](continuous/README.md) | Continuous `θ` | CVaR/ESS plots + `continuous_theta_comparison.png` |
| [`spatial/`](spatial/README.md) | Portfolio | CVaR/ESS + `fault_mag_mass.png` |
| [`hazard_curve_example/`](hazard_curve_example/README.md) | Mean + fractile curves | [`SUMMARY.md`](hazard_curve_example/SUMMARY.md), hazard-curve PNGs |

Verdict-panel figures (optional): `python scripts/plot_verdict_panels.py` writes `results/verdict_panels/`.
