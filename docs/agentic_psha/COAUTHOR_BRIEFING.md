# Co-Author Briefing — Unified `EQ-JEPA + SeisGNO` Architecture (`G01–G27`)

This unified release merges the 2026 four-pillar Joint-Embedding Predictive Architecture upgrades (`T-JEPA`, `EO-JEPA`, `PI-JEPA`, and `Agentic-JEPA`), 3D inclined rectangular finite-fault geometry, and Clef System-1/System-2 JEV Semantic Configurator cascade with the thermodynamics-informed **`SeisGNO`** physics-projected graph neural operator (`fidelity=3`), 16-D Cornuet DM-AMIS, 3-Tier Multi-Fidelity Importance Sampling (MFIS), and Exact Multiple-Choice Knapsack + Common-Shock Rockafellar–Uryasev portfolio control.

## 1. Key Manuscripts & Interactive Monograph

1. **LaTeX Publication Manuscript**: [`docs/agentic_psha/eq_jepa_unified_monograph.tex`](eq_jepa_unified_monograph.tex) — full mathematical equations, latent-space atlas, training & control objectives, assumptions `A0.1–A5.4`, and the 6 True-JEPA world-model critiques.
2. **Markdown Equations & Critique Companion**: [`docs/agentic_psha/EQ_JEPA_EQUATIONS_OBJECTIVES_LATENTS_AND_CRITIQUE.md`](EQ_JEPA_EQUATIONS_OBJECTIVES_LATENTS_AND_CRITIQUE.md) — Mermaid dataflow diagram, latent representation dictionary, resolved audit ledger (`D1–D14`, `F1–F13`), and remote GPU workflow.
3. **Interactive HTML Monograph & Co-Author Review Drawer**: [`docs/agentic_psha/eq_jepa_seisgno_architecture_and_stats.html`](eq_jepa_seisgno_architecture_and_stats.html) — interactive architecture primer, publication figures, and paragraph-level annotation/review export.
4. **Certified `G01–G27` Verification Ledger**: [`results/agentic_psha/UNIFIED_G01_G27_AUDIT_REPORT.md`](../../results/agentic_psha/UNIFIED_G01_G27_AUDIT_REPORT.md) and [`results/agentic_psha/seisgno_hjepa_verification.json`](../../results/agentic_psha/seisgno_hjepa_verification.json).

## 2. Reproducing All Checks Locally & on NVIDIA A10 / Adastra MI250X GPUs

### Local Unit Tests & Unified `G01–G27` Verification
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m cvar_psha.mcp_server --self-test
.\.venv\Scripts\python.exe scripts/train_unified_hjepa_seisgno_gpu.py --smoke-test
.\.venv\Scripts\python.exe scripts/run_seisgno_hjepa_verification.py
.\.venv\Scripts\python.exe scripts/render_eq_jepa_seisgno_figures.py
.\.venv\Scripts\python.exe scripts/build_eq_jepa_seisgno_html.py
```

### Full GPU Retraining on Lambda NVIDIA A10 (24 GB VRAM, CUDA 13.0) via WSL SSH
```bash
cd /mnt/c/Users/kurt-/Desktop/eqjepa
bash scripts/sync_and_run_lambda_a10.sh ubuntu@170.9.21.84 ~/eqjepa_unified
```
