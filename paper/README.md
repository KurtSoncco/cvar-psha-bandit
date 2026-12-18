# EQ-JEPA + SeisGNO Manuscript Submodule (`paper/`)

Self-contained scientific manuscript targeting ***npj Natural Hazards*** (Nature Portfolio), documenting the **EQ-JEPA (L0–L5) + SeisGNO** physics-guided world model for unbiased tail-risk PSHA, audited L0–L1 Hawkes–Volterra and multi-scale seismicity forecasting (reconciled under `AGENTS.md §0` and [`../astra.yaml`](../astra.yaml)), and Pareto-gated multi-agent infrastructure resilience control.

## Contents
- `COMPREHENSIVE_WORK_EXPLANATION.md`: Self-contained technical and conceptual guide explaining the motivation, Five Hard Invariants (`I1–I5`), layer-by-layer equations (`L0–L5`), complete H9 & ASTRA v0.1 multiverse audit (`Look #0` → `Look #1/#2` → `Look R1/R2` complete-ETAS & `M >= 2.0` information-parity evaluations, `Gate A/B/C` & `Track 3` full gate verdicts), multi-agent interaction mechanics (`Agent-1..3`, JEV `clef:cloud` System-1/System-2 cascade, `ParetoCertificationGatekeeper`, MCP server, and [`../critique/LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md`](../critique/LECUN_ACTION_CONSEQUENCE_AND_HIERARCHICAL_LATENTS.md)), and reproducibility commands.
- `main.tex` / `main.pdf`: Main *npj Natural Hazards* two-column manuscript (Title, Abstract, Introduction, Results including `Table 1`–`Table 3` and `Figures 1`–`7`, Discussion, Methods, References, Data/Code Availability; note `.tex` sources and `.png` figures are reconciled to `Look R2` while `.pdf` recompilation is held until fresh-region blind tests complete).
- `supplementary.tex` / `supplementary.pdf`: Comprehensive single-column Supplementary Information (**Notes S1–S9** with full mathematical derivations, 29-gate verification ledger **Supplementary Table S2**, OLM comparative ablation **Supplementary Table S3**, CUDA H9 ablation matrix **Supplementary Table S4**, multi-agent interaction ablation matrix **Supplementary Table S5**, and **Supplementary Figures S1–S2**).
- `npj_nature.sty`: Nature Portfolio two-column article & single-column supplementary LaTeX style.
- `references.bib`: Curated 42-entry BibTeX bibliography.
- `scripts/generate_paper_figures.py`: Reproducible figure generator producing all 7 main figures (`fig1`–`fig7`) and 2 supplementary figures (`figS1`–`figS2`) directly from verified code outputs, `../results/`, and `../audit/experiments/results/` (supports `--png-only` to refresh 300-DPI `.png` figures without touching `.pdf` files).
- `figures/`: Vector `.pdf` and 300-DPI `.png` publication figures (`fig1`–`fig7`, `figS1`–`figS2`).

## Quick Build
```bash
cd paper
make figs   # Regenerate all 9 publication figures from verified code & data
make main   # Compile main.pdf (pdflatex + bibtex)
make supp   # Compile supplementary.pdf (pdflatex + bibtex)
```

## Exporting as a Standalone Git Submodule (Optional)
This directory is organized as a self-contained submodule so it works immediately on any clone of `cvar-psha-bandit` without broken external submodule links. Whenever you create a dedicated Overleaf or GitHub repository for the paper, you can split it into an independent git submodule in one command:
```bash
git subtree split --prefix=paper -b paper-standalone
git push <paper-remote-url> paper-standalone:main
```
