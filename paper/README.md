# EQ-JEPA + SeisGNO Manuscript Submodule (`paper/`)

Self-contained scientific manuscript targeting ***npj Natural Hazards*** (Nature Portfolio), documenting the **EQ-JEPA (L0–L5) + SeisGNO** physics-guided world model for unbiased tail-risk PSHA, pre-registered VIB Innovation-JEPA seismicity forecasting, and Pareto-gated multi-agent infrastructure resilience control.

## Contents
- `COMPREHENSIVE_WORK_EXPLANATION.md`: Self-contained technical and conceptual guide explaining the motivation, Five Hard Invariants (`I1–I5`), layer-by-layer equations (`L0–L5`), pre-registered H9 root-cause diagnosis (`Look #1` + `w = 13` forensic audit + `Look #2` additive tectonic floor + 7.08-GPU-hour CUDA `JEPA-1..4` ablations), multi-agent interaction mechanics (`Agent-1..3`, JEV `clef:cloud` System-1/System-2 cascade, `ParetoCertificationGatekeeper`, MCP server), and reproducibility commands.
- `main.tex` / `main.pdf`: Main *npj Natural Hazards* two-column manuscript (Title, Abstract, Introduction, Results including `Table 1`–`Table 2` and `Figures 1`–`7`, Discussion, Methods, References, Data/Code Availability).
- `supplementary.tex` / `supplementary.pdf`: Comprehensive single-column Supplementary Information (**Notes S1–S9** with full mathematical derivations, 29-gate verification ledger **Supplementary Table S2**, OLM comparative ablation **Supplementary Table S3**, CUDA H9 JEPA ablation matrix **Supplementary Table S4**, multi-agent interaction ablation matrix **Supplementary Table S5**, and **Supplementary Figures S1–S2**).
- `npj_nature.sty`: Nature Portfolio two-column article & single-column supplementary LaTeX style.
- `references.bib`: Curated 42-entry BibTeX bibliography.
- `scripts/generate_paper_figures.py`: Reproducible figure generator producing all 7 main figures (`fig1`–`fig7`) and 2 supplementary figures (`figS1`–`figS2`) directly from verified code outputs, `../results/agentic_psha/`, and `../audit/experiments/results/`.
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
