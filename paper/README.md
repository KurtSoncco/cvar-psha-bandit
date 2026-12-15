# EQ-JEPA + SeisGNO Manuscript Submodule (`paper/`)

Self-contained scientific manuscript targeting ***npj Natural Hazards*** (Nature Portfolio), documenting the **EQ-JEPA (L0–L5) + SeisGNO** physics-guided world model for unbiased tail-risk PSHA and Bayes-consistent infrastructure resilience control.

## Contents
- `main.tex` / `main.pdf`: Main *npj Natural Hazards* manuscript (Title, Abstract, Introduction, Results, Discussion, Methods, References, Data/Code Availability).
- `supplementary.tex` / `supplementary.pdf`: Comprehensive Supplementary Information (Notes S1–S8 with full mathematical derivations, 27-gate verification ledger Table S1, OLM comparative ablation Table S2, and Supplementary Figures S1–S2).
- `npj_nature.sty`: Nature Portfolio two-column article & single-column supplementary LaTeX style.
- `references.bib`: Curated 38-entry BibTeX bibliography.
- `scripts/generate_paper_figures.py`: Reproducible figure generator producing all 6 main figures (`fig1`–`fig6`) and 2 supplementary figures (`figS1`–`figS2`) directly from verified code outputs and `../results/agentic_psha/`.
- `figures/`: Vector `.pdf` and 300-DPI `.png` publication figures.

## Quick Build
```bash
cd paper
make figs   # Regenerate all 8 publication figures from verified code & data
make main   # Compile main.pdf (pdflatex + bibtex)
make supp   # Compile supplementary.pdf (pdflatex + bibtex)
```

## Exporting as a Standalone Git Submodule (Optional)
This directory is organized as a self-contained submodule so it works immediately on any clone of `cvar-psha-bandit` without broken external submodule links. Whenever you create a dedicated Overleaf or GitHub repository for the paper, you can split it into an independent git submodule in one command:
```bash
git subtree split --prefix=paper -b paper-standalone
git push <paper-remote-url> paper-standalone:main
```
