# Makefile for EQ-JEPA + SeisGNO Nature npj Manuscript & Supplementary Information
PYTHON ?= /lus/work/CT10/cad17607/SHARED/AL/venv/bin/python
PDFLATEX ?= pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX ?= bibtex

.PHONY: all figs main supp clean

all: figs main supp

figs:
	PYTHONPATH=../src $(PYTHON) scripts/generate_paper_figures.py

main: main.pdf

supp: supplementary.pdf

main.pdf: main.tex npj_nature.sty references.bib
	$(PDFLATEX) main.tex
	$(BIBTEX) main
	$(PDFLATEX) main.tex
	$(PDFLATEX) main.tex

supplementary.pdf: supplementary.tex npj_nature.sty references.bib
	$(PDFLATEX) supplementary.tex
	$(BIBTEX) supplementary
	$(PDFLATEX) supplementary.tex
	$(PDFLATEX) supplementary.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fls *.fdb_latexmk
