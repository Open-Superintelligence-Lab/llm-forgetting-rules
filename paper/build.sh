#!/bin/sh
# Builds the paper PDF from paper.tex and the figures. Needs a LaTeX install with latexmk.
set -e
cd "$(dirname "$0")"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper.tex > build.log 2>&1
cp build/paper.pdf PAPER.pdf
echo "wrote paper/PAPER.pdf"
