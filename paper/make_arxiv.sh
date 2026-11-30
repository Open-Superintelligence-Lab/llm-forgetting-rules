#!/bin/sh
# Packs an arXiv upload: paper.tex, the style file and the six figures, test-compiled, then tarred.
set -e
cd "$(dirname "$0")"
OUT="$PWD/arxiv"
rm -rf "${OUT:?}"
mkdir -p "$OUT"
sed 's|\\graphicspath{{figures/}}|\\graphicspath{{./}}|' paper.tex > "$OUT/main.tex"
cp icml2026.sty "$OUT/"
for f in fig1_idea fig2_clock fig3_one_curve fig4_holdouts fig5_parts fig6_prediction; do cp "figures/$f.pdf" "$OUT/"; done
( cd "$OUT" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.out 2>&1 )
( cd "$OUT" && find . -type f ! -name 'main.tex' ! -name 'icml2026.sty' ! -name 'fig*.pdf' -delete )
tar -czf arxiv-submission.tar.gz -C "$OUT" .
tar -tzf arxiv-submission.tar.gz
