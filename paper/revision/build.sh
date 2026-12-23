#!/usr/bin/env bash
# Build the revision draft: ./build.sh [output folder]   (needs latexmk and elsarticle)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/build}
mkdir -p "$out"
cp "$here"/*.tex "$here"/*.bib "$here"/confusion_*.pdf "$here/../eaai/references_eaai.bib" "$out"/
grep -v '^#' "$here/../eaai/figure_map.txt" | grep -v '^Figure_S' | while read -r new old; do cp "$here/../figures/$old" "$out/$new"; done
cd "$out"
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript_revision.tex >build.log 2>&1 || { tail -40 build.log; exit 1; }
pdfinfo manuscript_revision.pdf | grep Pages
