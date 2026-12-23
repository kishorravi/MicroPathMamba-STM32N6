#!/usr/bin/env bash
# Build the EAAI submission package: ./build.sh [output folder]   (needs latexmk, elsarticle, zip, matplotlib)
# figure_map.txt lists which file in ../figures becomes Figure_1, Figure_2, ... in the submission.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/build}
src=$out/latex_source
mkdir -p "$src"
cp "$here"/*_eaai.tex "$here"/references_eaai.bib "$src"/
grep -v '^#' "$here/figure_map.txt" | while read -r new old; do cp "$here/../figures/$old" "$src/$new"; done
cd "$src"
for f in manuscript supplementary title_page cover_letter; do
  latexmk -pdf -interaction=nonstopmode -halt-on-error "${f}_eaai.tex" >"$out/$f.log" 2>&1 || { tail -40 "$out/$f.log"; exit 1; }
  cp "${f}_eaai.pdf" "$out/"
done
cp "$here/highlights_eaai.txt" "$out/"
python3 "$here/graphical_abstract.py" "$out/graphical_abstract_eaai.pdf"
rm -f "$out"/*.zip
# separate archives, so that no file with author names travels with the anonymised source
zip -q "$out/manuscript_source_eaai.zip" manuscript_eaai.tex manuscript_eaai.bbl references_eaai.bib Figure_[0-9]*
zip -q "$out/supplementary_source_eaai.zip" supplementary_eaai.tex Figure_S*
for f in manuscript supplementary title_page cover_letter; do echo "$f: $(pdfinfo "${f}_eaai.pdf" | awk '/^Pages/{print $2}') pages"; done
