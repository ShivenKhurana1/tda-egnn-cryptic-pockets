#!/bin/zsh
# Phase 322e re-scoring: every reported number from the deployed inference (mean over apo, ligand-free PDB siblings and the AlphaFold DB
# model). Converts the Phase 322e prediction file into the three arms, runs the unchanged analysis scripts on each, and regenerates the
# benchmark page, the paper figures and the ISEF figures from the deployed arm.
# usage: rescore_all.sh <phase322e_all_preds.pt> [phase310_test_preds.pt phase299_test_preds.pt phase306_cv_preds.pt]
set -e
PY=/Users/shivenkhurana/.pyenv/versions/3.11.0/bin/python3
R=$(cd "$(dirname "$0")/.." && pwd)
IN=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); OUT=$(dirname "$IN")/an; mkdir -p "$OUT"
P310=${2:-/tmp/p310_out/phase310_test_preds.pt}; P299=${3:-/tmp/p299_out/phase299_test_preds.pt}; P306=${4:-/tmp/p306_out/phase306_cv_preds.pt}
ALL=${IN%.pt}_allavg.pt; SIB=${IN%.pt}_sibavg.pt
$PY "$R/phase322/allavg_preds.py" "$IN" "$ALL"
$PY "$R/phase321/sibavg_preds.py" "$IN" "$SIB"
for arm in all sib apo; do
  case $arm in all) f=$ALL;; sib) f=$SIB;; apo) f=$IN;; esac
  echo "== analyze311 [$arm]"; $PY "$R/phase311/analyze311.py" "$f" "$OUT/external_$arm.json" "$P310"
  echo "== analyze313 [$arm]"; $PY "$R/phase313/analyze313.py" "$f" "$R/phase313/phase313b_manifest.json" "$R/phase313/p2rank313.json" "$OUT/prospective_$arm.json"
done
echo "== benchmark page"; cd "$R/benchmark"
$PY ours_final.py "$IN" && mv ours_final.json ours_final_apo.json
$PY ours_final.py "$ALL"
$PY cryptic_head2head.py "$ALL"
$PY build_data.py && $PY make_fig.py
echo "== figures"; cd "$R/figures/isef"
$PY prep_isef_data.py "$P310" "$P299" "$P306" "$ALL"
cp "$OUT/external_all.json" data/external_stack3.json
$PY make_isef_figures.py
cd "$R/figures" && $PY gen_figures.py "$ALL"
echo "done: $OUT"
