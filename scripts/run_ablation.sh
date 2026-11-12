#!/usr/bin/env bash
# Evaluate the five MVP checkpoints (dense, A, B, D, F) with expert ablation,
# then draw the comparison plots.
#
#   scripts/run_ablation.sh
#
# Optional overrides (environment variables):
#   CKPT_DIR=checkpoints  DATA_DIR=data  OUT_DIR=results
#   N_BATCHES=50          test batches per domain for the main metrics
#   ABLATION_BATCHES=10   test batches per domain for each ablation
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT_DIR=${CKPT_DIR:-checkpoints}
DATA_DIR=${DATA_DIR:-data}
OUT_DIR=${OUT_DIR:-results}
N_BATCHES=${N_BATCHES:-50}
ABLATION_BATCHES=${ABLATION_BATCHES:-10}
PY=${PY:-.venv/bin/python}

# 1. Check everything evaluate.py needs is present before starting a long job
missing=0
for run in dense run_A run_B run_D run_F; do
  [ -f "$CKPT_DIR/$run/ckpt.pt" ] || { echo "missing: $CKPT_DIR/$run/ckpt.pt"; missing=1; }
done
# MixedDomainLoader opens both splits, so evaluate.py needs the train files too
for d in stories code math; do
  for split in train test; do
    [ -f "$DATA_DIR/${d}_${split}.bin" ] || { echo "missing: $DATA_DIR/${d}_${split}.bin"; missing=1; }
  done
done
[ "$missing" = 0 ] || { echo "Fix the missing files above and re-run."; exit 1; }

# 2. Metrics + ablation for every checkpoint (writes <OUT_DIR>/<run>.json and PNGs)
time "$PY" src/evaluate.py \
  --ckpt "$CKPT_DIR/*/ckpt.pt" \
  --data_dir "$DATA_DIR" --out_dir "$OUT_DIR" \
  --n_batches "$N_BATCHES" --ablation --ablation_batches "$ABLATION_BATCHES"

# 3. Cross-run plots and the summary table
"$PY" src/plots.py --results_dir "$OUT_DIR"

cat <<'EOF'

Reference (MVP update, Oct 28): purity / util / NMI / mean loss
  A 0.504 / 0.863 / 0.103 / 2.875    B 0.362 / 0.999 / 0.003 / 2.889
  D 0.542 / 0.999 / 0.151 / 2.871    F 0.551 / 1.000 / 0.169 / 2.865    dense mean loss 2.965
If the table above matches, these are the same checkpoints behind the update.
EOF
