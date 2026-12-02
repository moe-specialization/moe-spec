#!/usr/bin/env bash
# scripts/final_runs.sh
# Every training and evaluation run still needed for the Dec 1 final report.
# Run from anywhere on a GPU node:   bash scripts/final_runs.sh [phase ...]
# With no arguments it runs phases 0 1 2 3 4 in that (priority) order.
#
#   0  re-evaluate the Oct 28 checkpoints (dense, A, B, D, F) into results/final,
#      and the untrained-router floor into results/untrained             (~10 min)
#   1  STRENGTH SWEEP: B and D at the proposal's weak value 1e-3         (~10 min)
#   2  SEEDS: B, D, F at seeds 1338, 1339; A and dense at 1338           (~40 min)
#   3  WIKITEXT CONTROL: B, D, F on random pseudo-domains                (~15 min)
#   4  C and E (aux 0.1, local and global)                               (~10 min)
#   5  optional: seeds 1338, 1339 for the weak runs of phase 1           (~20 min)
#   6  optional: seeds 1338, 1339 for C and E (aux 0.1)                  (~20 min)
#   tokens  optional: top tokens per expert for D, F, B (no training)
#   figs    figures and summary tables only (no GPU)
#
# Safe to re-run: a run whose ckpt.pt exists is not retrained, and a run whose
# result JSON exists is not re-evaluated. If a step fails the script stops;
# fix it and run the same command again to continue.
# Environment overrides: PY=python DATA=data CKPT=checkpoints
#                        RES=results/final CTRL=results/control UNTRAINED=results/untrained
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:-data}
CKPT=${CKPT:-checkpoints}
RES=${RES:-results/final}
CTRL=${CTRL:-results/control}
UNTRAINED=${UNTRAINED:-results/untrained}
mkdir -p "$RES" "$CTRL" "$UNTRAINED" logs

if ! grep -qE '^expert_hidden: *2048' configs/dense.yaml; then
  echo "ERROR: configs/dense.yaml is not the compute-matched dense model (2048). git pull first."; exit 1
fi
# The data files are only needed for training and evaluation, not for `figs`
if [[ " $* " != " figs " ]]; then
  for d in stories code math; do for s in train test; do
    [[ -f "$DATA/${d}_${s}.bin" ]] || { echo "ERROR: missing $DATA/${d}_${s}.bin (set DATA=...)"; exit 1; }
  done; done
fi

train() {   # train <run_name> <config> [--key value ...]
  local name=$1 cfg=$2; shift 2
  if [[ -f "$CKPT/$name/ckpt.pt" ]]; then
    echo ">>> $name: checkpoint exists, skipping training"
  else
    echo ">>> training $name ($cfg $*)"
    "$PY" src/train.py --config "$cfg" --run_name "$name" \
        --data_dir "$DATA" --out_dir "$CKPT" "$@" 2>&1 | tee "logs/$name.log"
  fi
}

evaluate() {   # evaluate <run_name> <results_dir>
  local name=$1 out=$2
  if [[ ! -f "$CKPT/$name/ckpt.pt" ]]; then echo "!!! $name: no checkpoint at $CKPT/$name/ckpt.pt, skipping"; return 0; fi
  if [[ -f "$out/$name.json" ]]; then echo ">>> $name: results exist, skipping eval"; return 0; fi
  echo ">>> evaluating $name -> $out"
  "$PY" src/evaluate.py --ckpt "$CKPT/$name/ckpt.pt" --data_dir "$DATA" \
      --out_dir "$out" --ablation 2>&1 | tee "logs/${name}_eval.log"
}

run() { train "$@"; evaluate "$1" "$RES"; }

phase0() {
  for n in dense run_A run_B run_D run_F; do evaluate "$n" "$RES"; done
  if [[ ! -f "$UNTRAINED/untrained_s0.json" ]]; then
    "$PY" scripts/make_untrained_ckpts.py --out_dir "$CKPT/untrained"
    "$PY" src/evaluate.py --ckpt "$CKPT/untrained/*/ckpt.pt" --data_dir "$DATA" --out_dir "$UNTRAINED"
  fi
}

phase1() {
  run run_B_weak configs/run_B_weak.yaml
  run run_D_weak configs/run_D_weak.yaml
}

phase2() {
  for s in 1338 1339; do
    for r in B D F; do run "run_${r}_s$s" "configs/run_$r.yaml" --seed $s; done
  done
  run run_A_s1338 configs/run_A.yaml --seed 1338
  run dense_s1338 configs/dense.yaml --seed 1338
}

phase3() {
  if [[ ! -f "$DATA/wiki0_train.bin" ]]; then
    if [[ ! -f "$DATA/wikitext_train.bin" ]]; then
      "$PY" data/prepare.py --out_dir "$DATA" --domains wikitext
    fi
    "$PY" scripts/make_wiki_pseudodomains.py --data_dir "$DATA"
  fi
  for r in B D F; do train "ctrl_$r" "configs/ctrl_$r.yaml"; evaluate "ctrl_$r" "$CTRL"; done
}

phase4() {
  run run_C configs/run_C.yaml
  run run_E configs/run_E.yaml
}

phase5() {
  for s in 1338 1339; do
    run "run_B_weak_s$s" configs/run_B_weak.yaml --seed $s
    run "run_D_weak_s$s" configs/run_D_weak.yaml --seed $s
  done
}

phase6() {
  for s in 1338 1339; do
    run "run_C_s$s" configs/run_C.yaml --seed $s
    run "run_E_s$s" configs/run_E.yaml --seed $s
  done
}

phasetokens() {
  "$PY" scripts/top_tokens.py --data_dir "$DATA" --out_dir results/top_tokens \
      --ckpt "$CKPT/run_F/ckpt.pt" "$CKPT/run_D/ckpt.pt" "$CKPT/run_B/ckpt.pt"
}

phasefigs() { :; }   # the summaries below always run

PHASES=("$@"); [[ ${#PHASES[@]} -eq 0 ]] && PHASES=(0 1 2 3 4)
for p in "${PHASES[@]}"; do
  echo "================ phase $p ================"; "phase$p"
done

echo "================ summaries and figures ================"
"$PY" scripts/aggregate_seeds.py --results_dir "$RES" || true
"$PY" scripts/aggregate_seeds.py --results_dir "$CTRL" || true
"$PY" src/plots.py --results_dir "$RES" || true
"$PY" scripts/final_figures.py --results_dir "$RES" --control_dir "$CTRL" \
    --untrained_dir "$UNTRAINED" --steps_dir results/oct28 || true
runs=$(ls "$RES"/run_*.json 2>/dev/null | xargs -n1 basename | sed 's/\.json$//' | grep -v step || true)
[[ -n "$runs" ]] && "$PY" scripts/ablation_checks.py --results_dir "$RES" --runs $runs \
    > "$RES/ablation_checks.txt" 2>&1 && echo "wrote $RES/ablation_checks.txt" || true
echo
echo "Done. Commit the results (not the checkpoints):"
echo "  git add results logs && git commit -m 'Final runs' && git push"
