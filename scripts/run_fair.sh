#!/usr/bin/env bash
# GPU queue for docs/FAIR_TUNING.md: part A (continual), then part B fold by fold.
# Resumable: finished trials, seeds and runs are skipped. Logs: logs/<name>.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${FSCL_PYTHON:-uv run --offline --no-sync python}"
mkdir -p logs
gen() { $PY scripts/make_fair_configs.py; }
job() {  # name, result file that marks it finished, command...
  local name=$1 result=$2; shift 2
  if compgen -G "$result" > /dev/null && grep -lq '"status": "finished"\|"method_params"\|"strategy_params"' $result; then
    echo "== $name already finished"; return
  fi
  echo "== $name start $(date -u +%FT%TZ)"
  "$@" >> "logs/$name.log" 2>&1
  echo "== $name done $(date -u +%FT%TZ)"
}
run() { job "$1" "results/runs/$1-2*.json" $PY -m fscl.cli run "configs/$1.yaml"; }
tune() { job "$1" "results/tuning/$1/best.json" $PY -m fscl.cli run "configs/$1.yaml"; gen; }
gen
job tune_continual_fair results/tuning/continual_fair/best.json $PY scripts/tune_continual_fair.py
gen
for c in mvtec mvtec_1shot neu; do run "continual_fair_$c"; done
for k in 0 1 2 3 4; do
  for bb in resnet dino; do
    tune "tune_fair_${bb}_f$k"
    run "fair_${bb}_f$k"
  done
done
echo "== fair-tuning queue complete $(date -u +%FT%TZ)"
