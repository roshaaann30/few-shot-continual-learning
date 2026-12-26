#!/usr/bin/env bash
# GPU queue for docs/PREREGISTRATION.md, fold by fold:
#   tune_fold_resnet_fK -> fold_resnet_fK -> ncp_{resnet,dino}_fK -> tune_fold_dino_fK
#   -> fold_dino_fK, for K = 0..4, then dino_maml_convergence.
# Configs are regenerated after every tuning step (scripts/make_fold_configs.py), so each
# evaluation uses the finished tuning result. Every step is resumable: tuning keeps one row
# per trial, few-shot runs keep per-seed partials. Logs: logs/<config>.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
gen() { uv run --offline --no-sync python scripts/make_fold_configs.py > /dev/null; }
finished() { ls results/runs/"$1"-*.json >/dev/null 2>&1 && grep -lq '"status": "finished"' results/runs/"$1"-*.json; }
run() {
  if [ ! -f "configs/$1.yaml" ]; then echo "== $1 skipped (no config)"; return; fi
  if finished "$1"; then echo "== $1 already finished"; return; fi
  echo "== $1 start $(date -u +%FT%TZ)"
  uv run --offline --no-sync fscl run "configs/$1.yaml" > "logs/$1.log" 2>&1
  echo "== $1 done $(date -u +%FT%TZ)"
}
tune() {
  if [ -f "results/tuning/$1/best.json" ]; then echo "== $1 already tuned"; return; fi
  echo "== $1 start $(date -u +%FT%TZ)"
  uv run --offline --no-sync fscl run "configs/$1.yaml" > "logs/$1.log" 2>&1
  echo "== $1 done $(date -u +%FT%TZ)"
  gen
}
gen
for k in 0 1 2 3 4; do
  tune "tune_fold_resnet_f$k"
  run "fold_resnet_f$k"
  gen
  run "ncp_resnet_f$k"
  run "ncp_dino_f$k"
  tune "tune_fold_dino_f$k"
  run "fold_dino_f$k"
done
run dino_maml_convergence
echo "== fold queue complete $(date -u +%FT%TZ)"
