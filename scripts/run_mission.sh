#!/usr/bin/env bash
# GPU queue for the 10-seed study, in dependency order. Waits for the tuning result first.
#   tune_main -> configs -> fewshot_main10 (also saves 10 ProtoNet checkpoints)
#   -> continual_h6_imagenet + continual_h6_protoinit -> fewshot_aug_basic/extended
# Each step is resumable (few-shot runs keep per-seed partials), so re-running after an
# interruption continues where it stopped. Logs: logs/<config>.log
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
while [ ! -f results/tuning/tune_main/best.json ]; do sleep 300; done
uv run --offline --no-sync python scripts/make_mission_configs.py
run() {
  if ls results/runs/"$1"-*.json >/dev/null 2>&1 && grep -lq '"status": "finished"' results/runs/"$1"-*.json; then
    echo "== $1 already finished"; return
  fi
  echo "== $1 start $(date -u +%FT%TZ)"
  uv run --offline --no-sync fscl run "configs/$1.yaml" > "logs/$1.log" 2>&1
  echo "== $1 done $(date -u +%FT%TZ)"
}
run fewshot_main10
run continual_h6_imagenet
run continual_h6_protoinit
run fewshot_aug_basic
run fewshot_aug_extended
echo "== mission queue complete $(date -u +%FT%TZ)"
