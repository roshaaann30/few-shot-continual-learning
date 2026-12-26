#!/usr/bin/env bash
# Reproduces the first studies, in dependency order (later ones: run_mission.sh, run_folds.sh,
# run_fair.sh). ~5 h on an RTX 2050 (4 GB).
set -euo pipefail
mkdir -p logs
run() { echo "== $1 $(date -u +%FT%TZ)"; uv run fscl run "configs/$1.yaml" > "logs/$1.log" 2>&1; tail -n 2 "logs/$1.log"; }
[ -f artifacts/ssl/resnet18_simclr.pt ] && [ -z "${FORCE_SSL:-}" ] || run ssl_simclr  # -> artifacts/ssl/resnet18_simclr.pt
run fewshot_representations
run continual_mvtec
run continual_neu
run continual_mvtec_1shot
run fewshot_main               # -> artifacts/fewshot/protonet_meta_*.pt (needed by protoinit)
run continual_mvtec_protoinit
uv run fscl report --out docs/figures
echo "== done $(date -u +%FT%TZ)"
