#!/usr/bin/env bash
# Resume the experiment chain after fewshot_representations and the continual studies.
set -euo pipefail
mkdir -p logs
run() { echo "== $1 $(date -u +%FT%TZ)"; uv run fscl run "configs/$1.yaml" >> "logs/$1.log" 2>&1; tail -n 2 "logs/$1.log"; }
run fewshot_main
run continual_mvtec_protoinit
uv run fscl report --out docs/figures
echo "== done $(date -u +%FT%TZ)"
