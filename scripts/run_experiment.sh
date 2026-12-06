#!/bin/bash
# Run every line of an experiment file one after another on the local GPU. Finished runs are skipped, so the
# command can be repeated after an interruption.
#
#   bash scripts/run_experiment.sh configs/experiments/phase0.txt            # all lines
#   bash scripts/run_experiment.sh configs/experiments/phase0.txt 3 5        # lines 3 to 5 only (1-based)
#   grep qwen3_1.7b configs/experiments/models_primary.txt > my.txt && bash scripts/run_experiment.sh my.txt
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "${REPO}"
FILE="$1"; FROM="${2:-1}"; TO="${3:-1000000}"
mapfile -t LINES < <(grep -vE '^\s*(#|$)' "${FILE}")
echo "${FILE}: ${#LINES[@]} runs"
fail=0
for ((i = FROM - 1; i < ${#LINES[@]} && i < TO; i++)); do
  read -r -a F <<< "${LINES[$i]}"
  log="experiments/${F[0]}/logs/${F[1]}.log"; mkdir -p "$(dirname "${log}")"
  echo "[$((i + 1))/${#LINES[@]}] ${F[1]} -> ${log}"
  bash scripts/run_task.sh "${F[@]}" >> "${log}" 2>&1 || { echo "  failed (see ${log})"; fail=$((fail + 1)); }
done
echo "done, ${fail} failed"
