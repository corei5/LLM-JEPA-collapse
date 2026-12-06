#!/bin/bash
# Submit an experiment file as one SLURM job array (PACK lines per GPU). Finished runs are skipped, so
# re-submitting a file only runs what is missing or failed.
#
#   ACCOUNT=my_account PARTITION=gpu bash scripts/slurm/submit.sh configs/experiments/phase0.txt
#   PACK=4 GRES=gpu:1 TIME=08:00:00 bash scripts/slurm/submit.sh configs/experiments/phase2_pilot.txt
#   DRY=1 bash scripts/slurm/submit.sh configs/experiments/phase1.txt     # print the sbatch command only
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "${REPO}"
FILE="$1"
PARTITION="${PARTITION:?set PARTITION to your GPU partition}"
GRES="${GRES:-gpu:1}"; PACK="${PACK:-1}"; TIME="${TIME:-04:00:00}"; CPUS="${CPUS:-8}"; MEM="${MEM:-48G}"
MAX_PARALLEL="${MAX_PARALLEL:-16}"
N=$(grep -cvE '^\s*(#|$)' "${FILE}")
TASKS=$(( (N + PACK - 1) / PACK ))
mkdir -p experiments/slurm
CMD=(sbatch ${ACCOUNT:+--account="${ACCOUNT}"} --partition="${PARTITION}" --gres="${GRES}" ${CONSTRAINT:+--constraint="${CONSTRAINT}"}
     --cpus-per-task="${CPUS}" --mem="${MEM}" --time="${TIME}" --array="0-$((TASKS - 1))%${MAX_PARALLEL}"
     --job-name="llmjepa_$(basename "${FILE}" .txt)" --output="experiments/slurm/%x_%A_%a.out"
     --export=ALL,PACK="${PACK}" scripts/slurm/job.sbatch "${FILE}")
echo "${FILE}: ${N} runs -> ${TASKS} array tasks, ${PACK} per GPU"
if [ "${DRY:-0}" = 1 ]; then echo "${CMD[@]}"; else "${CMD[@]}"; fi
