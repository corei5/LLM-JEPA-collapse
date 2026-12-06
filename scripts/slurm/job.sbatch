#!/bin/bash
# One array task: runs PACK consecutive lines of an experiment file concurrently on one GPU.
# Submit with scripts/slurm/submit.sh.
#SBATCH --requeue
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR}"; cd "${REPO}" || exit 1
FILE="$1"; PACK="${PACK:-1}"
mapfile -t LINES < <(grep -vE '^\s*(#|$)' "${FILE}")
echo "job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} on $(hostname) | $(date)"
pids=()
for ((j = 0; j < PACK; j++)); do
  i=$((SLURM_ARRAY_TASK_ID * PACK + j))
  [ "${i}" -ge "${#LINES[@]}" ] && break
  read -r -a F <<< "${LINES[$i]}"
  log="experiments/${F[0]}/logs/${F[1]}.log"; mkdir -p "$(dirname "${log}")"
  bash scripts/run_task.sh "${F[@]}" >> "${log}" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "${p}" || rc=1; done
exit ${rc}
