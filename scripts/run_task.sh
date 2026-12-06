#!/bin/bash
# Run one experiment line: train -> evaluate -> (full stage) fp32 test embeddings + collapse diagnostics.
# A finished run (file DONE) is skipped; an unfinished one is removed and restarted from scratch.
#
#   bash scripts/run_task.sh EXP NAME STAGE DATASET [train.py arguments ...]
#
#   STAGE pilot     train on datasets/pilot/<ds>/pilot_train.jsonl, score on pilot_val.jsonl (model selection)
#   STAGE full      train on datasets/<ds>_train.jsonl, score on datasets/<ds>_test.jsonl
#   STAGE zeroshot  score the base model (no training) on the test set
#   STAGE diversity sample 8 answers per prompt from a base model or a finished run (--source EXP/NAME)
# Outputs go to experiments/EXP/runs/NAME/.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "${REPO}"
source scripts/env.sh
EXP="$1"; NAME="$2"; STAGE="$3"; DS="$4"; shift 4
RUN="experiments/${EXP}/runs/${NAME}"
[ -f "${RUN}/DONE" ] && { echo "skip ${RUN} (done)"; exit 0; }
if [ -d "${RUN}" ] && [ ! -f "${RUN}/final.json" ]; then
  echo "removing unfinished ${RUN}"; rm -rf "${RUN}"
fi
scorer() { case "$1" in gsm8k) echo src/eval_gsm8k.py ;; *) echo src/eval_exact.py ;; esac; }

if [ "${STAGE}" = zeroshot ]; then
  MODEL="Qwen/Qwen2-1.5B-Instruct"
  while [ $# -gt 0 ]; do [ "$1" = --model ] && MODEL="$2"; shift; done
  mkdir -p "${RUN}"
  printf '{"arm": "zeroshot", "model": "%s", "dataset": "%s", "train_file": "", "test_file": "datasets/%s_test.jsonl"}\n' \
    "${MODEL}" "${DS}" "${DS}" > "${RUN}/args.json"
  "${PY}" "$(scorer "${DS}")" --model "${MODEL}" --adapter none --data "datasets/${DS}_test.jsonl" \
      --out "${RUN}/test_eval.json" --batch_size "${EVAL_BS}" | tail -8
  [ -f "${RUN}/test_eval.json" ] || { echo "EVAL FAILED ${NAME}"; exit 1; }
  touch "${RUN}/DONE"; exit 0
fi

if [ "${STAGE}" = diversity ]; then
  MODEL="Qwen/Qwen2-1.5B-Instruct"; ADAPTER=none; SRC=""
  while [ $# -gt 0 ]; do case "$1" in --model) MODEL="$2";; --adapter) ADAPTER="$2";; --source) SRC="$2";; esac; shift; done
  if [ -n "${SRC}" ] && [ "${SRC}" != base ]; then  # a fine-tuned run: its model and last adapter
    SRUN="experiments/${SRC%%/*}/runs/${SRC#*/}"
    MODEL=$("${PY}" -c "import json; print(json.load(open('${SRUN}/args.json'))['model'])")
    ADAPTER=$(ls -d "${SRUN}"/adapter_epoch* | sort -V | tail -1)
  fi
  mkdir -p "${RUN}"
  printf '{"arm": "diversity", "model": "%s", "dataset": "%s", "adapter": "%s", "source": "%s", "test_file": "datasets/%s_test.jsonl"}\n' \
    "${MODEL}" "${DS}" "${ADAPTER}" "${SRC:-base}" "${DS}" > "${RUN}/args.json"
  "${PY}" src/eval_diversity.py --model "${MODEL}" --adapter "${ADAPTER}" --data "datasets/${DS}_test.jsonl" --dataset "${DS}" \
      --out "${RUN}/diversity.json" --batch_size "${EVAL_BS}" | tail -14
  [ -f "${RUN}/diversity.json" ] || { echo "EVAL FAILED ${NAME}"; exit 1; }
  touch "${RUN}/DONE"; exit 0
fi

if [ "${STAGE}" = pilot ]; then
  TRAIN="datasets/pilot/${DS}/pilot_train.jsonl"; EVAL="datasets/pilot/${DS}/pilot_val.jsonl"; EVAL_OUT="${RUN}/val_eval.json"
else
  TRAIN="datasets/${DS}_train.jsonl"; EVAL="datasets/${DS}_test.jsonl"; EVAL_OUT="${RUN}/test_eval.json"
fi
if [ ! -f "${RUN}/final.json" ]; then
  # shellcheck disable=SC2086
  "${PY}" src/train.py ${TRAIN_FAST} --train_file "${TRAIN}" --val_file "${EVAL}" --test_file "datasets/${DS}_test.jsonl" \
      --out_dir "${RUN}" "$@" || { echo "TRAIN FAILED ${NAME}"; exit 1; }
fi
KILLED=$("${PY}" -c "import json; print(1 if json.load(open('${RUN}/final.json'))['killed'] else 0)")
ADAPTER=$(ls -d "${RUN}"/adapter_epoch* | sort -V | tail -1)
read -r MODEL K LAYER POOL VF LT < <("${PY}" -c "import json; a=json.load(open('${RUN}/args.json')); print(a['model'], a['k'], a.get('layer', -1), a.get('pool', 'last'), a.get('view_format', 'paper'), a.get('last_token', -3))")
if [ "${KILLED}" = 1 ]; then
  echo "run was stopped by the collapse guard: not evaluated"
else
  if [ ! -f "${EVAL_OUT}" ]; then
    "${PY}" "$(scorer "${DS}")" --model "${MODEL}" --adapter "${ADAPTER}" --data "${EVAL}" --out "${EVAL_OUT}" \
        --batch_size "${EVAL_BS}" | tail -8
    [ -f "${EVAL_OUT}" ] || { echo "EVAL FAILED ${NAME}"; exit 1; }
  fi
  if [ "${STAGE}" = full ] || [ "${EMB:-0}" = 1 ]; then
    # fp32 test embeddings with the training read-out; a second pass (batch 4, reversed rows) gives the noise share
    E="${RUN}/emb"
    for extra in "--edits" "--reverse --bs 4"; do
      tag=$([ "${extra}" = "--edits" ] && echo test_fp32 || echo test_fp32_rev)
      [ -f "${E}/${tag}.npz" ] && continue
      # shellcheck disable=SC2086
      "${PY}" src/dump_embeddings.py --val "datasets/${DS}_test.jsonl" --k "${K}" --outdir "${E}/tmp_${tag}" \
          --model "${MODEL}" --last_token "${LT}" --layer "${LAYER}" --pool "${POOL}" --view_format "${VF}" ${extra} \
          --adapters "x=${ADAPTER}" && mv "${E}/tmp_${tag}"/*.npz "${E}/${tag}.npz" && rmdir "${E}/tmp_${tag}"
    done
    "${PY}" src/embed_diagnostics.py "${E}/test_fp32.npz" --repeat "${E}/test_fp32_rev.npz" --out "${RUN}/test_diag.json" | tail -1
    [ -f "${RUN}/test_diag.json" ] || { echo "DIAG FAILED ${NAME}"; exit 1; }
  fi
fi
touch "${RUN}/DONE"
echo "finished ${NAME}"
