#!/bin/bash
# Where does the question-answer pairing signal live in the untrained model? fp32 embeddings of the Synth and Turk
# pilot validation pairs at every second layer, last-token and mean pooling, both view formats, then the collapse
# diagnostics. Writes experiments/probe/base/<ds>_<view>_L<layer>_<pool>.json (Figures 8 and 9).
#   bash scripts/probe_layers.sh [model]          (default Qwen/Qwen2-1.5B-Instruct, 28 layers)
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "${REPO}"
source scripts/env.sh
MODEL="${1:-Qwen/Qwen2-1.5B-Instruct}"
OUT=experiments/probe/base; mkdir -p "${OUT}"
LAYERS="${LAYERS:-0 2 4 6 8 10 12 14 16 18 20 22 24 26 28}"
for ds in synth turk; do
  for vf in paper as_user; do
    for pool in last mean; do
      # shellcheck disable=SC2086
      "${PY}" src/dump_embeddings.py --model "${MODEL}" --val "datasets/pilot/${ds}/pilot_val.jsonl" --k 1 --outdir "${OUT}/emb" \
          --pool "${pool}" --view_format "${vf}" --layer ${LAYERS} --adapters "${ds}_${vf}=none"
      for L in ${LAYERS}; do
        "${PY}" src/embed_diagnostics.py "${OUT}/emb/${ds}_${vf}_L${L}_${pool}.npz" --out "${OUT}/${ds}_${vf}_L${L}_${pool}.json" > /dev/null
      done
    done
  done
done
echo "wrote ${OUT}/*.json"
