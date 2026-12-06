#!/bin/bash
# Prepare the data: the seven datasets ship with the repository in datasets/. Any file that is missing is fetched
# from the original LLM-JEPA repository at a pinned commit. Then the pilot train/validation splits used for model
# selection are built (seed 1234, 5% of the training file) and every file is checked against datasets/SHA256SUMS.
#   bash scripts/prepare_data.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "${REPO}"
source scripts/env.sh
UPSTREAM="https://raw.githubusercontent.com/galilai-group/llm-jepa"
COMMIT="ea0017c654ad917066ff32afc88276bea8ca5f7e"
DATASETS="synth turk gsm8k hellaswag rotten_tomatoes nq_open yelp"
for ds in ${DATASETS}; do
  for split in train test; do
    f="datasets/${ds}_${split}.jsonl"
    [ -s "${f}" ] || curl -fsSL "${UPSTREAM}/${COMMIT}/${f}" -o "${f}"
  done
  [ -f "datasets/pilot/${ds}/pilot_val.jsonl" ] || \
    "${PY}" src/make_splits.py --src "datasets/${ds}_train.jsonl" --out_dir "datasets/pilot/${ds}" > /dev/null
done
(cd datasets && sha256sum --quiet -c SHA256SUMS) && echo "data ready: datasets/ (all checksums match)"
