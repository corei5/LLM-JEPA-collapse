"""Download the base models of configs/models.tsv into the Hugging Face cache.

    python scripts/download_models.py                      # all 19 models (about 160 GB in bf16)
    python scripts/download_models.py qwen2_1.5b smol2_360m

Qwen2-1.5B-Instruct is pinned to the revision of the original LLM-JEPA study. The Llama checkpoints come from the
unsloth mirrors, whose safetensors shards are byte-identical to the gated meta-llama repositories.
"""
import csv
import os
import sys

from huggingface_hub import snapshot_download

REVISIONS = {"Qwen/Qwen2-1.5B-Instruct": "ba1cf1846d7df0a0591d6c00649f57e798519da8"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rows = list(csv.DictReader(open(os.path.join(ROOT, "configs", "models.tsv")), delimiter="\t"))
want = set(sys.argv[1:])
for r in rows:
    if want and r["key"] not in want:
        continue
    print(r["hf_id"], "->", snapshot_download(r["hf_id"], revision=REVISIONS.get(r["hf_id"])))
