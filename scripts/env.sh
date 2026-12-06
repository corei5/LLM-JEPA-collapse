# Shared settings for the shell scripts in scripts/. Every value can be overridden from the environment.
PY="${PY:-python}"                                   # interpreter with the packages of requirements.txt
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Extra arguments for every training run. The effective batch is always 16. The loss is normalised over the whole
# accumulation window, so micro-batch 16 x accumulation 1 gives the same language-modelling objective as 4 x 4 in
# fewer, larger steps. On GPUs with less than 40 GB use TRAIN_FAST="--micro_bs 4 --accum 4".
TRAIN_FAST="${TRAIN_FAST:---micro_bs 16 --accum 1 --no_grad_ckpt}"
EVAL_BS="${EVAL_BS:-64}"                             # generation batch size of the scorers
