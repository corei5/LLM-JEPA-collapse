# llm_jepa: the Python package

Fine-tune any Hugging Face language model with a **JEPA term** (LLM-JEPA and its variants), and measure whether
that term **collapses**.

LLM-JEPA adds a second loss to fine-tuning: the embedding of a question is trained to predict the embedding of its
answer. This loss is minimised by mapping every input to the same vector. This package trains with the published
recipe or with variants that prevent this collapse, and it includes the diagnostics to tell which one happened.
It is the installable version of the code in `src/` of this repository: on the same inputs its losses and
gradients are identical to it.

## Installation

```bash
pip install git+https://github.com/corei5/LLM-JEPA-collapse.git
# with Hub datasets, YAML configs and Parquet files
pip install "llm-jepa-kit[all] @ git+https://github.com/corei5/LLM-JEPA-collapse.git"
# or, from a clone of this repository
pip install -e .
```

Requires Python ≥ 3.9, PyTorch ≥ 2.1, transformers ≥ 4.45 and peft ≥ 0.13. Install PyTorch for your CUDA version
first (see pytorch.org). The tests and the code were run with torch 2.8, transformers 4.57.6 and peft 0.17.1.

## Quick start

```bash
llm-jepa presets                       # the training objectives
llm-jepa train --preset jepa-ve --model Qwen/Qwen2-1.5B-Instruct \
               --train-file train.jsonl --output-dir runs/jepa_ve --lr 1e-4
llm-jepa eval      --run runs/jepa_ve --data test.jsonl --metric exact --out runs/jepa_ve/test.json
llm-jepa diagnose  --run runs/jepa_ve --data test.jsonl            # did the JEPA term collapse?
llm-jepa diversity --run runs/jepa_ve --data test.jsonl --n-samples 8
```

The same in Python:

```python
from llm_jepa import TrainConfig, JepaTrainer, load_trained, load_rows, evaluate, embed_pairs, collapse_report

cfg = TrainConfig.from_preset("jepa-ve", model="Qwen/Qwen2-1.5B-Instruct",
                              train_file="train.jsonl", output_dir="runs/jepa_ve", lr=1e-4)
JepaTrainer(cfg).train()

model, tok = load_trained("runs/jepa_ve")
test = load_rows("test.jsonl")
print(evaluate(model, tok, test, metric="exact")["summary"])
u, a = embed_pairs(model, tok, test, k_pred=cfg.k_pred)
print(collapse_report(u, a)["gates"])
```

## Training objectives (presets)

| Preset | What it trains |
|---|---|
| `sft` | Plain supervised fine-tuning: next-token loss on the answer only. The baseline. |
| `llm-jepa` | The published LLM-JEPA recipe (Huang, LeCun and Balestriero, 2025): `1 − cos(question, answer)` at a `[PRED]` token, unchanged. Its JEPA term collapses within a few steps. |
| `jepa-ve` | JEPA-VE: VICReg variance + covariance, an EMA stop-gradient target and an MLP predictor. A JEPA term that stays alive. |
| `jepa-vicreg` | JEPA term with VICReg only. |
| `jepa-ema` | JEPA term with EMA target and predictor only (BYOL-style). |
| `jepa-infonce` | Contrastive JEPA term: InfoNCE with in-batch and queued negatives. |

A preset is only a starting point: every setting can be changed (`llm-jepa train --help` lists all of them).
The most useful ones:

| Setting | Meaning |
|---|---|
| `lam` | weight of the JEPA term |
| `k_pred` | number of `[PRED]` tokens appended to the question |
| `last_token` | read-out token: `auto` (the last content token, works with any chat template) or a fixed offset |
| `layer`, `pool` | read-out layer (`-1` = final) and `last` token or `mean` pooling |
| `view_format` | `paper` (lone user / assistant turns) or `as_user` (both views as user turns, for strict templates) |
| `ema_momentum`, `predictor_hidden` | EMA target and predictor head (0 = off) |
| `lam_vic`, `lam_cov`, `vic_bank` | VICReg weights and the number of earlier embeddings used for its statistics |
| `jepa_loss`, `nce_temp`, `nce_bank` | `cosine` or `infonce` |
| `jepa_norm` | divide the JEPA term by samples (published) or by answer tokens |
| `use_lora`, `lora_rank`, `lora_target_modules` | LoRA (default: every linear layer) or full fine-tuning |
| `stop_on_collapse_after` | stop a run whose JEPA term has collapsed after this step |
| `shuffle_pairs`, `jepa_ratio` | controls: mismatched pairs, JEPA term on a share of the steps |

Settings can also come from a config file:

```bash
llm-jepa init-config --preset jepa-ve -o my_run.yaml     # edit it, then
llm-jepa train --config my_run.yaml --seed 23             # flags override the file
```

## Models

Any causal language model on the Hugging Face Hub that has a chat template can be used. The 19 models of the paper
were tested; `llm-jepa models` lists them with short aliases (e.g. `--model qwen3_1.7b`). The families are Qwen2,
Qwen3, Llama 3, OLMo 2, Granite 3.3/4.2, SmolLM2/3 and Liquid LFM2. LoRA is placed on every linear layer under
each architecture's own layer names. The read-out token is found from the text, so new chat templates need no
configuration. A template that changes the user text is reported before training starts.

## Data

Training and test files can be `.jsonl`, `.json`, `.csv`, `.tsv` or `.parquet`. You can also use a Hub dataset:
`hf:<name>[:<config>]`, with the split chosen by `--train-split` or `--split`. The row format is detected:

```jsonc
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"prompt": "...", "completion": "..."}
{"question": "...", "answer": "..."}
{"instruction": "...", "input": "...", "output": "..."}
```

Other column names: `--question-field`, `--answer-field` (and `--system-field`, `--system-prompt`). Rows may be
multi-turn; the last assistant turn is trained. To build the JEPA views from different text than the training
prompt, add `view_question` and `view_answer` to a row. For example, a multiple-choice question can use its context
and the correct ending instead of the four options and the answer letter.

## Evaluation and diagnostics

* `eval`: greedy answers scored with `exact`, `gsm8k` (final number after `####`), `contains` or `choice` (A–D).
  In Python, any function `f(prediction, gold) -> bool` can be used as the metric.
* `diversity`: several answers per prompt are sampled. For each prompt it reports the share of distinct answers,
  the answer entropy, distinct-n, self-similarity, compressibility, accuracy per sample and pass@n.
* `diagnose`: embeds the question and answer views as in training and reports four measures. *Margin* is
  cos(matched) − cos(unmatched). *Retrieval* is how often a question's own answer is its nearest. It also gives the
  effective rank and the total variance. Each is computed on the raw and on the centred (`_c`) embeddings. A
  collapsed term shows margin ≈ 0 and a raw cosine ≈ 1. Rule-of-thumb ratings (`gates`) are printed. Use them on a
  few hundred rows or more: the effective rank cannot exceed the number of rows.

During training, `train_log.jsonl` records the losses and the same diagnostics (`buf_margin`, `eff_rank_u`, ...)
over the last `diag_bank` embeddings, so collapse is visible while it happens.

## Output of a run

```
runs/jepa_ve/
├── llm_jepa_config.json   every setting
├── train_log.jsonl        losses, learning rate, collapse diagnostics per logged step
├── result.json            steps, time, whether the collapse guard stopped the run
└── final/                 LoRA adapter (or full model) + tokenizer (+ predictor.pt)
```

`load_trained("runs/jepa_ve")` loads the base model with the adapter merged. You can also load a LoRA adapter
directly with peft (`PeftModel.from_pretrained`).

## Notes

* Gradient accumulation is exact: the loss of each optimizer step is normalised over all of its micro-batches. The
  effective batch is `micro_batch_size × grad_accum` (paper: 4 × 4).
* The paper settings: LoRA rank 32, 4 epochs, effective batch 16, bf16, cosine schedule with 5 % warm-up and seeds
  82, 23, 37. Learning rates were chosen per objective on a validation split.
* JEPA objectives run extra forward passes (two views, plus the EMA target). Expect roughly 1.5–2.5× the time of SFT.

## Tests

```bash
pip install -e ".[dev]"
pytest            # tests/package: CPU only, about 15 s, a tiny random model, no downloads
```

## Citation

```bibtex
@inproceedings{collapse-without-convergence,
  title     = {Collapse Without Convergence: A Pre-Registered Study of Representation and Output
               Homogenization in 19 Language Models},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2027}
}
```

The published recipe (`llm-jepa` preset) follows [LLM-JEPA](https://github.com/galilai-group/llm-jepa)
(Huang, LeCun and Balestriero, 2025). Apache 2.0 licence.
