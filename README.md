# Collapse Without Convergence

Code, data and results for the paper

> **Collapse Without Convergence: A Pre-Registered Study of Representation and Output Homogenization in 19 Language Models**

LLM-JEPA adds a JEPA term to language-model fine-tuning: the embedding of a question is trained to predict the
embedding of its answer. The term is minimised when every input is mapped to the same vector. This repository
measures what happens when it is: inside the model (representations), across models, and in what the models say.

<p align="center">
  <img src="figures/fig_teaser.png" width="430" alt="Collapse inside the model, unchanged outputs">
</p>

**Main findings**

- The JEPA term of the published recipe collapses in all 462 runs, within a median of 10 training steps.
- The collapse stays inside the model. Neither the collapsed term nor a repaired one that stays alive (JEPA-VE:
  VICReg + EMA target) changes accuracy (pooled difference +0.00 points; effects beyond 0.25 points are ruled out),
  the diversity of sampled answers, or the agreement between models.
- One shared direction minimises the loss without removing input-specific information: the raw cosine of every
  pair is about 1.00, but the centred embeddings still pair each question with its answer.
- What does homogenize outputs is shared fine-tuning: after SFT, models of different families make errors almost
  as correlated as two seeds of one model (φ = 0.74 vs. 0.80).

---

## Contents

```
.
├── src/                 training, losses, evaluation and diagnostics
│   ├── core.py          data, views, LoRA, LM loss, JEPA losses (cosine, VICReg, EMA, InfoNCE, equivariance), diagnostics
│   ├── train.py         one training loop for every arm (sft / static / jepa)
│   ├── generation.py    greedy generation shared by the scorers
│   ├── eval_exact.py    exact-match accuracy (Synth, Turk, HellaSwag, Rotten Tomatoes, NQ-Open, Yelp)
│   ├── eval_gsm8k.py    final-answer accuracy (GSM8K)
│   ├── eval_diversity.py  diversity of sampled answers (RQ5)
│   ├── dump_embeddings.py, embed_diagnostics.py   fp32 test embeddings and collapse diagnostics
│   ├── probe_alignment.py, lexical_baseline.py    question-answer pairing probes and a surface-overlap control
│   ├── edits.py         counterfactual answer edits (equivariance experiments)
│   └── make_splits.py   pilot train/validation split
├── configs/
│   ├── models.tsv       the 19 models (Hugging Face ids, family, architecture, size tier)
│   └── experiments/     one file per experiment, one line per run (2,076 runs in total)
├── scripts/             run one line / a whole file locally or on SLURM, data and model download, layer probe
├── analysis/            aggregation of finished runs, statistics, and every figure of the paper
├── results/             aggregated results of all runs of the paper (the input of every figure)
├── figures/             all paper figures (PDF + PNG)
├── datasets/            the seven datasets (train/test) and their SHA-256 sums
├── tests/               CPU unit tests (tiny random models, no GPU needed); tests/package/ for llm_jepa
├── llm_jepa/            the same method as an installable Python package (see PACKAGE.md)
├── examples/            examples for the package
└── pyproject.toml       makes the repository installable with pip
```

## Use it as a Python package

To apply LLM-JEPA or JEPA-VE to your own data and models, without the experiment scripts:

```bash
pip install git+https://github.com/corei5/LLM-JEPA-collapse.git
llm-jepa presets
llm-jepa train --preset jepa-ve --model Qwen/Qwen2-1.5B-Instruct --train-file train.jsonl --output-dir runs/jepa_ve
llm-jepa diagnose --run runs/jepa_ve --data test.jsonl      # did the JEPA term collapse?
```

```python
from llm_jepa import TrainConfig, JepaTrainer
JepaTrainer(TrainConfig.from_preset("jepa-ve", model="Qwen/Qwen2-1.5B-Instruct",
                                    train_file="train.jsonl", output_dir="runs/jepa_ve")).train()
```

Six objectives (SFT, the published recipe, JEPA-VE, VICReg-only, EMA-only, InfoNCE), any Hugging Face chat model,
several data formats, LoRA or full fine-tuning, and evaluation, diversity and collapse diagnostics.
See [PACKAGE.md](PACKAGE.md). The rest of this README is about reproducing the paper.

## Installation (reproducing the paper)

Python 3.11 and a CUDA GPU for training. The analysis and figures run on a CPU.

```bash
git clone <this repository> llm-jepa-homogenization && cd llm-jepa-homogenization
conda create -n llm-jepa python=3.11 -y && conda activate llm-jepa
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Prepare the data (builds the pilot splits used for model selection and checks every file against
`datasets/SHA256SUMS`), then download the models you need:

```bash
bash scripts/prepare_data.sh
python scripts/download_models.py qwen2_1.5b        # one model
python scripts/download_models.py                   # all 19 models (about 160 GB)
```

Check the installation (CPU, a few minutes):

```bash
python tests/test_core.py          # losses, views, gradient accumulation, EMA, diagnostics
python tests/test_archs.py         # every model family through the training code (tiny random weights; fetches configs from the Hub)
```

## Quick start

**1. Reproduce every figure from the shipped results (CPU, about one minute).**

```bash
python analysis/figures.py          # Figures 3-9
python analysis/teaser_figure.py    # Figure 1
python analysis/overview_figure.py  # Figure 2
```

**2. Train and evaluate one model.** One line of an experiment file is one run:

```
EXPERIMENT  RUN_NAME         STAGE  DATASET  [src/train.py arguments]
phase0      synth_sft_s82    full   synth    --arm sft --lr 2e-4 --seed 82
```

```bash
bash scripts/run_experiment.sh configs/experiments/smoke.txt      # every arm, 40 steps each (~10 min on one GPU)
bash scripts/run_experiment.sh configs/experiments/phase0.txt     # the replication: published recipe vs SFT
```

Each run trains, scores the test set, and (for full runs) stores fp32 test embeddings and collapse diagnostics in
`experiments/<EXPERIMENT>/runs/<RUN_NAME>/`. Finished runs are skipped, so an interrupted file can simply be started
again. To run a subset, filter the lines first:

```bash
grep qwen3_1.7b configs/experiments/models_primary.txt > my_runs.txt
bash scripts/run_experiment.sh my_runs.txt
```

**3. Call the trainer directly.**

```bash
# SFT baseline
python src/train.py --arm sft --model Qwen/Qwen2-1.5B-Instruct \
    --train_file datasets/synth_train.jsonl --out_dir runs/sft --lr 1e-4

# published LLM-JEPA recipe (static cosine JEPA term, k predictor tokens)
python src/train.py --arm static --lam 1 --k 1 --model Qwen/Qwen2-1.5B-Instruct \
    --train_file datasets/synth_train.jsonl --out_dir runs/static --lr 1e-4

# JEPA-VE: VICReg + EMA stop-gradient target + MLP predictor, a JEPA term that does not collapse
python src/train.py --arm jepa --lam 1 --k 1 --views_dropout off --lam_vic 0.1 --lam_cov 0.001 \
    --ema_m 0.996 --pred_mlp 1024 --sched cosine --warmup_frac 0.05 --lr_min 1e-6 \
    --model Qwen/Qwen2-1.5B-Instruct --train_file datasets/synth_train.jsonl --out_dir runs/jepa_ve --lr 1e-4

python src/eval_exact.py --model Qwen/Qwen2-1.5B-Instruct --adapter runs/jepa_ve/adapter_epoch4 \
    --data datasets/synth_test.jsonl --out runs/jepa_ve/test_eval.json
```

`python src/train.py --help` lists every option. Any causal LM on the Hugging Face Hub can be used with
`--model <id> --last_token auto`; `tests/test_archs.py <id>` checks a new architecture on the CPU first.

## Reproducing the paper

| Research question | Experiment files (`configs/experiments/`) | Runs |
|---|---|---:|
| RQ1 Does the published recipe replicate? | `phase0`, `datasets` | 57 |
| RQ2 When and how does the JEPA term collapse? | `phase1` | 12 |
| RQ3 Does a living JEPA term help? (JEPA-VE, ablations, controls) | `phase2_vicsweep`, `phase2_pilot`, `phase2_full`, `controls`, `phase3`, `phase4a_pilot`, `phase4b`, `lambda_pilot` | 152 |
| RQ4 Does the result hold across 19 models and 7 datasets? | `zeroshot`, `models_primary`, `models_secondary` | 1,267 |
| RQ5 / RQ6 Do outputs homogenize (diversity, cross-model agreement)? | `diversity` (after the training runs) | 583 |
| Base-model layer probe (Figures 8, 9) | `bash scripts/probe_layers.sh` | 1 |

The whole study used about 870 A100-hours. On a SLURM cluster each file can be submitted as a job array:

```bash
PARTITION=gpu ACCOUNT=my_account bash scripts/slurm/submit.sh configs/experiments/models_primary.txt
PARTITION=gpu PACK=4 bash scripts/slurm/submit.sh configs/experiments/phase2_pilot.txt   # 4 small runs per GPU
```

Then collect the runs and redraw the figures:

```bash
python analysis/aggregate.py        # experiments/ -> results/*.json
python analysis/figures.py
python analysis/teaser_figure.py --emb_sft experiments/phase0/runs/synth_sft_s82/emb/test_fp32.npz \
                                 --emb_static experiments/phase0/runs/synth_static_s82/emb/test_fp32.npz
```

**Settings.** LoRA rank 32 on every linear layer, 4 epochs, effective batch 16, AdamW, bf16, cosine schedule with
5% warm-up (the replication, `phase0`, keeps the original linear schedule). Learning rates were chosen per arm on the pilot validation split (never on the test set) and are fixed
in the experiment files. Seeds 82, 23 and 37. JEPA-VE runs whose JEPA term is dead after step 1,000 (margin below 0.01) are
stopped by a collapse guard (`--kill_after 1000`) and not evaluated. The effective batch is always 16; on GPUs with
less than 40 GB set `TRAIN_FAST="--micro_bs 4 --accum 4"` (same objective, the loss is normalised over the whole
accumulation window).

## Results

`results/` holds the aggregated results of every run in the paper; the figures are drawn only from these files.

| File | Content |
|---|---|
| `runs.json` | one record per run: model, dataset, arm, settings, accuracy, collapse step and final diagnostics |
| `paired.json` | each JEPA configuration against SFT, paired by seed, with a two-level bootstrap 95% interval |
| `curves.json` | training curves of every JEPA run (margin, cosines, effective rank) |
| `probe.json` | layer-wise pairing probe of the untrained model |
| `diversity.json` | sampled-answer diversity per run and paired contrasts against SFT; cross-model agreement |
| `agreement_stats.json` | chance-corrected error correlation (κ, φ) between models and between seeds of one model |
| `teaser.json` | the cosine matrices of Figure 1 |

## Figures

| | File | Script |
|---|---|---|
| Fig. 1 | `fig_teaser` – collapse inside the model, unchanged outputs | `analysis/teaser_figure.py` |
| Fig. 2 | `fig_overview` – method and study design | `analysis/overview_figure.py` |
| Fig. 3 | `fig_panel_effects` – accuracy, JEPA − SFT, per model and dataset | `analysis/figures.py` |
| Fig. 4 | `fig_rq2_margin_static` – margin during training, published recipe vs JEPA-VE | `analysis/figures.py` |
| Fig. 5 | `fig_rq3_gate_map` – final margin vs effective rank of every JEPA run | `analysis/figures.py` |
| Fig. 6 | `fig_rq5_entropy_effects` – answer entropy, JEPA − SFT | `analysis/figures.py` |
| Fig. 7 | `fig_rq4_zeroshot_heatmap` – zero-shot accuracy of the base models | `analysis/figures.py` |
| Fig. 8 | `fig_rq3_layer_probe_raw` – pairing signal across layers of the base model | `analysis/figures.py` |
| Fig. 9 | `fig_rq2_base_probe_cosine` – raw cosines across layers of the base model | `analysis/figures.py` |

<p align="center">
  <img src="figures/fig_overview.png" width="800" alt="Method and study design">
</p>
<p align="center">
  <img src="figures/fig_panel_effects.png" width="800" alt="Accuracy difference per model and dataset">
</p>

## Data

`datasets/` contains the seven datasets in chat format (`{"messages": [system, user, assistant]}`), taken unchanged
from the original LLM-JEPA repository: Synth and Turk (natural language to regular expressions), GSM8K, HellaSwag,
Rotten Tomatoes, NQ-Open and Yelp. The original licences of these datasets apply. `scripts/prepare_data.sh`
re-downloads a missing file from a pinned commit and verifies all checksums.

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

## Acknowledgements and licence

The training code builds on [LLM-JEPA](https://github.com/galilai-group/llm-jepa) (Huang, LeCun and Balestriero,
2025), whose recipe is reproduced unchanged as the `static` arm. Released under the Apache 2.0 licence (`LICENSE`).
