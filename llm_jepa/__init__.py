"""llm_jepa - fine-tune language models with a JEPA term, and check whether it collapses.

Quick start:

    from llm_jepa import TrainConfig, JepaTrainer
    cfg = TrainConfig.from_preset("jepa-ve", model="Qwen/Qwen2-1.5B-Instruct",
                                  train_file="train.jsonl", output_dir="runs/jepa_ve")
    JepaTrainer(cfg).train()

Presets: sft, llm-jepa (the published recipe), jepa-ve, jepa-vicreg, jepa-ema, jepa-infonce
(see llm_jepa.describe_presets()).
"""
__version__ = "0.1.0"

from .config import PRESETS, TrainConfig, describe_presets, preset_names
from .data import build_example, collate, load_rows, normalise_row, view_messages
from .diagnostics import collapse_report, effective_rank, embedding_diagnostics, format_report
from .embeddings import embed_pairs
from .evaluation import METRICS, diversity, evaluate, final_number, generate, sample_diversity
from .losses import EmaTarget, Predictor, RowBank, cosine_sum, infonce_sum, vicreg
from .modeling import load_for_training, load_trained
from .models import TESTED_MODELS, resolve_model
from .objective import Objective
from .trainer import JepaTrainer, train

__all__ = [
    "__version__", "TrainConfig", "PRESETS", "preset_names", "describe_presets",
    "JepaTrainer", "train", "Objective",
    "load_rows", "normalise_row", "view_messages", "build_example", "collate",
    "load_for_training", "load_trained", "TESTED_MODELS", "resolve_model",
    "generate", "evaluate", "diversity", "sample_diversity", "final_number", "METRICS",
    "embed_pairs", "collapse_report", "format_report", "embedding_diagnostics", "effective_rank",
    "cosine_sum", "infonce_sum", "vicreg", "Predictor", "EmaTarget", "RowBank",
]
