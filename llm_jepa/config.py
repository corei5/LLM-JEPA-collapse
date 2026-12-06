"""Training configuration and the named presets.

Every option of the trainer is a field of :class:`TrainConfig`. A preset is a set of field values for one training
objective; ``TrainConfig.from_preset(name, **overrides)`` starts from it, and any field can be changed afterwards.
The command line exposes every field as a flag (``llm-jepa train --help``).
"""
import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

OBJECTIVES = ("sft", "static", "jepa")


@dataclass
class TrainConfig:
    # ------------------------------------------------------------------ model
    model: str = "Qwen/Qwen2-1.5B-Instruct"
    """Hugging Face model id or local path of any causal language model with a chat template."""
    use_lora: bool = True
    """LoRA fine-tuning (True) or full fine-tuning of every weight (False)."""
    lora_rank: int = 32
    lora_alpha: Optional[int] = None
    """None = 2 x lora_rank."""
    lora_dropout: float = 0.1
    lora_target_modules: Optional[List[str]] = None
    """None = every linear layer of the decoder (the LM head excluded), named per architecture."""
    dtype: str = "auto"
    """auto | bf16 | fp32. auto = bf16 on a GPU that supports it, fp32 otherwise."""
    device: str = "auto"
    """auto | cuda | cuda:N | cpu | mps."""
    gradient_checkpointing: bool = True
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = None
    """Passed to from_pretrained, e.g. sdpa or flash_attention_2. None = the model's default."""

    # ------------------------------------------------------------------ data
    train_file: Optional[str] = None
    """A .jsonl / .json / .csv / .parquet file, or hf:<dataset>[:<config>] for a Hugging Face Hub dataset."""
    train_split: str = "train"
    """Split used with hf:<dataset>."""
    question_field: Optional[str] = None
    """Column holding the question / prompt. None = detected (messages, prompt/completion, question/answer, ...)."""
    answer_field: Optional[str] = None
    """Column holding the answer / completion."""
    system_field: Optional[str] = None
    """Column holding a per-row system prompt."""
    system_prompt: Optional[str] = None
    """System prompt for rows that have none."""
    max_examples: int = 0
    """0 = use every training row."""
    max_length: int = 512
    """Maximum tokens of one (prompt + answer) sequence."""
    too_long: str = "skip"
    """What to do with a longer example: skip | error."""

    # ------------------------------------------------------------------ objective
    objective: str = "jepa"
    """sft: next-token loss only. static: the published LLM-JEPA term (cosine, no regulariser).
    jepa: the configurable JEPA term (EMA target, VICReg, predictor head, InfoNCE, ...)."""
    lam: float = 1.0
    """Weight of the JEPA term (ignored for sft)."""
    k_pred: int = 1
    """Number of [PRED] tokens appended to the question view (0 = none)."""
    last_token: Union[str, int] = "auto"
    """Read-out token. auto: the last content token of each view (any chat template). An integer: a fixed offset
    from the end of the sequence (the published recipe uses -3 for Qwen, the same token as auto)."""
    view_format: str = "paper"
    """paper: [user + PRED] and a lone [assistant] turn (published recipe).
    as_user: [system, user + PRED] and [system, user = answer]; works with chat templates that reject a lone
    assistant turn."""
    layer: int = -1
    """Read-out layer: -1 = the final layer (after the final norm); L >= 0 = hidden_states[L]."""
    pool: str = "last"
    """last: the read-out token; mean: the mean over all tokens of the view."""
    views_dropout: bool = False
    """objective jepa: encode the two views with dropout on or off. The static objective (published recipe)
    always encodes them with dropout on."""
    jepa_loss: str = "cosine"
    """cosine: 1 - cos(g(u), a) (published). infonce: contrastive, the other answers of the batch are negatives."""
    nce_temp: float = 0.07
    nce_bank: int = 0
    """InfoNCE: number of earlier targets kept as extra negatives."""
    ema_momentum: float = 0.0
    """> 0: the answer view is encoded by an EMA copy of the trainable weights, without gradient."""
    predictor_hidden: int = 0
    """> 0: residual MLP predictor g(u) with this hidden size (starts as the identity)."""
    lam_vic: float = 0.0
    """VICReg variance weight (also the covariance weight when lam_cov is None)."""
    lam_cov: Optional[float] = None
    vic_gamma: float = 1.0
    vic_bank: int = 256
    """Earlier embeddings added to the VICReg statistics (a micro-batch alone is too small)."""
    jepa_norm: str = "sample"
    """sample: the JEPA sum is divided by the samples of the step (published). token: by the answer tokens, like
    the LM loss."""
    jepa_ratio: float = 1.0
    """Share of optimizer steps that use the JEPA term (1.0 = every step)."""
    shuffle_pairs: bool = False
    """Control: pair every question with the answer view of another example."""

    # ------------------------------------------------------------------ optimisation
    lr: float = 1e-4
    epochs: int = 4
    micro_batch_size: int = 4
    grad_accum: int = 4
    """Optimizer step every grad_accum micro-batches (effective batch = micro_batch_size x grad_accum)."""
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    scheduler: str = "cosine"
    """linear | cosine | constant."""
    warmup_ratio: float = 0.05
    lr_min: float = 0.0
    """Floor of the cosine schedule."""
    max_steps: int = 0
    """> 0: stop after this many optimizer steps."""
    seed: int = 82

    # ------------------------------------------------------------------ collapse monitoring
    diag_bank: int = 256
    """Embeddings kept for the logged collapse diagnostics (margin, effective rank, ...)."""
    stop_on_collapse_after: int = 0
    """> 0: from this step on, stop training when the JEPA term has collapsed (see collapse_margin)."""
    collapse_margin: float = 0.01
    """Collapsed when cos(matched pair) - cos(unmatched pair) falls below this value."""
    collapse_var_drop: float = 100.0
    """... or when the total variance of the question embeddings fell by this factor."""

    # ------------------------------------------------------------------ output
    output_dir: str = "runs/llm-jepa"
    overwrite: bool = False
    """Allow a non-empty output_dir (files in it are overwritten)."""
    log_every: int = 10
    save_every_epoch: bool = False
    verbose: bool = True

    # ------------------------------------------------------------------ helpers
    def __post_init__(self):
        if isinstance(self.last_token, str) and self.last_token != "auto":
            self.last_token = int(self.last_token)

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "TrainConfig":
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; available: {', '.join(PRESETS)}")
        values = dict(PRESETS[name]["settings"])
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        d = dict(d)
        preset = d.pop("preset", None)
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls.from_preset(preset, **d) if preset else cls(**d)

    @classmethod
    def load(cls, path: str) -> "TrainConfig":
        """Read a .json or .yaml config. A "preset" key selects the starting preset."""
        with open(path, encoding="utf-8") as f:
            if path.endswith((".yaml", ".yml")):
                try:
                    import yaml
                except ImportError as e:  # pragma: no cover
                    raise ImportError("YAML configs need PyYAML: pip install 'llm-jepa-kit[yaml]'") from e
                d = yaml.safe_load(f) or {}
            else:
                d = json.load(f)
        return cls.from_dict(d)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)

    def replace(self, **changes) -> "TrainConfig":
        return dataclasses.replace(self, **changes)

    def validate(self) -> None:
        """Raise ValueError for inconsistent settings. Called by the trainer."""
        err = []
        if self.objective not in OBJECTIVES:
            err.append(f"objective must be one of {OBJECTIVES}")
        if self.view_format not in ("paper", "as_user"):
            err.append("view_format must be paper or as_user")
        if self.pool not in ("last", "mean"):
            err.append("pool must be last or mean")
        if self.jepa_loss not in ("cosine", "infonce"):
            err.append("jepa_loss must be cosine or infonce")
        if self.jepa_norm not in ("sample", "token"):
            err.append("jepa_norm must be sample or token")
        if self.scheduler not in ("linear", "cosine", "constant"):
            err.append("scheduler must be linear, cosine or constant")
        if self.dtype not in ("auto", "bf16", "fp32"):
            err.append("dtype must be auto, bf16 or fp32")
        if self.too_long not in ("skip", "error"):
            err.append("too_long must be skip or error")
        if self.objective != "sft" and self.lam <= 0:
            err.append(f"objective {self.objective} needs lam > 0 (use objective='sft' for lam = 0)")
        if self.objective != "jepa":
            used = [n for n in ("ema_momentum", "predictor_hidden", "lam_vic", "lam_cov", "nce_bank")
                    if getattr(self, n)]
            if self.jepa_loss != "cosine":
                used.append("jepa_loss")
            if self.layer != -1:
                used.append("layer")
            if self.pool != "last":
                used.append("pool")
            if self.jepa_norm != "sample":
                used.append("jepa_norm")
            if used and self.objective == "static":
                err.append(f"{used} change the JEPA term; they need objective='jepa' (static is the published "
                           "recipe, kept unchanged)")
        if not 0.0 <= self.ema_momentum < 1.0:
            err.append("ema_momentum must be in [0, 1)")
        if not 0.0 <= self.warmup_ratio < 1.0:
            err.append("warmup_ratio must be in [0, 1)")
        if not 0.0 < self.jepa_ratio <= 1.0:
            err.append("jepa_ratio must be in (0, 1]")
        if self.micro_batch_size < 1 or self.grad_accum < 1:
            err.append("micro_batch_size and grad_accum must be >= 1")
        if self.objective == "jepa" and self.jepa_loss == "infonce" and self.micro_batch_size < 2 and not self.nce_bank:
            err.append("InfoNCE needs micro_batch_size >= 2 or nce_bank > 0 (negatives)")
        if err:
            raise ValueError("invalid TrainConfig:\n  " + "\n  ".join(err))

    @property
    def uses_views(self) -> bool:
        return self.objective != "sft"


# ---------------------------------------------------------------------------------------------------- presets
_JEPA_VE = dict(objective="jepa", lam=1.0, k_pred=1, views_dropout=False, lam_vic=0.1, lam_cov=0.001,
                ema_momentum=0.996, predictor_hidden=1024, scheduler="cosine", warmup_ratio=0.05, lr_min=1e-6)

PRESETS: Dict[str, Dict[str, Any]] = {
    "sft": {
        "description": "Plain supervised fine-tuning (next-token loss on the answer only). The baseline.",
        "settings": dict(objective="sft", lam=0.0, k_pred=0, scheduler="cosine", warmup_ratio=0.05, lr_min=1e-6),
    },
    "llm-jepa": {
        "description": "The published LLM-JEPA recipe (Huang, LeCun and Balestriero, 2025): cosine JEPA term "
                       "between the question and answer embeddings, one [PRED] token, linear schedule. Its JEPA "
                       "term collapses within a few steps.",
        "settings": dict(objective="static", lam=1.0, k_pred=1, view_format="paper", views_dropout=True,
                         scheduler="linear", warmup_ratio=0.0, lr_min=0.0),
    },
    "jepa-ve": {
        "description": "JEPA-VE: VICReg variance/covariance + EMA stop-gradient target + MLP predictor, views "
                       "without dropout. A JEPA term that does not collapse.",
        "settings": dict(_JEPA_VE),
    },
    "jepa-vicreg": {
        "description": "JEPA term with VICReg only (no EMA target, no predictor).",
        "settings": dict(_JEPA_VE, ema_momentum=0.0, predictor_hidden=0),
    },
    "jepa-ema": {
        "description": "JEPA term with an EMA stop-gradient target and MLP predictor only (BYOL-style, no VICReg).",
        "settings": dict(_JEPA_VE, lam_vic=0.0, lam_cov=0.0),
    },
    "jepa-infonce": {
        "description": "Contrastive JEPA term: InfoNCE with in-batch and queued negatives.",
        "settings": dict(objective="jepa", lam=1.0, k_pred=1, views_dropout=False, jepa_loss="infonce",
                         nce_temp=0.07, nce_bank=256, scheduler="cosine", warmup_ratio=0.05, lr_min=1e-6),
    },
}


def preset_names() -> List[str]:
    return list(PRESETS)


def describe_presets() -> str:
    lines = []
    for name, p in PRESETS.items():
        lines.append(f"{name}\n    {p['description']}")
        lines.append("    " + " ".join(f"{k}={v}" for k, v in p["settings"].items()))
    return "\n".join(lines)
