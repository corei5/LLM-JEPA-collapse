"""Loading a model for training or inference, LoRA, and the hidden-state read-out shared by every objective."""
from __future__ import annotations

import json
import os
from typing import Optional, Tuple

import torch

from .data import predictor_tokens
from .models import resolve_model

LLAMA_STYLE_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# peft refuses LoRA on the Mamba mixer's out_proj for these model types
MAMBA_TYPES = {"falcon_h1", "falcon_mamba", "mamba", "mamba2"}
CONFIG_NAME = "llm_jepa_config.json"


# ---------------------------------------------------------------------------------------------------- devices
def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def resolve_dtype(dtype: str, device: torch.device) -> torch.dtype:
    if dtype == "fp32" or device.type == "cpu":
        return torch.float32
    if dtype == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("this GPU does not support bf16; use dtype='fp32'")
        return torch.bfloat16
    # auto
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _dtype_kwarg():
    """transformers >= 4.56 calls it dtype, older versions torch_dtype."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


# ---------------------------------------------------------------------------------------------------- LoRA
def lora_targets(model):
    """LoRA on every linear layer of the decoder (lm_head excluded). For Llama-style Transformers (Qwen, Llama,
    OLMo, Granite, SmolLM, Mistral, ...) this is exactly LLAMA_STYLE_MODULES; other architectures get the same
    policy by their own layer names (e.g. Liquid LFM2, Falcon-H1, Mamba)."""
    names = {n.rsplit(".", 1)[-1] for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and not n.endswith("lm_head")}
    if getattr(model.config, "model_type", "") in MAMBA_TYPES:
        names -= {"out_proj"}
    return LLAMA_STYLE_MODULES if names <= set(LLAMA_STYLE_MODULES) else sorted(names)


def init_predictor_embeddings(model, tok, k: int) -> None:
    """Add room for the <|predictor_i|> tokens and initialise them to the mean of the real vocabulary rows."""
    ids = tok.convert_tokens_to_ids(predictor_tokens(k))
    if max(ids) >= model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tok))
    emb = model.get_input_embeddings()
    n_real = min(tok.vocab_size, emb.weight.shape[0])
    with torch.no_grad():
        mean = emb.weight[:n_real].float().mean(dim=0)
        for i in ids:
            emb.weight[i] = mean.to(emb.weight.dtype)


def load_tokenizer(name_or_path: str, k_pred: int = 0, trust_remote_code: bool = False):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if getattr(tok, "chat_template", None) is None:
        raise ValueError(f"{name_or_path} has no chat template; use an instruction-tuned model or set "
                         "tokenizer.chat_template before training")
    missing = [t for t in predictor_tokens(k_pred) if t not in tok.get_vocab()]
    if missing:
        tok.add_special_tokens({"additional_special_tokens": missing}, replace_additional_special_tokens=False)
    return tok


def load_for_training(cfg, device: torch.device, dtype: torch.dtype):
    """Model (LoRA-wrapped unless cfg.use_lora is False) and tokenizer, with the predictor tokens added."""
    from transformers import AutoModelForCausalLM

    name = resolve_model(cfg.model)
    tok = load_tokenizer(name, cfg.k_pred if cfg.uses_views else 0, cfg.trust_remote_code)
    kw = {_dtype_kwarg(): dtype, "trust_remote_code": cfg.trust_remote_code}
    if cfg.attn_implementation:
        kw["attn_implementation"] = cfg.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    model.config.use_cache = False
    if cfg.uses_views and cfg.k_pred > 0:
        init_predictor_embeddings(model, tok, cfg.k_pred)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    torch.manual_seed(cfg.seed)  # the LoRA initialisation depends on this seed
    if cfg.use_lora:
        from peft import LoraConfig, TaskType, get_peft_model
        lcfg = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=cfg.lora_rank,
                          lora_alpha=cfg.lora_alpha or 2 * cfg.lora_rank, lora_dropout=cfg.lora_dropout,
                          target_modules=cfg.lora_target_modules or lora_targets(model))
        model = get_peft_model(model, lcfg)
    else:
        if dtype != torch.float32:
            import warnings
            warnings.warn("full fine-tuning with bf16 weights: AdamW updates are in bf16; use dtype='fp32' for "
                          "exact optimizer arithmetic if memory allows")
        model.requires_grad_(True)
    model.to(device)
    return model, tok


def load_trained(run_or_model: str, adapter: Optional[str] = None, device: str = "auto", dtype: str = "auto",
                 merge: bool = True, trust_remote_code: bool = False) -> Tuple[torch.nn.Module, object]:
    """Load a model for inference.

    run_or_model: a training output folder (its config names the base model and the final adapter is used), a
    saved adapter folder, a fully fine-tuned model folder, or a plain Hugging Face model id.
    adapter: an explicit LoRA adapter folder for a plain base model id.
    """
    from transformers import AutoModelForCausalLM

    dev = resolve_device(device)
    dt = resolve_dtype(dtype, dev)
    run_or_model = resolve_model(run_or_model)
    base, adapter_dir, tok_dir = run_or_model, adapter, run_or_model
    cfg_path = os.path.join(run_or_model, CONFIG_NAME)
    if os.path.isfile(cfg_path):  # a training output folder
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        final = os.path.join(run_or_model, "final")
        if not os.path.isdir(final):
            raise FileNotFoundError(f"{run_or_model} has no final/ checkpoint (did training finish?)")
        tok_dir = final
        if cfg.get("use_lora", True):
            base, adapter_dir = resolve_model(cfg["model"]), adapter_dir or final
        else:
            base = final
        trust_remote_code = trust_remote_code or cfg.get("trust_remote_code", False)
    elif os.path.isfile(os.path.join(run_or_model, "adapter_config.json")):  # an adapter folder
        with open(os.path.join(run_or_model, "adapter_config.json"), encoding="utf-8") as f:
            base = json.load(f)["base_model_name_or_path"]
        adapter_dir = run_or_model
    if adapter_dir and os.path.isfile(os.path.join(adapter_dir, "tokenizer_config.json")):
        tok_dir = adapter_dir
    elif not os.path.isdir(tok_dir):
        tok_dir = base
    tok = load_tokenizer(tok_dir, 0, trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(base, **{_dtype_kwarg(): dt}, trust_remote_code=trust_remote_code)
    if adapter_dir and adapter_dir.lower() != "none":
        from peft import PeftModel
        if len(tok) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tok))
        model = PeftModel.from_pretrained(model, adapter_dir)
        if merge:
            model = model.merge_and_unload()
    model.to(dev)
    model.eval()
    return model, tok


# ---------------------------------------------------------------------------------------------------- read-out
def inner_lm(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def decoder(model):
    """The decoder stack without the LM head (`.model` for Transformers, `.backbone` for Mamba, ...)."""
    lm = inner_lm(model)
    return getattr(lm, lm.base_model_prefix)


def lm_logits(model, h):
    """lm_head plus the logit post-processing of the architecture's own forward(), so the loss equals the
    Hugging Face loss (Granite: logits_scaling, Falcon-H1: lm_head_multiplier, Gemma: soft-capping)."""
    lm = inner_lm(model)
    cfg = lm.config.get_text_config() if hasattr(lm.config, "get_text_config") else lm.config
    logits = lm.lm_head(h)
    if getattr(cfg, "logits_scaling", None) not in (None, 1, 1.0):
        logits = logits / cfg.logits_scaling
    if getattr(cfg, "lm_head_multiplier", None) not in (None, 1, 1.0):
        logits = logits * cfg.lm_head_multiplier
    if getattr(cfg, "final_logit_softcapping", None):
        logits = torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
    return logits


def encode(model, ids, mask, layer: int = -1):
    """Hidden states without logits. layer=-1: final layer (after the final norm); L >= 0: hidden_states[L]."""
    if layer == -1:
        return decoder(model)(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    out = decoder(model)(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True)
    return out.hidden_states[layer]


def last_token_embedding(hidden, mask, offset, pos=None):
    """Hidden state at (length + offset) of every right-padded row, or at `pos` when offset == "auto"."""
    if offset == "auto":
        if pos is None:
            raise ValueError('last_token="auto" needs the view positions from collate')
        return hidden[torch.arange(hidden.size(0), device=hidden.device), pos.to(hidden.device)]
    idx = mask.sum(dim=1) + offset
    if not bool((idx >= 0).all()):
        raise ValueError("last_token offset points before the start of a sequence")
    return hidden[torch.arange(hidden.size(0), device=hidden.device), idx]


def view_embedding(hidden, mask, offset, pool: str, pos=None):
    """One vector per row: 'last' = the read-out token; 'mean' = the mean over all real tokens."""
    if pool == "last":
        return last_token_embedding(hidden, mask, offset, pos)
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(dim=1) / m.sum(dim=1)


def hidden_size(model) -> int:
    return model.get_input_embeddings().weight.shape[1]
