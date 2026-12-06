"""The 19 models of the paper (all ran through this training code). Any other causal LM with a chat template
works too; a short alias from this table can be used wherever a model id is expected."""

TESTED_MODELS = {
    # alias: (Hugging Face id, family, architecture)
    "qwen2_1.5b": ("Qwen/Qwen2-1.5B-Instruct", "Qwen2", "transformer"),
    "qwen3_1.7b": ("Qwen/Qwen3-1.7B", "Qwen3", "transformer"),
    "qwen3_4b": ("Qwen/Qwen3-4B", "Qwen3", "transformer"),
    "qwen3_8b": ("Qwen/Qwen3-8B", "Qwen3", "transformer"),
    "llama32_1b": ("unsloth/Llama-3.2-1B-Instruct", "Llama 3", "transformer"),
    "llama32_3b": ("unsloth/Llama-3.2-3B-Instruct", "Llama 3", "transformer"),
    "llama31_8b": ("unsloth/Llama-3.1-8B-Instruct", "Llama 3", "transformer"),
    "olmo2_1b": ("allenai/OLMo-2-0425-1B-Instruct", "OLMo 2", "transformer"),
    "olmo2_7b": ("allenai/OLMo-2-1124-7B-Instruct", "OLMo 2", "transformer"),
    "olmo2_13b": ("allenai/OLMo-2-1124-13B-Instruct", "OLMo 2", "transformer"),
    "granite33_2b": ("ibm-granite/granite-3.3-2b-instruct", "Granite", "transformer"),
    "granite42_3b": ("ibm-granite/granite-4.2-3b", "Granite", "transformer"),
    "granite42_8b": ("ibm-granite/granite-4.2-8b", "Granite", "transformer"),
    "smol2_360m": ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM", "transformer"),
    "smol2_1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM", "transformer"),
    "smol3_3b": ("HuggingFaceTB/SmolLM3-3B", "SmolLM", "transformer"),
    "lfm2_350m": ("LiquidAI/LFM2-350M", "Liquid LFM2", "conv-attention hybrid"),
    "lfm2_1.2b": ("LiquidAI/LFM2-1.2B", "Liquid LFM2", "conv-attention hybrid"),
    "lfm2_2.6b": ("LiquidAI/LFM2-2.6B", "Liquid LFM2", "conv-attention hybrid"),
}


def resolve_model(name: str) -> str:
    """An alias of TESTED_MODELS -> its Hugging Face id; anything else is returned unchanged."""
    return TESTED_MODELS[name][0] if name in TESTED_MODELS else name


def describe_models() -> str:
    rows = [f"{'alias':14s} {'Hugging Face id':38s} {'family':12s} architecture"]
    rows += [f"{k:14s} {v[0]:38s} {v[1]:12s} {v[2]}" for k, v in TESTED_MODELS.items()]
    return "\n".join(rows)
