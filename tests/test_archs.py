"""test_archs.py - CPU checks that every model family of configs/models.tsv runs through src/core.py correctly.

For each family: the REAL tokenizer and the REAL config, cut to 2 decoder layers with random weights (no checkpoint
download), then
  1 LoRA goes on every linear layer (core.lora_targets; exactly TARGET_MODULES for Llama-style Transformers)
  2 core.lm_loss_sum equals the HF loss (catches logit scaling: Granite, Falcon-H1)
  3 the read-out embedding of a row does not depend on right padding (training batches)
  4 the last-position logits do not depend on left padding (evaluation batches, src/generation.py) - the risky case
    for state-space layers, whose state would absorb pad tokens if they were not masked
  5 one micro-step of each arm (sft, static, repaired jepa with EMA + predictor + VICReg, layer 1 mean pooling)
    gives a finite loss and non-zero LoRA gradients, also with gradient checkpointing
Run:  python tests/test_archs.py [model ids ...]   (gated models are skipped if not logged in)
"""
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

import core

hf_logging.set_verbosity_error()
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = core.read_jsonl(os.path.join(REPO, "datasets", "synth_train.jsonl"))[:4]
DEFAULT = [  # one checkpoint per family (the config of the smallest size; all sizes share the architecture)
    "Qwen/Qwen2-1.5B-Instruct", "Qwen/Qwen3-0.6B", "unsloth/Llama-3.2-1B-Instruct",
    "allenai/OLMo-2-0425-1B-Instruct", "ibm-granite/granite-3.3-2b-instruct", "ibm-granite/granite-4.2-3b",
    "HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM3-3B", "LiquidAI/LFM2-350M",
    "tiiuae/Falcon-H1-0.5B-Instruct", "tiiuae/Falcon3-Mamba-7B-Instruct",
]


def tiny(mid, grad_ckpt=False):
    tok = AutoTokenizer.from_pretrained(mid)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.add_special_tokens({"additional_special_tokens": ["<|predictor_1|>"]})
    cfg = AutoConfig.from_pretrained(mid)
    cfg.num_hidden_layers = 2
    if getattr(cfg, "layer_types", None):  # LFM2 (conv / attention), hybrids: keep one layer of each kind
        kinds = list(dict.fromkeys(cfg.layer_types))
        cfg.layer_types = (kinds * 2)[:2]
        if hasattr(cfg, "full_attn_idxs"):
            cfg.full_attn_idxs = [i for i, t in enumerate(cfg.layer_types) if "attention" in t]
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32)
    m.config.use_cache = False
    core.init_predictor_embeddings(m, tok, 1)
    if grad_ckpt:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    targets = core.lora_targets(m)
    m = get_peft_model(m, LoraConfig(task_type=TaskType.CAUSAL_LM, r=4, lora_alpha=8, lora_dropout=0.0,
                                     target_modules=targets))
    for n, p in m.named_parameters():
        if "lora_B" in n:
            p.data.normal_(0, 0.05)
    return m, tok, targets


def batch(tok, rows, views=True):
    return core.collate([core.build_example(tok, r["messages"], 1, 512, views) for r in rows], tok.pad_token_id)


def check(mid):
    m, tok, targets = tiny(mid)
    linear = {n.removesuffix(".base_layer").rsplit(".", 1)[-1] for n, x in core.inner_lm(m).named_modules()
              if isinstance(x, torch.nn.Linear) and "lora" not in n and not n.endswith("lm_head")}
    if getattr(m.config, "model_type", "") in core.MAMBA_TYPES:
        linear -= core.PEFT_MAMBA_EXCLUDED
    assert set(targets) == linear, (targets, linear)
    assert any("lora_A" in n for n, _ in m.named_parameters())
    m.eval()
    b = batch(tok, ROWS, views=False)
    with torch.no_grad():  # 2: loss
        ref = m(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"]).loss
        s, n = core.lm_loss_sum(m, core.encode(m, b["input_ids"], b["attention_mask"]), b["labels"])
    assert abs(float(ref) - float(s) / n) < 1e-4 * max(1.0, float(ref)), ("loss", float(ref), float(s) / n)
    b = batch(tok, ROWS)
    with torch.no_grad():  # 3: right padding (training)
        e_b = core.last_token_embedding(core.encode(m, b["user_ids"], b["user_mask"]), b["user_mask"], "auto", b["user_pos"])
        one = batch(tok, ROWS[:1])
        e_1 = core.last_token_embedding(core.encode(m, one["user_ids"], one["user_mask"]), one["user_mask"], "auto", one["user_pos"])
    err_r = float((e_b[0] - e_1[0]).abs().max() / (e_1[0].abs().max() + 1e-9))
    assert err_r < 1e-4, ("right padding changes the embedding", err_r)
    tok.padding_side = "left"  # 4: left padding (evaluation)
    prompts = [core.chat_text(tok, r["messages"][:2], add_generation_prompt=True) for r in ROWS[:2]]
    prompts[1] += " and a much longer second prompt" * 3
    with torch.no_grad():
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        lb = core.inner_lm(m)(**enc).logits[0, -1]
        e1 = tok(prompts[:1], return_tensors="pt", add_special_tokens=False)
        l1 = core.inner_lm(m)(**e1).logits[0, -1]
    err_l = float((lb - l1).abs().max() / (l1.abs().max() + 1e-9))
    assert err_l < 1e-3, ("left padding changes the next-token logits", err_l)
    for ckpt in (False, True):  # 5: one micro-step per arm
        m, tok, _ = tiny(mid, grad_ckpt=ckpt)
        m.train()
        params = [p for p in m.parameters() if p.requires_grad]
        d = core.inner_lm(m).config.get_text_config().hidden_size
        b = batch(tok, ROWS)
        nt, ns = core.window_sizes([b])
        arms = {"sft": dict(lam=0.0), "static": dict(lam=1.0),
                "jepa": dict(lam=1.0, jepa=core.JepaConfig(layer=1, pool="mean", views_dropout=False, lam_vic=0.1),
                             state=core.JepaState(core.EmaTarget(params, 0.99), core.Predictor(d, 16), vic_bank=8))}
        for arm, kw in arms.items():
            m.zero_grad()
            lam = kw.pop("lam")
            loss, _ = core.micro_step(m, b, lam, "auto", nt, ns, torch.device("cpu"), **kw)
            loss.backward()
            assert torch.isfinite(loss), (arm, ckpt, "loss")
            g = sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)
            assert g > 0 and g == g, (arm, ckpt, "no LoRA gradient")
    return f"targets={','.join(targets)} | loss ok | pad err right {err_r:.1e} left {err_l:.1e} | 3 arms x ckpt on/off ok"


if __name__ == "__main__":
    failed = 0
    for mid in sys.argv[1:] or DEFAULT:
        try:
            print(f"PASS {mid:38s} {check(mid)}", flush=True)
        except OSError as e:
            if "gated" in str(e).lower() or "401" in str(e):
                print(f"SKIP {mid:38s} gated: accept the licence on huggingface.co and run huggingface-cli login")
            else:
                failed += 1
                print(f"FAIL {mid:38s} {e}")
        except Exception:
            failed += 1
            print(f"FAIL {mid}")
            traceback.print_exc(limit=3)
    sys.exit(1 if failed else 0)
