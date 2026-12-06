"""generation.py - greedy generation shared by the scorers (eval_exact.py, eval_gsm8k.py)."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import chat_text  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_all(args, rows):
    """Greedy answers for rows of {"messages": [system, user, assistant]}, with the training chat template.
    args: model, adapter ("none" or a LoRA folder), batch_size, max_new_tokens."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    if args.adapter and args.adapter.lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()  # merged: faster generation
    model.eval()
    prompts = [chat_text(tok, r["messages"][:2], add_generation_prompt=True) for r in rows]  # same template as training
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    ge = model.generation_config.eos_token_id
    eos_ids = {int(x) for x in ([ge] if isinstance(ge, int) else (ge or []))}
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    eos_ids = sorted(eos_ids)
    print("stop token ids:", eos_ids, [tok.convert_ids_to_tokens(i) for i in eos_ids], flush=True)
    preds = [None] * len(rows)
    t0 = time.time()
    for s in range(0, len(order), args.batch_size):
        idx = order[s: s + args.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 repetition_penalty=1.0,  # some generation configs set 1.1: greedy decoding uses none
                                 eos_token_id=eos_ids, pad_token_id=tok.pad_token_id, use_cache=True)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            preds[i] = t.strip()
        print(f"generated {min(s + args.batch_size, len(order))}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    return preds
