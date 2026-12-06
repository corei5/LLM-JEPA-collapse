"""eval_diversity.py - output homogenization of one model (base or base + LoRA adapter) on one dataset.

Output diversity (RQ5). For a fixed subset of test prompts (same indices for every model, rng 1234) it
draws --n_samples completions per prompt by ancestral sampling (temperature 1.0, top_p 1.0, no top_k: the model's own
distribution, no decoding-side truncation) and measures how diverse the outputs are:

  answer level   distinct_answers  number of distinct normalised final answers / n_samples (1/n = full convergence)
                 answer_entropy    Shannon entropy of the answer distribution, bits / log2(n_samples) (0..1)
  text level     distinct_1/2      unique word n-grams / all word n-grams over the n samples of a prompt
                 self_sim_2        mean pairwise Jaccard similarity of word-bigram sets (1 = identical outputs)
                 compression       gzip size of the n samples concatenated / sum of their sizes (lower = more redundant;
                                   Shaib et al., 2024, "Standardizing the measurement of text diversity")
  exploration    acc_sample        mean correctness of single samples
                 pass_at_n         a prompt counts if any of the n samples is correct (search breadth vs convergence)

Answers are normalised as in the accuracy scorers: GSM8K final number (eval_gsm8k.final_number), every other dataset the
stripped text. Writes --out (summary + per-prompt metrics + all samples).
"""
import argparse
import gzip
import json
import math
import os
import random
import sys
import time
from collections import Counter
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generation  # noqa: E402
from core import chat_text  # noqa: E402

MAX_NEW = {"gsm8k": 384}


def answer_of(text, ds):
    if ds == "gsm8k":
        import eval_gsm8k
        return eval_gsm8k.final_number(text)
    return str(text).strip()


def ngrams(toks, n):
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def prompt_metrics(samples, gold, ds):
    n = len(samples)
    ans = [answer_of(s, ds) for s in samples]
    cnt = Counter(ans)
    ent = abs(-sum(c / n * math.log2(c / n) for c in cnt.values()))
    toks = [s.split() for s in samples]
    d = {}
    for k in (1, 2):
        allg = [g for t in toks for g in ngrams(t, k)]
        d[f"distinct_{k}"] = len(set(allg)) / len(allg) if allg else 0.0
    bi = [set(ngrams(t, 2)) for t in toks]
    sims = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in combinations(bi, 2)]
    raw = [s.encode("utf-8") for s in samples]
    alone = sum(len(gzip.compress(r)) for r in raw)
    together = len(gzip.compress(b"\n".join(raw)))
    g = answer_of(gold, ds)
    correct = [a is not None and a == g for a in ans]
    return {"distinct_answers": len(cnt) / n, "answer_entropy": ent / math.log2(n) if n > 1 else 0.0,
            "distinct_1": d["distinct_1"], "distinct_2": d["distinct_2"], "self_sim_2": sum(sims) / len(sims) if sims else 1.0,
            "compression": together / alone if alone else 1.0, "acc_sample": sum(correct) / n, "pass_at_n": float(any(correct)),
            "mean_len_words": sum(len(t) for t in toks) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--data", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_prompts", type=int, default=200)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=64, help="sequences per generate call (prompts x samples)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = generation.read_jsonl(args.data)
    idx = sorted(random.Random(1234).sample(range(len(rows)), min(args.n_prompts, len(rows))))
    rows = [rows[i] for i in idx]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32).to(dev)
    if args.adapter and args.adapter.lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    ge = model.generation_config.eos_token_id
    eos = sorted({int(x) for x in ([ge] if isinstance(ge, int) else (ge or []))} | ({int(tok.eos_token_id)} if tok.eos_token_id is not None else set()))
    torch.manual_seed(args.seed)
    prompts = [chat_text(tok, r["messages"][:2], add_generation_prompt=True) for r in rows]
    per = max(1, args.batch_size // args.n_samples)
    samples, t0 = [], time.time()
    for s in range(0, len(prompts), per):
        enc = tok(prompts[s:s + per], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                                 num_return_sequences=args.n_samples, repetition_penalty=1.0,
                                 max_new_tokens=MAX_NEW.get(args.dataset, 128), eos_token_id=eos, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j in range(len(texts) // args.n_samples):
            samples.append([t.strip() for t in texts[j * args.n_samples:(j + 1) * args.n_samples]])
        print(f"sampled {len(samples)}/{len(prompts)} prompts  {time.time() - t0:.0f}s", flush=True)
    items = []
    for i, (r, smp) in enumerate(zip(rows, samples)):
        m = prompt_metrics(smp, r["messages"][2]["content"], args.dataset)
        items.append({"idx": idx[i], **m, "samples": smp})
    keys = [k for k in items[0] if k not in ("idx", "samples")]
    summary = {k: sum(x[k] for x in items) / len(items) for k in keys}
    summary.update({"n_prompts": len(items), "n_samples": args.n_samples, "temperature": args.temperature, "seconds": time.time() - t0})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "summary": summary, "items": items}, f, ensure_ascii=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
