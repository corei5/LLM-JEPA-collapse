"""Generation and evaluation of a trained (or base) model.

    from llm_jepa import load_trained, load_rows, evaluate
    model, tok = load_trained("runs/jepa_ve")
    report = evaluate(model, tok, load_rows("test.jsonl"), metric="exact")

Metrics: "exact" (stripped string equality), "gsm8k" (final number after "####", else the last number),
"contains" (the gold answer occurs in the prediction, case-insensitive), "choice" (the first A-D letter), or any
function f(prediction, gold) -> bool.
"""
from __future__ import annotations

import gzip
import math
import random
import re
import time
from collections import Counter
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Union

import torch

from .data import chat_text, prompt_messages

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


# ---------------------------------------------------------------------------------------------------- scorers
def _normalise_number(num: str) -> str:
    num = num.replace(",", "")
    if "." in num:
        num = num.rstrip("0").rstrip(".")
    return num


def final_number(text) -> Optional[str]:
    """The number after the last "####", else the last number in the text."""
    text = str(text).replace("$", "")
    marked = text.split("####")
    if len(marked) > 1:
        found = NUM.findall(marked[-1])
        if found:
            return _normalise_number(found[0])
    found = NUM.findall(text)
    return _normalise_number(found[-1]) if found else None


def _choice(text) -> Optional[str]:
    m = re.search(r"\b([A-D])\b", str(text))
    return m.group(1) if m else None


METRICS: Dict[str, Callable[[str, str], bool]] = {
    "exact": lambda p, g: str(p).strip() == str(g).strip(),
    "gsm8k": lambda p, g: final_number(g) is not None and final_number(p) == final_number(g),
    "contains": lambda p, g: any(x.strip().lower() in str(p).lower() for x in str(g).split(";") if x.strip()),
    "choice": lambda p, g: _choice(p) is not None and _choice(p) == _choice(g),
}

ANSWER_OF: Dict[str, Callable[[str], Optional[str]]] = {
    "gsm8k": final_number,
    "choice": _choice,
}


def get_metric(metric: Union[str, Callable[[str, str], bool]]) -> Callable[[str, str], bool]:
    if callable(metric):
        return metric
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; available: {', '.join(METRICS)} or a function")
    return METRICS[metric]


# ---------------------------------------------------------------------------------------------------- generation
def _stop_ids(model, tok) -> List[int]:
    ge = model.generation_config.eos_token_id
    ids = {int(x) for x in ([ge] if isinstance(ge, int) else (ge or []))}
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    return sorted(ids)


@torch.no_grad()
def generate(model, tok, rows: Sequence[dict], batch_size: int = 16, max_new_tokens: int = 128,
             do_sample: bool = False, temperature: float = 1.0, top_p: float = 1.0, num_samples: int = 1,
             seed: int = 1234, verbose: bool = False) -> List[Union[str, List[str]]]:
    """Answers for rows (normalised by load_rows), with the training chat template. Greedy by default; with
    num_samples > 1 (and do_sample=True) a list of samples per row. batch_size counts sequences."""
    if num_samples > 1 and not do_sample:
        raise ValueError("num_samples > 1 needs do_sample=True")
    dev = next(model.parameters()).device
    old_side = tok.padding_side
    tok.padding_side = "left"
    prompts = [chat_text(tok, prompt_messages(r), add_generation_prompt=True) for r in rows]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    stop = _stop_ids(model, tok)
    per = max(1, batch_size // num_samples)
    out: List = [None] * len(rows)
    torch.manual_seed(seed)
    t0 = time.time()
    model.eval()
    try:
        for s in range(0, len(order), per):
            idx = order[s: s + per]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False,
                      return_token_type_ids=False).to(dev)
            kw = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if do_sample else \
                dict(do_sample=False, temperature=None, top_p=None, top_k=None)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, num_return_sequences=num_samples,
                                 repetition_penalty=1.0, eos_token_id=stop, pad_token_id=tok.pad_token_id,
                                 use_cache=True, **kw)
            texts = [t.strip() for t in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
            for j, i in enumerate(idx):
                chunk = texts[j * num_samples:(j + 1) * num_samples]
                out[i] = chunk if num_samples > 1 else chunk[0]
            if verbose:
                print(f"generated {min(s + per, len(order))}/{len(order)}  {time.time() - t0:.0f}s", flush=True)
    finally:
        tok.padding_side = old_side
    return out


def evaluate(model, tok, rows: Sequence[dict], metric: Union[str, Callable] = "exact", batch_size: int = 16,
             max_new_tokens: int = 128, verbose: bool = False) -> Dict[str, object]:
    """Greedy answers scored against the gold answers (the last assistant turn). Returns
    {"summary": {n, correct, accuracy}, "examples": [{idx, gold, pred, correct}]}."""
    score = get_metric(metric)
    golds = [r["messages"][-1]["content"] for r in rows]
    preds = generate(model, tok, rows, batch_size=batch_size, max_new_tokens=max_new_tokens, verbose=verbose)
    items = [{"idx": i, "gold": g, "pred": p, "correct": bool(score(p, g))} for i, (g, p) in enumerate(zip(golds, preds))]
    n = len(items)
    correct = sum(x["correct"] for x in items)
    return {"summary": {"n": n, "correct": correct, "accuracy": correct / n if n else 0.0,
                        "metric": metric if isinstance(metric, str) else getattr(metric, "__name__", "custom")},
            "examples": items}


# ---------------------------------------------------------------------------------------------------- diversity
def _ngrams(toks, n):
    return [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]


def sample_diversity(samples: Sequence[str], gold: Optional[str] = None,
                     metric: Union[str, Callable] = "exact") -> Dict[str, float]:
    """Diversity of n sampled answers to one prompt:
    distinct_answers (distinct normalised answers / n), answer_entropy (bits / log2 n), distinct_1 / distinct_2
    (unique word n-grams / all), self_sim_2 (mean pairwise Jaccard of word bigrams), compression (gzip size of all
    samples together / sum of their sizes), and with a gold answer acc_sample and pass_at_n."""
    n = len(samples)
    key = ANSWER_OF.get(metric, lambda t: str(t).strip()) if isinstance(metric, str) else (lambda t: str(t).strip())
    ans = [key(s) for s in samples]
    cnt = Counter(ans)
    ent = abs(-sum(c / n * math.log2(c / n) for c in cnt.values()))
    toks = [s.split() for s in samples]
    out = {"distinct_answers": len(cnt) / n, "answer_entropy": ent / math.log2(n) if n > 1 else 0.0}
    for k in (1, 2):
        allg = [g for t in toks for g in _ngrams(t, k)]
        out[f"distinct_{k}"] = len(set(allg)) / len(allg) if allg else 0.0
    bi = [set(_ngrams(t, 2)) for t in toks]
    sims = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in combinations(bi, 2)]
    out["self_sim_2"] = sum(sims) / len(sims) if sims else 1.0
    raw = [s.encode("utf-8") for s in samples]
    alone = sum(len(gzip.compress(r)) for r in raw)
    out["compression"] = len(gzip.compress(b"\n".join(raw))) / alone if alone else 1.0
    out["mean_len_words"] = sum(len(t) for t in toks) / n
    if gold is not None:
        score = get_metric(metric)
        correct = [bool(score(s, gold)) for s in samples]
        out["acc_sample"] = sum(correct) / n
        out["pass_at_n"] = float(any(correct))
    return out


def diversity(model, tok, rows: Sequence[dict], n_samples: int = 8, n_prompts: int = 200, temperature: float = 1.0,
              metric: Union[str, Callable] = "exact", max_new_tokens: int = 128, batch_size: int = 64,
              seed: int = 1234, verbose: bool = False) -> Dict[str, object]:
    """Output diversity: n_samples answers per prompt by ancestral sampling (temperature, top_p 1, no top_k) on a
    fixed random subset of n_prompts rows; the mean of sample_diversity over prompts."""
    idx = sorted(random.Random(seed).sample(range(len(rows)), min(n_prompts, len(rows))))
    sub = [rows[i] for i in idx]
    samples = generate(model, tok, sub, batch_size=batch_size, max_new_tokens=max_new_tokens, do_sample=True,
                       temperature=temperature, num_samples=n_samples, seed=seed, verbose=verbose)
    if n_samples == 1:
        samples = [[s] for s in samples]
    items = []
    for i, r, smp in zip(idx, sub, samples):
        items.append({"idx": i, **sample_diversity(smp, r["messages"][-1]["content"], metric), "samples": smp})
    keys = [k for k in items[0] if k not in ("idx", "samples")]
    summary = {k: sum(x[k] for x in items) / len(items) for k in keys}
    summary.update({"n_prompts": len(items), "n_samples": n_samples, "temperature": temperature})
    return {"summary": summary, "items": items}
