"""Data: reading rows in several formats, the two JEPA views, tokenisation and batching.

Every row is normalised to ``{"messages": [system?, ..., user, assistant]}``. The model is trained on the last
assistant turn; earlier turns are context. The JEPA term compares two *views* of a row: the question (the last
user turn, followed by the [PRED] tokens) and the answer (the last assistant turn). A row may give other texts for
the two views with the keys ``view_question`` and ``view_answer`` (for example a context and its correct ending
instead of a multiple-choice prompt and a letter).

Accepted row formats (detected per row, or chosen with question_field / answer_field):

  {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
  {"prompt": ..., "completion": ...}            {"question": ..., "answer": ...}
  {"instruction": ..., "input": ..., "output": ...}   (Alpaca)
  {"input": ..., "output": ...}  {"query": ..., "response": ...}  {"source": ..., "target": ...}
"""
from __future__ import annotations

import csv
import json
import os
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

IGNORE = -100

# Llama 3.x templates write today's date into the system header; a fixed date keeps every run's inputs identical.
# SmolLM3 and Granite 3.3 call strftime_now() instead: a template variable of that name shadows the global. With
# enable_thinking=False hybrid reasoning models (Qwen3, SmolLM3, Granite 4) stay in answer mode. Templates that do
# not use a variable ignore it.
TEMPLATE_KWARGS = {"date_string": "26 Jul 2024", "enable_thinking": False,
                   "strftime_now": lambda fmt: __import__("datetime").date(2024, 7, 26).strftime(fmt)}

_PAIR_FIELDS = [("prompt", "completion"), ("question", "answer"), ("input", "output"), ("query", "response"),
                ("source", "target"), ("context", "response"), ("problem", "solution")]


# ---------------------------------------------------------------------------------------------------- reading
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_file(path: str) -> List[Dict[str, Any]]:
    if path.endswith(".jsonl"):
        return read_jsonl(path)
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict):
            for key in ("data", "rows", "examples", "train"):
                if isinstance(d.get(key), list):
                    return d[key]
            raise ValueError(f"{path}: expected a list of rows (or a dict with a 'data' list)")
        return d
    if path.endswith((".csv", ".tsv")):
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if path.endswith(".tsv") else ","))
    if path.endswith(".parquet"):
        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover
            raise ImportError("reading .parquet needs pandas and pyarrow") from e
        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"unsupported file type: {path} (use .jsonl, .json, .csv, .tsv or .parquet)")


def _read_hub(spec: str, split: str) -> List[Dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise ImportError("hf:<dataset> needs the datasets package: pip install 'llm-jepa-kit[hf]'") from e
    name = spec[3:]
    parts = name.split(":")
    ds = load_dataset(parts[0], parts[1] if len(parts) > 1 else None, split=split)
    return [dict(r) for r in ds]


def _content(x) -> str:
    if isinstance(x, list):  # a list of answers (NQ-style): join them
        return "; ".join(str(v) for v in x)
    return "" if x is None else str(x)


def normalise_row(row: Dict[str, Any], question_field: Optional[str] = None, answer_field: Optional[str] = None,
                  system_field: Optional[str] = None, system_prompt: Optional[str] = None) -> Dict[str, Any]:
    """One row in any supported format -> {"messages": [...], optional "view_question" / "view_answer"}."""
    out: Dict[str, Any] = {}
    if question_field or answer_field:
        if not (question_field and answer_field):
            raise ValueError("give both question_field and answer_field")
        msgs = [{"role": "user", "content": _content(row[question_field])},
                {"role": "assistant", "content": _content(row[answer_field])}]
    elif "messages" in row or "conversations" in row:
        raw = row.get("messages", row.get("conversations"))
        msgs = []
        for m in raw:
            role = m.get("role", m.get("from"))
            role = {"human": "user", "gpt": "assistant", "bot": "assistant", "model": "assistant"}.get(role, role)
            msgs.append({"role": role, "content": _content(m.get("content", m.get("value")))})
    elif "instruction" in row and "output" in row:
        q = _content(row["instruction"])
        if _content(row.get("input")).strip():
            q += "\n\n" + _content(row["input"])
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": _content(row["output"])}]
    else:
        for qf, af in _PAIR_FIELDS:
            if qf in row and af in row:
                msgs = [{"role": "user", "content": _content(row[qf])},
                        {"role": "assistant", "content": _content(row[af])}]
                break
        else:
            raise ValueError(f"cannot detect the row format (keys {sorted(row)}); pass question_field and "
                             "answer_field")
    if msgs[0]["role"] != "system":
        sys_text = _content(row.get(system_field)) if system_field else None
        sys_text = sys_text or system_prompt
        if sys_text:
            msgs = [{"role": "system", "content": sys_text}] + msgs
    out["messages"] = msgs
    # extra view texts: our keys, or the text/code keys of the original LLM-JEPA HellaSwag files
    if row.get("view_question") is not None and row.get("view_answer") is not None:
        out["view_question"], out["view_answer"] = _content(row["view_question"]), _content(row["view_answer"])
    elif row.get("text") and row.get("code") and isinstance(row["text"], list):
        out["view_question"], out["view_answer"] = row["text"][0]["content"], row["code"][0]["content"]
    check_messages(out["messages"])
    return out


def check_messages(msgs: Sequence[Dict[str, str]]) -> None:
    roles = [m["role"] for m in msgs]
    body = roles[1:] if roles and roles[0] == "system" else roles
    if len(body) < 2 or body[-1] != "assistant" or body[-2] != "user":
        raise ValueError(f"a row must end with a user turn and an assistant turn, got roles {roles}")
    if "system" in body:
        raise ValueError(f"a system message must come first, got roles {roles}")


def load_rows(source, split: str = "train", question_field: Optional[str] = None, answer_field: Optional[str] = None,
              system_field: Optional[str] = None, system_prompt: Optional[str] = None,
              limit: int = 0) -> List[Dict[str, Any]]:
    """Rows from a file path, hf:<dataset>[:<config>], or a list of dicts, normalised with normalise_row."""
    if isinstance(source, str):
        raw = _read_hub(source, split) if source.startswith("hf:") else _read_file(os.path.expanduser(source))
    else:
        raw = list(source)
    if limit:
        raw = raw[:limit]
    if not raw:
        raise ValueError("no rows to load")
    return [normalise_row(r, question_field, answer_field, system_field, system_prompt) for r in raw]


# ---------------------------------------------------------------------------------------------------- chat text
def chat_text(tok, messages, add_generation_prompt: bool) -> str:
    """apply_chat_template with fixed template variables. A template without a system role gets the system text
    folded into the first user turn."""
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       **TEMPLATE_KWARGS)
    except Exception:
        if messages[0]["role"] != "system" or len(messages) < 2:
            raise
        merged = [{"role": messages[1]["role"], "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}]
        return tok.apply_chat_template(merged + list(messages[2:]), tokenize=False,
                                       add_generation_prompt=add_generation_prompt, **TEMPLATE_KWARGS)


def prompt_messages(row) -> List[Dict[str, str]]:
    """The messages before the trained answer (what the model sees at generation time)."""
    return row["messages"][:-1]


def _encode(tok, messages, add_generation_prompt):
    return tok(chat_text(tok, messages, add_generation_prompt), add_special_tokens=False)["input_ids"]


def predictor_tokens(k: int) -> List[str]:
    return [f"<|predictor_{i}|>" for i in range(1, k + 1)]


def add_predictors(text: str, k: int) -> str:
    """Append <|predictor_k|> ... <|predictor_1|> (the order of the original code)."""
    for j in range(k, 0, -1):
        text += f"<|predictor_{j}|>"
    return text


def view_messages(row, k_pred: int, view_format: str):
    """The two single-turn views of a row.

    paper   : [user + predictors] and [assistant] (the published recipe). The template adds its default system
              prompt, if it has one.
    as_user : [system, user + predictors] and [system, user = answer]; both views are well-formed user turns.
    """
    msgs = row["messages"]
    system = msgs[0] if msgs[0]["role"] == "system" else None
    question = row.get("view_question", msgs[-2]["content"])
    answer = row.get("view_answer", msgs[-1]["content"])
    q = add_predictors(question, k_pred)
    if view_format == "paper":
        return [{"role": "user", "content": q}], [{"role": "assistant", "content": answer}]
    if view_format == "as_user":
        pre = [system] if system else []
        return pre + [{"role": "user", "content": q}], pre + [{"role": "user", "content": answer}]
    raise ValueError(f"unknown view_format {view_format!r} (paper or as_user)")


def encode_view(tok, messages):
    """Token ids of a one-turn view and the index of its last content token, found from the character offsets of
    the rendered text (works for any chat template)."""
    text = chat_text(tok, messages, add_generation_prompt=False)
    content = messages[-1]["content"]
    start = text.rfind(content)
    if start < 0:
        stripped = content.strip()
        start = text.rfind(stripped)
        content = stripped
    if start < 0 or not content:
        raise ValueError("the view text was not found in the rendered chat text (the template changes the "
                         f"content, or the view is empty): {messages[-1]['content'][:80]!r}")
    end = start + len(content)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    pos = max(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > a)
    return enc["input_ids"], pos


def build_example(tok, row, k_pred: int, max_length: int, with_views: bool, view_format: str = "paper"):
    """Token ids and labels of one row (only the last assistant turn is trained) and, for the JEPA objectives, the
    ids and read-out positions of the two views. Returns None if the sequence is longer than max_length."""
    msgs = row["messages"]
    ids = _encode(tok, msgs, add_generation_prompt=False)
    prompt_ids = _encode(tok, msgs[:-1], add_generation_prompt=True)
    if ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("the chat template renders the prompt differently with and without the answer, so the "
                         "answer tokens cannot be located; this model's template is not supported")
    if len(ids) > max_length:
        return None
    if len(ids) == len(prompt_ids):
        raise ValueError("empty answer")
    labels = [IGNORE] * len(prompt_ids) + ids[len(prompt_ids):]
    ex = {"input_ids": ids, "labels": labels}
    if with_views:
        user, asst = view_messages(row, k_pred, view_format)
        ex["user_ids"], ex["user_pos"] = encode_view(tok, user)
        ex["asst_ids"], ex["asst_pos"] = encode_view(tok, asst)
    return ex


def build_examples(tok, rows, k_pred, max_length, with_views, view_format="paper", too_long="skip"):
    out, skipped = [], 0
    for i, r in enumerate(rows):
        ex = build_example(tok, r, k_pred, max_length, with_views, view_format)
        if ex is None:
            if too_long == "error":
                raise ValueError(f"row {i} is longer than max_length={max_length} tokens")
            skipped += 1
            continue
        out.append(ex)
    if skipped:
        warnings.warn(f"skipped {skipped} of {len(rows)} rows longer than max_length={max_length} tokens")
    return out


# ---------------------------------------------------------------------------------------------------- batching
def _pad(seqs, pad_value):
    longest = max(len(s) for s in seqs)
    out = torch.full((len(seqs), longest), pad_value, dtype=torch.long)
    mask = torch.zeros((len(seqs), longest), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return out, mask


def collate(batch, pad_id: int):
    """Right-padding collator. Labels are padded with IGNORE and never rebuilt."""
    b = {}
    b["input_ids"], b["attention_mask"] = _pad([x["input_ids"] for x in batch], pad_id)
    b["labels"], _ = _pad([x["labels"] for x in batch], IGNORE)
    if "user_ids" in batch[0]:
        b["user_ids"], b["user_mask"] = _pad([x["user_ids"] for x in batch], pad_id)
        b["asst_ids"], b["asst_mask"] = _pad([x["asst_ids"] for x in batch], pad_id)
        b["user_pos"] = torch.tensor([x["user_pos"] for x in batch], dtype=torch.long)
        b["asst_pos"] = torch.tensor([x["asst_pos"] for x in batch], dtype=torch.long)
    return b


def window_sizes(batches: Iterable[Dict[str, torch.Tensor]]):
    """(labelled tokens, samples) over one accumulation window."""
    batches = list(batches)
    tokens = sum(int((b["labels"][:, 1:] != IGNORE).sum().item()) for b in batches)
    samples = sum(b["labels"].size(0) for b in batches)
    return tokens, samples
