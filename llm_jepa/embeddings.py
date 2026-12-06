"""Question / answer embeddings of a model, the input of the collapse diagnostics.

    from llm_jepa import load_trained, load_rows, embed_pairs, collapse_report
    model, tok = load_trained("runs/jepa_ve")
    u, a = embed_pairs(model, tok, load_rows("test.jsonl"), k_pred=1)
    print(collapse_report(u, a)["gates"])
"""
from __future__ import annotations

from typing import Sequence, Tuple, Union

import numpy as np
import torch

from .data import _pad, encode_view, predictor_tokens, view_messages
from .modeling import encode, view_embedding


@torch.no_grad()
def embed_pairs(model, tok, rows: Sequence[dict], k_pred: int = 1, last_token: Union[str, int] = "auto",
                view_format: str = "paper", layer: int = -1, pool: str = "last", batch_size: int = 16,
                ) -> Tuple[np.ndarray, np.ndarray]:
    """fp32 embeddings of the question views u and answer views a of rows, read out as during training. With
    k_pred > 0 the tokenizer must contain the predictor tokens (true for a model saved by the trainer)."""
    missing = [t for t in predictor_tokens(k_pred) if t not in tok.get_vocab()]
    if missing:
        raise ValueError(f"the tokenizer lacks {missing}; load the trained run's tokenizer or use k_pred=0")
    dev = next(model.parameters()).device
    model.eval()
    us, As = [], []
    for s in range(0, len(rows), batch_size):
        chunk = rows[s:s + batch_size]
        views = [view_messages(r, k_pred, view_format) for r in chunk]
        enc_u = [encode_view(tok, v[0]) for v in views]
        enc_a = [encode_view(tok, v[1]) for v in views]
        for enc, store in ((enc_u, us), (enc_a, As)):
            ids, mask = _pad([e[0] for e in enc], tok.pad_token_id)
            pos = torch.tensor([e[1] for e in enc], dtype=torch.long)
            ids, mask = ids.to(dev), mask.to(dev)
            h = encode(model, ids, mask, layer)
            store.append(view_embedding(h, mask, last_token, pool, pos).float().cpu().numpy())
    return np.concatenate(us), np.concatenate(As)
