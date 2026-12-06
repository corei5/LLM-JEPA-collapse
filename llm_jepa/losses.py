"""Loss terms and the objects that live across steps (EMA target, predictor head, row banks)."""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .data import IGNORE
from .modeling import lm_logits


def lm_loss_sum(model, hidden, labels):
    """Summed next-token cross-entropy; the LM head is applied only at labelled positions."""
    h = hidden[:, :-1, :]
    tgt = labels[:, 1:]
    sel = tgt != IGNORE
    n = int(sel.sum().item())
    if n == 0:
        raise ValueError("batch has no labelled tokens")
    logits = lm_logits(model, h[sel]).float()
    return F.cross_entropy(logits, tgt[sel], reduction="sum"), n


def cosine_sum(u, a):
    """Sum over rows of 1 - cos(u, a): the published LLM-JEPA term."""
    return (1.0 - F.cosine_similarity(u.float(), a.float(), dim=-1)).sum()


def infonce_sum(u, a, negatives=None, temp: float = 0.07):
    """Summed InfoNCE: each u must pick its own a among the batch targets plus a queue of earlier targets."""
    un = F.normalize(u.float(), dim=-1)
    cand = torch.cat([a.float(), negatives.float()]) if negatives is not None and len(negatives) else a.float()
    logits = un @ F.normalize(cand, dim=-1).T / temp
    return F.cross_entropy(logits, torch.arange(u.size(0), device=u.device), reduction="sum")


def vicreg(z, bank=None, gamma: float = 1.0, eps: float = 1e-4):
    """VICReg variance and covariance terms (Bardes et al., 2022) on embeddings z (n, d), in fp32.

    Two changes for LLM hidden states: rows of `bank` (detached embeddings of earlier steps) join the statistics,
    because a micro-batch cannot estimate thousands of variances; and the covariance term uses correlations,
    because a few outlier dimensions of the residual stream would otherwise dominate it. Gradients flow only
    through z."""
    z = z.float()
    full = torch.cat([z, bank.float()]) if bank is not None and len(bank) else z
    n, d = full.shape
    if n <= 2:
        raise ValueError("VICReg needs at least 3 rows; raise micro_batch_size or vic_bank")
    zc = full - full.mean(dim=0, keepdim=True)
    var = zc.pow(2).sum(dim=0) / (n - 1)
    std = torch.sqrt(var + eps)
    l_var = F.relu(gamma - std).pow(2).mean()
    zs = zc / std
    corr = (zs.T @ zs) / (n - 1)
    l_cov = (corr.pow(2).sum() - corr.diagonal().pow(2).sum()) / d
    return l_var, l_cov


class RowBank:
    """Fixed-size FIFO of detached rows (VICReg statistics, InfoNCE negatives, diagnostics)."""

    def __init__(self, size: int):
        self.size, self.rows = size, None

    def push(self, x):
        if self.size <= 0:
            return
        x = x.detach().float()
        self.rows = x if self.rows is None else torch.cat([self.rows, x])[-self.size:]

    def get(self):
        return self.rows

    def __len__(self):
        return 0 if self.rows is None else len(self.rows)


class Predictor(torch.nn.Module):
    """Residual MLP g(u) = u + W2 gelu(W1 LN(u)). W2 starts at zero, so g starts as the identity."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d)
        self.fc1 = torch.nn.Linear(d, hidden)
        self.fc2 = torch.nn.Linear(hidden, d)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, u):
        u = u.float()
        return u + self.fc2(F.gelu(self.fc1(self.norm(u))))


class EmaTarget:
    """EMA copy of the trainable weights. With LoRA only the adapters are copied and the frozen base is shared,
    so no second model is needed. Use `with ema.swapped():` to encode the target view under no_grad, BEFORE any
    online forward pass of the micro-step (the swap writes into the parameters in place)."""

    def __init__(self, params, m: float):
        self.params, self.m = list(params), m
        self.shadow = [p.detach().clone().float() for p in self.params]

    @torch.no_grad()
    def update(self):
        for s, p in zip(self.shadow, self.params):
            s.mul_(self.m).add_(p.detach().float(), alpha=1.0 - self.m)

    @contextmanager
    def swapped(self):
        saved = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for s, p in zip(self.shadow, self.params):
                p.copy_(s.to(p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for v, p in zip(saved, self.params):
                    p.copy_(v)

    def state_dict(self):
        return {"m": self.m, "shadow": [s.cpu() for s in self.shadow]}


@contextmanager
def dropout_off(model):
    """Encode views without dropout (eval mode); gradients still flow."""
    was = model.training
    model.eval()
    try:
        yield
    finally:
        if was:
            model.train()
