"""Collapse diagnostics of question/answer embedding pairs.

A JEPA term is *collapsed* when every input is mapped to (nearly) the same vector: matched and unmatched pairs then
have the same cosine. The measures:

  margin         cos(matched pair) - cos(unmatched pair); about 0 when collapsed
  retrieval      share of questions whose own answer is the nearest answer (among all, or 100 candidates)
  eff_rank       exp(entropy) of the singular values of the centred embeddings (Roy and Vetterli, 2007)
  total_var      mean squared distance to the mean embedding
  alignment, uniformity (Wang and Isola, 2020)

`collapse_report` computes them both on the raw and on the centred embeddings (each view minus its mean): a
shared direction can make every raw cosine about 1.00 while the centred embeddings still pair each question with its
own answer.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

GATES = {  # name: (healthy if ..., collapsed if ...)
    "margin": (lambda v: v > 0.05, lambda v: v < 0.01),
    "eff_rank_u": (lambda v: v > 100, lambda v: v < 20),
    "retrieval100": (lambda v: v > 0.20, lambda v: v < 0.02),
}


# ---------------------------------------------------------------------------------------------------- torch (training)
@torch.no_grad()
def effective_rank(z, eps: float = 1e-12) -> float:
    zc = z.float() - z.float().mean(dim=0)
    s = torch.linalg.svdvals(zc)
    p = s / (s.sum() + eps)
    p = p[p > eps]
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def alignment_diagnostics(u, a) -> Dict[str, float]:
    """In-batch cosines and retrieval accuracy."""
    un, an = F.normalize(u.float(), dim=-1), F.normalize(a.float(), dim=-1)
    sim = un @ an.T
    n = sim.size(0)
    out = {"cos_pos": sim.diag().mean().item(), "cos_neg": float("nan"), "retrieval_acc": float("nan")}
    if n > 1:
        out["cos_neg"] = ((sim.sum() - sim.diag().sum()) / (n * (n - 1))).item()
        out["retrieval_acc"] = (sim.argmax(dim=1) == torch.arange(n, device=sim.device)).float().mean().item()
    return out


@torch.no_grad()
def embedding_diagnostics(u, a) -> Dict[str, float]:
    """Diagnostics over a buffer of (u, a) pairs, logged during training with the prefix buf_."""
    u, a = u.float(), a.float()
    n = u.size(0)
    un, an = F.normalize(u, dim=-1), F.normalize(a, dim=-1)
    sim = un @ an.T
    pos = sim.diag()
    out = {"buf_n": n, "buf_cos_pos": pos.mean().item(),
           "buf_cos_neg": ((sim.sum() - pos.sum()) / (n * (n - 1))).item()}
    out["buf_margin"] = out["buf_cos_pos"] - out["buf_cos_neg"]
    out["buf_retrieval"] = ((sim > pos.unsqueeze(1)).sum(dim=1) == 0).float().mean().item()
    out["eff_rank_u"] = effective_rank(u)
    out["eff_rank_a"] = effective_rank(a)
    out["total_var_u"] = (u - u.mean(0)).pow(2).sum(1).mean().item()
    out["total_var_a"] = (a - a.mean(0)).pow(2).sum(1).mean().item()
    out["alignment"] = (un - an).pow(2).sum(1).mean().item()
    out["uniformity"] = torch.log(torch.exp(-2 * torch.cdist(un, un).pow(2)).mean()).item()
    return out


# ---------------------------------------------------------------------------------------------------- numpy (analysis)
def _unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _eff_rank(x):
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


def _pairing(u, a, rng, n_cand=100):
    un, an = _unit(u), _unit(a)
    sim = un @ an.T
    n = len(u)
    pos = np.diag(sim)
    out = {"cos_pos": float(pos.mean()), "cos_neg": float((sim.sum() - pos.sum()) / (n * (n - 1)))}
    out["margin"] = out["cos_pos"] - out["cos_neg"]
    out["retrieval_all"] = float(((sim > pos[:, None]).sum(1) == 0).mean())
    hits = []
    for i in range(n):
        others = rng.choice(np.delete(np.arange(n), i), size=min(n_cand - 1, n - 1), replace=False)
        hits.append(bool((sim[i, others] < pos[i]).all()))
    out[f"retrieval{n_cand}"] = float(np.mean(hits))
    return out


def collapse_report(u, a, seed: int = 1234) -> Dict[str, object]:
    """Diagnostics of question embeddings u and answer embeddings a (n, d arrays, row i = pair i). Keys ending in
    _c are computed on the centred embeddings. "gates" rates margin, effective rank and retrieval as healthy,
    weak or collapsed."""
    u, a = np.asarray(u, dtype=np.float64), np.asarray(a, dtype=np.float64)
    if u.shape != a.shape or u.ndim != 2 or len(u) < 3:
        raise ValueError("u and a must be (n, d) arrays of the same shape with n >= 3")
    out: Dict[str, object] = {"n": len(u), "d": u.shape[1]}
    out.update(_pairing(u, a, np.random.default_rng(seed)))
    out.update({k + "_c": v for k, v in _pairing(u - u.mean(0), a - a.mean(0), np.random.default_rng(seed)).items()})
    out["eff_rank_u"], out["eff_rank_a"] = _eff_rank(u), _eff_rank(a)
    out["total_var_u"] = float(((u - u.mean(0)) ** 2).sum(1).mean())
    out["total_var_a"] = float(((a - a.mean(0)) ** 2).sum(1).mean())
    un, an = _unit(u), _unit(a)
    out["alignment"] = float(((un - an) ** 2).sum(1).mean())
    rng = np.random.default_rng(seed)
    sub = un[rng.choice(len(un), size=min(2000, len(un)), replace=False)]
    d2 = np.clip(2 - 2 * sub @ sub.T, 0, None)
    out["uniformity"] = float(np.log(np.exp(-2 * d2).mean()))
    gates = {}
    for name, (ok, dead) in GATES.items():
        v = out[name]
        gates[name] = "healthy" if ok(v) else ("collapsed" if dead(v) else "weak")
    out["gates"] = gates
    return out


def format_report(rep: Dict[str, object]) -> str:
    lines = []
    for k, v in rep.items():
        if k == "gates":
            continue
        lines.append(f"{k:16s} {v:.4f}" if isinstance(v, float) else f"{k:16s} {v}")
    lines.append("gates: " + ", ".join(f"{k}={v}" for k, v in rep["gates"].items()))
    return "\n".join(lines)
