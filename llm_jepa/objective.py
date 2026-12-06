"""The training objective: LM loss plus (optionally) a JEPA term, computed one micro-batch at a time.

    loss = lm_sum / window_tokens + lam * jepa_sum / window_samples   (+ VICReg terms)

where the window is one optimizer step (grad_accum micro-batches), so summing the micro-batch losses equals the loss
of one large batch (exact gradient accumulation).

  sft     the JEPA branch is never executed (no extra forward passes)
  static  the published LLM-JEPA term, unchanged: 1 - cos(u, a) at the read-out token of the final layer, gradient
          into both views, dropout on
  jepa    the configurable term: read-out layer and pooling, dropout on/off, EMA stop-gradient target, predictor
          head, VICReg, cosine or InfoNCE
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .diagnostics import alignment_diagnostics
from .losses import EmaTarget, Predictor, RowBank, cosine_sum, dropout_off, infonce_sum, lm_loss_sum, vicreg
from .modeling import encode, hidden_size, last_token_embedding, view_embedding


def _stack_views(ids1, m1, ids2, m2):
    """Right-pad two view batches to one width and stack them, so both views cost one forward pass (each view
    keeps its own positions 0..n-1)."""
    w = max(ids1.size(1), ids2.size(1))
    pad = lambda x: F.pad(x, (0, w - x.size(1)), value=0)  # noqa: E731
    return torch.cat([pad(ids1), pad(ids2)]), torch.cat([pad(m1), pad(m2)])


class Objective:
    """Holds the objective's settings and its state across steps (EMA target, predictor, row banks)."""

    def __init__(self, cfg, model, device):
        self.cfg = cfg
        self.lam = 0.0 if cfg.objective == "sft" else cfg.lam
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        self.ema = self.predictor = None
        if cfg.objective == "jepa":
            if cfg.ema_momentum > 0:
                self.ema = EmaTarget(self.trainable, cfg.ema_momentum)
            if cfg.predictor_hidden > 0:
                self.predictor = Predictor(hidden_size(model), cfg.predictor_hidden).to(device)
        vic = cfg.objective == "jepa" and (cfg.lam_vic > 0 or (cfg.lam_cov or 0) > 0)
        self.lam_cov = cfg.lam_vic if cfg.lam_cov is None else cfg.lam_cov
        self.vic_u, self.vic_a = RowBank(cfg.vic_bank if vic else 0), RowBank(cfg.vic_bank if vic else 0)
        self.nce = RowBank(cfg.nce_bank) if cfg.objective == "jepa" and cfg.nce_bank else None
        self.diag_u, self.diag_a = RowBank(cfg.diag_bank), RowBank(cfg.diag_bank)

    def parameters(self):
        """Parameters the optimizer must update: the model's trainable ones plus the predictor head."""
        return self.trainable + (list(self.predictor.parameters()) if self.predictor is not None else [])

    def after_step(self):
        if self.ema is not None:
            self.ema.update()

    # ------------------------------------------------------------------------------------------------------------
    def micro_step(self, model, batch, lam: float, window_tokens: int, window_samples: int, device,
                   autocast_dtype=None) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Forward one micro-batch; returns (loss to backward, stats). lam = 0 skips the JEPA branch."""
        cfg = self.cfg
        batch = {k: v.to(device) for k, v in batch.items()}
        amp = lambda: (torch.autocast(device_type=device.type, dtype=autocast_dtype)  # noqa: E731
                       if autocast_dtype is not None else nullcontext())
        target = None
        if lam > 0 and cfg.objective == "jepa" and self.ema is not None:
            # The EMA pass gets its OWN autocast region: inside a shared region autocast would cache the bf16 casts
            # of the swapped-in EMA weights and reuse them in the online pass, and no gradient would reach the
            # trainable weights.
            with amp(), self.ema.swapped(), torch.no_grad(), dropout_off(model):
                ha = encode(model, batch["asst_ids"], batch["asst_mask"], cfg.layer)
                target = view_embedding(ha, batch["asst_mask"], cfg.last_token, cfg.pool, batch.get("asst_pos")).float()
            if autocast_dtype is not None:
                torch.clear_autocast_cache()
        with amp():
            hidden = encode(model, batch["input_ids"], batch["attention_mask"])
            lm_sum, n_tok = lm_loss_sum(model, hidden, batch["labels"])
            total = lm_sum / window_tokens
            stats = {"lm_sum": lm_sum.item(), "n_tok": n_tok, "n_samples": int(batch["labels"].size(0))}
            if lam > 0 and cfg.objective == "jepa":
                total = self._jepa(model, batch, lam, window_tokens, window_samples, total, stats, target)
            elif lam > 0 and cfg.objective == "static":
                total = self._static(model, batch, lam, window_samples, total, stats)
        return total, stats

    def _static(self, model, batch, lam, window_samples, total, stats):
        """The published recipe, unchanged."""
        lt = self.cfg.last_token
        hu = encode(model, batch["user_ids"], batch["user_mask"])
        ha = encode(model, batch["asst_ids"], batch["asst_mask"])
        u = last_token_embedding(hu, batch["user_mask"], lt, batch.get("user_pos"))
        a = last_token_embedding(ha, batch["asst_mask"], lt, batch.get("asst_pos"))
        jsum = cosine_sum(u, a)
        stats["jepa_sum"] = jsum.item()
        stats.update(alignment_diagnostics(u, a))
        self.diag_u.push(u)
        self.diag_a.push(a)
        return total + lam * jsum / window_samples

    def _jepa(self, model, batch, lam, window_tokens, window_samples, total, stats, target):
        cfg = self.cfg
        n = batch["user_ids"].size(0)
        emb = lambda h, m, pos: view_embedding(h, m, cfg.last_token, cfg.pool, pos).float()  # noqa: E731
        views = (lambda: nullcontext()) if cfg.views_dropout else (lambda: dropout_off(model))  # noqa: E731
        if target is not None:
            a = target
            with views():
                u = emb(encode(model, batch["user_ids"], batch["user_mask"], cfg.layer), batch["user_mask"],
                        batch.get("user_pos"))
        else:
            ids, mask = _stack_views(batch["user_ids"], batch["user_mask"], batch["asst_ids"], batch["asst_mask"])
            pos = torch.cat([batch["user_pos"], batch["asst_pos"]]) if "user_pos" in batch else None
            with views():
                both = emb(encode(model, ids, mask, cfg.layer), mask, pos)
            u, a = both[:n], both[n:]
        p = self.predictor(u) if self.predictor is not None else u
        if cfg.jepa_loss == "infonce":
            jsum = infonce_sum(p, a, self.nce.get() if self.nce is not None else None, cfg.nce_temp)
        else:
            jsum = cosine_sum(p, a)
        total = total + lam * jsum / (window_tokens if cfg.jepa_norm == "token" else window_samples)
        stats["jepa_sum"] = jsum.item()
        if cfg.lam_vic > 0 or self.lam_cov > 0:
            # a batch statistic: weighted by this micro-batch's share of the window
            lv, lc = vicreg(u, self.vic_u.get(), cfg.vic_gamma)
            if target is None:
                av, ac = vicreg(a, self.vic_a.get(), cfg.vic_gamma)
                lv, lc = lv + av, lc + ac
            total = total + (cfg.lam_vic * lv + self.lam_cov * lc) * n / window_samples
            stats["vic_var"], stats["vic_cov"] = lv.item(), lc.item()
        stats.update(alignment_diagnostics(p, a))
        self.vic_u.push(u)
        self.vic_a.push(a)
        if self.nce is not None:
            self.nce.push(a)
        self.diag_u.push(p)
        self.diag_a.push(a)
        return total
