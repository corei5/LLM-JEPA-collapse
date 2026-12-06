"""JepaTrainer: one training loop for every objective.

    from llm_jepa import JepaTrainer, TrainConfig
    cfg = TrainConfig.from_preset("jepa-ve", model="Qwen/Qwen2-1.5B-Instruct", train_file="train.jsonl",
                                  output_dir="runs/jepa_ve")
    result = JepaTrainer(cfg).train()

Output folder:
    llm_jepa_config.json   every setting of the run
    train_log.jsonl        one line per logged step (losses, learning rate, collapse diagnostics)
    final/                 the LoRA adapter (or full model) + tokenizer (+ predictor.pt), loadable with load_trained
    epoch_N/               the same after every epoch, with save_every_epoch
    result.json            steps, time, whether the collapse guard stopped the run, the last logged step
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from . import data as D
from .config import TrainConfig
from .diagnostics import embedding_diagnostics
from .modeling import CONFIG_NAME, load_for_training, resolve_device, resolve_dtype
from .objective import Objective

Callback = Callable[[Dict[str, float]], None]


def lr_lambda(cfg: TrainConfig, total_steps: int):
    warm = int(round(cfg.warmup_ratio * total_steps))
    floor = cfg.lr_min / cfg.lr if cfg.lr > 0 else 0.0

    def f(s):
        if s < warm:
            return (s + 1) / warm
        if cfg.scheduler == "constant":
            return 1.0
        p = (s - warm) / max(1, total_steps - warm)
        if cfg.scheduler == "linear":
            return max(0.0, 1.0 - p)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))
    return f, warm


def check_readout(tok, examples, last_token, k, n=50):
    """Stop before training if an integer read-out offset misses the last content token of a view."""
    bad = 0
    for ex in examples[:n]:
        for view in ("user", "asst"):
            ids, pos = ex[f"{view}_ids"], ex[f"{view}_pos"]
            at = pos if last_token == "auto" else len(ids) + last_token
            if at != pos:
                bad += 1
            if view == "user" and k > 0 and tok.convert_ids_to_tokens(ids[pos]) != "<|predictor_1|>":
                raise ValueError(f"the question view's read-out token is {tok.decode([ids[pos]])!r}, not "
                                 "<|predictor_1|>; the chat template changes the question text")
    if bad:
        raise ValueError(f"last_token={last_token} misses the last content token in {bad} of "
                         f"{2 * min(n, len(examples))} checked views for this model; use last_token='auto'")


class JepaTrainer:
    """Train a causal LM with an optional JEPA term.

    config: a TrainConfig. train_data: rows (list of dicts in any supported format) used instead of
    config.train_file. model / tokenizer: an already loaded model (with its LoRA wrapper if wanted) and tokenizer,
    used instead of loading config.model. callbacks: functions called with every logged record (a dict).
    """

    def __init__(self, config: TrainConfig, train_data: Optional[Sequence[dict]] = None, model=None, tokenizer=None,
                 callbacks: Optional[List[Callback]] = None):
        config.validate()
        if train_data is None and not config.train_file:
            raise ValueError("give train_data or config.train_file")
        if (model is None) != (tokenizer is None):
            raise ValueError("give both model and tokenizer, or neither")
        self.cfg = config
        self.train_data = train_data
        self.model, self.tokenizer = model, tokenizer
        self.callbacks = list(callbacks or [])
        self.objective: Optional[Objective] = None
        self.history: List[Dict[str, float]] = []

    # ------------------------------------------------------------------------------------------------------------
    def _log(self, msg):
        if self.cfg.verbose:
            print(msg, flush=True)

    def _prepare_output(self):
        out = self.cfg.output_dir
        if os.path.isdir(out) and os.listdir(out) and not self.cfg.overwrite:
            raise FileExistsError(f"output_dir is not empty: {out} (choose a new folder or set overwrite=True)")
        os.makedirs(out, exist_ok=True)
        self.cfg.save(os.path.join(out, CONFIG_NAME))

    def _rows(self):
        c = self.cfg
        src = self.train_data if self.train_data is not None else c.train_file
        return D.load_rows(src, c.train_split, c.question_field, c.answer_field, c.system_field, c.system_prompt,
                           c.max_examples)

    def save(self, folder: str) -> None:
        """Adapter (or full model), tokenizer and predictor head into folder."""
        os.makedirs(folder, exist_ok=True)
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        if self.objective is not None and self.objective.predictor is not None:
            torch.save(self.objective.predictor.state_dict(), os.path.join(folder, "predictor.pt"))

    # ------------------------------------------------------------------------------------------------------------
    def train(self) -> Dict[str, object]:
        c = self.cfg
        self._prepare_output()
        random.seed(c.seed)
        torch.manual_seed(c.seed)
        dev = resolve_device(c.device)
        dtype = resolve_dtype(c.dtype, dev)
        autocast_dtype = torch.bfloat16 if dtype == torch.bfloat16 else None
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if self.model is None:
            self.model, self.tokenizer = load_for_training(c, dev, dtype)
        else:
            self.model.to(dev)
        model, tok = self.model, self.tokenizer

        rows = self._rows()
        examples = D.build_examples(tok, rows, c.k_pred, c.max_length, c.uses_views, c.view_format, c.too_long)
        if c.uses_views:
            check_readout(tok, examples, c.last_token, c.k_pred)
        if c.shuffle_pairs and c.uses_views:
            perm = list(range(len(examples)))
            random.Random(c.seed + 1).shuffle(perm)
            views = [(examples[j]["asst_ids"], examples[j]["asst_pos"]) for j in perm]
            for ex, (v, p) in zip(examples, views):
                ex["asst_ids"], ex["asst_pos"] = v, p
        g = torch.Generator()
        g.manual_seed(c.seed)  # the same data order for every objective with the same seed
        pad_id = tok.pad_token_id
        loader = DataLoader(examples, batch_size=c.micro_batch_size, shuffle=True, drop_last=True, generator=g,
                            collate_fn=lambda b: D.collate(b, pad_id))
        steps_per_epoch = len(loader) // c.grad_accum
        if steps_per_epoch == 0:
            raise ValueError(f"{len(examples)} examples are fewer than one optimizer step "
                             f"(micro_batch_size x grad_accum = {c.micro_batch_size * c.grad_accum})")
        total_steps = steps_per_epoch * c.epochs
        if c.max_steps:
            total_steps = min(total_steps, c.max_steps)

        self.objective = obj = Objective(c, model, dev)
        params = obj.parameters()
        opt = torch.optim.AdamW(params, lr=c.lr, weight_decay=c.weight_decay, fused=dev.type == "cuda")
        f, warm = lr_lambda(c, total_steps)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
        jrng = random.Random(c.seed + 2)
        n_train = sum(p.numel() for p in params)
        self._log(f"objective={c.objective} lam={obj.lam} k_pred={c.k_pred} model={c.model} device={dev} "
                  f"dtype={str(dtype).replace('torch.', '')} lr={c.lr} scheduler={c.scheduler} warmup={warm}")
        self._log(f"examples={len(examples)} effective_batch={c.micro_batch_size * c.grad_accum} "
                  f"steps/epoch={steps_per_epoch} total_steps={total_steps} trainable={n_train / 1e6:.2f}M")

        model.train()
        log_path = os.path.join(c.output_dir, "train_log.jsonl")
        step, t0, stopped, last, var0 = 0, time.time(), None, {}, None
        with open(log_path, "a", encoding="utf-8") as log_f:
            for epoch in range(1, c.epochs + 1):
                it = iter(loader)
                for _ in range(steps_per_epoch):
                    window = [next(it) for _ in range(c.grad_accum)]
                    nt, ns = D.window_sizes(window)
                    use_jepa = c.jepa_ratio >= 1.0 or jrng.random() < c.jepa_ratio
                    lam_step = obj.lam if use_jepa else 0.0
                    sums, diag = defaultdict(float), defaultdict(list)
                    for b in window:
                        if lam_step == 0.0:
                            b = {k: v for k, v in b.items() if k in ("input_ids", "attention_mask", "labels")}
                        loss, st = obj.micro_step(model, b, lam_step, nt, ns, dev, autocast_dtype)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"non-finite loss at step {step + 1}")
                        loss.backward()
                        sums["lm"] += st["lm_sum"]
                        sums["jepa"] += st.get("jepa_sum", 0.0)
                        for key in ("cos_pos", "cos_neg", "retrieval_acc", "vic_var", "vic_cov"):
                            if key in st:
                                diag[key].append(st[key])
                    gn = float(torch.nn.utils.clip_grad_norm_(params, c.max_grad_norm))
                    lr_now = opt.param_groups[0]["lr"]
                    opt.step()
                    sched.step()
                    obj.after_step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    last = {"step": step, "epoch": epoch, "lr": lr_now, "lam": lam_step, "lm_loss": sums["lm"] / nt,
                            "grad_norm": gn, "elapsed_s": round(time.time() - t0, 1)}
                    if lam_step > 0:
                        last["jepa_loss"] = sums["jepa"] / ns
                        for key, vals in diag.items():
                            last[key] = sum(vals) / len(vals)
                    if dev.type == "cuda":
                        last["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                    if step == 1 or step % c.log_every == 0 or step == total_steps:
                        if len(obj.diag_u) > 2:
                            last.update(embedding_diagnostics(obj.diag_u.get(), obj.diag_a.get()))
                            var0 = var0 or last["total_var_u"]
                            if (c.stop_on_collapse_after and step >= max(c.stop_on_collapse_after, warm)
                                    and len(obj.diag_u) >= obj.diag_u.size):
                                if last["buf_margin"] < c.collapse_margin:
                                    stopped = f"collapsed: margin {last['buf_margin']:.4f} < {c.collapse_margin} at step {step}"
                                elif last["total_var_u"] < var0 / c.collapse_var_drop:
                                    stopped = f"collapsed: total variance fell {var0 / last['total_var_u']:.0f}x by step {step}"
                        log_f.write(json.dumps(last) + "\n")
                        log_f.flush()
                        self.history.append(dict(last))
                        for cb in self.callbacks:
                            cb(dict(last))
                        self._log({k: (round(v, 4) if isinstance(v, float) else v) for k, v in last.items()})
                    if stopped:
                        self._log("STOPPED: " + stopped)
                    if stopped or step >= total_steps:
                        break
                done = bool(stopped) or step >= total_steps
                if c.save_every_epoch:
                    self.save(os.path.join(c.output_dir, f"epoch_{epoch}"))
                if done:
                    break
        self.save(os.path.join(c.output_dir, "final"))
        secs = time.time() - t0
        result = {"steps": step, "total_steps": total_steps, "stopped": stopped, "seconds": round(secs, 1),
                  "examples": len(examples), "output_dir": os.path.abspath(c.output_dir), "last": last}
        with open(os.path.join(c.output_dir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        self._log(f"done: {step} steps in {secs:.0f}s -> {os.path.join(c.output_dir, 'final')}")
        return result


def train(config: Optional[TrainConfig] = None, **kwargs) -> Dict[str, object]:
    """Shortcut: train(preset="jepa-ve", model=..., train_file=..., output_dir=...) or train(config)."""
    if config is None:
        preset = kwargs.pop("preset", None)
        config = TrainConfig.from_preset(preset, **kwargs) if preset else TrainConfig(**kwargs)
    elif kwargs:
        config = config.replace(**kwargs)
    return JepaTrainer(config).train()
