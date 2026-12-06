"""train.py - one training loop for every arm.

  --arm sft     : lam is exactly 0, the JEPA branch is never executed
  --arm static  : fixed lam > 0 with k predictor tokens (the original LLM-JEPA recipe, unchanged)
  --arm jepa    : the repaired objective (JEPA-VE and its ablations): any of EMA stop-gradient target (--ema_m), VICReg
                  (--lam_vic, --lam_cov), predictor head (--pred_mlp), dropout-free views (--views_dropout off),
                  read-out layer and pooling (--layer, --pool), InfoNCE with a negatives queue (--jepa_loss infonce),
                  equivariance to counterfactual answer edits (--lam_equi, --equi_kinds; src/edits.py)

Schedule (all arms): --warmup_frac and --sched (linear = the original recipe's schedule, or cosine).
View format: --view_format paper (published) or as_user (both views a well-formed [system, user] turn).
Controls: --shuffle_pairs (mismatched views), --jepa_ratio (JEPA loss on a random share of the steps).
Collapse guard: --kill_after N stops a run whose buffer margin is below --kill_margin, or whose total variance
fell by more than --kill_var_drop times, at any log step after step N.

Never deletes anything: it refuses to start if --out_dir is not empty.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.utils.data import DataLoader

import core


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["sft", "static", "jepa"], required=True)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--k", type=int, default=0, help="number of [PRED] tokens (static and jepa arms)")
    ap.add_argument("--last_token", default="-3",
                    help='offset from the end (-3 = Qwen\'s last [PRED] / content token) or "auto": the last content '
                         'token found from the text, for any chat template (Llama, OLMo, ...)')
    ap.add_argument("--view_format", choices=core.VIEW_FORMATS, default="paper",
                    help="paper: lone [user] / [assistant] views (published); as_user: [system, user] for both")
    ap.add_argument("--model", default="Qwen/Qwen2-1.5B-Instruct")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=82)
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--micro_bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early after N optimizer steps (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--save_every_epoch", action="store_true")
    ap.add_argument("--val_file", default="", help="only hashed and recorded, never read for training")
    ap.add_argument("--test_file", default="", help="only hashed and recorded, never read for training")
    # schedule
    ap.add_argument("--sched", choices=["linear", "cosine"], default="linear")
    ap.add_argument("--warmup_frac", type=float, default=0.0)
    ap.add_argument("--lr_min", type=float, default=0.0, help="cosine schedule floor")
    # repaired JEPA branch (--arm jepa)
    ap.add_argument("--layer", type=int, default=-1, help="read-out layer: -1 final (after norm), L = hidden_states[L]")
    ap.add_argument("--pool", choices=["last", "mean"], default="last")
    ap.add_argument("--views_dropout", choices=["on", "off"], default="off")
    ap.add_argument("--ema_m", type=float, default=0.0, help="> 0: EMA stop-gradient target with this momentum")
    ap.add_argument("--lam_vic", type=float, default=0.0, help="VICReg variance weight (and covariance, unless --lam_cov)")
    ap.add_argument("--lam_cov", type=float, default=None, help="VICReg covariance weight (default: --lam_vic)")
    ap.add_argument("--jepa_norm", choices=["sample", "token"], default="sample",
                    help="divide the JEPA sum by the window's samples (published) or its labelled tokens")
    ap.add_argument("--vic_gamma", type=float, default=1.0)
    ap.add_argument("--vic_bank", type=int, default=256, help="earlier rows added to the VICReg statistics")
    ap.add_argument("--pred_mlp", type=int, default=0, help="> 0: residual MLP predictor with this hidden size")
    ap.add_argument("--jepa_loss", choices=["cosine", "infonce"], default="cosine")
    ap.add_argument("--nce_temp", type=float, default=0.07)
    ap.add_argument("--nce_bank", type=int, default=0, help="InfoNCE negatives queue (earlier targets)")
    ap.add_argument("--diag_bank", type=int, default=256, help="rows behind the logged buf_* diagnostics")
    # equivariance to counterfactual answer edits
    ap.add_argument("--lam_equi", type=float, default=0.0, help="> 0: weight of the four equivariance losses")
    ap.add_argument("--equi_kinds", default="all",
                    help="edit kinds used in training, comma-separated (direction,negation,number,substitution) or "
                         "all; the unseen-edit arm trains on direction only and is tested on number edits")
    ap.add_argument("--equi_dim", type=int, default=128, help="size of the assertion and topic spaces")
    ap.add_argument("--edit_task", choices=["auto", "regex", "gsm8k", "none"], default="auto",
                    help="edit grammar (auto: from the train file name; Synth and Turk are regexes)")
    # controls
    ap.add_argument("--shuffle_pairs", action="store_true", help="assistant views permuted across examples (control)")
    ap.add_argument("--jepa_ratio", type=float, default=1.0, help="share of optimizer steps with the JEPA loss (control)")
    # collapse guard
    ap.add_argument("--kill_after", type=int, default=0, help="0 = never stop a run early")
    ap.add_argument("--kill_margin", type=float, default=0.01)
    ap.add_argument("--kill_var_drop", type=float, default=100.0)
    a = ap.parse_args()
    a.last_token = a.last_token if a.last_token == "auto" else int(a.last_token)
    if a.arm == "sft":
        if a.lam not in (None, 0.0):
            sys.exit("ERROR: --arm sft means lam == 0 exactly (got --lam %s)" % a.lam)
        a.lam, a.k = 0.0, 0
    else:
        if a.lam is None or a.lam <= 0:
            sys.exit(f"ERROR: --arm {a.arm} needs --lam > 0")
        if a.micro_bs < 2:
            print("WARNING: micro_bs < 2, in-batch alignment diagnostics will be NaN")
    if a.arm != "jepa":
        used = [f for f in ("ema_m", "lam_vic", "lam_cov", "pred_mlp", "nce_bank", "lam_equi") if getattr(a, f)]
        if used or a.layer != -1 or a.pool != "last" or a.jepa_loss != "cosine" or a.jepa_norm != "sample":
            sys.exit(f"ERROR: repair options {used or ['layer/pool/jepa_loss']} need --arm jepa")
    if a.device == "cpu":
        a.dtype = "fp32"
    return a


def check_readout(tok, examples, last_token, k, n=50):
    """Stop before training if the read-out is not the token it should be: the last [PRED] token (k > 0) or the last
    content token, in both views. Prints what an integer offset picks, so a wrong offset for a new model is caught."""
    bad = 0
    for ex in examples[:n]:
        for view in ("user", "asst"):
            ids, pos = ex[f"{view}_ids"], ex[f"{view}_pos"]
            at = pos if last_token == "auto" else len(ids) + last_token
            if at != pos:
                bad += 1
            if view == "user" and k > 0:
                assert tok.decode([ids[pos]]) == "<|predictor_1|>", tok.decode([ids[pos]])
    if bad:
        sys.exit(f"ERROR: --last_token {last_token} misses the last content token in {bad} of {2 * min(n, len(examples))} "
                 f"views for this model (e.g. it picks {tok.decode([examples[0]['user_ids'][len(examples[0]['user_ids']) + last_token]])!r}); "
                 "use --last_token auto")
    print(f"read-out check: --last_token {last_token} is the last content token in all checked views")


def lr_lambda(args, total_steps):
    warm = int(round(args.warmup_frac * total_steps))
    floor = args.lr_min / args.lr

    def f(s):
        if s < warm:
            return (s + 1) / warm
        p = (s - warm) / max(1, total_steps - warm)
        if args.sched == "linear":
            return max(0.0, 1.0 - p)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))
    return f, warm


def main():
    args = parse()
    if os.path.exists(args.out_dir) and os.listdir(args.out_dir):
        sys.exit(f"ERROR: out_dir is not empty: {args.out_dir} (refusing to overwrite, pick a new --out_dir)")
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = vars(args)
    cfg["data_sha256"] = {k: sha256_file(cfg[k]) for k in ("train_file", "val_file", "test_file") if cfg.get(k)}
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    use_bf16 = args.dtype == "bf16"
    if use_bf16 and dev.type == "cuda" and not torch.cuda.is_bf16_supported():
        sys.exit("ERROR: this GPU does not support bf16")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    autocast_dtype = torch.bfloat16 if use_bf16 else None

    model, tok = core.load_model_and_tokenizer(args.model, args.k, args.lora_rank, dtype, dev,
                                               grad_ckpt=not args.no_grad_ckpt, seed=args.seed)
    rows = core.read_jsonl(args.train_file)
    with_views = args.arm != "sft"
    examples = [core.build_example(tok, r["messages"], args.k, args.max_length, with_views, args.view_format,
                                    view_src=core.view_source(r)) for r in rows]
    if args.arm == "jepa" and args.lam_equi > 0:
        import edits
        task = edits.task_of(args.train_file) if args.edit_task == "auto" else args.edit_task
        kinds = None if args.equi_kinds == "all" else set(args.equi_kinds.split(","))
        assert kinds is None or kinds <= set(edits.KINDS), f"unknown edit kinds {kinds}"
        erng = random.Random(args.seed + 3)  # one fixed edit per example and seed
        counts = defaultdict(int)
        for ex, r in zip(examples, rows):
            e = edits.choose(edits.edits_for(task, r["messages"][2]["content"]), kinds, erng)
            core.add_edit(tok, ex, r["messages"], args.k, args.view_format, e)
            counts[e[0] if e else "none"] += 1
        print(f"equivariance: edit task {task}, kinds {args.equi_kinds}, examples per kind {dict(counts)}", flush=True)
        if sum(v for k, v in counts.items() if k != "none") == 0:
            sys.exit("ERROR: --lam_equi > 0 but no example has an applicable edit")
    if with_views:
        check_readout(tok, examples, args.last_token, args.k)
    if args.shuffle_pairs:
        perm = list(range(len(examples)))
        random.Random(args.seed + 1).shuffle(perm)
        views = [examples[j]["asst_ids"] for j in perm]
        for ex, v in zip(examples, views):
            ex["asst_ids"] = v
    g = torch.Generator()
    g.manual_seed(args.seed)  # same data order for every arm with the same seed
    pad_id = tok.pad_token_id
    loader = DataLoader(examples, batch_size=args.micro_bs, shuffle=True, drop_last=True, generator=g,
                        collate_fn=lambda b: core.collate(b, pad_id))
    steps_per_epoch = len(loader) // args.accum
    total_steps = steps_per_epoch * args.epochs
    params = [p for p in model.parameters() if p.requires_grad]

    jepa = state = None
    if args.arm == "jepa":
        jepa = core.JepaConfig(args.layer, args.pool, args.views_dropout == "on", args.jepa_loss, args.nce_temp,
                               args.lam_vic, args.vic_gamma, args.lam_cov, args.jepa_norm, args.lam_equi)
        ema = core.EmaTarget(params, args.ema_m) if args.ema_m > 0 else None
        pred = None
        if args.pred_mlp:
            d = model.get_input_embeddings().weight.shape[1]
            pred = core.Predictor(d, args.pred_mlp).to(dev)
        equi = None
        if args.lam_equi > 0:
            import edits
            d = model.get_input_embeddings().weight.shape[1]
            equi = core.EquiHead(d, args.equi_dim, len(edits.KINDS)).to(dev)
        state = core.JepaState(ema, pred, args.vic_bank if (args.lam_vic or args.lam_cov) else 0, args.nce_bank,
                               args.diag_bank, equi)
    elif args.arm == "static":
        state = core.JepaState(diag_bank=args.diag_bank)  # diagnostics only; the static loss is unchanged
    opt_params = params + (list(state.predictor.parameters()) if state is not None and state.predictor else []) \
        + (list(state.equi.parameters()) if state is not None and state.equi is not None else [])
    n_train = sum(p.numel() for p in opt_params)
    opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=0.0, fused=dev.type == "cuda")
    f, warm = lr_lambda(args, total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
    jrng = random.Random(args.seed + 2)
    print(f"arm={args.arm} lam={args.lam} k={args.k} lr={args.lr} rank={args.lora_rank} seed={args.seed} "
          f"sched={args.sched} warmup={warm}")
    print(f"examples={len(examples)} micro_bs={args.micro_bs} accum={args.accum} "
          f"steps/epoch={steps_per_epoch} total_steps={total_steps} trainable_params={n_train / 1e6:.1f}M", flush=True)

    model.train()
    log_f = open(os.path.join(args.out_dir, "train_log.jsonl"), "a", encoding="utf-8")
    step, t0, stop, killed = 0, time.time(), False, None
    last, var0 = {}, None
    for epoch in range(1, args.epochs + 1):
        it = iter(loader)
        for _ in range(steps_per_epoch):
            window = [next(it) for _ in range(args.accum)]
            nt, ns = core.window_sizes(window)
            lam_step = args.lam if args.jepa_ratio >= 1.0 or jrng.random() < args.jepa_ratio else 0.0
            sums, diag = defaultdict(float), defaultdict(list)
            for b in window:
                if lam_step == 0.0:
                    b = {k: v for k, v in b.items() if k in ("input_ids", "attention_mask", "labels")}
                loss, st = core.micro_step(model, b, lam_step, args.last_token, nt, ns, dev, autocast_dtype,
                                           jepa=jepa, state=state)
                if not torch.isfinite(loss):
                    sys.exit(f"ERROR: non-finite loss at step {step + 1}")
                loss.backward()
                sums["lm"] += st["lm_sum"]
                sums["jepa"] += st.get("jepa_sum", 0.0)
                for key in ("cos_pos", "cos_neg", "retrieval_acc", "vic_var", "vic_cov", "equi_equi", "equi_topic_inv",
                            "equi_assert_var", "equi_mirror_sep", "equi_margin"):
                    if key in st:
                        diag[key].append(st[key])
            gn = float(torch.nn.utils.clip_grad_norm_(opt_params, args.max_grad_norm))
            lr_now = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            if state is not None and state.ema is not None:
                state.ema.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            last = {"step": step, "epoch": epoch, "lr": lr_now, "lam": lam_step, "lm_loss": sums["lm"] / nt,
                    "grad_norm": gn, "elapsed_s": round(time.time() - t0, 1)}
            if lam_step > 0:
                last["jepa_loss"] = sums["jepa"] / ns
                # JEPA weight relative to a per-token LM loss; with --jepa_norm token it is lambda itself
                last["lam_eff"] = lam_step if args.jepa_norm == "token" else lam_step * nt / ns
                for key, vals in diag.items():
                    last[key] = sum(vals) / len(vals)
            if dev.type == "cuda":
                last["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if step == 1 or step % args.log_every == 0 or step == total_steps:
                if state is not None and len(state.diag_u) > 2:
                    last.update(core.embedding_diagnostics(state.diag_u.get(), state.diag_a.get()))
                    var0 = var0 or last["total_var_u"]
                    if args.kill_after and step >= max(args.kill_after, warm) and len(state.diag_u) >= state.diag_u.size:
                        if last["buf_margin"] < args.kill_margin:
                            killed = f"buffer margin {last['buf_margin']:.4f} < {args.kill_margin} at step {step}"
                        elif last["total_var_u"] < var0 / args.kill_var_drop:
                            killed = f"total variance fell {var0 / last['total_var_u']:.0f}x by step {step}"
                log_f.write(json.dumps(last) + "\n")
                log_f.flush()
                shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in last.items()}
                print(shown, flush=True)
            if killed:
                print("KILLED:", killed, flush=True)
            if killed or (args.max_steps and step >= args.max_steps):
                stop = True
                break
        if args.save_every_epoch or epoch == args.epochs or stop:
            out = os.path.join(args.out_dir, f"adapter_epoch{epoch}")
            model.save_pretrained(out)
            if state is not None and state.predictor is not None:
                torch.save(state.predictor.state_dict(), os.path.join(out, "predictor.pt"))
            if state is not None and state.equi is not None:
                torch.save(state.equi.state_dict(), os.path.join(out, "equi.pt"))
        if stop:
            break
    secs = time.time() - t0
    samples = step * args.micro_bs * args.accum
    with open(os.path.join(args.out_dir, "final.json"), "w") as f:
        json.dump({"steps": step, "total_steps": total_steps, "killed": killed, "seconds": round(secs, 1),
                   "samples_per_s": round(samples / max(secs, 1e-9), 2), "last": last}, f, indent=1)
    print(f"done: {step} steps, {secs:.0f}s, {samples / max(secs, 1e-9):.2f} samples/s", flush=True)


if __name__ == "__main__":
    main()
