"""Command line: llm-jepa <command> [options]

  presets      list the training presets
  models       list the tested models and their aliases
  init-config  write a config file from a preset, to edit and pass to train --config
  train        fine-tune a model (every TrainConfig field is a flag: llm-jepa train --help)
  eval         greedy answers + accuracy on a test file
  diversity    sample several answers per prompt and measure their diversity
  diagnose     question/answer embeddings of a model and their collapse diagnostics
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import typing

from .config import TrainConfig, describe_presets, preset_names


# ---------------------------------------------------------------------------------------------------- helpers
def _field_type(f):
    t = f.type
    origin = typing.get_origin(t)
    args = [a for a in typing.get_args(t) if a is not type(None)]
    if origin is typing.Union and len(args) == 1:
        t, origin = args[0], typing.get_origin(args[0])
    if f.name == "last_token":
        return "last_token"
    if origin in (list, typing.List):
        return "list"
    return t


def _add_config_flags(ap):
    """Every TrainConfig field as --field-name (defaults None, so only given flags override the config)."""
    g = ap.add_argument_group("training settings (TrainConfig fields; override the preset / config file)")
    for f in dataclasses.fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        t = _field_type(f)
        default = f.default if f.default is not dataclasses.MISSING else None
        helptext = f"(default {default})"
        if t is bool:
            g.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None, help=helptext)
        elif t == "list":
            g.add_argument(flag, dest=f.name, default=None, metavar="A,B,...",
                           type=lambda s: [x.strip() for x in s.split(",") if x.strip()], help=helptext)
        elif t == "last_token":
            g.add_argument(flag, dest=f.name, default=None, metavar="auto|INT", help=helptext)
        elif t in (int, float, str):
            g.add_argument(flag, dest=f.name, type=t, default=None, help=helptext)
        else:  # pragma: no cover
            raise TypeError(f"no CLI type for field {f.name}: {f.type}")


def _write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def _add_data_flags(ap):
    ap.add_argument("--data", required=True, help="test file (.jsonl/.json/.csv/.parquet) or hf:<dataset>[:<config>]")
    ap.add_argument("--split", default="test", help="split for hf:<dataset> (default test)")
    ap.add_argument("--question-field", default=None)
    ap.add_argument("--answer-field", default=None)
    ap.add_argument("--system-field", default=None)
    ap.add_argument("--system-prompt", default=None)
    ap.add_argument("--max-examples", type=int, default=0)


def _add_model_flags(ap):
    ap.add_argument("--run", "--model", dest="run", required=True,
                    help="a training output folder, an adapter folder, or a Hugging Face model id / alias")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder for a plain base model")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    ap.add_argument("--trust-remote-code", action="store_true")


def _rows(args):
    from .data import load_rows
    return load_rows(args.data, args.split, args.question_field, args.answer_field, args.system_field,
                     args.system_prompt, args.max_examples)


def _model(args):
    from .modeling import load_trained
    return load_trained(args.run, args.adapter, args.device, args.dtype, merge=True,
                        trust_remote_code=args.trust_remote_code)


def _run_config(run):
    p = os.path.join(run, "llm_jepa_config.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


# ---------------------------------------------------------------------------------------------------- commands
def cmd_train(args):
    from .trainer import JepaTrainer
    if args.config:
        cfg = TrainConfig.load(args.config)
        if args.preset:
            sys.exit("give --config or --preset, not both (a config file can name its preset)")
    else:
        cfg = TrainConfig.from_preset(args.preset) if args.preset else TrainConfig()
    changes = {f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig)
               if getattr(args, f.name, None) is not None}
    if "last_token" in changes and changes["last_token"] != "auto":
        changes["last_token"] = int(changes["last_token"])
    cfg = cfg.replace(**changes)
    if not cfg.train_file:
        sys.exit("give --train-file (or train_file in the config)")
    if args.dry_run:
        print(json.dumps(cfg.to_dict(), indent=1))
        cfg.validate()
        return
    result = JepaTrainer(cfg).train()
    print(json.dumps({k: v for k, v in result.items() if k != "last"}, indent=1))


def cmd_eval(args):
    from .evaluation import evaluate
    rows = _rows(args)
    model, tok = _model(args)
    rep = evaluate(model, tok, rows, metric=args.metric, batch_size=args.batch_size,
                   max_new_tokens=args.max_new_tokens, verbose=True)
    print(json.dumps(rep["summary"], indent=1))
    if args.out:
        _write_json(rep, args.out)


def cmd_diversity(args):
    from .evaluation import diversity
    rows = _rows(args)
    model, tok = _model(args)
    rep = diversity(model, tok, rows, n_samples=args.n_samples, n_prompts=args.n_prompts,
                    temperature=args.temperature, metric=args.metric, max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size, seed=args.seed, verbose=True)
    print(json.dumps(rep["summary"], indent=1))
    if args.out:
        _write_json(rep, args.out)


def cmd_diagnose(args):
    import numpy as np

    from .diagnostics import collapse_report, format_report
    from .embeddings import embed_pairs
    rc = _run_config(args.run)
    k = args.k_pred if args.k_pred is not None else (rc.get("k_pred", 0) if rc.get("objective", "sft") != "sft" else 0)
    view_format = args.view_format or rc.get("view_format", "paper")
    last_token = args.last_token or rc.get("last_token", "auto")
    last_token = last_token if last_token == "auto" else int(last_token)
    layer = args.layer if args.layer is not None else rc.get("layer", -1)
    pool = args.pool or rc.get("pool", "last")
    rows = _rows(args)
    model, tok = _model(args)
    u, a = embed_pairs(model, tok, rows, k_pred=k, last_token=last_token, view_format=view_format, layer=layer,
                       pool=pool, batch_size=args.batch_size)
    rep = collapse_report(u, a)
    print(format_report(rep))
    if args.out:
        _write_json(rep, args.out)
    if args.save_embeddings:
        np.savez_compressed(args.save_embeddings, u=u, a=a)


def build_parser():
    ap = argparse.ArgumentParser(prog="llm-jepa", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"llm-jepa-kit {__import__('llm_jepa').__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="list the training presets")
    sub.add_parser("models", help="list the tested models")

    p = sub.add_parser("init-config", help="write a config file from a preset")
    p.add_argument("--preset", default="jepa-ve", choices=preset_names())
    p.add_argument("-o", "--out", default="config.json", help=".json or .yaml")

    p = sub.add_parser("train", help="fine-tune a model", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--preset", choices=preset_names(), default=None, help="starting settings")
    p.add_argument("--config", default=None, help="a .json / .yaml config (from init-config)")
    p.add_argument("--dry-run", action="store_true", help="print the final settings and stop")
    _add_config_flags(p)

    p = sub.add_parser("eval", help="greedy answers and accuracy")
    _add_model_flags(p)
    _add_data_flags(p)
    p.add_argument("--metric", default="exact", choices=["exact", "gsm8k", "contains", "choice"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--out", default=None, help="write predictions and summary to this .json")

    p = sub.add_parser("diversity", help="diversity of sampled answers")
    _add_model_flags(p)
    _add_data_flags(p)
    p.add_argument("--metric", default="exact", choices=["exact", "gsm8k", "contains", "choice"])
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--n-prompts", type=int, default=200)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64, help="sequences per generate call")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", default=None)

    p = sub.add_parser("diagnose", help="collapse diagnostics of question/answer embeddings")
    _add_model_flags(p)
    _add_data_flags(p)
    p.add_argument("--k-pred", type=int, default=None, help="default: from the run's config, else 0")
    p.add_argument("--view-format", choices=["paper", "as_user"], default=None)
    p.add_argument("--last-token", default=None)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--pool", choices=["last", "mean"], default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", default=None, help="write the report to this .json")
    p.add_argument("--save-embeddings", default=None, help="write u and a to this .npz")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "presets":
        print(describe_presets())
    elif args.command == "models":
        from .models import describe_models
        print(describe_models())
    elif args.command == "init-config":
        d = {"preset": args.preset, "model": "Qwen/Qwen2-1.5B-Instruct", "train_file": "train.jsonl",
             "output_dir": f"runs/{args.preset}", "lr": 1e-4, "epochs": 4, "seed": 82}
        if args.out.endswith((".yaml", ".yml")):
            import yaml
            with open(args.out, "w", encoding="utf-8") as fh:
                yaml.safe_dump(d, fh, sort_keys=False)
        else:
            _write_json(d, args.out)
        print(f"wrote {args.out}; any TrainConfig field can be added (llm-jepa train --help)")
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "eval":
        cmd_eval(args)
    elif args.command == "diversity":
        cmd_diversity(args)
    elif args.command == "diagnose":
        cmd_diagnose(args)


if __name__ == "__main__":
    main()
