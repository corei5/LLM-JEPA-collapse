"""dump_embeddings.py - save user-view / assistant-view embeddings of the test pairs for linearity.py and
embed_diagnostics.py. Same loading and embedding code as probe_alignment.py (core.encode, offset -3, max_length 512).

--precision fp32 (default) loads fp32 weights and computes without autocast, so the embeddings carry no bf16
rounding; bf16 reproduces the training-time precision. --layer/--pool choose the read-out;
--layer may list several layers, one file per layer (<label>_L<layer>_<pool>.npz).
usage: python src/dump_embeddings.py --val FILE --k 0 --outdir DIR --adapters label=PATH [label=PATH ...]   (PATH 'none' = base)
"""
import argparse
import gc
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import core
from probe_alignment import load, embed_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--outdir", default="emb")
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--layer", type=int, nargs="+", default=[-1])
    ap.add_argument("--pool", choices=["last", "mean"], default="last")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--view_format", choices=core.VIEW_FORMATS, default="paper", help="as used in training")
    ap.add_argument("--model", default="Qwen/Qwen2-1.5B-Instruct")
    ap.add_argument("--last_token", default="-3", help='as used in training: an offset or "auto"')
    ap.add_argument("--reverse", action="store_true", help="embed rows in reverse order (noise check), saved in the original order")
    ap.add_argument("--edits", action="store_true",
                    help="also embed every applicable counterfactual edit of each answer (src/edits.py): arrays "
                         "e_<kind> and idx_<kind> (rows of the original file) for the phase-3 robustness test")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False  # fp32 means fp32: TF32 matmuls would round to 10 bits
    rows = core.read_jsonl(args.val)
    if args.reverse:
        rows = rows[::-1]
    fp32 = args.precision == "fp32"
    offset = args.last_token if args.last_token == "auto" else int(args.last_token)
    os.makedirs(args.outdir, exist_ok=True)
    for item in args.adapters:
        label, path = item.split("=", 1)
        model = tok = None
        for layer in args.layer:
            name = label if args.layer == [-1] and args.pool == "last" else f"{label}_L{layer}_{args.pool}"
            out = os.path.join(args.outdir, name + ".npz")
            if os.path.exists(out):
                print("skip", out)
                continue
            if model is None:
                model, tok = load(path, dev, torch.float32 if fp32 else torch.bfloat16, args.model)
            u, a = embed_all(model, tok, rows, args.k, dev, bs=args.bs, layer=layer, pool=args.pool, autocast=not fp32,
                             view_format=args.view_format, offset=offset)
            u, a = u.numpy().astype(np.float32), a.numpy().astype(np.float32)
            if args.reverse:
                u, a = u[::-1].copy(), a[::-1].copy()
            extra = {}
            pred_path = os.path.join(path, "predictor.pt") if path != "none" else ""
            if pred_path and os.path.exists(pred_path):  # the trained predictor g: prediction p = g(u)
                sd = torch.load(pred_path, map_location="cpu")
                g = core.Predictor(sd["fc1.weight"].shape[1], sd["fc1.weight"].shape[0])
                g.load_state_dict(sd)
                with torch.no_grad():
                    extra["p"] = g(torch.from_numpy(u)).numpy().astype(np.float32)
            if args.edits and not args.reverse:
                import edits
                task = edits.task_of(args.val)
                for kind in edits.KINDS:
                    idx, rows_k = [], []
                    for i, r in enumerate(rows):
                        e = next((x for x in edits.edits_for(task, r["messages"][2]["content"]) if x[0] == kind), None)
                        if e:
                            idx.append(i)
                            rows_k.append({"messages": [r["messages"][0], r["messages"][1],
                                                        {"role": "assistant", "content": e[1]}]})
                    if rows_k:
                        _, ae = embed_all(model, tok, rows_k, args.k, dev, bs=args.bs, layer=layer, pool=args.pool,
                                          autocast=not fp32, view_format=args.view_format, offset=offset)
                        extra[f"e_{kind}"] = ae.numpy().astype(np.float32)
                        extra[f"idx_{kind}"] = np.array(idx, dtype=np.int64)
            np.savez(out, u=u, a=a, **extra)
            print("saved", out, u.shape, args.precision, flush=True)
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
