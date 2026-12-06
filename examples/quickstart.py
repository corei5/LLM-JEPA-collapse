"""Train SFT, the published recipe and JEPA-VE on the same data, then compare accuracy and collapse.

python examples/quickstart.py --model Qwen/Qwen2-1.5B-Instruct --train train.jsonl --test test.jsonl
"""
import argparse

from llm_jepa import JepaTrainer, TrainConfig, collapse_report, embed_pairs, evaluate, load_rows, load_trained

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2-1.5B-Instruct")
ap.add_argument("--train", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--max_steps", type=int, default=0, help="> 0 for a short trial")
args = ap.parse_args()

test = load_rows(args.test)
for preset in ("sft", "llm-jepa", "jepa-ve"):
    cfg = TrainConfig.from_preset(preset, model=args.model, train_file=args.train, output_dir=f"runs/{preset}",
                                  lr=args.lr, max_steps=args.max_steps)
    JepaTrainer(cfg).train()
    model, tok = load_trained(cfg.output_dir)
    acc = evaluate(model, tok, test)["summary"]["accuracy"]
    u, a = embed_pairs(model, tok, test, k_pred=cfg.k_pred)
    rep = collapse_report(u, a)
    print(f"{preset:9s} accuracy {acc:.3f}  margin {rep['margin']:.4f}  centred margin {rep['margin_c']:.4f}  "
          f"eff. rank {rep['eff_rank_u']:.1f}")
