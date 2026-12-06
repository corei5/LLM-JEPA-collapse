"""eval_gsm8k.py - greedy generation + final-answer accuracy on GSM8K.

The answer is the number after "####" (the dataset's own marker, which the fine-tuned models learn to write); a
prediction without the marker is scored by its last number. Numbers are compared after removing commas, "$" and
a trailing ".0". The output JSON has the layout of eval_exact.py ("strict" = correct).

  --predict model : load base model (+ optional LoRA adapter) and generate
  --predict gold  : use the gold answer as the prediction (scorer sanity check, no GPU needed)
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generation

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def final_number(text):
    text = str(text).replace("$", "")
    marked = text.split("####")
    if len(marked) > 1:
        found = NUM.findall(marked[-1])
        if found:
            return normalise(found[0])
    found = NUM.findall(text)
    return normalise(found[-1]) if found else None


def normalise(num):
    num = num.replace(",", "")
    if "." in num:
        num = num.rstrip("0").rstrip(".")
    return num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", choices=["model", "gold"], default="model")
    ap.add_argument("--model", default="Qwen/Qwen2-1.5B-Instruct")
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_examples", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    args = ap.parse_args()

    rows = generation.read_jsonl(args.data)
    if args.max_examples:
        rows = rows[: args.max_examples]
    golds = [r["messages"][2]["content"] for r in rows]
    preds = golds if args.predict == "gold" else generation.generate_all(args, rows)

    items = []
    for i, (g, p) in enumerate(zip(golds, preds)):
        gn, pn = final_number(g), final_number(p)
        items.append({"idx": i, "db_id": "", "gold": g, "pred": p, "gold_answer": gn, "pred_answer": pn,
                      "strict": gn is not None and gn == pn})
    n = len(items)
    correct = sum(1 for x in items if x["strict"])
    no_answer = sum(1 for x in items if x["pred_answer"] is None)
    summary = {"n": n, "correct": correct, "exact_match": correct / n if n else 0.0, "no_answer": no_answer}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "summary": summary, "examples": items}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
