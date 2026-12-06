"""lexical_baseline.py - how far surface overlap alone pairs each question with its answer (a surface-overlap control).

TF-IDF on words and on character 3-grams (fitted on the evaluated pairs, both sides together), cosine between the
user text and every answer text. Reported with the same protocol as embed_diagnostics.py: retrieval@1 among 100
candidates (the true answer + 99 random others, rng 1234, chance 0.01), among 16 (chance 0.0625) and among all N. Put it beside every JEPA number: a pairing that word overlap already solves leaves
a JEPA term little to learn.
usage: python src/lexical_baseline.py datasets/synth_test.jsonl [more files] [--out results/lexical_baseline.json]
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core


def retrieval(sim, n_cand, seed=1234):
    rng = np.random.default_rng(seed)
    n = sim.shape[0]
    pos = np.diag(sim)
    hits = []
    for i in range(n):
        others = rng.choice(np.delete(np.arange(n), i), size=min(n_cand - 1, n - 1), replace=False)
        hits.append(bool((sim[i, others] < pos[i]).all()))
    return float(np.mean(hits))


def scores(users, answers):
    out = {}
    for name, vec in (("word", TfidfVectorizer(analyzer="word", lowercase=True)),
                      ("char3", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=True))):
        vec.fit(users + answers)
        u, a = vec.transform(users), vec.transform(answers)
        sim = (u @ a.T).toarray()  # rows are L2-normalised, so this is the cosine
        out[name] = {"retrieval100": retrieval(sim, 100), "retrieval16": retrieval(sim, 16),
                     "retrieval_all": float((sim.argmax(1) == np.arange(len(users))).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = {}
    for path in args.files:
        rows = core.read_jsonl(path)
        views = [core.view_source(r) for r in rows]  # the two texts the JEPA loss pairs (HellaSwag: context, ending)
        users = [v[1]["content"] for v in views]
        answers = [v[2]["content"] for v in views]
        res[os.path.basename(path)] = {"n": len(rows), **scores(users, answers)}
        r = res[os.path.basename(path)]
        print(f"{os.path.basename(path):28s} n={r['n']:5d}  word r100 {r['word']['retrieval100']:.3f} r16 "
              f"{r['word']['retrieval16']:.3f} all {r['word']['retrieval_all']:.3f} | char3 r100 "
              f"{r['char3']['retrieval100']:.3f} r16 {r['char3']['retrieval16']:.3f} all {r['char3']['retrieval_all']:.3f}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
