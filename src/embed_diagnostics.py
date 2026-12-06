"""embed_diagnostics.py - collapse diagnostics on dumped test embeddings (.npz from dump_embeddings.py).

Per file, raw and centred (each view minus its mean): margin = cos_pos - cos_neg; retrieval@1 among 100
candidates (the true answer + 99 random others, chance 0.01) and among all N; effective rank and total variance
of each view; alignment and uniformity. With --repeat FILE (the same pairs embedded again with another batch size
and row order) also the noise share. Each value is checked against fixed thresholds.
If the file holds edited answers (dump_embeddings.py --edits), per edit kind the phase-3 measures: edit margin
1 - cos(a, a_edit) and robustness, how often the question (or the prediction p = g(u), when saved) is closer to its
true answer than to that answer's edit (chance 0.5).
usage: python src/embed_diagnostics.py RUN/emb/test_fp32.npz [--repeat RUN/emb/test_fp32_rev.npz] [--out diag.json]
"""
import argparse
import json
import os

import numpy as np

GATES = {  # name: (healthy if ..., dead if ...)
    "margin": (lambda v: v > 0.05, lambda v: v < 0.01),
    "eff_rank_u": (lambda v: v > 100, lambda v: v < 20),
    "retrieval100": (lambda v: v > 0.20, lambda v: v < 0.02),
    "noise_share_max": (lambda v: v < 0.01, lambda v: v > 0.10),
}


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def eff_rank(x):
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


def block(u, a, rng, n_cand=100):
    un, an = unit(u), unit(a)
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


def diagnostics(u, a, seed=1234):
    rng = np.random.default_rng(seed)
    out = {"n": len(u), "d": u.shape[1]}
    out.update(block(u, a, rng))
    out.update({k + "_c": v for k, v in block(u - u.mean(0), a - a.mean(0), np.random.default_rng(seed)).items()})
    out["eff_rank_u"], out["eff_rank_a"] = eff_rank(u), eff_rank(a)
    out["total_var_u"] = float(((u - u.mean(0)) ** 2).sum(1).mean())
    out["total_var_a"] = float(((a - a.mean(0)) ** 2).sum(1).mean())
    un, an = unit(u), unit(a)
    out["alignment"] = float(((un - an) ** 2).sum(1).mean())
    sub = un[rng.choice(len(un), size=min(2000, len(un)), replace=False)]
    d2 = np.clip(2 - 2 * sub @ sub.T, 0, None)
    out["uniformity"] = float(np.log(np.exp(-2 * d2).mean()))
    return out


def noise_share(x, y):
    noise = ((x - y) ** 2).sum(1).mean() / 2.0
    return float(noise / ((x - x.mean(0)) ** 2).sum(1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--repeat", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    z = np.load(args.npz)
    u, a = z["u"].astype(np.float64), z["a"].astype(np.float64)
    out = {"file": os.path.abspath(args.npz)}
    out.update(diagnostics(u, a))
    q = z["p"].astype(np.float64) if "p" in z.files else u
    out["edits_query"] = "prediction p" if "p" in z.files else "question u"
    for key in [f for f in z.files if f.startswith("e_")]:
        kind = key[2:]
        idx = z[f"idx_{kind}"]
        e = z[key].astype(np.float64)
        qa = (unit(q[idx]) * unit(a[idx])).sum(1)
        qe = (unit(q[idx]) * unit(e)).sum(1)
        out[f"edit_margin_{kind}"] = float((1 - (unit(a[idx]) * unit(e)).sum(1)).mean())
        out[f"robustness_{kind}"] = float((qa > qe).mean())
        out[f"edit_n_{kind}"] = int(len(idx))
    if args.repeat:
        r = np.load(args.repeat)
        out["noise_share_u"] = noise_share(u, r["u"].astype(np.float64))
        out["noise_share_a"] = noise_share(a, r["a"].astype(np.float64))
        out["noise_share_max"] = max(out["noise_share_u"], out["noise_share_a"])
    out["gates"] = {}
    for name, (ok, dead) in GATES.items():
        if name in out:
            v = out[name]
            out["gates"][name] = "healthy" if ok(v) else ("DEAD" if dead(v) else "weak")
    for k, v in out.items():
        if k not in ("gates", "file"):
            print(f"{k:16s} {v:.4f}" if isinstance(v, float) else f"{k:16s} {v}")
    print("gates:", out["gates"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
