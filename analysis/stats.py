"""stats.py - statistics behind the paper's pooled and cross-model results.

pooled()         random-effects (DerSimonian-Laird) pooled estimate of paired differences, with a TOST equivalence
                 check against +-bound (90% interval inside the bound)
errcorr()        RQ6, chance-corrected: does cross-model agreement exceed what the models' accuracies alone imply?
                 Per model pair: phi correlation of the error indicators, observed / independent both-wrong rate,
                 Cohen's kappa of the answers (expected agreement from the two accuracies). Bootstrap over items.
seed_baseline()  RQ6 reference: the same statistics between seeds of one model (its similarity with itself)
base_vs_sft()    RQ5: does fine-tuning itself reduce the diversity of a model's sampled answers (base -> SFT)?
dissociation()   RQ2 -> RQ5: is the final state of the JEPA term related to how much the outputs move?
"""
import math
import os

import numpy as np


# ----------------------------------------------------------------------------- pooled effect + equivalence
def pooled(items, bound=0.01):
    """items: dicts with delta, lo, hi (95% intervals, same unit). Returns the random-effects mean, 95% and 90%
    intervals, tau, n, and whether the 90% interval lies within +-bound (TOST equivalence at alpha 0.05)."""
    it = [p for p in items if p.get("delta") is not None and p.get("lo") is not None and p.get("hi") is not None and p["hi"] > p["lo"]]
    if len(it) < 2:
        return None
    y = np.array([p["delta"] for p in it], float)
    se = np.array([(p["hi"] - p["lo"]) / 3.92 for p in it], float)
    w = 1 / se ** 2
    fe = float(np.sum(w * y) / np.sum(w))
    q = float(np.sum(w * (y - fe) ** 2))
    c = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (q - (len(y) - 1)) / c) if c > 0 else 0.0
    wr = 1 / (se ** 2 + tau2)
    mu = float(np.sum(wr * y) / np.sum(wr))
    s = float(math.sqrt(1 / np.sum(wr)))
    i2 = max(0.0, (q - (len(y) - 1)) / q) if q > 0 else 0.0
    return {"mean": mu, "lo": mu - 1.96 * s, "hi": mu + 1.96 * s, "lo90": mu - 1.645 * s, "hi90": mu + 1.645 * s,
            "tau": math.sqrt(tau2), "i2": i2, "n": len(y), "bound": bound,
            "equivalent": (mu - 1.645 * s) > -bound and (mu + 1.645 * s) < bound,
            "n_up": int(sum(1 for p in it if p["lo"] > 0)), "n_down": int(sum(1 for p in it if p["hi"] < 0))}


# ----------------------------------------------------------------------------- RQ6, chance-corrected
def _load_preds(path, ds, norm):
    import json
    try:
        d = json.load(open(path))
    except Exception:
        return None
    ex = d.get("examples") or []
    if not ex:
        return None
    return [(norm(x.get("pred"), ds), norm(x.get("gold"), ds)) for x in ex]


def _encode(P):
    """answers and gold as integer ids (models x items), for fast vectorised pair statistics"""
    n = min(len(p) for p in P)
    ids = {}
    A = np.array([[ids.setdefault(p[i][0], len(ids)) for i in range(n)] for p in P], dtype=np.int64)
    G = np.array([ids.setdefault(P[0][i][1], len(ids)) for i in range(n)], dtype=np.int64)
    return A, G


def _pair_stats(A, G, idx=None):
    """A: models x items answer ids, G: gold ids. Mean over model pairs of: phi of the error indicators,
    observed / independent both-wrong ratio, kappa of the answers (chance = both right by independence), raw
    agreement; and the mean accuracy."""
    if idx is not None:
        A, G = A[:, idx], G[idx]
    W = (A != G[None, :]).astype(float)
    n = W.shape[1]
    e = W.mean(1)
    both = W @ W.T / n
    iu = np.triu_indices(len(e), 1)
    ei, ej, b = e[iu[0]], e[iu[1]], both[iu]
    den = np.sqrt(ei * (1 - ei) * ej * (1 - ej))
    ok = den > 0
    phi = (b[ok] - ei[ok] * ej[ok]) / den[ok]
    okr = ei * ej > 0
    ratio = b[okr] / (ei[okr] * ej[okr])
    ag = np.array([(A[i] == A[j]).mean() for i, j in zip(*iu)])
    pe = (1 - ei) * (1 - ej)
    okk = pe < 1
    kap = (ag[okk] - pe[okk]) / (1 - pe[okk])
    f = lambda x: float(x.mean()) if len(x) else None
    return {"phi": f(phi), "ratio": f(ratio), "kappa": f(kap), "agree": f(ag), "acc": float(1 - W.mean())}


def errcorr(ex, norm, models, datasets=("synth", "turk", "gsm8k", "hellaswag", "rotten_tomatoes", "nq_open", "yelp"), n_boot=200):
    """ex: experiments folder; models: {key: hf_id}. Conditions: base (zero-shot), sft, static, vicema (seed 82)."""
    out = []
    rng = np.random.default_rng(7)
    for ds in datasets:
        cond = {"base": {k: p for k in models if (p := _load_preds(os.path.join(ex, "panel", "runs", f"{k}_zeroshot_{ds}", "test_eval.json"), ds, norm))}}
        for arm in ("sft", "static", "vicema"):
            cond[arm] = {k: p for k in models if (p := _load_preds(os.path.join(ex, "models", "runs", f"{k}_{ds}_{arm}_s82", "test_eval.json"), ds, norm))}
        for c, P in cond.items():
            ks = sorted(P)
            if len(ks) < 3:
                continue
            A, G = _encode([P[k] for k in ks])
            n = A.shape[1]
            st = _pair_stats(A, G)
            bs = [_pair_stats(A, G, rng.integers(0, n, n))["phi"] for _ in range(n_boot)]
            bs = [b for b in bs if b is not None]
            st.update({"dataset": ds, "condition": c, "n_models": len(ks), "n_items": n,
                       "phi_lo": float(np.percentile(bs, 2.5)) if bs else None, "phi_hi": float(np.percentile(bs, 97.5)) if bs else None})
            out.append(st)
    return out


# ----------------------------------------------------------------------------- RQ5: base -> SFT
def base_vs_sft(evals, datasets=("gsm8k",)):
    """Paired by model: answer entropy and distinct answers of the base model vs its SFT runs (mean over seeds)."""
    out = []
    for ds in datasets:
        base = {e["model"]: e for e in evals if e["dataset"] == ds and e["arm"] == "base"}
        sft = {}
        for e in evals:
            if e["dataset"] == ds and e["arm"] == "sft" and e.get("exp") == "models":
                sft.setdefault(e["model"], []).append(e)
        pairs = [(base[m], sft[m]) for m in sorted(set(base) & set(sft))]
        if len(pairs) < 3:
            continue
        rows = []
        for b, ss in pairs:
            se = float(np.mean([s["answer_entropy"] for s in ss if s.get("answer_entropy") is not None]))
            sa = float(np.mean([s["acc_sample"] for s in ss if s.get("acc_sample") is not None])) if any(s.get("acc_sample") is not None for s in ss) else None
            rows.append({"model": b["model"], "base": b["answer_entropy"], "sft": se, "acc_base": b.get("acc_sample"), "acc_sft": sa})
        d = np.array([r["sft"] - r["base"] for r in rows])
        bs = [float(np.mean(d[np.random.default_rng(i).integers(0, len(d), len(d))])) for i in range(1000)]
        out.append({"dataset": ds, "n": len(rows), "base_med": float(np.median([r["base"] for r in rows])),
                    "sft_med": float(np.median([r["sft"] for r in rows])), "delta": float(d.mean()),
                    "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                    "n_lower": int((d < 0).sum()), "rows": rows})
    return out


# ----------------------------------------------------------------------------- RQ2 -> RQ5
def _short(m):
    return str(m).split("/")[-1]


def dissociation(series, contrasts, alive_margin=0.05, dead_margin=0.01):
    """Join each JEPA run's final margin with its paired entropy contrast (panel, seed 82): compare the size of the
    output change for collapsed and living JEPA terms, and the rank correlation of margin with |delta entropy|."""
    fin = {}
    for s in series:
        if s.get("exp") != "models" or not s.get("pts"):
            continue
        arm = "static" if s.get("arm") == "static" else ("vicema" if "EMA" in str(s.get("method", "")) else None)
        last = next((p for p in reversed(s["pts"]) if p[1] is not None), None)
        if arm and last:
            fin[(_short(s["model"]), s["dataset"], arm, s.get("seed"))] = last[1]
    rows = []
    for c in contrasts:
        if c.get("exp") != "models" or not c.get("answer_entropy"):
            continue
        for sd in c["seeds"]:
            m = fin.get((_short(c["model"]), c["dataset"], c["arm"], sd))
            if m is not None:
                rows.append({"margin": m, "d": c["answer_entropy"]["delta"], "arm": c["arm"]})
    if len(rows) < 6:
        return None
    dead = [abs(r["d"]) for r in rows if r["margin"] < dead_margin]
    alive = [abs(r["d"]) for r in rows if r["margin"] > alive_margin]
    x = np.array([r["margin"] for r in rows])
    y = np.array([abs(r["d"]) for r in rows])
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    rho = float(np.corrcoef(rk(x), rk(y))[0, 1])
    rng = np.random.default_rng(3)
    perm = [float(np.corrcoef(rk(x), rk(rng.permutation(y)))[0, 1]) for _ in range(2000)]
    return {"n": len(rows), "n_dead": len(dead), "n_alive": len(alive),
            "abs_dead": float(np.median(dead)) if dead else None, "abs_alive": float(np.median(alive)) if alive else None,
            "rho": rho, "p": float(np.mean([abs(p) >= abs(rho) for p in perm]))}


# ----------------------------------------------------------------------------- RQ6 baseline: the same model, other seeds
def seed_baseline(ex, norm, models, datasets=("synth", "turk")):
    """Error correlation between the SFT runs of ONE model with different seeds (23, 37, 82): the similarity a model
    has with itself. Cross-model correlation close to this ceiling means models of different families behave almost
    like reruns of one model; item difficulty alone would also raise the cross-seed value, so it is the right baseline."""
    ex = os.path.join(ex, "models", "runs")
    out = []
    for ds in datasets:
        vals = []
        for k in models:
            P = [p for sd in (23, 37, 82) if (p := _load_preds(os.path.join(ex, f"{k}_{ds}_sft_s{sd}", "test_eval.json"), ds, norm))]
            if len(P) >= 2:
                A, G = _encode(P)
                st = _pair_stats(A, G)
                if st["phi"] is not None:
                    vals.append(st)
        if len(vals) >= 3:
            out.append({"dataset": ds, "n_models": len(vals), "phi_med": float(np.median([v["phi"] for v in vals])),
                        "phi_min": float(min(v["phi"] for v in vals)), "phi_max": float(max(v["phi"] for v in vals)),
                        "agree_mean": float(np.mean([v["agree"] for v in vals]))})
    return out
