"""aggregate.py - collect the finished runs under experiments/ into the result files behind every figure and table.

    python analysis/aggregate.py                       # reads experiments/, writes results/*.json
    python analysis/aggregate.py --experiments DIR --out DIR

results/runs.json       one record per training / zero-shot run (settings, accuracy, collapse diagnostics)
results/paired.json     every JEPA configuration against the best SFT configuration of the same experiment, model,
                        dataset and stage, paired by seed; 95% two-level bootstrap interval (seeds, then examples)
results/curves.json     training curves of every JEPA run on log-spaced steps (margin, cosines, effective rank)
results/probe.json      untrained-model layer probe (scripts/probe_layers.sh)
results/diversity.json  RQ5 sampled-output diversity and paired contrasts; RQ6 cross-model agreement
results/agreement_stats.json  RQ6 chance-corrected error correlation (kappa, phi) and the same-model seed baseline

Only the models of configs/models.tsv are used. An experiment folder that contains a file named ARCHIVED is read as
source "replication" (the first, independent replication run, whose runs carry no DONE marker); every other folder as
source "main".
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATASETS = ("synth", "turk", "gsm8k", "hellaswag", "rotten_tomatoes", "nq_open", "yelp")
SKIP_EXPS = ("diversity", "probe", "slurm", "smoke")
SKIP_RUN = re.compile(r"^$")  # nothing skipped by name


# ----------------------------------------------------------------------------- helpers
def jload(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def read_log(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return rows


def load_models():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "configs", "models.tsv")), delimiter="\t"))
    return {r["key"]: r for r in rows}


MODELS = load_models()
BY_HF = {r["hf_id"].lower(): r for r in MODELS.values()}
BY_BASE = {r["hf_id"].split("/")[-1].lower(): r for r in MODELS.values()}


def model_meta(hf):
    hf = (hf or "").replace("\\", "/").rstrip("/")
    base = hf.split("/")[-1].lower()
    r = BY_HF.get(hf.lower()) or BY_BASE.get(base)
    sizes = re.findall(r"(\d+(?:\.\d+)?)([bm])(?![a-z])", base)
    size = (float(sizes[-1][0]) / (1000 if sizes[-1][1] == "m" else 1)) if sizes else None
    if not r:
        return None
    return {"family": r["family"], "arch": r["architecture"], "tier": r["size_tier"], "size_b": size}


def accuracy(ev):
    if not ev:
        return None
    s = ev.get("summary", ev)
    for k in ("exact_match", "accuracy", "acc"):
        if finite(s.get(k)):
            return float(s[k])
    return None


def dataset_of(args):
    if args.get("dataset"):
        return args["dataset"]
    tf = (args.get("train_file", "") or "").replace("\\", "/")
    m = re.search(r"(?:^|/)(?:data|datasets/pilot)/([^/]+)/pilot_train", tf) or re.search(r"datasets/([a-z0-9_]+?)_train", tf)
    return m.group(1) if m else os.path.basename(tf).split("_")[0]


def method_of(a):
    """Short name of the fine-tuning method a run's arguments describe."""
    arm = a.get("arm")
    if arm == "zeroshot":
        return "zero-shot (no training)"
    if arm == "sft" or not (a.get("lam") or 0):
        return "SFT"
    if arm == "static":
        return "static cosine-JEPA"
    m = "JEPA-" + ("InfoNCE" if a.get("jepa_loss") == "infonce" else "cos")
    m += "".join(t for t, on in ((" +EMA", (a.get("ema_m") or 0) > 0), (" +VICReg", (a.get("lam_vic") or 0) > 0),
                                 (" +equi", (a.get("lam_equi") or 0) > 0), (" +pred", (a.get("pred_mlp") or 0) > 0)) if on)
    if a.get("shuffle_pairs"):
        m += " [shuffled-pair control]"
    if (a.get("jepa_ratio") or 1) < 1:
        m += f" [ratio {a.get('jepa_ratio')}]"
    return m


def arm_of(a):
    """Arm label used by the diversity analysis: sft, static, vicema (JEPA-VE), vic (JEPA-V)."""
    if not a:
        return None
    if a.get("arm") in ("sft", "static"):
        return a["arm"]
    if (a.get("ema_m") or 0) > 0 and (a.get("lam_vic") or 0) > 0:
        return "vicema"
    if (a.get("lam_vic") or 0) > 0:
        return "vic"
    return a.get("arm")


# ----------------------------------------------------------------------------- runs
def find_runs(root, exclude=None, exclude_ema=None):
    """Run folders under root. exclude: regex of experiment folders to leave out; exclude_ema: regex of experiment
    folders whose EMA runs are left out (runs from an earlier stage of a study, kept for the record)."""
    out = []
    for args_path in glob.glob(os.path.join(root, "*", "runs", "**", "args.json"), recursive=True):
        d = os.path.dirname(args_path)
        if "/emb" in d or "adapter" in os.path.basename(d):
            continue
        exp = os.path.relpath(d, root).split(os.sep)[0]
        if exp in SKIP_EXPS or SKIP_RUN.search(os.path.basename(d)) or (exclude and re.search(exclude, exp)):
            continue
        if exclude_ema and re.search(exclude_ema, exp) and ((jload(args_path) or {}).get("ema_m") or 0) > 0:
            continue
        source = "replication" if os.path.exists(os.path.join(root, exp, "ARCHIVED")) else "main"
        out.append((source, exp, d))
    return sorted(out)


def run_summary(source, exp, d):
    args = jload(os.path.join(d, "args.json")) or {}
    meta = model_meta(args.get("model") or "Qwen/Qwen2-1.5B-Instruct")
    if meta is None:
        return None
    final = jload(os.path.join(d, "final.json"))
    done = os.path.exists(os.path.join(d, "DONE")) or (final is not None and source == "replication")
    if not done:
        return None
    log = read_log(os.path.join(d, "train_log.jsonl"))
    val, test, diag = (jload(os.path.join(d, f)) for f in ("val_eval.json", "test_eval.json", "test_diag.json"))
    killed = (final or {}).get("killed")
    total = (final or {}).get("total_steps") or args.get("max_steps") or None
    kill_margin = float(args.get("kill_margin", 0.01) or 0.01)
    warm = int((args.get("warmup_frac") or 0) * (total or 0))
    jepa = args.get("arm") != "sft" and (args.get("lam") or 0) > 0
    collapse_step = None
    for r in log:
        mg = r.get("buf_margin")
        if mg is None and finite(r.get("cos_pos")) and finite(r.get("cos_neg")):
            mg = r["cos_pos"] - r["cos_neg"]
        if jepa and collapse_step is None and finite(mg) and r.get("step", 0) > max(warm, 20) and mg < kill_margin:
            collapse_step = r.get("step")
    last = log[-1] if log else {}
    name = os.path.basename(d)
    return {
        "id": f"{source}/{exp}/runs/{name}", "source": source, "exp": exp, "name": name, "path": d,
        "status": "killed" if killed else "done", "arm": args.get("arm"),
        "model": (args.get("model") or "").replace("\\", "/").split("/")[-1], "dataset": dataset_of(args), **meta,
        "method": method_of(args),
        "stage": "zeroshot" if args.get("arm") == "zeroshot" else "pilot" if "pilot_train" in (args.get("train_file") or "") else "full",
        **{k: args.get(k) for k in ("lr", "lam", "k", "seed", "ema_m", "lam_vic", "lam_cov", "lam_equi", "layer", "pool",
                                     "view_format", "sched")},
        "jepa_loss_kind": args.get("jepa_loss"),
        "steps": last.get("step", 0), "total_steps": total, "elapsed_s": last.get("elapsed_s") or (final or {}).get("seconds"),
        "lm_loss": last.get("lm_loss"), "buf_margin": last.get("buf_margin"), "eff_rank_u": last.get("eff_rank_u"),
        "killed": killed, "collapse_step": collapse_step, "val_acc": accuracy(val), "test_acc": accuracy(test),
        "diag": {k: diag.get(k) for k in ("margin", "margin_c", "retrieval100", "retrieval100_c", "eff_rank_u",
                                         "eff_rank_a", "uniformity", "alignment", "noise_share_max")} if diag else None,
    }


# ----------------------------------------------------------------------------- RQ1 / RQ3 / RQ4: paired comparisons
def correctness(d, split):
    ev = jload(os.path.join(d, f"{split}_eval.json")) or {}
    if not isinstance(ev.get("examples"), list):
        return None
    out = {}
    for i, x in enumerate(ev["examples"]):
        v = x.get("strict", x.get("correct"))
        if v is not None:
            out[x.get("idx", i)] = bool(v)
    return out


def two_level(A, Bm, rng, B):
    """Two-level bootstrap: draw each arm's seeds with replacement, then the test examples (one shared draw for
    both arms). A, Bm: (seeds x examples) 0/1 arrays in the same example order. Returns the sorted bootstrap means."""
    k, n = A.shape
    out, left = [], B
    while left > 0:
        m = min(500, left)
        sa, sb = rng.integers(0, k, size=(m, k)), rng.integers(0, Bm.shape[0], size=(m, Bm.shape[0]))
        diff = Bm[sb].mean(axis=1) - A[sa].mean(axis=1)
        idx = rng.integers(0, n, size=(m, n))
        out.append(np.take_along_axis(diff, idx, axis=1).mean(axis=1))
        left -= m
    return np.sort(np.concatenate(out))


def paired_analysis(runs, B=2000):
    """Every non-SFT configuration against the best SFT configuration (mean accuracy over seeds) of the same source,
    experiment, model, dataset and stage, on the seeds both have."""
    groups = {}
    for r in runs:
        if r.get("test_acc") is None and r.get("val_acc") is None:
            continue
        g = (r["source"], r["exp"], r["model"], r["dataset"], r["stage"])
        cfg = r["method"] + ("" if r["method"] == "SFT" else f" λ{r.get('lam')}") + f" lr{r.get('lr')}"
        groups.setdefault(g, {}).setdefault(cfg, []).append(r)
    out = []
    for g, cfgs in sorted(groups.items()):
        sft = {c: v for c, v in cfgs.items() if v[0]["method"] == "SFT"}
        if not sft:
            continue
        accm = lambda v: sum((x["test_acc"] if x.get("test_acc") is not None else x["val_acc"]) for x in v) / len(v)
        base_cfg = max(sft, key=lambda c: accm(sft[c]))
        base = {x.get("seed"): x for x in sft[base_cfg]}
        for cfg, rs in cfgs.items():
            if rs[0]["method"] == "SFT":
                continue
            pairs = [(r, base[r.get("seed")]) for r in rs if r.get("seed") in base]
            if not pairs:
                continue
            split = "test" if all(r.get("test_acc") is not None and b.get("test_acc") is not None for r, b in pairs) else "val"
            pairs = [(r, b) for r, b in pairs if r.get(f"{split}_acc") is not None and b.get(f"{split}_acc") is not None]
            if not pairs:
                continue
            corr = [(correctness(r["path"], split), correctness(b["path"], split)) for r, b in pairs]
            per_run, wins, losses = [], 0, 0
            rng = np.random.default_rng(1235)
            if all(ca and cb for ca, cb in corr):
                common = sorted(set.intersection(*[set(ca) & set(cb) for ca, cb in corr]))
                M = np.array([[ca[i] for i in common] for ca, _ in corr], dtype=np.float64)
                S = np.array([[cb[i] for i in common] for _, cb in corr], dtype=np.float64)
                for j, (r, b) in enumerate(pairs):
                    wins += int(((M[j] == 1) & (S[j] == 0)).sum())
                    losses += int(((M[j] == 0) & (S[j] == 1)).sum())
                    per_run.append({"id": r["id"], "base": b["id"], "seed": r.get("seed"), "delta": float(M[j].mean() - S[j].mean())})
                boots, n, level = two_level(S, M, rng, B), len(common), "seeds + examples"
            else:
                for r, b in pairs:
                    per_run.append({"id": r["id"], "base": b["id"], "seed": r.get("seed"), "delta": r[f"{split}_acc"] - b[f"{split}_acc"]})
                dl = np.array([x["delta"] for x in per_run])
                boots, n, level = np.sort(dl[rng.integers(0, len(dl), size=(B, len(dl)))].mean(axis=1)), None, "seeds only"
            r0 = rs[0]
            out.append({"source": g[0], "exp": g[1], "model": g[2], "dataset": g[3], "stage": g[4], "split": split,
                        "family": r0.get("family"), "arch": r0.get("arch"), "tier": r0.get("tier"), "size_b": r0.get("size_b"),
                        "method": r0["method"], "arm": r0["arm"], "cfg": cfg, "baseline": base_cfg, "lam": r0.get("lam"),
                        "lr": r0.get("lr"), "n_seeds": len(pairs), "n_examples": n, "level": level,
                        "delta": float(np.mean([x["delta"] for x in per_run])),
                        "lo": float(boots[int(0.025 * len(boots))]), "hi": float(boots[int(0.975 * len(boots)) - 1]),
                        "p_le0": float((boots <= 0).mean()), "seeds_up": sum(1 for x in per_run if x["delta"] > 0),
                        "wins": wins, "losses": losses, "runs": per_run})
    return out


# ----------------------------------------------------------------------------- RQ2 / RQ3: training curves and probe
def log_points(path, n=90):
    """[step, margin, cos_pos, cos_neg, eff_rank_u, lm_loss] on log-spaced steps. margin = buffer margin (matching
    minus non-matching cosine over a 256-row bank) when logged, else the in-batch cos_pos - cos_neg."""
    rows = [r for r in read_log(path) if r.get("cos_pos") is not None or r.get("buf_margin") is not None]
    pts, last = [], -1.0
    for i, r in enumerate(rows):
        st = r.get("step") or 0
        if math.log10(max(st, 1)) - last < 2.2 / n and i != len(rows) - 1:
            continue
        last = math.log10(max(st, 1))
        m = r.get("buf_margin")
        if m is None and r.get("cos_pos") is not None and r.get("cos_neg") is not None:
            m = r["cos_pos"] - r["cos_neg"]
        pts.append([st] + [v if finite(v) else None for v in (m, r.get("cos_pos"), r.get("cos_neg"), r.get("eff_rank_u"), r.get("lm_loss"))])
    return pts


def curves(runs):
    out = []
    for r in runs:
        if r.get("arm") in (None, "sft", "zeroshot") or r["exp"] == "panel":
            continue
        pts = log_points(os.path.join(r["path"], "train_log.jsonl"))
        if pts:
            out.append({k: r.get(k) for k in ("id", "source", "exp", "name", "dataset", "stage", "method", "arm", "model",
                                               "family", "seed", "lam", "lr", "k", "collapse_step", "status", "lam_vic",
                                               "ema_m", "jepa_loss_kind")} | {"pts": pts})
    return out


PROBE_RE = re.compile(r"(.+?)_(paper|as_user)_L(\d+)_(last|mean)\.json$")


def probe(exp_root):
    out = []
    files = glob.glob(os.path.join(exp_root, "probe", "base", "*.json")) or glob.glob(os.path.join(exp_root, "*", "base_probe", "*.json"))
    for f in sorted(files):
        m, j = PROBE_RE.search(os.path.basename(f)), jload(f)
        if m and j:
            out.append({"dataset": m.group(1), "view": m.group(2), "layer": int(m.group(3)), "pool": m.group(4),
                        **{k: j.get(k) for k in ("cos_pos", "cos_neg", "margin", "cos_pos_c", "cos_neg_c", "margin_c",
                                                 "retrieval100", "retrieval100_c", "eff_rank_u", "eff_rank_a")}})
    return out


# ----------------------------------------------------------------------------- RQ5 / RQ6: diversity and agreement
DIV_KEYS = ("distinct_answers", "answer_entropy", "distinct_1", "distinct_2", "self_sim_2", "compression", "acc_sample",
            "pass_at_n", "mean_len_words")


def norm_answer(text, ds):
    if ds == "gsm8k":
        import eval_gsm8k
        return eval_gsm8k.final_number(text)
    return str(text).strip()


def boot_mean_diff(x, y, n=1000, seed=1):
    d = np.asarray(y, float) - np.asarray(x, float)
    if not len(d):
        return None
    bs = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    return {"delta": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "n": int(len(d))}


def diversity(ex):
    evals, per = [], {}
    for f in sorted(glob.glob(os.path.join(ex, "diversity", "runs", "*", "diversity.json"))):
        d = jload(f)
        if not d:
            continue
        a = d.get("args", {})
        if model_meta(a.get("model")) is None:
            continue
        name = os.path.basename(os.path.dirname(f))
        source = (jload(os.path.join(os.path.dirname(f), "args.json")) or {}).get("source") or "base"
        sa = jload(os.path.join(ex, source.split("/", 1)[0], "runs", source.split("/", 1)[1], "args.json")) if "/" in source else None
        evals.append({"name": name, "model": a.get("model"), "dataset": a.get("dataset"), "source": source,
                      "arm": "base" if source == "base" else arm_of(sa), "exp": source.split("/")[0] if "/" in source else "base",
                      "seed": (sa or {}).get("seed"), "lr": (sa or {}).get("lr"), **{k: d["summary"].get(k) for k in DIV_KEYS}})
        per[name] = {k: [it[k] for it in d.get("items", [])] for k in ("answer_entropy", "compression", "pass_at_n", "acc_sample")}
    contrasts, by = [], {}
    for e in evals:
        if e["arm"] in ("sft", "static", "vicema", "vic") and e["seed"] is not None:
            by.setdefault((e["exp"], e["model"], e["dataset"]), {}).setdefault(e["arm"], {}).setdefault(e["seed"], []).append(e)
    for (exp, model, ds), arms in sorted(by.items()):
        if "sft" not in arms:
            continue
        for arm in ("static", "vicema", "vic"):
            seeds = sorted(set(arms["sft"]) & set(arms.get(arm, {})))
            if not seeds:
                continue
            row = {"exp": exp, "model": model, "dataset": ds, "arm": arm, "seeds": seeds}
            for k in ("answer_entropy", "compression"):
                x, y = [], []
                for sd in seeds:
                    b, j = per[arms["sft"][sd][0]["name"]][k], per[arms[arm][sd][0]["name"]][k]
                    m = min(len(b), len(j))
                    x += b[:m]
                    y += j[:m]
                row[k] = boot_mean_diff(x, y)
            xb = [per[arms["sft"][sd][0]["name"]] for sd in seeds]
            xj = [per[arms[arm][sd][0]["name"]] for sd in seeds]
            row["explore_sft"] = float(np.mean([np.mean(p["pass_at_n"]) - np.mean(p["acc_sample"]) for p in xb]))
            row["explore_arm"] = float(np.mean([np.mean(p["pass_at_n"]) - np.mean(p["acc_sample"]) for p in xj]))
            contrasts.append(row)
    return {"evals": evals, "contrasts": contrasts, "agreement": agreement(ex)}


def agreement(ex):
    """Cross-model agreement of greedy test predictions (seed 82), per dataset and condition."""
    keys = {k: r["hf_id"] for k, r in MODELS.items()}

    def preds(path, ds):
        d = jload(path)
        if not d or not d.get("examples"):
            return None
        return [(norm_answer(x.get("pred"), ds), norm_answer(x.get("gold"), ds)) for x in d["examples"]]

    def stats(P):
        m, n = len(P), min(len(p) for p in P)
        ag, se, dr = [], [], []
        for i in range(n):
            ans, g, c = [P[j][i][0] for j in range(m)], P[0][i][1], {}
            for x in ans:
                c[x] = c.get(x, 0) + 1
            ag.append(sum(v * (v - 1) / 2 for v in c.values()) / (m * (m - 1) / 2))
            dr.append(len(c) / m)
            wrong = [x for x in ans if x != g]
            if len(wrong) >= 2:
                cw = {}
                for x in wrong:
                    cw[x] = cw.get(x, 0) + 1
                se.append(sum(v * (v - 1) / 2 for v in cw.values()) / (len(wrong) * (len(wrong) - 1) / 2))
            else:
                se.append(np.nan)
        return np.array(ag), np.array(se), np.array(dr)

    def contrast(row, b, f):
        for name, i in (("agreement", 0), ("shared_error", 1), ("distinct", 2)):
            ok = ~np.isnan(b[i]) & ~np.isnan(f[i])
            row[name + "_base"] = float(np.nanmean(b[i]))
            row[name + "_ft"] = float(np.nanmean(f[i]))
            row[name + "_delta"] = boot_mean_diff(b[i][ok], f[i][ok])

    out = []
    for ds in DATASETS:
        base = {k: p for k in keys if (p := preds(os.path.join(ex, "panel", "runs", f"{k}_zeroshot_{ds}", "test_eval.json"), ds))}
        fts = {arm: {k: p for k in keys if (p := preds(os.path.join(ex, "models", "runs", f"{k}_{ds}_{arm}_s82", "test_eval.json"), ds))}
               for arm in ("sft", "static", "vicema")}
        for arm in ("sft", "static", "vicema"):
            common = sorted(set(base) & set(fts[arm]))
            row = {"dataset": ds, "condition": arm, "n_models": len(common), "models": common}
            if len(common) >= 3:
                contrast(row, stats([base[k] for k in common]), stats([fts[arm][k] for k in common]))
            out.append(row)
        for arm in ("static", "vicema"):
            common = sorted(set(fts["sft"]) & set(fts[arm]))
            row = {"dataset": ds, "condition": f"{arm}_vs_sft", "n_models": len(common), "models": common}
            if len(common) >= 3:
                contrast(row, stats([fts["sft"][k] for k in common]), stats([fts[arm][k] for k in common]))
            out.append(row)
        if len(base) >= 3:
            ks = sorted(base)
            b = stats([base[k] for k in ks])
            out.append({"dataset": ds, "condition": "base", "n_models": len(ks), "models": ks, "agreement_base": float(np.nanmean(b[0])),
                        "shared_error_base": float(np.nanmean(b[1])), "distinct_base": float(np.nanmean(b[2]))})
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default=os.path.join(ROOT, "experiments"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--exclude", default=None, help="regex: experiment folders to leave out")
    ap.add_argument("--exclude-ema", default=None, help="regex: experiment folders whose EMA runs are left out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [s for s in (run_summary(*r) for r in find_runs(a.experiments, a.exclude, a.exclude_ema)) if s]
    print(f"{len(runs)} finished runs")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stats
    keys = {k: r["hf_id"] for k, r in MODELS.items()}
    res = {"runs": runs, "paired": paired_analysis(runs), "curves": curves(runs), "probe": probe(a.experiments),
           "diversity": diversity(a.experiments),
           "agreement_stats": {"errcorr": stats.errcorr(a.experiments, norm_answer, keys),
                               "seed_baseline": stats.seed_baseline(a.experiments, norm_answer, keys)}}
    for k, v in res.items():
        if k == "runs":  # local paths are not part of the results
            v = [{x: y for x, y in r.items() if x != "path"} for r in v]
        with open(os.path.join(a.out, f"{k}.json"), "w") as f:
            json.dump(v, f, separators=(",", ":"))
        print(f"results/{k}.json: {len(v) if isinstance(v, list) else sum(len(x) for x in v.values())} records")


if __name__ == "__main__":
    main()
