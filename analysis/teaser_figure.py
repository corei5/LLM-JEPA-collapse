"""Figure 1: representation collapse inside the model, unchanged outputs.

(a) SFT, raw cosine between 8 test questions (rows) and their answers (columns).
(b) Published LLM-JEPA recipe, raw cosine: every entry is about 1.00 (collapse).
(c) Same run, centred cosine (mean embedding of each view removed): the matching diagonal is still there.
(d) Outputs: normalised answer entropy of 8 samples, published recipe vs SFT, one point per model x dataset x seed.

    python analysis/teaser_figure.py                                  # from results/teaser.json + results/diversity.json
    python analysis/teaser_figure.py --emb_sft RUN_SFT/emb/test_fp32.npz --emb_static RUN_STATIC/emb/test_fp32.npz

With --emb_* the panels (a)-(c) are recomputed from the fp32 test embeddings of two runs (scripts/run_task.sh writes
them for every full run; the paper uses Qwen2-1.5B-Instruct, Synth, seed 82) and results/teaser.json is rewritten.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import figures as PF  # noqa: E402  (shared house style)

N_SHOW, SEED = 8, 0


def cos_matrix(u, a):
    un = u / np.linalg.norm(u, axis=1, keepdims=True)
    an = a / np.linalg.norm(a, axis=1, keepdims=True)
    return un @ an.T


def pair_stats(u, a):
    """mean cosine of matching (diagonal) and non-matching pairs over all test items"""
    m = cos_matrix(u, a)
    n = len(m)
    return float(np.trace(m) / n), float((m.sum() - np.trace(m)) / (n * (n - 1)))


def from_embeddings(sft_path, static_path):
    load = lambda p: tuple(np.load(p)[k].astype(np.float64) for k in ("u", "a"))
    su, sa = load(sft_path)
    pu, pa = load(static_path)
    idx = np.sort(np.random.default_rng(SEED).choice(len(su), N_SHOW, replace=False))
    pu_c, pa_c = pu - pu.mean(0), pa - pa.mean(0)
    return {"n_items": len(su), "rows": idx.tolist(),
            "stats": {"a": pair_stats(su, sa), "b": pair_stats(pu, pa), "c": pair_stats(pu_c, pa_c)},
            "matrices": {"a": cos_matrix(su[idx], sa[idx]).tolist(), "b": cos_matrix(pu[idx], pa[idx]).tolist(),
                         "c": cos_matrix(pu_c[idx], pa_c[idx]).tolist()}}


def entropy_pairs(div):
    """(SFT, published recipe) answer entropy per model, dataset and seed"""
    ev = {}
    for e in div["evals"]:
        if e.get("arm") in ("sft", "static") and e.get("answer_entropy") is not None:
            ev.setdefault((e["model"], e["dataset"], e.get("seed")), {})[e["arm"]] = e["answer_entropy"]
    return np.array([(v["sft"], v["static"]) for v in ev.values() if "sft" in v and "static" in v])


def draw(T, pairs, out):
    PF.use_style()
    S = {k: tuple(v) for k, v in T["stats"].items()}
    M = {k: np.array(v) for k, v in T["matrices"].items()}
    fig = plt.figure(figsize=(PF.COL, 2.62))
    gs = fig.add_gridspec(2, 2, left=0.075, right=0.9, top=0.915, bottom=0.085, wspace=0.34, hspace=0.5)
    titles = {"a": "SFT", "b": "Published LLM-JEPA", "c": "Published LLM-JEPA"}
    kind = {"a": "raw", "b": "raw", "c": "centred"}
    pos = {"a": (0, 0), "b": (0, 1), "c": (1, 0)}
    axes, im_raw = {}, None
    for k in ("a", "b", "c"):
        ax = fig.add_subplot(gs[pos[k]])
        axes[k] = ax
        vmax = 1.0 if k != "c" else 0.5
        im = ax.imshow(M[k], cmap=PF.DIV, vmin=-vmax, vmax=vmax, interpolation="nearest")
        if k == "b":
            im_raw = im
        for i in range(len(M[k])):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, lw=0.55, ec=PF.INK))
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.4)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("answers", fontsize=6.2, labelpad=1.5)
        ax.set_ylabel("questions", fontsize=6.2, labelpad=1.5)
        p, q = S[k]
        q = abs(q) if abs(q) < 0.005 else q
        ax.set_title(f"$\\mathbf{{({k})}}$ " + titles[k], fontsize=7, pad=8.5, loc="left", x=-0.08)
        ax.text(-0.08, 1.025, f"{kind[k]} cos.: match {p:.2f} · other {q:.2f}".replace("-", "−"), transform=ax.transAxes,
                ha="left", va="bottom", fontsize=5.9, color=PF.INK2)
        if k == "b":
            ax.text(0.5, 0.5, "every cosine\n≈ 1.00", transform=ax.transAxes, ha="center", va="center", fontsize=6.6,
                    color="white", fontweight="bold", linespacing=1.0)
        if k == "c":
            cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04, ticks=[-vmax, 0, vmax])
            cb.ax.set_yticklabels(["−0.5", "0", "0.5"])
            cb.ax.tick_params(labelsize=5.6, length=1.4, width=0.4, pad=1)
            cb.outline.set_visible(False)
    bb = axes["b"].get_position()  # one colour bar for the two raw panels
    cax = fig.add_axes([bb.x1 + 0.015, bb.y0, 0.018, bb.height])
    cb = fig.colorbar(im_raw, cax=cax, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels(["−1", "0", "1"])
    cb.ax.tick_params(labelsize=5.6, length=1.4, width=0.4, pad=1)
    cb.outline.set_visible(False)

    ax = fig.add_subplot(gs[1, 1])
    if len(pairs):
        ax.plot([0, 1], [0, 1], color=PF.INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
        ax.scatter(pairs[:, 0], pairs[:, 1], s=4, color=PF.PUB, alpha=0.75, lw=0, zorder=2)
        d = pairs[:, 1] - pairs[:, 0]
        bs = np.random.default_rng(1).choice(d, (2000, len(d))).mean(1)
        ql, qh = np.percentile(bs, [2.5, 97.5])
        txt = f"{len(pairs)} runs\nΔ = {100 * d.mean():+.2f}\n[{100 * ql:+.2f}, {100 * qh:+.2f}]".replace("-", "−")
        ax.text(0.04, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=5.9, color=PF.INK2, linespacing=1.15)
        ax.text(0.97, 0.05, "$y = x$", transform=ax.transAxes, ha="right", fontsize=5.9, color=PF.INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel("SFT", fontsize=6.2, labelpad=1.5)
    ax.set_ylabel("published LLM-JEPA", fontsize=6.2, labelpad=1.5)
    ax.set_aspect("equal")
    ax.set_title("$\\mathbf{(d)}$ Outputs unchanged", fontsize=7, pad=8.5, loc="left", x=-0.3)
    ax.text(-0.3, 1.025, "answer entropy (8 samples), Δ ×100", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=5.9, color=PF.INK2)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".pdf", bbox_inches=None)
    fig.savefig(out + ".png", dpi=400, bbox_inches=None)
    plt.close(fig)
    print("wrote", out + ".{pdf,png}", "| runs in (d):", len(pairs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--emb_sft", default="", help="test_fp32.npz of an SFT run")
    ap.add_argument("--emb_static", default="", help="test_fp32.npz of a published-recipe run (same model, data, seed)")
    a = ap.parse_args()
    path = os.path.join(a.results, "teaser.json")
    if a.emb_sft and a.emb_static:
        T = from_embeddings(a.emb_sft, a.emb_static)
        with open(path, "w") as f:
            json.dump(T, f, indent=1)
        print("wrote", path)
    else:
        T = json.load(open(path))
    pairs = entropy_pairs(json.load(open(os.path.join(a.results, "diversity.json"))))
    draw(T, pairs, os.path.join(a.out, "fig_teaser"))


if __name__ == "__main__":
    main()
