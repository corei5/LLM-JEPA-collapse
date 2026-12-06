"""figures.py - the data figures of the paper (3-9), drawn from results/*.json.

    python analysis/figures.py                    # -> figures/*.pdf and figures/*.png
    python analysis/figures.py --results DIR --out DIR

Figure 1 is analysis/teaser_figure.py and Figure 2 (method and study design) analysis/overview_figure.py.

One house style for every figure:
  * drawn at print size (ACL column 3.03 in, text width 6.3 in) so LaTeX never rescales fonts;
  * STIX (Times-like, matches the ACL body font), 6-7.5 pt, thin 0.5 pt axes, no top/right spines;
  * colour-blind-safe Okabe-Ito colours, one fixed colour per method in every figure
    (published recipe = vermillion, JEPA-VE = blue, VICReg = green, InfoNCE = purple, SFT = grey),
    redundant marker shapes where methods overlap; diverging maps are red-grey-blue with a neutral midpoint.

"""
import argparse
import csv
import json
import math
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL, TXT = 3.03, 6.3  # ACL \columnwidth / \textwidth, inches

# ---------------------------------------------------------------- style
INK, INK2, GRID, SOFT = "#1a1a1a", "#4a4a4a", "#e6e6e6", "#f2f2f2"
PUB, VE, VIC, NCE, SFT, BASE = "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#6b6b6b", "#999999"
DS_C = {"synth": "#0072B2", "turk": "#E69F00"}
DIV = LinearSegmentedColormap.from_list("div", ["#b2182b", "#e7a081", "#f5f5f5", "#8fbcdb", "#2166ac"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fc", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
METHOD = {  # key: (label, colour, marker)
    "static": ("published recipe", PUB, "o"),
    "vicema": ("JEPA-VE (VICReg + EMA)", VE, "s"),
    "vic": ("VICReg only", VIC, "^"),
    "nce": ("InfoNCE + queue", NCE, "D"),
    "other": ("other JEPA", BASE, "v"),
}
DSL = {"synth": "Synth", "turk": "Turk", "gsm8k": "GSM8K", "hellaswag": "HellaSwag", "rotten_tomatoes": "Rotten T.",
       "nq_open": "NQ-Open", "yelp": "Yelp"}
DSS = {"synth": "Synth", "turk": "Turk", "gsm8k": "GSM8K", "hellaswag": "HSwag", "rotten_tomatoes": "RT", "nq_open": "NQ", "yelp": "Yelp"}
NARROW = {"synth": "Syn.", "turk": "Turk", "gsm8k": "GSM", "hellaswag": "HS", "rotten_tomatoes": "RT", "nq_open": "NQ", "yelp": "Yelp"}
DATASETS = ["synth", "turk", "gsm8k", "hellaswag", "rotten_tomatoes", "nq_open", "yelp"]
FAM_ORDER = ["Qwen2-", "Qwen3-", "Llama-", "OLMo-", "granite-", "SmolLM", "LFM2-"]
REPL_MODEL = "Qwen2-1.5B"
SEL_LR = {"synth": 1e-4, "turk": 3e-4}
DEAD, HEALTHY, FLOOR = 0.01, 0.05, 1e-5

STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.35, "ytick.minor.width": 0.35,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2, "axes.titlepad": 3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.4,
    "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.0, "legend.borderaxespad": 0.2, "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.015, "figure.dpi": 150,
}


def use_style():
    plt.rcParams.update(STYLE)


def panel_label(ax, s, x=-0.02, y=1.0, **kw):
    ax.text(x, y, s, transform=ax.transAxes, ha="right" if x < 0.5 else "left", va="bottom", fontsize=8, fontweight="bold", color=INK, **kw)


def save(fig, path_noext):
    fig.savefig(path_noext + ".pdf")
    fig.savefig(path_noext + ".png", dpi=400)
    plt.close(fig)


# ---------------------------------------------------------------- helpers
def mkey(method, arm):
    m = method or ""
    if "InfoNCE" in m or "nce" in m.lower():
        return "nce"
    if "EMA" in m:
        return "vicema"
    if "VICReg" in m or "vic" in m.lower():
        return "vic"
    return "static" if arm == "static" or "static" in m.lower() else "other"


def short_model(m):
    return str(m).split("/")[-1].replace("-Instruct", "").replace("-instruct", "")


def model_key(m):
    s = str(m).split("/")[-1]
    fam = next((i for i, f in enumerate(FAM_ORDER) if s.startswith(f)), len(FAM_ORDER))
    sz = re.findall(r"(\d+(?:\.\d+)?)([MBmb])(?![a-z])", s)
    size = (float(sz[-1][0]) / (1000 if sz[-1][1] in "Mm" else 1)) if sz else 0
    return fam, size


def mlabel(m):
    s = short_model(m)
    return s + ("$^{\\dagger}$" if s == REPL_MODEL else "")


def sfmt(v):
    r = round(v, 1)
    return "0.0" if r == 0 else f"{r:+.1f}".replace("-", "−")


# ---------------------------------------------------------------- effect matrix (Fig. 3, Fig. 6)
def _pool(items):
    """random-effects pool (DerSimonian-Laird, stats.pooled) of {delta, lo, hi} dicts"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import stats
    return stats.pooled(items)


def effect_matrix(path, cells, groups, datasets, scale, vmax, lo_lab, hi_lab, cbar_label, width, name_w=0.86, row_h=0.135, fs=6.0, heads=None,
                  cb_w=0.42, pooled_row=True, unstable_w=None):
    """Model x (arm, dataset) heatmap of paired JEPA - SFT differences. cells: {(model, arm, dataset): (d, lo, hi)}.
    Number = d * scale. Significant cells (95% interval excludes 0): bold number + dark frame; others: grey number.
    Dagger = unstable cell (interval wider than unstable_w, default 10 x vmax), left out of the pooled row.
    Cross = no comparison (the JEPA runs were stopped by the collapse guard). Last row: random-effects pool per column."""
    models = sorted({k[0] for k in cells}, key=model_key)
    cols = [(g, d) for g, _ in groups for d in datasets if any((m, g, d) in cells for m in models)]
    if not models or not cols:
        return False
    uw = unstable_w if unstable_w is not None else 10 * vmax
    nr, nc = len(models), len(cols)
    gap, fgap, pad = 0.08, 0.035, 0.005
    ngaps = sum(1 for j in range(1, nc) if cols[j][0] != cols[j - 1][0])
    cw = (width - name_w - cb_w - gap * ngaps) / nc
    head = 0.33
    fams = [model_key(m)[0] for m in models]
    ys, y = [], head
    for i in range(nr):
        if i and fams[i] != fams[i - 1]:
            y += fgap
        ys.append(y)
        y += row_h
    pool_h = 1.75 * row_h
    y_pool = y + 0.06
    H = (y_pool + pool_h + 0.02) if pooled_row else (y + 0.03)
    xs, x = [], name_w
    for j in range(nc):
        if j and cols[j][0] != cols[j - 1][0]:
            x += gap
        xs.append(x)
        x += cw
    fig = plt.figure(figsize=(width, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(H, 0)
    ax.axis("off")
    norm = plt.Normalize(-vmax, vmax)
    for i, m in enumerate(models):
        ax.text(name_w - 0.05, ys[i] + row_h / 2, mlabel(m), ha="right", va="center", fontsize=fs + 0.3, color=INK)
        for j, (g, d) in enumerate(cols):
            c = cells.get((m, g, d))
            x0, yy = xs[j], ys[i]
            if not c:
                ax.add_patch(Rectangle((x0 + pad, yy + pad), cw - 2 * pad, row_h - 2 * pad, facecolor="#f7f7f7", edgecolor="#c4c4c4", lw=0.0, hatch="//////"))
                continue
            dlt, lo, hi = c
            sig = lo > 0 or hi < 0
            ax.add_patch(Rectangle((x0 + pad, yy + pad), cw - 2 * pad, row_h - 2 * pad, color=DIV(norm(max(-vmax, min(vmax, dlt)))), lw=0))
            if sig:
                ax.add_patch(Rectangle((x0 + 0.011, yy + 0.011), cw - 0.022, row_h - 0.022, fill=False, ec=INK, lw=0.65))
            dark = abs(dlt) > 0.62 * vmax
            col = "white" if dark else (INK if sig else "#5c5c5c")
            ax.text(x0 + cw / 2, yy + row_h / 2 + 0.003, sfmt(dlt * scale) + ("$^{\\ddagger}$" if (hi - lo) > uw else ""), ha="center",
                    va="center", fontsize=fs, color=col, fontweight="bold" if sig else "normal")
    # column heads and group heads
    gl = dict(groups)
    for j, (g, d) in enumerate(cols):
        ax.text(xs[j] + cw / 2, head - 0.035, (heads or DSS).get(d, d), ha="center", va="bottom", fontsize=fs + 0.3, color=INK2)
    start = 0
    for j in range(1, nc + 1):
        if j == nc or cols[j][0] != cols[j - 1][0]:
            xa, xb = xs[start] + 0.01, xs[j - 1] + cw - 0.01
            ax.plot([xa, xb], [head - 0.17, head - 0.17], color=INK2, lw=0.5)
            ax.text((xa + xb) / 2, head - 0.185, gl[cols[j - 1][0]], ha="center", va="bottom", fontsize=fs + 1.0, color=INK, fontweight="bold")
            start = j
    # pooled row: random-effects mean and 95% interval over the stable cells of each column
    if pooled_row:
        ax.plot([name_w * 0.15, xs[-1] + cw], [y_pool - 0.03, y_pool - 0.03], color=INK2, lw=0.5)
        ax.text(name_w - 0.05, y_pool + pool_h / 2, "pooled (RE)", ha="right", va="center", fontsize=fs + 0.3, color=INK, fontstyle="italic")
        for j, (g, d) in enumerate(cols):
            it = [{"delta": c[0], "lo": c[1], "hi": c[2]} for m in models for c in [cells.get((m, g, d))] if c and (c[2] - c[1]) <= uw]
            pr = _pool(it)
            if not pr:
                continue
            sig = pr["lo"] > 0 or pr["hi"] < 0
            x0 = xs[j]
            ax.add_patch(Rectangle((x0 + pad, y_pool + pad), cw - 2 * pad, pool_h - 2 * pad, color=DIV(norm(max(-vmax, min(vmax, pr["mean"])))), lw=0))
            if sig:
                ax.add_patch(Rectangle((x0 + 0.011, y_pool + 0.011), cw - 0.022, pool_h - 0.022, fill=False, ec=INK, lw=0.65))
            ax.text(x0 + cw / 2, y_pool + pool_h * 0.36, sfmt(pr["mean"] * scale), ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if sig else "normal")
            hw = (pr["hi"] - pr["mean"]) * scale  # random-effects interval is symmetric: mean +- 1.96 se
            ax.text(x0 + cw / 2, y_pool + pool_h * 0.74, f"±{abs(round(hw, 1)):.1f}", ha="center", va="center", fontsize=fs - 1.2, color=INK2)
    # vertical colour bar + legend glyphs on the right
    xr = xs[-1] + cw + 0.17
    span = ys[-1] + row_h - head
    cax = fig.add_axes([xr / width, (H - (head + span * 0.74)) / H, 0.06 / width, span * 0.56 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIV), cax=cax)
    cb.set_ticks([-vmax, 0, vmax], labels=[sfmt(-vmax * scale), "0", sfmt(vmax * scale)])
    cb.ax.tick_params(labelsize=fs - 0.3, length=1.5, width=0.4, pad=1)
    cb.outline.set_visible(False)
    cax.text(0.5, 1.03, hi_lab, transform=cax.transAxes, ha="center", va="bottom", fontsize=fs - 0.3, color=INK2, linespacing=0.95)
    cax.text(0.5, -0.03, lo_lab, transform=cax.transAxes, ha="center", va="top", fontsize=fs - 0.3, color=INK2, linespacing=0.95)
    cax.set_ylabel(cbar_label, fontsize=fs, color=INK2, labelpad=2)
    cax.yaxis.set_label_position("right")
    lx, s = xr - 0.12, 0.075
    ly = (y_pool + 0.01) if pooled_row else (ys[-1] + row_h - 2.6 * s)
    ax.add_patch(Rectangle((lx, ly), s * 1.4, s, fill=False, ec=INK, lw=0.65))
    ax.text(lx + s * 1.6, ly + s / 2, "CI excl. 0", va="center", fontsize=fs - 1.0, color=INK2)
    ax.add_patch(Rectangle((lx, ly + 1.6 * s), s * 1.4, s, facecolor="#f7f7f7", edgecolor="#c4c4c4", lw=0.0, hatch="//////"))
    ax.text(lx + s * 1.6, ly + 2.1 * s, "guard stop", va="center", fontsize=fs - 1.0, color=INK2)
    save(fig, path)
    return True


def panel_effect_cells(P):
    Pt = [p for p in P if p["split"] == "test" and p["exp"] != "smoke"]
    cells = {}
    for p in sorted(Pt, key=lambda p: (p["exp"], p["dataset"], p["model"], -p["delta"])):
        g = mkey(p["method"], p["arm"])
        if g not in ("static", "vicema"):
            continue
        if p["exp"] == "models" or (p["exp"] == "phase2" and short_model(p["model"]) == REPL_MODEL
                                    and abs((p.get("lr") or 0) - SEL_LR.get(p["dataset"], -1)) < 1e-9) \
                or (p["exp"] == "datasets" and short_model(p["model"]) == REPL_MODEL):
            cells[(p["model"], g, p["dataset"])] = (p["delta"], p["lo"], p["hi"])
    return cells


def entropy_cells(H):
    cells = {}
    C = sorted([c for c in H.get("contrasts", []) if c.get("answer_entropy")], key=lambda c: c["answer_entropy"]["delta"])
    for c in C:
        if c["arm"] not in ("static", "vicema"):
            continue
        if c["exp"] == "models" or (short_model(c["model"]) == REPL_MODEL and c["exp"] in ("phase2", "datasets")):
            e = c["answer_entropy"]
            cells.setdefault((c["model"].split("/")[-1], c["arm"], c["dataset"]), (e["delta"], e["lo"], e["hi"]))
    return cells


# ---------------------------------------------------------------- margin trajectories (Fig. 4)
def _traj(pts, grid):
    p = [(s, max(FLOOR, m)) for s, m in ((max(1, q[0]), q[1]) for q in pts if q[1] is not None)]
    if len(p) < 2:
        return None
    p.sort()
    s = np.log10([a for a, _ in p])
    v = np.log10([b for _, b in p])
    g = np.log10(grid)
    out = np.interp(g, s, v)
    out[(g < s[0] - 1e-9) | (g > s[-1] + 1e-9)] = np.nan
    return out


def margin_figure(path, R):
    groups = {"static": [], "vicema": []}
    for s in R["series"]:
        k = mkey(s["method"], s["arm"])
        if k == "static" or (k == "vicema" and "[" not in s["method"] and "equi" not in s["method"] and "InfoNCE" not in s["method"]):
            groups[k].append(s)
    grid = np.unique(np.round(np.logspace(0, math.log10(2000), 60)))
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    ax.axhspan(FLOOR, DEAD, color=SOFT, lw=0, zorder=0)
    ax.axhline(HEALTHY, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvline(1000, color=INK2, lw=0.45, ls=(0, (1, 1.6)), zorder=1)
    ax.text(1000 * 0.9, 2e-3, "collapse guard", fontsize=5.6, color=INK2, ha="right", va="center", rotation=90)
    ax.text(1.15, HEALTHY * 1.18, "healthy (> 0.05)", fontsize=6, color=INK2, va="bottom")
    ax.text(1.15, 1.25e-5, "collapsed (< 0.01)", fontsize=6, color=INK2, va="bottom")
    for k in ("static", "vicema"):
        T = [t for t in (_traj(s["pts"], grid) for s in groups[k]) if t is not None]
        if not T:
            continue
        T = np.array(T)
        c = METHOD[k][1]
        ok = np.sum(~np.isnan(T), 0) >= 10
        with np.errstate(all="ignore"):
            q10, q25, q50, q75, q90 = (np.nanpercentile(T, q, axis=0) for q in (10, 25, 50, 75, 90))
        g = grid[ok]
        ax.fill_between(g, 10 ** q25[ok], 10 ** q75[ok], color=c, alpha=0.17, lw=0, zorder=3)
        for q in (q25, q75):
            ax.plot(g, 10 ** q[ok], color=c, lw=0.35, alpha=0.6, zorder=3)
        ax.plot(g, 10 ** q50[ok], color=c, lw=1.5, zorder=4, solid_capstyle="round")
        at = int(np.argmin(np.abs(grid - (110 if k == "static" else 420))))
        lab = ("published recipe" if k == "static" else "JEPA-VE") + f" ($n$ = {len(T)})"
        ax.annotate(lab, (grid[at], 10 ** (q75[at] if k == "vicema" else q25[at])), xytext=(0, 2 if k == "vicema" else -3),
                    textcoords="offset points", ha="center" if k == "vicema" else "right", va="bottom" if k == "vicema" else "top", fontsize=6.5, color=c, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 2000)
    ax.set_ylim(FLOOR, 1)
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], ["$\\leq$10$^{-5}$", "10$^{-4}$", "10$^{-3}$", "10$^{-2}$", "10$^{-1}$", "1"])
    ax.set_xlabel("training step")
    ax.set_ylabel("margin  $\\bar c_{+} - \\bar c_{-}$")
    save(fig, path)
    return {k: len(v) for k, v in groups.items()}


# ---------------------------------------------------------------- gate map (Fig. 5)
def gate_figure(path, R):
    J = [(s, s["pts"][-1]) for s in R["series"] if s["pts"] and s["pts"][-1][1] is not None and s["pts"][-1][4] is not None]
    if not J:
        return False
    fig = plt.figure(figsize=(COL, 2.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.16], height_ratios=[0.2, 1], wspace=0.04, hspace=0.05,
                          left=0.13, right=0.99, bottom=0.14, top=0.9)
    ax = fig.add_subplot(gs[1, 0])
    axt = fig.add_subplot(gs[0, 0], sharex=ax)
    axr = fig.add_subplot(gs[1, 1], sharey=ax)
    ymax = max(160, *[l[4] for _, l in J]) * 1.06
    ax.add_patch(Rectangle((HEALTHY, 100), 1 - HEALTHY, ymax - 100, color="#e8f1f8", lw=0, zorder=0))
    ax.axvline(HEALTHY, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axhline(100, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvspan(FLOOR * 0.6, FLOOR * 1.6, color=SOFT, lw=0, zorder=0)
    ax.text(0.93, ymax * 0.975, "alive gate", ha="right", va="top", fontsize=6.3, color=VE, fontstyle="italic")
    rng = np.random.default_rng(1)
    handles = []
    lbins = np.linspace(math.log10(FLOOR * 0.6), 0, 34)
    rbins = np.linspace(0, ymax, 26)
    for k in ["static", "vic", "vicema", "nce", "other"]:
        xs = [(max(FLOOR, l[1]), l[4]) for s, l in J if mkey(s["method"], s["arm"]) == k]
        if not xs:
            continue
        x, y = np.array(xs).T
        x = np.where(x <= FLOOR, FLOOR * 10 ** rng.uniform(-0.12, 0.12, len(x)), x)
        lab, c, mk = METHOD[k]
        ax.scatter(x, y, s=4.5 if k != "nce" else 11, marker=mk, color=c, alpha=0.5 if len(x) > 100 else 0.85, edgecolor="none", zorder=3, rasterized=True)
        handles.append(Line2D([], [], ls="", marker=mk, ms=3.4, color=c, label=f"{lab.replace(' (VICReg + EMA)', '')} ({len(x)})"))
        if k in ("static", "vicema"):  # marginal distributions for the two main arms
            hx, _ = np.histogram(np.log10(x), bins=lbins)
            axt.stairs(hx / hx.max(), 10 ** lbins, color=c, fill=True, alpha=0.25, lw=0)
            axt.stairs(hx / hx.max(), 10 ** lbins, color=c, lw=0.6)
            hy, _ = np.histogram(y, bins=rbins)
            axr.stairs(hy / hy.max(), rbins, orientation="horizontal", color=c, fill=True, alpha=0.25, lw=0)
            axr.stairs(hy / hy.max(), rbins, orientation="horizontal", color=c, lw=0.6)
    for a_ in (axt, axr):
        a_.axis("off")
    axt.set_ylim(0, 1.05)
    axr.set_xlim(0, 1.05)
    ax.set_xscale("log")
    ax.set_xlim(FLOOR * 0.6, 1)
    ax.set_ylim(0, ymax)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], ["$\\leq$10$^{-5}$", "10$^{-4}$", "10$^{-3}$", "10$^{-2}$", "10$^{-1}$", "1"])
    ax.set_xlabel("final margin  $\\bar c_{+} - \\bar c_{-}$")
    ax.set_ylabel("effective rank (questions)")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, handletextpad=0.05, columnspacing=0.7, fontsize=6)
    save(fig, path)
    return True


# ---------------------------------------------------------------- appendix: zero-shot heatmap
def zeroshot_figure(path, runs):
    """Dot plot of the base models' zero-shot accuracy on the datasets where any model scores; datasets where every
    model scores below 0.5% are listed in the axis label instead of drawn as rows of zeros."""
    acc = {r["name"]: r.get("test_acc") for r in runs if r.get("exp") == "panel"}
    models = [{"hf": r["hf_id"], "key": r["key"]} for r in csv.DictReader(open(os.path.join(ROOT, "configs", "models.tsv")), delimiter="\t")]
    models.sort(key=lambda m: model_key(m["hf"]))
    M = np.full((len(models), len(DATASETS)), np.nan)
    for i, m in enumerate(models):
        for j, d in enumerate(DATASETS):
            v = acc.get(f"{m['key']}_zeroshot_{d}")
            if v is not None:
                M[i, j] = 100 * v
    if np.all(np.isnan(M)):
        return False
    show = [j for j in range(len(DATASETS)) if np.nanmax(M[:, j]) >= 0.5]
    flat = [DSL[DATASETS[j]] for j in range(len(DATASETS)) if j not in show and not np.all(np.isnan(M[:, j]))]
    styles = {"gsm8k": (VE, "o"), "hellaswag": ("#E69F00", "s"), "nq_open": (VIC, "D"), "synth": (PUB, "^"), "turk": (NCE, "v"),
              "rotten_tomatoes": (BASE, "P"), "yelp": (INK2, "X")}
    nr = len(models)
    fig, ax = plt.subplots(figsize=(COL, 0.4 + 0.112 * nr))
    yy = np.arange(nr)
    fams = [model_key(m["hf"])[0] for m in models]
    for i in range(nr):
        ax.axhline(i, color=GRID, lw=0.4, zorder=0)
        if i and fams[i] != fams[i - 1]:
            ax.axhline(i - 0.5, color=INK2, lw=0.3, ls=(0, (1, 1.5)), zorder=0)
    off = np.linspace(-0.18, 0.18, len(show)) if len(show) > 1 else [0]
    for o, j in zip(off, show):
        d = DATASETS[j]
        c, mk = styles.get(d, (INK2, "o"))
        ax.scatter(M[:, j], yy + o, s=9, marker=mk, color=c, edgecolor="white", linewidth=0.3, zorder=3, label=DSL[d])
    ax.set_yticks(yy, [mlabel(m["hf"]) for m in models], fontsize=6.1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(nr - 0.5, -0.5)
    ax.set_xlim(-2, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("zero-shot accuracy (%), strict exact match" + ("\n" + ", ".join(flat) + ": below 0.5% for every model" if flat else ""), linespacing=1.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(show), handletextpad=0.1, columnspacing=1.0, fontsize=6.2)
    save(fig, path)
    return True


# ---------------------------------------------------------------- appendix: base-model layer probes
def layer_probe_figure(path, R, key="retrieval100"):
    pv_all = R.get("probe") or []
    if not pv_all:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.55), sharey=True, gridspec_kw={"wspace": 0.08})
    ymax = max(0.05, *[p.get(key) or 0 for p in pv_all]) * 100 * 1.12
    for ax, view, ttl in zip(axes, ["paper", "as_user"], ["published prompt format", "user-turn prompt format"]):
        pv = [p for p in pv_all if p["view"] == view]
        L = 0
        for d in ("synth", "turk"):
            for pl, ls in (("last", "-"), ("mean", (0, (2.2, 1.4)))):
                q = sorted([p for p in pv if p["dataset"] == d and p["pool"] == pl], key=lambda p: p["layer"])
                if not q:
                    continue
                L = max(L, q[-1]["layer"])
                ax.plot([p["layer"] for p in q], [100 * p[key] for p in q], ls=ls, color=DS_C[d], lw=1.0, marker="o", ms=1.6, mew=0)
            pub = [p for p in pv if p["dataset"] == d and p["pool"] == "last"]
            if pub and view == "paper":
                p = max(pub, key=lambda p: p["layer"])
                ax.plot(p["layer"] + 0.9, 100 * p[key], marker="*", ms=5.5, color=DS_C[d], mec=INK, mew=0.4, zorder=5, clip_on=False)
        ax.axhline(1, color="#9a9a9a", lw=0.6, ls=(0, (0.8, 1.2)), zorder=1)
        ax.set_title(ttl, fontsize=6.8, color=INK)
        ax.set_xlabel("layer")
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.8, L + 1.8)
    axes[0].set_ylabel("retrieval@100 (%)")
    h = [Line2D([], [], color=DS_C["synth"], lw=1.2, label="Synth"), Line2D([], [], color=DS_C["turk"], lw=1.2, label="Turk"),
         Line2D([], [], color=INK2, lw=1.0, label="last token"), Line2D([], [], color=INK2, lw=1.0, ls=(0, (2.2, 1.4)), label="mean pooling"),
         Line2D([], [], color="#9a9a9a", lw=0.8, ls=(0, (0.8, 1.2)), label="chance (1%)"),
         Line2D([], [], ls="", marker="*", ms=6, color="white", mec=INK, mew=0.5, label="published read-out")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, handlelength=1.6, columnspacing=1.0, fontsize=6)
    save(fig, path)
    return True


def base_cosine_figure(path, R):
    pr = sorted([p for p in R.get("probe", []) if p["dataset"] == "synth" and p["view"] == "paper" and p["pool"] == "last"], key=lambda p: p["layer"])
    if not pr:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.5), gridspec_kw={"wspace": 0.42})
    L = pr[-1]["layer"]
    for ax, (kp, kn, t), lab in zip(axes, [("cos_pos", "cos_neg", "raw cosine (as published)"), ("cos_pos_c", "cos_neg_c", "centred cosine")], "ab"):
        x = [p["layer"] for p in pr]
        ax.plot(x, [p[kn] for p in pr], color=BASE, lw=1.0, marker="o", ms=1.8, mew=0, zorder=3)
        ax.plot(x, [p[kp] for p in pr], color=VE, lw=1.0, marker="o", ms=1.8, mew=0, ls=(0, (2.2, 1.0)) if kp == "cos_pos" else "-", zorder=4)
        ax.axvline(L, color=INK2, lw=0.4, ls=(0, (1, 1.5)), zorder=1)
        ax.set_title(t, fontsize=6.8, color=INK)
        ax.set_xlabel("layer")
        panel_label(ax, f"({lab})", x=-0.2, y=1.0)
    axes[0].set_ylabel("mean cosine")
    axes[1].text(0.04, 0.80, "matching", transform=axes[1].transAxes, fontsize=6.3, color=VE)
    axes[1].text(0.97, 0.10, "non-matching", transform=axes[1].transAxes, ha="right", fontsize=6.3, color=BASE)
    axes[0].text(0.04, 0.95, "matching (dashed)\n= non-matching (grey)", transform=axes[0].transAxes, ha="left", va="top", fontsize=5.9,
                 color=INK2, linespacing=1.05)
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.22 * (hi - lo))
    save(fig, path)
    return True


# ---------------------------------------------------------------- driver
def draw_all(figdir, runs, curves, probe, paired, diversity):
    use_style()
    os.makedirs(figdir, exist_ok=True)
    f = lambda n: os.path.join(figdir, n)
    R = {"series": curves, "probe": probe}
    P = [p for p in paired if p["exp"] != "smoke"]
    done = []
    if effect_matrix(f("fig_panel_effects"), panel_effect_cells(P), [("static", "Published recipe"), ("vicema", "JEPA-VE")], DATASETS,
                     100, 0.02, "SFT\nbetter", "JEPA\nbetter", "accuracy, JEPA $-$ SFT (points)", TXT, name_w=0.9, row_h=0.118, fs=6.0):
        done.append("fig_panel_effects")
    if effect_matrix(f("fig_rq5_entropy_effects"), entropy_cells(diversity), [("static", "Published"), ("vicema", "JEPA-VE")],
                     ["synth", "turk", "gsm8k", "hellaswag"], 100, 0.04, "less\ndiverse", "more\ndiverse",
                     "answer entropy, JEPA $-$ SFT ($\\times$100)", COL, name_w=0.74, row_h=0.13, fs=5.9, heads=NARROW, cb_w=0.36):
        done.append("fig_rq5_entropy_effects")
    if curves:
        margin_figure(f("fig_rq2_margin_static"), R)
        done.append("fig_rq2_margin_static")
    if gate_figure(f("fig_rq3_gate_map"), R):
        done.append("fig_rq3_gate_map")
    if zeroshot_figure(f("fig_rq4_zeroshot_heatmap"), runs):
        done.append("fig_rq4_zeroshot_heatmap")
    if layer_probe_figure(f("fig_rq3_layer_probe_raw"), R):
        done.append("fig_rq3_layer_probe_raw")
    if base_cosine_figure(f("fig_rq2_base_probe_cosine"), R):
        done.append("fig_rq2_base_probe_cosine")
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    J = lambda n: json.load(open(os.path.join(a.results, n + ".json")))
    for name in draw_all(a.out, J("runs"), J("curves"), J("probe"), J("paired"), J("diversity")):
        print("wrote", os.path.join(a.out, name + ".{pdf,png}"))


if __name__ == "__main__":
    main()
