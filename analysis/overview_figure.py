"""Figure 2: overview of the method and the study design.

    python analysis/overview_figure.py            # -> figures/fig_overview.{pdf,png}

Drawn at print size (ACL text width 6.3 in), so the font sizes below are the sizes on the page. Panels: (a) the
published LLM-JEPA recipe, (b) why its loss is minimised by collapse and how collapse is measured, (c) the repaired
objective, (d) the study design (RQ1-RQ6). Schematic only: no result files are read.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
W, H = 6.3, 3.6
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 6.6, "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42})

Q = "#0072B2"      # question / online view (Okabe-Ito blue, as JEPA-VE elsewhere)
QL = "#E1EEF7"
A = "#C77C00"      # answer / target view (Okabe-Ito orange, darkened for text)
AL = "#FCF0D9"
LOSS = "#B5304A"
LOSSL = "#F8E1E6"
EMA = "#009E73"
EMAL = "#DDF2EA"
G = "#5F6670"      # neutral text / lines
GL = "#F1F2F4"
INK = "#1F2328"
PAN = "#FAFAFB"


def box(ax, x, y, w, h, text="", fc=GL, ec=G, lw=0.7, fs=6.2, color=INK, r=0.05, ha="center", weight="normal", ls="-", z=2, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.05
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, zorder=z + 1, weight=weight, linespacing=1.25, **kw)
    return p


def arrow(ax, p0, p1, color=G, lw=0.8, ls="-", style="-|>", ms=5, rad=0.0, z=3):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def panel(ax, x, y, w, h, label, title):
    box(ax, x, y, w, h, fc=PAN, ec="#C9CDD3", lw=0.6, r=0.06, z=0)
    ax.text(x + 0.07, y + h - 0.1, label, fontsize=7.2, weight="bold", color=INK, va="center", zorder=5)
    ax.text(x + 0.25, y + h - 0.1, title, fontsize=6.9, weight="bold", color=INK, va="center", zorder=5)


fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

TOP_Y, TOP_H = 1.47, 2.08
PW = [2.18, 1.93, 2.02]
PX = [0.04]
for w in PW[:-1]:
    PX.append(PX[-1] + w + 0.05)

# ------------------------------------------------------------------ (a) published recipe
x0, y0 = PX[0], TOP_Y
panel(ax, x0, y0, PW[0], TOP_H, "(a)", "LLM-JEPA fine-tuning (published)")
# views
bx, bw, bh = x0 + 0.08, 0.8, 0.36
yq, ya = y0 + 1.18, y0 + 0.42
box(ax, bx, yq, bw, bh, "user view $x$\n“lines with ‘dog’”\n+ [PRED]$^k$", fc=QL, ec=Q, fs=5.6)
box(ax, bx, ya, bw, bh, "assistant view $y$\n.*dog.*", fc=AL, ec=A, fs=5.6)
# shared LLM
lx, lw_ = x0 + 0.99, 0.46
box(ax, lx, ya - 0.02, lw_, yq + bh - ya + 0.04, "", fc="white", ec=G, lw=0.8)
ax.text(lx + lw_ / 2, (ya + yq + bh) / 2 + 0.11, "LLM", ha="center", va="center", fontsize=6.6, weight="bold", color=INK, zorder=4)
ax.text(lx + lw_ / 2, (ya + yq + bh) / 2 - 0.05, "$f_\\theta$ + LoRA", ha="center", va="center", fontsize=5.6, color=INK, zorder=4)
ax.text(lx + lw_ / 2, (ya + yq + bh) / 2 - 0.21, "shared\nweights", ha="center", va="center", fontsize=5.0, color=G, zorder=4, style="italic")
arrow(ax, (bx + bw, yq + bh / 2), (lx, yq + bh / 2), color=Q)
arrow(ax, (bx + bw, ya + bh / 2), (lx, ya + bh / 2), color=A)
# embeddings
ex = lx + lw_ + 0.18
for yy, c, t in ((yq + bh / 2, Q, "$u$"), (ya + bh / 2, A, "$a$")):
    arrow(ax, (lx + lw_, yy), (ex - 0.07, yy), color=c)
    ax.add_patch(Circle((ex, yy), 0.07, fc="white", ec=c, lw=0.9, zorder=4))
    ax.text(ex, yy, t, ha="center", va="center", fontsize=6.3, color=c, zorder=5)
ax.text(ex + 0.1, yq + bh / 2 + 0.11, "read-out\nembedding", ha="center", va="bottom", fontsize=4.6, color=G)
# cosine loss
cy = (yq + ya + bh) / 2
cx = ex + 0.25
arrow(ax, (ex + 0.06, yq + bh / 2 - 0.05), (cx - 0.02, cy + 0.09), color=Q, rad=-0.2)
arrow(ax, (ex + 0.06, ya + bh / 2 + 0.05), (cx - 0.02, cy - 0.09), color=A, rad=0.2)
box(ax, cx - 0.04, cy - 0.12, 0.31, 0.24, "1 − cos", fc=LOSSL, ec=LOSS, fs=5.4, color=LOSS, r=0.04)
# LM loss bar
box(ax, x0 + 0.08, y0 + 0.08, PW[0] - 0.16, 0.25,
    "$\\mathcal{L} = \\mathcal{L}_{\\mathrm{LM}}(y\\,|\\,x) + \\lambda\\,(1-\\cos(u,a))$", fc="white", ec=LOSS, fs=6.4, color=INK)
ax.text(x0 + PW[0] / 2, y0 + TOP_H - 0.3, "same network embeds both views; gradient flows through both", ha="center", fontsize=4.9, color=G, style="italic")

# ------------------------------------------------------------------ (b) collapse
x0 = PX[1]
panel(ax, x0, y0, PW[1], TOP_H, "(b)", "Its optimum is collapse")
rng = np.random.default_rng(3)
cols = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]


def disk(cx, cy, r, title, sub, healthy):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec="#C9CDD3", lw=0.6, zorder=2))
    for i, c in enumerate(cols):
        ang = (2 * np.pi * i / len(cols) + 0.4) if healthy else (0.9 + 0.075 * (i - 2))
        for k, (mk, off) in enumerate((("o", -0.06), ("s", 0.06))):
            a2 = ang + (off if healthy else off * 0.12)
            rr = r * (0.78 if healthy else 0.8)
            ax.plot([cx], [cy], alpha=0)
            ax.annotate("", xy=(cx + rr * np.cos(a2), cy + rr * np.sin(a2)), xytext=(cx, cy),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=0.6, mutation_scale=3.5, shrinkA=0, shrinkB=0), zorder=3)
    ax.text(cx, cy + r + 0.07, title, ha="center", va="bottom", fontsize=5.8, weight="bold", color=INK)
    ax.text(cx, cy - r - 0.06, sub, ha="center", va="top", fontsize=5.0, color=G, linespacing=1.2)


r = 0.31
disk(x0 + 0.5, y0 + 1.33, r, "learning", "pairs aligned,\ninputs distinct", True)
disk(x0 + 1.42, y0 + 1.33, r, "collapse", "one shared direction $c$\n+ a small pair residual", False)
ax.text(x0 + 0.96, y0 + 1.33, "both\nreach\nloss ≈ 0", ha="center", va="center", fontsize=4.9, color=LOSS, weight="bold")
ax.text(x0 + PW[1] / 2, y0 + 0.69, "arrow = embedding; colour = question–answer pair", color=G, fontsize=4.7, va="center", ha="center")
box(ax, x0 + 0.08, y0 + 0.08, PW[1] - 0.16, 0.5,
    "Diagnostic: compare with non-matching pairs\n"
    "margin $m=\\bar c_{+}-\\bar c_{-}$   (collapsed if $m<0.01$);\n"
    "centred cosine (shared mean removed) shows\nwhether pair structure survives the collapse", fc="white", ec=G, fs=5.3)

# ------------------------------------------------------------------ (c) repaired objective
x0 = PX[2]
panel(ax, x0, y0, PW[2], TOP_H, "(c)", "Repaired objective (JEPA-VE)")
bx, bw, bh = x0 + 0.08, 0.46, 0.3
yq, ya = y0 + 1.22, y0 + 0.66
box(ax, bx, yq, bw, bh, "$x$+[PRED]", fc=QL, ec=Q, fs=5.2)
box(ax, bx, ya, bw, bh, "$y$", fc=AL, ec=A, fs=5.8)
ox = bx + bw + 0.1
box(ax, ox, yq, 0.4, bh, "LLM $\\theta$", fc="white", ec=Q, fs=5.6)
box(ax, ox, ya, 0.4, bh, "LLM $\\bar\\theta$", fc=EMAL, ec=EMA, fs=5.6)
arrow(ax, (bx + bw, yq + bh / 2), (ox, yq + bh / 2), color=Q)
arrow(ax, (bx + bw, ya + bh / 2), (ox, ya + bh / 2), color=A)
arrow(ax, (ox + 0.2, yq), (ox + 0.2, ya + bh), color=EMA, ls=(0, (2, 1.5)), lw=0.7)
ax.text(ox + 0.24, (yq + ya + bh) / 2, "EMA of $\\theta$\n$\\tau$ = 0.996", fontsize=4.7, color=EMA, va="center")
px = ox + 0.4 + 0.1
box(ax, px, yq, 0.42, bh, "predictor\n$g$ (MLP)", fc="white", ec=Q, fs=5.0)
arrow(ax, (ox + 0.4, yq + bh / 2), (px, yq + bh / 2), color=Q)
lx2 = px + 0.42 + 0.08
ax.text((ox + 0.4 + lx2) / 2, ya + bh / 2 + 0.1, "stop-grad $\\bar a$", ha="center", va="center", fontsize=4.8, color=EMA)
arrow(ax, (ox + 0.4, ya + bh / 2), (lx2, ya + bh / 2), color=EMA)
box(ax, lx2, ya, x0 + PW[2] - 0.08 - lx2, yq + bh - ya, "1−cos", fc=LOSSL, ec=LOSS, fs=5.6, color=LOSS)
arrow(ax, (px + 0.42, yq + bh / 2), (lx2, yq + bh / 2), color=Q)
box(ax, x0 + 0.08, y0 + 0.3, PW[2] - 0.16, 0.28,
    "+ variance & covariance penalties on $u$\n(batch + bank of 256 embeddings)", fc=EMAL, ec=EMA, fs=5.1)
ax.text(x0 + PW[2] / 2, y0 + 0.17, "variants: JEPA-V (no EMA, no predictor) · InfoNCE-JEPA", ha="center", va="center", fontsize=4.9, color=G)
ax.text(x0 + PW[2] / 2, y0 + TOP_H - 0.3, "standard defences from vision JEPAs", ha="center", fontsize=4.9, color=G, style="italic")

# ------------------------------------------------------------------ (d) study design
x0, y0, w0, h0 = 0.04, 0.05, W - 0.08, 1.36
panel(ax, x0, y0, w0, h0, "(d)", "Pre-registered study design")
sy, sh = y0 + 0.09, 0.97
cols_x = [x0 + 0.08]
cw = [1.12, 1.18, 1.32]
for w in cw[:-1]:
    cols_x.append(cols_x[-1] + w + 0.14)


def stage(i, head, rq, lines, fc, ec):
    x = cols_x[i]
    box(ax, x, sy, cw[i], sh, "", fc=fc, ec=ec, lw=0.7)
    ax.text(x + 0.06, sy + sh - 0.11, head, fontsize=6.0, weight="bold", color=INK, va="center")
    ax.text(x + cw[i] - 0.06, sy + sh - 0.11, rq, fontsize=5.4, weight="bold", color=ec, va="center", ha="right")
    ax.text(x + 0.06, sy + sh - 0.24, lines, fontsize=5.1, color=INK, va="top", linespacing=1.32)


stage(0, "1  Replication", "RQ1–2", "Qwen2-1.5B-Instruct\nSynth, Turk (NL → regex)\nSFT vs. published recipe\n3 seeds, 2 independent runs\nλ, k, learning rate selected\non validation", QL, Q)
stage(1, "2  Repair", "RQ3", "JEPA-V, JEPA-VE, InfoNCE\ncontrols: shuffled pairs,\nJEPA on half the steps,\nSFT with 2× steps\ncollapse guard at step 1,000\nread-out layer probe", EMAL, EMA)
stage(2, "3  Panel", "RQ4", "19 instruction-tuned models\n(replication model + 18),\n6 families, 0.36B–13.7B\nTransformer · conv–attention hybrid\n7 datasets (regex, math, QA,\ncommonsense, sentiment)", AL, A)
for i in range(2):
    arrow(ax, (cols_x[i] + cw[i] + 0.01, sy + sh / 2), (cols_x[i + 1] - 0.01, sy + sh / 2), color=G, lw=1.0, ms=6)
# measurement levels
mx = cols_x[2] + cw[2] + 0.2
mw = x0 + w0 - 0.08 - mx
levels = [("level 1: inside the model", "RQ2–3", "margin · centred cosine · effective rank · retrieval@100"),
          ("level 2: one model's outputs", "RQ5", "8 samples: answer entropy, distinct-n, pass@8"),
          ("level 3: across models", "RQ6", "chance-corrected agreement · error correlation vs. seed baseline")]
lh = (sh - 0.08) / 3
arrow(ax, (cols_x[2] + cw[2] + 0.01, sy + sh / 2), (mx - 0.01, sy + sh / 2), color=G, lw=1.0, ms=6)
for j, (t, rq, s) in enumerate(levels):
    yy = sy + sh - (j + 1) * lh - j * 0.04 + 0.04
    box(ax, mx, yy, mw, lh, "", fc="white", ec=LOSS if j else G, lw=0.7)
    ax.text(mx + 0.06, yy + lh * 0.66, t, fontsize=5.6, weight="bold", color=INK, va="center")
    ax.text(mx + mw - 0.06, yy + lh * 0.66, rq, fontsize=5.4, weight="bold", color=LOSS, va="center", ha="right")
    ax.text(mx + 0.06, yy + lh * 0.27, s, fontsize=5.0, color=G, va="center")
ax.text(x0 + w0 / 2, y0 + h0 - 0.1, "", fontsize=5)
ax.text(x0 + w0 - 0.08, y0 + h0 - 0.1, "paired by seed · 95% two-level bootstrap (seeds × examples) · random-effects pooling · equivalence test (±1 point)",
        fontsize=5.0, color=G, ha="right", va="center", style="italic")

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "fig_overview.pdf"))
fig.savefig(os.path.join(OUT, "fig_overview.png"), dpi=400)
print(os.path.join(OUT, "fig_overview.pdf"))
