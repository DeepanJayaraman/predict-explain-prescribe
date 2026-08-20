"""
Figure 1 — artifact architecture for Paper A (Decision Support Systems).

History. The original fig1_framework_h.png showed prediction, explanation
and optimisation as three PARALLEL components fed by a data layer, which
contradicted the paper's central claim. That was replaced by a sequential
layout with a gate. This revision keeps the sequence and fixes three
things the sequential draft got wrong:

  1. The output text collided with the feedback line, which ran straight
     through "build, launch, observe".
  2. The gate was a decoration. It asked "attribution resolved?" without
     saying what the test is, so a reader could not tell what the
     architecture actually does differently. The DP2 criterion is now
     stated on the figure: unresolved means the importance interval
     covers zero WHILE partial dependence still moves predicted
     acceptance by at least 0.05. Both conditions are necessary and the
     second is the one readers miss.
  3. The figure showed only the gated path. The paper reports BOTH
     frontiers and the cost of gating, and §5.2 turns on that cost being
     visible, so the figure now says so.

Grayscale-safe: the gate path is distinguished by dashing as well as
colour.

Usage: python make_fig1_framework.py  ->  fig1_framework.png/.pdf
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

INK = "#1a1a1a"
FILL = "#eef2f6"
FILL2 = "#dde5ee"
ACCENT = "#b03030"
GREY = "#6b6b6b"
RULE = "#b9c2cb"

fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(0, 100)
ax.set_ylim(0, 48)
ax.axis("off")

BY, BH = 22.0, 15.0
MID = BY + BH / 2.0          # 29.5, the main flow axis


def box(x, w, title, body, fill=FILL, fs=8.2):
    ax.add_patch(FancyBboxPatch((x, BY), w, BH,
                                boxstyle="round,pad=0.35,rounding_size=0.8",
                                linewidth=1.1, edgecolor=INK, facecolor=fill))
    ax.text(x + w / 2, BY + BH - 2.0, title, ha="center", va="top",
            fontsize=fs + 1.0, fontweight="bold", color=INK)
    ax.text(x + w / 2, BY + BH - 5.6, body, ha="center", va="top",
            fontsize=fs, color=INK, linespacing=1.5)


def arrow(x1, y1, x2, y2, color=INK, lw=1.3, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=lw, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


# ---- stages -----------------------------------------------------------
box(1.0, 13.5, "Design decision",
    "controllable\nattributes $\\mathbf{x}_c$\n\nfeasible set $\\mathcal{X}_c$")
box(18.0, 16.0, "1. Prediction",
    "acceptance $\\hat{f}_s$\nrevenue $\\hat{f}_r$\nsatisfaction $\\hat{f}_q$\n\n"
    "scoring functions")
box(37.5, 16.5, "2. Explanation",
    "permutation\nimportance\n\npartial\ndependence", fill=FILL2)
box(77.0, 20.0, "3. Prescription",
    "enumerate $\\mathcal{X}_c$\nfeasibility screen\nPareto filter\n\npriced frontier")

# ---- gate -------------------------------------------------------------
gx, gw, gh = 65.0, 8.5, 6.5
ax.add_patch(Polygon([(gx, MID + gh), (gx + gw, MID), (gx, MID - gh), (gx - gw, MID)],
                     closed=True, linewidth=1.4, edgecolor=ACCENT, facecolor="white"))
ax.text(gx, MID + 1.3, "attribution", ha="center", va="center", fontsize=8.2, color=INK)
ax.text(gx, MID - 1.4, "resolved?", ha="center", va="center", fontsize=8.2,
        fontweight="bold", color=INK)

# ---- main flow --------------------------------------------------------
for x1, x2 in [(14.9, 17.7), (34.4, 37.2), (54.3, 56.2), (73.8, 76.7)]:
    arrow(x1, MID, x2, MID)
ax.text(75.2, MID + 1.7, "yes", ha="center", fontsize=7.6, color=INK)

# ---- gate: the no-branch, and what the test actually is ---------------
arrow(gx, MID - gh - 0.2, gx, 19.4, color=ACCENT, ls=(0, (5, 2)))
ax.text(gx + 1.3, 21.0, "no", ha="left", fontsize=7.6, color=ACCENT)

ax.add_patch(FancyBboxPatch((50.0, 9.8), 30.0, 9.4,
                            boxstyle="round,pad=0.3,rounding_size=0.6",
                            linewidth=1.2, edgecolor=ACCENT, facecolor="white"))
ax.text(65.0, 17.4, "unresolved: importance interval covers zero",
        ha="center", va="center", fontsize=7.5, color=ACCENT)
ax.text(65.0, 15.5, "while partial dependence moves $\\hat{p}$ by $\\geq 0.05$",
        ha="center", va="center", fontsize=7.5, color=ACCENT)
ax.plot([53.5, 76.5], [14.0, 14.0], lw=0.7, color=ACCENT, alpha=0.5)
ax.text(65.0, 12.6, "constrain the attribute in $\\mathcal{X}_c$;",
        ha="center", va="center", fontsize=7.6, color=ACCENT)
ax.text(65.0, 10.9, "report both frontiers and the cost of gating",
        ha="center", va="center", fontsize=7.6, color=ACCENT)

arrow(80.3, 14.5, 83.5, 21.7, color=ACCENT, ls=(0, (5, 2)), rad=-0.3)

# ---- output and feedback ----------------------------------------------
arrow(90.0, BY - 0.3, 90.0, 19.8)
ax.text(90.0, 18.8, "manager applies weights;\nbuild, launch, observe",
        ha="center", va="top", fontsize=7.7, color=INK, linespacing=1.5)

FB = 4.4
ax.plot([90.0, 90.0], [14.6, FB], lw=1.0, ls=(0, (4, 3)), color=GREY, zorder=0)
ax.plot([90.0, 7.75], [FB, FB], lw=1.0, ls=(0, (4, 3)), color=GREY, zorder=0)
arrow(7.75, FB, 7.75, BY - 0.5, lw=1.0, ls=(0, (4, 3)), color=GREY)
ax.text(30.0, FB + 1.2, "realised outcomes rejoin the data layer", ha="center",
        fontsize=7.4, color=GREY, style="italic")

# ---- design-principle annotations -------------------------------------
def dp(x, x0, x1, label, note):
    ax.plot([x0, x1], [39.5, 39.5], lw=0.8, color=RULE)
    ax.text(x, 45.6, label, ha="center", fontsize=8.0, fontweight="bold", color=ACCENT)
    ax.text(x, 44.2, note, ha="center", va="top", fontsize=7.1, color="#4a4a4a",
            linespacing=1.45)


dp(26.0, 18.0, 34.0, "DP1", "benchmark against a\ncompeting strategy")
dp(55.5, 37.5, 73.5, "DP2", "never read importance in isolation;\nunresolved attribution gates the search")
dp(87.0, 77.0, 97.0, "DP3", "return a frontier,\nnot a point")

plt.tight_layout()
plt.savefig("fig1_framework.png", dpi=300, bbox_inches="tight")
plt.savefig("fig1_framework.pdf", bbox_inches="tight")
plt.close()
print("Saved: fig1_framework.png, fig1_framework.pdf")
