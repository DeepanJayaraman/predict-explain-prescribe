"""
Graphical abstract for Paper A (Decision Support Systems).

Elsevier accepts a graphical abstract as a separate submission item: a single
image that lets a reader grasp the paper without reading it. Recommended size
is 1328 x 531 px minimum, landscape, legible at 200 x 500 px on a listing page.

DESIGN RATIONALE — why these two panels and nothing else.

The paper makes one architectural claim and rests it on one empirical finding.
A graphical abstract that shows the architecture alone says "we built a
pipeline", which is not a contribution. One that shows the finding alone says
"two curves diverge", which is not a decision-support claim. Together they say
the thing the paper actually says:

  LEFT   the mechanism — explanation sits BETWEEN prediction and prescription
         and can stop it, rather than annotating it afterwards.
  RIGHT  why that mechanism is needed — accuracy is essentially converged at a
         sample size where attribution is not, so a practitioner who validates
         predictions and infers that explanations are trustworthy is wrong.

The right panel is the paper's Table 3 drawn rather than tabulated. The shaded
gap at N=500 is the whole argument: 95% of terminal accuracy, 21% of
attributions resolved.

Data source: code/n_sweep_summary.csv (20 seeds per sample size).

Usage: python make_graphical_abstract.py -> fig_graphical_abstract.png/.pdf
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

INK = "#1a1a1a"
FILL = "#eef2f6"
FILL2 = "#dde5ee"
ACCENT = "#b03030"
BLUE = "#2c5f8a"

summary = pd.read_csv("n_sweep_summary.csv", index_col=0)
N = summary.index.to_numpy()
auc = summary["auc_mean"].to_numpy()
flagged = summary["n_flagged_mean"].to_numpy()

auc_pct = 100 * auc / auc[-1]              # % of terminal ROC-AUC
resolved_pct = 100 * (5 - flagged) / 5     # % of five variables resolved

fig = plt.figure(figsize=(13.3, 5.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22,
                      left=0.035, right=0.975, top=0.86, bottom=0.13)

# ===================== LEFT: the mechanism ============================
ax = fig.add_subplot(gs[0, 0])
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("The artifact: explanation gates prescription",
             fontsize=12.5, fontweight="bold", color=INK, pad=10)

BY, BH = 52, 26


def box(x, w, title, sub, fill=FILL):
    ax.add_patch(FancyBboxPatch((x, BY), w, BH,
                                boxstyle="round,pad=0.6,rounding_size=1.4",
                                lw=1.2, edgecolor=INK, facecolor=fill))
    ax.text(x + w / 2, BY + BH - 5.5, title, ha="center", va="top",
            fontsize=10.5, fontweight="bold", color=INK)
    ax.text(x + w / 2, BY + BH - 13, sub, ha="center", va="top",
            fontsize=8.6, color=INK, linespacing=1.5)


def arrow(x1, y1, x2, y2, c=INK, ls="-", rad=0.0, lw=1.5):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=15, lw=lw, color=c,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


box(0.5, 24, "1. Predict", "market acceptance,\nrevenue, satisfaction")
box(28, 25, "2. Explain", "permutation importance\n+ partial dependence", FILL2)
box(75, 24.5, "3. Prescribe", "Pareto frontier,\npriced in months,\npoints, currency")

gx, gw, gh = 63.5, 7, 11
ax.add_patch(Polygon([(gx, BY + BH / 2 + gh), (gx + gw, BY + BH / 2),
                      (gx, BY + BH / 2 - gh), (gx - gw, BY + BH / 2)],
                     closed=True, lw=1.5, edgecolor=ACCENT, facecolor="white"))
ax.text(gx, BY + BH / 2 + 1.6, "attribution", ha="center", va="center",
        fontsize=8.4, color=INK)
ax.text(gx, BY + BH / 2 - 2.0, "resolved?", ha="center", va="center",
        fontsize=8.4, fontweight="bold", color=INK)

MIDY = BY + BH / 2
arrow(25.1, MIDY, 27.4, MIDY)                 # Predict -> Explain
arrow(53.6, MIDY, 55.9, MIDY)                 # Explain -> gate
arrow(gx + gw + 0.6, MIDY, 74.4, MIDY)        # gate -> Prescribe
ax.text(72.6, MIDY + 3.8, "yes", ha="center", fontsize=8, color=INK)

arrow(gx, MIDY - gh, gx, 40, c=ACCENT, ls=(0, (4, 2)))
ax.text(gx + 1.6, 44, "no", ha="left", fontsize=8, color=ACCENT)
ax.add_patch(FancyBboxPatch((36, 26), 58, 13,
                            boxstyle="round,pad=0.5,rounding_size=1.0",
                            lw=1.2, edgecolor=ACCENT, facecolor="white"))
ax.text(65, 35.0, "constrain that variable in the search space",
        ha="center", va="center", fontsize=8.7, color=ACCENT)
ax.text(65, 30.0, "and report both frontiers with the cost of gating",
        ha="center", va="center", fontsize=8.7, color=ACCENT)

ax.text(50, 14, "Explanation runs $\\it{before}$ the recommendation, as a validity check —\n"
                "not after it, as justification.",
        ha="center", va="center", fontsize=9.4, color=INK, linespacing=1.6)

# ===================== RIGHT: why it is needed ========================
ax2 = fig.add_subplot(gs[0, 1])
ax2.set_title("Why: accuracy converges first",
              fontsize=12.5, fontweight="bold", color=INK, pad=10)

ax2.plot(N, auc_pct, "o-", color=BLUE, lw=2.2, ms=6.5,
         label="predictive accuracy\n(% of ROC-AUC at $N$=10,000)")
ax2.plot(N, resolved_pct, "s--", color=ACCENT, lw=2.2, ms=6.5,
         label="attributions resolved\n(% of five design variables)")

ax2.fill_between([N[0], N[0]], 0, 0)  # keep colour cycle stable
ax2.annotate("", xy=(N[0], auc_pct[0]), xytext=(N[0], resolved_pct[0]),
             arrowprops=dict(arrowstyle="<->", color="#666666", lw=1.4))
ax2.text(N[0] * 1.13, (auc_pct[0] + resolved_pct[0]) / 2,
         "95% accurate,\nbut only 21% of\nattributions resolved",
         fontsize=9.2, color="#333333", va="center", linespacing=1.5)

ax2.set_xscale("log")
ax2.set_xticks(N)
ax2.set_xticklabels([f"{n:,}" for n in N], fontsize=9)
ax2.set_ylim(0, 108)
ax2.set_xlabel("Training sample size $N$", fontsize=10)
ax2.set_ylabel("% of value reached at $N$ = 10,000", fontsize=10)
ax2.tick_params(labelsize=9)
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8.6, loc="lower right", framealpha=0.95)
ax2.text(0.5, -0.235,
         "A model that has effectively converged on its forecasts\n"
         "has barely begun on its attributions.",
         transform=ax2.transAxes, ha="center", va="top",
         fontsize=9.4, color=INK, linespacing=1.6)

plt.savefig("fig_graphical_abstract.png", dpi=220, bbox_inches="tight",
            facecolor="white")
plt.savefig("fig_graphical_abstract.pdf", bbox_inches="tight", facecolor="white")
plt.close()
print("Saved: fig_graphical_abstract.png, fig_graphical_abstract.pdf")
