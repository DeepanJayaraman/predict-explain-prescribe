"""
Sample-size sweep for Paper A (Decision Support Systems version).

Runs the full pipeline across N and records how attribution resolution,
the DP2 gate, and the DP1 search share respond. The contrast between
small and large N is a reported finding, not a tuning exercise: it
establishes a boundary condition on when attribute-based decision
support is usable at all.

REPLICATION: 20 independent generator seeds per sample size (was 3).
Three seeds could not separate signal from generator noise -- the DP1
search share went negative at N=2,500 on three seeds, which read as a
finding and was almost certainly sampling variation. Every reported
quantity now carries a 95% confidence interval on the mean, computed
from the t distribution on 19 degrees of freedom.

Runs are independent, so the sweep is parallelised across (N, seed)
pairs. run_pipeline is called exactly as before and every estimator
keeps its own seed, so parallelism does not alter any result.

Usage:  python n_sweep.py
Writes: n_sweep_results.csv   (one row per run)
        n_sweep_summary.csv   (mean, sd, 95% CI per N)
        fig_n_sweep.png
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from joblib import Parallel, delayed
from scipy import stats

from simulation_code import run_pipeline

N_GRID = [500, 1000, 2500, 5000, 10000]
SEEDS = list(range(42, 62))      # 20 independent generator seeds
N_JOBS = 8
CONF = 0.95

# quantities carried through to the manuscript
REPORTED = ["auc", "acc", "base_acc", "n_flagged", "gated_pct", "front",
            "front_gated", "gate_cost_profit_pct", "search_share",
            "std_margin", "dp3_distinct", "vs_heur_pp", "vs_heur_profit_pct",
            "quality_resolved", "quality_rank"]


def ci_half(x, conf=CONF):
    """Half-width of the t-based confidence interval on the mean."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan
    return stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)


def main():
    jobs = [(n, s) for n in N_GRID for s in SEEDS]
    print(f"Running {len(jobs)} pipelines "
          f"({len(N_GRID)} sample sizes x {len(SEEDS)} seeds) on {N_JOBS} workers ...",
          flush=True)

    rows = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(run_pipeline)(N=n, seed=s, n_rep=30, verbose=False, figures=False)
        for n, s in jobs
    )

    res = pd.DataFrame(rows)
    res.to_csv("n_sweep_results.csv", index=False)

    # ---- summary: mean, sd, 95% CI -----------------------------------
    g = res.groupby("N")
    summary = pd.DataFrame(index=g.size().index)
    summary["n_runs"] = g.size()
    for c in REPORTED:
        if c not in res.columns:
            continue
        summary[f"{c}_mean"] = g[c].mean()
        summary[f"{c}_sd"] = g[c].std(ddof=1)
        summary[f"{c}_ci"] = g[c].apply(ci_half)
    summary.round(4).to_csv("n_sweep_summary.csv")

    # ---- printed table ------------------------------------------------
    pd.set_option("display.width", 220)
    print(f"\n=========== SAMPLE-SIZE SWEEP: mean [{CONF:.0%} CI] "
          f"over {len(SEEDS)} seeds ===========")
    hdr = f"{'N':>7}  " + "  ".join(f"{c:>26}" for c in
                                    ["ROC-AUC", "Vars gated (of 5)",
                                     "Gated space %", "Gate cost (profit) %",
                                     "DP1 search share %"])
    print(hdr)
    for n in N_GRID:
        def cell(col, scale=1.0, fmt="{:.3f}"):
            m = summary.loc[n, f"{col}_mean"] * scale
            h = summary.loc[n, f"{col}_ci"] * scale
            return f"{fmt.format(m)} [{fmt.format(m-h)}, {fmt.format(m+h)}]"
        print(f"{n:>7,}  "
              f"{cell('auc'):>26}  "
              f"{cell('n_flagged', 1, '{:.2f}'):>26}  "
              f"{cell('gated_pct', 1, '{:.1f}'):>26}  "
              f"{cell('gate_cost_profit_pct', 1, '{:.1f}'):>26}  "
              f"{cell('search_share', 100, '{:.1f}'):>26}")

    print("\n--- headline contrasts ---")
    lo, hi = min(N_GRID), max(N_GRID)
    for lbl, col, scale, fmt in [
            ("ROC-AUC", "auc", 1, "{:.3f}"),
            ("Decision vars gated (of 5)", "n_flagged", 1, "{:.2f}"),
            ("Quality attribution resolved", "quality_resolved", 100, "{:.0f}%"),
            ("Quality importance rank (of 5)", "quality_rank", 1, "{:.2f}"),
            ("Gated space admissible", "gated_pct", 1, "{:.1f}%"),
            ("Gated frontier size", "front_gated", 1, "{:.1f}"),
            ("Cost of gating (profit)", "gate_cost_profit_pct", 1, "{:+.1f}%"),
            ("DP1 search share", "search_share", 100, "{:.1f}%"),
            ("Margin over random (SD)", "std_margin", 1, "{:.2f}"),
            ("DP3 distinct configs (of 4)", "dp3_distinct", 1, "{:.2f}")]:
        a = summary.loc[lo, f"{col}_mean"] * scale
        ah = summary.loc[lo, f"{col}_ci"] * scale
        b = summary.loc[hi, f"{col}_mean"] * scale
        bh = summary.loc[hi, f"{col}_ci"] * scale
        print(f"  {lbl:<32} N={lo:>6,}: {fmt.format(a):>8} +/-{ah:5.2f}"
              f"   ->   N={hi:>6,}: {fmt.format(b):>8} +/-{bh:5.2f}")

    # ---- figure: what resolves with sample size ----------------------
    def band(ax, col, scale, color, marker="o-", label=None):
        m = summary[f"{col}_mean"] * scale
        h = summary[f"{col}_ci"] * scale
        ax.plot(summary.index, m, marker, color=color, label=label)
        ax.fill_between(summary.index, m - h, m + h, color=color, alpha=0.18, lw=0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

    ax = axes[0]
    band(ax, "n_flagged", 1, "crimson")
    ax.set_xscale("log"); ax.set_ylim(-0.2, 5.2)
    ax.set_xlabel("Training sample size $N$")
    ax.set_ylabel("Decision variables gated (of 5)")
    ax.set_title("(a) Attribution resolution")
    ax.grid(alpha=0.3)

    ax = axes[1]
    band(ax, "search_share", 100, "#2e7d32")
    ax.axhline(20, ls="--", lw=1, color="grey")
    ax.axhline(0, ls="-", lw=0.8, color="black")
    ax.set_xscale("log")
    ax.set_xlabel("Training sample size $N$")
    ax.set_ylabel("Share of advantage from search (%)")
    ax.set_title("(b) DP1: value of structured search")
    ax.grid(alpha=0.3)

    ax = axes[2]
    band(ax, "front_gated", 1, "#4878a8", "o-", "gated frontier")
    band(ax, "dp3_distinct", 1, "#8e44ad", "s--", "distinct configs (of 4)")
    ax.set_xscale("log")
    ax.set_xlabel("Training sample size $N$")
    ax.set_ylabel("Count")
    ax.set_title("(c) DP3: expressiveness of the frontier")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout(); plt.savefig("fig_n_sweep.png", dpi=150); plt.close()
    print("\nShaded bands are 95% CIs on the mean.")
    print("Saved: n_sweep_results.csv, n_sweep_summary.csv, fig_n_sweep.png")


if __name__ == "__main__":
    main()
