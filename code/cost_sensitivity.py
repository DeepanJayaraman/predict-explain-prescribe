"""
Cost-structure sensitivity for Paper A (Decision Support Systems version).

The unit-cost function c(q,k) = C0 + C1*q + gamma_k is a STATED MODELLING
ASSUMPTION, not a calibrated quantity: unlike every attribute of the data
generating process, it rests on no published distribution. Section 5.5
therefore reports how the frontier responds to the quality-cost slope C1
across a threefold range.

That check previously ran at a single seed, which contradicted the claim
in Section 4.3 that no single-seed value is reported anywhere. This script
runs it across the same 20 generator seeds as the main sweep.

C1 is a module-level constant in simulation_code, so it is set inside the
worker before each call. Workers are separate processes under loky, and
the value is set on every call, so no state leaks between runs.

Usage:  python cost_sensitivity.py
Writes: cost_sensitivity_results.csv, cost_sensitivity_summary.csv
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

import simulation_code as sc

C1_GRID = [300.0, 600.0, 900.0]     # threefold range about the assumed 600
N_FIXED = 5000
SEEDS = list(range(42, 62))          # same 20 seeds as the main sweep
N_JOBS = 8
CONF = 0.95


def run_at(c1, n, seed):
    sc.C1 = c1
    return sc.run_pipeline(N=n, seed=seed, n_rep=30, verbose=False, figures=False)


def ci_half(x, conf=CONF):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan
    return stats.t.ppf(0.5 + conf / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)


def main():
    jobs = [(c, s) for c in C1_GRID for s in SEEDS]
    print(f"Running {len(jobs)} pipelines at N={N_FIXED:,} "
          f"({len(C1_GRID)} cost slopes x {len(SEEDS)} seeds) on {N_JOBS} workers ...",
          flush=True)

    rows = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(run_at)(c, N_FIXED, s) for c, s in jobs
    )
    res = pd.DataFrame(rows)
    res.to_csv("cost_sensitivity_results.csv", index=False)

    cols = ["front", "front_gated", "n_flagged", "gated_pct", "auc",
            "search_share", "vs_heur_pp", "vs_heur_profit_pct",
            "sel_price", "sel_time", "sel_quality", "sel_p_hat"]
    g = res.groupby("C1")
    summary = pd.DataFrame(index=g.size().index)
    summary["n_runs"] = g.size()
    for c in cols:
        summary[f"{c}_mean"] = g[c].mean()
        summary[f"{c}_ci"] = g[c].apply(ci_half)
    summary.round(4).to_csv("cost_sensitivity_summary.csv")

    print(f"\n===== COST-STRUCTURE SENSITIVITY at N={N_FIXED:,}: "
          f"mean [{CONF:.0%} CI] over {len(SEEDS)} seeds =====")
    for c in C1_GRID:
        print(f"\n  quality-cost slope C1 = {c:.0f}")
        for lbl, col, fmt in [("Frontier size (ungated)", "front", "{:.1f}"),
                              ("Frontier size (gated)", "front_gated", "{:.1f}"),
                              ("Vars gated (of 5)", "n_flagged", "{:.2f}"),
                              ("Gated space (%)", "gated_pct", "{:.1f}"),
                              ("Selected price (USD)", "sel_price", "{:.0f}"),
                              ("Selected duration (mo.)", "sel_time", "{:.2f}"),
                              ("Selected quality", "sel_quality", "{:.3f}"),
                              ("Selected acceptance", "sel_p_hat", "{:.3f}"),
                              ("vs heuristic (pp)", "vs_heur_pp", "{:.1f}")]:
            m = summary.loc[c, f"{col}_mean"]; h = summary.loc[c, f"{col}_ci"]
            print(f"    {lbl:<26} {fmt.format(m):>8}  "
                  f"[{fmt.format(m-h)}, {fmt.format(m+h)}]")

    print("\nSaved: cost_sensitivity_results.csv, cost_sensitivity_summary.csv")


if __name__ == "__main__":
    main()
