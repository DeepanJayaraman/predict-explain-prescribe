"""
Ground-truth evaluation of the DP2 gate -- Reviewer 1, major point 1.

THE OBJECTION. Sections 4.7 and 5.4 compare recommendations using the FITTED
MODEL's own predictions. That was a deliberate choice (SS4.7: comparing predicted
acceptance against realised success rates "would confound search quality with
estimator calibration"), but it means the paper never shows that gating improves
the outcomes the simulator actually specifies. Sections 6.2 and 6.4 nonetheless
read the gate as a validity check. The reviewer is right: that inference is not
licensed by the evidence as reported.

WHY THIS IS ANSWERABLE WITHOUT NEW DATA. The generator defines acceptance in
closed form over the decision variables (simulation_code.py, lines 87-89), and
every normalisation is a FIXED range, not a sample statistic:

    p_n = (price - 700)/1883     t_n = (dev_time - 2)/7     m_n = (mktg - 50)/199
    U   = 1.2q + 1.0u + 0.6s + 0.5m_n - 1.0p_n - 0.8t_n + delta_k
    p   = 1/(1 + exp(-3(U - 0.8)))

So the TRUE expected acceptance probability is computable at any grid point,
including configurations that were never sampled -- which is exactly the regime
the prescriptive stage searches. Expected units follow from the generator's
demand equation with the lognormal noise taken at its mean, E[LN(0,0.45)] =
exp(0.45^2/2), so expected profit is available too.

WHAT THIS SCRIPT DOES. It re-runs the published pipeline unchanged across the
same 5 sample sizes x 20 seeds, takes the gated and ungated recommendations it
already produces, and scores BOTH against the generator's expected outcomes
under one common criterion -- the same scalarised objective and weights the
artifact itself uses, recomputed from true rather than predicted quantities.
An oracle (the true-optimal feasible configuration) gives regret a scale.

The pipeline is imported, not reimplemented: run_pipeline is called exactly as
n_sweep.py calls it, and the only addition to simulation_code.py is that it now
returns the attribute vectors of the two recommendations it was already
choosing. No reported quantity depends on a second implementation.

Sentiment is exogenous and the prescriptive search fixes it at 0.0, so the
headline columns use 0.0 for commensurability. Because the generator's own
sentiment mean is -0.7 + 1.4*(6/10) = 0.14, that is reported alongside as a
robustness column -- itself a reviewer question (R1, minor point 6).

Usage:  python ground_truth_check.py
Writes: ground_truth_results.csv  (one row per run)
        ground_truth_summary.csv  (per sample size, mean + 95% CI)
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from simulation_code import (run_pipeline, unit_cost, max_feasible_quality,
                             non_dominated, P_LO, P_HI, T_LO, T_HI,
                             MKTG_UNIT, W)

N_GRID = [500, 1000, 2500, 5000, 10000]
SEEDS = list(range(42, 62))
N_JOBS = 8
CONF = 0.95

LN_MEAN = float(np.exp(0.45 ** 2 / 2))     # E[lognormal(0, 0.45)]
SENT_SEARCH = 0.0                          # what evaluate() uses
SENT_GEN_MEAN = -0.7 + 1.4 * (6 / 10)      # generator's own mean, 0.14
DELTA = {"Low": 0.15, "Medium": 0.0, "High": -0.2}


# ----------------------------------------------------------------------
# The generator's own response surface, evaluated anywhere.
# ----------------------------------------------------------------------
def true_outcomes(cx, price, dt, qual, usab, mktg, sentiment=SENT_SEARCH):
    cx = np.asarray(cx)
    price = np.asarray(price, dtype=float)
    dt = np.asarray(dt, dtype=float)
    qual = np.asarray(qual, dtype=float)
    usab = np.asarray(usab, dtype=float)
    mktg = np.asarray(mktg, dtype=float)

    p_n = (price - 700.0) / (2583.0 - 700.0)
    t_n = (dt - 2.0) / 7.0
    m_n = (mktg - 50.0) / (249.0 - 50.0)
    delta = np.array([DELTA[c] for c in cx.ravel()]).reshape(cx.shape)

    U = (1.2 * qual + 1.0 * usab + 0.6 * sentiment + 0.5 * m_n
         - 1.0 * p_n - 0.8 * t_n + delta)
    p_true = 1.0 / (1.0 + np.exp(-3.0 * (U - 0.8)))

    units = 800.0 * p_true * (1 + 0.6 * m_n) * LN_MEAN
    profit = (price - unit_cost(qual, cx)) * units - mktg * MKTG_UNIT
    return p_true, profit


# ----------------------------------------------------------------------
# The feasible grid is deterministic (both conditions are model-free), so
# the ground-truth surface and the oracle are computed once.
# ----------------------------------------------------------------------
def build_truth(sentiment=SENT_SEARCH):
    axes = [("Complexity", ["Low", "Medium", "High"]),
            ("Price", np.linspace(P_LO, P_HI, 10)),
            ("Dev_Time", np.arange(T_LO, T_HI + 1)),
            ("Quality", np.linspace(0.35, 0.95, 5)),
            ("Usability", np.linspace(0.40, 0.90, 4)),
            ("Mktg_Spend", np.linspace(50, 249, 4))]
    mesh = np.array(np.meshgrid(*[np.arange(len(v)) for _, v in axes],
                                indexing="ij")).reshape(len(axes), -1).T
    g = pd.DataFrame({nm: np.asarray(v)[mesh[:, j]]
                      for j, (nm, v) in enumerate(axes)})

    g["unit_cost"] = unit_cost(g.Quality, g.Complexity)
    keep = (g.Quality <= max_feasible_quality(g.Dev_Time)) & (g.Price > g.unit_cost)
    g = g[keep].reset_index(drop=True)

    g["p_true"], g["profit_true"] = true_outcomes(
        g.Complexity, g.Price, g.Dev_Time, g.Quality, g.Usability,
        g.Mktg_Spend, sentiment=sentiment)

    pmin, pmax = g.profit_true.min(), g.profit_true.max()
    g["Z_true"] = (W[0] * (g.Dev_Time - T_LO) / (T_HI - T_LO)
                   - W[1] * g.p_true
                   - W[2] * (g.profit_true - pmin) / (pmax - pmin))
    g["pareto_true"] = non_dominated(np.column_stack([
        (g.Dev_Time - T_LO) / (T_HI - T_LO), -g.p_true,
        -(g.profit_true - pmin) / (pmax - pmin)]))
    return g, (pmin, pmax)


def z_true(cfg, bounds, sentiment=SENT_SEARCH):
    """Score one recommendation on the common true-outcome criterion."""
    pmin, pmax = bounds
    p, prof = true_outcomes([cfg["Complexity"]], [cfg["Price"]], [cfg["Dev_Time"]],
                            [cfg["Quality"]], [cfg["Usability"]],
                            [cfg["Mktg_Spend"]], sentiment=sentiment)
    p, prof = float(p[0]), float(prof[0])
    z = (W[0] * (float(cfg["Dev_Time"]) - T_LO) / (T_HI - T_LO)
         - W[1] * p - W[2] * (prof - pmin) / (pmax - pmin))
    return p, prof, z


def one_run(N, seed, bounds, bounds_alt, oracle_z, oracle_z_alt):
    r = run_pipeline(N=N, seed=seed, n_rep=30, verbose=False,
                     figures=False, return_frames=True)
    row = {"N": N, "seed": seed,
           "auc": r["auc"], "n_flagged": r["n_flagged"],
           "gated_pct": r["gated_pct"],
           "gate_cost_profit_pct_PREDICTED": r["gate_cost_profit_pct"]}

    for tag, key in (("ung", "_art_cfg"), ("gat", "_art_g_cfg")):
        p, prof, z = z_true(r[key], bounds)
        row[f"{tag}_p_true"] = p
        row[f"{tag}_profit_true"] = prof
        row[f"{tag}_Z_true"] = z
        row[f"{tag}_regret"] = z - oracle_z
        pa, _, za = z_true(r[key], bounds_alt, sentiment=SENT_GEN_MEAN)
        row[f"{tag}_p_true_alt"] = pa
        row[f"{tag}_regret_alt"] = za - oracle_z_alt

    # predicted values, for the predicted-vs-true gap
    row["gat_p_hat"] = float(r["sel_p_hat"])
    # gating effect on TRUE outcomes (positive = gating helps)
    row["d_p_true"] = row["gat_p_true"] - row["ung_p_true"]
    row["d_profit_true"] = row["gat_profit_true"] - row["ung_profit_true"]
    row["d_Z_true"] = row["gat_Z_true"] - row["ung_Z_true"]   # negative = better
    row["gating_helps_Z"] = int(row["d_Z_true"] < 0)
    row["gating_helps_p"] = int(row["d_p_true"] > 0)
    return row


def ci(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.5 + CONF / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return (v.mean() - h, v.mean() + h)


def main():
    grid, bounds = build_truth(SENT_SEARCH)
    grid_alt, bounds_alt = build_truth(SENT_GEN_MEAN)
    oracle = grid.loc[grid.Z_true.idxmin()]
    oracle_alt = grid_alt.loc[grid_alt.Z_true.idxmin()]

    print(f"Feasible grid: {len(grid):,} configurations "
          f"(true Pareto frontier: {int(grid.pareto_true.sum())})")
    print(f"ORACLE (true-optimal under the artifact's own weights {W}):")
    print(f"  {oracle.Complexity}, price ${oracle.Price:,.0f}, "
          f"{oracle.Dev_Time:.0f} mo, quality {oracle.Quality:.2f}, "
          f"usability {oracle.Usability:.2f}, mktg {oracle.Mktg_Spend:.0f}k")
    print(f"  true p_accept {oracle.p_true:.3f} | "
          f"true profit ${oracle.profit_true/1e6:,.2f}M | Z {oracle.Z_true:.4f}")

    jobs = [(n, s) for n in N_GRID for s in SEEDS]
    print(f"\nRunning {len(jobs)} pipelines on {N_JOBS} workers ...", flush=True)
    rows = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(one_run)(n, s, bounds, bounds_alt,
                         float(oracle.Z_true), float(oracle_alt.Z_true))
        for n, s in jobs)

    res = pd.DataFrame(rows)
    res.to_csv("ground_truth_results.csv", index=False)

    print("\n" + "=" * 92)
    print("GATED vs UNGATED ON THE SIMULATOR'S EXPECTED OUTCOMES")
    print("mean [95% CI] over 20 seeds. Z: lower is better.")
    print("=" * 92)
    hdr = (f"{'N':>7} {'true p (ungated)':>22} {'true p (gated)':>22} "
           f"{'delta p (gated-ungated)':>26}")
    print(hdr)
    out = []
    for n, g in res.groupby("N"):
        lo1, hi1 = ci(g.ung_p_true); lo2, hi2 = ci(g.gat_p_true)
        lo3, hi3 = ci(g.d_p_true)
        print(f"{n:>7,} {g.ung_p_true.mean():>9.3f} [{lo1:.3f},{hi1:.3f}] "
              f"{g.gat_p_true.mean():>9.3f} [{lo2:.3f},{hi2:.3f}] "
              f"{g.d_p_true.mean():>+11.3f} [{lo3:+.3f},{hi3:+.3f}]")
        rec = {"N": n, "n_runs": len(g)}
        for c in ["ung_p_true", "gat_p_true", "d_p_true",
                  "ung_profit_true", "gat_profit_true", "d_profit_true",
                  "ung_Z_true", "gat_Z_true", "d_Z_true",
                  "ung_regret", "gat_regret",
                  "ung_p_true_alt", "gat_p_true_alt",
                  "gate_cost_profit_pct_PREDICTED", "auc", "n_flagged"]:
            lo, hi = ci(g[c])
            rec[f"{c}_mean"] = g[c].mean()
            rec[f"{c}_ci"] = f"[{lo:.4g}, {hi:.4g}]"
        rec["gating_helps_Z_pct"] = 100 * g.gating_helps_Z.mean()
        rec["gating_helps_p_pct"] = 100 * g.gating_helps_p.mean()
        out.append(rec)

    print("\n" + "=" * 92)
    print(f"{'N':>7} {'regret ungated':>20} {'regret gated':>20} "
          f"{'gating improves Z':>20}")
    print("=" * 92)
    for rec, (n, g) in zip(out, res.groupby("N")):
        lo1, hi1 = ci(g.ung_regret); lo2, hi2 = ci(g.gat_regret)
        print(f"{n:>7,} {g.ung_regret.mean():>8.4f} [{lo1:.4f},{hi1:.4f}] "
              f"{g.gat_regret.mean():>8.4f} [{lo2:.4f},{hi2:.4f}] "
              f"{rec['gating_helps_Z_pct']:>17.0f}%  ({int(g.gating_helps_Z.sum())}/20)")

    print("\n" + "=" * 92)
    print("TRUE PROFIT (USD millions) and the PREDICTED gate cost for comparison")
    print("=" * 92)
    print(f"{'N':>7} {'profit ungated':>18} {'profit gated':>18} "
          f"{'true %':>10} {'predicted %':>13}")
    for n, g in res.groupby("N"):
        true_pct = 100 * (g.gat_profit_true.mean() / g.ung_profit_true.mean() - 1)
        print(f"{n:>7,} {g.ung_profit_true.mean()/1e6:>17.2f} "
              f"{g.gat_profit_true.mean()/1e6:>17.2f} "
              f"{true_pct:>+9.1f} "
              f"{g.gate_cost_profit_pct_PREDICTED.mean():>+12.1f}")

    pd.DataFrame(out).to_csv("ground_truth_summary.csv", index=False)
    print("\nSaved: ground_truth_results.csv, ground_truth_summary.csv")


if __name__ == "__main__":
    main()
