"""
Does a correctly-directed gate help? -- follow-up to ground_truth_check.py.

WHAT WE ALREADY KNOW. Scored against the generator's expected outcomes, the
published gate (restrict each unresolved variable to its MEDIAN OR ABOVE)
improved the artifact's own decision criterion in 2 of 100 runs and roughly
doubled regret wherever it bound. A structural check isolated the cause: the
true optimum sits at Dev_Time = 2 months and Quality = 0.50, both BELOW their
population medians (6.0 and 0.695), so a one-sided upward floor on either makes
the optimum unreachable before any model error enters. Price, Usability and
Mktg_Spend floors cost nothing, because the optimum is already at their maxima.

So the failure is in the gate's RESPONSE, not its DETECTION. This script asks
the obvious next question: is there a response rule that actually protects?

FOUR RULES, ONE FITTED MODEL. The expensive part of a run is fitting and the
permutation-importance pass. The candidate grid is deterministic and the gate
variants differ only in which rows they admit, so every rule can be evaluated
against the SAME fitted model in a single run. Differences between rules are
therefore free of between-run noise entirely.

    none            no gate -- unconstrained search (baseline)
    median_above    the published rule: unresolved variable >= its median
    slope_directed  direction taken from the partial-dependence trend --
                    floor if PD rises in the variable, CAP if PD falls.
                    DP2 already requires PD alongside importance; this uses
                    its sign, which is readable even when the importance
                    interval covers zero.
    pin_median      unresolved variable FIXED at its median: removed from the
                    search rather than half-constrained. The most literal
                    reading of "we do not know what this variable does".

Selection within every variant is identical to the published pipeline: Pareto
filter over the admissible rows, then minimum Z, with Z normalised globally over
the full feasible set exactly as simulation_code does. Each resulting
recommendation is then scored on the generator's closed-form expected outcomes
and compared with the true-optimal feasible configuration.

run_pipeline is imported, not reimplemented. The only additions to
simulation_code.py are returned values (recommendation attribute vectors, gate
floors, PD direction); no computation there was altered.

Usage:  python gate_variants.py
Writes: gate_variants_results.csv, gate_variants_summary.csv
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from simulation_code import (run_pipeline, unit_cost, max_feasible_quality,
                             non_dominated, P_LO, P_HI, T_LO, T_HI, W,
                             DECISION_VARS)
from ground_truth_check import (true_outcomes, build_truth, SENT_SEARCH,
                                N_GRID, SEEDS, N_JOBS, CONF)

VARIANTS = ["none", "median_above", "pdslope_directed", "objslope_directed",
            "pin_median"]


def build_grid():
    """The deterministic feasible grid, in the same row order as cand."""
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
    return g[keep].reset_index(drop=True)


def admissible(grid, variant, flagged, floors, pd_slopes, z_slopes):
    """Boolean mask of rows a given gate rule permits.

    May return an all-False mask. That is a real outcome, not an error: a rule
    can over-constrain to emptiness when several flagged variables are pushed
    in opposing directions, and "admit nothing" is the gate refusing to
    recommend at all -- which is what DP2 says should happen when attribution
    is unusable. The caller records it rather than smoothing it away.
    """
    ok = np.ones(len(grid), bool)
    if variant == "none":
        return ok
    for f in flagged:
        fl = floors[f]
        col = grid[f].to_numpy(dtype=float)
        if variant == "median_above":
            ok &= col >= fl
        elif variant == "pdslope_directed":
            # Direction from the partial dependence of ACCEPTANCE: floor if
            # rising, cap if falling. This is the naive direction fix, and it
            # ignores that the objective also weights profit at 0.50.
            ok &= (col >= fl) if pd_slopes[f] >= 0 else (col <= fl)
        elif variant == "objslope_directed":
            # Direction from the SCALARISED OBJECTIVE Z, which is what the
            # search actually minimises. Keep the variable on its beneficial
            # side: Z falling in the variable (good) -> floor it; Z rising in
            # the variable (bad) -> cap it. This is the correct generalisation
            # of "median or above", which silently assumes every variable is
            # of the floor-me kind.
            ok &= (col >= fl) if z_slopes[f] <= 0 else (col <= fl)
        elif variant == "pin_median":
            lv = np.unique(col)
            ok &= col == lv[np.argmin(np.abs(lv - fl))]
    return ok


def one_run(N, seed, grid, bounds, oracle_z):
    r = run_pipeline(N=N, seed=seed, n_rep=30, verbose=False,
                     figures=False, return_frames=True)
    cand = r["_cand"]                      # (p_hat, profit_hat), grid order
    p_hat, profit_hat = cand[:, 0], cand[:, 1]
    assert len(cand) == len(grid), "grid/cand misalignment"

    # Z exactly as the published pipeline computes it: global normalisation
    # over the full feasible set, then Pareto filter, then minimum Z.
    pmin, pmax = profit_hat.min(), profit_hat.max()
    obj = np.column_stack([(grid.Dev_Time - T_LO) / (T_HI - T_LO), -p_hat,
                           -(profit_hat - pmin) / (pmax - pmin)])
    Z = obj @ np.array(W)

    stab = r["_stab"].set_index("feature")
    flagged = [f for f in DECISION_VARS if bool(stab.loc[f, "unstable"])]
    floors = dict(r["_gate_floor"])
    pd_slopes = {f: float(stab.loc[f, "pd_slope"]) for f in DECISION_VARS}
    # Marginal association between each decision variable and the scalarised
    # objective, over the feasible set the search actually sees.
    z_slopes = {f: float(np.polyfit(grid[f].to_numpy(dtype=float), Z, 1)[0])
                for f in DECISION_VARS}

    row = {"N": N, "seed": seed, "auc": r["auc"],
           "n_flagged": len(flagged), "flagged": ",".join(flagged) or "none"}
    for f in DECISION_VARS:
        row[f"flag_{f}"] = int(f in flagged)
        row[f"pdslope_{f}"] = pd_slopes[f]
        row[f"zslope_{f}"] = z_slopes[f]

    for v in VARIANTS:
        ok = admissible(grid, v, flagged, floors, pd_slopes, z_slopes)
        row[f"{v}_norec"] = int(not ok.any())
        if not ok.any():                       # rule admits nothing
            for k in ("p_true", "profit_true", "Z_true", "regret"):
                row[f"{v}_{k}"] = np.nan
            row[f"{v}_admissible_pct"] = 0.0
            continue
        sub = np.flatnonzero(ok)
        front = sub[non_dominated(obj[sub])]
        pick = front[np.argmin(Z[front])]
        cfg = grid.iloc[pick]
        pt, pf = true_outcomes([cfg.Complexity], [cfg.Price], [cfg.Dev_Time],
                              [cfg.Quality], [cfg.Usability], [cfg.Mktg_Spend],
                              sentiment=SENT_SEARCH)
        pt, pf = float(pt[0]), float(pf[0])
        tmin, tmax = bounds
        zt = (W[0] * (float(cfg.Dev_Time) - T_LO) / (T_HI - T_LO)
              - W[1] * pt - W[2] * (pf - tmin) / (tmax - tmin))
        row[f"{v}_p_true"] = pt
        row[f"{v}_profit_true"] = pf
        row[f"{v}_Z_true"] = zt
        row[f"{v}_regret"] = zt - oracle_z
        row[f"{v}_admissible_pct"] = 100 * ok.mean()
    return row


def ci(v):
    v = np.asarray(v, dtype=float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.5 + CONF / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return (v.mean() - h, v.mean() + h)


def main():
    grid = build_grid()
    truth, bounds = build_truth(SENT_SEARCH)
    oracle_z = float(truth.Z_true.min())
    assert len(grid) == len(truth), "grid rebuild mismatch"
    print(f"Feasible grid {len(grid):,} | oracle true Z {oracle_z:.4f}")

    jobs = [(n, s) for n in N_GRID for s in SEEDS]
    print(f"Running {len(jobs)} pipelines x {len(VARIANTS)} gate rules "
          f"on {N_JOBS} workers ...", flush=True)
    rows = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(one_run)(n, s, grid, bounds, oracle_z) for n, s in jobs)
    res = pd.DataFrame(rows)
    res.to_csv("gate_variants_results.csv", index=False)

    print("\n" + "=" * 100)
    print("TRUE REGRET BY GATE RULE   mean [95% CI] over 20 seeds, lower is better")
    print("=" * 100)
    print(f"{'N':>7}" + "".join(f"{v:>23}" for v in VARIANTS))
    out = []
    for n, g in res.groupby("N"):
        line = f"{n:>7,}"
        rec = {"N": n}
        for v in VARIANTS:
            lo, hi = ci(g[f"{v}_regret"])
            line += f"{g[f'{v}_regret'].mean():>10.4f} [{lo:.3f},{hi:.3f}]"
            rec[f"{v}_regret_mean"] = g[f"{v}_regret"].mean()
            rec[f"{v}_regret_ci"] = f"[{lo:.4g}, {hi:.4g}]"
            rec[f"{v}_p_true_mean"] = g[f"{v}_p_true"].mean()
            rec[f"{v}_profit_true_mean"] = g[f"{v}_profit_true"].mean()
            rec[f"{v}_admissible_pct_mean"] = g[f"{v}_admissible_pct"].mean()
        print(line)
        out.append(rec)

    print("\n" + "=" * 100)
    print("DOES THE RULE BEAT NO GATE?  'beats' = strictly lower true regret;")
    print("'norec' = rule admitted no configuration at all (gate refuses to recommend)")
    print("=" * 100)
    print(f"{'N':>7}" + "".join(f"{v[:16]:>22}" for v in VARIANTS[1:]))
    for n, g in res.groupby("N"):
        line = f"{n:>7,}"
        idx = [r["N"] for r in out].index(n)
        for v in VARIANTS[1:]:
            wins = int((g[f"{v}_regret"] < g["none_regret"]).sum())
            nore = int(g[f"{v}_norec"].sum())
            line += f"{wins:>10}/20  norec {nore:>2}"
            out[idx][f"{v}_beats_none"] = wins
            out[idx][f"{v}_norec"] = nore
        print(line)

    print("\n" + "=" * 100)
    print("HOW OFTEN IS EACH VARIABLE FLAGGED, and which way does its PD point?")
    print("(median floor in parentheses; true optimum: Dev_Time 2, Quality 0.50,")
    print(" Price 2583, Usability 0.90, Mktg 249)")
    print("=" * 100)
    print(f"{'N':>7}" + "".join(f"{f[:10]:>14}" for f in DECISION_VARS))
    for n, g in res.groupby("N"):
        line = f"{n:>7,}"
        for f in DECISION_VARS:
            pct = 100 * g[f"flag_{f}"].mean()
            # "floor"/"cap" is the objective-directed verdict: Z falling in the
            # variable means keep it high, Z rising means keep it low.
            act = "flr" if g[f"zslope_{f}"].mean() <= 0 else "cap"
            line += f"{pct:>9.0f}% {act}"
        print(line)

    pd.DataFrame(out).to_csv("gate_variants_summary.csv", index=False)
    print("\nSaved: gate_variants_results.csv, gate_variants_summary.csv")


if __name__ == "__main__":
    main()
