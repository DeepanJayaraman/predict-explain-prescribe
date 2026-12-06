"""
Field replication on real product-launch records -- 20 seeds.

WHY THIS EXISTS. All three Decision Support Systems reviewers rejected the
manuscript for the same reason: simulation-only evaluation. R2 doubted the
convergence finding would "hold on more realistic datasets"; R1 asked for "a
focused case using product-launch records"; R4 called deployment efficacy
"unproven". A field replication on 69,219 Kickstarter campaigns already existed
in the IEEE TEM version of this work (its SS4 data description and SS5.6), but is
absent from both DSS versions and its removal is not recorded in CHANGES.md.

WHAT WAS WRONG WITH THE EXISTING REPLICATION. Two things, both fixable:

  1. It ran at THREE SEEDS (SEEDS = [42, 43, 44]). Three seeds is the standard
     SS4.3 of this manuscript explicitly disowns -- "at three seeds, several
     quantities that appear to be findings are indistinguishable from generator
     noise. We report no single-seed value anywhere." CHANGES.md item 10 records
     that moving the simulation from 3 to 20 seeds OVERTURNED the headline
     claim. Reporting a 3-seed field result beside a 20-seed simulation would
     invite exactly the objection the manuscript pre-empts elsewhere.

  2. Its framing was the falsified one. The old docstring tested whether
     "predictive accuracy [is] flat in N while attribution resolution
     improves". Accuracy is NOT flat -- it rises 0.747 -> 0.785 in simulation
     with non-overlapping endpoint intervals. The surviving claim is RELATIVE
     CONVERGENCE: accuracy reaches its ceiling far earlier than attribution
     does. That is what is measured here.

ANALYSIS PLAN INHERITED UNCHANGED from simulation_code.py: random forest (300
trees, max_depth 6), stratified 70/30 split, permutation importance over 30
repeats, gate thresholds (95% importance interval covering zero AND partial
dependence range >= PD_MIN = 0.05). Nothing is tuned here. The only departures
from the TEM script are the seed count, confidence intervals, the relative-
convergence table, and outer parallelism.

n_jobs is set to 1 on the estimator and on permutation_importance because the
sweep is parallelised across (N, seed) instead; neither changes any result, both
are seeded, and this avoids 8 workers each spawning their own thread pool.

Usage:  python ks_field_replication.py [path-to-ks_features.csv]
Writes: ks_field_results.csv, ks_field_summary.csv
"""

import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

PD_MIN = 0.05                       # identical to simulation_code.py
DECISION_VARS = ["log_goal", "duration_days", "prep_days", "blurb_words", "has_video"]
N_GRID = [500, 1000, 2500, 5000, 10000, 25000, 50000]
SEEDS = list(range(42, 62))         # 20 seeds, as the simulation sweep uses
N_JOBS = 8
CONF = 0.95

DEFAULT_SRC = (r"D:\Documents\Research\General\IEEE_TEM_Submission"
               r"\data_kickstarter\ks_features.csv")


def load(src):
    d = pd.read_csv(src)
    d["log_goal"] = np.log10(d.goal_usd.clip(lower=1))
    X = pd.get_dummies(d[DECISION_VARS + ["is_us", "launch_month", "category"]],
                       columns=["category"]).astype(float)
    return d, X, d.success.to_numpy()


def one_run(n, s, X_all, y_all):
    idx = np.random.default_rng(s).choice(len(X_all), size=n, replace=False)
    X, y = X_all.iloc[idx], y_all[idx]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                          random_state=s, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, max_depth=6,
                                 random_state=s, n_jobs=1).fit(Xtr, ytr)
    pred, proba = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]
    imp = permutation_importance(clf, Xte, yte, n_repeats=30,
                                 random_state=s, n_jobs=1)

    rec = {"N": n, "seed": s,
           "auc": roc_auc_score(yte, proba),
           "acc": accuracy_score(yte, pred),
           "f1": f1_score(yte, pred),
           "base_acc": max(yte.mean(), 1 - yte.mean()),
           "n_test": len(yte)}
    flagged = []
    for f in DECISION_VARS:
        j = list(Xte.columns).index(f)
        m, sd = imp.importances_mean[j], imp.importances_std[j]
        covers0 = (m - 1.96 * sd) <= 0 <= (m + 1.96 * sd)
        pdv = np.asarray(partial_dependence(clf, Xte, [j], kind="average",
                                            grid_resolution=20)["average"]).ravel()
        rng_pd = float(pdv.max() - pdv.min())
        unstable = bool(covers0 and rng_pd >= PD_MIN)
        rec[f"pi_{f}"] = m
        rec[f"pisd_{f}"] = sd
        rec[f"covers0_{f}"] = int(covers0)
        rec[f"pdrange_{f}"] = rng_pd
        rec[f"flag_{f}"] = int(unstable)
        if unstable:
            flagged.append(f)
    rec["n_flagged"] = len(flagged)
    rec["flagged"] = ",".join(flagged) or "none"
    rec["resolved_pct"] = 100 * (len(DECISION_VARS) - len(flagged)) / len(DECISION_VARS)
    return rec


def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.5 + CONF / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return (v.mean() - h, v.mean() + h)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
    d, X_all, y_all = load(src)
    print(f"{len(d):,} campaigns | success base rate {y_all.mean():.3f} "
          f"| {X_all.shape[1]} features")

    # R1's major point 3 asks whether attributes are independent. In the
    # simulation they are, apart from price-quality. Here is the real structure.
    print("\n=== observed correlations among decision variables (real data) ===")
    print(d[DECISION_VARS].corr().round(3).to_string())

    jobs = [(n, s) for n in N_GRID if n <= len(d) for s in SEEDS]
    print(f"\nRunning {len(jobs)} fits "
          f"({len([n for n in N_GRID if n <= len(d)])} sample sizes x "
          f"{len(SEEDS)} seeds) on {N_JOBS} workers ...", flush=True)
    rows = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(one_run)(n, s, X_all, y_all) for n, s in jobs)
    res = pd.DataFrame(rows)
    res.to_csv("ks_field_results.csv", index=False)

    term_auc = res[res.N == res.N.max()].auc.mean()
    print("\n" + "=" * 92)
    print(f"FIELD REPLICATION, 69,219 CAMPAIGNS -- mean [95% CI] over {len(SEEDS)} seeds")
    print("=" * 92)
    print(f"{'N':>7} {'ROC-AUC':>22} {'base acc':>10} {'vars gated /5':>20} "
          f"{'held-out n':>11}")
    out = []
    for n, g in res.groupby("N"):
        lo, hi = ci(g.auc); flo, fhi = ci(g.n_flagged)
        print(f"{n:>7,} {g.auc.mean():>8.4f} [{lo:.4f},{hi:.4f}] "
              f"{g.base_acc.mean():>10.3f} "
              f"{g.n_flagged.mean():>8.2f} [{flo:.2f},{fhi:.2f}] "
              f"{g.n_test.mean():>11,.0f}")
        out.append({"N": n, "n_runs": len(g),
                    "auc_mean": g.auc.mean(), "auc_ci": f"[{lo:.4f}, {hi:.4f}]",
                    "acc_mean": g.acc.mean(), "base_acc_mean": g.base_acc.mean(),
                    "n_flagged_mean": g.n_flagged.mean(),
                    "n_flagged_ci": f"[{flo:.2f}, {fhi:.2f}]",
                    "resolved_pct": g.resolved_pct.mean(),
                    "auc_pct_of_terminal": 100 * g.auc.mean() / term_auc,
                    "n_test_mean": g.n_test.mean()})

    print("\n" + "=" * 92)
    print("RELATIVE CONVERGENCE -- the manuscript's Table 3, on real data")
    print("=" * 92)
    print(f"{'N':>8} {'ROC-AUC attained':>20} {'attributions resolved':>24} {'gap':>8}")
    for r in out:
        print(f"{r['N']:>8,} {r['auc_pct_of_terminal']:>19.1f}% "
              f"{r['resolved_pct']:>23.0f}% "
              f"{r['auc_pct_of_terminal'] - r['resolved_pct']:>7.1f}")

    print("\n" + "=" * 92)
    print("WHICH VARIABLES ARE UNRESOLVED (% of seeds flagged)")
    print("=" * 92)
    print(f"{'N':>8}" + "".join(f"{v[:13]:>15}" for v in DECISION_VARS))
    for n, g in res.groupby("N"):
        print(f"{n:>8,}" + "".join(f"{100*g['flag_'+v].mean():>14.0f}%"
                                   for v in DECISION_VARS))

    # ---- gate-condition decomposition -------------------------------------
    # SS6.2 reports this for the simulation: of the variable-runs whose
    # importance interval covered zero, how many did the SECOND condition
    # (partial-dependence range >= PD_MIN) spare from being flagged? In the
    # simulation it spared 1 of 159, because effectively every decision
    # variable there has a material effect. The claim that the condition is
    # nonetheless necessary needs a setting containing a genuinely
    # inconsequential attribute. Whether this corpus supplies one is the
    # question these counts answer.
    print("\n" + "=" * 92)
    print("GATE-CONDITION DECOMPOSITION -- is the second condition doing work?")
    print("=" * 92)
    tot_c0 = tot_spared = 0
    print(f"{'variable':>16}{'interval covers 0':>20}{'spared by PD':>15}{'flagged':>10}")
    for v in DECISION_VARS:
        c0 = int(res[f"covers0_{v}"].sum())
        spared = int(((res[f"covers0_{v}"] == 1) & (res[f"pdrange_{v}"] < PD_MIN)).sum())
        flg = int(res[f"flag_{v}"].sum())
        tot_c0 += c0
        tot_spared += spared
        print(f"{v:>16}{c0:>20}{spared:>15}{flg:>10}")
    print(f"{'TOTAL':>16}{tot_c0:>20}{tot_spared:>15}"
          f"{int(res.n_flagged.sum()):>10}")
    print(f"\nof {len(res)} runs x {len(DECISION_VARS)} variables "
          f"= {len(res)*len(DECISION_VARS)} variable-runs")

    pd.DataFrame(out).to_csv("ks_field_summary.csv", index=False)
    print("\nSaved: ks_field_results.csv, ks_field_summary.csv")


if __name__ == "__main__":
    main()
