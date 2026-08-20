"""
Which objective weightings actually coincide? — Paper A (Decision Support Systems).

§5.5 and §6.3 report how many DISTINCT configurations the four objective
weightings select (2.40-2.65 of a possible four). That count is recorded in
n_sweep_results.csv as dp3_distinct. What is NOT recorded there is WHICH
weightings coincide — and both sections made a claim about exactly that
("weightings emphasising duration and profit frequently select the same
region"), which nothing in the stored data supported.

This script establishes it. Run 2026-08-16 over N in {500, 2500, 10000} x 20
seeds, it found:

    pair                        500    2,500   10,000      all
    duration = balance          65%      45%      55%      55%
    duration = acceptance       40%      10%      15%      22%
    duration = profit           25%      40%      45%      37%
    balance  = acceptance       25%       0%       5%      10%
    balance  = profit           55%      80%      85%      73%
    acceptance = profit          5%       0%       5%       3%

    picks a configuration no other weighting picks:
    duration 33% | balance 8% | acceptance 78% | profit 27%

TWO CONCLUSIONS, and the second is the uncomfortable one.

1. "Acceptance is the objective that most reliably moves the selection" is
   TRUE and strongly supported: it selects a configuration no other weighting
   selects in 78% of runs, and coincides with the others least often.

2. The pair that most often coincides is BALANCE and PROFIT (73%), not
   duration and profit (37%). The reason is visible in WEIGHTINGS itself: the
   weighting labelled "balance" is (0.25, 0.25, 0.50) — half its weight is on
   profit — so it is nearly the profit weighting under another name. The four
   weightings are therefore less independent than the sensitivity analysis
   implies, which is part of why the distinct-configuration count sits near
   2.4 rather than 4.

Usage: python weighting_coincidence.py
"""

import itertools
import collections

from joblib import Parallel, delayed

from simulation_code import run_pipeline, WEIGHTINGS

LABELS = ["duration", "balance", "acceptance", "profit"]
N_GRID = (500, 2500, 10000)
SEEDS = range(42, 62)
N_JOBS = 8


def main():
    print("WEIGHTINGS (w_duration, w_acceptance, w_profit):")
    for lbl, w in zip(LABELS, WEIGHTINGS):
        print(f"  {lbl:<11} {w}")
    print(f"\nRunning {len(N_GRID) * len(SEEDS)} pipelines ...", flush=True)

    runs = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(run_pipeline)(N=n, seed=s, n_rep=30, verbose=False,
                              figures=False, return_frames=True)
        for n in N_GRID for s in SEEDS
    )

    pairs = list(itertools.combinations(range(4), 2))
    tally = {p: collections.Counter() for p in pairs}
    total = collections.Counter()
    unique = collections.Counter()

    for r in runs:
        n, sel = r["N"], r["_sel"]
        total[n] += 1
        for i, j in pairs:
            if sel[i] == sel[j]:
                tally[(i, j)][n] += 1
        for k in range(4):
            if all(sel[k] != sel[m] for m in range(4) if m != k):
                unique[k] += 1

    print("\nPairwise coincidence: % of runs selecting the SAME configuration\n")
    print(f"{'pair':<24}" + "".join(f"{n:>9,}" for n in N_GRID) + f"{'all':>9}")
    grand = sum(total.values())
    for i, j in pairs:
        row = f"{LABELS[i] + ' = ' + LABELS[j]:<24}"
        for n in N_GRID:
            row += f"{100 * tally[(i, j)][n] / total[n]:>8.0f}%"
        row += f"{100 * sum(tally[(i, j)].values()) / grand:>8.0f}%"
        print(row)

    print("\nPicks a configuration no other weighting picks:")
    for k in range(4):
        print(f"  {LABELS[k]:<12} {100 * unique[k] / grand:>5.0f}%")


if __name__ == "__main__":
    main()
