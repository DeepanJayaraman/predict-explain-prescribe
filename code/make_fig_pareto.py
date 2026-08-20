"""
Figure 3 (fig_pareto) at 20 seeds — Paper A, Decision Support Systems.

The previous version of this figure was a scatter of one seed's design
space: candidates, the frontier, random search, and the practitioner
heuristic, all at seed 42. Every other figure and number in the paper is
now a 20-seed quantity, which left this one figure unsupported and its
caption implying more than it showed.

A scatter of a design space cannot simply be averaged. What makes a
20-seed version possible here is that the enumerated grid is
deterministic: feasibility depends on price, quality, duration and
complexity, none of which involve a fitted model, so all 20 seeds share
exactly the same 12,704 feasible configurations. Only their PREDICTED
coordinates and their frontier membership vary. That admits two honest
aggregates:

  - the mean predicted position of each configuration across seeds, which
    gives the shape of the space;
  - the number of seeds in which each configuration is non-dominated,
    which gives what the single-seed figure could not: how STABLE the
    frontier is under resampling.

The second is the point of the redraw. A reviewer who has just read
confidence intervals on everything else will ask whether the frontier
itself is a stable object, and this figure answers it directly.

CAVEAT, stated in the caption: frontier membership is computed per seed
and then counted. The coloured points are therefore not the Pareto
frontier of the mean surface, which is a different and less meaningful
object.

Usage:  python make_fig_pareto.py  ->  fig_pareto.png/.pdf
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from simulation_code import run_pipeline

N_FIXED = 5000
SEEDS = list(range(42, 62))
N_JOBS = 8


def main():
    print(f"Running {len(SEEDS)} pipelines at N={N_FIXED:,} on {N_JOBS} workers ...",
          flush=True)
    runs = Parallel(n_jobs=N_JOBS, verbose=10)(
        delayed(run_pipeline)(N=N_FIXED, seed=s, n_rep=30, verbose=False,
                              figures=False, return_frames=True)
        for s in SEEDS
    )

    n_cfg = runs[0]["_cand"].shape[0]
    if any(r["_cand"].shape[0] != n_cfg for r in runs):
        raise RuntimeError("feasible sets differ across seeds; aggregation invalid")
    print(f"\nFeasible set identical across seeds: {n_cfg:,} configurations")

    coords = np.stack([r["_cand"] for r in runs])        # (seeds, cfg, 2)
    mean_p = coords[:, :, 0].mean(axis=0)
    mean_profit = coords[:, :, 1].mean(axis=0)

    freq = np.zeros(n_cfg, dtype=int)
    for r in runs:
        freq[r["_gated_front_idx"]] += 1

    rand = np.vstack([r["_rand"] for r in runs])
    heur = np.vstack([r["_heur"] for r in runs])
    # Artifact selections are grid configurations, so they are placed on the
    # SAME mean surface as the cloud rather than at their own seed's
    # coordinates. Otherwise they do not lie on the frontier they came from.
    art_idx = np.array([r["_art_g_idx"] for r in runs])

    on = freq > 0
    sizes = [len(r["_gated_front_idx"]) for r in runs]
    print(f"\nFrontier size per seed: median {np.median(sizes):.1f}, "
          f"range {min(sizes)}-{max(sizes)}")
    print(f"Non-dominated in >=1 seed: {on.sum()}")
    for k in (20, 15, 10, 5, 2, 1):
        print(f"   in >={k:2d} seeds: {(freq >= k).sum():3d}")
    print(f"Distinct configurations selected across seeds: "
          f"{len(set(art_idx.tolist()))} of {len(SEEDS)}")
    print(f"Selected configuration's frontier frequency: "
          f"median {np.median(freq[art_idx]):.1f} of {len(SEEDS)} seeds")

    np.savetxt("pareto_stability.csv",
               np.column_stack([np.arange(n_cfg), freq, mean_p, mean_profit]),
               delimiter=",", header="cfg_index,seeds_nondominated,mean_p_hat,mean_profit",
               comments="", fmt=["%d", "%d", "%.6f", "%.2f"])

    # ---- figure --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.scatter(mean_profit[~on] / 1e6, mean_p[~on], s=5, alpha=0.13, color="#9bb0c4",
               linewidths=0, label=f"Feasible candidates (n={n_cfg:,})")
    ax.scatter(rand[:, 1] / 1e6, rand[:, 0], s=14, marker="^", alpha=0.30,
               color="#2e7d32", linewidths=0,
               label="Random search, best per replication")
    sc = ax.scatter(mean_profit[on] / 1e6, mean_p[on], c=freq[on], s=30,
                    cmap="autumn_r", vmin=1, vmax=len(SEEDS), edgecolors="black",
                    linewidths=0.35, zorder=4,
                    label=f"Non-dominated in $\\geq$1 seed (n={on.sum()})")
    ax.scatter(mean_profit[art_idx] / 1e6, mean_p[art_idx], s=48, marker="X",
               color="#1a1a1a", zorder=6, label="Artifact selection, one per seed")
    ax.scatter(heur[:, 1] / 1e6, heur[:, 0], s=95, marker="*", color="black",
               zorder=6, label="Practitioner heuristic")

    cb = fig.colorbar(sc, ax=ax, pad=0.015)
    cb.set_label(f"Seeds in which non-dominated (of {len(SEEDS)})", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

    ax.set_xlabel("Predicted profit, mean over seeds (USD millions)")
    ax.set_ylabel("Predicted acceptance, mean over seeds")
    ax.set_title(f"Acceptance vs. profit over the feasible design space "
                 f"($N={N_FIXED:,}$, {len(SEEDS)} seeds)", fontsize=10)
    ax.legend(fontsize=7.4, loc="lower left", framealpha=0.92)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("fig_pareto.png", dpi=200)
    plt.savefig("fig_pareto.pdf")
    plt.close()
    print("\nSaved: fig_pareto.png, fig_pareto.pdf")


if __name__ == "__main__":
    main()
