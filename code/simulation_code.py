"""
AI-Assisted Product Design Decision Support — pipeline and evaluation.

Paper A (Decision Support Systems version). Stages:
  1. Calibrated data generation (attributes anchored to published evidence)
  2. Prediction   — success (RF, XGBoost), revenue, satisfaction
  3. Explanation  — permutation importance, partial dependence, DP2 gate
  4. Prescription — widened 6-variable decision space, Pareto frontier
  5. Benchmark    — DP1: all strategies gated, matched budget

Refactored into run_pipeline(N) so that n_sweep.py can vary sample size
against one implementation. Running this file directly performs the
detailed single-N run and writes figures.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import (permutation_importance, partial_dependence,
                                PartialDependenceDisplay)
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             r2_score, mean_absolute_error)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# ---- decision-space and cost constants (stated modelling assumptions) --
P_LO, P_HI, T_LO, T_HI = 700.0, 2583.0, 2.0, 9.0
C0, C1 = 300.0, 600.0
CX_PREMIUM = {"Low": 0.0, "Medium": 80.0, "High": 180.0}
Q_BASE, Q_PER_MONTH = 0.35, 0.075
MKTG_UNIT = 1000.0

PD_MIN = 0.05
DECISION_VARS = ["Price", "Dev_Time", "Quality", "Usability", "Mktg_Spend"]
W = (0.25, 0.25, 0.50)
WEIGHTINGS = [(0.60, 0.20, 0.20), (0.25, 0.25, 0.50),
              (0.20, 0.60, 0.20), (0.20, 0.20, 0.60)]


def unit_cost(qual, cx):
    return C0 + C1 * np.asarray(qual) + np.array([CX_PREMIUM[c] for c in np.asarray(cx)])


def max_feasible_quality(dev_time):
    return np.minimum(Q_BASE + Q_PER_MONTH * np.asarray(dev_time), 0.99)


def non_dominated(F):
    """Boolean mask of Pareto-optimal rows (minimisation, any dimension)."""
    order = np.argsort(F.sum(axis=1))
    Fs, keep = F[order], np.ones(len(F), bool)
    for i in range(len(Fs)):
        if keep[i]:
            dom = np.all(Fs >= Fs[i], axis=1) & np.any(Fs > Fs[i], axis=1)
            keep[dom] = False
    out = np.zeros(len(F), bool)
    out[order[keep]] = True
    return out


def run_pipeline(N=5000, seed=42, n_rep=50, verbose=True, figures=False,
                 return_frames=False):
    rng = np.random.default_rng(seed)
    say = print if verbose else (lambda *a, **k: None)

    # ==================================================================
    # 1. DATA GENERATION — ranges calibrated to published evidence
    # ==================================================================
    complexity = rng.choice(["Low", "Medium", "High"], size=N, p=[0.35, 0.4, 0.25])
    quality = 0.30 + 0.70 * rng.beta(2.5, 2.0, N)
    q_norm = (quality - 0.30) / 0.70
    price = 700 + (2583 - 700) * np.clip(0.24 * q_norm + 0.76 * rng.uniform(0, 1, N), 0, 1)
    dev_time = rng.integers(2, 10, N).astype(float)
    usability = np.clip(rng.normal(0.68, 0.15, N), 0.35, 0.95)
    mktg = rng.uniform(50, 249, N)
    sentiment = -0.7 + 1.4 * rng.beta(6, 4, N)

    p_n = (price - 700) / (2583 - 700)
    t_n = (dev_time - 2) / 7
    m_n = (mktg - 50) / (249 - 50)
    delta_c = np.select([complexity == "Low", complexity == "Medium"], [0.15, 0.0], -0.2)

    U = (1.2 * quality + 1.0 * usability + 0.6 * sentiment + 0.5 * m_n
         - 1.0 * p_n - 0.8 * t_n + delta_c)
    p_accept = 1.0 / (1.0 + np.exp(-3.0 * (U - 0.8)))
    success = rng.binomial(1, p_accept)

    units = 800 * p_accept * (1 + 0.6 * m_n) * rng.lognormal(0, 0.45, N)
    revenue = price * units
    rating_core = 0.45 * quality + 0.35 * usability + 0.20 * (sentiment + 0.7) / 1.4
    rating = np.clip(1.8 + 3.6 * rating_core + rng.normal(0, 0.50, N), 1, 5)

    df = pd.DataFrame({"Complexity": complexity, "Price": price, "Dev_Time": dev_time,
                       "Quality": quality, "Usability": usability, "Mktg_Spend": mktg,
                       "Sentiment": sentiment, "p_accept": p_accept, "Success": success,
                       "Rating": rating, "Revenue": revenue})

    base_acc = max(success.mean(), 1 - success.mean())
    base_f1 = f1_score(success, np.ones(N))
    say(f"\n=== N = {N:,} | success base rate {success.mean():.3f} ===")

    # ==================================================================
    # 2. PREDICTIVE MODELS
    # ==================================================================
    X = pd.get_dummies(df[["Complexity", "Price", "Dev_Time", "Quality",
                           "Usability", "Mktg_Spend", "Sentiment"]],
                       columns=["Complexity"])
    Xtr, Xte, ytr, yte = train_test_split(X, success, test_size=0.3,
                                          random_state=seed, stratify=success)
    rf_clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=seed).fit(Xtr, ytr)
    xgb_clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08,
                            random_state=seed, eval_metric="logloss").fit(Xtr, ytr)

    say("\n=== SUCCESS CLASSIFICATION (held-out 30%) ===")
    res = {}
    for name, m in [("RandomForest", rf_clf), ("XGBoost", xgb_clf)]:
        pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
        res[name] = (accuracy_score(yte, pred), f1_score(yte, pred), roc_auc_score(yte, proba))
        say(f"{name:12s}  Acc={res[name][0]:.3f}  F1={res[name][1]:.3f}  AUC={res[name][2]:.3f}")
    say(f"{'Majority':12s}  Acc={base_acc:.3f}  F1={base_f1:.3f}")

    Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(X, revenue, test_size=0.3, random_state=seed)
    rf_rev = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed)
    rf_rev.fit(Xtr_r, np.log1p(ytr_r))
    rev_r2 = r2_score(yte_r, np.expm1(rf_rev.predict(Xte_r)))

    Xtr_g, Xte_g, ytr_g, yte_g = train_test_split(X, rating, test_size=0.3, random_state=seed)
    rf_rat = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed).fit(Xtr_g, ytr_g)
    rat_r2 = r2_score(yte_g, np.clip(rf_rat.predict(Xte_g), 1, 5))
    say(f"\nRevenue R2={rev_r2:.3f}   Rating R2={rat_r2:.3f}")

    # ==================================================================
    # 3. EXPLANATION AND THE DP2 ATTRIBUTION GATE
    #
    # An attribution is UNSTABLE when the two methods disagree: the
    # permutation-importance 95% interval covers zero (sign unresolved)
    # AND partial dependence moves predicted acceptance by >= PD_MIN
    # (so the attribute is not merely irrelevant). Irrelevance and
    # unresolved attribution are indistinguishable in a ranking; the
    # second condition separates them.
    # ==================================================================
    imp = permutation_importance(rf_clf, Xte, yte, n_repeats=n_rep, random_state=seed)
    rows = []
    for f in DECISION_VARS:
        j = list(Xte.columns).index(f)
        m, s = imp.importances_mean[j], imp.importances_std[j]
        lo, hi = m - 1.96 * s, m + 1.96 * s
        pdv = np.asarray(partial_dependence(rf_clf, Xte, [j], kind="average",
                                            grid_resolution=20)["average"]).ravel()
        rng_pd = float(pdv.max() - pdv.min())
        # ADDITIVE 2026-11-09: pd_first/pd_last/pd_slope record the DIRECTION of
        # the partial-dependence trend, not just its range. The gate verdict below
        # is unchanged -- it still uses only ci_covers_zero and pd_range. These
        # columns exist so gate_variants.py can test a direction-aware response,
        # which the published median-or-above rule does not use.
        rows.append({"feature": f, "pi_mean": m, "ci_covers_zero": bool(lo <= 0 <= hi),
                     "pd_range": rng_pd, "unstable": bool(lo <= 0 <= hi) and rng_pd >= PD_MIN,
                     "pd_first": float(pdv[0]), "pd_last": float(pdv[-1]),
                     "pd_slope": float(np.polyfit(np.arange(len(pdv)), pdv, 1)[0])})
    stab = pd.DataFrame(rows)

    say("\n=== ATTRIBUTION STABILITY GATE (DP2) ===")
    say(f"{'Attribute':<14}{'PI mean':>10}{'CI~0':>7}{'PD range':>10}{'Verdict':>12}")
    for _, r in stab.iterrows():
        say(f"{r.feature:<14}{r.pi_mean:>+10.4f}{str(r.ci_covers_zero):>7}"
            f"{r.pd_range:>10.3f}{'UNSTABLE' if r.unstable else 'ok':>12}")

    FLAGGED = list(stab.loc[stab.unstable, "feature"])
    GATE_FLOOR = {f: float(df[f].median()) for f in FLAGGED}
    say(f"\n  [DP2] Unresolved: {', '.join(FLAGGED) if FLAGGED else 'none'}")

    q_row = stab.set_index("feature").loc["Quality"]
    q_rank = int(stab.pi_mean.rank(ascending=False)[stab.feature == "Quality"].iloc[0])

    if figures:
        order = imp.importances_mean.argsort()[::-1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh([X.columns[i] for i in order[::-1]], imp.importances_mean[order[::-1]],
                color="#4878a8")
        ax.set_xlabel("Mean importance (decrease in accuracy)")
        ax.set_title(f"Permutation Importance (N={N:,})")
        plt.tight_layout(); plt.savefig("fig_permutation_importance.png", dpi=150); plt.close()
        fig, ax = plt.subplots(1, 3, figsize=(10, 3))
        PartialDependenceDisplay.from_estimator(rf_clf, Xte,
                                                ["Quality", "Usability", "Sentiment"], ax=ax)
        plt.tight_layout(); plt.savefig("fig_partial_dependence.png", dpi=150); plt.close()

    # ==================================================================
    # 4. PRESCRIPTION over the widened decision space
    # ==================================================================
    def evaluate(cx, price_, dt, qual, usab, mk, sent=0.0):
        d = pd.DataFrame({"Complexity": np.asarray(cx),
                          "Price": np.asarray(price_, dtype=float),
                          "Dev_Time": np.asarray(dt, dtype=float),
                          "Quality": np.asarray(qual, dtype=float),
                          "Usability": np.asarray(usab, dtype=float),
                          "Mktg_Spend": np.asarray(mk, dtype=float),
                          "Sentiment": sent})
        Xd = pd.get_dummies(d, columns=["Complexity"]).reindex(columns=X.columns, fill_value=0)
        d["p_hat"] = rf_clf.predict_proba(Xd)[:, 1]
        d["rev_hat"] = np.expm1(rf_rev.predict(Xd))
        uc = unit_cost(d.Quality, d.Complexity)
        d["unit_cost"] = uc
        d["profit_hat"] = (d.Price - uc) * (d.rev_hat / d.Price) - d.Mktg_Spend * MKTG_UNIT
        return d

    def feasible(d):
        return (d.Quality <= max_feasible_quality(d.Dev_Time)) & (d.Price > d.unit_cost)

    axes = [("Complexity", ["Low", "Medium", "High"]),
            ("Price", np.linspace(P_LO, P_HI, 10)),
            ("Dev_Time", np.arange(T_LO, T_HI + 1)),
            ("Quality", np.linspace(0.35, 0.95, 5)),
            ("Usability", np.linspace(0.40, 0.90, 4)),
            ("Mktg_Spend", np.linspace(50, 249, 4))]
    mesh = np.array(np.meshgrid(*[np.arange(len(v)) for _, v in axes],
                                indexing="ij")).reshape(len(axes), -1).T
    raw = pd.DataFrame({nm: np.asarray(v)[mesh[:, j]] for j, (nm, v) in enumerate(axes)})
    cand = evaluate(raw.Complexity, raw.Price, raw.Dev_Time,
                    raw.Quality, raw.Usability, raw.Mktg_Spend)
    cand = cand[feasible(cand)].reset_index(drop=True)
    BUDGET = len(cand)
    PMIN, PMAX = cand.profit_hat.min(), cand.profit_hat.max()

    def objectives(d):
        return np.column_stack([(d.Dev_Time - T_LO) / (T_HI - T_LO), -d.p_hat,
                                -(d.profit_hat - PMIN) / (PMAX - PMIN)])

    def scalarise(d, w=W):
        return objectives(d) @ np.array(w)

    cand["pareto"] = non_dominated(objectives(cand))
    cand["Z"] = scalarise(cand)
    art = cand[cand.pareto].nsmallest(1, "Z").iloc[0]

    gate_ok = np.ones(len(cand), bool)
    for f, floor in GATE_FLOOR.items():
        gate_ok &= (cand[f] >= floor).values
    cand_g = cand[gate_ok].copy()
    cand_g["pareto_g"] = non_dominated(objectives(cand_g))
    art_g = cand_g[cand_g.pareto_g].nsmallest(1, "Z").iloc[0]
    say(f"\nFeasible {BUDGET:,}; frontier {int(cand.pareto.sum())}; "
        f"gated {len(cand_g):,} ({100*len(cand_g)/BUDGET:.1f}%), "
        f"gated frontier {int(cand_g.pareto_g.sum())}")

    # ==================================================================
    # 5. BENCHMARK (DP1) — all strategies gated, matched budget
    # ==================================================================
    BUDGET_G = len(cand_g)
    rng_b = np.random.default_rng(seed)

    def random_search(n_draws, floors=None, reps=n_rep):
        lo = {"Price": P_LO, "Dev_Time": T_LO, "Quality": 0.35, "Usability": 0.40}
        if floors:
            lo.update(floors)
        out = []
        for _ in range(reps):
            d = evaluate(rng_b.choice(["Low", "Medium", "High"], n_draws),
                         rng_b.uniform(lo["Price"], P_HI, n_draws),
                         rng_b.integers(int(np.ceil(lo["Dev_Time"])), int(T_HI) + 1, n_draws),
                         rng_b.uniform(lo["Quality"], 0.95, n_draws),
                         rng_b.uniform(lo["Usability"], 0.90, n_draws),
                         rng_b.uniform(50, 249, n_draws))
            d = d[feasible(d)]
            if len(d) == 0:
                continue
            d["Z"] = scalarise(d)
            out.append(d.nsmallest(1, "Z").iloc[0][["Price", "Dev_Time", "Quality",
                                                    "p_hat", "profit_hat", "Z"]])
        return pd.DataFrame(out).astype(float)

    rand = random_search(BUDGET_G, floors=GATE_FLOOR)
    heur = evaluate([df.Complexity.mode()[0]], [df.Price.median()], [df.Dev_Time.median()],
                    [df.Quality.median()], [df.Usability.median()], [df.Mktg_Spend.median()])
    heur["Z"] = scalarise(heur)
    heur = heur.iloc[0]

    gap_heur = heur.Z - art_g.Z
    gap_rand = rand.Z.mean() - art_g.Z
    share = gap_rand / gap_heur if gap_heur > 0 else np.nan

    if verbose:
        hdr = (f"{'Strategy':<30}{'Price':>9}{'Mo':>5}{'Qual':>7}"
               f"{'p_hat':>8}{'Profit':>13}{'Z':>9}")
        say(f"\n=== BENCHMARK (DP1): all gated; budget = {BUDGET_G:,} ==="); say(hdr)
        for lbl, r in [("Pareto frontier (gated)", art_g),
                       ("Random search, gated (mean)", rand.mean()),
                       ("Random search, gated (best)", rand.loc[rand.Z.idxmin()]),
                       ("Practitioner heuristic", heur),
                       ("Pareto frontier (UNGATED)", art)]:
            say(f"{lbl:<30}{r.Price:>9,.0f}{r.Dev_Time:>5.1f}{r.Quality:>7.2f}"
                f"{r.p_hat:>8.3f}{r.profit_hat:>13,.0f}{r.Z:>9.3f}")
        say(f"\nSearch share {share:.1%} | margin {gap_rand/rand.Z.std(ddof=1):.2f} SD | "
            f"random beats artifact in {(rand.Z <= art_g.Z).mean():.1%}")

    sel = []
    for w in WEIGHTINGS:
        cand["Zw"] = scalarise(cand, w=w)
        s = cand[cand.pareto].nsmallest(1, "Zw").iloc[0]
        sel.append((round(s.Price, 1), s.Dev_Time, round(s.Quality, 2)))
        say(f"  w={w}: price={s.Price:,.0f} months={s.Dev_Time:.0f} "
            f"qual={s.Quality:.2f} p_hat={s.p_hat:.3f} profit={s.profit_hat:,.0f}")

    if figures:
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        ax.scatter(cand.profit_hat / 1e6, cand.p_hat, s=5, alpha=0.15, color="#9bb0c4",
                   label=f"Feasible candidates (n={BUDGET:,})")
        ax.scatter(cand.loc[cand.pareto, "profit_hat"] / 1e6, cand.loc[cand.pareto, "p_hat"],
                   s=26, color="crimson", label=f"Pareto frontier (n={int(cand.pareto.sum())})")
        ax.scatter(rand.profit_hat / 1e6, rand.p_hat, s=26, marker="^", color="#2e7d32",
                   label="Random search, best per replication")
        ax.scatter([heur.profit_hat / 1e6], [heur.p_hat], s=90, marker="*", color="black",
                   label="Practitioner heuristic", zorder=5)
        ax.set_xlabel("Predicted profit (USD millions)")
        ax.set_ylabel("Predicted acceptance probability")
        ax.set_title(f"Acceptance vs. profit (N={N:,})")
        ax.legend(fontsize=8, loc="lower left")
        plt.tight_layout(); plt.savefig("fig_pareto.png", dpi=150); plt.close()
        df.round(4).to_csv("synthetic_dataset.csv", index=False)

    out = {
        "N": N,
        "acc": res["RandomForest"][0], "f1": res["RandomForest"][1],
        "auc": res["RandomForest"][2], "base_acc": base_acc, "base_f1": base_f1,
        "rev_r2": rev_r2, "rat_r2": rat_r2,
        "pi_quality": q_row.pi_mean, "quality_resolved": not q_row.ci_covers_zero,
        "quality_rank": q_rank,
        "n_flagged": len(FLAGGED), "flagged": ",".join(FLAGGED) or "none",
        "gated_pct": 100 * len(cand_g) / BUDGET,
        "front": int(cand.pareto.sum()), "front_gated": int(cand_g.pareto_g.sum()),
        "gate_cost_Z": art_g.Z - art.Z,
        "gate_cost_profit_pct": 100 * (art_g.profit_hat / art.profit_hat - 1),
        "search_share": share,
        "std_margin": gap_rand / rand.Z.std(ddof=1),
        "rand_beats": (rand.Z <= art_g.Z).mean(),
        "dp3_distinct": len(set(sel)),
        "vs_heur_pp": 100 * (art_g.p_hat - heur.p_hat),
        "vs_heur_time_pct": 100 * (1 - art_g.Dev_Time / heur.Dev_Time),
        "vs_heur_profit_pct": 100 * (art_g.profit_hat / heur.profit_hat - 1),
        # selected gated configuration (additive; used by the cost-structure sweep)
        "sel_price": float(art_g.Price), "sel_time": float(art_g.Dev_Time),
        "sel_quality": float(art_g.Quality), "sel_p_hat": float(art_g.p_hat),
        "C1": C1,
    }

    if return_frames:
        # Additive: the enumerated grid is deterministic, so the feasible set is
        # identical across seeds and candidate rows are comparable by position.
        # Only the predicted coordinates and frontier membership vary.
        out["_cand"] = cand[["p_hat", "profit_hat"]].to_numpy()
        out["_gated_front_idx"] = cand_g.index[cand_g.pareto_g].to_numpy()
        out["_rand"] = rand[["p_hat", "profit_hat"]].to_numpy()
        out["_heur"] = np.array([float(np.ravel(heur.p_hat)[0]),
                                 float(np.ravel(heur.profit_hat)[0])])
        out["_art_g"] = np.array([float(art_g.p_hat), float(art_g.profit_hat)])
        out["_sel"] = list(sel)               # one selection per weighting,
                                              # in WEIGHTINGS order
        out["_stab"] = stab.copy()            # per-variable gate diagnostics
        out["_art_g_idx"] = int(art_g.name)   # row in cand, so it can be
                                              # placed on the mean surface

        # ADDITIVE 2026-11-09, for ground_truth_check.py (reviewer request).
        # The full attribute vector of BOTH recommendations, so each can be
        # scored against the generator's closed-form expected outcome rather
        # than against the fitted model's own prediction. Nothing above this
        # block is altered: these are read off art / art_g as already chosen.
        _ATTRS = ["Complexity", "Price", "Dev_Time", "Quality",
                  "Usability", "Mktg_Spend"]
        out["_art_cfg"] = {k: art[k] for k in _ATTRS}       # ungated
        out["_art_g_cfg"] = {k: art_g[k] for k in _ATTRS}   # gated
        out["_art_idx"] = int(art.name)
        out["_gate_floor"] = dict(GATE_FLOOR)
        out["_search_sentiment"] = 0.0        # the value evaluate() uses

    return out


if __name__ == "__main__":
    run_pipeline(N=5000, verbose=True, figures=True)
