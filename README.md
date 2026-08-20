# Predict, Explain, Prescribe

Replication code and data for *Explanation as a Precondition for Prescriptive Search in Product Design Decision Support*.

Prescriptive analytics normally couples learning to decision making where the optimisation program is **known** and estimation supplies its parameters. In a design problem the objective **is** the learned model, so the search inherits whatever that model attributes to each design variable — correctly or otherwise. This repository implements a decision-support artifact in which explanation governs the passage from the model layer to the solver: where a fitted model's attribution of a design variable is unresolved, that variable is **constrained** in the search rather than released to it.

The components are conventional. The contribution is architectural — which stages are joined, in what order, and what passes between them.

```
prediction  ──▶  explanation  ──▶  prescription
                      │
                      └── gate: unresolved attribution ⇒ constrain the variable
```

## The headline result

Predictive accuracy and attributional reliability converge at **different rates, and accuracy converges first**. Each column is expressed as a proportion of the value reached at the largest sample evaluated (means over 20 generator seeds):

| N | ROC-AUC attained | Attributions resolved |
|---:|---:|---:|
| 500 | 95.2 % | 21 % |
| 1,000 | 96.7 % | 45 % |
| 2,500 | 98.7 % | 76 % |
| 5,000 | 99.9 % | 93 % |
| 10,000 | 100 % | 99 % |

At 500 observations the classifier has attained 95 % of the discriminative performance it will ever reach, while the gate can resolve the attributed effect of only one of five design variables. Predictive validation therefore cannot establish that a model's explanations are reliable enough to search over.

## Quick start

```bash
git clone https://github.com/DeepanJayaraman/predict-explain-prescribe.git
cd predict-explain-prescribe
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd code
python simulation_code.py
```

Every script writes its outputs to the **current working directory**, so run them from inside `code/`.

## Reproducing what the paper reports

| Command | Runtime | Produces | Paper |
|---|---|---|---|
| `python simulation_code.py` | ~1 min | `synthetic_dataset.csv`, `pareto_frontier.csv`, importance and partial-dependence figures | §4, §5.1 |
| `python n_sweep.py` | ~26 min, 8 workers | `n_sweep_results.csv`, `n_sweep_summary.csv`, `fig_n_sweep.png` | §5.1–5.4, Tables 2–3, Fig. 2 |
| `python cost_sensitivity.py` | ~15 min | `cost_sensitivity_results.csv`, `cost_sensitivity_summary.csv` | §5.5 |
| `python weighting_coincidence.py` | ~8 min | weighting-coincidence table (stdout) | §5.5, §6.3 |
| `python make_fig_pareto.py` | ~2 min | `fig_pareto.png`, `fig_pareto.pdf`, `pareto_stability.csv` | Fig. 3 |
| `python make_fig1_framework.py` | seconds | `fig1_framework.png/.pdf` | Fig. 1 |
| `python make_graphical_abstract.py` | seconds | `fig_graphical_abstract.png/.pdf` | graphical abstract |

`n_sweep.py`, `cost_sensitivity.py` and `weighting_coincidence.py` parallelise across `(N, seed)` pairs with joblib. Runs are independent and every estimator keeps its own seed, so the number of workers does not alter any result. Timings above are from `code/sweep_run.log` and `code/cost_sens.log` on 8 workers.

**Every reported quantity is a mean over 20 independent generator seeds with a 95 % confidence interval on the mean** (t distribution, 19 df). No single-seed value is reported anywhere. An earlier version of this evaluation ran three seeds, at which several quantities that look like findings are indistinguishable from generator noise.

## What is in here

```
code/
  simulation_code.py         pipeline: generation → prediction → explanation gate → prescription
                             run_pipeline(N, seed) is the single implementation everything calls
  n_sweep.py                 sample-size sweep, 5 sizes × 20 seeds = 100 runs
  cost_sensitivity.py        frontier response to the quality-cost slope C1 across a threefold range
  weighting_coincidence.py   which of the four objective weightings actually select the same configuration
  make_fig1_framework.py     architecture diagram
  make_fig_pareto.py         frontier figure with per-seed non-dominance counts
  make_graphical_abstract.py graphical abstract

  *.csv                      stored outputs behind every interval reported in the paper
  sweep_run.log              console log of the sweep as run
  cost_sens.log              console log of the cost-structure sensitivity as run

figures/                     figures as they appear in the manuscript
```

Manuscript sources are not in this repository.

## The calibration protocol

A synthetic design space sampled uniformly over a hypercube contains configurations no manager would entertain, and a classifier separating plausible from implausible products will appear to perform well while learning nothing about the decisions a firm actually faces. Each attribute is therefore anchored to a published empirical distribution where one exists, and **flagged as a stated assumption where none does** — four of seven are anchored:

| Attribute | Distribution | Range | Calibration basis |
|---|---|---|---|
| Feature complexity | Categorical (0.35, 0.40, 0.25) | Low/Med/High | modelling assumption |
| Quality | 0.30 + 0.70·Beta(2.5, 2.0) | [0.30, 1.00] | market-screened; skewed to adequate |
| Price (USD) | quality-weighted, realised *r* ≈ 0.22 | [700, 2583] | meta-analytic *r* ≈ 0.27 |
| Development time (mo.) | uniform integer | [2, 9] | published cycle times |
| Usability | N(0.68, 0.15), clipped | [0.35, 0.95] | SUS norms |
| Marketing spend (k USD) | uniform | [50, 249] | **modelling assumption** |
| Sentiment | −0.7 + 1.4·Beta(6, 4) | [−0.7, 0.7] | mass toward the favourable end |

The logistic intercept and slope are set so that ≈42 % of simulated products fail, matching documented new-product failure rates. The unit-cost function and the schedule cap are **structural** stated assumptions — unlike the generator attributes they shape the feasible set itself — which is why `cost_sensitivity.py` exists.

The intent is not realism in the sense of matching any particular market, but a testbed whose properties are *known before* the artifact is evaluated in it.

## The attribution gate

An attribute's attribution is treated as **unresolved** when both conditions hold:

1. the permutation-importance interval `î ± 1.96·σ̂` covers zero — the sign of the contribution is not established; **and**
2. partial dependence over the attribute's observed range moves predicted acceptance by at least 0.05 — the attribute is not merely irrelevant.

The second condition is what separates an irrelevant attribute from an unresolved one; the two demand opposite responses. Where an attribute is unresolved the gate constrains it to its median observed level or above. **Both gated and ungated frontiers are computed and reported**, since withholding a recommendation is defensible only if the cost of withholding it is visible.

The gate is evaluated over the five non-categorical decision variables — price, duration, quality, usability, marketing spend — which is why verdicts are reported out of five rather than the six attributes the prescriptive stage treats as decisions.

## Benchmarks

All three strategies operate under the same gate, at matched evaluation budget, scored by the same fitted models and selected by the same scalarised rule:

- **the artifact** — enumeration of the gated space (3 × 10 × 8 × 5 × 4 × 4 = 19,200 configurations, of which 12,704 are feasible), Pareto filtering, selection by minimum *Z*
- **random search** — uniform draws from the same gated region at matched budget
- **practitioner heuristic** — modal complexity, every other attribute at its median observed value; design by prevailing convention, requiring no model at all

The advantage is decomposed rather than reported as a win rate. Structured search accounts for **8.8 %–13.9 %** of the artifact's advantage over design by convention; the remainder comes from having a fitted predictive model at all. A win rate would not distinguish a consistent margin from a material one.

## Citation

Please cite the archived release rather than the repository. `CITATION.cff` carries the metadata; the DOI will be added here once the first Zenodo release is minted.

## License

MIT — see [LICENSE](LICENSE).
