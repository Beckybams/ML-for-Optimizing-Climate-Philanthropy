# ML for Optimizing Climate Philanthropy

**Research and educational prototype — not a validated grant recommendation system.**

Predict project-level mitigation outcomes with a Random Forest, then select a
binary grant portfolio that maximizes predicted impact subject to a strict
funding budget. The project separates historical, calibration, test and
candidate data, compares simple baselines, reports uncertainty and compares
funding decisions with a transparent heuristic.

## Quick start

Python 3.12 is the tested environment. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m climate_philanthropy --budget 5000000
```

The last command generates 1,500 simulated historical projects (900 training,
300 calibration, 300 holdout) and 200 independent simulated candidates.
It writes the following files in `results/`:

- `metrics.json`: model and decision-level metrics, data mode, seed and policy settings.
- `candidate_predictions.csv`: all candidate estimates, individual prediction intervals,
  predicted impact per $100,000 and selected status.
- `selected_portfolio.csv` and `selected_portfolio.xlsx`: funded candidates.
- `impact_model.joblib`: the fitted preprocessing/model pipeline (load trusted files only).

An independent seed and distinct project ID prefix are used for synthetic
candidates. The candidate outcomes are reserved for evaluation and never used
as inputs to prediction or allocation. Historical preprocessing is fitted only
on the training partition and handles previously unseen categories.

## Real or external data

Supply two CSVs with disjoint project IDs:

```bash
python -m climate_philanthropy --historical historical.csv --candidates proposed.csv --budget 5000000
```

The project validates required columns, uniqueness, numeric ranges, and
cross-file ID overlap. It cannot determine whether two IDs refer to the same
organization/project, whether inputs were available before funding, or whether
external data represents credible climate outcomes. Check these conditions
before use. The random holdout is suitable for the demo; replace it with
time-based, donor/organization-grouped, or geographic holdouts as appropriate
for external data. User-supplied data is labeled unverified in the output.

| Column | Meaning |
| --- | --- |
| project_id | Unique project identifier across both files |
| region, sector | Nonempty categorical descriptors |
| cost_usd | Positive requested grant cost in USD (not total project cost unless the full grant funds it) |
| baseline_emissions | Nonnegative baseline tCO2e over a consistent accounting horizon |
| expected_reduction_pct | Pre-funding estimate of reduction fraction, 0–1 |
| risk_score | Pre-funding risk, 0–1; larger indicates greater risk |
| co_benefits_score | Pre-funding co-benefit descriptor, 0–1 |
| org_capacity | Pre-funding capacity descriptor, 0–1 |
| time_to_impact_years | Nonnegative estimated years to impact |
| realized_impact_tco2e | Nonnegative measured/estimated outcome over the same horizon; required for historical data, optional for candidates |

Use a common emissions accounting methodology and horizon. For candidate
ranking, the target should ideally represent **additional mitigation attributable
to the grant compared with a no-grant counterfactual**, not total project
emissions reductions. The demo does not establish additionality.

The original `ML_for_Optimizing_Climate_Philanthropy.xlsx` is preserved unchanged
for reference. Its 100 records are donor-level examples with donation amount,
cause, impact score, admin cost and expected CO2 reduction. Its schema and
expected-impact field do not establish labeled, realized project outcomes;
the model intentionally does not train on it.

## Allocation rules

The mixed-integer solver maximizes the sum of selected project values with
each project selected at most once. Grant costs round **up** to integer cents;
the available budget rounds **down**. The returned portfolio is independently
checked against the original constraint in cents. The model assumes
all-or-nothing funding, positive costs and additive impacts. A smaller
budget or restrictive policy can result in an empty portfolio.

The following optional rules are disabled by default because preferred risk
and equity criteria must be chosen by the funder, not inferred by the model:

```bash
python -m climate_philanthropy --budget 5000000 --max-risk 0.65 --max-years 4 --max-region-budget-share 0.5 --priority-region "Sub-Saharan Africa" --min-priority-spend-share 0.25 --objective lower_bound
```

- `--max-risk`: exclude projects above a risk threshold.
- `--max-years`: exclude projects with longer estimated time-to-impact.
- `--max-region-budget-share`: maximum share of the **total available budget**
  assigned to any single region.
- `--priority-region` / `--min-priority-spend-share`: minimum share of the
  **selected portfolio's spending** assigned to one or more named regions.
  Repeat the region flag to include several. Empty spending remains feasible.
- `--objective lower_bound`: use the nonnegative lower bound of the individual
  90% split-conformal interval instead of the mean prediction.

Risk scores, regional caps and priority-region choices do not establish equity.
Discuss constraints with affected communities and domain experts.

## Reproducible synthetic experiment

A local run with the pinned dependencies and default seed produced the
following illustrative results (rounded):

| Holdout model | MAE (tCO2e) | RMSE (tCO2e) | R² |
| --- | ---: | ---: | ---: |
| Mean baseline | 6,126 | 8,335 | -0.002 |
| Ridge baseline | 2,943 | 4,398 | 0.721 |
| Random Forest | 2,351 | 3,921 | 0.778 |

The model portfolio selected 65 projects costing **$4,996,751.77** against the
$5,000,000 budget, with approximately 991,844 predicted tCO2e and 990,338
simulated realized tCO2e. The transparent heuristic achieved 956,918 simulated
tCO2e under the same constraints. The oracle (using the known simulated
outcomes, unavailable in real-time selection) achieved 1,043,363 tCO2e.
Relative regret against that oracle was 5.08%.

The nominal 90% individual prediction interval had 87.7% empirical holdout
coverage and 85% coverage on the 200 independent simulated candidates.
Coverage is not guaranteed for any particular region, under distribution
shift, or after selecting projects based on their predictions. These are
marginal project-level intervals, not a portfolio-level confidence interval.

See `examples/` for the metrics and portfolio CSV from this run.
Results can differ slightly across numerical environments.

## Limitations and next steps

- Synthetic targets are constructed from a known formula and random noise,
  not evidence that grants caused real climate outcomes. The demo cannot
  quantify actual philanthropic additionality without credible counterfactual
  data and domain-specific assessment.
- Costs and outcomes do not model overlapping projects, double counting,
  dependencies, partial funding, multi-year cash flow, or correlated risks.
- The objective is mitigation in tCO2e; adaptation and resilience should have
  separate validated outcomes and objectives rather than arbitrary conversion
  into carbon units. Co-benefits and timing are descriptive in the generator.
- An independently curated longitudinal project dataset, leakage-safe
  grouped or temporal validation, uncertainty calibration under distribution
  shift, and stakeholder-defined equity constraints are required before real
  allocation decisions.
- The original README listed MIT licensing without a LICENSE file. The
  maintainer should confirm the license and add the appropriate license text
  and copyright attribution; this update does not presume new licensing terms.

## Structure

```text
climate_philanthropy/
  data.py          # simulation, feature schema and validation
  model.py         # fitted preprocessing, baselines and interval calibration
  optimization.py  # integer-cent binary optimization and policy checks
  __main__.py      # command-line experiment and exports
tests/             # automated regression and end-to-end tests
examples/          # reproducible simulated metrics and portfolio
.github/workflows/ # continuous-integration test workflow
```
