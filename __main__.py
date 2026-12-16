"""Command-line experiment and export of reproducible portfolio decisions."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import (FEATURES, TARGET, assert_disjoint, generate_synthetic_projects,
                   validate_projects)
from .model import regression_metrics, train_and_evaluate
from .optimization import select_portfolio


def portfolio_metrics(frame, selected, predicted, budget):
    cost = float(frame.loc[selected, "cost_usd"].sum())
    result = {
        "projects": int(selected.sum()),
        "cost_usd": round(cost, 2),
        "budget_utilization": cost / budget if budget else 0.,
        "predicted_impact_tco2e": float(predicted[selected].sum()),
    }
    if TARGET in frame:
        result["realized_impact_tco2e"] = float(frame.loc[selected, TARGET].sum())
    return result


def run(args):
    if bool(args.historical) != bool(args.candidates):
        raise ValueError("Supply both --historical and --candidates, or neither")
    if args.historical:
        historical = validate_projects(pd.read_csv(args.historical, dtype={"project_id": str}), True)
        candidates = validate_projects(pd.read_csv(args.candidates, dtype={"project_id": str}))
        mode = "user_supplied_unverified"
    else:
        historical = validate_projects(generate_synthetic_projects(args.n_history, args.seed, "H"), True)
        candidates = validate_projects(generate_synthetic_projects(args.n_candidates, args.seed + 1, "C"))
        mode = "synthetic_simulation"
    assert_disjoint(historical, candidates)
    model, scores, n_train, n_calibration, n_test, radius = train_and_evaluate(historical, args.seed)
    predicted = np.maximum(0., model.predict(candidates[FEATURES]))
    lower = np.maximum(0., predicted - radius) if radius is not None else None
    upper = predicted + radius if radius is not None else None
    if args.objective == "lower_bound" and lower is None:
        raise ValueError("Too few calibration projects for finite 90% intervals")
    objective = lower if args.objective == "lower_bound" else predicted
    rules = dict(max_risk=args.max_risk, max_region_budget_share=args.max_region_budget_share,
                 priority_regions=tuple(args.priority_region),
                 min_priority_spend_share=args.min_priority_spend_share, max_years=args.max_years)
    selected = select_portfolio(candidates, objective, args.budget, **rules)
    # Transparent planning heuristic: no learned model, same allocation constraints.
    heuristic = (candidates["baseline_emissions"] * candidates["expected_reduction_pct"] *
                 (1 - .7 * candidates["risk_score"])).to_numpy()
    heuristic_selection = select_portfolio(candidates, heuristic, args.budget, **rules)
    results = {
        "data_mode": mode,
        "seed": args.seed,
        "history_rows": len(historical),
        "training_rows": n_train,
        "calibration_rows": n_calibration,
        "holdout_rows": n_test,
        "interval_radius_tco2e": radius,
        "allocation_objective": args.objective,
        "candidate_rows": len(candidates),
        "budget_usd": args.budget,
        "constraints": rules,
        "holdout_metrics": scores,
        "model_portfolio": portfolio_metrics(candidates, selected, predicted, args.budget),
        "heuristic_portfolio": portfolio_metrics(candidates, heuristic_selection, predicted, args.budget),
    }
    if TARGET in candidates:
        actual = candidates[TARGET].to_numpy()
        oracle = select_portfolio(candidates, actual, args.budget, **rules)
        oracle_impact = float(actual[oracle].sum())
        actual_selected = float(actual[selected].sum())
        results["candidate_prediction_metrics"] = regression_metrics(actual, predicted)
        if radius is not None:
            results["candidate_prediction_metrics"]["interval_90pct_empirical_coverage"] = float(
                (np.abs(actual - predicted) <= radius).mean())
        results["oracle_portfolio"] = portfolio_metrics(candidates, oracle, predicted, args.budget)
        results["portfolio_regret_tco2e"] = max(0., oracle_impact - actual_selected)
        results["relative_regret"] = max(0., oracle_impact - actual_selected) / oracle_impact if oracle_impact else 0.
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    export = candidates[["project_id", *FEATURES]].copy()
    export["pred_realized_impact_tco2e"] = predicted
    if radius is not None:
        export["impact_interval_90pct_lower_tco2e"] = lower
        export["impact_interval_90pct_upper_tco2e"] = upper
    export["allocation_value_tco2e"] = objective
    export["pred_tco2e_per_100k"] = predicted / export["cost_usd"] * 100000
    export["selected"] = selected
    if TARGET in candidates:  # observed/simulated outcomes are for evaluation only
        export[TARGET] = candidates[TARGET]
    export = export.sort_values("pred_realized_impact_tco2e", ascending=False)
    portfolio = export[export["selected"]]
    export.to_csv(output / "candidate_predictions.csv", index=False)
    portfolio.to_csv(output / "selected_portfolio.csv", index=False)
    portfolio.to_excel(output / "selected_portfolio.xlsx", index=False)
    (output / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    joblib.dump(model, output / "impact_model.joblib")
    print(json.dumps(results, indent=2, allow_nan=False))
    print(f"Results written to {output}")
    return results


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical", type=Path, help="Historical labeled projects CSV")
    p.add_argument("--candidates", type=Path, help="Disjoint candidate projects CSV; target optional")
    p.add_argument("--n-history", type=int, default=1500)
    p.add_argument("--n-candidates", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--budget", type=float, default=5_000_000)
    p.add_argument("--max-risk", type=float, default=1.)
    p.add_argument("--max-region-budget-share", type=float, default=1.)
    p.add_argument("--priority-region", action="append", default=[])
    p.add_argument("--min-priority-spend-share", type=float, default=0.)
    p.add_argument("--max-years", type=float, help="Exclude projects with longer estimated time to impact")
    p.add_argument("--objective", choices=["expected", "lower_bound"], default="expected",
                   help="Optimize mean impact predictions or a conservative individual lower bound")
    p.add_argument("--output", type=Path, default=Path("results"))
    return p


if __name__ == "__main__":
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, RuntimeError) as exc:
        p.error(str(exc))
