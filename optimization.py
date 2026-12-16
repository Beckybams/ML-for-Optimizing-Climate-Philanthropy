"""Binary portfolio allocation with integer-cent accounting and optional policy rules."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def cents(amount, rounding):
    value = Decimal(str(amount))
    if not value.is_finite() or value < 0:
        raise ValueError("Money amounts must be finite and nonnegative")
    return int((value * 100).to_integral_value(rounding=rounding))


def select_portfolio(candidates, values, budget_usd, *, max_risk=1.,
                     max_region_budget_share=1., priority_regions=(),
                     min_priority_spend_share=0., max_years=None):
    """Maximize additive predicted impact subject to a conservative cent budget.

    Costs round up, budget rounds down. Priority share is of selected spending;
    regional caps are shares of the total available budget. Empty is feasible.
    """
    for name, val in [("max_risk", max_risk),
                      ("max_region_budget_share", max_region_budget_share),
                      ("min_priority_spend_share", min_priority_spend_share)]:
        if not np.isfinite(val) or not 0 <= val <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if min_priority_spend_share and not priority_regions:
        raise ValueError("Specify at least one priority region for the minimum spending share")
    if max_years is not None and (not np.isfinite(max_years) or max_years < 0):
        raise ValueError("max_years must be finite and nonnegative")
    budget = cents(budget_usd, ROUND_FLOOR)
    costs = [cents(x, ROUND_CEILING) for x in candidates["cost_usd"]]
    values = np.asarray(values, dtype=float)
    n = len(candidates)
    if values.shape != (n,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected one finite nonnegative value per candidate")
    if any(cost <= 0 for cost in costs):
        raise ValueError("Project costs must be positive")
    if not n or not budget:
        return np.zeros(n, dtype=bool)
    # IEEE-754 solver input represents whole cents exactly in this range.
    if max([budget, *costs]) > 10**12:
        raise ValueError("Demo supports individual costs and budgets up to $10 billion")
    cost = np.array(costs, dtype=float)
    region = candidates["region"].to_numpy()
    allowed = (candidates["risk_score"].to_numpy() <= max_risk) & (cost <= budget)
    if max_years is not None:
        allowed &= candidates["time_to_impact_years"].to_numpy() <= max_years
    if not np.any(allowed) or not np.any(values[allowed] > 0):
        return np.zeros(n, dtype=bool)
    rows, upper = [cost], [budget]
    if max_region_budget_share < 1:
        cap = int((Decimal(budget) * Decimal(str(max_region_budget_share))).to_integral_value(rounding=ROUND_FLOOR))
        for r in sorted(set(region)):
            rows.append(cost * (region == r))
            upper.append(cap)
    if min_priority_spend_share:
        priority = np.isin(region, list(priority_regions))
        rows.append(cost * (min_priority_spend_share - priority.astype(float)))
        upper.append(0.)
    result = milp(
        c=-values, integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), allowed.astype(float)),
        constraints=LinearConstraint(np.vstack(rows), -np.inf, np.asarray(upper)),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"Portfolio optimization did not reach an optimum: {result.message}")
    if np.any(np.abs(result.x - np.rint(result.x)) > 1e-5):
        raise RuntimeError("Solver returned non-binary decision values")
    selected = result.x > .5
    # Independently certify feasibility in integer cents, not solver tolerances.
    spend = sum(c for c, s in zip(costs, selected) if s)
    if spend > budget or np.any(selected & ~allowed):
        raise RuntimeError("Solver returned an infeasible portfolio")
    if max_region_budget_share < 1:
        for r in set(region):
            if sum(c for c, s, reg in zip(costs, selected, region) if s and reg == r) > cap:
                raise RuntimeError("Regional budget cap violated")
    if min_priority_spend_share:
        pspend = sum(c for c, s, reg in zip(costs, selected, region) if s and reg in priority_regions)
        if Decimal(pspend) < Decimal(spend) * Decimal(str(min_priority_spend_share)):
            raise RuntimeError("Priority spending share violated")
    return selected
