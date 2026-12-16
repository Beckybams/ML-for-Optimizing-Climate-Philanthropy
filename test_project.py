import itertools
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from climate_philanthropy.__main__ import parser, run
from climate_philanthropy.data import (FEATURES, TARGET, assert_disjoint,
                                      generate_synthetic_projects, validate_projects)
from climate_philanthropy.model import train_and_evaluate
from climate_philanthropy.optimization import select_portfolio


def candidates(costs, regions=None, risks=None):
    n = len(costs)
    return pd.DataFrame({"cost_usd": costs, "region": regions or ["A"] * n,
                         "risk_score": risks or [0.] * n})


class OptimizerTests(unittest.TestCase):
    def test_does_not_round_cost_down(self):
        data = candidates([9900, 9900])
        selected = select_portfolio(data, [10, 12], 10000)
        self.assertEqual(list(selected), [False, True])
        self.assertLessEqual(data.loc[selected, "cost_usd"].sum(), 10000)

    def test_sub_cent_conservative(self):
        data = candidates([2.001, 2.001])
        selected = select_portfolio(data, [10, 11], 4.001)
        self.assertEqual(int(selected.sum()), 1)

    def test_small_zero_budget_and_unaffordable(self):
        data = candidates([3000, 3001])
        self.assertFalse(select_portfolio(data, [50, 60], 0).any())
        self.assertEqual(list(select_portfolio(data, [50, 60], 3000)), [True, False])
        self.assertFalse(select_portfolio(data, [50, 60], 2999).any())

    def test_exact_optimum_against_bruteforce(self):
        rng = np.random.default_rng(123)
        for _ in range(12):
            cost = rng.integers(1, 20, size=8)
            val = rng.integers(1, 100, size=8)
            budget = 30
            chosen = select_portfolio(candidates(list(cost)), val, budget)
            best = max(sum(val[i] for i in range(8) if subset[i])
                       for subset in itertools.product([False, True], repeat=8)
                       if sum(cost[i] for i in range(8) if subset[i]) <= budget)
            self.assertEqual(val[chosen].sum(), best)
            self.assertLessEqual(cost[chosen].sum(), budget)

    def test_policy_constraints(self):
        data = candidates([4, 4, 4, 4], ["A", "A", "B", "C"], [0., .9, 0., 0.])
        chosen = select_portfolio(data, [11, 100, 9, 12], 12, max_risk=.5,
                                  max_region_budget_share=.5, priority_regions=["B"],
                                  min_priority_spend_share=.5)
        self.assertEqual(list(chosen), [False, False, True, True])

    def test_time_constraint(self):
        data = candidates([4, 4])
        data["time_to_impact_years"] = [5, 1]
        selected = select_portfolio(data, [100, 1], 4, max_years=2)
        self.assertEqual(list(selected), [False, True])

    def test_negative_budget_rejected(self):
        with self.assertRaises(ValueError):
            select_portfolio(candidates([1]), [1], -1)

    def test_invalid_value_rejected(self):
        with self.assertRaises(ValueError):
            select_portfolio(candidates([1]), [np.nan], 1)


class DataAndModelTests(unittest.TestCase):
    def test_reproducible_and_disjoint(self):
        a = generate_synthetic_projects(20, 1, "H")
        pd.testing.assert_frame_equal(a, generate_synthetic_projects(20, 1, "H"))
        b = generate_synthetic_projects(20, 2, "C")
        assert_disjoint(a, b)
        with self.assertRaises(ValueError):
            assert_disjoint(a, a)

    def test_missing_and_duplicate_rejected(self):
        data = generate_synthetic_projects(10)
        with self.assertRaises(ValueError):
            validate_projects(data.drop(columns="cost_usd"), True)
        with self.assertRaises(ValueError):
            validate_projects(pd.concat([data, data]), True)

    def test_unseen_categories_and_unlabeled_candidates(self):
        history = validate_projects(generate_synthetic_projects(80), True)
        model, scores, n_train, n_calibration, n_test, radius = train_and_evaluate(history)
        sample = generate_synthetic_projects(4, 43, "C").drop(columns=TARGET)
        sample["region"] = "New Region"
        sample["sector"] = "New Sector"
        sample = validate_projects(sample)
        self.assertEqual(model.predict(sample[FEATURES]).shape, (4,))
        self.assertEqual(n_train + n_calibration + n_test, 80)
        self.assertGreaterEqual(radius, 0.)
        self.assertIn("mean_baseline", scores)

    def test_end_to_end_exports_and_realized_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = parser().parse_args(["--n-history", "80", "--n-candidates", "20",
                                        "--budget", "500000", "--output", str(path)])
            results = run(args)
            self.assertLessEqual(results["model_portfolio"]["cost_usd"], 500000)
            self.assertGreaterEqual(results["portfolio_regret_tco2e"], 0)
            for name in ["candidate_predictions.csv", "selected_portfolio.csv",
                         "selected_portfolio.xlsx", "metrics.json", "impact_model.joblib"]:
                self.assertTrue((path / name).is_file())
            loaded = joblib.load(path / "impact_model.joblib")
            self.assertTrue(hasattr(loaded, "predict"))

    def test_csv_unlabeled_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            generate_synthetic_projects(50, 7, "H").to_csv(path / "history.csv", index=False)
            generate_synthetic_projects(8, 8, "C").drop(columns=TARGET).to_csv(path / "candidates.csv", index=False)
            args = parser().parse_args(["--historical", str(path / "history.csv"),
                                        "--candidates", str(path / "candidates.csv"),
                                        "--output", str(path / "output")])
            results = run(args)
            self.assertNotIn("portfolio_regret_tco2e", results)
            self.assertNotIn("realized_impact_tco2e", results["model_portfolio"])


if __name__ == "__main__":
    unittest.main()
