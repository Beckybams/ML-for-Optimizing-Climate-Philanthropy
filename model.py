"""Preprocessing fitted on training data only; baseline and holdout metrics."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET


def pipeline(estimator):
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def regression_metrics(actual, predicted):
    return {
        "mae_tco2e": float(mean_absolute_error(actual, predicted)),
        "rmse_tco2e": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
    }


def train_and_evaluate(historical, seed=42):
    if len(historical) < 10:
        raise ValueError("At least 10 historical projects are required for this demo")
    development, test = train_test_split(historical, test_size=.2, random_state=seed)
    train, calibration = train_test_split(development, test_size=.25, random_state=seed + 1)
    estimators = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "ridge_baseline": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=seed, n_jobs=-1),
    }
    scores = {}
    models = {}
    for name, estimator in estimators.items():
        fitted = pipeline(estimator).fit(train[FEATURES], train[TARGET])
        prediction = np.maximum(0., fitted.predict(test[FEATURES]))
        scores[name] = regression_metrics(test[TARGET], prediction)
        models[name] = fitted
    model = models["random_forest"]
    residuals = np.abs(calibration[TARGET].to_numpy() -
                       np.maximum(0., model.predict(calibration[FEATURES])))
    # Split-conformal 90% marginal interval. If fewer than 9 calibration
    # rows, a finite distribution-free bound cannot be calculated.
    rank = int(np.ceil((len(residuals) + 1) * .9))
    radius = float(np.sort(residuals)[rank - 1]) if rank <= len(residuals) else None
    test_prediction = np.maximum(0., model.predict(test[FEATURES]))
    if radius is not None:
        scores["random_forest"]["interval_90pct_empirical_coverage"] = float(
            (np.abs(test[TARGET].to_numpy() - test_prediction) <= radius).mean())
    return model, scores, len(train), len(calibration), len(test), radius
