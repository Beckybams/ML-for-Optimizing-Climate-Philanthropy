"""Synthetic examples and explicit validation for project-level data."""
import numpy as np
import pandas as pd

NUMERIC = [
    "cost_usd", "baseline_emissions", "expected_reduction_pct",
    "risk_score", "co_benefits_score", "org_capacity", "time_to_impact_years",
]
CATEGORICAL = ["region", "sector"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "realized_impact_tco2e"
REGIONS = {
    "Sub-Saharan Africa": .9, "South Asia": .85, "Southeast Asia": .9,
    "Latin America": 1., "Europe": 1.6, "North America": 1.8,
}
SECTORS = {
    "renewables": 500000, "cookstoves": 20000, "reforestation": 80000,
    "efficient_irrigation": 120000, "waste_management": 250000, "policy": 100000,
}


def generate_synthetic_projects(n_projects=1500, seed=42, prefix="H"):
    """Generate hypothetical, not observed or causally validated, outcomes."""
    if n_projects <= 0:
        raise ValueError("n_projects must be positive")
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_projects):
        region = rng.choice(list(REGIONS))
        sector = rng.choice(list(SECTORS))
        cost = round(float(rng.lognormal(np.log(SECTORS[sector] * REGIONS[region]), .6)), 2)
        baseline = rng.uniform(100, 100000)
        reduction = np.clip(rng.beta(2, 5) + (.05 if sector == "reforestation" else 0), .01, .95)
        risk, co_benefit, capacity = rng.beta(2, 2), rng.beta(2, 3), rng.beta(3, 2)
        years = rng.integers(1, 6)
        effectiveness = 1000 / (1000 + np.sqrt(cost)) + rng.normal(0, .01)
        # Simulated cumulative mitigation over a common accounting horizon.
        # Timing and co-benefits are separate descriptors, not carbon effects.
        impact = max(0., baseline * reduction * (1 - .7 * risk) *
                     (.5 + capacity) * effectiveness * rng.lognormal(0, .3))
        rows.append([f"{prefix}{i:05d}", region, sector, cost, baseline, reduction,
                     risk, co_benefit, capacity, years, impact])
    return pd.DataFrame(rows, columns=["project_id", *CATEGORICAL, *NUMERIC, TARGET])


def validate_projects(frame, require_target=False):
    """Return a normalized copy; reject missing/invalid values and duplicate IDs."""
    required = ["project_id", *FEATURES] + ([TARGET] if require_target else [])
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Project input must contain at least one row")
    df = frame.copy()
    for col in ["project_id", *CATEGORICAL]:
        if df[col].isna().any():
            raise ValueError(f"{col} contains missing values")
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any():
            raise ValueError(f"{col} contains empty values")
    if df["project_id"].duplicated().any():
        raise ValueError("project_id must be unique")
    for col in NUMERIC + ([TARGET] if TARGET in df else []):
        df[col] = pd.to_numeric(df[col], errors="raise")
        if not np.isfinite(df[col]).all() or (df[col] < 0).any():
            raise ValueError(f"{col} must contain finite nonnegative numbers")
    if (df["cost_usd"] <= 0).any():
        raise ValueError("cost_usd must be positive")
    for col in ["expected_reduction_pct", "risk_score", "co_benefits_score", "org_capacity"]:
        if (df[col] > 1).any():
            raise ValueError(f"{col} must lie in [0, 1]")
    return df


def assert_disjoint(historical, candidates):
    overlap = set(historical["project_id"]) & set(candidates["project_id"])
    if overlap:
        raise ValueError("Candidate IDs overlap historical training/evaluation projects")
