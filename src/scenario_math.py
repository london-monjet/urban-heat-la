"""Scenario, scoring and Census helpers """

import numpy as np
import pandas as pd

import config

# ACS 5-year variables from the Census API
ACS_NAMED = {
    "B01003_001E": "population",
    "B19013_001E": "median_income",
    "B17001_001E": "poverty_universe",
    "B17001_002E": "below_poverty",
    "B03002_001E": "race_total",
    "B03002_003E": "white_non_hispanic",
    "B01001_001E": "age_total",
}
AGE_65_PLUS = [f"B01001_{i:03d}E" for i in list(range(20, 26)) + list(range(44, 50))]
ACS_VARIABLES = list(ACS_NAMED) + AGE_65_PLUS

#Not available values 
CENSUS_MISSING_BELOW = -100000


def c_to_f_difference(delta_c):
    """Convert a temperature DIFFERENCE from deg C to deg F"""

    return delta_c * 1.8


def apply_canopy_scenario(canopy, impervious, delta, cap, max_impervious):
    """Add `delta` percentage points of canopy where there is room.

    Cells that are already at or above the cap, or that are almost entirely paved or roofed,
    are left alone. Canopy is never reduced."""

    canopy = np.asarray(canopy, dtype="float64")
    impervious = np.asarray(impervious, dtype="float64")
    plantable = impervious < max_impervious
    raised = np.minimum(canopy + delta, cap)
    return np.where(plantable, np.maximum(canopy, raised), canopy)


def percentile_rank(values):
    """0 to 1: where each value sits among all the others. The largest value gets 1."""

    return pd.Series(values).rank(pct=True, method="average")


def acs_to_frame(rows):
    """Turn the Census API's list-of-lists JSON into a table with an 11-digit GEOID"""

    header, body = rows[0], rows[1:]
    raw = pd.DataFrame(body, columns=header)
    out = pd.DataFrame({"GEOID": raw["state"] + raw["county"] + raw["tract"], "NAME": raw["NAME"]})
    for code in ACS_VARIABLES:
        values = pd.to_numeric(raw[code], errors="coerce")
        out[code] = values.where(values > CENSUS_MISSING_BELOW)
    return out


def acs_metrics(acs):
    """Rates per tract from the ACS counts. A rate is empty when its group is empty."""

    out = pd.DataFrame({"GEOID": acs["GEOID"], "NAME": acs["NAME"]})
    for code, name in ACS_NAMED.items():
        out[name] = acs[code]
    out["poverty_rate"] = out["below_poverty"] / out["poverty_universe"].replace(0, np.nan)
    out["pct_people_of_color"] = 1 - out["white_non_hispanic"] / out["race_total"].replace(0, np.nan)
    out["pct_65_plus"] = acs[AGE_65_PLUS].sum(axis=1, min_count=len(AGE_65_PLUS)) / out["age_total"].replace(0, np.nan)
    keep = ["GEOID", "NAME", "population", "median_income", "poverty_rate", "pct_people_of_color", "pct_65_plus"]
    return out[keep]


def vulnerability_score(tracts):
    """Average percentile of: poverty rate (high is worse), median income (low is worse), share age 65+.

    A tract needs at least two of the three inputs to get a score. """

    parts = pd.DataFrame({
        "poverty": percentile_rank(tracts["poverty_rate"]),
        "income": 1 - percentile_rank(tracts["median_income"]),
        "age": percentile_rank(tracts["pct_65_plus"]),
    })
    parts.index = tracts.index
    score = parts.mean(axis=1, skipna=True)
    score[parts.notna().sum(axis=1) < 2] = np.nan
    return score


def priority_score(heat_pct, vulnerability_pct, benefit_pct, weights):
    """Weighted average of three 0-to-1 percentiles. The weights must add up to 1."""

    total = weights["heat"] + weights["vulnerability"] + weights["benefit"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"PRIORITY_WEIGHTS must add up to 1 (they add up to {total}).")
    return (weights["heat"] * heat_pct
            + weights["vulnerability"] * vulnerability_pct
            + weights["benefit"] * benefit_pct)


def summarize_by_tract(cells, mean_columns):
    """One row per tract: how many cells it has, plus the average of each listed column."""
    
    grouped = cells.groupby("tract_geoid")
    out = grouped[mean_columns].mean()
    out.insert(0, "n_cells", grouped.size())
    return out.reset_index().rename(columns={"tract_geoid": "GEOID"})


def quartile_table(tracts, group_col, value_cols):
    """Average of each value column within quartiles of group_col (Q1 = lowest quarter of tracts)."""
    valid = tracts.dropna(subset=[group_col])
    # rank(method="first") breaks ties, so four equal-sized groups always exist, even with repeated values
    quartile = pd.qcut(valid[group_col].rank(method="first"), 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    table = valid.groupby(quartile, observed=True)[value_cols].mean()
    table.insert(0, "n_tracts", valid.groupby(quartile, observed=True).size())
    return table