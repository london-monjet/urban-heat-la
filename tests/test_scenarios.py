import numpy as np
import pandas as pd
import pytest

import config
from scenario_math import (
    ACS_VARIABLES, AGE_65_PLUS, acs_metrics, acs_to_frame, apply_canopy_scenario, c_to_f_difference,
    percentile_rank, priority_score, quartile_table, summarize_by_tract, vulnerability_score,
)


def test_temp_conversion():
    assert c_to_f_difference(10) == pytest.approx(18.0)
    assert c_to_f_difference(-1.5) == pytest.approx(-2.7)


def test_canopy_points():
    new = apply_canopy_scenario([5.0, 20.0], [30.0, 30.0], delta=10, cap=40, max_impervious=90)
    assert list(new) == [15.0, 30.0]


def test_canopy_cap():
    new = apply_canopy_scenario([35.0], [10.0], delta=20, cap=40, max_impervious=90)
    assert new[0] == 40.0


def test_canopy_existing():
    new = apply_canopy_scenario([55.0], [10.0], delta=10, cap=40, max_impervious=90)
    assert new[0] == 55.0


def test_canopy_pavement():
    new = apply_canopy_scenario([2.0, 2.0], [95.0, 50.0], delta=10, cap=40, max_impervious=90)
    assert list(new) == [2.0, 12.0]


def test_percentile():
    r = percentile_rank([10, 30, 20, 40])
    assert list(r) == [0.25, 0.75, 0.5, 1.0]


def test_vulnerability():
    t = pd.DataFrame({
        "poverty_rate": [0.05, 0.35], "median_income": [150000, 30000], "pct_65_plus": [0.08, 0.20],
    })
    s = vulnerability_score(t)
    # ranks with two tracts are 0.5 (lower) and 1.0 (higher)
    assert s.iloc[1] == pytest.approx((1.0 + 0.5 + 1.0) / 3)   # poverty, low income (1 - 0.5), age
    assert s.iloc[0] == pytest.approx((0.5 + 0.0 + 0.5) / 3)


def test_vulnerability_inputs():
    t = pd.DataFrame({
        "poverty_rate": [0.1, 0.2, 0.3], "median_income": [np.nan, np.nan, 50000], "pct_65_plus": [np.nan, 0.1, 0.1],
    })
    s = vulnerability_score(t)
    assert np.isnan(s.iloc[0])          # only one input
    assert not np.isnan(s.iloc[1])      # two inputs


def test_priority_score():
    w = {"heat": 0.5, "vulnerability": 0.25, "benefit": 0.25}
    assert priority_score(1.0, 0.0, 0.0, w) == pytest.approx(0.5)
    assert priority_score(0.8, 0.4, 0.2, w) == pytest.approx(0.55)


def test_priority_weights():
    with pytest.raises(ValueError):
        priority_score(1, 1, 1, {"heat": 0.5, "vulnerability": 0.5, "benefit": 0.5})


def test_default_priority():
    assert sum(config.PRIORITY_WEIGHTS.values()) == pytest.approx(1.0)


def _fake_api_rows(values):
    header = ["NAME"] + ACS_VARIABLES + ["state", "county", "tract"]
    return [header, values]


def test_acs_parsing():
    row = ["Census Tract 1, Los Angeles County, California"] + ["10"] * len(ACS_VARIABLES) + ["06", "037", "101110"]
    frame = acs_to_frame(_fake_api_rows(row))
    assert frame.loc[0, "GEOID"] == "06037101110"
    row2 = list(row)
    row2[1 + ACS_VARIABLES.index("B19013_001E")] = "-666666666"   # the Census "no data" code
    assert np.isnan(acs_to_frame(_fake_api_rows(row2)).loc[0, "B19013_001E"])


def test_acs_rates():
    row = {"GEOID": "06037000100", "NAME": "x"}
    for code in ACS_VARIABLES:
        row[code] = 0.0
    row.update({"B17001_001E": 200.0, "B17001_002E": 50.0, "B03002_001E": 1000.0, "B03002_003E": 250.0,
                "B01001_001E": 1000.0, "B19013_001E": 60000.0, "B01003_001E": 1000.0})
    for code in AGE_65_PLUS:
        row[code] = 10.0                       # 12 cells x 10 = 120 people aged 65+
    m = acs_metrics(pd.DataFrame([row])).iloc[0]
    assert m["poverty_rate"] == pytest.approx(0.25)
    assert m["pct_people_of_color"] == pytest.approx(0.75)
    assert m["pct_65_plus"] == pytest.approx(0.12)


def test_empty_group():
    row = {"GEOID": "06037000100", "NAME": "x"}
    for code in ACS_VARIABLES:
        row[code] = 0.0
    m = acs_metrics(pd.DataFrame([row])).iloc[0]
    assert np.isnan(m["poverty_rate"])


def test_tract_summary():
    cells = pd.DataFrame({"tract_geoid": ["A", "A", "A", "B"], "lst_c": [30.0, 32.0, 34.0, 40.0]})
    out = summarize_by_tract(cells, ["lst_c"]).set_index("GEOID")
    assert out.loc["A", "n_cells"] == 3
    assert out.loc["A", "lst_c"] == pytest.approx(32.0)
    assert out.loc["B", "lst_c"] == pytest.approx(40.0)


def test_quartile_table():
    t = pd.DataFrame({"income": np.arange(1, 9), "lst_c": [40, 40, 38, 38, 36, 36, 34, 34]})
    q = quartile_table(t, "income", ["lst_c"])
    assert list(q["n_tracts"]) == [2, 2, 2, 2]
    assert q["lst_c"].iloc[0] == 40
    assert q["lst_c"].iloc[3] == 34


def test_quartile_table_repeats():
    t = pd.DataFrame({"share": [0.1] * 8, "lst_c": np.arange(8.0)})
    q = quartile_table(t, "share", ["lst_c"])
    assert list(q["n_tracts"]) == [2, 2, 2, 2]