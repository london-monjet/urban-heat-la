import math

import numpy as np
import pytest

from feature_math import FEATURE_BANDS, NODATA, block_ids, coast_distance_km, sign_check


def test_coast_distance():
    # Ocean in the left column of a 3 x 5 grid. Column 3 is 3 cells away = 3 * 90 m = 0.27 km.
    ocean = np.zeros((3, 5), dtype=bool)
    ocean[:, 0] = True
    d = coast_distance_km(ocean, 90)
    assert d[1, 3] == pytest.approx(0.27)
    assert d[1, 0] == 0.0


def test_coast_line():
    # One ocean cell in a corner. The opposite corner of a 4 x 4 grid is 3 across and 3 down.
    ocean = np.zeros((4, 4), dtype=bool)
    ocean[0, 0] = True
    d = coast_distance_km(ocean, 100)
    assert d[3, 3] == pytest.approx(math.sqrt(18) * 0.1)


def test_coast_nan():
    d = coast_distance_km(np.zeros((2, 2), dtype=bool), 90)
    assert np.isnan(d).all()


def test_block():
    ids = block_ids([100, 1900, 2100], [100, 1900, 100], 2000)
    assert ids[0] == ids[1]
    assert ids[0] != ids[2]


def test_block_coords():
    ids = block_ids([-1, 1], [0, 0], 2000)
    assert ids[0] == "-1_0"
    assert ids[1] == "0_0"


def test_sign_check():
    result = sign_check({"impervious": 0.6, "tree_canopy": 0.3, "slope": 0.1, "ndvi": float("nan")})
    assert result["impervious"] is True       # more pavement, hotter: as expected
    assert result["tree_canopy"] is False     # more canopy but hotter: suspicious
    assert result["slope"] is None            # no expected direction
    assert result["ndvi"] is None             # not a number


def test_feature_bands():
    assert FEATURE_BANDS == ["impervious", "tree_canopy", "elevation", "slope", "ocean_frac"]
    assert NODATA < -1000