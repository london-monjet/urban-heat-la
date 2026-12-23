import math

import pytest

import config
from landsat_math import (
    ALBEDO_WEIGHTS, BANDS, INVALID_QA_MASK, NODATA,
    albedo_liang, is_clear, ndvi, sr_to_reflectance, st_to_celsius,
)


def test_thermal_conversion():
    # 45000 * 0.00341802 + 149.0 = 302.8109 K, minus 273.15 = 29.6609 C
    assert st_to_celsius(45000) == pytest.approx(29.6609, abs=1e-3)


def test_higher_counts():
    assert st_to_celsius(46000) > st_to_celsius(45000)


def test_reflectance_conversion():
    # 10000 * 0.0000275 - 0.2 = 0.075
    assert sr_to_reflectance(10000) == pytest.approx(0.075, abs=1e-9)


def test_usgs_scale():
    assert config.ST_SCALE == 0.00341802
    assert config.ST_OFFSET == 149.0
    assert config.SR_SCALE == 0.0000275
    assert config.SR_OFFSET == -0.2


CLEAR = 1 << 6  # only the "clear" flag is on


def test_clear_pixel():
    assert is_clear(CLEAR)


@pytest.mark.parametrize("bit", [0, 1, 2, 3, 4])
def test_pixel_flag(bit):
    assert not is_clear(CLEAR | (1 << bit))


def test_ws_flags():
    assert is_clear(CLEAR | (1 << 7))  # water
    assert is_clear(CLEAR | (1 << 5))  # snow


def test_bad_mask():
    assert INVALID_QA_MASK == 0b11111 == 31


def test_nvdi_vegetation():
    assert ndvi(0.5, 0.1) == pytest.approx(2 / 3)


def test_vegetation():
    assert ndvi(0.5, 0.1) > ndvi(0.2, 0.18)


def test_ndvi_nolight():
    assert math.isnan(ndvi(0.0, 0.0))


def test_albedo():
    # 0.2 * 1.016 - 0.0018 = 0.2014
    assert albedo_liang(0.2, 0.2, 0.2, 0.2, 0.2) == pytest.approx(0.2014, abs=1e-9)


def test_albedo_weights():
    assert sum(ALBEDO_WEIGHTS.values()) == pytest.approx(1.016)


def test_bands():
    assert BANDS == ["lst_c", "ndvi", "albedo", "n_obs", "valid_frac"]
    assert NODATA < -1000