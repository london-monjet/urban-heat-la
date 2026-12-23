"""Landsat formulas and constants"""

import math

import config

KELVIN_TO_CELSIUS = 273.15

# QA_PIXEL bits masked  = fill, dilated cloud, cirrus, cloud, cloud shadow.
# Water and snow not masked
INVALID_QA_BITS = (0, 1, 2, 3, 4)
INVALID_QA_MASK = sum(1 << bit for bit in INVALID_QA_BITS)  # 0b11111 = 31

# Liang (2001) band albedo for Landsat 8/9
ALBEDO_WEIGHTS = {"blue": 0.356, "red": 0.130, "nir": 0.373, "swir1": 0.085, "swir2": 0.072}
ALBEDO_OFFSET = -0.0018

# Band order of the raster 
BANDS = ["lst_c", "ndvi", "albedo", "n_obs", "valid_frac"]
NODATA = -9999.0 #no data marker 


def st_to_celsius(dn):
    return dn * config.ST_SCALE + config.ST_OFFSET - KELVIN_TO_CELSIUS


def sr_to_reflectance(dn):
    return dn * config.SR_SCALE + config.SR_OFFSET


def is_clear(qa):
    return (int(qa) & INVALID_QA_MASK) == 0


def ndvi(nir, red):
    total = nir + red
    if total == 0:
        return math.nan
    return (nir - red) / total


def albedo_liang(blue, red, nir, swir1, swir2):
    w = ALBEDO_WEIGHTS
    weighted = (
        w["blue"] * blue + w["red"] * red + w["nir"] * nir
        + w["swir1"] * swir1 + w["swir2"] * swir2
    )
    return weighted + ALBEDO_OFFSET