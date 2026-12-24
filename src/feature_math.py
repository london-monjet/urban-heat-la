"""Feature helpers"""

import numpy as np
from scipy import ndimage

import config

# Raster band order for the feature download
FEATURE_BANDS = ["impervious", "tree_canopy", "elevation", "slope", "ocean_frac"]
NODATA = -9999.0

# Direction of temperature effect
# +1 means "more of this is hotter", -1 means "more of this is cooler".
EXPECTED_SIGNS = {
    "impervious": +1,
    "tree_canopy": -1,
    "ndvi": -1,
    "elevation": -1,
    "dist_coast_km": +1,
}


def coast_distance_km(ocean_mask, cell_size_m):
    """Distance from every cell to the nearest ocean cell, in kilometers. 
    ocean_mask is a True/False array (True = ocean) """

    ocean_mask = np.asarray(ocean_mask, dtype=bool)
    if not ocean_mask.any():
        return np.full(ocean_mask.shape, np.nan)
    # distance_transform_edt measures the distance to the nearest 0, so land = 1 and ocean = 0
    cells = ndimage.distance_transform_edt(~ocean_mask)
    return cells * cell_size_m / 1000.0


def block_ids(x, y, block_size_m):
    """Label each point with the size square block it sits in."""
    
    bx = np.floor(np.asarray(x, dtype="float64") / block_size_m).astype("int64")
    by = np.floor(np.asarray(y, dtype="float64") / block_size_m).astype("int64")
    return [f"{i}_{j}" for i, j in zip(bx, by)]


def sign_check(correlations):
    """Compare each feature's correlation with temperature to the expected direction.
    True (as expected), False (opposite), None (not in the list). """

    out = {}
    for name, r in correlations.items():
        expected = EXPECTED_SIGNS.get(name)
        if expected is None or r != r:  # r != r is True only for NaN
            out[name] = None
        else:
            out[name] = (r > 0) == (expected > 0)
    return out