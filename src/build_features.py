"""The features that might explain heat on the grid.

Earth Engine averages impervious surface, tree canopy, elevation, slope and ocean share
into 90 m cells. Raster is downloaded, distance to the ocean locally is calculated,
everything is joined totemperatures. """

import json

import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

import config
import feature_math as fm
from build_lst import download_geotiff
from ee_utils import init_earth_engine

PROC_DIR = config.ROOT / "data" / "processed"
INTERIM_DIR = config.ROOT / "data" / "interim"
FIG_DIR = config.ROOT / "outputs" / "figures"

FEATURES = ["impervious", "tree_canopy", "ndvi", "albedo", "elevation", "slope", "dist_coast_km"]


def require_nonempty(collection, label):
    """Stop if a filter matched nothing."""
    if collection.size().getInfo() == 0:
        raise SystemExit(
            f"No {label} images matched."
        )
    return collection


def to_cells(image, projection):
    """Average a 30 m layer into 90 m cells"""

    return (
        image.toFloat()
        .setDefaultProjection(projection)
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
        .reproject(crs=config.ANALYSIS_CRS, scale=config.CELL_SIZE_M)
    )


def build_feature_image():
    # Impervious surface (percent), NLCD
    nlcd = require_nonempty(
        ee.ImageCollection(config.NLCD_ASSET).filter(ee.Filter.eq("system:index", config.NLCD_YEAR)),
        "NLCD",
    )
    nlcd_img = nlcd.first()
    imp_band = nlcd_img.select("impervious")
    impervious = to_cells(imp_band, imp_band.projection()).rename("impervious")

    # Tree canopy (percent), USFS. Non-tree pixels are 0; unmapped pixels stay masked.
    tcc = require_nonempty(
        ee.ImageCollection(config.TCC_ASSET)
        .filter(ee.Filter.eq("year", config.TCC_YEAR))
        .filter(ee.Filter.eq("study_area", "CONUS")),
        "tree canopy",
    )
    tcc_img = tcc.select("NLCD_Percent_Tree_Canopy_Cover").mosaic()
    tree = to_cells(tcc_img, tcc.first().select("NLCD_Percent_Tree_Canopy_Cover").projection()).rename("tree_canopy")

    # Elevation, slope and ocean from the Copernicus DEM
    dem_col = require_nonempty(ee.ImageCollection(config.DEM_ASSET), "elevation")
    dem_proj = dem_col.first().select("DEM").projection()
    dem = dem_col.select("DEM").mosaic().setDefaultProjection(dem_proj)
    slope_deg = ee.Terrain.slope(dem)  # slope at native 30 m, in degrees
    elevation = to_cells(dem, dem_proj).rename("elevation")
    slope = to_cells(slope_deg, dem_proj).rename("slope")

    # Ocean = water-body-mask class 1, or no DEM tile at all (open water = no tile)
    water = dem_col.select("WBM").mosaic().setDefaultProjection(dem_proj)
    ocean = water.eq(1).unmask(0).Or(dem.mask().Not()).rename("ocean_frac")
    ocean_cells = to_cells(ocean, dem_proj).rename("ocean_frac")

    stack = ee.Image.cat([impervious, tree, elevation, slope, ocean_cells]).select(fm.FEATURE_BANDS)
    return stack.unmask(fm.NODATA, False)


def check_feature_raster(path, spec):
    """The raster must sit on the lattice and fully cover the grid."""

    cell = spec["cell_size_m"]
    with rasterio.open(path) as ds:
        if ds.count != len(fm.FEATURE_BANDS):
            raise SystemExit(f"Expected {len(fm.FEATURE_BANDS)} bands but the raster has {ds.count}.")
        if ds.crs is None or ds.crs.to_epsg() != int(config.ANALYSIS_CRS.split(":")[1]):
            raise SystemExit(f"The raster is not in {config.ANALYSIS_CRS} (it is {ds.crs}).")

        dx = (ds.transform.c - spec["x_left"]) / cell
        dy = (spec["y_top"] - ds.transform.f) / cell
        on_lattice = abs(dx - round(dx)) < 1e-6 and abs(dy - round(dy)) < 1e-6
        if abs(ds.res[0] - cell) > 1e-6 or not on_lattice:
            raise SystemExit(
                "The raster pixels do not line up with the grid "
                f"(pixel size {ds.res[0]}, corner offset {dx:.3f} x {dy:.3f} cells). "
            )
        left, bottom, right, top = ds.bounds
        grid_right = spec["x_left"] + spec["ncols"] * cell
        grid_bottom = spec["y_top"] - spec["nrows"] * cell
        if left > spec["x_left"] or top < spec["y_top"] or right < grid_right or bottom > grid_bottom:
            raise SystemExit("The downloaded raster does not cover the whole grid.")
        print(f"Raster: {ds.width} columns x {ds.height} rows, {ds.count} bands (includes padding)")
    print("The raster lines up with the grid.")


def read_features(path, cells):
    """Read each feature under every cell center, and calculate distance to the ocean."""

    cell = config.CELL_SIZE_M
    with rasterio.open(path) as ds:
        data = ds.read().astype("float64")          # shape: bands x rows x columns
        left, top = ds.transform.c, ds.transform.f
    data[data == fm.NODATA] = np.nan

    # Which raster row and column is under each cell center
    cols = np.floor((cells["x"].to_numpy() - left) / cell).astype(int)
    rws = np.floor((top - cells["y"].to_numpy()) / cell).astype(int)

    out = pd.DataFrame({"cell_id": cells["cell_id"].to_numpy()})
    for i, name in enumerate(fm.FEATURE_BANDS):
        if name == "ocean_frac":
            continue
        out[name] = data[i][rws, cols]

    ocean = np.nan_to_num(data[fm.FEATURE_BANDS.index("ocean_frac")], nan=0.0) >= 0.5
    dist = fm.coast_distance_km(ocean, cell)
    out["dist_coast_km"] = dist[rws, cols]
    return out


def correlations(df):
    return {f: df[f].corr(df["lst_c"], method="pearson") for f in FEATURES}


def print_report(df):
    usable = df["usable"]
    print(f"Cells: {len(df):,}   usable for modeling: {int(usable.sum()):,} ({usable.mean():.1%})")
    missing = df[FEATURES].isna().sum()
    for name, n in missing.items():
        if n:
            print(f"  {name}: {int(n):,} cells empty")

    print("Feature ranges (5th to 95th percentile, usable cells):")
    for f in FEATURES:
        lo, hi = df.loc[usable, f].quantile([0.05, 0.95])
        print(f"  {f}: {lo:.2f} to {hi:.2f}")

    r = correlations(df[usable])
    checks = fm.sign_check(r)
    print("Correlation with surface temperature (usable cells):")
    for f in FEATURES:
        flag = {True: "as expected", False: "OPPOSITE of expected", None: ""}[checks[f]]
        print(f"  {f}: {r[f]:+.2f}  {flag}")
    if any(v is False for v in checks.values()):
        print("Check figure")


def save_figure(df, path):
    d = df[df["usable"]]
    panels = [("impervious", "Impervious surface (%)"), ("tree_canopy", "Tree canopy (%)"),
              ("ndvi", "NDVI (greenness)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col, label) in zip(axes, panels):
        hb = ax.hexbin(d[col], d["lst_c"], gridsize=40, bins="log", cmap="viridis", mincnt=1)
        ax.set_xlabel(label)
        ax.set_ylabel("Surface temperature (deg C)")
        fig.colorbar(hb, ax=ax, label="cells (log scale)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    spec = json.loads((PROC_DIR / "grid_spec.json").read_text(encoding="utf-8"))
    if spec["cell_size_m"] != config.CELL_SIZE_M:
        raise SystemExit("grid_spec.json used a different cell size than config.py.")
    cells = pd.read_parquet(PROC_DIR / "grid_cells.parquet")
    target = pd.read_parquet(PROC_DIR / "grid_landsat.parquet")
    if len(target) != len(cells):
        raise SystemExit("grid_landsat.parquet and grid_cells.parquet have different lengths.")

    init_earth_engine()
    image = build_feature_image()

    cell = spec["cell_size_m"]
    pad = config.PAD_CELLS * cell
    x_left, y_top = spec["x_left"] - pad, spec["y_top"] + pad
    x_right = spec["x_left"] + spec["ncols"] * cell + pad
    y_bottom = spec["y_top"] - spec["nrows"] * cell - pad
    region = ee.Geometry.Rectangle([x_left, y_bottom, x_right, y_top], proj=config.ANALYSIS_CRS, geodesic=False)

    tif = INTERIM_DIR / "features_90m.tif"
    print("Asking Earth Engine for the feature raster.")
    download_geotiff(image, region, tif)
    check_feature_raster(tif, spec)

    feats = read_features(tif, cells)
    df = (
        cells.merge(target, on="cell_id", how="left", validate="one_to_one")
        .merge(feats, on="cell_id", how="left", validate="one_to_one")
    )
    df["block_id"] = fm.block_ids(df["x"], df["y"], config.BLOCK_SIZE_M)
    df["usable"] = (
        df["lst_c"].notna()
        & (df["valid_frac"] >= config.MIN_VALID_FRAC)
        & df[FEATURES].notna().all(axis=1)
    )

    print_report(df)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    small = ["lst_c", "ndvi", "albedo", "n_obs", "valid_frac"] + [f for f in FEATURES if f not in ("ndvi", "albedo")]
    df[small] = df[small].astype("float32")   # x, y, lon and lat stay full precision
    df.to_parquet(PROC_DIR / "grid_features.parquet", index=False)
    save_figure(df, FIG_DIR / "features_check.png")
    print("Saved data/processed/grid_features.parquet and outputs/figures/features_check.png")


if __name__ == "__main__":
    main()