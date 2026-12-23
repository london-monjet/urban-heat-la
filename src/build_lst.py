"""Step 3: summer land surface temperature, NDVI and albedo for every 90 m grid cell."""

import json

import ee
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests

import config
import landsat_math as lm
from ee_utils import init_earth_engine

PROC_DIR = config.ROOT / "data" / "processed"
INTERIM_DIR = config.ROOT / "data" / "interim"
FIG_DIR = config.ROOT / "outputs" / "figures"

# reference spots (name, latitude, longitude)
REFERENCE_SPOTS = [
    ("Downtown LA", 34.0522, -118.2437),
    ("Panorama City (San Fernando Valley)", 34.2250, -118.4490),
    ("Griffith Observatory", 34.1184, -118.3004),
    ("Venice Beach", 33.9850, -118.4695),
]


def prepare_scene(image):
    """Formula for cleaning a Landsat scene: mask bad pixels, add temperature, NDVI, albedo."""

    clear = image.select("QA_PIXEL").bitwiseAnd(lm.INVALID_QA_MASK).eq(0)

    lst = (
        image.select("ST_B10")
        .multiply(config.ST_SCALE)
        .add(config.ST_OFFSET)
        .subtract(lm.KELVIN_TO_CELSIUS)
        .rename("lst_c")
    )

    refl = (
        image.select(["SR_B2", "SR_B4", "SR_B5", "SR_B6", "SR_B7"])
        .multiply(config.SR_SCALE)
        .add(config.SR_OFFSET)
    )
    blue, red, nir = refl.select("SR_B2"), refl.select("SR_B4"), refl.select("SR_B5")
    swir1, swir2 = refl.select("SR_B6"), refl.select("SR_B7")

    ndvi = nir.subtract(red).divide(nir.add(red)).rename("ndvi")

    w = lm.ALBEDO_WEIGHTS
    albedo = (
        blue.multiply(w["blue"])
        .add(red.multiply(w["red"]))
        .add(nir.multiply(w["nir"]))
        .add(swir1.multiply(w["swir1"]))
        .add(swir2.multiply(w["swir2"]))
        .add(lm.ALBEDO_OFFSET)
        .rename("albedo")
    )

    return ee.Image.cat([lst, ndvi, albedo]).updateMask(clear)


def build_composite():
    """Pick summer scenes, clean, take median at every 30 m pixel."""

    scenes = ee.ImageCollection(config.LANDSAT_COLLECTIONS[0])
    for name in config.LANDSAT_COLLECTIONS[1:]:
        scenes = scenes.merge(ee.ImageCollection(name))

    scenes = (
        scenes.filterBounds(ee.Geometry.Rectangle(list(config.LA_BBOX)))
        .filterDate(config.SUMMER_START, config.SUMMER_END)
        .filter(ee.Filter.lt("CLOUD_COVER", config.MAX_CLOUD_PCT))
    )

    n_scenes = scenes.size().getInfo()
    if n_scenes == 0:
        raise SystemExit(
            "No Landsat scenes matched. Run `python src/check_ee.py` to see which filter removed them."
        )

    prepared = scenes.map(prepare_scene)
    n_obs = prepared.select("lst_c").count().rename("n_obs")
    return prepared.median().addBands(n_obs), n_scenes


def aggregate_to_cells(composite):
    """Average 30 m pixels into 90 m cells"""

    valid = composite.select("lst_c").mask().unmask(0).rename("valid_frac")

    stack = composite.addBands(valid).select(lm.BANDS).toFloat()
    stack = stack.setDefaultProjection(crs=config.ANALYSIS_CRS, scale=30)

    cells = stack.reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64).reproject(
        crs=config.ANALYSIS_CRS, scale=config.CELL_SIZE_M
    )
    return cells.unmask(lm.NODATA, False)


def download_geotiff(image, region, dest):
    try:
        url = image.getDownloadURL(
            {"region": region, "crs": config.ANALYSIS_CRS, "scale": config.CELL_SIZE_M, "format": "GEO_TIFF"}
        )
    except ee.EEException as err:
        raise SystemExit(f"Earth Engine refused download request: {err}")

    response = requests.get(url, timeout=900)
    if response.status_code != 200:
        raise SystemExit(f"Download failed (HTTP {response.status_code}): {response.text[:500]}")
    if response.content[:2] == b"PK":
        raise SystemExit(
            "Earth Engine sent a zip file instead of one GeoTIFF"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(response.content)


def check_raster(path, spec):
    """Check that raster sits exactly on the Step 2 grid."""

    cell = spec["cell_size_m"]
    with rasterio.open(path) as ds:
        if ds.count != len(lm.BANDS):
            raise SystemExit(f"Expected {len(lm.BANDS)} bands but raster has {ds.count}.")
        if ds.crs is None or ds.crs.to_epsg() != int(config.ANALYSIS_CRS.split(":")[1]):
            raise SystemExit(f"The raster is not in {config.ANALYSIS_CRS} (it is {ds.crs}).")

        dx = (ds.transform.c - spec["x_left"]) / cell
        dy = (spec["y_top"] - ds.transform.f) / cell
        on_lattice = abs(dx - round(dx)) < 1e-6 and abs(dy - round(dy)) < 1e-6
        if abs(ds.res[0] - cell) > 1e-6 or not on_lattice:
            raise SystemExit(
                "The raster pixels do not line up with the Step 2 grid "
                f"(pixel size {ds.res[0]}, corner offset {dx:.3f} x {dy:.3f} cells). "
            )
        print(f"Raster: {ds.width} columns x {ds.height} rows, {ds.count} bands")
    print("The raster lines up with the Step 2 grid.")


def sample_cells(path, cells):
    """Read raster value under every cell center."""

    coords = list(zip(cells["x"], cells["y"]))
    with rasterio.open(path) as ds:
        left, bottom, right, top = ds.bounds
        outside = (
            (cells["x"] < left) | (cells["x"] > right) | (cells["y"] < bottom) | (cells["y"] > top)
        )
        if outside.any():
            raise SystemExit(f"{int(outside.sum()):,} cell centers fall outside the raster.")
        values = np.array(list(ds.sample(coords)), dtype="float64")

    values[values == lm.NODATA] = np.nan
    out = pd.DataFrame(values, columns=lm.BANDS)
    out.insert(0, "cell_id", cells["cell_id"].to_numpy())
    return out


def print_report(out, cells):
    has_temp = out["lst_c"].notna()
    print(f"Cells with a temperature: {int(has_temp.sum()):,} of {len(out):,} ({has_temp.mean():.1%})")

    low_valid = (out["valid_frac"] < config.MIN_VALID_FRAC).sum()
    print(f"Cells where under {config.MIN_VALID_FRAC:.0%} of pixels were clear: "
          f"{int(low_valid):,} ({low_valid / len(out):.1%})")

    q = out["lst_c"].quantile([0.0, 0.05, 0.5, 0.95, 1.0]).round(1).tolist()
    print(f"Surface temperature (deg C): min {q[0]}, 5th pct {q[1]}, median {q[2]}, 95th pct {q[3]}, max {q[4]}")

    lo, hi = config.LST_PLAUSIBLE_C
    odd = int(((out["lst_c"] < lo) | (out["lst_c"] > hi)).sum())
    if odd:
        print(f"WARNING: {odd:,} cells are outside {lo} to {hi} deg C.")

    print(f"Median NDVI: {out['ndvi'].median():.2f}   Median albedo: {out['albedo'].median():.2f}")

    print("Reference spots:")
    for name, lat, lon in REFERENCE_SPOTS:
        i = ((cells["lat"] - lat) ** 2 + (cells["lon"] - lon) ** 2).idxmin()
        r = out.loc[i]
        print(f"  {name}: {r['lst_c']:.1f} deg C, NDVI {r['ndvi']:.2f}, albedo {r['albedo']:.2f}")


def save_figure(cells, out, spec, path):
    rows = cells["row"].to_numpy()
    cols = cells["col"].to_numpy()
    panels = [("lst_c", "Surface temperature (deg C)", "inferno"),
              ("ndvi", "NDVI (greenness)", "YlGn"),
              ("albedo", "Albedo (reflectivity)", "viridis")]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for ax, (band, title, cmap) in zip(axes, panels):
        grid = np.full((spec["nrows"], spec["ncols"]), np.nan)
        grid[rows, cols] = out[band].to_numpy()
        vmin, vmax = np.nanpercentile(grid, [2, 98])
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    spec = json.loads((PROC_DIR / "grid_spec.json").read_text(encoding="utf-8"))
    if spec["cell_size_m"] != config.CELL_SIZE_M:
        raise SystemExit(
            "grid_spec.json used a different cell size than config.py. "
        )
    cells = pd.read_parquet(PROC_DIR / "grid_cells.parquet")

    init_earth_engine()
    composite, n_scenes = build_composite()
    print(f"Landsat scenes used: {n_scenes}")

    cell = spec["cell_size_m"]
    x_right = spec["x_left"] + spec["ncols"] * cell
    y_bottom = spec["y_top"] - spec["nrows"] * cell
    region = ee.Geometry.Rectangle(
        [spec["x_left"], y_bottom, x_right, spec["y_top"]], proj=config.ANALYSIS_CRS, geodesic=False
    )

    tif = INTERIM_DIR / "landsat_90m.tif"
    print("Asking Earth Engine for the 90 m raster.")
    download_geotiff(aggregate_to_cells(composite), region, tif)
    check_raster(tif, spec)
    out = sample_cells(tif, cells)

    print_report(out, cells)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    out.astype({band: "float32" for band in lm.BANDS}).to_parquet(
        PROC_DIR / "grid_landsat.parquet", index=False
    )
    save_figure(cells, out, spec, FIG_DIR / "landsat_check.png")
    print("Saved data/processed/grid_landsat.parquet and outputs/figures/landsat_check.png")


if __name__ == "__main__":
    main()