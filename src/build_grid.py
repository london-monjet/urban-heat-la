"""Build the study area and the 90 m analysis grid for the City of Los Angeles.

Writes: data/processed/study_area.geojson   the city boundary
        data/processed/tracts_la.geojson    census tracts that overlap the city
        data/processed/grid_cells.parquet   one row per 90 m cell (center and tract ID)
        data/processed/grid_spec.json       where the grid starts and how big it is
        outputs/figures/grid_check.png      a picture to check the result
"""
import json
import math

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import shapely

import config

RAW_DIR = config.ROOT / "data" / "raw"
OUT_DIR = config.ROOT / "data" / "processed"
FIG_DIR = config.ROOT / "outputs" / "figures"
CENSUS_BASE = f"https://www2.census.gov/geo/tiger/GENZ{config.CENSUS_YEAR}/shp"


def download(filename):
    """Download one Census boundary zip into data/raw/ (skipped if it is already there)."""
    dest = RAW_DIR / filename
    if dest.exists():
        return dest
    RAW_DIR.mkdir(parents=True, exist_ok=True) #make folder
    url = f"{CENSUS_BASE}/{filename}"
    print(f"Downloading {url}")
    response = requests.get(url, timeout=120) #ask for the file
    response.raise_for_status()
    dest.write_bytes(response.content) #save the bytes to disk
    return dest


def load_city():
    """The City of Los Angeles boundary, in meters."""
    places = gpd.read_file(download(f"cb_{config.CENSUS_YEAR}_{config.STATE_FIPS}_place_500k.zip"))
    city = places[places["GEOID"] == config.CITY_GEOID]
    if len(city) != 1 or city.iloc[0]["NAME"] != "Los Angeles":
        raise ValueError(
            f"Expected exactly one place named Los Angeles with GEOID {config.CITY_GEOID}."
        )
    return city[["GEOID", "NAME", "geometry"]].to_crs(config.ANALYSIS_CRS)


def load_tracts():
    """Every census tract in Los Angeles County, in meters."""
    tracts = gpd.read_file(download(f"cb_{config.CENSUS_YEAR}_{config.STATE_FIPS}_tract_500k.zip"))
    tracts = tracts[tracts["COUNTYFP"] == config.COUNTY_FIPS]
    return tracts[["GEOID", "geometry"]].to_crs(config.ANALYSIS_CRS).reset_index(drop=True)


def grid_spec(bounds, cell):
    """Work out the grid that covers `bounds` = (minx, miny, maxx, maxy), in meters.

    Returns (x_left, y_top, ncols, nrows).
    """
    minx, miny, maxx, maxy = bounds
    x_left = math.floor(minx / cell) * cell
    x_right = math.ceil(maxx / cell) * cell
    y_bottom = math.floor(miny / cell) * cell
    y_top = math.ceil(maxy / cell) * cell
    ncols = round((x_right - x_left) / cell)
    nrows = round((y_top - y_bottom) / cell)
    return x_left, y_top, ncols, nrows


def cell_centers(spec, cell):
    """Center point of every cell, listed by row starting at the top-left corner.

    Returns four arrays: x, y, col, row.
    """
    x_left, y_top, ncols, nrows = spec
    col, row = np.meshgrid(np.arange(ncols), np.arange(nrows))
    col = col.ravel()
    row = row.ravel()
    x = x_left + (col + 0.5) * cell
    y = y_top - (row + 0.5) * cell
    return x, y, col, row


def build_cells(city_shape, tracts, spec, cell):
    """One row per cell whose center is inside the city, with the tract it sits in."""
    x, y, col, row = cell_centers(spec, cell)
    inside = shapely.contains_xy(city_shape, x, y)
    cells = pd.DataFrame(
        {"col": col[inside], "row": row[inside], "x": x[inside], "y": y[inside]}
    )

    points = gpd.GeoDataFrame(
        cells, geometry=gpd.points_from_xy(cells["x"], cells["y"]), crs=config.ANALYSIS_CRS
    )
    joined = gpd.sjoin(points, tracts, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    cells["tract_geoid"] = joined["GEOID"]

    missing = int(cells["tract_geoid"].isna().sum())
    if missing:
        print(f"Dropping {missing} cells that are inside the city outline but outside every tract")
        cells = cells.dropna(subset=["tract_geoid"]).reset_index(drop=True)

    ncols = spec[2]
    cells["cell_id"] = cells["row"] * ncols + cells["col"]

    centers = gpd.GeoSeries(
        gpd.points_from_xy(cells["x"], cells["y"]), crs=config.ANALYSIS_CRS
    ).to_crs(4326)
    cells["lon"] = centers.x.round(6)
    cells["lat"] = centers.y.round(6)
    return cells[["cell_id", "col", "row", "x", "y", "lon", "lat", "tract_geoid"]]


def summarize_tracts(cells, tracts, cell):
    """Keep tracts that have at least one cell, and say how much of each is inside the city."""
    counts = cells.groupby("tract_geoid").size().rename("n_cells")
    out = tracts.merge(counts, left_on="GEOID", right_index=True)
    share = out["n_cells"] * cell**2 / out.geometry.area
    out["share_in_city"] = share.clip(upper=1).round(2)
    return out


def save_check_figure(city, tracts_la, cells, path):
    """Draw tracts, the city limit, and a sample of cell centers so you can eyeball the result."""
    fig, ax = plt.subplots(figsize=(8, 9))
    tracts_la.boundary.plot(ax=ax, linewidth=0.3, color="0.6")
    city.boundary.plot(ax=ax, linewidth=1.2, color="crimson")
    sample = cells.iloc[::7]
    ax.scatter(sample["x"], sample["y"], s=0.3, color="steelblue")
    ax.set_aspect("equal")
    ax.set_title("City of Los Angeles\ntracts (grey), city limit (red), every 7th cell center (blue)")
    ax.set_xlabel("UTM zone 11N easting (m)")
    ax.set_ylabel("UTM zone 11N northing (m)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    cell = config.CELL_SIZE_M
    city = load_city()
    city_shape = city.geometry.union_all()
    tracts = load_tracts()

    spec = grid_spec(city_shape.bounds, cell)
    x_left, y_top, ncols, nrows = spec
    cells = build_cells(city_shape, tracts, spec, cell)
    tracts_la = summarize_tracts(cells, tracts, cell)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    city.to_crs(4326).to_file(OUT_DIR / "study_area.geojson", driver="GeoJSON")
    tracts_la.to_crs(4326).to_file(OUT_DIR / "tracts_la.geojson", driver="GeoJSON")
    cells.to_parquet(OUT_DIR / "grid_cells.parquet", index=False)
    spec_info = {
        "crs": config.ANALYSIS_CRS,
        "cell_size_m": cell,
        "x_left": x_left,
        "y_top": y_top,
        "ncols": ncols,
        "nrows": nrows,
    }
    (OUT_DIR / "grid_spec.json").write_text(json.dumps(spec_info, indent=2), encoding="utf-8")
    save_check_figure(city, tracts_la, cells, FIG_DIR / "grid_check.png")

    print(f"City boundary area: {city_shape.area / 1e6:,.0f} km2")
    print(f"Grid covering its bounding box: {ncols} columns x {nrows} rows")
    print(f"Cells inside the city: {len(cells):,} ({len(cells) * cell**2 / 1e6:,.0f} km2)")
    print(f"Tracts that overlap the city: {len(tracts_la):,}")
    print(f"  of those, mostly outside the city (under 50% inside): {int((tracts_la['share_in_city'] < 0.5).sum())}")
    print(f"Wrote files to {OUT_DIR} and a check picture to {FIG_DIR}")


if __name__ == "__main__":
    main()