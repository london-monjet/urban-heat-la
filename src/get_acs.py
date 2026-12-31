"""Download Census (ACS 5-year) numbers for every tract in Los Angeles County."""

import json
import os
from urllib.parse import quote

import pandas as pd
import requests

import config
import scenario_math as sm

RAW_DIR = config.ROOT / "data" / "raw"
CACHE = RAW_DIR / f"acs_{config.ACS_YEAR}_la_county_tracts.csv"


def build_url(key):
    base = f"https://api.census.gov/data/{config.ACS_YEAR}/acs/acs5"
    query = (
        "get=" + ",".join(["NAME"] + sm.ACS_VARIABLES)
        + "&for=" + quote("tract:*", safe=":*")
        + "&in=" + quote(f"state:{config.STATE_FIPS} county:{config.COUNTY_FIPS}", safe=":")
    )
    return f"{base}?{query}&key={quote(key)}"


def get_key():
    key = os.getenv("CENSUS_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "The Census API needs a free key.\n"
        )
    return key


def fetch_rows(key):
    response = requests.get(build_url(key), timeout=60)
    if response.status_code != 200:
        raise SystemExit(
            f"The Census API answered HTTP {response.status_code}: {response.text[:300]}\n"
        )
    try:
        rows = response.json()
    except json.JSONDecodeError:
        raise SystemExit(
            f"The Census API did not send data. It said: {response.text[:300]}\n"
        )
    if len(rows) < 2:
        raise SystemExit("The Census API returned no tracts.")
    return rows


def main():
    if CACHE.exists():
        print(f"Using the saved download: {CACHE}\n(Delete that file to download again.)")
        return
    key = get_key()
    print(f"Asking the Census API for {config.ACS_YEAR} ACS 5-year tract data")
    frame = sm.acs_to_frame(fetch_rows(key))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CACHE, index=False)
    print(f"Saved {len(frame):,} tracts to {CACHE}")
    metrics = sm.acs_metrics(frame)
    print(f"Tracts with a median income: {int(metrics['median_income'].notna().sum()):,}")
    print(f"Tracts with a poverty rate:  {int(metrics['poverty_rate'].notna().sum()):,}")


if __name__ == "__main__":
    main()