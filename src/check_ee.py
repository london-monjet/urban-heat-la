"""Smoke test: can Python reach Google Earth Engine and find Landsat scenes over LA?

Run from the project root:  python src/check_ee.py
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import ee

import config

NEEDED_BANDS = {"SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10", "QA_PIXEL"}


def main():
    if not config.EE_PROJECT:
        raise SystemExit(
            "EE_PROJECT is not set. Create a file named .env in the project's top "
            "folder containing one line:  EE_PROJECT=your-project-id"
        )
    try:
        ee.Initialize(project=config.EE_PROJECT)
    except Exception as err:
        raise SystemExit(
            f"Could not start Earth Engine:{err}\n"
            "Try running  earthengine authenticate  once, and check that your project ID is right."
        )

    region = ee.Geometry.Rectangle(list(config.LA_BBOX))
    scenes = ee.ImageCollection(config.LANDSAT_COLLECTIONS[0])
    for name in config.LANDSAT_COLLECTIONS[1:]:
        scenes = scenes.merge(ee.ImageCollection(name))

    in_window = scenes.filterBounds(region).filterDate(config.SUMMER_START, config.SUMMER_END)
    print(f"1. Landsat 8 and 9 scenes over LA in the date window, no cloud filter:{in_window.size().getInfo()}")

    clear = in_window.filter(ee.Filter.lt("CLOUD_COVER", config.MAX_CLOUD_PCT))
    features = sorted(
        clear.getInfo()["features"], key=lambda f: f["properties"]["system:time_start"]
    )
    print(f"2. After keeping scenes under{config.MAX_CLOUD_PCT}% cloud:{len(features)}")
    if not features:
        raise SystemExit("No scenes passed the cloud filter. See the counts above, then check config.py.")

    local = ZoneInfo(config.LOCAL_TZ)
    for f in features:
        props = f["properties"]
        when = datetime.fromtimestamp(props["system:time_start"] / 1000, tz=local)
        cloud = props.get("CLOUD_COVER", float("nan"))
        craft = props.get("SPACECRAFT_ID", "?")
        print(f"{f['id'].split('/')[-1]}{when:%Y-%m-%d %H:%M}{cloud:5.1f}% cloud{craft}")

    missing = NEEDED_BANDS - {b["id"] for b in features[0]["bands"]}
    if missing:
        raise SystemExit(f"Scenes are missing expected bands:{sorted(missing)}")
    print("All expected bands are present.")


if __name__ == "__main__":
    main()