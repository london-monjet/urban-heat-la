"""Shared Earth Engine start-up"""

import ee

import config


def init_earth_engine():
    if not config.EE_PROJECT:
        raise SystemExit("EE_PROJECT is not set")
    try:
        ee.Initialize(project=config.EE_PROJECT)
    except Exception as err:
        raise SystemExit(
            f"Could not start Earth Engine: {err}\n"
        )