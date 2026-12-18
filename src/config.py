#Project wide settings

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env") #reads settings from the .env file

#Google Earth Engine ID
EE_PROJECT = os.environ.get("EE_PROJECT")

#Box around LA for satellite scenes (west, south, east, north)
LA_BBOX = (-118.67, 33.70, -118.15, 34.34)

#Summer Imagery Window
SUMMER_START = "2025-06-15"
SUMMER_END = "2025-09-15"
MAX_CLOUD_PCT = 20

#Earth Engine Image Collections
LANDSAT_COLLECTIONS = ("LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2")
LOCAL_TZ = "America/Los_Angeles"

#Landsat Collection 2 Scale Factor
ST_SCALE, ST_OFFSET = 0.00341802, 149.0
#Surface Temperature = Kelvin

SR_SCALE, SR_OFFSET = 0.0000275, -0.2
#Surface Reflectance = 0 to 1