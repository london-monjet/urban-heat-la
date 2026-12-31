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


#Study Area and Analysis Grid
ANALYSIS_CRS = "EPSG:32611" #UTM zone 11N, coords system in meters
CELL_SIZE_M = 90 #width and height of each grid cell in meters 

CENSUS_YEAR = 2023 #Census boundary year to use
STATE_FIPS = "06" #California
COUNTY_FIPS = "037" #Los Angeles County
CITY_GEOID = "0644000" #City of Los Angeels 

#Land surface temp 
MIN_VALID_FRAC = 0.5              # Half of a cell's 30 m pixels need to be clear to be trusted
LST_PLAUSIBLE_C = (15.0, 70.0)    # Plausible range

#Features 
NLCD_ASSET = "USGS/NLCD_RELEASES/2021_REL/NLCD"                      # impervious surface %, 30 m
NLCD_YEAR = "2021"                                                   # the 2021 mpervious
TCC_ASSET = "projects/gtac-data-publish/assets/TCC/Product_Version/2025-6"   # USFS tree canopy cover %, 30 m
TCC_YEAR = 2024                                                      # last full year before summer 2025
DEM_ASSET = "COPERNICUS/DEM/GLO30_2024_1"                            # Copernicus 30 m elevation + water mask
PAD_CELLS = 111                   # extra cells around the grid so "distance to the ocean" is not cut off (~10 km)
BLOCK_SIZE_M = 2000               # side of the square blocks used for spatial cross-validation 

#Model
N_FOLDS = 5                  # how many times the map is split into train and test blocks
RANDOM_SEED = 42             # makes every run give the same numbers
RF_TREES = 100               # trees in the random forest

#Scenarios and Equity
ACS_YEAR = 2024                     # ACS 5-year estimates (2020-2024)
CANOPY_DELTAS = (5, 10, 20)         # scenarios: add this many percentage points of tree canopy
CANOPY_CAP_PCT = 40.0               # never plant a cell above this canopy percentage
PLANTABLE_MAX_IMPERVIOUS = 90.0     # cells more than 90% paved or roofed get no new trees
MIN_TRACT_CELLS = 30                # tracts with fewer grid cells inside the city are left out
HOT_TRACT_PERCENTILE = 0.90         # "hot" means the hottest 10% of tracts
PRIORITY_WEIGHTS = {"heat": 1 / 3, "vulnerability": 1 / 3, "benefit": 1 / 3}