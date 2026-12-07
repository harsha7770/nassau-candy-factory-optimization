"""Configuration constants for the Nassau Candy Distributor
Factory Reallocation & Shipping Optimization Recommendation System.
"""

from pathlib import Path
import re
import numpy as np


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute vectorized great-circle Haversine distance in kilometers."""
    earth_radius_km = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def slugify_factory(name: str) -> str:
    """Convert a factory name into a clean snake_case identifier."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Nassau Candy Distributor.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Factory coordinates from Technical Documentation
FACTORIES = {
    "Lot's O' Nuts": {"lat": 32.881893, "lon": -111.768036, "city": "Casa Grande, AZ", "region_hub": "Pacific/Southwest"},
    "Wicked Choccy's": {"lat": 32.076176, "lon": -81.088371, "city": "Savannah, GA", "region_hub": "Atlantic/Southeast"},
    "Sugar Shack": {"lat": 48.119140, "lon": -96.181150, "city": "Thief River Falls, MN", "region_hub": "Interior/North"},
    "Secret Factory": {"lat": 41.446333, "lon": -90.565487, "city": "Rock Island, IL", "region_hub": "Interior/Midwest"},
    "The Other Factory": {"lat": 35.117500, "lon": -89.971107, "city": "Memphis, TN", "region_hub": "Gulf/South-Central"},
}

# Baseline Product -> Factory & Division mapping from Technical Documentation
PRODUCT_FACTORY_MAP = {
    "Wonka Bar - Nutty Crunch Surprise": {"division": "Chocolate", "factory": "Lot's O' Nuts"},
    "Wonka Bar - Fudge Mallows": {"division": "Chocolate", "factory": "Lot's O' Nuts"},
    "Wonka Bar -Scrumdiddlyumptious": {"division": "Chocolate", "factory": "Lot's O' Nuts"},
    "Wonka Bar - Milk Chocolate": {"division": "Chocolate", "factory": "Wicked Choccy's"},
    "Wonka Bar - Triple Dazzle Caramel": {"division": "Chocolate", "factory": "Wicked Choccy's"},
    "Laffy Taffy": {"division": "Sugar", "factory": "Sugar Shack"},
    "SweeTARTS": {"division": "Sugar", "factory": "Sugar Shack"},
    "Nerds": {"division": "Sugar", "factory": "Sugar Shack"},
    "Fun Dip": {"division": "Sugar", "factory": "Sugar Shack"},
    "Fizzy Lifting Drinks": {"division": "Other", "factory": "Sugar Shack"},
    "Everlasting Gobstopper": {"division": "Sugar", "factory": "Secret Factory"},
    "Hair Toffee": {"division": "Sugar", "factory": "The Other Factory"},
    "Lickable Wallpaper": {"division": "Other", "factory": "Secret Factory"},
    "Wonka Gum": {"division": "Other", "factory": "Secret Factory"},
    "Kazookles": {"division": "Other", "factory": "The Other Factory"},
}

SHIP_MODES = ["Same Day", "First Class", "Second Class", "Standard Class"]

STATE_CENTROIDS = {
    "Alabama": (32.806671, -86.791130),
    "Arizona": (33.729759, -111.431221),
    "Arkansas": (34.969704, -92.373123),
    "California": (36.116203, -119.681564),
    "Colorado": (39.059811, -105.311104),
    "Connecticut": (41.597782, -72.755371),
    "Delaware": (39.318523, -75.507141),
    "District of Columbia": (38.897438, -77.026817),
    "Florida": (27.766279, -81.686783),
    "Georgia": (33.040619, -83.643074),
    "Idaho": (44.240459, -114.478828),
    "Illinois": (40.349457, -88.986137),
    "Indiana": (39.849426, -86.258278),
    "Iowa": (42.011539, -93.210526),
    "Kansas": (38.526600, -96.726486),
    "Kentucky": (37.668140, -84.670067),
    "Louisiana": (31.169546, -91.867805),
    "Maine": (44.693947, -69.381927),
    "Maryland": (39.063946, -76.802101),
    "Massachusetts": (42.230171, -71.530106),
    "Michigan": (43.326618, -84.536095),
    "Minnesota": (45.694454, -93.900192),
    "Mississippi": (32.741646, -89.678696),
    "Missouri": (38.456085, -92.288368),
    "Montana": (46.921925, -110.454353),
    "Nebraska": (41.125370, -98.268082),
    "Nevada": (38.313515, -117.055374),
    "New Hampshire": (43.452492, -71.563896),
    "New Jersey": (40.298904, -74.521011),
    "New Mexico": (34.840515, -106.248482),
    "New York": (42.165726, -74.948051),
    "North Carolina": (35.630066, -79.806419),
    "North Dakota": (47.528912, -99.784012),
    "Ohio": (40.388783, -82.764915),
    "Oklahoma": (35.565342, -96.928917),
    "Oregon": (44.572021, -122.070938),
    "Pennsylvania": (40.590752, -77.209755),
    "Rhode Island": (41.680893, -71.511780),
    "South Carolina": (33.856892, -80.945007),
    "South Dakota": (44.299782, -99.438828),
    "Tennessee": (35.747845, -86.692345),
    "Texas": (31.054487, -97.563461),
    "Utah": (40.150032, -111.862434),
    "Vermont": (44.045876, -72.710686),
    "Virginia": (37.769337, -78.169968),
    "Washington": (47.400902, -121.490494),
    "West Virginia": (38.491226, -80.954453),
    "Wisconsin": (44.268543, -89.616508),
    "Wyoming": (42.755966, -107.302490),
    "Alberta": (53.933271, -116.576504),
    "British Columbia": (53.726668, -127.647621),
    "Manitoba": (53.760861, -98.813876),
    "New Brunswick": (46.565316, -66.461916),
    "Newfoundland and Labrador": (53.135509, -57.660436),
    "Nova Scotia": (44.681987, -63.744311),
    "Ontario": (51.253775, -85.323214),
    "Prince Edward Island": (46.510712, -63.416813),
    "Quebec": (52.939916, -73.549136),
    "Saskatchewan": (52.939916, -106.450864),
}

# Incremental linehaul freight cost per unit per 1,000 km by Ship Mode ($)
FREIGHT_COST_PER_UNIT_1000KM = {
    "Same Day": 1.10,
    "First Class": 0.72,
    "Second Class": 0.50,
    "Standard Class": 0.34,
}

NUMERIC_FEATURES = [
    "distance_km",
    "Units",
    "Sales",
    "Cost",
    "Gross Profit",
    "unit_price",
    "gross_margin_pct",
    "order_month",
    "order_dayofweek",
]

CATEGORICAL_FEATURES = [
    "Region",
    "Ship Mode",
    "Division",
    "Product Name",
    "Origin Factory",
]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
