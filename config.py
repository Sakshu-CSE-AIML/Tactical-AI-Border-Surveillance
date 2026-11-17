import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

KNOWN_FACES_DIR = os.path.join(BASE_DIR, "Known_Faces")
CACHE_FILE = os.path.join(BASE_DIR, "cache", "embeddings_cache.pkl")
ALERTS_DIR = os.path.join(BASE_DIR, "alerts")
ALERT_CSV = os.path.join(ALERTS_DIR, "alert_log.csv")

CAMERA_INDEX = 0
FRAME_WIDTH = 640

# Recognition & Anti-Spoofing Settings
MODEL_NAME = "ArcFace"
SIMILARITY_THRESHOLD = 0.52
ENABLE_ANTI_SPOOFING = True   # Detects phone screen / printed photo spoofing

# Feature 1: Virtual Geofence (Restricted Border Red Zone as % of frame)
# Covers the right half of the camera view as a Restricted Sector
RED_ZONE_RATIO = (0.52, 0.12, 0.96, 0.92)  # (x1_ratio, y1_ratio, x2_ratio, y2_ratio)

# Feature 2: Loitering Dwell-Time Threshold (seconds)
LOITERING_THRESHOLD_SECONDS = 10.0

# Alert Cooldown
ALERT_COOLDOWN_SECONDS = 12

# Watchlist Roles
WATCHLIST_STATUS = {
    "Amarendra": "CRIMINAL",
    "Avneesh": "CRIMINAL",
    "Ghanshyam": "CRIMINAL",
    "Saksham": "CRIMINAL",
    "Satish": "AUTHORIZED",
    "Sumit": "CRIMINAL",
    "Sushant": "AUTHORIZED",
}

