"""Central configuration for DriveGuard AI.

All paths are relative to the project root, so the project runs on any
Windows laptop regardless of where the folder is placed.
Detection thresholds below are STARTING VALUES, not validated numbers.
Tune them for your own camera, lighting and seating position.
"""
from pathlib import Path

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EYE_DATASET_DIR = DATA_DIR / "eye_dataset"
YAWN_DATASET_DIR = DATA_DIR / "yawning_dataset"
EYE_NPZ_PATH = EYE_DATASET_DIR / "eye_data_64.npz"   # created by preprocessing
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
EVENT_LOGS_DIR = OUTPUTS_DIR / "event_logs"
EVENT_LOG_PATH = EVENT_LOGS_DIR / "events.csv"
ASSETS_DIR = BASE_DIR / "assets"

CUSTOM_CNN_PATH = MODELS_DIR / "custom_cnn.keras"
MOBILENET_PATH = MODELS_DIR / "mobilenetv2.keras"
METRICS_PATH = REPORTS_DIR / "metrics.json"

ALARM_PATH = ASSETS_DIR / "alarm.wav"                    # prolonged eye closure
YAWN_ALARM_PATH = ASSETS_DIR / "alert_yawn.wav"          # repeated yawning
DISTRACTION_ALARM_PATH = ASSETS_DIR / "alert_distraction.wav"

MODEL_PATHS = {"Custom CNN": CUSTOM_CNN_PATH, "MobileNetV2": MOBILENET_PATH}

# ---------- Image / training ----------
IMG_SIZE = 64             # both models take 64x64 grayscale input in [0, 1]
MOBILENET_IMG_SIZE = 96   # MobileNetV2 upsizes the 64x64 input to 96x96 internally
USE_CLAHE = True          # contrast equalisation; change => retrain models
BATCH_SIZE = 32
EPOCHS_CUSTOM = 15
EPOCHS_MOBILENET = 8
RANDOM_SEED = 42
MAX_TRAIN_PER_CLASS = 3000   # subset size for a one-day build
MAX_EVAL_PER_CLASS = 600     # per class, for each of validation and test
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)   # train / val / test (by subject)

# Label convention (same as the MRL dataset): 0 = closed, 1 = open.
# The model outputs P(open).
CLOSED, OPEN = 0, 1

# ---------- Camera ----------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------- Real-time detection (all editable in the dashboard) ----------
DEFAULT_CONFIG = {
    "model_name": "Custom CNN",     # "Custom CNN" or "MobileNetV2"
    "eye_mode": "CNN",              # "CNN", "EAR" or "Hybrid" (both must agree)
    "cnn_open_threshold": 0.5,      # P(open) below this => closed
    "ear_threshold": 0.21,          # eye aspect ratio below this => closed
    "eye_closed_seconds": 1.5,      # continuous closure before alert
    "yawn_mar_threshold": 0.6,      # mouth aspect ratio above this => mouth wide open
    "yawn_min_seconds": 1.2,        # mouth must stay open this long to count as a yawn
    "yawns_for_alert": 3,           # yawns inside the window => repeated-yawning alert
    "yawn_window_seconds": 120,
    "distraction_seconds": 2.0,     # looking away/down this long => distraction alert
    "yaw_limit_deg": 25,
    "pitch_limit_deg": 20,
    "alert_cooldown_seconds": 5.0,
    "smoothing_window": 5,          # frames for majority-vote smoothing
    "sound_enabled": True,
}


def default_config() -> dict:
    return dict(DEFAULT_CONFIG)


def ensure_directories() -> None:
    """Create every project folder that must exist (safe to call repeatedly)."""
    for folder in (EYE_DATASET_DIR, YAWN_DATASET_DIR, MODELS_DIR,
                   GRAPHS_DIR, REPORTS_DIR, EVENT_LOGS_DIR, ASSETS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_directories()
    print("BASE_DIR :", BASE_DIR)
    print("Models   :", MODELS_DIR, "exists =", MODELS_DIR.exists())
    print("Settings OK")
