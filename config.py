import json
import os


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


SPEC_FILE = "channel_spec.json"


def _load_spec() -> dict:
    if not os.path.exists(SPEC_FILE):
        raise FileNotFoundError(
            f"Missing required constitution file '{SPEC_FILE}' in repository root."
        )
    with open(SPEC_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not data.get("engines") or not data.get("palettes"):
        raise ValueError(f"Invalid '{SPEC_FILE}': must define 'engines' and 'palettes'.")
    return data


SPEC = _load_spec()

CHANNEL_NAME = str(SPEC.get("channel_name", "CortexLab"))
CHANNEL_HANDLE = str(SPEC.get("channel_handle", "@CortexLabYT"))
SCHEDULE_SLOTS_UTC = list(SPEC.get("schedule_slots_utc", ["14:00", "18:00", "22:00"]))

# Optional keys (not required for 100% local procedural production)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "").strip()

# --- Pipeline Settings (100% compatible with Stage 1 & Stage 2) ---
PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1

_VSPEC = SPEC.get("video_spec", {})
VIDEO_WIDTH = int(_VSPEC.get("width", 1080))
VIDEO_HEIGHT = int(_VSPEC.get("height", 1920))
FPS = int(_VSPEC.get("fps", 60))
MIN_DURATION = float(_VSPEC.get("min_duration_sec", 24.0))
MAX_DURATION = float(_VSPEC.get("max_duration_sec", 48.0))
TARGET_LUFS = float(_VSPEC.get("target_lufs", -14.0))

# --- Strict QA Thresholds ---
MIN_ROI_BRIGHTNESS = 4.0
MIN_ROI_MOTION = 0.35
MAX_FREEZE_SEC = 2.6

print(
    f"[Config] Channel={CHANNEL_NAME} ({CHANNEL_HANDLE}) | "
    f"Engines={len(SPEC['engines'])} | Palettes={len(SPEC['palettes'])} | "
    f"Target={VIDEO_WIDTH}x{VIDEO_HEIGHT}@{FPS}fps"
)
