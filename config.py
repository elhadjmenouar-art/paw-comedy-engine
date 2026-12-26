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
CHANNEL_LANGUAGE = "en-US"
CHANNEL_CATEGORY_ID = "28"  # Science & Technology
SCHEDULE_SLOTS_UTC = list(SPEC.get("schedule_slots_utc", ["14:00", "18:00", "22:00"]))

# LLM API keys (optional; falls back cleanly to local copy bank)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()

# Direct YouTube Data API v3 credentials (strictly from env / GitHub Secrets)
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
YOUTUBE_CLIENT_ID = os.getenv("YOUTUBE_CLIENT_ID", "").strip()
YOUTUBE_CLIENT_SECRET = os.getenv("YOUTUBE_CLIENT_SECRET", "").strip()
YOUTUBE_REFRESH_TOKEN = os.getenv("YOUTUBE_REFRESH_TOKEN", "").strip()

# Telegram digest credentials
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# Pipeline flags & paths
PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
DRY_RUN_PUBLISH = _env_bool("DRY_RUN_PUBLISH", False)
AUTO_PIN_FIRST_COMMENT = _env_bool("AUTO_PIN_FIRST_COMMENT", True)
AUTO_REPLY_COMMENTS = _env_bool("AUTO_REPLY_COMMENTS", False)
AUTO_RETEST_TITLES = _env_bool("AUTO_RETEST_TITLES", False)

QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
STRATEGY_FILE = "growth_strategy.json"
REPORT_FILE = "growth_report.md"
QUOTA_STATE_FILE = "quota_state.json"
PIPELINE_STATUS_FILE = "pipeline_status.json"
REPLIED_COMMENTS_FILE = "replied_comments.json"
RETEST_STATE_FILE = "retest_state.json"
PENDING_POST_PUBLISH_FILE = "pending_post_publish.json"
PENDING_THUMBS_DIR = "pending_thumbnails"

MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1
MAX_AUTO_REPLIES_PER_RUN = 3
AUTO_DELETE_ZERO_VIEW_VIDEOS = False  # Policy decision: keep & retest; never auto-delete

_VSPEC = SPEC.get("video_spec", {})
VIDEO_WIDTH = int(_VSPEC.get("width", 1080))
VIDEO_HEIGHT = int(_VSPEC.get("height", 1920))
FPS = int(_VSPEC.get("fps", 60))
MIN_DURATION = float(_VSPEC.get("min_duration_sec", 24.0))
MAX_DURATION = float(_VSPEC.get("max_duration_sec", 48.0))
TARGET_LUFS = float(_VSPEC.get("target_lufs", -14.0))

# Honest QA Thresholds (single source of truth across qa_gates.py and video_and_qa.py)
MIN_ROI_BRIGHTNESS = 2.0
MIN_ROI_MOTION = 0.35
MAX_FREEZE_SEC = 6.0

print(
    f"[Config] Channel={CHANNEL_NAME} ({CHANNEL_HANDLE}) | "
    f"Engines={len(SPEC['engines'])} | Palettes={len(SPEC['palettes'])} | "
    f"Target={VIDEO_WIDTH}x{VIDEO_HEIGHT}@{FPS}fps"
)
