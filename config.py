import json
import os
import requests


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


SPEC_FILE = "channel_spec.json"


def _load_spec() -> dict:
    if not os.path.exists(SPEC_FILE):
        raise FileNotFoundError(
            f"Missing required constitution file '{SPEC_FILE}'. Add it to repository root."
        )
    with open(SPEC_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not data.get("illusions") or not data.get("palettes"):
        raise ValueError(f"Invalid '{SPEC_FILE}': must define 'illusions' and 'palettes'.")
    return data


SPEC = _load_spec()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "").strip()

HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _discover_cloudflare_account_id(token: str, current_id: str) -> str:
    if current_id or not token:
        return current_id
    try:
        resp = requests.get(
            "https://api.cloudflare.com/client/v4/accounts",
            headers={"Authorization": f"Bearer {token}"},
            timeout=15,
        )
        if resp.status_code == 200:
            accs = resp.json().get("result") or []
            if accs and accs[0].get("id"):
                found_id = str(accs[0]["id"]).strip()
                print("[Config] Auto-discovered Cloudflare Account ID.")
                return found_id
    except Exception as e:
        print(f"[Config] Cloudflare discovery note: {str(e)[:90]}")
    return ""


CLOUDFLARE_ACCOUNT_ID = _discover_cloudflare_account_id(CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID)

CLOUDFLARE_TEXT_MODELS = [
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "@cf/meta/llama-3.1-8b-instruct",
]

_DEFAULT_GROQ_TEXT_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
]


def _score_text_model(model_id: str) -> int:
    mid = model_id.lower()
    if "llama-3.3-70b" in mid:
        return 130
    if "llama-3.1-8b-instant" in mid:
        return 120
    if "llama-4" in mid:
        return 115
    if "qwen" in mid and "32b" in mid:
        return 100
    if "gpt-oss-120b" in mid:
        return 95
    if "70b" in mid:
        return 85
    if "8b" in mid or "instant" in mid:
        return 80
    return 50


def _discover_groq_text_models(api_key: str) -> list:
    if not api_key:
        return list(_DEFAULT_GROQ_TEXT_MODELS)

    excluded = (
        "whisper", "tts", "playai", "orpheus", "guard", "safeguard",
        "embed", "rerank", "moderation", "audio", "speech", "compound",
        "vision", "llava", "pixtral",
    )
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if resp.status_code != 200:
            return list(_DEFAULT_GROQ_TEXT_MODELS)
        raw_models = resp.json().get("data") or []
        active_ids = [
            str(m.get("id", "")).strip()
            for m in raw_models
            if m.get("id") and m.get("active", True) is not False
        ]
        cands = [mid for mid in active_ids if not any(b in mid.lower() for b in excluded)]
        cands.sort(key=_score_text_model, reverse=True)
        selected = cands[:6] if cands else list(_DEFAULT_GROQ_TEXT_MODELS)
        print(
            f"[Config] Channel: {SPEC.get('channel_name')} | "
            f"Engines={len(SPEC['illusions'])} | FPS={SPEC['video_spec']['fps']} | "
            f"Text={selected[:3]}"
        )
        return selected
    except Exception:
        return list(_DEFAULT_GROQ_TEXT_MODELS)


GROQ_TEXT_MODELS = _discover_groq_text_models(GROQ_API_KEY)

# --- Voice Settings (loaded from channel_spec.json) ---
_VOICE = SPEC.get("voice_spec", {})
KOKORO_MODEL_PATH = os.path.join("kokoro_models", "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join("kokoro_models", "voices-v1.0.bin")
PRIMARY_EDGE_VOICE = str(_VOICE.get("primary_edge_voice", "en-US-ChristopherNeural"))
BACKUP_EDGE_VOICES = list(_VOICE.get("backup_edge_voices", ["en-US-AndrewMultilingualNeural", "en-US-GuyNeural"]))
EDGE_RATE = str(_VOICE.get("edge_rate", "+6%"))
EDGE_PITCH = str(_VOICE.get("edge_pitch", "-1Hz"))
PRIMARY_KOKORO_VOICE = str(_VOICE.get("primary_kokoro_voice", "am_liam"))
BACKUP_KOKORO_VOICES = list(_VOICE.get("backup_kokoro_voices", ["af_heart", "af_bella"]))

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
MIN_DURATION = float(_VSPEC.get("min_duration_sec", 15.5))
MAX_DURATION = float(_VSPEC.get("max_duration_sec", 24.5))
TARGET_LUFS = float(_VSPEC.get("target_lufs", -14.0))

# --- Strict QA Thresholds ---
MAX_CAPTION_WIDTH_PX = 830
MIN_ROI_BRIGHTNESS = 5.5
MIN_ROI_MOTION = 0.45
MAX_FREEZE_SEC = 2.0
