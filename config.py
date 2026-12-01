import os
import random
import requests


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# --- مفاتيح الـ API (من GitHub Secrets) ---
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "").strip()

HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# --- قائمة احتياطية لنماذج Groq ---
_DEFAULT_GROQ_TEXT_MODELS = [
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]

_DEFAULT_GROQ_VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-16e-instruct",
]


def _score_text_model(model_id: str) -> int:
    mid = model_id.lower()
    score = 0
    if "llama-3.3-70b" in mid:
        score += 120
    elif "llama-4-maverick" in mid:
        score += 115
    elif "llama-4-scout" in mid:
        score += 110
    elif "gpt-oss-120b" in mid:
        score += 105
    elif "kimi" in mid:
        score += 100
    elif "qwen" in mid and ("72b" in mid or "32b" in mid):
        score += 95
    elif "deepseek" in mid:
        score += 90
    elif "70b" in mid or "120b" in mid:
        score += 85
    elif "32b" in mid or "20b" in mid or "17b" in mid:
        score += 75
    elif "versatile" in mid or "instruct" in mid:
        score += 65
    elif "8b" in mid or "instant" in mid:
        score += 55
    else:
        score += 40
    if "preview" in mid:
        score -= 3
    return score


def _discover_groq_models(api_key: str) -> tuple:
    """يكتشف تلقائياً نماذج النصوص والرؤية النشطة والمتاحة فعلياً في حسابك على Groq."""
    if not api_key:
        return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS)

    excluded = (
        "whisper", "tts", "playai", "orpheus", "guard", "safeguard",
        "embed", "rerank", "moderation", "audio", "speech", "compound",
    )
    vision_hints = (
        "vision", "llama-4-scout", "llama-4-maverick", "llava", "pixtral", "-vl", "vl-", "multimodal",
    )

    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[Config] Groq discovery HTTP {resp.status_code}: {resp.text[:160]}")
            return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS)

        raw_models = resp.json().get("data") or []
        active_ids = [
            str(m.get("id", "")).strip()
            for m in raw_models
            if m.get("id") and m.get("active", True) is not False
        ]
        if not active_ids:
            return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS)

        text_candidates = [
            mid for mid in active_ids
            if not any(bad in mid.lower() for bad in excluded)
        ]
        if not text_candidates:
            strict_non_text = ("whisper", "tts", "playai", "orpheus", "guard", "embed", "audio", "speech")
            text_candidates = [
                mid for mid in active_ids
                if not any(bad in mid.lower() for bad in strict_non_text)
            ]

        text_candidates.sort(key=_score_text_model, reverse=True)
        selected_text = text_candidates[:6] if text_candidates else list(_DEFAULT_GROQ_TEXT_MODELS)

        vision_candidates = [
            mid for mid in text_candidates
            if any(h in mid.lower() for h in vision_hints)
        ]
        vision_candidates.sort(key=_score_text_model, reverse=True)
        selected_vision = vision_candidates[:4]

        print(f"[Config] Auto-discovered {len(active_ids)} active Groq model(s).")
        print(f"[Config] Text models: {selected_text}")
        print(f"[Config] Vision models: {selected_vision or 'None (OpenCV QA active)'}")
        return selected_text, selected_vision
    except Exception as e:
        print(f"[Config] Groq discovery skipped ({str(e)[:120]}); using defaults.")
        return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS)


GROQ_TEXT_MODELS, GROQ_VISION_MODELS = _discover_groq_models(GROQ_API_KEY)

# --- خوادم Cobalt الوسيطة وواجهات Piped / Invidious الاحتياطية ---
_DEFAULT_COBALT_INSTANCES = [
    "https://cobalt-api.meowing.de",
    "https://cobalt-backend.canine.tools",
    "https://capi.3kh0.net",
    "https://cobalt.kwiatekmiki.com",
    "https://api.cobalt.tools",
]

PIPED_INSTANCES = [
    "https://pipedapi.kavin.rocks",
    "https://pipedapi.adminforge.de",
    "https://api.piped.private.coffee",
    "https://pipedapi.drgns.space",
    "https://pipedapi.smnz.de",
]

INVIDIOUS_INSTANCES = [
    "https://inv.nadeko.net",
    "https://invidious.nerdvpn.de",
    "https://iv.datura.network",
    "https://invidious.jing.rocks",
    "https://invidious.privacyredirect.com",
]


def discover_cobalt_instances() -> list:
    """يكتشف خوادم Cobalt النشطة تلقائياً مع دمج القائمة الاحتياطية وتدويرها."""
    urls = list(_DEFAULT_COBALT_INSTANCES)
    try:
        resp = requests.get(
            "https://instances.cobalt.best/api/instances.json",
            headers={"User-Agent": HTTP_USER_AGENT},
            timeout=6,
        )
        if resp.status_code == 200 and isinstance(resp.json(), list):
            live = []
            for item in resp.json():
                if not isinstance(item, dict):
                    continue
                if item.get("online") and item.get("api") and not item.get("auth"):
                    api_url = str(item["api"]).strip().rstrip("/")
                    if not api_url.startswith("http"):
                        api_url = "https://" + api_url
                    if api_url not in live:
                        live.append(api_url)
            if live:
                random.shuffle(live)
                urls = live[:6] + [u for u in urls if u not in live]
    except Exception:
        random.shuffle(urls)
    return urls


COBALT_INSTANCES = discover_cobalt_instances()

# --- استعلامات الكوميديا الواقعية الإنجليزية المرخّصة (Creative Commons) ---
CC_COMEDY_QUERIES = [
    "stand up comedy crowd work",
    "funny stand up comedy club",
    "comedy podcast funny moment",
    "clean stand up comedy hilarious",
    "dating relationships stand up comedy",
    "improv comedy funny scene",
    "funny street interview comedy",
    "work boss stand up comedy",
    "parenting family stand up comedy",
    "comedy open mic best set",
]

# --- مسارات العمل والتحكم بالطابور ---
PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1

# --- مواصفات YouTube Shorts ومعايير القص الآلي ---
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = 18.0
MAX_DURATION = 46.0
TARGET_LUFS = -14.0

# --- حدود الفيديوهات المصدرية (75 ثانية إلى 35 دقيقة) ---
MIN_SOURCE_DURATION = 75
MAX_SOURCE_DURATION = 2100

# --- ضوابط العقل المدبر وسكانار الجودة ---
MIN_BRAIN_QA_SCORE = 7
MIN_VIDEO_LAPLACIAN = 24.0
MIN_FINAL_MOTION = 0.65
MAX_BLACK_RATIO = 0.04
MAX_FREEZE_SEC = 1.60
