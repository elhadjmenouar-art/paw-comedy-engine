import os
import requests


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# --- مفاتيح الـ API (من GitHub Secrets) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
PIXABAY_API_KEY = os.getenv("PIXABAY_API_KEY", "").strip()
PEXELS_API_KEY = os.getenv("PEXELS_API_KEY", "").strip()  # اختياري للمستقبل
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "").strip()

# مفاتيح محفوظة احتياطياً
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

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
    """يكتشف تلقائياً نماذج النصوص والرؤية النشطة والمتاحة فعلياً لحسابك في Groq."""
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

# --- مسارات العمل والمكتبة الدائمة لميمز الكروما ---
PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
CAT_MEME_ASSETS_DIR = "assets/cat_memes"
MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1

# --- كتالوج مشاعر ميمز القطط (كروما خضراء متحركة بصوتها الحقيقي) ---
CAT_MEME_CATALOG = {
    "happy": {
        "queries": [
            "happy happy happy cat meme green screen",
            "jumping happy cat green screen meme",
        ],
        "fallback": "dancing",
    },
    "sad": {
        "queries": [
            "banana cat crying green screen meme",
            "sad crying cat meme green screen",
        ],
        "fallback": "crying",
    },
    "angry": {
        "queries": [
            "angry screaming cat meme green screen",
            "angry yelling cat green screen meme",
        ],
        "fallback": "talking",
    },
    "shocked": {
        "queries": [
            "huh cat meme green screen",
            "shocked surprised cat meme green screen",
        ],
        "fallback": "side_eye",
    },
    "talking": {
        "queries": [
            "talking cat meme green screen",
            "yapping cat arguing green screen meme",
        ],
        "fallback": "angry",
    },
    "side_eye": {
        "queries": [
            "side eye cat meme green screen",
            "staring judgmental cat green screen meme",
        ],
        "fallback": "shocked",
    },
    "crying": {
        "queries": [
            "crying cat meme green screen",
            "sad meow cat green screen meme",
        ],
        "fallback": "sad",
    },
    "dancing": {
        "queries": [
            "chipi chipi chapa chapa cat green screen",
            "dancing cat meme green screen",
        ],
        "fallback": "happy",
    },
    "typing": {
        "queries": [
            "cat typing fast green screen meme",
            "cat working laptop green screen meme",
        ],
        "fallback": "talking",
    },
    "eating": {
        "queries": [
            "crunchy cat eating green screen meme",
            "cat eating food meme green screen",
        ],
        "fallback": "happy",
    },
    "tired": {
        "queries": [
            "tired exhausted cat green screen meme",
            "cat staring blankly green screen meme",
        ],
        "fallback": "side_eye",
    },
    "laughing": {
        "queries": [
            "laughing pointing cat meme green screen",
            "cat laughing green screen meme",
        ],
        "fallback": "happy",
    },
}

VALID_EMOTIONS = list(CAT_MEME_CATALOG.keys())

# --- مواصفات YouTube Shorts المثالية لقالب POV Cat Memes ---
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = 13.0
MAX_DURATION = 38.0
TARGET_LUFS = -14.0

# --- ضوابط العقل المدبر وسكانار الجودة ---
MIN_BRAIN_QA_SCORE = 7
MIN_CLIP_WIDTH = 640
MIN_CLIP_HEIGHT = 480
MIN_VIDEO_LAPLACIAN = 24.0
MIN_FINAL_MOTION = 0.70
MAX_BLACK_RATIO = 0.04
MAX_FREEZE_SEC = 1.40
MAX_GREEN_RESIDUE_RATIO = 0.14  # يرفض الفيديو إذا فشل عزل الكروما وبقيت مساحات خضراء
