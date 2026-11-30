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

# مفاتيح محفوظة احتياطياً في المستودع (غير مستخدمة في وضع الفيديو الحقيقي 100%)
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

# --- قائمة احتياطية افتراضية (تُستخدم فقط إذا تعذّر الاتصال بقائمة Groq) ---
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
    """يرتّب النماذج المتاحة في حسابك من الأقوى للأخف لكتابة وتدقيق الكوميديا."""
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

    # تفضيل النماذج غير المخصصة فقط للتفكير الطويل إذا توفرت بدائل أسرع لـ JSON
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
            print(f"[Config] Groq model discovery HTTP {resp.status_code}: {resp.text[:180]}")
            return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS)

        raw_models = resp.json().get("data") or []
        active_ids = [
            str(m.get("id", "")).strip()
            for m in raw_models
            if m.get("id") and m.get("active", True) is not False
        ]

        if not active_ids:
            print("[Config] WARNING: Groq returned 0 active models for this API key. Check Groq Console limits/permissions.")
            return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS)

        text_candidates = [
            mid for mid in active_ids
            if not any(bad in mid.lower() for bad in excluded)
        ]
        # احتياطي أخير إذا كانت كل النماذج المتاحة من فئة مستثناة جزئياً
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

        print(f"[Config] Auto-discovered {len(active_ids)} active Groq model(s) on your account.")
        print(f"[Config] Text models priority: {selected_text}")
        print(f"[Config] Vision models priority: {selected_vision or 'None (OpenCV pre-scan active)'}")
        return selected_text, selected_vision
    except Exception as e:
        print(f"[Config] Groq auto-discovery skipped ({str(e)[:140]}); using defaults.")
        return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS)


# --- نماذج الذكاء الاصطناعي (مكتشفة تلقائياً من حسابك في Groq) ---
GROQ_TEXT_MODELS, GROQ_VISION_MODELS = _discover_groq_models(GROQ_API_KEY)

# --- مفاتيح التحكم والطابور ---
PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1

# --- مواصفات YouTube Shorts المثالية ---
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = 18.0
MAX_DURATION = 46.0

# --- ضوابط العقل المدبر (السيناريو القصير السريع) ---
MIN_SCRIPT_WORDS = 48
MAX_SCRIPT_WORDS = 95
MIN_BRAIN_QA_SCORE = 7

# --- ضوابط سكانار الجودة (Pre-Clip + Final Video QA) ---
MIN_CLIP_WIDTH = 640
MIN_CLIP_HEIGHT = 480
MIN_CLIP_MOTION = 1.35      # يرفض اللقطات الجامدة/الميتة
MAX_CLIP_MOTION = 36.0      # يرفض الاهتزاز المفرط والضبابية
MIN_VIDEO_LAPLACIAN = 32.0  # حد الحدة المناسب للفيديو الطبيعي الحقيقي
MAX_BLACK_RATIO = 0.04      # أقصى نسبة شاشات سوداء مسموحة (4%)
MAX_FREEZE_SEC = 0.90       # أقصى تجمّد مسموح لإطار واحد
