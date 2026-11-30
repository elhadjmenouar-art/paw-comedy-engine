import os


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

# --- نماذج الذكاء الاصطناعي (Groq المجاني مع بدائل تلقائية) ---
GROQ_TEXT_MODELS = [
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
]

GROQ_VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-16e-instruct",
]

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
