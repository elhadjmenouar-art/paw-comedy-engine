import os

# --- التحكم في التشغيل والطابور الذكي ---
PAUSE_PIPELINE = os.getenv("PAUSE_PIPELINE", "false").strip().lower() in ("1", "true", "yes", "on")
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "tmp_work"
HISTORY_FILE = "history.json"
MAX_QUEUE_SIZE = 3          # يتوقف الإنتاج تلقائياً (Fast Early-Exit) عند وجود 3 فيديوهات جاهزة
VIDEOS_PER_RUN = 1          # فيديو واحد فائق الجودة في كل تشغيل للحفاظ على الجودة والدقائق

# --- إعدادات الفيديو والإيقاع السريع ---
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = 18.0         # الحد الأدنى المقبول في السكانار (ثانية)
MAX_DURATION = 55.0         # الحد الأقصى الآمن لـ YouTube Shorts (ثانية)
TARGET_MIN_SHOTS = 16       # الحد الأدنى لعدد اللقطات البصرية في الفيديو
TARGET_MAX_SHOTS = 24       # الحد الأقصى لعدد اللقطات البصرية في الفيديو

# --- عتبات السكانار وفحص الجودة (QA Scanner) ---
MIN_IMAGE_LAPLACIAN = 35.0  # الحد الأدنى لحدة كل صورة مولّدة قبل المونتاج
MIN_VIDEO_LAPLACIAN = 30.0  # الحد الأدنى لحدة الإطارات في الفيديو النهائي
MAX_BLACK_RATIO = 0.04      # أقصى نسبة مسموحة للشاشة السوداء
MAX_FREEZE_SEC = 2.4        # أقصى مدة مسموحة لتجمّد الإطار
ENABLE_VISION_QA = os.getenv("ENABLE_VISION_QA", "true").strip().lower() in ("1", "true", "yes", "on")

# --- إعدادات الصوت الأمريكي والترجمة (ASS) ---
TTS_RATE = "+8%"
SUBTITLE_FONT = "DejaVu Sans"
SUBTITLE_FONT_SIZE = 74
SUBTITLE_HIGHLIGHT_COLOR = "&H0000FFFF"  # أصفر فاقع للكلمة النشطة (BGR)
SUBTITLE_NORMAL_COLOR = "&H00FFFFFF"     # أبيض لباقي الكلمات

# --- دستور الشخصيات الثابتة للقناة (تناسق بصري + هوية محبوبة) ---
CHARACTER_BIBLE = {
    "barnaby_cat": {
        "name": "Barnaby",
        "species": "cat",
        "voice": "en-US-AndrewNeural",
        "personality": "dramatic, entitled, petty orange tabby cat who always thinks he is the victim",
        "visual_anchor": (
            "Barnaby, a chubby fluffy orange tabby cat with wide dramatic green eyes, "
            "a tiny crooked navy bowtie collar, highly expressive face"
        ),
    },
    "cooper_dog": {
        "name": "Cooper",
        "species": "dog",
        "voice": "en-US-BrianNeural",
        "personality": "chaotic, overly confident golden retriever caught red-handed doing ridiculous things",
        "visual_anchor": (
            "Cooper, a golden retriever dog with messy golden fur, big guilty puppy eyes, "
            "a red plaid bandana around his neck, hilarious expressive face"
        ),
    },
    "luna_cat": {
        "name": "Luna",
        "species": "cat",
        "voice": "en-US-AvaNeural",
        "personality": "sarcastic, brutally honest tuxedo cat who judges humans like a strict critic",
        "visual_anchor": (
            "Luna, a sleek black-and-white tuxedo cat with sharp judgmental amber eyes, "
            "wearing tiny round reading glasses perched on her nose"
        ),
    },
    "bandit_raccoon": {
        "name": "Bandit",
        "species": "raccoon",
        "voice": "en-US-ChristopherNeural",
        "personality": "scheming street-smart raccoon treating everyday human places like high-stakes heists",
        "visual_anchor": (
            "Bandit, a fluffy gray raccoon with a distinct black eye mask, mischievous grin, "
            "wearing a miniature worn denim vest"
        ),
    },
}

# --- المفاتيح (تُقرأ تلقائياً من GitHub Secrets) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "").strip()

# --- استعلامات صائد الترند الحديث (آخر 30 يوماً) ---
TREND_QUERIES = [
    "funny cat comedy story shorts",
    "guilty dog funny voiceover shorts",
    "cat judging owner funny shorts",
    "funny pet drama comedy shorts",
    "animals acting like humans funny shorts",
]
