import os

# --- إعدادات التشغيل ---
VIDEOS_PER_RUN = 2          # عدد الفيديوهات في كل تشغيل
DRY_RUN = True              # True = حفظ الفيديوهات للمعاينة فقط | False = النشر التلقائي لاحقاً
OUTPUT_DIR = "output"

# --- إعدادات الفيديو والجودة ---
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = 15           # الحد الأدنى المقبول في فحص الجودة (بالثواني)
MAX_DURATION = 55           # الحد الأقصى للـ Shorts (بالثواني)

# --- إعدادات الصوت (أمريكي واقعي) ---
TTS_VOICE = "en-US-AndrewNeural"  # صوت أمريكي طبيعي ومعبر جداً للكوميديا الساخرة
TTS_RATE = "+8%"                  # تسريع خفيف لرفع الإيقاع ومنع الملل

# --- إعدادات الترجمة الاحترافية (ASS) ---
SUBTITLE_FONT = "DejaVu Sans"
SUBTITLE_FONT_SIZE = 78
SUBTITLE_HIGHLIGHT_COLOR = "&H0000FFFF"  # أصفر فاقع للكلمة المنطوقة حالياً (BGR)
SUBTITLE_NORMAL_COLOR = "&H00FFFFFF"     # أبيض لباقي الكلمات

# --- المفاتيح (تُقرأ تلقائياً من GitHub Secrets) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")

# --- مواضيع بحث الترند الأمريكي ---
TREND_QUERIES = [
    "funny cat office worker shorts",
    "relatable pet paying rent comedy shorts",
    "funny dog corporate job meme shorts"
]
