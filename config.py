import os
import requests


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# --- مفاتيح الـ API (مربوطة مسبقاً في GitHub Secrets) ---
PIXABAY_API_KEY = os.getenv("PIXABAY_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "").strip()

HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# --- نماذج Groq الافتراضية + الاكتشاف التلقائي للنماذج النشطة ---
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
    if not api_key:
        return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS), []

    excluded_text = (
        "whisper", "tts", "playai", "orpheus", "guard", "safeguard",
        "embed", "rerank", "moderation", "audio", "speech", "compound",
    )
    vision_hints = (
        "vision", "llama-4-scout", "llama-4-maverick", "llava", "pixtral", "-vl", "vl-", "multimodal",
    )
    tts_hints = ("playai-tts", "orpheus")

    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[Config] Groq discovery HTTP {resp.status_code}: {resp.text[:160]}")
            return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS), []

        raw_models = resp.json().get("data") or []
        active_ids = [
            str(m.get("id", "")).strip()
            for m in raw_models
            if m.get("id") and m.get("active", True) is not False
        ]
        if not active_ids:
            return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS), []

        text_cands = [mid for mid in active_ids if not any(b in mid.lower() for b in excluded_text)]
        text_cands.sort(key=_score_text_model, reverse=True)
        selected_text = text_cands[:6] if text_cands else list(_DEFAULT_GROQ_TEXT_MODELS)

        vision_cands = [mid for mid in text_cands if any(h in mid.lower() for h in vision_hints)]
        vision_cands.sort(key=_score_text_model, reverse=True)
        selected_vision = vision_cands[:4] or list(_DEFAULT_GROQ_VISION_MODELS)

        tts_cands = [
            mid for mid in active_ids
            if any(h in mid.lower() for h in tts_hints) and "arabic" not in mid.lower()
        ]

        print(f"[Config] Auto-discovered {len(active_ids)} active Groq model(s).")
        print(f"[Config] Text: {selected_text[:3]} | Vision: {selected_vision[:2]} | TTS: {tts_cands or 'Local Kokoro'}")
        return selected_text, selected_vision, tts_cands
    except Exception as e:
        print(f"[Config] Groq discovery skipped ({str(e)[:120]}); using defaults.")
        return list(_DEFAULT_GROQ_TEXT_MODELS), list(_DEFAULT_GROQ_VISION_MODELS), []


GROQ_TEXT_MODELS, GROQ_VISION_MODELS, GROQ_TTS_MODELS = _discover_groq_models(GROQ_API_KEY)

# --- إعدادات الصوت الاحترافي (Kokoro-82M محلي -> Groq TTS -> Edge-TTS) ---
KOKORO_MODEL_PATH = os.path.join("kokoro_models", "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join("kokoro_models", "voices-v1.0.bin")

KOKORO_VOICES_BY_MODE = {
    "pet_inner_thoughts": ["am_michael", "af_heart", "am_fenrir", "af_bella"],
    "funny_animal_facts": ["am_adam", "af_bella", "am_michael", "af_sarah"],
}

EDGE_TTS_VOICES_BY_MODE = {
    "pet_inner_thoughts": ["en-US-AndrewMultilingualNeural", "en-US-EmmaMultilingualNeural"],
    "funny_animal_facts": ["en-US-BrianMultilingualNeural", "en-US-AndrewMultilingualNeural"],
}

# --- موضوعات النوع الأول (دبلجة أفكار الحيوانات - شاهد أولاً ثم اكتب) ---
PET_INNER_THOUGHTS_ANIMALS = [
    {"animal": "cat", "queries": ["funny cat", "cat playing", "kitten playful", "cat curious"]},
    {"animal": "dog", "queries": ["funny dog", "puppy playing", "golden retriever", "dog running"]},
    {"animal": "raccoon", "queries": ["raccoon", "raccoon eating", "cute raccoon"]},
    {"animal": "squirrel", "queries": ["squirrel eating", "funny squirrel", "squirrel park"]},
    {"animal": "duck", "queries": ["duck walking", "ducklings funny", "ducks swimming"]},
    {"animal": "parrot", "queries": ["parrot talking", "funny bird", "cockatoo parrot"]},
    {"animal": "hamster", "queries": ["hamster eating", "cute hamster", "guinea pig"]},
    {"animal": "monkey", "queries": ["funny monkey", "monkey playing", "baboon monkey"]},
    {"animal": "goat", "queries": ["funny goat", "baby goat jumping", "goat playing"]},
    {"animal": "penguin", "queries": ["penguin walking", "penguins funny", "penguin snow"]},
]

# --- موضوعات النوع الثاني (حقائق ومقارنات طريفة بتقطيع سريع) ---
ANIMAL_FACTS_THEMES = [
    "Cat reflexes vs turtle reflexes and why cats treat gravity like a game",
    "3 animals that have zero survival instincts yet somehow still exist",
    "Why dogs tilt their heads and judge every human decision secretly",
    "How raccoons act like tiny masked burglars with PhD-level mischief",
    "Why penguins propose with pebbles and still steal rocks from neighbors",
    "Cat logic vs dog logic when the owner walks through the front door",
    "3 hilariously dramatic animals that fake fainting or freeze under pressure",
    "Why owls look like wise professors while having legs like runway models",
    "Why crows remember human faces and hold petty grudges for years",
    "Why goats climb vertical walls just to stare at humans with attitude",
    "Why hamsters stuff half their body weight into their cheeks like tiny hoarders",
    "Why ducks walk in synchronized squads like they own the entire sidewalk",
]

# --- مسارات العمل والطابور ---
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
MAX_DURATION = 38.0
TARGET_LUFS = -14.0

# --- معايير السكانار الخماسي الصارم ---
MIN_BRAIN_QA_SCORE = 8
MIN_VISION_QA_SCORE = 8
MIN_VIDEO_LAPLACIAN = 24.0
MIN_FINAL_MOTION = 0.70
MAX_BLACK_RATIO = 0.03
MAX_FREEZE_SEC = 1.60
