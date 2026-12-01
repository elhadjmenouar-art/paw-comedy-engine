import json
import os
import requests


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# --- تحميل ملف المعيار الرسمي للقناة (style_benchmark.json) ---
BENCHMARK_FILE = "style_benchmark.json"


def _load_benchmark() -> dict:
    if os.path.exists(BENCHMARK_FILE):
        try:
            with open(BENCHMARK_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[Config] Warning reading {BENCHMARK_FILE}: {e}")
    return {
        "pacing_targets": {
            "min_duration_sec": 16.0,
            "max_duration_sec": 29.0,
            "ideal_words_per_sec_min": 2.3,
            "ideal_words_per_sec_max": 3.8,
        },
        "banned_ai_cliches": ["mic drop", "feathered", "runway", "dive in", "buckle up", "furry friend"],
        "few_shot_scripts": {},
    }


BENCHMARK = _load_benchmark()

# --- مفاتيح الـ API المربوطة في GitHub Secrets ---
PIXABAY_API_KEY = os.getenv("PIXABAY_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
BUFFER_API_KEY = os.getenv("BUFFER_API_KEY", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()

HTTP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def _discover_cloudflare_account_id(token: str, current_id: str) -> str:
    """يكتشف Account ID تلقائياً عبر توكن Cloudflare إذا لم يكن محفوظاً بشكل منفصل."""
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
                print("[Config] Auto-discovered Cloudflare Account ID for Vision AI.")
                return found_id
    except Exception as e:
        print(f"[Config] Cloudflare account discovery note: {str(e)[:100]}")
    return ""


CLOUDFLARE_ACCOUNT_ID = _discover_cloudflare_account_id(CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID)

CLOUDFLARE_VISION_MODELS = [
    "@cf/meta/llama-3.2-11b-vision-instruct",
    "@cf/llava-hf/llava-1.5-7b-hf",
]

_DEFAULT_GROQ_TEXT_MODELS = [
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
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
        return list(_DEFAULT_GROQ_TEXT_MODELS), [], []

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
            return list(_DEFAULT_GROQ_TEXT_MODELS), [], []

        raw_models = resp.json().get("data") or []
        active_ids = [
            str(m.get("id", "")).strip()
            for m in raw_models
            if m.get("id") and m.get("active", True) is not False
        ]
        if not active_ids:
            return list(_DEFAULT_GROQ_TEXT_MODELS), [], []

        text_cands = [mid for mid in active_ids if not any(b in mid.lower() for b in excluded_text)]
        text_cands.sort(key=_score_text_model, reverse=True)
        selected_text = text_cands[:6] if text_cands else list(_DEFAULT_GROQ_TEXT_MODELS)

        vision_cands = [mid for mid in text_cands if any(h in mid.lower() for h in vision_hints)]
        vision_cands.sort(key=_score_text_model, reverse=True)
        selected_vision = vision_cands[:4]

        tts_cands = [
            mid for mid in active_ids
            if any(h in mid.lower() for h in tts_hints) and "arabic" not in mid.lower()
        ]

        vision_status = selected_vision or (["Cloudflare Vision AI"] if CLOUDFLARE_ACCOUNT_ID else ["OpenCV Motion QA"])
        print(f"[Config] Text: {selected_text[:3]} | Vision: {vision_status} | TTS: Kokoro-82M")
        return selected_text, selected_vision, tts_cands
    except Exception:
        return list(_DEFAULT_GROQ_TEXT_MODELS), [], []


GROQ_TEXT_MODELS, GROQ_VISION_MODELS, GROQ_TTS_MODELS = _discover_groq_models(GROQ_API_KEY)

# --- إعدادات الأصوات الحيوية (إزالة الأصوات الوثائقية الجافة وتنويع الشخصيات) ---
KOKORO_MODEL_PATH = os.path.join("kokoro_models", "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join("kokoro_models", "voices-v1.0.bin")

KOKORO_VOICES_BY_MODE = {
    "mashup_pet_dubbing": ["af_heart", "am_adam", "af_bella", "am_fenrir", "bf_emma", "af_sarah"],
    "weird_behavior_hook": ["af_bella", "am_adam", "af_heart", "bf_emma"],
    "active_single_dub": ["am_fenrir", "af_heart", "am_adam", "af_bella"],
}

EDGE_TTS_VOICES_BY_MODE = {
    "mashup_pet_dubbing": ["en-US-EmmaMultilingualNeural", "en-US-AndrewMultilingualNeural", "en-US-BrianMultilingualNeural"],
    "weird_behavior_hook": ["en-US-EmmaMultilingualNeural", "en-US-AndrewMultilingualNeural"],
    "active_single_dub": ["en-US-AndrewMultilingualNeural", "en-US-EmmaMultilingualNeural"],
}

# --- مكتبة الحيوانات النشطة لأنماط الدبلجة (1 و2 و3) ---
ACTIVE_ANIMAL_POOL = [
    {"animal": "cat", "queries": ["cat playing", "kitten jumping", "funny cat", "cat chasing"]},
    {"animal": "dog", "queries": ["puppy playing", "dog running", "funny dog", "dog jumping"]},
    {"animal": "raccoon", "queries": ["raccoon eating", "raccoon", "cute raccoon"]},
    {"animal": "squirrel", "queries": ["squirrel eating", "squirrel jumping", "squirrel"]},
    {"animal": "duck", "queries": ["ducklings running", "ducks walking", "funny duck"]},
    {"animal": "monkey", "queries": ["monkey playing", "funny monkey", "baby monkey"]},
    {"animal": "goat", "queries": ["baby goat jumping", "goat playing", "funny goat"]},
    {"animal": "penguin", "queries": ["penguin walking", "penguins snow", "penguin"]},
    {"animal": "hamster", "queries": ["hamster eating", "guinea pig eating", "hamster"]},
    {"animal": "fox", "queries": ["fox playing", "red fox snow", "fox jumping"]},
    {"animal": "otter", "queries": ["otter playing", "otter swimming", "cute otter"]},
    {"animal": "rabbit", "queries": ["rabbit jumping", "bunny eating", "funny rabbit"]},
]

# --- مواضيع نمط الفضول وتفسير التصرّفات الغريبة (أسلوب الفيديو #5) ---
WEIRD_BEHAVIOR_TOPICS = [
    "Why you should never pet a cat when its pupils suddenly turn huge and black",
    "Why dogs spin in three circles before lying down on a soft couch",
    "Why cats knock your cup off the table while staring right into your soul",
    "Why dogs tilt their heads sharply whenever you talk to them",
    "Why your cat suddenly sprints across the house at 3 AM for zero reason",
    "Why dogs kick grass violently right after using the bathroom",
    "Why cats slow-blink at you and why staring back too hard breaks their trust",
    "Why cats knead your stomach like bread dough even when their claws hurt",
    "Why dogs follow you straight into the bathroom and guard the door",
    "Why cats chatter like tiny robots when they spot a bird outside the window",
    "Why dogs carry one random shoe around the house whenever you come home",
    "Why cats bring you random socks or toys at night like they are feeding you",
]

# --- مسارات العمل والطابور ---
PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1

# --- مواصفات YouTube Shorts المستخرجة من المعيار ---
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = float(BENCHMARK.get("pacing_targets", {}).get("min_duration_sec", 16.0))
MAX_DURATION = float(BENCHMARK.get("pacing_targets", {}).get("max_duration_sec", 29.0))
TARGET_LUFS = -14.0

# --- معايير السكانار (أولوية للحركة والعفوية بدل التشدد في 4K الجامد) ---
MIN_BRAIN_QA_SCORE = 8
MIN_VISION_QA_SCORE = 7
MIN_RAW_CLIP_LAPLACIAN = 14.0
MIN_VIDEO_LAPLACIAN = 16.0
MIN_FINAL_MOTION = 0.85
MAX_BLACK_RATIO = 0.03
MAX_FREEZE_SEC = 1.45
