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
            "max_duration_sec": 30.0,
            "ideal_words_per_sec_min": 2.2,
            "ideal_words_per_sec_max": 3.8,
        },
        "banned_ai_cliches": [
            "mic drop", "feathered", "runway", "dive in", "buckle up",
            "game changer", "furry friend", "furry friends", "let's explore",
            "in this video", "hello guys", "welcome back", "nature is amazing",
            "prepare to be amazed", "unleash", "masterpiece", "symphony",
        ],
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
        print(f"[Config] Cloudflare discovery note: {str(e)[:100]}")
    return ""


CLOUDFLARE_ACCOUNT_ID = _discover_cloudflare_account_id(CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID)

CLOUDFLARE_VISION_MODELS = [
    "@cf/meta/llama-3.2-11b-vision-instruct",
    "@cf/llava-hf/llava-1.5-7b-hf",
]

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
        return 120  # حصة مجانية عالية جداً واستجابة سريعة ضد 429
    if "llama-4-maverick" in mid:
        return 115
    if "llama-4-scout" in mid:
        return 110
    if "qwen" in mid and "32b" in mid:
        return 100
    if "gpt-oss-120b" in mid:
        return 95
    if "gpt-oss-20b" in mid:
        return 90
    if "70b" in mid:
        return 85
    if "8b" in mid or "instant" in mid:
        return 80
    return 50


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
        print(f"[Config] Mode: Mode-5 Only | Text: {selected_text[:3]} | Vision: {vision_status} | TTS: Kokoro-82M")
        return selected_text, selected_vision, tts_cands
    except Exception:
        return list(_DEFAULT_GROQ_TEXT_MODELS), [], []


GROQ_TEXT_MODELS, GROQ_VISION_MODELS, GROQ_TTS_MODELS = _discover_groq_models(GROQ_API_KEY)

# --- أصوات Kokoro الأمريكية الحيوية (متوافقة 100% مع lang='en-us') ---
KOKORO_MODEL_PATH = os.path.join("kokoro_models", "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join("kokoro_models", "voices-v1.0.bin")

KOKORO_VOICES_BY_MODE = {
    "weird_behavior_hook": ["af_heart", "af_bella", "am_adam", "af_sarah"],
}

EDGE_TTS_VOICES_BY_MODE = {
    "weird_behavior_hook": ["en-US-EmmaMultilingualNeural", "en-US-AndrewMultilingualNeural"],
}

# --- 30 موضوعاً قوياً للنمط الخامس (تصرفات حقيقية لقطط وكلاب وحيوانات لقطاتها متوفرة بكثرة على Pixabay) ---
WEIRD_BEHAVIOR_TOPICS = [
    {
        "slug": "cat_huge_pupils_never_pet",
        "animal": "cat",
        "topic": "Why you should never pet a cat when its pupils suddenly turn huge and black",
        "safe_fallbacks": ["cat eyes", "cat face", "cat", "kitten", "cat playing", "cute cat"],
    },
    {
        "slug": "dog_head_tilt_secret",
        "animal": "dog",
        "topic": "Why dogs tilt their heads sharply whenever you talk to them",
        "safe_fallbacks": ["dog face", "dog", "puppy", "golden retriever", "cute dog", "dog portrait"],
    },
    {
        "slug": "cat_kneading_dough",
        "animal": "cat",
        "topic": "Why your cat kneads your stomach like bread dough even when their claws hurt",
        "safe_fallbacks": ["cat paws", "cat sleeping", "cat", "kitten", "cat bed", "cute cat"],
    },
    {
        "slug": "dog_spin_circles_bed",
        "animal": "dog",
        "topic": "Why dogs spin in circles before lying down on a soft couch or bed",
        "safe_fallbacks": ["dog sleeping", "dog couch", "dog", "puppy", "dog resting", "cute dog"],
    },
    {
        "slug": "cat_slow_blink_trust",
        "animal": "cat",
        "topic": "Why cats slow-blink at you and why staring back too hard breaks their trust",
        "safe_fallbacks": ["cat eyes", "cat face", "cat", "cute cat", "cat portrait", "kitten"],
    },
    {
        "slug": "cat_belly_trap_warning",
        "animal": "cat",
        "topic": "Why a cat rolling onto its back to show its belly is actually a trap",
        "safe_fallbacks": ["cat playing", "cat lying", "cat", "kitten", "cute cat", "cat paws"],
    },
    {
        "slug": "dog_kick_grass_after",
        "animal": "dog",
        "topic": "Why dogs kick grass wildly with their back paws right after walking on the lawn",
        "safe_fallbacks": ["dog grass", "dog park", "dog running", "dog", "dog walking", "puppy"],
    },
    {
        "slug": "cat_3am_zoomies_reason",
        "animal": "cat",
        "topic": "Why your cat suddenly sprints across the house at 3 AM for zero reason",
        "safe_fallbacks": ["cat running", "cat jumping", "cat playing", "cat", "kitten", "cat eyes"],
    },
    {
        "slug": "cat_chattering_at_birds",
        "animal": "cat",
        "topic": "Why cats sit by the window and make weird clicking sounds at birds outside",
        "safe_fallbacks": ["cat window", "bird", "cat watching", "cat face", "cat", "cat eyes"],
    },
    {
        "slug": "dog_lean_against_legs",
        "animal": "dog",
        "topic": "Why dogs press their whole body weight against your legs like they want a hug",
        "safe_fallbacks": ["dog owner", "dog", "golden retriever", "puppy", "dog portrait", "cute dog"],
    },
    {
        "slug": "cat_head_bunting_claim",
        "animal": "cat",
        "topic": "Why your cat rubs its forehead and cheeks against your face every morning",
        "safe_fallbacks": ["cat face", "cute cat", "cat", "kitten", "cat portrait", "cat eyes"],
    },
    {
        "slug": "dog_sleeping_belly_up",
        "animal": "dog",
        "topic": "What it actually means when your dog sleeps completely upside down with paws in the air",
        "safe_fallbacks": ["dog sleeping", "puppy sleeping", "dog", "dog resting", "cute dog", "dog couch"],
    },
    {
        "slug": "cat_staring_blank_wall",
        "animal": "cat",
        "topic": "Why cats freeze and stare intensely at a completely empty wall like they see a ghost",
        "safe_fallbacks": ["cat eyes", "cat watching", "cat face", "cat", "black cat", "cat portrait"],
    },
    {
        "slug": "dog_sighing_dramatically",
        "animal": "dog",
        "topic": "Why your dog lets out a loud dramatic sigh like they pay all the bills",
        "safe_fallbacks": ["dog resting", "dog face", "dog", "dog sleeping", "puppy", "dog portrait"],
    },
    {
        "slug": "cat_loaf_position_meaning",
        "animal": "cat",
        "topic": "Why cats tuck all four paws underneath them and turn into a loaf of bread",
        "safe_fallbacks": ["cat sitting", "cat sleeping", "cat", "cute cat", "kitten", "cat face"],
    },
    {
        "slug": "dog_pawing_your_arm",
        "animal": "dog",
        "topic": "What your dog is really trying to tell you when they gently place one paw on you",
        "safe_fallbacks": ["dog paw", "dog face", "dog", "puppy", "golden retriever", "cute dog"],
    },
    {
        "slug": "cat_obsessed_small_boxes",
        "animal": "cat",
        "topic": "Why cats ignore expensive beds and squeeze into tiny cardboard boxes instead",
        "safe_fallbacks": ["cat box", "cat playing", "kitten", "cat", "cute cat", "cat sitting"],
    },
    {
        "slug": "dog_staring_while_eating",
        "animal": "dog",
        "topic": "Why dogs stare straight into your soul without blinking whenever you hold food",
        "safe_fallbacks": ["dog eyes", "dog face", "dog", "puppy", "cute dog", "dog portrait"],
    },
    {
        "slug": "cat_tail_straight_up",
        "animal": "cat",
        "topic": "What your cat is secretly saying when their tail shoots straight up like a question mark",
        "safe_fallbacks": ["cat walking", "cat tail", "cat", "cute cat", "kitten", "cat playing"],
    },
    {
        "slug": "dog_zoomies_after_bath",
        "animal": "dog",
        "topic": "Why dogs go completely wild and sprint in circles right after getting wet",
        "safe_fallbacks": ["dog running", "dog water", "dog playing", "dog", "puppy", "dog park"],
    },
    {
        "slug": "cat_purring_secret_healing",
        "animal": "cat",
        "topic": "Why cats sometimes purr loudly even when they are nervous or in pain",
        "safe_fallbacks": ["cat sleeping", "cat face", "cat", "kitten", "cute cat", "cat portrait"],
    },
    {
        "slug": "dog_sniffing_everything_walk",
        "animal": "dog",
        "topic": "Why stopping your dog from sniffing on walks is like closing their favorite social media",
        "safe_fallbacks": ["dog walking", "dog nose", "dog park", "dog", "dog grass", "puppy"],
    },
    {
        "slug": "cat_knocking_things_over",
        "animal": "cat",
        "topic": "Why cats casually push objects off the table while maintaining direct eye contact",
        "safe_fallbacks": ["cat paw", "cat playing", "cat eyes", "cat", "kitten", "cat face"],
    },
    {
        "slug": "dog_wet_nose_superpower",
        "animal": "dog",
        "topic": "Why a dog nose is always wet and the hidden superpower behind it",
        "safe_fallbacks": ["dog nose", "dog face", "dog", "puppy", "dog portrait", "cute dog"],
    },
    {
        "slug": "cat_ears_airplane_mode",
        "animal": "cat",
        "topic": "Never ignore your cat when their ears flatten sideways into airplane mode",
        "safe_fallbacks": ["cat face", "cat eyes", "cat", "angry cat", "kitten", "cat portrait"],
    },
    {
        "slug": "owl_silent_flight_head_turn",
        "animal": "owl",
        "topic": "Why owls can spin their heads almost completely backwards without getting hurt",
        "safe_fallbacks": ["owl", "owl eyes", "owl flying", "bird", "owl portrait", "nature owl"],
    },
    {
        "slug": "penguin_pebble_proposal",
        "animal": "penguin",
        "topic": "Why penguins search for the smoothest pebble on the beach just to impress a mate",
        "safe_fallbacks": ["penguin", "penguins", "penguin walking", "penguin snow", "arctic bird", "penguins colony"],
    },
    {
        "slug": "raccoon_washing_food_myth",
        "animal": "raccoon",
        "topic": "Why raccoons dip their food in water even though they are not actually washing it",
        "safe_fallbacks": ["raccoon", "raccoon eating", "raccoon water", "cute raccoon", "wildlife", "animal eating"],
    },
    {
        "slug": "fox_diving_into_snow",
        "animal": "fox",
        "topic": "Why foxes leap straight up and dive headfirst into deep snow with pinpoint accuracy",
        "safe_fallbacks": ["fox snow", "red fox", "fox", "fox winter", "fox running", "fox face"],
    },
    {
        "slug": "otter_holding_hands_sleep",
        "animal": "otter",
        "topic": "Why sea otters hold hands while floating on their backs to fall asleep",
        "safe_fallbacks": ["otter", "otter swimming", "otter water", "cute otter", "wildlife water", "otter face"],
    },
]

# --- مسارات العمل والطابور ---
PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1

# --- مواصفات YouTube Shorts (هامش أمان 16-32 ثانية لمنع رفض الفيديوهات الممتازة بسبب نصف ثانية) ---
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = float(BENCHMARK.get("pacing_targets", {}).get("min_duration_sec", 16.0))
MAX_DURATION = max(32.0, float(BENCHMARK.get("pacing_targets", {}).get("max_duration_sec", 29.0)))
TARGET_LUFS = -14.0

# --- معايير السكانار ---
MIN_BRAIN_QA_SCORE = 8
MIN_VISION_QA_SCORE = 7
MIN_RAW_CLIP_LAPLACIAN = 14.0
MIN_VIDEO_LAPLACIAN = 16.0
MIN_FINAL_MOTION = 0.85
MAX_BLACK_RATIO = 0.03
MAX_FREEZE_SEC = 1.45
