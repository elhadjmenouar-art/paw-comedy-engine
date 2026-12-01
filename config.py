import json
import os
import requests


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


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
            "ideal_words_per_sec_max": 3.9,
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
        return 120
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

        vision_status = selected_vision or (["Cloudflare Vision AI"] if CLOUDFLARE_ACCOUNT_ID else ["OpenCV+HF Vision"])
        print(f"[Config] Mode: Mode-5 Viral | Voice: en-US-GuyNeural | Text: {selected_text[:3]} | Vision: {vision_status}")
        return selected_text, selected_vision, tts_cands
    except Exception:
        return list(_DEFAULT_GROQ_TEXT_MODELS), [], []


GROQ_TEXT_MODELS, GROQ_VISION_MODELS, GROQ_TTS_MODELS = _discover_groq_models(GROQ_API_KEY)

# --- هوية صوتية ثابتة واحترافية (مثل القنوات المنافسة الناجحة في Shorts) ---
KOKORO_MODEL_PATH = os.path.join("kokoro_models", "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join("kokoro_models", "voices-v1.0.bin")

PRIMARY_EDGE_VOICE = "en-US-GuyNeural"
BACKUP_EDGE_VOICES = ["en-US-AndrewMultilingualNeural", "en-US-ChristopherNeural"]
PRIMARY_KOKORO_VOICE = "am_liam"
BACKUP_KOKORO_VOICES = ["af_nova", "af_heart"]

# --- مكتبة موسيقى خلفية حقيقية مجانية (CC BY 4.0 — يُضاف توثيقها تلقائياً في الوصف) ---
BGM_CACHE_DIR = "bgm_cache"
BGM_TRACKS = [
    {
        "id": "investigations",
        "mood": "curious",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Investigations.mp3",
        "credit": 'Music: "Investigations" by Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
    {
        "id": "sneaky_snitch",
        "mood": "playful",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Sneaky%20Snitch.mp3",
        "credit": 'Music: "Sneaky Snitch" by Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
    {
        "id": "fluffing_a_duck",
        "mood": "playful",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Fluffing%20a%20Duck.mp3",
        "credit": 'Music: "Fluffing a Duck" by Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
    {
        "id": "carefree",
        "mood": "warm",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Carefree.mp3",
        "credit": 'Music: "Carefree" by Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
]

# --- 30 موضوعاً للنمط الخامس مع مزاج بصري محدد لمنع تضارب اللقطات ---
WEIRD_BEHAVIOR_TOPICS = [
    {
        "slug": "cat_huge_pupils_never_pet",
        "animal": "cat",
        "hook_style": "warning",
        "topic": "Why you should never pet a cat when its pupils suddenly turn huge and black",
        "scene_mood": "close-up domestic cat face, wide eyes, alert or playful indoor cat — NOT sleeping peacefully",
        "safe_fallbacks": ["cat eyes", "cat face", "cat looking", "cat playing", "indoor cat", "cat portrait"],
    },
    {
        "slug": "dog_head_tilt_secret",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why dogs tilt their heads sharply whenever you talk to them",
        "scene_mood": "close-up dog face listening attentively, expressive eyes and ears — NOT running far away or sleeping",
        "safe_fallbacks": ["dog face", "dog portrait", "dog listening", "puppy face", "golden retriever face", "dog eyes"],
    },
    {
        "slug": "cat_kneading_dough",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why your cat kneads your stomach like bread dough even when their claws hurt",
        "scene_mood": "cozy indoor domestic cat on blanket, bed, or sofa showing paws or relaxing — NOT running outdoors",
        "safe_fallbacks": ["cat paws", "cat blanket", "cat bed", "cat couch", "kitten indoor", "cat relaxing"],
    },
    {
        "slug": "dog_spin_circles_bed",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why dogs spin in circles before lying down on a soft couch or bed",
        "scene_mood": "cozy dog on couch, bed, blanket, or lying down indoors — NOT running on a beach or eating",
        "safe_fallbacks": ["dog bed", "dog couch", "dog lying", "dog sleeping", "puppy couch", "dog resting"],
    },
    {
        "slug": "cat_slow_blink_trust",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why cats slow-blink at you and why staring back too hard breaks their trust",
        "scene_mood": "calm close-up domestic cat face and eyes blinking gently — NOT frantic running",
        "safe_fallbacks": ["cat eyes", "cat face", "cat portrait", "calm cat", "cat relaxing", "kitten face"],
    },
    {
        "slug": "cat_belly_trap_warning",
        "animal": "cat",
        "hook_style": "warning",
        "topic": "Why a cat rolling onto its back to show its belly is actually a trap",
        "scene_mood": "domestic cat lying on back, rolling playfully, or showing paws indoors — NOT walking far away",
        "safe_fallbacks": ["cat lying", "cat playing", "cat paws", "kitten playing", "cat couch", "cat indoor"],
    },
    {
        "slug": "dog_kick_grass_after",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why dogs kick grass wildly with their back paws on walks",
        "scene_mood": "dog outdoors on grass, lawn, or park walking or sniffing — NOT sleeping indoors on a sofa",
        "safe_fallbacks": ["dog grass", "dog walking", "dog lawn", "dog park", "dog outdoor", "dog paws"],
    },
    {
        "slug": "cat_3am_zoomies_reason",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why your cat suddenly sprints across the house at 3 AM for zero reason",
        "scene_mood": "energetic playful domestic cat jumping, pouncing, wide eyes, or active indoors — NOT sleeping",
        "safe_fallbacks": ["cat playing", "cat jumping", "cat running", "kitten playing", "cat eyes", "active cat"],
    },
    {
        "slug": "cat_chattering_at_birds",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why cats sit by the window and make weird clicking sounds at birds outside",
        "scene_mood": "domestic cat sitting by window, watching intensely, close-up face or eyes — NOT sleeping",
        "safe_fallbacks": ["cat window", "cat watching", "cat looking", "cat eyes", "cat face", "indoor cat"],
    },
    {
        "slug": "dog_lean_against_legs",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why dogs press their whole body weight against your legs like they want a hug",
        "scene_mood": "affectionate dog close to owner, cuddling, sitting calmly, or close-up happy face — NOT distant wide shot",
        "safe_fallbacks": ["dog owner", "dog petting", "dog cuddle", "happy dog", "golden retriever", "dog face"],
    },
    {
        "slug": "cat_head_bunting_claim",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why your cat rubs its forehead and cheeks against you every morning",
        "scene_mood": "affectionate close-up domestic cat rubbing, purring, or being petted indoors — NOT distant outdoor shot",
        "safe_fallbacks": ["cat petting", "cat face", "affectionate cat", "cat portrait", "indoor cat", "kitten face"],
    },
    {
        "slug": "dog_sleeping_belly_up",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "What it actually means when your dog sleeps completely upside down with paws in the air",
        "scene_mood": "dog sleeping, napping, lying on couch/bed/floor relaxed — NEVER running on beach, swimming, or eating from a bowl",
        "safe_fallbacks": ["dog sleeping", "puppy sleeping", "dog nap", "dog couch", "dog bed", "dog resting"],
    },
    {
        "slug": "cat_staring_blank_wall",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why cats freeze and stare intensely at a completely empty wall like they see a ghost",
        "scene_mood": "alert indoor domestic cat staring intently, ears perked, close-up eyes — NOT sleeping",
        "safe_fallbacks": ["cat watching", "cat eyes", "cat looking", "cat face", "black cat", "indoor cat"],
    },
    {
        "slug": "dog_sighing_dramatically",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why your dog lets out a loud dramatic sigh like they pay all the bills",
        "scene_mood": "relaxed or sleepy dog resting head on floor, couch, or paws — NOT energetic running",
        "safe_fallbacks": ["dog resting", "dog couch", "dog lying", "sleepy dog", "dog face", "dog sleeping"],
    },
    {
        "slug": "cat_loaf_position_meaning",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why cats tuck all four paws underneath them and turn into a loaf of bread",
        "scene_mood": "cozy domestic cat sitting curled up or resting indoors on sofa/floor — NOT jumping or running",
        "safe_fallbacks": ["cat sitting", "cat relaxing", "cat couch", "cat sleeping", "indoor cat", "cat face"],
    },
    {
        "slug": "dog_pawing_your_arm",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "What your dog is really trying to tell you when they gently place one paw on you",
        "scene_mood": "dog offering paw, sitting near human, attentive expressive eyes — NOT swimming or distant running",
        "safe_fallbacks": ["dog paw", "dog owner", "dog petting", "dog sitting", "dog face", "puppy eyes"],
    },
    {
        "slug": "cat_obsessed_small_boxes",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why cats ignore expensive beds and squeeze into tiny cardboard boxes instead",
        "scene_mood": "domestic cat or kitten inside box, hiding, peeking out, or playing indoors — NOT distant outdoor shot",
        "safe_fallbacks": ["cat box", "kitten playing", "cat hiding", "indoor cat", "cat sitting", "cat face"],
    },
    {
        "slug": "dog_staring_while_eating",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why dogs stare straight into your soul without blinking whenever you hold food",
        "scene_mood": "close-up dog staring intently with big pleading eyes or licking lips indoors — NOT sleeping",
        "safe_fallbacks": ["dog eyes", "dog face", "dog begging", "puppy eyes", "dog portrait", "hungry dog"],
    },
    {
        "slug": "cat_tail_straight_up",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "What your cat is secretly saying when their tail shoots straight up like a question mark",
        "scene_mood": "domestic cat walking happily indoors/outdoors with visible tail or greeting owner — NOT sleeping",
        "safe_fallbacks": ["cat walking", "cat tail", "happy cat", "indoor cat", "cat playing", "kitten walking"],
    },
    {
        "slug": "dog_zoomies_after_bath",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why dogs go completely wild and sprint in circles right after getting wet",
        "scene_mood": "wet dog shaking off water, playful dog running energetically, happy active dog — NOT sleeping",
        "safe_fallbacks": ["wet dog", "dog bath", "dog water", "dog running", "dog playing", "happy dog"],
    },
    {
        "slug": "cat_purring_secret_healing",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why cats sometimes purr loudly even when they are nervous or hurt",
        "scene_mood": "calm close-up domestic cat resting, curling up, or being comforted — NOT frantic jumping",
        "safe_fallbacks": ["cat sleeping", "cat resting", "cat petting", "cat face", "calm cat", "kitten sleeping"],
    },
    {
        "slug": "dog_sniffing_everything_walk",
        "animal": "dog",
        "hook_style": "warning",
        "topic": "Why pulling your dog away from sniffing on walks actually stresses their brain",
        "scene_mood": "dog sniffing grass/ground outdoors, close-up dog nose, dog walking on leash — NOT sleeping on bed",
        "safe_fallbacks": ["dog sniffing", "dog nose", "dog walking", "dog grass", "dog outdoor", "dog park"],
    },
    {
        "slug": "cat_knocking_things_over",
        "animal": "cat",
        "hook_style": "curiosity",
        "topic": "Why cats casually push objects off the table while maintaining direct eye contact",
        "scene_mood": "mischievous indoor domestic cat using paw, tapping object, or staring close-up — NOT sleeping",
        "safe_fallbacks": ["cat paw", "cat playing", "cat table", "cat eyes", "indoor cat", "kitten playing"],
    },
    {
        "slug": "dog_wet_nose_superpower",
        "animal": "dog",
        "hook_style": "curiosity",
        "topic": "Why a dog nose is always wet and the hidden superpower behind it",
        "scene_mood": "extreme close-up of dog nose, sniffing, or clear dog face portrait — NOT distant wide shot",
        "safe_fallbacks": ["dog nose", "dog face", "dog portrait", "dog sniffing", "puppy face", "dog eyes"],
    },
    {
        "slug": "cat_ears_airplane_mode",
        "animal": "cat",
        "hook_style": "warning",
        "topic": "Never ignore your cat when their ears flatten sideways into airplane mode",
        "scene_mood": "close-up domestic cat face showing ears clearly, alert or annoyed cat expression — NOT sleeping",
        "safe_fallbacks": ["cat face", "cat eyes", "angry cat", "cat portrait", "cat looking", "indoor cat"],
    },
    {
        "slug": "owl_silent_flight_head_turn",
        "animal": "owl",
        "hook_style": "curiosity",
        "topic": "Why owls can spin their heads almost completely backwards without getting hurt",
        "scene_mood": "clear close-up of a real owl turning head, big owl eyes, or owl gliding — NOT tiny distant speck",
        "safe_fallbacks": ["owl face", "owl eyes", "owl", "owl portrait", "owl flying", "snowy owl"],
    },
    {
        "slug": "penguin_pebble_proposal",
        "animal": "penguin",
        "hook_style": "curiosity",
        "topic": "Why penguins search for the smoothest pebble on the beach just to impress a mate",
        "scene_mood": "clear penguins walking on rocks/snow, penguin pair close-up — NOT tiny distant crowd",
        "safe_fallbacks": ["penguin", "penguins", "penguin walking", "penguin snow", "penguin pair", "penguin portrait"],
    },
    {
        "slug": "raccoon_washing_food_myth",
        "animal": "raccoon",
        "hook_style": "curiosity",
        "topic": "Why raccoons dip their food in water even though they are not actually washing it",
        "scene_mood": "clear close-up raccoon using paws, eating, or near water — NOT tiny distant shot",
        "safe_fallbacks": ["raccoon", "raccoon eating", "raccoon paws", "raccoon water", "cute raccoon", "raccoon face"],
    },
    {
        "slug": "fox_diving_into_snow",
        "animal": "fox",
        "hook_style": "curiosity",
        "topic": "Why foxes leap straight up and dive headfirst into deep snow with pinpoint accuracy",
        "scene_mood": "red fox in snow, listening intently, or jumping in winter — NOT tiny distant speck",
        "safe_fallbacks": ["fox snow", "red fox", "fox winter", "fox", "fox listening", "fox face"],
    },
    {
        "slug": "otter_holding_hands_sleep",
        "animal": "otter",
        "hook_style": "curiosity",
        "topic": "Why sea otters hold hands while floating on their backs to fall asleep",
        "scene_mood": "clear close-up otter floating, swimming, or resting in water — NOT distant blurry water",
        "safe_fallbacks": ["otter", "otter water", "otter swimming", "sea otter", "cute otter", "otter face"],
    },
]

PAUSE_PIPELINE = _env_bool("PAUSE_PIPELINE", False)
QUEUE_DIR = "Ready_To_Publish"
WORK_DIR = "work_tmp"
HISTORY_FILE = "history.json"
MAX_QUEUE_SIZE = 3
VIDEOS_PER_RUN = 1

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
MIN_DURATION = float(BENCHMARK.get("pacing_targets", {}).get("min_duration_sec", 16.0))
MAX_DURATION = max(32.0, float(BENCHMARK.get("pacing_targets", {}).get("max_duration_sec", 29.0)))
TARGET_LUFS = -14.0

MIN_BRAIN_QA_SCORE = 8
MIN_VISION_QA_SCORE = 7
MIN_RAW_CLIP_LAPLACIAN = 14.0
MIN_VIDEO_LAPLACIAN = 16.0
MIN_FINAL_MOTION = 0.85
MAX_BLACK_RATIO = 0.03
MAX_FREEZE_SEC = 1.45
