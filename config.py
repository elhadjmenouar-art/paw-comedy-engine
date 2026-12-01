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
            "max_duration_sec": 32.0,
            "ideal_words_per_sec_min": 2.2,
            "ideal_words_per_sec_max": 4.0,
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
                return str(accs[0]["id"]).strip()
    except Exception:
        pass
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

        print(f"[Config] Mode-5 Viral Behavior Engine | Text: {selected_text[:3]} | Voice: Signature BrianNeural")
        return selected_text, selected_vision, tts_cands
    except Exception:
        return list(_DEFAULT_GROQ_TEXT_MODELS), [], []


GROQ_TEXT_MODELS, GROQ_VISION_MODELS, GROQ_TTS_MODELS = _discover_groq_models(GROQ_API_KEY)

# --- صوت التوقيع الموحّد للقناة (ثبات الهوية مثل القنوات المليونية المنافسة) ---
KOKORO_MODEL_PATH = os.path.join("kokoro_models", "kokoro-v1.0.onnx")
KOKORO_VOICES_PATH = os.path.join("kokoro_models", "voices-v1.0.bin")

SIGNATURE_EDGE_VOICES = [
    "en-US-BrianMultilingualNeural",   # الصوت الأول: واضح، حيوي، مثالي لسرد الحقائق والفضول
    "en-US-AndrewMultilingualNeural",  # الاحتياطي الأول: دافئ وطبيعي جداً
    "en-US-EmmaMultilingualNeural",
]

SIGNATURE_KOKORO_VOICES = [
    "am_puck",   # حيوي وعفوي لسرد المقاطع القصيرة
    "af_heart",
    "af_bella",
]

# --- مقطوعات موسيقى حقيقية مجانية ومرخّصة (CC BY 4.0) تستخدمها أشهر قنوات الحيوانات على Shorts ---
BGM_CACHE_DIR = "bgm_cache"
BGM_TRACKS = [
    {
        "id": "sneaky_snitch",
        "title": "Sneaky Snitch",
        "mood": "curious",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Sneaky%20Snitch.mp3",
        "credit": 'Music: "Sneaky Snitch" Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
    {
        "id": "investigations",
        "title": "Investigations",
        "mood": "mystery",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Investigations.mp3",
        "credit": 'Music: "Investigations" Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
    {
        "id": "fluffing_a_duck",
        "title": "Fluffing a Duck",
        "mood": "playful",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Fluffing%20a%20Duck.mp3",
        "credit": 'Music: "Fluffing a Duck" Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
    {
        "id": "monkeys_spinning_monkeys",
        "title": "Monkeys Spinning Monkeys",
        "mood": "playful",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Monkeys%20Spinning%20Monkeys.mp3",
        "credit": 'Music: "Monkeys Spinning Monkeys" Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
    {
        "id": "wholesome",
        "title": "Wholesome",
        "mood": "warm",
        "url": "https://incompetech.com/music/royalty-free/mp3-royaltyfree/Wholesome.mp3",
        "credit": 'Music: "Wholesome" Kevin MacLeod (incompetech.com) | CC BY 4.0',
    },
]

# --- مواضيع النمط الخامس مضبوطة بمزاج المشهد والمشاهد الممنوعة لضمان تطابق الصورة مع الكلام ---
WEIRD_BEHAVIOR_TOPICS = [
    {
        "slug": "cat_huge_pupils_never_pet",
        "animal": "cat",
        "hook_pill": "WARNING",
        "bgm_mood": "mystery",
        "topic": "Why you should never pet a cat when its pupils suddenly turn huge and black",
        "scene_vibe": "close-up indoor domestic cat eyes, wide pupils, alert staring cat face, playful cat hunting crouch",
        "avoid_scenes": "sleeping cat, outdoor far distance, eating food, bathing",
        "safe_fallbacks": ["cat eyes", "cat face", "cat stare", "cat playing", "black cat", "kitten eyes"],
    },
    {
        "slug": "dog_head_tilt_secret",
        "animal": "dog",
        "hook_pill": "WAIT FOR IT",
        "bgm_mood": "curious",
        "topic": "The real biological reason dogs tilt their heads sharply whenever you talk to them",
        "scene_vibe": "close-up dog looking attentively at camera, expressive dog face, curious puppy ears perked up",
        "avoid_scenes": "far away running on beach, swimming, waterfall, sleeping, eating from bowl",
        "safe_fallbacks": ["dog face", "dog portrait", "curious dog", "puppy face", "dog eyes", "golden retriever"],
    },
    {
        "slug": "cat_kneading_dough",
        "animal": "cat",
        "hook_pill": "PET FACT",
        "bgm_mood": "warm",
        "topic": "Why your cat kneads your stomach like bread dough even when their claws hurt",
        "scene_vibe": "cozy indoor cat paws, relaxed cat on blanket or bed, purring kitten cuddling closely",
        "avoid_scenes": "running outdoors, angry hissing cat, tiny distant cat, jumping",
        "safe_fallbacks": ["cat paws", "cat bed", "cat blanket", "cat sleeping", "kitten bed", "cat indoor"],
    },
    {
        "slug": "dog_spin_circles_bed",
        "animal": "dog",
        "hook_pill": "WAIT FOR IT",
        "bgm_mood": "curious",
        "topic": "Why dogs spin in circles before lying down on a soft couch or bed",
        "scene_vibe": "indoor dog lying on bed or sofa, cozy resting dog, puppy getting comfortable on blanket",
        "avoid_scenes": "running on beach, swimming, waterfall, eating from bowl, wearing party hat",
        "safe_fallbacks": ["dog sleeping", "dog couch", "dog bed", "dog resting", "puppy sleeping", "dog sofa"],
    },
    {
        "slug": "cat_slow_blink_trust",
        "animal": "cat",
        "hook_pill": "PET FACT",
        "bgm_mood": "warm",
        "topic": "What your cat is really saying when it slowly blinks its eyes at you",
        "scene_vibe": "close-up calm domestic cat face blinking or looking softly at camera, relaxed indoor cat eyes",
        "avoid_scenes": "angry cat, fast chasing outdoors, distant shot",
        "safe_fallbacks": ["cat eyes", "cat portrait", "cat face", "relaxed cat", "indoor cat", "kitten face"],
    },
    {
        "slug": "cat_belly_trap_warning",
        "animal": "cat",
        "hook_pill": "WARNING",
        "bgm_mood": "playful",
        "topic": "Why a cat rolling onto its back to show its belly is actually a trap",
        "scene_vibe": "indoor domestic cat lying on back or side, playful kitten paws in air, close-up relaxed cat",
        "avoid_scenes": "distant outdoor street cat, eating, swimming",
        "safe_fallbacks": ["cat lying", "cat playing", "kitten playing", "cat paws", "cat bed", "indoor cat"],
    },
    {
        "slug": "dog_kick_grass_after",
        "animal": "dog",
        "hook_pill": "WAIT FOR IT",
        "bgm_mood": "playful",
        "topic": "Why dogs kick grass wildly with their back paws on walks — it is not to cover anything",
        "scene_vibe": "dog walking or standing on green grass outdoors, dog paws on lawn, happy dog in park",
        "avoid_scenes": "sleeping indoors on sofa, swimming in waterfall, eating from bowl",
        "safe_fallbacks": ["dog grass", "dog park", "dog walking", "dog lawn", "dog paws", "dog outdoor"],
    },
    {
        "slug": "cat_3am_zoomies_reason",
        "animal": "cat",
        "hook_pill": "WHY THOUGH?!",
        "bgm_mood": "playful",
        "topic": "Why your cat suddenly sprints across the house at 3 AM for zero reason",
        "scene_vibe": "energetic indoor cat running, jumping, wide-eyed alert cat playing actively",
        "avoid_scenes": "deeply sleeping cat, distant tiny silhouette",
        "safe_fallbacks": ["cat running", "cat jumping", "cat playing", "kitten playing", "cat eyes", "active cat"],
    },
    {
        "slug": "cat_chattering_at_birds",
        "animal": "cat",
        "hook_pill": "WAIT FOR IT",
        "bgm_mood": "curious",
        "topic": "Why cats sit by the window and make weird clicking sounds at birds outside",
        "scene_vibe": "cat sitting by window looking outside, focused staring cat face, close-up alert cat ears",
        "avoid_scenes": "sleeping cat on floor, bathing, eating from bowl",
        "safe_fallbacks": ["cat window", "cat watching", "cat face", "cat eyes", "indoor cat", "cat sitting"],
    },
    {
        "slug": "dog_sleeping_belly_up",
        "animal": "dog",
        "hook_pill": "WAIT FOR IT",
        "bgm_mood": "warm",
        "topic": "The real biological reason dogs sleep completely upside down with paws in the air",
        "scene_vibe": "indoor dog sleeping deeply, puppy resting on sofa or bed, cozy dog lying down indoors",
        "avoid_scenes": "running on beach, wet dog at waterfall, eating from bowl, wearing hat or costume, far distant shot",
        "safe_fallbacks": ["dog sleeping", "puppy sleeping", "dog couch", "dog resting", "dog bed", "dog sofa"],
    },
    {
        "slug": "cat_staring_blank_wall",
        "animal": "cat",
        "hook_pill": "CREEPY FACT",
        "bgm_mood": "mystery",
        "topic": "Why cats suddenly freeze and stare at a completely empty wall like they see a ghost",
        "scene_vibe": "alert indoor cat staring intensely, perked ears, close-up cat face watching something unseen",
        "avoid_scenes": "sleeping cat, eating, outdoors far away",
        "safe_fallbacks": ["cat watching", "cat eyes", "cat face", "black cat", "cat sitting", "indoor cat"],
    },
    {
        "slug": "dog_sighing_dramatically",
        "animal": "dog",
        "hook_pill": "PET FACT",
        "bgm_mood": "warm",
        "topic": "Why your dog lets out a loud dramatic sigh like they pay all the bills",
        "scene_vibe": "calm dog lying down resting chin on floor or couch, close-up sleepy dog face",
        "avoid_scenes": "running fast, swimming, beach, eating from bowl",
        "safe_fallbacks": ["dog resting", "dog sleeping", "dog couch", "dog face", "dog portrait", "tired dog"],
    },
    {
        "slug": "cat_loaf_position_meaning",
        "animal": "cat",
        "hook_pill": "PET FACT",
        "bgm_mood": "warm",
        "topic": "Why cats tuck all four paws underneath them and turn into a loaf of bread",
        "scene_vibe": "cat sitting neatly indoors with paws tucked, cozy calm cat resting on floor or sofa",
        "avoid_scenes": "running outdoors, jumping, distant shot",
        "safe_fallbacks": ["cat sitting", "cat resting", "indoor cat", "cat couch", "cat sleeping", "cat portrait"],
    },
    {
        "slug": "dog_pawing_your_arm",
        "animal": "dog",
        "hook_pill": "PET FACT",
        "bgm_mood": "warm",
        "topic": "What your dog is really trying to say when they place one paw on your arm",
        "scene_vibe": "close-up dog paw, affectionate dog with owner indoors, expressive dog looking up",
        "avoid_scenes": "running far away on beach, swimming, waterfall, eating",
        "safe_fallbacks": ["dog paw", "dog owner", "dog face", "golden retriever", "dog eyes", "puppy face"],
    },
    {
        "slug": "cat_obsessed_small_boxes",
        "animal": "cat",
        "hook_pill": "WHY THOUGH?!",
        "bgm_mood": "playful",
        "topic": "Why cats ignore expensive beds and squeeze into tiny cardboard boxes instead",
        "scene_vibe": "domestic cat inside cardboard box or small cozy spot, playful indoor kitten hiding",
        "avoid_scenes": "distant outdoor street, wild forest, eating",
        "safe_fallbacks": ["cat box", "kitten playing", "cat playing", "indoor cat", "cat sitting", "cat hiding"],
    },
    {
        "slug": "dog_staring_while_eating",
        "animal": "dog",
        "hook_pill": "WAIT FOR IT",
        "bgm_mood": "playful",
        "topic": "Why dogs stare straight into your soul without blinking whenever you hold food",
        "scene_vibe": "close-up dog staring intensely at camera with big puppy eyes, indoor dog waiting",
        "avoid_scenes": "sleeping dog, running far away on beach, swimming",
        "safe_fallbacks": ["dog eyes", "dog face", "puppy eyes", "dog portrait", "dog sitting", "cute puppy"],
    },
    {
        "slug": "dog_sniffing_everything_walk",
        "animal": "dog",
        "hook_pill": "WARNING",
        "bgm_mood": "curious",
        "topic": "Why pulling your dog away from sniffing on walks actually stresses their brain",
        "scene_vibe": "dog sniffing grass on walk outdoors, close-up dog nose, happy dog exploring park",
        "avoid_scenes": "sleeping indoors on bed, waterfall, eating from bowl",
        "safe_fallbacks": ["dog walking", "dog nose", "dog grass", "dog park", "dog sniffing", "dog outdoor"],
    },
    {
        "slug": "dog_wet_nose_superpower",
        "animal": "dog",
        "hook_pill": "MIND BLOWN",
        "bgm_mood": "curious",
        "topic": "Why a dog nose is always wet and the hidden superpower behind it",
        "scene_vibe": "macro close-up dog nose and face, clear portrait of alert dog sniffing",
        "avoid_scenes": "far distant dog, swimming underwater, sleeping curled up",
        "safe_fallbacks": ["dog nose", "dog face", "dog portrait", "dog eyes", "puppy face", "golden retriever"],
    },
    {
        "slug": "cat_ears_airplane_mode",
        "animal": "cat",
        "hook_pill": "WARNING",
        "bgm_mood": "mystery",
        "topic": "Never ignore your cat when their ears flatten sideways into airplane mode",
        "scene_vibe": "close-up alert or annoyed domestic cat face showing ears and intense eyes",
        "avoid_scenes": "peacefully sleeping cat, distant shot, eating",
        "safe_fallbacks": ["angry cat", "cat face", "cat eyes", "cat ears", "cat portrait", "indoor cat"],
    },
    {
        "slug": "cat_purring_secret_healing",
        "animal": "cat",
        "hook_pill": "MIND BLOWN",
        "bgm_mood": "warm",
        "topic": "Why a cat purr vibrates at the exact frequency doctors use to heal bones",
        "scene_vibe": "calm indoor cat resting peacefully, close-up cozy cat face and whiskers",
        "avoid_scenes": "running outdoors, angry cat, distant shot",
        "safe_fallbacks": ["cat sleeping", "cat face", "cat portrait", "cat bed", "kitten sleeping", "indoor cat"],
    },
    {
        "slug": "owl_silent_flight_head_turn",
        "animal": "owl",
        "hook_pill": "MIND BLOWN",
        "bgm_mood": "mystery",
        "topic": "Why owls can spin their heads almost completely backwards without getting hurt",
        "scene_vibe": "close-up owl turning head, large sharp owl eyes, owl perched clearly",
        "avoid_scenes": "tiny distant dot in sky, blurry night darkness",
        "safe_fallbacks": ["owl", "owl eyes", "owl portrait", "barn owl", "snowy owl", "owl flying"],
    },
    {
        "slug": "fox_diving_into_snow",
        "animal": "fox",
        "hook_pill": "MIND BLOWN",
        "bgm_mood": "curious",
        "topic": "Why foxes dive headfirst into deep snow using Earth magnetic field like GPS",
        "scene_vibe": "clear red fox standing, listening, or walking in snow, close-up fox face and ears",
        "avoid_scenes": "distant tiny speck, blurry dark night",
        "safe_fallbacks": ["fox snow", "red fox", "fox winter", "fox face", "fox", "fox running"],
    },
    {
        "slug": "otter_holding_hands_sleep",
        "animal": "otter",
        "hook_pill": "WAIT FOR IT",
        "bgm_mood": "warm",
        "topic": "Why sea otters hold hands while floating on their backs to fall asleep",
        "scene_vibe": "clear close-up otter floating or swimming in water, cute otter face and paws",
        "avoid_scenes": "empty water with tiny speck, murky blurry shot",
        "safe_fallbacks": ["otter", "otter swimming", "sea otter", "otter water", "otter face", "cute otter"],
    },
    {
        "slug": "raccoon_washing_food_myth",
        "animal": "raccoon",
        "hook_pill": "MYTH BUSTED",
        "bgm_mood": "playful",
        "topic": "Why raccoons dip their food in water — they are not actually washing it",
        "scene_vibe": "close-up raccoon using paws, eating, or near water, clear raccoon face",
        "avoid_scenes": "blurry dark night, distant animal",
        "safe_fallbacks": ["raccoon", "raccoon eating", "raccoon water", "cute raccoon", "raccoon paws", "raccoon face"],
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
