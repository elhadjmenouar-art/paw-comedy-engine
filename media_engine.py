import asyncio
import base64
import difflib
import io
import json
import math
import os
import random
import re
import subprocess
import wave
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_SPEECH_URL = "https://api.groq.com/openai/v1/audio/speech"
PIXABAY_VIDEO_URL = "https://pixabay.com/api/videos/"
HF_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
HF_CLIP_URL = "https://router.huggingface.co/hf-inference/models/openai/clip-vit-base-patch32"

_WHISPER_MODEL = None
_KOKORO_INSTANCE = None
_KOKORO_TRIED = False
_CAT_CASCADE = None
_CAT_CASCADE_TRIED = False
_CF_AGREED_MODELS = set()

# ==============================================================================
# قواعد التصنيف الصارمة للسكانار الأوسط (تمنع النمور والثعابين والسناجب تماماً)
# ==============================================================================
_GLOBAL_BANNED_TAGS = {
    "cartoon", "animation", "animated", "3d", "illustration", "drawing",
    "ai generated", "vector", "logo", "text", "banner", "commercial",
    "advertisement", "packaging", "toy", "plush", "statue", "sculpture",
    "costume", "mask", "robot", "cgi", "render",
}

ANIMAL_TAXONOMY_RULES = {
    "cat": {
        "display": "domestic house cat or kitten",
        "whitelist": {
            "cat", "cats", "kitten", "kittens", "kitty", "tabby",
            "house cat", "domestic cat", "persian", "siamese", "maine coon",
            "british shorthair", "scottish fold", "ginger cat", "black cat",
        },
        "blacklist": {
            "tiger", "lion", "leopard", "snow leopard", "cheetah", "jaguar",
            "panther", "lynx", "puma", "cougar", "bobcat", "caracal", "ocelot",
            "serval", "wildcat", "wild cat", "big cat", "big cats", "savanna",
            "safari", "zoo", "jungle", "wildlife", "predator", "cub",
            "snake", "viper", "python", "cobra", "reptile", "lizard", "iguana",
            "gecko", "frog", "toad", "spider", "insect", "bug", "butterfly",
            "squirrel", "chipmunk", "rodent", "mouse", "rat", "hamster", "rabbit",
            "dog", "puppy", "wolf", "fox", "bear", "deer", "horse", "cow", "goat",
            "sheep", "pig", "bird", "owl", "eagle", "hawk", "parrot", "duck",
            "fish", "shark", "whale", "dolphin", "monkey", "gorilla", "elephant",
            "giraffe", "zebra", "rhino", "hippo", "penguin", "otter", "raccoon",
        },
        "clip_pos": "a clear close-up photo of a domestic house cat or pet kitten",
        "clip_negs": [
            "a wild tiger, lion, cheetah, or snow leopard",
            "a snake, lizard, or reptile",
            "a squirrel, rodent, or bird",
            "a dog or puppy",
            "a box with brand text or human face without a pet cat",
        ],
    },
    "dog": {
        "display": "domestic pet dog or puppy",
        "whitelist": {
            "dog", "dogs", "puppy", "puppies", "canine", "golden retriever",
            "retriever", "labrador", "shepherd", "german shepherd", "husky",
            "bulldog", "french bulldog", "poodle", "beagle", "corgi", "pug",
            "terrier", "dachshund", "border collie", "collie", "chihuahua",
            "rottweiler", "boxer", "shiba", "spaniel", "hound",
        },
        "blacklist": {
            "cat", "kitten", "tiger", "lion", "leopard", "cheetah", "wolf",
            "fox", "coyote", "hyena", "jackal", "bear", "snake", "reptile",
            "squirrel", "rabbit", "bird", "owl", "horse", "cow", "sheep",
            "goat", "pig", "deer", "monkey", "zoo", "safari", "wildlife",
            "hot dog", "hotdog", "prairie dog",
        },
        "clip_pos": "a clear photo of a domestic pet dog or puppy",
        "clip_negs": [
            "a domestic cat or kitten",
            "a wild wolf, fox, or bear",
            "a snake, squirrel, or bird",
            "food or hot dog",
        ],
    },
    "owl": {
        "display": "real owl bird",
        "whitelist": {"owl", "owls", "barn owl", "snowy owl", "eagle owl", "horned owl"},
        "blacklist": {"cat", "dog", "snake", "squirrel", "tiger", "lion", "fish", "duck", "chicken", "parrot", "penguin"},
        "clip_pos": "a clear photo of an owl bird",
        "clip_negs": ["a cat or dog", "a snake or squirrel", "a parrot or duck"],
    },
    "penguin": {
        "display": "real penguin",
        "whitelist": {"penguin", "penguins", "emperor penguin", "king penguin"},
        "blacklist": {"cat", "dog", "owl", "duck", "seagull", "seal", "polar bear", "snake"},
        "clip_pos": "a clear photo of a penguin",
        "clip_negs": ["a duck or seagull", "a cat or dog", "a seal or bear"],
    },
    "raccoon": {
        "display": "real raccoon",
        "whitelist": {"raccoon", "raccoons"},
        "blacklist": {"cat", "dog", "squirrel", "fox", "badger", "skunk", "bear", "panda", "red panda", "snake"},
        "clip_pos": "a clear photo of a raccoon",
        "clip_negs": ["a squirrel or fox", "a cat or dog", "a bear or panda"],
    },
    "fox": {
        "display": "real fox",
        "whitelist": {"fox", "foxes", "red fox", "arctic fox"},
        "blacklist": {"dog", "cat", "wolf", "coyote", "squirrel", "deer", "bear", "tiger", "lion", "snake"},
        "clip_pos": "a clear photo of a wild fox",
        "clip_negs": ["a domestic dog or puppy", "a cat or squirrel", "a wolf or bear"],
    },
    "otter": {
        "display": "real otter",
        "whitelist": {"otter", "otters", "sea otter", "river otter"},
        "blacklist": {"beaver", "seal", "sea lion", "cat", "dog", "duck", "fish", "frog", "snake"},
        "clip_pos": "a clear photo of an otter",
        "clip_negs": ["a seal or beaver", "a dog or cat", "a duck or fish"],
    },
}


def _run_ffmpeg(cmd: list, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _extract_json_object(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    s = txt.find("{")
    e = txt.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError("No valid JSON object in vision response.")
    return json.loads(txt[s:e + 1])


def _get_cat_cascade():
    global _CAT_CASCADE, _CAT_CASCADE_TRIED
    if _CAT_CASCADE_TRIED:
        return _CAT_CASCADE
    _CAT_CASCADE_TRIED = True
    try:
        base = getattr(cv2.data, "haarcascades", "")
        for fname in ("haarcascade_frontalcatface_extended.xml", "haarcascade_frontalcatface.xml"):
            path = os.path.join(base, fname)
            if os.path.exists(path):
                clf = cv2.CascadeClassifier(path)
                if not clf.empty():
                    _CAT_CASCADE = clf
                    break
    except Exception:
        _CAT_CASCADE = None
    return _CAT_CASCADE


# ==============================================================================
# 1. سكانار الرؤية متعدد المزوّدين (Cloudflare مُصلح + HF Qwen-VL + HF CLIP + Groq)
# ==============================================================================
def has_real_vision() -> bool:
    return (
        bool(config.GROQ_VISION_MODELS)
        or bool(config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID)
        or bool(config.HF_TOKEN)
    )


def _call_cloudflare_vision(image_bytes: bytes, system_prompt: str, user_prompt: str) -> dict:
    if not (config.CLOUDFLARE_API_TOKEN and config.CLOUDFLARE_ACCOUNT_ID):
        return {}

    headers = {
        "Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    b64 = base64.b64encode(image_bytes).decode("ascii")

    # 1) نقطة Cloudflare المتوافقة مع OpenAI (تدعم image_url رسمياً)
    oa_url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions"
    for model_id in ("@cf/meta/llama-3.2-11b-vision-instruct",):
        for _ in range(2):
            try:
                resp = requests.post(
                    oa_url,
                    headers=headers,
                    json={
                        "model": model_id,
                        "temperature": 0.1,
                        "max_tokens": 350,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": user_prompt},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                ],
                            },
                        ],
                    },
                    timeout=45,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                    if content:
                        return _extract_json_object(str(content))
                else:
                    err_txt = resp.text[:200]
                    if ("agree" in err_txt.lower() or "5016" in err_txt) and model_id not in _CF_AGREED_MODELS:
                        _CF_AGREED_MODELS.add(model_id)
                        native_url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/{model_id}"
                        requests.post(native_url, headers=headers, json={"prompt": "agree"}, timeout=20)
                        continue
                    print(f"[Mid-Scanner / CF-OA] HTTP {resp.status_code}: {err_txt[:110]}")
                    break
            except Exception as e:
                print(f"[Mid-Scanner / CF-OA] note: {str(e)[:100]}")
                break

    # 2) نقطة Cloudflare Native لـ LLaVA (تقبل مصفوفة بايتات الصورة مباشرة)
    llava_url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/llava-hf/llava-1.5-7b-hf"
    try:
        resp = requests.post(
            llava_url,
            headers=headers,
            json={
                "image": list(image_bytes),
                "prompt": f"{system_prompt}\n{user_prompt}\nReturn ONLY raw JSON.",
                "max_tokens": 300,
            },
            timeout=45,
        )
        if resp.status_code == 200:
            res_obj = resp.json().get("result") or {}
            txt = res_obj.get("description") or res_obj.get("response") or ""
            if txt:
                return _extract_json_object(str(txt))
        else:
            print(f"[Mid-Scanner / CF-LLaVA] HTTP {resp.status_code}: {resp.text[:110]}")
    except Exception as e:
        print(f"[Mid-Scanner / CF-LLaVA] note: {str(e)[:100]}")

    return {}


def _call_hf_vision_json(image_bytes: bytes, system_prompt: str, user_prompt: str) -> dict:
    """نماذج الرؤية مفتوحة المصدر على Hugging Face (Qwen2.5-VL) باستخدام HF_TOKEN المربوط مسبقاً."""
    if not config.HF_TOKEN:
        return {}

    b64 = base64.b64encode(image_bytes).decode("ascii")
    headers = {
        "Authorization": f"Bearer {config.HF_TOKEN}",
        "Content-Type": "application/json",
    }
    hf_models = [
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
    ]
    for model_id in hf_models:
        try:
            resp = requests.post(
                HF_CHAT_URL,
                headers=headers,
                json={
                    "model": model_id,
                    "temperature": 0.1,
                    "max_tokens": 350,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user_prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            ],
                        },
                    ],
                },
                timeout=45,
            )
            if resp.status_code == 200:
                content = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
                if content:
                    return _extract_json_object(str(content))
            else:
                print(f"[Mid-Scanner / HF-VL] {model_id} HTTP {resp.status_code}: {resp.text[:100]}")
        except Exception as e:
            print(f"[Mid-Scanner / HF-VL] {model_id} note: {str(e)[:100]}")
    return {}


def _verify_animal_with_hf_clip(image_bytes: bytes, target_animal: str) -> tuple:
    """
    فحص CLIP مفتوح المصدر (Zero-Shot) عبر HF_TOKEN:
    يقارن الصورة رياضياً بين الحيوان المطلوب والحيوانات الدخيلة (نمر، ثعبان، سنجاب، صندوق كتابة).
    يعيد: (is_verified_bool_or_None, reason_str)
    """
    if not config.HF_TOKEN:
        return None, "no_hf_token"
    rule = ANIMAL_TAXONOMY_RULES.get(target_animal.lower())
    if not rule:
        return None, "no_clip_rule"

    pos_label = rule["clip_pos"]
    labels = [pos_label] + list(rule["clip_negs"])
    b64 = base64.b64encode(image_bytes).decode("ascii")

    try:
        resp = requests.post(
            HF_CLIP_URL,
            headers={
                "Authorization": f"Bearer {config.HF_TOKEN}",
                "Content-Type": "application/json",
            },
            json={"inputs": b64, "parameters": {"candidate_labels": labels}},
            timeout=30,
        )
        if resp.status_code != 200:
            return None, f"clip_http_{resp.status_code}"
        preds = resp.json()
        if not isinstance(preds, list) or not preds:
            return None, "clip_empty"
        preds.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        top_label = str(preds[0].get("label", ""))
        top_score = float(preds[0].get("score", 0.0))
        if top_label == pos_label and top_score >= 0.52:
            return True, f"CLIP={top_score:.2f} ({target_animal})"
        return False, f"CLIP rejected: looks like '{top_label}' ({top_score:.2f})"
    except Exception as e:
        return None, f"clip_err:{str(e)[:60]}"


def call_vision_json(image_bytes: bytes, system_prompt: str, user_prompt: str) -> dict:
    # 1) Groq Vision (إن وُجد في الحساب)
    if config.GROQ_API_KEY and config.GROQ_VISION_MODELS:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}", "Content-Type": "application/json"}
        dead = []
        for model_name in list(config.GROQ_VISION_MODELS):
            try:
                resp = requests.post(
                    GROQ_CHAT_URL,
                    headers=headers,
                    json={
                        "model": model_name,
                        "temperature": 0.1,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": user_prompt},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                ],
                            },
                        ],
                    },
                    timeout=35,
                )
                if resp.status_code == 200:
                    return _extract_json_object(resp.json()["choices"][0]["message"]["content"])
                if resp.status_code in (400, 403, 404):
                    dead.append(model_name)
            except Exception:
                pass
        for dm in dead:
            if dm in config.GROQ_VISION_MODELS:
                config.GROQ_VISION_MODELS.remove(dm)

    # 2) Cloudflare Vision (بعد إصلاح صيغة الطلب)
    cf = _call_cloudflare_vision(image_bytes, system_prompt, user_prompt)
    if cf:
        return cf

    # 3) Hugging Face Open-Source Vision (Qwen2.5-VL / Llama-Vision)
    return _call_hf_vision_json(image_bytes, system_prompt, user_prompt)


# ==============================================================================
# 2. فلتر وسوم Pixabay الصارم + السكانار الأوسط لجلب اللقطات وزاوية التصوير
# ==============================================================================
def _passes_taxonomy_filter(tags_str: str, target_animal: str) -> tuple:
    """يرفض فوراً النمور والفهود والثعابين والسناجب والرسوم قبل تحميل المقطع أصلاً."""
    if not target_animal:
        return True, "no_target"

    low_full = f" {str(tags_str or '').lower()} "
    tag_tokens = {t.strip().lower() for t in str(tags_str or "").split(",") if t.strip()}
    word_tokens = set(re.findall(r"[a-z]+", low_full))

    for bad in _GLOBAL_BANNED_TAGS:
        if (" " in bad and bad in low_full) or (bad in tag_tokens) or (bad in word_tokens):
            return False, f"banned_global:{bad}"

    rule = ANIMAL_TAXONOMY_RULES.get(target_animal.lower())
    if not rule:
        return (target_animal.lower() in word_tokens), f"keyword:{target_animal}"

    for bad in rule["blacklist"]:
        if (" " in bad and bad in low_full) or (bad in tag_tokens) or (bad in word_tokens):
            return False, f"banned_animal:{bad}"

    has_pos = any(
        (" " in good and good in low_full) or (good in tag_tokens) or (good in word_tokens)
        for good in rule["whitelist"]
    )
    if not has_pos:
        return False, f"missing_whitelist:{target_animal}"

    return True, "taxonomy_ok"


def search_pixabay_videos(query: str, per_page: int = 36, target_animal: str = "") -> list:
    if not config.PIXABAY_API_KEY:
        raise RuntimeError("PIXABAY_API_KEY is missing in GitHub Secrets.")

    params = {
        "key": config.PIXABAY_API_KEY,
        "q": " ".join(str(query).strip().split())[:95],
        "video_type": "film",
        "safesearch": "true",
        "per_page": per_page,
        "order": "popular",
    }
    try:
        resp = requests.get(PIXABAY_VIDEO_URL, params=params, timeout=20)
        if resp.status_code != 200:
            print(f"[Pixabay] HTTP {resp.status_code} for '{query}'")
            return []
        hits = resp.json().get("hits") or []
    except Exception as e:
        print(f"[Pixabay] Request error for '{query}': {str(e)[:100]}")
        return []

    results = []
    for hit in hits:
        vid_id = str(hit.get("id") or "").strip()
        dur = float(hit.get("duration") or 0)
        tags_str = str(hit.get("tags") or "")

        ok_tax, _ = _passes_taxonomy_filter(tags_str, target_animal)
        if not ok_tax:
            continue

        vids = hit.get("videos") or {}
        chosen = None
        for tier in ("medium", "small", "large"):
            info = vids.get(tier) or {}
            url = str(info.get("url") or "").strip()
            w = int(info.get("width") or 0)
            h = int(info.get("height") or 0)
            if url and w >= 640 and h >= 360:
                chosen = {"url": url, "width": w, "height": h, "tier": tier}
                break
        if not vid_id or not chosen or dur < 4.5:
            continue

        # تفضيل الفيديوهات العمودية أو القريبة من المربع لأنها لا تقتطع رأس الحيوان عند القص لـ 9:16
        aspect = chosen["width"] / float(max(1, chosen["height"]))
        results.append({
            "pixabay_id": f"px_{vid_id}",
            "raw_id": vid_id,
            "page_url": str(hit.get("pageURL") or f"https://pixabay.com/videos/id-{vid_id}/"),
            "creator": str(hit.get("user") or "Pixabay Creator").strip(),
            "tags": tags_str,
            "duration": dur,
            "download_url": chosen["url"],
            "width": chosen["width"],
            "height": chosen["height"],
            "is_vertical_friendly": aspect <= 1.25,
        })

    # ترتيب: الفيديوهات العمودية/المناسبة أولاً مع تنويع بسيط
    verticals = [r for r in results if r["is_vertical_friendly"]]
    landscapes = [r for r in results if not r["is_vertical_friendly"]]
    random.shuffle(verticals[:12])
    random.shuffle(landscapes[:15])
    return verticals + landscapes


def download_pixabay_video(url: str, out_path: str) -> bool:
    try:
        with requests.get(url, headers={"User-Agent": config.HTTP_USER_AGENT}, stream=True, timeout=45) as r:
            if r.status_code != 200:
                return False
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=131072):
                    if chunk:
                        f.write(chunk)
        return os.path.exists(out_path) and os.path.getsize(out_path) > 100_000
    except Exception:
        return False


def _detect_subject_anchor_2d(frame_bgr: np.ndarray, prev_gray: np.ndarray | None, target_animal: str = "") -> tuple:
    """
    يكشف مركز الحيوان ثنائي الأبعاد (X و Y) باستخدام كاشف وجوه القطط OpenCV + خريطة التباين والحركة
    حتى لا يُقطع رأس الحيوان أو يخرج عن الإطار العمودي.
    """
    small = cv2.resize(frame_bgr, (288, 162), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 1) كاشف وجوه القطط المفتوح المصدر المدمج في OpenCV
    if target_animal.lower() == "cat":
        clf = _get_cat_cascade()
        if clf is not None:
            faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(26, 26))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                cx = (fx + fw * 0.5) / float(w)
                cy = (fy + fh * 0.48) / float(h)
                return cx, cy, gray, True

    # 2) خريطة التباين اللوني + الحواف + الحركة الفعلية (لتتبع جميع الحيوانات بدقة)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_map = cv2.magnitude(gx, gy)

    # تباين الخلفية عن المركز (Foreground Color Salience)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    border_mean = np.mean(np.concatenate([hsv[0, :, :], hsv[-1, :, :], hsv[:, 0, :], hsv[:, -1, :]], axis=0), axis=0)
    color_dist = np.linalg.norm(hsv - border_mean, axis=2)

    if prev_gray is not None:
        diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
        energy = edge_map * 0.40 + color_dist * 0.35 + diff * 2.0
    else:
        energy = edge_map * 0.55 + color_dist * 0.45

    # تجاهل الحواف القصوى جداً (حيث تظهر الشعارات عادة)
    mask = np.zeros_like(energy)
    mask[int(h * 0.06):int(h * 0.92), int(w * 0.06):int(w * 0.94)] = 1.0
    energy = energy * mask

    total_e = float(np.sum(energy))
    if total_e < 1e-3:
        return 0.5, 0.45, gray, False

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    cx = float(np.sum(np.sum(energy, axis=0) * xs) / total_e)
    cy = float(np.sum(np.sum(energy, axis=1) * ys) / total_e)

    # جذب لطيف نحو المركز ومنطقة الرأس العليا (0.44) لمنع قص الرأس
    cx = 0.78 * cx + 0.22 * 0.5
    cy = 0.70 * cy + 0.30 * 0.44
    return cx, cy, gray, False


def mid_pipeline_clip_scanner(video_path: str, target_animal: str, spoken_line: str) -> tuple:
    """
    السكانار الأوسط الشامل (قبل المونتاج):
    1) فحص OpenCV: الوضوح، الحركة الفعلية، عدم الظلام، وتقييم زاوية وإطار الحيوان (Framing).
    2) فحص الرؤية الحقيقية (Cloudflare Vision / HF Qwen-VL / HF CLIP):
       يتأكد أن الحيوان مطابق 100% (قطة منزلية وليست نمراً أو ثعباناً)، الزاوية واضحة والرأس غير مقطوع،
       ولا توجد كتابات أو علامات تجارية (مثل FELIX).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "Cannot open clip", {}

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total_frames / max(1.0, fps)
        if dur < 4.0 or total_frames < 35:
            return False, f"Too short ({dur:.1f}s)", {}

        laps, motions, cxs, cys = [], [], [], []
        face_hits = 0
        prev_gray = None
        mid_frame_bgr = None

        for frac in (0.12, 0.28, 0.46, 0.64, 0.82):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * frac))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if abs(frac - 0.46) < 0.05:
                mid_frame_bgr = frame.copy()

            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 10.0:
                return False, "Dark/blank frame", {}

            laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if prev_gray is not None:
                motions.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            cx, cy, _, found_face = _detect_subject_anchor_2d(frame, prev_gray, target_animal)
            cxs.append(cx)
            cys.append(cy)
            if found_face:
                face_hits += 1
            prev_gray = gray

        if len(laps) < 4 or mid_frame_bgr is None:
            return False, "Unreadable frames", {}

        avg_lap = float(np.mean(laps))
        avg_mot = float(np.mean(motions)) if motions else 0.0
        avg_cx = float(np.mean(cxs))
        avg_cy = float(np.mean(cys))

        if avg_lap < config.MIN_RAW_CLIP_LAPLACIAN:
            return False, f"Blurry (Lap={avg_lap:.1f})", {}
        if avg_mot < 0.90:
            return False, f"Static/boring (Motion={avg_mot:.2f})", {}
        # رفض اللقطات التي يكون فيها الحيوان ملتصقاً تماماً بالحد العلوي أو السفلي (تقطع رأسه)
        if avg_cy < 0.14 or avg_cy > 0.88:
            return False, f"Bad vertical framing (cy={avg_cy:.2f})", {}

        # تجهيز صورة نظيفة للفحص البصري (Storyboard 2x2 أو الإطار الأوسط)
        rgb_mid = cv2.cvtColor(mid_frame_bgr, cv2.COLOR_BGR2RGB)
        im_mid = Image.fromarray(rgb_mid).resize((480, 270), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im_mid.save(buf, format="JPEG", quality=78)
        mid_jpg = buf.getvalue()

        vision_verdict = "taxonomy_opencv_only"
        rule = ANIMAL_TAXONOMY_RULES.get(target_animal.lower(), {})
        display_animal = rule.get("display", target_animal)

        # أ) فحص Vision LLM (Cloudflare المُصلح -> HF Qwen2.5-VL -> Groq)
        vis = call_vision_json(
            mid_jpg,
            system_prompt=(
                "You are a strict Mid-Pipeline Visual QA Scanner for a US YouTube Shorts animal channel.\n"
                "REJECT immediately if:\n"
                "1. The animal is NOT the exact requested species (e.g., reject tiger/lion/cheetah/leopard/snake/squirrel when domestic house cat is requested!).\n"
                "2. The animal's head/face is awkwardly cut off, blurry, or tiny/distant.\n"
                "3. There is ANY visible brand text, logo, food box text (like FELIX), or watermark.\n"
                "Return ONLY raw JSON."
            ),
            user_prompt=(
                f"REQUIRED EXACT ANIMAL: {display_animal}\n"
                f"Spoken line context: {spoken_line}\n"
                "Return JSON:\n"
                "{\n"
                '  "exact_animal_match": true or false,\n'
                '  "good_angle_and_framing": true or false,\n'
                '  "has_text_or_watermark": true or false,\n'
                '  "detected_subject": "2-4 words of what you actually see",\n'
                '  "reason": "short reason"\n'
                "}"
            ),
        )
        if vis:
            if not vis.get("exact_animal_match", False):
                return False, f"Vision wrong animal: saw '{vis.get('detected_subject')}'", {}
            if not vis.get("good_angle_and_framing", True):
                return False, f"Vision bad angle/framing: {vis.get('reason')}", {}
            if vis.get("has_text_or_watermark", False):
                return False, f"Vision detected text/logo: {vis.get('reason')}", {}
            vision_verdict = f"LLM_VERIFIED ({vis.get('detected_subject', target_animal)})"
        else:
            # ب) فحص احتياطي رياضي فوري بـ Open-Source CLIP عبر HF_TOKEN
            clip_ok, clip_msg = _verify_animal_with_hf_clip(mid_jpg, target_animal)
            if clip_ok is False:
                return False, clip_msg, {}
            if clip_ok is True:
                vision_verdict = clip_msg

        return True, vision_verdict, {
            "duration": round(dur, 2),
            "laplacian": round(avg_lap, 1),
            "motion": round(avg_mot, 2),
            "avg_cx": round(avg_cx, 2),
            "avg_cy": round(avg_cy, 2),
            "cat_face_hits": face_hits,
            "vision_verdict": vision_verdict,
        }
    finally:
        cap.release()


def find_verified_beat_clips(
    beats: list,
    seen_ids: set,
    work_dir: str,
    target_animal: str = "",
    safe_fallbacks: list = None,
) -> list:
    """جلب وفحص لقطات كل جملة عبر السكانار الأوسط الصارم (نفس الحيوان + زاوية جيدة + بدون نصوص)."""
    clip_dir = os.path.join(work_dir, "beat_clips")
    os.makedirs(clip_dir, exist_ok=True)
    used_this_ep = set(seen_ids)
    verified_clips = []
    fallbacks = list(safe_fallbacks or ([target_animal] if target_animal else ["cat"]))

    for b_idx, beat in enumerate(beats):
        q_primary = str(beat.get("pixabay_query") or fallbacks[0]).strip()
        q_fb = str(beat.get("fallback_query") or fallbacks[b_idx % len(fallbacks)]).strip()
        spoken = str(beat.get("spoken_line") or "").strip()

        # تجميع مرشحين نظيفين بعد اجتياز فلتر الوسوم الصارم
        query_chain = [q_primary, q_fb] + [f for f in fallbacks if f not in (q_primary, q_fb)]
        candidates = []
        seen_local = set()
        for q in query_chain[:4]:
            for item in search_pixabay_videos(q, per_page=36, target_animal=target_animal):
                if item["pixabay_id"] in used_this_ep or item["pixabay_id"] in seen_local:
                    continue
                seen_local.add(item["pixabay_id"])
                candidates.append(item)
            if len(candidates) >= 14:
                break

        chosen_meta = None
        for cand in candidates[:12]:
            local_mp4 = os.path.join(clip_dir, f"b{b_idx}_{cand['raw_id']}.mp4")
            if not download_pixabay_video(cand["download_url"], local_mp4):
                continue

            ok_scan, scan_msg, stats_scan = mid_pipeline_clip_scanner(local_mp4, target_animal, spoken)
            if not ok_scan:
                print(f"[Mid-Scanner / Beat {b_idx+1}] REJECTED {cand['pixabay_id']}: {scan_msg}")
                try:
                    os.remove(local_mp4)
                except OSError:
                    pass
                continue

            used_this_ep.add(cand["pixabay_id"])
            cand["local_path"] = local_mp4
            cand["cv_stats"] = stats_scan
            chosen_meta = cand
            print(
                f"[Mid-Scanner / Beat {b_idx+1}] APPROVED {cand['pixabay_id']} "
                f"({cand['width']}x{cand['height']}, {scan_msg}, Motion={stats_scan['motion']})"
            )
            break

        if not chosen_meta:
            raise RuntimeError(
                f"Mid-Pipeline Scanner could not find a clean '{target_animal}' clip for beat #{b_idx+1} ('{q_primary}')."
            )
        verified_clips.append(chosen_meta)

    return verified_clips


# ==============================================================================
# 3. محرك الصوت الاحترافي (Microsoft Edge-TTS العصبي أولاً -> Kokoro Heart/Bella)
#    + حذف موسيقى الـ sin البدائية واستبدالها بخلفية دافئة ناعمة جداً (-29 dB)
# ==============================================================================
def _get_kokoro():
    global _KOKORO_INSTANCE, _KOKORO_TRIED
    if _KOKORO_TRIED:
        return _KOKORO_INSTANCE
    _KOKORO_TRIED = True
    if not (os.path.exists(config.KOKORO_MODEL_PATH) and os.path.exists(config.KOKORO_VOICES_PATH)):
        return None
    try:
        from kokoro_onnx import Kokoro
        _KOKORO_INSTANCE = Kokoro(config.KOKORO_MODEL_PATH, config.KOKORO_VOICES_PATH)
        print("[TTS] Kokoro-82M standby engine ready.")
    except Exception as e:
        print(f"[TTS] Kokoro-82M init note: {str(e)[:120]}")
        _KOKORO_INSTANCE = None
    return _KOKORO_INSTANCE


def _write_float_wav(samples: np.ndarray, sample_rate: int, out_wav: str):
    arr = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


def _tts_edge(text: str, voice: str, out_wav: str) -> bool:
    """أفضل أصوات السرد المجانية على GitHub (Microsoft Neural Voices) بنبرة حيوية دافئة."""
    try:
        import edge_tts
        tmp_mp3 = out_wav + ".mp3"

        async def _gen():
            comm = edge_tts.Communicate(text, voice=voice, rate="+4%", pitch="+0Hz")
            await comm.save(tmp_mp3)

        asyncio.run(_gen())
        if not os.path.exists(tmp_mp3) or os.path.getsize(tmp_mp3) < 1200:
            return False
        res = _run_ffmpeg(["ffmpeg", "-y", "-i", tmp_mp3, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav], timeout=30)
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)
        return res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 4000
    except Exception as e:
        print(f"[TTS] Edge-TTS note ({voice}): {str(e)[:110]}")
        return False


def _tts_kokoro(text: str, voice: str, out_wav: str, speed: float = 1.02) -> bool:
    kokoro = _get_kokoro()
    if kokoro is None:
        return False
    try:
        samples, sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        if samples is None or len(samples) < int(sr * 0.25):
            return False
        _write_float_wav(samples, sr, out_wav)
        # إعادة التعيين إلى 44100Hz لضمان التوافق التام عند الدمج
        tmp44 = out_wav + ".44k.wav"
        res = _run_ffmpeg(["ffmpeg", "-y", "-i", out_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", tmp44], timeout=25)
        if res.returncode == 0 and os.path.exists(tmp44):
            os.replace(tmp44, out_wav)
        return os.path.exists(out_wav) and os.path.getsize(out_wav) > 4000
    except Exception as e:
        print(f"[TTS] Kokoro error ({voice}): {str(e)[:110]}")
        return False


def _trim_silence_gently(in_wav: str, out_wav: str) -> float:
    """قص لطيف جداً للصمت الميت فقط دون لمس نهايات الحروف."""
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-i", in_wav,
        "-af", (
            "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-52dB,"
            "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-54dB,areverse,"
            "apad=pad_dur=0.10"
        ),
        "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=30)

    if res.returncode != 0 or not os.path.exists(out_wav) or os.path.getsize(out_wav) < 16_000:
        _run_ffmpeg(["ffmpeg", "-y", "-i", in_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav], timeout=20)

    with wave.open(out_wav, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _generate_warm_ambient_pad_wav(duration_sec: float, out_wav: str) -> bool:
    """
    خلفية موسيقية دافئة وناعمة جداً (Warm Lo-Fi Ambient Pad) مفلترة على 420Hz ومخلوطة تحت الصوت (-29 dB)
    — بدون أي رنات أو نبضات sin مزعجة.
    """
    sr = 44100
    n = max(sr, int(round(duration_sec * sr)))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)

    # أربع كوردات دافئة متدرجة بنعومة (C maj7 -> A min7 -> F maj7 -> G6)
    chords = [
        (130.81, 164.81, 196.00, 246.94),
        (110.00, 164.81, 196.00, 261.63),
        (174.61, 220.00, 261.63, 329.63),
        (146.83, 196.00, 246.94, 293.66),
    ]
    bar_sec = 4.0
    pad = np.zeros(n, dtype=np.float32)
    bar_samples = int(bar_sec * sr)
    n_bars = (n // bar_samples) + 1

    for bi in range(n_bars):
        s = bi * bar_samples
        e = min(n, s + bar_samples)
        if s >= n:
            break
        ln = e - s
        lt = t[s:e] - t[s]
        # تنعيم الانتقال بين الكوردات (crossfade ناعم)
        env = np.minimum(1.0, lt / 0.65) * np.minimum(1.0, (lt[-1] - lt + 0.01) / 0.65)
        chord_sig = np.zeros(ln, dtype=np.float32)
        for freq in chords[bi % len(chords)]:
            chord_sig += np.sin(2.0 * np.pi * freq * lt)
        pad[s:e] += (chord_sig / 4.0) * env

    # تنعيم البداية والنهاية
    fade = min(int(sr * 0.6), n // 4)
    if fade > 0:
        pad[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        pad[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    raw_pad = out_wav + ".raw.wav"
    _write_float_wav(pad * 0.35, sr, raw_pad)
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_pad,
        "-af", "lowpass=f=420,aecho=0.8:0.7:60:0.25,volume=-27dB",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=35)
    if os.path.exists(raw_pad):
        os.remove(raw_pad)
    return res.returncode == 0 and os.path.exists(out_wav)


def build_beat_synced_audio(beats: list, mode: str, work_dir: str) -> tuple:
    sr = 44100
    # أفضل أصوات السرد الطبيعي الحيوي لـ YouTube Shorts
    edge_voice = random.choice([
        "en-US-AndrewMultilingualNeural",
        "en-US-AvaMultilingualNeural",
        "en-US-BrianMultilingualNeural",
        "en-US-EmmaMultilingualNeural",
    ])
    # أفضل صوتين فقط في Kokoro كاحتياطي (استبعاد am_adam الجاف)
    kokoro_voice = random.choice(["af_heart", "af_bella"])

    locked_engine_name = None
    beat_wavs = []
    beat_timings = []

    tts_dir = os.path.join(work_dir, "tts_beats")
    os.makedirs(tts_dir, exist_ok=True)

    for idx, beat in enumerate(beats):
        line_text = re.sub(r"\s+", " ", str(beat.get("spoken_line") or "")).strip()
        if not line_text:
            raise RuntimeError(f"Empty spoken_line in beat #{idx+1}")

        raw_wav = os.path.join(tts_dir, f"raw_{idx}.wav")
        clean_wav = os.path.join(tts_dir, f"clean_{idx}.wav")

        engine_map = {
            "edge_tts": lambda: _tts_edge(line_text, edge_voice, raw_wav),
            "kokoro": lambda: _tts_kokoro(line_text, kokoro_voice, raw_wav, speed=1.02),
        }

        if locked_engine_name is None:
            for ename in ("edge_tts", "kokoro"):
                if engine_map[ename]():
                    locked_engine_name = ename
                    chosen_v = edge_voice if ename == "edge_tts" else kokoro_voice
                    print(f"[TTS] Locked studio voice: {ename} ({chosen_v})")
                    break
            if locked_engine_name is None:
                raise RuntimeError("Both Edge-TTS and Kokoro voice engines failed.")
        else:
            if not engine_map[locked_engine_name]():
                fallback_eng = "kokoro" if locked_engine_name == "edge_tts" else "edge_tts"
                if not engine_map[fallback_eng]():
                    raise RuntimeError(f"TTS failed on beat #{idx+1}")

        _trim_silence_gently(raw_wav, clean_wav)
        beat_wavs.append(clean_wav)

    gap_samples = int(sr * 0.11)
    end_pad_samples = int(sr * 0.45)

    segments = []
    cursor_sec = 0.0
    for idx, wav_path in enumerate(beat_wavs):
        with wave.open(wav_path, "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        seg_dur = len(arr) / float(sr)

        tail_gap = (gap_samples / float(sr)) if idx < len(beat_wavs) - 1 else (end_pad_samples / float(sr))
        start_sec = cursor_sec
        end_sec = cursor_sec + seg_dur + tail_gap
        beat_timings.append({
            "index": idx,
            "start": round(start_sec, 3),
            "end": round(end_sec, 3),
            "duration": round(end_sec - start_sec, 3),
            "is_punchline": bool(beats[idx].get("is_punchline", idx == len(beat_wavs) - 1)),
        })
        segments.append(arr)
        segments.append(np.zeros(gap_samples if idx < len(beat_wavs) - 1 else end_pad_samples, dtype=np.float32))
        cursor_sec = end_sec

    voice_only = np.clip(np.concatenate(segments), -0.98, 0.98)
    voice_clean_wav = os.path.join(work_dir, "voice_only_clean.wav")
    _write_float_wav(voice_only, sr, voice_clean_wav)

    # نسخة نقية 16kHz لـ Whisper لضمان دقة توقيت الكلمات
    audio_whisper = os.path.join(work_dir, "audio_whisper_16k.wav")
    _run_ffmpeg([
        "ffmpeg", "-y", "-i", voice_clean_wav,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        audio_whisper,
    ], timeout=40)

    # معالجة استوديو للصوت البشري (وضوح ودفء) ثم دمجه مع الخلفية الهادئة جداً
    voice_studio_wav = os.path.join(work_dir, "voice_studio.wav")
    res_v = _run_ffmpeg([
        "ffmpeg", "-y", "-i", voice_clean_wav,
        "-af", (
            "highpass=f=75,"
            "equalizer=f=210:t=q:w=1.2:g=2.0,"
            "equalizer=f=3200:t=q:w=1.5:g=2.5,"
            "acompressor=threshold=-16dB:ratio=2.2:attack=12:release=140,"
            f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=8"
        ),
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        voice_studio_wav,
    ], timeout=60)
    if res_v.returncode != 0:
        raise RuntimeError(f"Voice studio mastering failed: {res_v.stderr[-300:]}")

    audio_master = os.path.join(work_dir, "audio_master.wav")
    pad_wav = os.path.join(work_dir, "warm_pad.wav")
    if _generate_warm_ambient_pad_wav(cursor_sec, pad_wav):
        res_mix = _run_ffmpeg([
            "ffmpeg", "-y",
            "-i", voice_studio_wav,
            "-i", pad_wav,
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]",
            "-map", "[aout]",
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
            audio_master,
        ], timeout=60)
        if res_mix.returncode != 0:
            os.replace(voice_studio_wav, audio_master)
    else:
        os.replace(voice_studio_wav, audio_master)

    return audio_master, audio_whisper, beat_timings, round(cursor_sec, 3), locked_engine_name


# ==============================================================================
# 4. الترجمة المتزامنة بلا أي تداخل سطور (إصلاح نهائي لمشكلة الثانية 00:10)
# ==============================================================================
def _get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel
        print("[Whisper] Loading base.en model...", flush=True)
        _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
        print("[Whisper] Model ready.", flush=True)
    return _WHISPER_MODEL


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - math.floor(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean_ass_word(w: str) -> str:
    return re.sub(r"[{}\\\r\n]", "", str(w or "")).strip()


def _norm_token(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _align_script_words_to_whisper(whisper_words: list, script_text: str) -> list:
    script_tokens = [_clean_ass_word(w) for w in str(script_text or "").split() if _clean_ass_word(w)]
    if not script_tokens or len(whisper_words) < 5:
        return whisper_words

    w_norm = [_norm_token(w[0]) for w in whisper_words]
    s_norm = [_norm_token(w) for w in script_tokens]

    sm = difflib.SequenceMatcher(None, w_norm, s_norm, autojunk=False)
    aligned = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for wi, si in zip(range(i1, i2), range(j1, j2)):
                aligned.append((script_tokens[si], whisper_words[wi][1], whisper_words[wi][2]))
        elif tag == "replace":
            t_start = whisper_words[i1][1]
            t_end = whisper_words[i2 - 1][2]
            n_rep = max(1, j2 - j1)
            span = max(0.12, t_end - t_start)
            step = span / n_rep
            for k, si in enumerate(range(j1, j2)):
                aligned.append((script_tokens[si], t_start + k * step, t_start + (k + 1) * step))
        elif tag == "insert":
            prev_end = aligned[-1][2] if aligned else (whisper_words[0][1] if whisper_words else 0.0)
            next_start = whisper_words[i1][1] if i1 < len(whisper_words) else (prev_end + 0.25)
            span = max(0.10, next_start - prev_end)
            n_ins = max(1, j2 - j1)
            step = span / n_ins
            for k, si in enumerate(range(j1, j2)):
                aligned.append((script_tokens[si], prev_end + k * step, prev_end + (k + 1) * step))

    # ضمان تسلسل زمني تصاعدي صارم لكل كلمة
    monotonic = []
    last_t = 0.0
    for txt, ws, we in (aligned if len(aligned) >= int(len(script_tokens) * 0.7) else whisper_words):
        s_t = max(last_t, float(ws))
        e_t = max(s_t + 0.05, float(we))
        monotonic.append((txt, s_t, e_t))
        last_t = s_t
    return monotonic


def generate_dynamic_ass(audio_whisper_wav: str, ass_path: str, script_text: str = "") -> list:
    model = _get_whisper_model()
    segments, _ = model.transcribe(audio_whisper_wav, beam_size=2, word_timestamps=True, vad_filter=False)

    raw_words = []
    for seg in segments:
        for w in (seg.words or []):
            clean = _clean_ass_word(w.word)
            if clean:
                raw_words.append((clean, float(w.start), float(w.end)))

    words = _align_script_words_to_whisper(raw_words, script_text)
    print(f"[Whisper] Aligned {len(words)} exact script words (zero-overlap mode).", flush=True)

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {config.VIDEO_WIDTH}\n"
        f"PlayResY: {config.VIDEO_HEIGHT}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Kinetic,DejaVu Sans,68,&H00FFFFFF,&H0000D7FF,&H00000000,&H90000000,"
        "-1,0,0,0,100,100,0,0,1,6,3,2,90,145,450,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    # تقسيم نظيف يحترم نهاية الجمل (. ! ?) فلا يدمج نهاية جملة ببداية جملة جديدة
    chunks, cur = [], []
    for item in words:
        cur.append(item)
        ends_sentence = item[0].endswith((".", "!", "?"))
        ends_clause = item[0].endswith((",", ";", ":"))
        if ends_sentence or len(cur) >= 3 or (len(cur) >= 2 and ends_clause):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    events = []
    for chunk in chunks:
        for active_i, (_, w_start, w_end) in enumerate(chunk):
            end_t = chunk[active_i + 1][1] if active_i + 1 < len(chunk) else (w_end + 0.06)
            if end_t <= w_start + 0.04:
                end_t = w_start + 0.06

            styled_parts = []
            for j, (txt, _, _) in enumerate(chunk):
                up = txt.upper()
                if j == active_i:
                    styled_parts.append(r"{\c&H0000D7FF&\fscx110\fscy110}" + up + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                else:
                    styled_parts.append(up)
            events.append({"start": w_start, "end": end_t, "text": " ".join(styled_parts)})

    # ضمان رياضي صارم: مستحيل أن يتداخل سطران في الزمن (end[i] <= start[i+1] - 0.01)
    for i in range(len(events) - 1):
        next_start = events[i + 1]["start"]
        if events[i]["end"] > next_start - 0.01:
            events[i]["end"] = max(events[i]["start"] + 0.03, next_start - 0.01)

    lines = [header]
    for ev in events:
        if ev["end"] > ev["start"] + 0.01:
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(ev['start'])},{_fmt_ass_time(ev['end'])},Kinetic,,0,0,0,,{ev['text']}\n"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return words


# ==============================================================================
# 5. المونتاج العمودي الذكي بتتبع ثنائي الأبعاد (X و Y) لمنع قطع رأس الحيوان
# ==============================================================================
def _render_single_tracked_segment(
    src_mp4: str,
    out_mp4: str,
    target_dur: float,
    target_animal: str = "",
    src_start_frac: float = 0.0,
    src_end_frac: float = 1.0,
    zoom_start: float = 1.0,
    zoom_end: float = 1.04,
    badge_text: str = "",
) -> dict:
    cap_probe = cv2.VideoCapture(src_mp4)
    if not cap_probe.isOpened():
        raise RuntimeError(f"Failed to open clip: {src_mp4}")
    try:
        src_fps = cap_probe.get(cv2.CAP_PROP_FPS) or 25.0
        total_src_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        src_dur = total_src_frames / max(1.0, src_fps)
    finally:
        cap_probe.release()

    if src_dur < 1.5:
        raise RuntimeError(f"Clip too short ({src_dur:.1f}s): {src_mp4}")

    start_sec = max(0.0, src_dur * src_start_frac)
    avail_dur = max(0.5, src_dur * (src_end_frac - src_start_frac))
    tmp_norm = out_mp4 + ".norm.mp4"

    scale_vf = f"scale=w=1920:h=1920:force_original_aspect_ratio=decrease:force_divisible_by=2,fps={config.FPS}"
    if avail_dur >= target_dur + 0.15:
        prep_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start_sec:.3f}", "-i", src_mp4,
            "-t", f"{target_dur + 0.20:.3f}",
            "-vf", scale_vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-an",
            tmp_norm,
        ]
    else:
        prep_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-stream_loop", "-1", "-i", src_mp4,
            "-t", f"{target_dur + 0.20:.3f}",
            "-vf", scale_vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", "-an",
            tmp_norm,
        ]

    prep_res = _run_ffmpeg(prep_cmd, timeout=90)
    if prep_res.returncode != 0 or not os.path.exists(tmp_norm):
        raise RuntimeError(f"Failed preparing normalized segment: {prep_res.stderr[-300:]}")

    n_out = max(12, int(round(target_dur * config.FPS)))

    try:
        raw_cxs, raw_cys = [], []
        prev_g = None
        cap1 = cv2.VideoCapture(tmp_norm)
        try:
            for _ in range(n_out):
                ok, fr = cap1.read()
                if not ok or fr is None:
                    break
                cx, cy, prev_g, _ = _detect_subject_anchor_2d(fr, prev_g, target_animal)
                raw_cxs.append(cx)
                raw_cys.append(cy)
        finally:
            cap1.release()

        if not raw_cxs:
            raise RuntimeError(f"No readable frames in {tmp_norm}")
        while len(raw_cxs) < n_out:
            raw_cxs.append(raw_cxs[-1])
            raw_cys.append(raw_cys[-1])

        # تنعيم ثنائي الاتجاه لمسار الكاميرا (حركة سينمائية هادئة بدون اهتزاز)
        smooth_cxs, smooth_cys = list(raw_cxs), list(raw_cys)
        alpha = 0.07
        for i in range(1, n_out):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i - 1]
            smooth_cys[i] = alpha * smooth_cys[i] + (1.0 - alpha) * smooth_cys[i - 1]
        for i in range(n_out - 2, -1, -1):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i + 1]
            smooth_cys[i] = alpha * smooth_cys[i] + (1.0 - alpha) * smooth_cys[i + 1]

        badge_overlay = _make_beat_badge_bgra(badge_text) if badge_text else None

        ff_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}",
            "-r", str(config.FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p", "-an",
            out_mp4,
        ]
        proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        cap2 = cv2.VideoCapture(tmp_norm)
        target_aspect = config.VIDEO_WIDTH / float(config.VIDEO_HEIGHT)
        last_fr = None

        try:
            for out_i in range(n_out):
                ok, fr = cap2.read()
                if ok and fr is not None:
                    last_fr = fr
                elif last_fr is not None:
                    fr = last_fr
                else:
                    break

                h, w = fr.shape[:2]
                progress = out_i / max(1, n_out - 1)
                zoom = zoom_start + (zoom_end - zoom_start) * progress

                if (w / float(h)) > target_aspect:
                    crop_h = max(64, int(round(h / zoom)))
                    crop_w = max(36, int(round(crop_h * target_aspect)))
                else:
                    crop_w = max(36, int(round(w / zoom)))
                    crop_h = max(64, int(round(crop_w / target_aspect)))

                crop_w = min(w, crop_w)
                crop_h = min(h, crop_h)

                cx_px = int(round(smooth_cxs[out_i] * w))
                cy_px = int(round(smooth_cys[out_i] * h))
                x1 = max(0, min(w - crop_w, cx_px - crop_w // 2))
                y1 = max(0, min(h - crop_h, cy_px - crop_h // 2))

                cropped = fr[y1:y1 + crop_h, x1:x1 + crop_w]
                out_fr = cv2.resize(cropped, (config.VIDEO_WIDTH, config.VIDEO_HEIGHT), interpolation=cv2.INTER_LINEAR)
                out_fr = cv2.convertScaleAbs(out_fr, alpha=1.04, beta=2)

                if badge_overlay is not None:
                    _alpha_blit(out_fr, badge_overlay, x=(config.VIDEO_WIDTH - badge_overlay.shape[1]) // 2, y=342)

                proc.stdin.write(out_fr.tobytes())
        finally:
            cap2.release()
            if proc.stdin:
                proc.stdin.close()
            err_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"FFmpeg tracked segment failed: {err_out[-300:]}")

        return {
            "avg_cx": round(float(np.mean(smooth_cxs)), 3),
            "avg_cy": round(float(np.mean(smooth_cys)), 3),
            "frames": n_out,
        }
    finally:
        if os.path.exists(tmp_norm):
            try:
                os.remove(tmp_norm)
            except Exception:
                pass


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _make_beat_badge_bgra(text: str) -> np.ndarray:
    txt = str(text or "").strip().upper()[:24]
    font = _load_bold_font(32)
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), txt, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 30, 13
    W, H = tw + pad_x * 2, th + pad_y * 2 + 6
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle([0, 0, W - 1, H - 1], radius=24, fill=(255, 205, 0, 235), outline=(255, 255, 255, 220), width=3)
    draw.text(((W - tw) // 2, (H - th) // 2 - 3), txt, fill=(18, 18, 22, 255), font=font)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGBA2BGRA)


def _alpha_blit(dst_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int):
    sh, sw = src_bgra.shape[:2]
    dh, dw = dst_bgr.shape[:2]
    if x < 0 or y < 0 or x + sw > dw or y + sh > dh:
        return
    roi = dst_bgr[y:y + sh, x:x + sw]
    alpha = (src_bgra[:, :, 3:4].astype(np.float32)) / 255.0
    dst_bgr[y:y + sh, x:x + sw] = (src_bgra[:, :, :3].astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def render_smart_vertical_video(episode: dict, beat_timings: list, total_dur: float, work_dir: str) -> tuple:
    beats = episode["beats"]
    beat_clips = episode["beat_clips"]
    target_animal = str(episode.get("animal") or "")
    seg_paths, stats_list = [], []

    for idx, bt in enumerate(beat_timings):
        print(f"[VideoTrack] Rendering 2D-tracked segment {idx+1}/{len(beat_timings)} ({bt['duration']:.2f}s)...", flush=True)
        clip_mp4 = beat_clips[idx]["local_path"]
        badge = str(beats[idx].get("beat_badge") or "").strip()
        # زوم خفيف ومحسوب يمنع قطع رأس الحيوان
        z0, z1 = (1.02, 1.07) if bt["is_punchline"] else (1.00, 1.04)
        seg_out = os.path.join(work_dir, f"seg_{idx}.mp4")
        st = _render_single_tracked_segment(
            src_mp4=clip_mp4,
            out_mp4=seg_out,
            target_dur=bt["duration"],
            target_animal=target_animal,
            src_start_frac=0.05,
            src_end_frac=0.95,
            zoom_start=z0,
            zoom_end=z1,
            badge_text=badge,
        )
        seg_paths.append(seg_out)
        stats_list.append(st)

    concat_list = os.path.join(work_dir, "concat_list.txt")
    with open(concat_list, "w", encoding="utf-8") as f:
        for p in seg_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")

    merged_mp4 = os.path.join(work_dir, "visual_track_1080x1920.mp4")
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-r", str(config.FPS), "-t", f"{total_dur:.3f}", "-an",
        merged_mp4,
    ], timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"Failed merging visual track: {res.stderr[-300:]}")

    return merged_mp4, {"segments": len(seg_paths), "track_centers": [(s["avg_cx"], s["avg_cy"]) for s in stats_list]}


# ==============================================================================
# 6. الهوك الزجاجي العلوي والتظليل السفلي
# ==============================================================================
def _wrap_text(text: str, font: ImageFont.FreeTypeFont, max_w: int, draw: ImageDraw.ImageDraw) -> list:
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), test, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines[:2]


def render_glass_overlay_png(out_png: str, hook_banner: str):
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)

    grad_h = 620
    grad_start = H - grad_h
    arr = np.zeros((grad_h, W, 4), dtype=np.uint8)
    arr[:, :, 3] = ((np.linspace(0.0, 1.0, grad_h) ** 1.7) * 165.0)[:, None].astype(np.uint8)
    im.alpha_composite(Image.fromarray(arr, mode="RGBA"), dest=(0, grad_start))

    banner_txt = str(hook_banner or "WAIT FOR IT...").strip().upper()
    font = _load_bold_font(44)
    lines = _wrap_text(banner_txt, font, max_w=W - 180, draw=draw)

    line_heights, max_lw = [], 0
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        max_lw = max(max_lw, bb[2] - bb[0])
        line_heights.append(bb[3] - bb[1])

    pad_x, pad_y, line_gap = 42, 22, 10
    box_w = min(W - 96, max(520, max_lw + pad_x * 2))
    box_h = sum(line_heights) + line_gap * max(0, len(lines) - 1) + pad_y * 2 + 8
    box_x = (W - box_w) // 2
    box_y = 160

    draw.rounded_rectangle([box_x + 4, box_y + 8, box_x + box_w + 4, box_y + box_h + 8], radius=28, fill=(0, 0, 0, 120))
    draw.rounded_rectangle([box_x, box_y, box_x + box_w, box_y + box_h], radius=28, fill=(14, 16, 24, 220), outline=(255, 208, 0, 235), width=4)

    cur_y = box_y + pad_y
    for idx, ln in enumerate(lines):
        bb = draw.textbbox((0, 0), ln, font=font)
        tx = (W - (bb[2] - bb[0])) // 2
        draw.text((tx + 2, cur_y + 2), ln, fill=(0, 0, 0, 200), font=font)
        draw.text((tx, cur_y), ln, fill=(255, 255, 255, 255), font=font)
        cur_y += line_heights[idx] + line_gap

    im.save(out_png, format="PNG")


# ==============================================================================
# 7. الفحص البصري النهائي لشبكة 6 لقطات (تأكيد تطابق الحيوان وعدم وجود عيوب)
# ==============================================================================
def verify_final_contact_sheet(grid_bytes: bytes, episode: dict) -> tuple:
    target_animal = str(episode.get("animal") or "pet")
    rule = ANIMAL_TAXONOMY_RULES.get(target_animal.lower(), {})
    display_animal = rule.get("display", target_animal)

    vis = call_vision_json(
        grid_bytes,
        system_prompt=(
            "You are the Final Quality Gate Auditor for a US YouTube Shorts animal channel.\n"
            "Inspect this 3x2 contact sheet (6 frames of the FINAL rendered vertical video).\n"
            "REJECT immediately if ANY frame shows the wrong animal species (e.g., tiger/snake/squirrel instead of house cat), "
            "cut-off heads, overlapping captions, or brand text/watermarks.\n"
            "Return ONLY raw JSON."
        ),
        user_prompt=(
            f"REQUIRED ANIMAL IN ALL FRAMES: {display_animal}\n"
            f"Title: {episode.get('title')}\n"
            'Return JSON: {"approved": true or false, "vision_final_score": integer 1 to 10, "notes": "1 brief sentence"}'
        ),
    )
    if not vis:
        return True, {"vision_final_score": "mid_scanner_only"}

    score = int(vis.get("vision_final_score") or 0)
    notes = str(vis.get("notes") or "").strip()
    if not vis.get("approved", False) or score < config.MIN_VISION_QA_SCORE:
        return False, f"Gate 5 Final Vision rejected video (score={score}/10): {notes}"

    return True, {"vision_final_score": f"{score}/10", "vision_notes": notes}
