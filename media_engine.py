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
import time
import wave
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
PIXABAY_VIDEO_URL = "https://pixabay.com/api/videos/"
HF_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
HF_CLIP_URL = "https://router.huggingface.co/hf-inference/models/openai/clip-vit-base-patch32"

_WHISPER_MODEL = None
_KOKORO_INSTANCE = None
_KOKORO_TRIED = False
_CAT_CASCADE = None
_CAT_CASCADE_TRIED = False
_CF_AGREED_MODELS = set()

_GLOBAL_BANNED_TAGS = {
    "cartoon", "animation", "animated", "3d", "illustration", "drawing",
    "ai generated", "vector", "logo", "text", "banner", "commercial",
    "advertisement", "packaging", "toy", "plush", "statue", "sculpture",
    "costume", "mask", "robot", "cgi", "render",
}

_INTENSE_LINE_KEYWORDS = (
    "bite", "swipe", "scratch", "attack", "predator", "hunter", "pounce",
    "sprint", "zoomies", "adrenaline", "annoyed", "angry", "warning",
    "trap", "danger", "chatter", "prey", "kill", "strike", "wild",
)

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
            "a box with brand text or distant landscape",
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
        "clip_pos": "a clear close-up photo of a domestic pet dog or puppy",
        "clip_negs": [
            "a domestic cat or kitten",
            "a wild wolf, fox, or bear",
            "a snake, squirrel, or bird",
            "a distant wide landscape or beach with a tiny speck",
        ],
    },
    "owl": {
        "display": "real owl bird",
        "whitelist": {"owl", "owls", "barn owl", "snowy owl", "eagle owl", "horned owl"},
        "blacklist": {"cat", "dog", "snake", "squirrel", "tiger", "lion", "fish", "duck", "chicken", "parrot", "penguin"},
        "clip_pos": "a clear close-up photo of an owl bird",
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
        "clip_pos": "a clear close-up photo of a raccoon",
        "clip_negs": ["a squirrel or fox", "a cat or dog", "a bear or panda"],
    },
    "fox": {
        "display": "real fox",
        "whitelist": {"fox", "foxes", "red fox", "arctic fox"},
        "blacklist": {"dog", "cat", "wolf", "coyote", "squirrel", "deer", "bear", "tiger", "lion", "snake"},
        "clip_pos": "a clear close-up photo of a wild fox",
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


# ==============================================================================
# 1. سكانار الرؤية متعدد المزوّدين (Cloudflare + HF Qwen-VL + HF CLIP + Groq)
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
                        "max_tokens": 380,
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

    llava_url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/llava-hf/llava-1.5-7b-hf"
    try:
        resp = requests.post(
            llava_url,
            headers=headers,
            json={
                "image": list(image_bytes),
                "prompt": f"{system_prompt}\n{user_prompt}\nReturn ONLY raw JSON.",
                "max_tokens": 320,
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
                    "max_tokens": 380,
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

    cf = _call_cloudflare_vision(image_bytes, system_prompt, user_prompt)
    if cf:
        return cf

    return _call_hf_vision_json(image_bytes, system_prompt, user_prompt)


# ==============================================================================
# 2. فلتر Pixabay المُصلح + السكانار الأوسط ثنائي الإطارات (START + MID)
# ==============================================================================
def _passes_taxonomy_filter(
    tags_str: str,
    target_animal: str,
    scene_mood: str = "",
    spoken_line: str = "",
) -> tuple:
    if not target_animal:
        return True, "no_target"

    low_full = f" {str(tags_str or '').lower()} "
    tag_tokens = {t.strip().lower() for t in str(tags_str or "").split(",") if t.strip()}
    word_tokens = set(re.findall(r"[a-z]+", low_full))

    for bad in _GLOBAL_BANNED_TAGS:
        if (" " in bad and bad in low_full) or (bad in tag_tokens) or (bad in word_tokens):
            return False, f"banned_global:{bad}"

    # فصل المزاج المطلوب عن المزاج الممنوع بدقة (إصلاح خطأ 'NOT sleeping')
    mood_low = str(scene_mood or "").lower()
    mood_parts = re.split(r"(?:—|--|-)?\s*\b(?:not|never)\b", mood_low, maxsplit=1)
    wanted_mood = mood_parts[0]
    forbidden_mood = mood_parts[1] if len(mood_parts) > 1 else ""

    if any(w in wanted_mood for w in ("sleeping", "napping", "sleepy", "upside down")):
        for clash in ("beach", "ocean", "sea", "swimming", "waterfall", "eating", "bowl", "food", "party", "running"):
            if clash in word_tokens or clash in tag_tokens:
                return False, f"mood_clash:{clash}"

    if any(w in forbidden_mood for w in ("sleeping", "sleep")):
        for clash in ("sleeping", "sleep", "nap", "napping", "asleep"):
            if clash in word_tokens or clash in tag_tokens:
                return False, f"forbidden_mood:{clash}"

    # منع لقطات اللعق والمداعبة والنوم أثناء جمل العضّ والخدش والمطاردة
    line_low = str(spoken_line or "").lower()
    if any(k in line_low for k in _INTENSE_LINE_KEYWORDS):
        for clash in ("grooming", "licking", "cuddling", "cuddle", "kissing", "hug", "sleeping", "sleep", "nap", "asleep"):
            if clash in word_tokens or clash in tag_tokens:
                return False, f"line_tone_clash:{clash}"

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


def search_pixabay_videos(
    query: str,
    per_page: int = 36,
    target_animal: str = "",
    scene_mood: str = "",
    spoken_line: str = "",
) -> list:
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

        ok_tax, _ = _passes_taxonomy_filter(tags_str, target_animal, scene_mood=scene_mood, spoken_line=spoken_line)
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
        if not vid_id or not chosen or dur < 4.0:
            continue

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
    small = cv2.resize(frame_bgr, (288, 162), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    if target_animal.lower() == "cat":
        clf = _get_cat_cascade()
        if clf is not None:
            faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(26, 26))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                cx = (fx + fw * 0.5) / float(w)
                cy = (fy + fh * 0.48) / float(h)
                return cx, cy, gray, True

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_map = cv2.magnitude(gx, gy)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    border_mean = np.mean(np.concatenate([hsv[0, :, :], hsv[-1, :, :], hsv[:, 0, :], hsv[:, -1, :]], axis=0), axis=0)
    color_dist = np.linalg.norm(hsv - border_mean, axis=2)

    if prev_gray is not None and prev_gray.shape == gray.shape:
        diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
        energy = edge_map * 0.40 + color_dist * 0.35 + diff * 2.0
    else:
        energy = edge_map * 0.55 + color_dist * 0.45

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

    cx = 0.78 * cx + 0.22 * 0.5
    cy = 0.70 * cy + 0.30 * 0.44
    return cx, cy, gray, False


def _build_two_frame_strip(early_bgr: np.ndarray, mid_bgr: np.ndarray) -> bytes:
    """يدمج لقطة البداية (14%) ولقطة الوسط (52%) في صورة واحدة ليكشف السكانار ظهر الحيوان أو تغير المشهد فوراً."""
    font = _load_bold_font(20)
    im1 = Image.fromarray(cv2.cvtColor(early_bgr, cv2.COLOR_BGR2RGB)).resize((320, 220), Image.Resampling.LANCZOS)
    im2 = Image.fromarray(cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2RGB)).resize((320, 220), Image.Resampling.LANCZOS)

    strip = Image.new("RGB", (648, 220), (12, 12, 12))
    strip.paste(im1, (0, 0))
    strip.paste(im2, (328, 0))

    draw = ImageDraw.Draw(strip)
    draw.rectangle([6, 6, 92, 34], fill=(0, 0, 0))
    draw.text((12, 9), "START", fill=(255, 215, 0), font=font)
    draw.rectangle([334, 6, 396, 34], fill=(0, 0, 0))
    draw.text((342, 9), "MID", fill=(255, 215, 0), font=font)

    buf = io.BytesIO()
    strip.save(buf, format="JPEG", quality=78)
    return buf.getvalue()


def mid_pipeline_clip_scanner(
    video_path: str,
    target_animal: str,
    spoken_line: str,
    scene_mood: str = "",
    beat_visual: str = "",
    is_opening_hook: bool = False,
) -> tuple:
    """
    السكانار الأوسط ثنائي الإطارات (START + MID):
    1) يتأكد من نفس الحيوان بدقة وقربه من الكاميرا وخلوه من النصوص.
    2) في اللقطة الأولى (0-3 ثوانٍ): يرفض فوراً أي لقطة يعطي فيها الحيوان ظهره للكاميرا.
    3) يرفض بشكل صارم (REJECT) أي تناقض واضح مع الجملة المنطوقة (مثل لعق/نوم أثناء حديث عن العضّ أو الأدرينالين).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "REJECT", "Cannot open clip", {}

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total_frames / max(1.0, fps)
        if dur < 3.5 or total_frames < 30:
            return "REJECT", f"Too short ({dur:.1f}s)", {}

        laps, motions, cxs, cys = [], [], [], []
        face_hits = 0
        prev_motion_gray = None
        prev_anchor_gray = None
        early_frame_bgr = None
        mid_frame_bgr = None

        for frac in (0.14, 0.32, 0.52, 0.70, 0.86):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total_frames * frac))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if early_frame_bgr is None:
                early_frame_bgr = frame.copy()
            if abs(frac - 0.52) < 0.06:
                mid_frame_bgr = frame.copy()

            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 10.0:
                return "REJECT", "Dark/blank frame", {}

            laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if prev_motion_gray is not None and prev_motion_gray.shape == gray.shape:
                motions.append(float(np.mean(cv2.absdiff(gray, prev_motion_gray))))
            prev_motion_gray = gray

            cx, cy, prev_anchor_gray, found_face = _detect_subject_anchor_2d(frame, prev_anchor_gray, target_animal)
            cxs.append(cx)
            cys.append(cy)
            if found_face:
                face_hits += 1

        if mid_frame_bgr is None:
            mid_frame_bgr = early_frame_bgr
        if len(laps) < 4 or early_frame_bgr is None or mid_frame_bgr is None:
            return "REJECT", "Unreadable frames", {}

        avg_lap = float(np.mean(laps))
        avg_mot = float(np.mean(motions)) if motions else 0.0
        avg_cx = float(np.mean(cxs))
        avg_cy = float(np.mean(cys))

        if avg_lap < config.MIN_RAW_CLIP_LAPLACIAN:
            return "REJECT", f"Blurry (Lap={avg_lap:.1f})", {}
        if avg_mot < 0.80:
            return "REJECT", f"Static (Motion={avg_mot:.2f})", {}
        if avg_cy < 0.14 or avg_cy > 0.88:
            return "REJECT", f"Bad vertical framing (cy={avg_cy:.2f})", {}

        strip_jpg = _build_two_frame_strip(early_frame_bgr, mid_frame_bgr)
        vision_verdict = "taxonomy_opencv_only"
        rule = ANIMAL_TAXONOMY_RULES.get(target_animal.lower(), {})
        display_animal = rule.get("display", target_animal)

        opening_rule = (
            "6. opening_face_visible: THIS IS THE OPENING 0-3s HOOK CLIP! Set FALSE if the animal has its back turned "
            "or face hidden in the START panel. The animal's face/eyes MUST be clearly visible right from START.\n"
            if is_opening_hook
            else "6. opening_face_visible: Set TRUE if the animal is clearly framed and visible.\n"
        )

        vis = call_vision_json(
            strip_jpg,
            system_prompt=(
                "You are a ruthless Mid-Pipeline Visual QA Scanner inspecting two panels of one clip: START (left) and MID (right).\n"
                "Evaluate against 6 strict rules:\n"
                "1. exact_animal_match: MUST be the exact requested species (no wild big cats for house cat, no snakes/squirrels).\n"
                "2. animal_prominent_closeup: MUST be clearly visible medium/close-up (FALSE if tiny/distant).\n"
                "3. good_angle_and_framing: Head and body cleanly framed, not awkwardly chopped off.\n"
                "4. has_text_or_watermark: TRUE if ANY brand box, logo, or overlay text appears.\n"
                "5. contradicts_spoken_line: TRUE if the clip's action/emotion CLEARLY CONTRADICTS the spoken line "
                "(e.g. two animals lovingly licking/cuddling/sleeping when the line talks about biting, swiping, adrenaline, or predator mode; "
                "or tightly squinted/tiny slit pupils when the line specifically describes huge black dilated pupils; "
                "or dog running on beach/eating when the line describes sleeping upside down).\n"
                + opening_rule
                + "Return ONLY raw JSON."
            ),
            user_prompt=(
                f"REQUIRED ANIMAL: {display_animal}\n"
                f"OVERALL MOOD: {scene_mood or display_animal}\n"
                f"THIS BEAT VISUAL REQUIREMENT: {beat_visual or scene_mood}\n"
                f"SPOKEN LINE FOR THIS CLIP: {spoken_line}\n"
                "Return JSON:\n"
                "{\n"
                '  "exact_animal_match": true or false,\n'
                '  "animal_prominent_closeup": true or false,\n'
                '  "good_angle_and_framing": true or false,\n'
                '  "has_text_or_watermark": true or false,\n'
                '  "contradicts_spoken_line": true or false,\n'
                '  "opening_face_visible": true or false,\n'
                '  "detected_subject": "3-5 words",\n'
                '  "reason": "short reason"\n'
                "}"
            ),
        )
        stats = {
            "duration": round(dur, 2),
            "laplacian": round(avg_lap, 1),
            "motion": round(avg_mot, 2),
            "avg_cx": round(avg_cx, 2),
            "avg_cy": round(avg_cy, 2),
            "cat_face_hits": face_hits,
        }

        if vis:
            if not vis.get("exact_animal_match", False):
                return "REJECT", f"Wrong animal: '{vis.get('detected_subject')}'", {}
            if not vis.get("animal_prominent_closeup", True):
                return "REJECT", f"Too distant/small: {vis.get('reason')}", {}
            if not vis.get("good_angle_and_framing", True):
                return "REJECT", f"Bad angle/framing: {vis.get('reason')}", {}
            if vis.get("has_text_or_watermark", False):
                return "REJECT", f"Text/watermark found: {vis.get('reason')}", {}
            if vis.get("contradicts_spoken_line", False):
                return "REJECT", f"Contradicts line: {vis.get('reason')}", {}
            if is_opening_hook and not vis.get("opening_face_visible", True):
                return "REJECT", f"Opening clip back-turned/face hidden: {vis.get('reason')}", {}

            vision_verdict = f"LLM_2FRAME({vis.get('detected_subject', target_animal)})"
            stats["vision_verdict"] = vision_verdict
            return "STRICT_OK", vision_verdict, stats

        # فحص احتياطي بـ Open-Source CLIP على إطار الوسط إذا لم يجب Vision LLM
        rgb_mid = cv2.cvtColor(mid_frame_bgr, cv2.COLOR_BGR2RGB)
        buf_mid = io.BytesIO()
        Image.fromarray(rgb_mid).resize((420, 240), Image.Resampling.LANCZOS).save(buf_mid, format="JPEG", quality=76)
        clip_ok, clip_msg = _verify_animal_with_hf_clip(buf_mid.getvalue(), target_animal)
        if clip_ok is False:
            return "REJECT", clip_msg, {}
        if clip_ok is True:
            vision_verdict = clip_msg
        stats["vision_verdict"] = vision_verdict
        return "STRICT_OK", vision_verdict, stats
    finally:
        cap.release()


def find_verified_beat_clips(
    beats: list,
    seen_ids: set,
    work_dir: str,
    target_animal: str = "",
    safe_fallbacks: list = None,
    scene_mood: str = "",
) -> list:
    clip_dir = os.path.join(work_dir, "beat_clips")
    os.makedirs(clip_dir, exist_ok=True)
    used_this_ep = set(seen_ids)
    verified_clips = []
    fallbacks = list(safe_fallbacks or ([target_animal] if target_animal else ["cat"]))

    for b_idx, beat in enumerate(beats):
        q_primary = str(beat.get("pixabay_query") or fallbacks[0]).strip()
        q_fb = str(beat.get("fallback_query") or fallbacks[b_idx % len(fallbacks)]).strip()
        spoken = str(beat.get("spoken_line") or "").strip()
        beat_vis = str(beat.get("beat_visual") or "").strip()
        is_hook = (b_idx == 0)

        # في اللقطة الأولى نعطي أولوية قصوى لوسوم الوجه والعيون القريبة لإيقاف التمرير
        hook_boost = [f"{target_animal} face", f"{target_animal} eyes"] if (is_hook and target_animal in ("cat", "dog")) else []
        query_chain = []
        for q in (hook_boost + [q_primary, q_fb] + fallbacks):
            if q and q not in query_chain:
                query_chain.append(q)

        candidates = []
        seen_local = set()
        for q in query_chain[:5]:
            for item in search_pixabay_videos(
                q,
                per_page=36,
                target_animal=target_animal,
                scene_mood=scene_mood,
                spoken_line=spoken,
            ):
                if item["pixabay_id"] in used_this_ep or item["pixabay_id"] in seen_local:
                    continue
                seen_local.add(item["pixabay_id"])
                candidates.append(item)
            if len(candidates) >= 16:
                break

        if len(candidates) < 4:
            for q in fallbacks[:3]:
                for item in search_pixabay_videos(
                    q,
                    per_page=36,
                    target_animal=target_animal,
                    scene_mood="",
                    spoken_line=spoken,
                ):
                    if item["pixabay_id"] in used_this_ep or item["pixabay_id"] in seen_local:
                        continue
                    seen_local.add(item["pixabay_id"])
                    candidates.append(item)

        chosen_meta = None
        for cand in candidates[:14]:
            local_mp4 = os.path.join(clip_dir, f"b{b_idx}_{cand['raw_id']}.mp4")
            if not download_pixabay_video(cand["download_url"], local_mp4):
                continue

            status, scan_msg, stats_scan = mid_pipeline_clip_scanner(
                local_mp4,
                target_animal,
                spoken,
                scene_mood=scene_mood,
                beat_visual=beat_vis,
                is_opening_hook=is_hook,
            )
            if status == "REJECT":
                print(f"[Mid-Scanner / Beat {b_idx+1}] REJECTED {cand['pixabay_id']}: {scan_msg}")
                try:
                    os.remove(local_mp4)
                except OSError:
                    pass
                continue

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
        used_this_ep.add(chosen_meta["pixabay_id"])
        verified_clips.append(chosen_meta)

    return verified_clips


# ==============================================================================
# 3. محرك الصوت الثابت (en-US-GuyNeural) + موسيقى حقيقية مع Sidechain Ducking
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
    import edge_tts
    tmp_mp3 = out_wav + ".mp3"

    for attempt in range(2):
        try:
            async def _gen():
                comm = edge_tts.Communicate(text, voice=voice, rate="+9%", pitch="+1Hz")
                await comm.save(tmp_mp3)

            asyncio.run(_gen())
            if os.path.exists(tmp_mp3) and os.path.getsize(tmp_mp3) >= 1200:
                res = _run_ffmpeg(
                    ["ffmpeg", "-y", "-i", tmp_mp3, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav],
                    timeout=30,
                )
                if os.path.exists(tmp_mp3):
                    os.remove(tmp_mp3)
                if res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 4000:
                    return True
        except Exception as e:
            print(f"[TTS] Edge-TTS attempt {attempt+1} note ({voice}): {str(e)[:100]}")
        if attempt == 0:
            time.sleep(0.8)
    if os.path.exists(tmp_mp3):
        try:
            os.remove(tmp_mp3)
        except OSError:
            pass
    return False


def _tts_kokoro(text: str, voice: str, out_wav: str, speed: float = 1.06) -> bool:
    kokoro = _get_kokoro()
    if kokoro is None:
        return False
    try:
        samples, sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        if samples is None or len(samples) < int(sr * 0.25):
            return False
        _write_float_wav(samples, sr, out_wav)
        tmp44 = out_wav + ".44k.wav"
        res = _run_ffmpeg(["ffmpeg", "-y", "-i", out_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", tmp44], timeout=25)
        if res.returncode == 0 and os.path.exists(tmp44):
            os.replace(tmp44, out_wav)
        return os.path.exists(out_wav) and os.path.getsize(out_wav) > 4000
    except Exception as e:
        print(f"[TTS] Kokoro error ({voice}): {str(e)[:110]}")
        return False


def _trim_silence_snappy(in_wav: str, out_wav: str) -> float:
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-i", in_wav,
        "-af", (
            "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-46dB,"
            "areverse,silenceremove=start_periods=1:start_duration=0.04:start_threshold=-48dB,areverse,"
            "apad=pad_dur=0.04"
        ),
        "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=30)

    if res.returncode != 0 or not os.path.exists(out_wav) or os.path.getsize(out_wav) < 12_000:
        _run_ffmpeg(["ffmpeg", "-y", "-i", in_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav], timeout=20)

    with wave.open(out_wav, "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _make_soft_whoosh_array(sr: int = 44100) -> np.ndarray:
    n = int(sr * 0.16)
    t = np.linspace(0.0, 0.16, n, dtype=np.float32)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    smooth = np.convolve(noise, np.ones(28, dtype=np.float32) / 28.0, mode="same")
    env = np.maximum(0.0, np.sin(np.pi * t / 0.16)) ** 1.8
    return smooth * env * 0.08


def _fetch_real_bgm_wav(duration_sec: float, out_wav: str) -> tuple:
    os.makedirs(config.BGM_CACHE_DIR, exist_ok=True)
    tracks = list(config.BGM_TRACKS)
    random.shuffle(tracks)

    for tr in tracks:
        cached_mp3 = os.path.join(config.BGM_CACHE_DIR, f"{tr['id']}.mp3")
        if not (os.path.exists(cached_mp3) and os.path.getsize(cached_mp3) > 80_000):
            try:
                resp = requests.get(
                    tr["url"],
                    headers={"User-Agent": config.HTTP_USER_AGENT},
                    timeout=25,
                )
                if resp.status_code == 200 and len(resp.content) > 80_000:
                    with open(cached_mp3, "wb") as f:
                        f.write(resp.content)
                else:
                    continue
            except Exception as e:
                print(f"[BGM] Download note ({tr['id']}): {str(e)[:90]}")
                continue

        fade_out_st = max(0.5, duration_sec - 0.9)
        res = _run_ffmpeg([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", cached_mp3,
            "-t", f"{duration_sec:.3f}",
            "-af", (
                f"highpass=f=90,lowpass=f=5500,"
                f"afade=t=in:st=0:d=0.4,afade=t=out:st={fade_out_st:.2f}:d=0.8,"
                "volume=-19dB"
            ),
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
            out_wav,
        ], timeout=40)
        if res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 50_000:
            print(f"[BGM] Loaded real royalty-free track: {tr['id']} (CC BY 4.0)")
            return True, tr["credit"]

    sr = 44100
    n = max(sr, int(round(duration_sec * sr)))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)
    chords = [
        (130.81, 164.81, 196.00, 246.94),
        (110.00, 164.81, 196.00, 261.63),
        (174.61, 220.00, 261.63, 329.63),
        (146.83, 196.00, 246.94, 293.66),
    ]
    pad = np.zeros(n, dtype=np.float32)
    bar_samples = int(4.0 * sr)
    for bi in range((n // bar_samples) + 1):
        s = bi * bar_samples
        e = min(n, s + bar_samples)
        if e <= s:
            break
        lt = t[s:e] - t[s]
        env = np.minimum(1.0, lt / 0.5) * np.minimum(1.0, (lt[-1] - lt + 0.01) / 0.5)
        sig = np.zeros(e - s, dtype=np.float32)
        for freq in chords[bi % len(chords)]:
            sig += np.sin(2.0 * np.pi * freq * lt)
        pad[s:e] += (sig / 4.0) * env

    raw_pad = out_wav + ".raw.wav"
    _write_float_wav(pad * 0.35, sr, raw_pad)
    res = _run_ffmpeg([
        "ffmpeg", "-y", "-i", raw_pad,
        "-af", "lowpass=f=600,aecho=0.8:0.7:60:0.25,volume=-23dB",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=35)
    if os.path.exists(raw_pad):
        os.remove(raw_pad)
    return (res.returncode == 0 and os.path.exists(out_wav)), ""


def build_beat_synced_audio(beats: list, mode: str, work_dir: str) -> tuple:
    sr = 44100
    edge_voices = [config.PRIMARY_EDGE_VOICE] + list(config.BACKUP_EDGE_VOICES)
    kokoro_voices = [config.PRIMARY_KOKORO_VOICE] + list(config.BACKUP_KOKORO_VOICES)

    locked_engine_name = None
    locked_voice_name = None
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

        if locked_engine_name is None:
            for ev in edge_voices:
                if _tts_edge(line_text, ev, raw_wav):
                    locked_engine_name, locked_voice_name = "edge_tts", ev
                    break
            if locked_engine_name is None:
                for kv in kokoro_voices:
                    if _tts_kokoro(line_text, kv, raw_wav, speed=1.06):
                        locked_engine_name, locked_voice_name = "kokoro", kv
                        break
            if locked_engine_name is None:
                raise RuntimeError("All voice engines failed.")
            print(f"[TTS] Locked channel brand voice: {locked_engine_name} ({locked_voice_name})")
        else:
            ok_tts = (
                _tts_edge(line_text, locked_voice_name, raw_wav)
                if locked_engine_name == "edge_tts"
                else _tts_kokoro(line_text, locked_voice_name, raw_wav, speed=1.06)
            )
            if not ok_tts:
                ok_fb = (
                    _tts_kokoro(line_text, kokoro_voices[0], raw_wav, speed=1.06)
                    if locked_engine_name == "edge_tts"
                    else _tts_edge(line_text, edge_voices[0], raw_wav)
                )
                if not ok_fb:
                    raise RuntimeError(f"TTS failed on beat #{idx+1}")

        _trim_silence_snappy(raw_wav, clean_wav)
        beat_wavs.append(clean_wav)

    gap_samples = int(sr * 0.045)
    end_pad_samples = int(sr * 0.35)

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

    audio_whisper = os.path.join(work_dir, "audio_whisper_16k.wav")
    _run_ffmpeg([
        "ffmpeg", "-y", "-i", voice_clean_wav,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        audio_whisper,
    ], timeout=40)

    voice_with_sfx = voice_only.copy()
    whoosh = _make_soft_whoosh_array(sr)
    for idx, bt in enumerate(beat_timings):
        if idx > 0:
            pos = max(0, int(bt["start"] * sr) - int(sr * 0.06))
            end_pos = min(len(voice_with_sfx), pos + len(whoosh))
            voice_with_sfx[pos:end_pos] += whoosh[:end_pos - pos]
    voice_sfx_wav = os.path.join(work_dir, "voice_sfx.wav")
    _write_float_wav(np.clip(voice_with_sfx, -0.98, 0.98), sr, voice_sfx_wav)

    voice_studio_wav = os.path.join(work_dir, "voice_studio.wav")
    res_v = _run_ffmpeg([
        "ffmpeg", "-y", "-i", voice_sfx_wav,
        "-af", (
            "highpass=f=80,"
            "equalizer=f=200:t=q:w=1.2:g=2.2,"
            "equalizer=f=3400:t=q:w=1.5:g=2.6,"
            "acompressor=threshold=-16dB:ratio=2.3:attack=10:release=130,"
            f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=8"
        ),
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        voice_studio_wav,
    ], timeout=60)
    if res_v.returncode != 0:
        raise RuntimeError(f"Voice studio mastering failed: {res_v.stderr[-300:]}")

    audio_master = os.path.join(work_dir, "audio_master.wav")
    bgm_wav = os.path.join(work_dir, "bgm_ready.wav")
    bgm_ok, bgm_credit = _fetch_real_bgm_wav(cursor_sec, bgm_wav)

    if bgm_ok:
        res_mix = _run_ffmpeg([
            "ffmpeg", "-y",
            "-i", voice_studio_wav,
            "-i", bgm_wav,
            "-filter_complex", (
                "[0:a]asplit=2[v_main][v_sc];"
                "[1:a][v_sc]sidechaincompress=threshold=0.04:ratio=4.5:attack=15:release=220[bgm_ducked];"
                "[v_main][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
            ),
            "-map", "[aout]",
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
            audio_master,
        ], timeout=60)
        if res_mix.returncode != 0:
            res_mix2 = _run_ffmpeg([
                "ffmpeg", "-y", "-i", voice_studio_wav, "-i", bgm_wav,
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]",
                "-map", "[aout]", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                audio_master,
            ], timeout=60)
            if res_mix2.returncode != 0:
                os.replace(voice_studio_wav, audio_master)
                bgm_credit = ""
    else:
        os.replace(voice_studio_wav, audio_master)
        bgm_credit = ""

    return audio_master, audio_whisper, beat_timings, round(cursor_sec, 3), f"{locked_engine_name}:{locked_voice_name}", bgm_credit


# ==============================================================================
# 4. الترجمة المتزامنة + مزامنة لحظة القطع مباشرة مع توقيت Whisper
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

    monotonic = []
    last_s = -1.0
    src_list = aligned if len(aligned) >= int(len(script_tokens) * 0.7) else whisper_words
    for txt, ws, we in src_list:
        s_t = max(0.0, float(ws)) if last_s < 0 else max(last_s + 0.03, float(ws))
        e_t = max(s_t + 0.05, float(we))
        monotonic.append((txt, s_t, e_t))
        last_s = s_t
    return monotonic


def sync_beat_timings_to_whisper(beats: list, beat_timings: list, words: list, total_dur: float) -> list:
    beat_word_counts = [
        len([_clean_ass_word(w) for w in str(b.get("spoken_line") or "").split() if _clean_ass_word(w)])
        for b in beats
    ]
    if not words or sum(beat_word_counts) != len(words):
        return beat_timings

    starts = [0.0]
    offset = beat_word_counts[0]
    for i in range(1, len(beats)):
        if offset >= len(words):
            return beat_timings
        whisper_start = max(0.0, float(words[offset][1]) - 0.04)
        audio_start = float(beat_timings[i]["start"])
        snapped = max(audio_start - 0.50, min(audio_start + 0.50, whisper_start))
        snapped = max(starts[-1] + 1.4, min(total_dur - 1.4 * (len(beats) - i), snapped))
        starts.append(round(snapped, 3))
        offset += beat_word_counts[i]

    synced = []
    for i in range(len(beats)):
        st = starts[i]
        en = starts[i + 1] if i + 1 < len(beats) else round(total_dur, 3)
        synced.append({
            "index": i,
            "start": st,
            "end": en,
            "duration": round(max(1.2, en - st), 3),
            "is_punchline": beat_timings[i]["is_punchline"],
        })
    print(f"[Sync] Snapped {len(synced)} visual cuts to exact Whisper word boundaries.")
    return synced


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
        "Style: Kinetic,DejaVu Sans,70,&H00FFFFFF,&H0000D7FF,&H00000000,&H90000000,"
        "-1,0,0,0,100,100,0,0,1,7,3,2,90,145,455,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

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
            end_t = chunk[active_i + 1][1] if active_i + 1 < len(chunk) else (w_end + 0.05)
            if end_t <= w_start + 0.04:
                end_t = w_start + 0.05

            styled_parts = []
            for j, (txt, _, _) in enumerate(chunk):
                up = txt.upper()
                if j == active_i:
                    styled_parts.append(r"{\c&H0000D7FF&\fscx110\fscy110}" + up + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                else:
                    styled_parts.append(up)
            events.append({"start": w_start, "end": end_t, "text": " ".join(styled_parts)})

    for i in range(len(events) - 1):
        next_start = events[i + 1]["start"]
        if events[i]["end"] >= next_start:
            events[i]["end"] = next_start - 0.01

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
# 5. المونتاج العمودي الذكي بحركة كاميرا متناوبة (Zoom-In / Zoom-Out) وتتبّع 2D
# ==============================================================================
def _render_single_tracked_segment(
    src_mp4: str,
    out_mp4: str,
    target_dur: float,
    target_animal: str = "",
    src_start_frac: float = 0.0,
    src_end_frac: float = 1.0,
    zoom_start: float = 1.0,
    zoom_end: float = 1.05,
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

        smooth_cxs, smooth_cys = list(raw_cxs), list(raw_cys)
        alpha = 0.07
        for i in range(1, n_out):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i - 1]
            smooth_cys[i] = alpha * smooth_cys[i] + (1.0 - alpha) * smooth_cys[i - 1]
        for i in range(n_out - 2, -1, -1):
            smooth_cxs[i] = alpha * smooth_cxs[i] + (1.0 - alpha) * smooth_cxs[i + 1]
            smooth_cys[i] = alpha * smooth_cys[i] + (1.0 - alpha) * smooth_cys[i + 1]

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


def render_smart_vertical_video(episode: dict, beat_timings: list, total_dur: float, work_dir: str) -> tuple:
    beat_clips = episode["beat_clips"]
    target_animal = str(episode.get("animal") or "")
    seg_paths, stats_list = [], []

    for idx, bt in enumerate(beat_timings):
        if idx == 0:
            z0, z1 = 1.00, 1.07
        elif idx % 2 == 1:
            z0, z1 = 1.06, 1.00
        else:
            z0, z1 = 1.00, 1.05

        print(f"[VideoTrack] Segment {idx+1}/{len(beat_timings)} ({bt['duration']:.2f}s, zoom={z0}->{z1})...", flush=True)
        clip_mp4 = beat_clips[idx]["local_path"]
        seg_out = os.path.join(work_dir, f"seg_{idx}.mp4")
        st = _render_single_tracked_segment(
            src_mp4=clip_mp4,
            out_mp4=seg_out,
            target_dur=bt["duration"],
            target_animal=target_animal,
            src_start_frac=0.04,
            src_end_frac=0.96,
            zoom_start=z0,
            zoom_end=z1,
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
# 6. تصميم الهوك البصري الحديث (أول 3.2 ثوانٍ فقط بلا صندوق أسود)
# ==============================================================================
def _wrap_text(text: str, font: ImageFont.FreeTypeFont, max_w: int, draw: ImageDraw.ImageDraw, stroke_w: int = 0) -> list:
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bbox = draw.textbbox((0, 0), test, font=font, stroke_width=stroke_w)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines[:2]


def render_bottom_gradient_png(out_png: str):
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    grad_h = 600
    arr = np.zeros((grad_h, W, 4), dtype=np.uint8)
    arr[:, :, 3] = ((np.linspace(0.0, 1.0, grad_h) ** 1.8) * 160.0)[:, None].astype(np.uint8)
    im.alpha_composite(Image.fromarray(arr, mode="RGBA"), dest=(0, H - grad_h))
    im.save(out_png, format="PNG")


def render_viral_hook_png(out_png: str, hook_banner: str, hook_style: str = "curiosity"):
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)

    top_h = 460
    top_arr = np.zeros((top_h, W, 4), dtype=np.uint8)
    top_arr[:, :, 3] = ((np.linspace(1.0, 0.0, top_h) ** 1.5) * 135.0)[:, None].astype(np.uint8)
    im.alpha_composite(Image.fromarray(top_arr, mode="RGBA"), dest=(0, 0))

    is_warning = (str(hook_style or "").lower() == "warning")
    pill_txt = "STOP & WATCH" if is_warning else "WAIT FOR IT"
    pill_bg = (225, 38, 45, 240) if is_warning else (255, 210, 0, 240)
    pill_fg = (255, 255, 255, 255) if is_warning else (16, 16, 20, 255)

    p_font = _load_bold_font(28)
    pbb = draw.textbbox((0, 0), pill_txt, font=p_font)
    pw, ph = pbb[2] - pbb[0], pbb[3] - pbb[1]
    px1 = (W - (pw + 44)) // 2
    py1 = 152
    draw.rounded_rectangle([px1, py1, px1 + pw + 44, py1 + ph + 18], radius=20, fill=pill_bg)
    draw.text((px1 + 22, py1 + 7), pill_txt, fill=pill_fg, font=p_font)

    banner_txt = str(hook_banner or "WHY DO PETS DO THIS?!").strip().upper()
    font = _load_bold_font(60)
    stroke_w = 8
    lines = _wrap_text(banner_txt, font, max_w=W - 110, draw=draw, stroke_w=stroke_w)

    cur_y = py1 + ph + 34
    accent_color = (255, 216, 0, 255)
    for idx, ln in enumerate(lines):
        bb = draw.textbbox((0, 0), ln, font=font, stroke_width=stroke_w)
        lw = bb[2] - bb[0]
        lh = bb[3] - bb[1]
        tx = (W - lw) // 2
        fill_col = (255, 255, 255, 255) if (idx == 0 and len(lines) > 1) else accent_color
        draw.text((tx + 4, cur_y + 6), ln, fill=(0, 0, 0, 170), font=font, stroke_width=stroke_w, stroke_fill=(0, 0, 0, 170))
        draw.text((tx, cur_y), ln, fill=fill_col, font=font, stroke_width=stroke_w, stroke_fill=(0, 0, 0, 255))
        cur_y += lh + 14

    im.save(out_png, format="PNG")


# ==============================================================================
# 7. الفحص البصري النهائي لشبكة 6 لقطات
# ==============================================================================
def verify_final_contact_sheet(grid_bytes: bytes, episode: dict) -> tuple:
    target_animal = str(episode.get("animal") or "pet")
    rule = ANIMAL_TAXONOMY_RULES.get(target_animal.lower(), {})
    display_animal = rule.get("display", target_animal)

    vis = call_vision_json(
        grid_bytes,
        system_prompt=(
            "You are the Final Quality Gate Auditor for a viral US YouTube Shorts animal channel.\n"
            "Inspect this 3x2 contact sheet (6 chronological frames of the FINAL rendered vertical video).\n"
            "Note: The big hook title intentionally appears ONLY in Frame 1 (first 3 seconds) and fades out cleanly for Frames 2-6.\n"
            "REJECT immediately if ANY frame shows the wrong animal species, tiny distant specks, cut-off heads, overlapping captions, or brand text/watermarks.\n"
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
