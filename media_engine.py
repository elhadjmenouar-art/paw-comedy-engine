import asyncio
import base64
import inspect
import io
import os
import random
import re
import time
import requests
import edge_tts
from PIL import Image, ImageFilter, ImageStat
from faster_whisper import WhisperModel
from huggingface_hub import InferenceClient
from gradio_client import Client
import config

_WHISPER_MODEL = None
_HF_ROUTER_EXHAUSTED = False
_HF_SPACE_EXHAUSTED = False
_SPACE_CLIENTS = {}
_HORDE_MODELS_CACHE = None
_AI_HORDE_FORCE_FREE_RES = False

# نماذج Hugging Face المفتوحة
HF_IMAGE_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "Qwen/Qwen-Image",
]

# إعدادات AI Horde المجاني المفتوح المصدر (بدون مفتاح أو تسجيل)
AI_HORDE_API = "https://aihorde.net/api/v2"
AI_HORDE_HEADERS = {
    "apikey": "0000000000",
    "Client-Agent": "paw-comedy-engine:1.0:github",
    "Content-Type": "application/json",
}

HORDE_PREFERRED_KEYWORDS = (
    "realistic vision",
    "epicrealism",
    "absolutereality",
    "deliberate",
    "cyberrealistic",
    "dreamshaper",
    "icbinp",
    "majicmix",
    "photon",
    "juggernaut",
    "analog",
)

HORDE_EXCLUDED_KEYWORDS = (
    "xl",
    "sdxl",
    "flux",
    "pony",
    "illustrious",
    "anime",
    "hentai",
    "nsfw",
    "furry",
    "inpaint",
    "controlnet",
    "pix2pix",
    "depth",
    "canny",
    "upscal",
    "video",
    "3d",
    "cartoon",
)

NEGATIVE_PROMPT = (
    "nsfw, nude, naked, sexual, explicit, adult, violence, gore, blood, "
    "text, watermark, logo, signature, blurry, low quality, deformed, "
    "extra limbs, mutated, ugly, bad anatomy, cropped head"
)


def get_whisper():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print("[Whisper] Loading base.en model on CPU...")
        _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def _save_pil_image(img: Image.Image, output_path: str, upscale: bool = False) -> bool:
    """يتحقق أن الصورة سليمة وليست سوداء أو فارغة ويحفظها كـ RGB JPEG حاد ومناسب للـ Shorts."""
    try:
        if img.width < 256 or img.height < 256:
            return False

        rgb = img.convert("RGB")

        # رفض الصور السوداء أو الفارغة بالكامل (التي قد تنتج عن فلاتر أو أخطاء خادم)
        stat = ImageStat.Stat(rgb)
        if max(stat.stddev) < 8.0:
            print("[Image] Rejected blank/solid image frame.")
            return False

        # تحسين دقة وحدّة الصور القادمة بدقة متوسطة قبل إرسالها إلى FFmpeg
        if upscale and (rgb.width < config.VIDEO_WIDTH or rgb.height < config.VIDEO_HEIGHT):
            scale = max(config.VIDEO_WIDTH / rgb.width, config.VIDEO_HEIGHT / rgb.height)
            new_w = max(config.VIDEO_WIDTH, int(round(rgb.width * scale)))
            new_h = max(config.VIDEO_HEIGHT, int(round(rgb.height * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=3))

        rgb.save(output_path, format="JPEG", quality=93)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 10_000
    except Exception as e:
        print(f"[Image] Failed to process/save image: {e}")
        return False


def _save_valid_jpeg(raw_bytes: bytes, output_path: str, upscale: bool = False) -> bool:
    if not raw_bytes or len(raw_bytes) < 5_000:
        return False
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _save_pil_image(img, output_path, upscale=upscale)
    except Exception:
        return False


def _generate_via_hf_router(clean_prompt: str, output_path: str) -> bool:
    """الطبقة 1: مكتبة huggingface_hub الرسمية (تتوقف تلقائياً إذا نفد الرصيد)."""
    global _HF_ROUTER_EXHAUSTED
    if not config.HF_TOKEN or _HF_ROUTER_EXHAUSTED:
        return False

    client = InferenceClient(provider="auto", api_key=config.HF_TOKEN)

    for model_id in HF_IMAGE_MODELS:
        try:
            print(f"[Image] HF Router (auto) -> {model_id}...")
            try:
                result = client.text_to_image(
                    prompt=clean_prompt,
                    model=model_id,
                    width=768,
                    height=1344,
                )
            except Exception as dim_err:
                err_low = str(dim_err).lower()
                if any(k in err_low for k in ("402", "payment", "credit", "quota", "depleted")):
                    raise
                result = client.text_to_image(prompt=clean_prompt, model=model_id)

            if isinstance(result, Image.Image) and _save_pil_image(result, output_path):
                return True
            if isinstance(result, (bytes, bytearray)) and _save_valid_jpeg(result, output_path):
                return True

        except Exception as e:
            err_msg = str(e)
            print(f"[Image] HF Router ({model_id}) failed: {err_msg[:180]}")
            if any(k in err_msg.lower() for k in ("402", "payment", "credit", "depleted", "quota")):
                print("[Image] HF Router quota reached; disabling for this run.")
                _HF_ROUTER_EXHAUSTED = True
                return False
            time.sleep(1)

    return False


def _get_space_client(space_id: str):
    if space_id in _SPACE_CLIENTS:
        return _SPACE_CLIENTS[space_id]

    kwargs = {}
    if config.HF_TOKEN:
        params = inspect.signature(Client.__init__).parameters
        if "token" in params:
            kwargs["token"] = config.HF_TOKEN
        elif "hf_token" in params:
            kwargs["hf_token"] = config.HF_TOKEN

    client = Client(space_id, **kwargs)
    _SPACE_CLIENTS[space_id] = client
    return client


def _generate_via_hf_space(clean_prompt: str, output_path: str) -> bool:
    """الطبقة 2: مساحة FLUX.1-schnell المجانية (تُعطّل تلقائياً فور نفاد حصة ZeroGPU)."""
    global _HF_SPACE_EXHAUSTED
    if not config.HF_TOKEN or _HF_SPACE_EXHAUSTED:
        return False

    space_id = "black-forest-labs/FLUX.1-schnell"
    try:
        print(f"[Image] HF Space ZeroGPU ({space_id})...")
        client = _get_space_client(space_id)
        seed = random.randint(1, 999999)

        res = client.predict(
            prompt=clean_prompt,
            seed=seed,
            randomize_seed=True,
            width=768,
            height=1344,
            num_inference_steps=4,
            api_name="/infer",
        )

        if isinstance(res, (tuple, list)) and res:
            res = res[0]
        if isinstance(res, dict):
            res = res.get("path") or res.get("url")

        if isinstance(res, str):
            if os.path.exists(res):
                with Image.open(res) as img:
                    if _save_pil_image(img, output_path):
                        return True
            elif res.startswith("http"):
                resp = requests.get(res, timeout=45)
                if resp.status_code == 200 and _save_valid_jpeg(resp.content, output_path):
                    return True
    except Exception as e:
        err_msg = str(e)
        print(f"[Image] HF Space failed: {err_msg[:180]}")
        _SPACE_CLIENTS.pop(space_id, None)
        if any(k in err_msg.lower() for k in ("zerogpu", "quota", "exceeded", "limit")):
            print("[Image] ZeroGPU daily limit reached; switching directly to AI Horde for remaining scenes.")
            _HF_SPACE_EXHAUSTED = True

    return False


def _get_horde_models() -> list:
    """يجلب النماذج الواقعية المتصلة حالياً على شبكة AI Horde لتفادي الانتظار الطويل أو الفشل."""
    global _HORDE_MODELS_CACHE
    if _HORDE_MODELS_CACHE is not None:
        return _HORDE_MODELS_CACHE

    preferred = []
    general = []
    try:
        resp = requests.get(
            f"{AI_HORDE_API}/status/models",
            params={"type": "image"},
            headers={"Client-Agent": AI_HORDE_HEADERS["Client-Agent"]},
            timeout=20,
        )
        if resp.status_code == 200:
            for item in resp.json():
                name = item.get("name", "")
                workers = int(item.get("count", 0))
                if not name or workers <= 0:
                    continue
                low = name.lower()
                if any(bad in low for bad in HORDE_EXCLUDED_KEYWORDS):
                    continue
                if any(good in low for good in HORDE_PREFERRED_KEYWORDS):
                    preferred.append((workers, name))
                else:
                    general.append((workers, name))
    except Exception as e:
        print(f"[AI Horde] Could not list live models: {e}")

    preferred.sort(key=lambda x: x[0], reverse=True)
    general.sort(key=lambda x: x[0], reverse=True)

    selected = [name for _, name in preferred[:4]] + [name for _, name in general[:2]]
    selected.append(None)  # خيار تلقائي يترك للشبكة اختيار أي عامل متاح
    _HORDE_MODELS_CACHE = selected
    return _HORDE_MODELS_CACHE


def _cancel_horde_job(job_id: str):
    """يلغي أي طلب معلق على AI Horde حتى لا يؤثر على الطلبات التالية."""
    try:
        requests.delete(
            f"{AI_HORDE_API}/generate/status/{job_id}",
            headers=AI_HORDE_HEADERS,
            timeout=10,
        )
    except Exception:
        pass


def _generate_via_ai_horde(clean_prompt: str, output_path: str) -> bool:
    """الطبقة 3: AI Horde المجاني المفتوح المصدر بدون مفاتيح أو قيود يومية."""
    global _AI_HORDE_FORCE_FREE_RES

    candidate_models = _get_horde_models()
    full_prompt = f"{clean_prompt} ### {NEGATIVE_PROMPT}"

    for model_name in candidate_models[:4]:
        res_attempts = [(384, 576)] if _AI_HORDE_FORCE_FREE_RES else [(512, 768), (384, 576)]

        for width, height in res_attempts:
            label = model_name if model_name else "auto"
            print(f"[Image] AI Horde ({label} | {width}x{height})...")

            payload = {
                "prompt": full_prompt,
                "params": {
                    "sampler_name": "k_euler_a",
                    "cfg_scale": 7.0,
                    "width": width,
                    "height": height,
                    "steps": 20,
                    "n": 1,
                },
                "nsfw": False,
                "censor_nsfw": True,
                "trusted_workers": False,
                "slow_workers": True,
                "r2": True,
                "shared": False,
            }
            if model_name:
                payload["models"] = [model_name]

            try:
                submit = requests.post(
                    f"{AI_HORDE_API}/generate/async",
                    headers=AI_HORDE_HEADERS,
                    json=payload,
                    timeout=30,
                )
            except Exception as e:
                print(f"[AI Horde] Submit error: {e}")
                time.sleep(3)
                continue

            if submit.status_code == 429:
                print("[AI Horde] Rate limited (429); waiting 8s...")
                time.sleep(8)
                continue

            if submit.status_code in (400, 403):
                err_txt = submit.text[:180]
                print(f"[AI Horde] Rejected {width}x{height} ({submit.status_code}): {err_txt}")
                if width > 384 or height > 576:
                    _AI_HORDE_FORCE_FREE_RES = True
                    continue
                break

            if submit.status_code not in (200, 202):
                print(f"[AI Horde] Unexpected status {submit.status_code}: {submit.text[:160]}")
                time.sleep(2)
                break

            job_id = submit.json().get("id")
            if not job_id:
                break

            # متابعة حالة التوليد حتى الاكتمال مع حماية من التجمّد
            start_t = time.time()
            max_wait_sec = 180
            completed = False

            while time.time() - start_t < max_wait_sec:
                time.sleep(5)
                try:
                    chk = requests.get(
                        f"{AI_HORDE_API}/generate/check/{job_id}",
                        headers={"Client-Agent": AI_HORDE_HEADERS["Client-Agent"]},
                        timeout=20,
                    )
                    if chk.status_code != 200:
                        continue
                    data = chk.json()
                except Exception:
                    continue

                if data.get("faulted") or not data.get("is_possible", True):
                    print(f"[AI Horde] Job {job_id} impossible/faulted on '{label}'; trying next model.")
                    _cancel_horde_job(job_id)
                    break

                if data.get("done"):
                    completed = True
                    break

                wait_est = int(data.get("wait_time", 0))
                if wait_est > 260 and (time.time() - start_t) > 20:
                    print(f"[AI Horde] Queue too long ({wait_est}s) on '{label}'; switching model.")
                    _cancel_horde_job(job_id)
                    break

            if not completed:
                _cancel_horde_job(job_id)
                break

            # جلب الصورة النهائية
            try:
                st = requests.get(
                    f"{AI_HORDE_API}/generate/status/{job_id}",
                    headers={"Client-Agent": AI_HORDE_HEADERS["Client-Agent"]},
                    timeout=30,
                )
                if st.status_code != 200:
                    break

                gens = st.json().get("generations", [])
                if not gens:
                    break

                gen = gens[0]
                if gen.get("censored"):
                    print("[AI Horde] Image was flagged/censored; retrying with next model.")
                    break

                img_field = gen.get("img", "")
                if not img_field:
                    break

                if img_field.startswith("http"):
                    img_resp = requests.get(img_field, timeout=45)
                    if img_resp.status_code == 200 and _save_valid_jpeg(img_resp.content, output_path, upscale=True):
                        return True
                else:
                    raw_bytes = base64.b64decode(img_field)
                    if _save_valid_jpeg(raw_bytes, output_path, upscale=True):
                        return True
            except Exception as e:
                print(f"[AI Horde] Failed to download/decode image: {e}")

            break

    return False


def generate_image(prompt: str, output_path: str) -> str:
    """توليد صورة واقعية عائلية بدقة 9:16 عبر 3 طبقات مجانية متدرجة."""
    clean_prompt = (
        f"{prompt}, family friendly, wholesome, photorealistic, 8k, sharp focus, "
        f"expressive eyes, cinematic lighting, vertical 9:16 portrait, no text, no watermark"
    )

    if _generate_via_hf_router(clean_prompt, output_path):
        return output_path

    if _generate_via_hf_space(clean_prompt, output_path):
        return output_path

    if _generate_via_ai_horde(clean_prompt, output_path):
        return output_path

    raise RuntimeError(f"Failed to generate valid image for prompt: {prompt[:60]}")


def _sanitize_tts_text(text: str) -> str:
    cleaned = re.sub(r"[*_`#\[\]<>]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


async def _tts_async(text: str, output_path: str):
    communicate = edge_tts.Communicate(text, config.TTS_VOICE, rate=config.TTS_RATE)
    await communicate.save(output_path)


def generate_audio(text: str, output_path: str) -> str:
    """توليد الصوت الأمريكي عبر Edge-TTS مع إعادة المحاولة التلقائية."""
    clean_text = _sanitize_tts_text(text)
    if not clean_text:
        raise ValueError("Empty narration text for TTS.")

    for attempt in range(1, 4):
        try:
            asyncio.run(_tts_async(clean_text, output_path))
            if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
                return output_path
        except Exception as e:
            print(f"[Audio] Edge-TTS attempt {attempt} failed: {e}")
        time.sleep(2)

    raise RuntimeError("TTS audio generation failed after 3 attempts.")


def _fmt_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_dynamic_ass(audio_path: str, ass_path: str) -> str:
    """توليد ترجمة ASS متزامنة كلمة بكلمة في المنطقة الآمنة فوق أزرار Shorts."""
    model = get_whisper()
    segments, _ = model.transcribe(audio_path, word_timestamps=True)

    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                txt = w.word.strip()
                if txt:
                    start_t = float(w.start)
                    end_t = float(w.end)
                    if end_t <= start_t:
                        end_t = start_t + 0.12
                    words.append((txt, start_t, end_t))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {config.VIDEO_WIDTH}
PlayResY: {config.VIDEO_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{config.SUBTITLE_FONT},{config.SUBTITLE_FONT_SIZE},{config.SUBTITLE_NORMAL_COLOR},&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,2,60,60,480,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    chunk_size = 3

    for i in range(0, len(words), chunk_size):
        chunk = words[i:i + chunk_size]
        for active_idx, (_, w_start, w_end) in enumerate(chunk):
            styled_words = []
            for j, (w_text, _, _) in enumerate(chunk):
                clean_w = w_text.upper().replace("\\", "").replace("{", "").replace("}", "")
                if j == active_idx:
                    styled_words.append(
                        f"{{\\c{config.SUBTITLE_HIGHLIGHT_COLOR}}}{clean_w}{{\\c{config.SUBTITLE_NORMAL_COLOR}}}"
                    )
                else:
                    styled_words.append(clean_w)
            text_line = " ".join(styled_words)
            lines.append(
                f"Dialogue: 0,{_fmt_ass_time(w_start)},{_fmt_ass_time(w_end)},Default,,0,0,0,,{text_line}\n"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return ass_path
