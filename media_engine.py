import asyncio
import base64
import io
import json
import os
import re
import subprocess
import time
import requests
import edge_tts
from PIL import Image, ImageFilter, ImageStat
from faster_whisper import WhisperModel
from huggingface_hub import InferenceClient
import config

try:
    import cv2
    import numpy as np
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

_WHISPER_MODEL = None
_CF_FLUX_NO_DIMS = False
_CF_EXHAUSTED = False
_HF_ROUTER_EXHAUSTED = False
_GROQ_VISION_MODEL = None
_GROQ_VISION_DISABLED = False

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_VISION_CANDIDATES = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
]

HF_IMAGE_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "Qwen/Qwen-Image",
]

NEGATIVE_PROMPT = (
    "nsfw, nude, naked, sexual, explicit, adult, violence, gore, blood, injury, "
    "text, letters, watermark, logo, caption, speech bubble, blurry, low quality, "
    "deformed, extra heads, extra limbs, mutated face, bad anatomy, cropped head"
)


def get_whisper():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print("[Whisper] Loading base.en model on CPU...")
        _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def compute_image_sharpness(rgb_img: Image.Image) -> float:
    """يقيس حدة الصورة عبر Laplacian Variance (OpenCV) أو تباين الحواف كبديل."""
    if _HAS_CV2:
        arr = np.array(rgb_img)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = rgb_img.convert("L").filter(ImageFilter.FIND_EDGES)
    return float(ImageStat.Stat(edges).var[0])


def _validate_and_save_pil(img: Image.Image, output_path: str) -> bool:
    """يفحص الصورة محلياً (ليست سوداء، ليست فارغة، ليست باهتة) ويجهزها بقياس عمودي حاد."""
    try:
        if img.width < 256 or img.height < 256:
            print("[Image QA] Rejected: resolution too small.")
            return False

        rgb = img.convert("RGB")
        stat = ImageStat.Stat(rgb)
        mean_luma = sum(stat.mean) / 3.0
        max_std = max(stat.stddev)

        if max_std < 10.0 or mean_luma < 18.0 or mean_luma > 246.0:
            print(f"[Image QA] Rejected blank/dark/blown frame (mean={mean_luma:.1f}, std={max_std:.1f}).")
            return False

        sharpness = compute_image_sharpness(rgb)
        if sharpness < config.MIN_IMAGE_LAPLACIAN:
            print(f"[Image QA] Rejected blurry image (Laplacian={sharpness:.1f} < {config.MIN_IMAGE_LAPLACIAN}).")
            return False

        # قص مركزي ذكي إلى 9:16 ثم رفع دقة حاد بـ Lanczos لمنع أي تشويه أو مطّ
        target_ratio = config.VIDEO_WIDTH / config.VIDEO_HEIGHT
        cur_ratio = rgb.width / rgb.height

        if abs(cur_ratio - target_ratio) > 0.03:
            if cur_ratio > target_ratio:
                new_w = int(round(rgb.height * target_ratio))
                left = max(0, (rgb.width - new_w) // 2)
                rgb = rgb.crop((left, 0, left + new_w, rgb.height))
            else:
                new_h = int(round(rgb.width / target_ratio))
                top = max(0, (rgb.height - new_h) // 2)
                rgb = rgb.crop((0, top, rgb.width, top + new_h))

        if rgb.width < config.VIDEO_WIDTH or rgb.height < config.VIDEO_HEIGHT:
            rgb = rgb.resize((config.VIDEO_WIDTH, config.VIDEO_HEIGHT), Image.Resampling.LANCZOS)
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.1, percent=105, threshold=3))

        rgb.save(output_path, format="JPEG", quality=93)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 12_000
    except Exception as e:
        print(f"[Image QA] Local validation failed: {e}")
        return False


def _save_bytes_as_valid_jpeg(raw_bytes: bytes, output_path: str) -> bool:
    if not raw_bytes or len(raw_bytes) < 5_000:
        return False
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _validate_and_save_pil(img, output_path)
    except Exception:
        return False


def _resolve_groq_vision_model() -> str:
    global _GROQ_VISION_MODEL, _GROQ_VISION_DISABLED
    if _GROQ_VISION_MODEL:
        return _GROQ_VISION_MODEL
    if not config.GROQ_API_KEY:
        _GROQ_VISION_DISABLED = True
        return ""

    try:
        resp = requests.get(
            f"{GROQ_BASE_URL}/models",
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            timeout=15,
        )
        if resp.status_code == 200:
            available = [m.get("id", "") for m in resp.json().get("data", [])]
            for cand in GROQ_VISION_CANDIDATES:
                if cand in available:
                    _GROQ_VISION_MODEL = cand
                    return _GROQ_VISION_MODEL
            for mid in available:
                low = mid.lower()
                if any(k in low for k in ("llama-4", "vision", "-vl-", "scout", "maverick")) and "guard" not in low:
                    _GROQ_VISION_MODEL = mid
                    return _GROQ_VISION_MODEL
    except Exception as e:
        print(f"[Vision QA] Could not discover Groq Vision model: {e}")

    _GROQ_VISION_MODEL = GROQ_VISION_CANDIDATES[0]
    return _GROQ_VISION_MODEL


def _vision_qa_check(image_path: str) -> bool:
    """يفحص الصورة مجاناً عبر Groq Vision لرفض التشوهات، النصوص العشوائية، أو أي محتوى غير عائلي."""
    global _GROQ_VISION_DISABLED
    if not config.ENABLE_VISION_QA or _GROQ_VISION_DISABLED or not config.GROQ_API_KEY:
        return True

    model_id = _resolve_groq_vision_model()
    if not model_id:
        return True

    try:
        with Image.open(image_path) as img:
            thumb = img.convert("RGB")
            thumb.thumbnail((512, 512))
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=75)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        payload = {
            "model": model_id,
            "temperature": 0.0,
            "max_tokens": 90,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Inspect this AI-generated comedy pet image for YouTube Shorts QA. "
                                "Reply ONLY with JSON: "
                                '{"safe_family_friendly": true/false, "severe_deformity": true/false, "ugly_garbled_text": true/false, "reason": "short"}. '
                                "Mark severe_deformity=true ONLY for obvious nightmare errors (extra heads, melted faces, grotesque extra limbs)."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
        }

        resp = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=25,
        )

        if resp.status_code == 429:
            print("[Vision QA] Rate limit hit (429); disabling Vision QA for remaining shots in this run.")
            _GROQ_VISION_DISABLED = True
            return True

        if resp.status_code in (400, 404):
            print(f"[Vision QA] Vision model '{model_id}' unavailable ({resp.status_code}); falling back to local QA.")
            _GROQ_VISION_DISABLED = True
            return True

        if resp.status_code != 200:
            return True

        raw = resp.json()["choices"][0]["message"]["content"]
        s, e = raw.find("{"), raw.rfind("}")
        if s == -1 or e == -1:
            return True
        verdict = json.loads(raw[s:e + 1])

        if not verdict.get("safe_family_friendly", True):
            print(f"[Vision QA] BLOCKED (Unsafe): {verdict.get('reason', '')}")
            return False
        if verdict.get("severe_deformity", False):
            print(f"[Vision QA] REJECTED (Deformed): {verdict.get('reason', '')}")
            return False
        if verdict.get("ugly_garbled_text", False):
            print(f"[Vision QA] REJECTED (Garbled text): {verdict.get('reason', '')}")
            return False

        return True
    except Exception as e:
        print(f"[Vision QA] Soft skip due to error: {str(e)[:120]}")
        return True


def _decode_cloudflare_image_response(resp: requests.Response) -> bytes:
    """يستخرج بايتات الصورة سواء أرجعها Cloudflare كـ JSON Base64 أو كصورة ثنائية مباشرة."""
    ctype = (resp.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        data = resp.json()
        if not data.get("success", True):
            raise RuntimeError(f"Cloudflare JSON error: {str(data.get('errors'))[:180]}")
        result = data.get("result")
        if isinstance(result, dict) and result.get("image"):
            return base64.b64decode(result["image"])
        raise RuntimeError(f"Unexpected Cloudflare JSON payload: {str(data)[:160]}")
    return resp.content


def _generate_via_cloudflare(clean_prompt: str, output_path: str) -> bool:
    """الطبقة 1 (الأساسية والأسرع): Cloudflare Workers AI برصيد 10,000 وحدة مجانية يومياً."""
    global _CF_FLUX_NO_DIMS, _CF_EXHAUSTED
    if _CF_EXHAUSTED or not config.CLOUDFLARE_ACCOUNT_ID or not config.CLOUDFLARE_API_TOKEN:
        return False

    headers = {
        "Authorization": f"Bearer {config.CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json",
    }

    cf_models = [
        "@cf/black-forest-labs/flux-1-schnell",
        "@cf/bytedance/stable-diffusion-xl-lightning",
        "@cf/stabilityai/stable-diffusion-xl-base-1.0",
    ]

    for model_id in cf_models:
        url = f"https://api.cloudflare.com/client/v4/accounts/{config.CLOUDFLARE_ACCOUNT_ID}/ai/run/{model_id}"

        if "flux" in model_id:
            payloads = (
                [{"prompt": clean_prompt, "steps": 4}]
                if _CF_FLUX_NO_DIMS
                else [
                    {"prompt": clean_prompt, "steps": 4, "width": 768, "height": 1344},
                    {"prompt": clean_prompt, "steps": 4},
                ]
            )
        elif "lightning" in model_id:
            payloads = [{
                "prompt": clean_prompt,
                "negative_prompt": NEGATIVE_PROMPT,
                "width": 768,
                "height": 1344,
                "num_steps": 8,
            }]
        else:
            payloads = [{
                "prompt": clean_prompt,
                "negative_prompt": NEGATIVE_PROMPT,
                "width": 768,
                "height": 1344,
                "num_steps": 18,
            }]

        for idx, payload in enumerate(payloads):
            try:
                print(f"[Image] Cloudflare AI -> {model_id}...")
                resp = requests.post(url, headers=headers, json=payload, timeout=60)

                if resp.status_code == 429 or "limit" in resp.text.lower() and resp.status_code == 403:
                    print("[Image] Cloudflare daily free quota reached; switching to fallback.")
                    _CF_EXHAUSTED = True
                    return False

                if resp.status_code == 400 and "flux" in model_id and idx == 0 and len(payloads) > 1:
                    _CF_FLUX_NO_DIMS = True
                    continue

                if resp.status_code != 200:
                    print(f"[Image] Cloudflare ({model_id}) HTTP {resp.status_code}: {resp.text[:160]}")
                    break

                raw_bytes = _decode_cloudflare_image_response(resp)
                if _save_bytes_as_valid_jpeg(raw_bytes, output_path):
                    return True
                break
            except Exception as e:
                print(f"[Image] Cloudflare ({model_id}) failed: {str(e)[:160]}")
                time.sleep(1)
                break

    return False


def _generate_via_hf_router(clean_prompt: str, output_path: str) -> bool:
    """الطبقة 2 (الاحتياطية): Hugging Face InferenceClient الرسمي."""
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
                if any(k in str(dim_err).lower() for k in ("402", "payment", "credit", "quota", "depleted")):
                    raise
                result = client.text_to_image(prompt=clean_prompt, model=model_id)

            if isinstance(result, Image.Image) and _validate_and_save_pil(result, output_path):
                return True
            if isinstance(result, (bytes, bytearray)) and _save_bytes_as_valid_jpeg(result, output_path):
                return True
        except Exception as e:
            err_msg = str(e)
            print(f"[Image] HF Router ({model_id}) failed: {err_msg[:160]}")
            if any(k in err_msg.lower() for k in ("402", "payment", "credit", "depleted", "quota")):
                print("[Image] HF quota reached; disabling HF Router for this run.")
                _HF_ROUTER_EXHAUSTED = True
                return False
            time.sleep(1)

    return False


def generate_image(prompt: str, output_path: str, enable_vision_qa: bool = None) -> str:
    """يولّد صورة عائلية فائقة الواقعية بدقة 9:16 ويفحصها محلياً وعبر Groq Vision مع إعادة التوليد عند التشوه."""
    use_vqa = config.ENABLE_VISION_QA if enable_vision_qa is None else enable_vision_qa
    clean_prompt = (
        f"{prompt}, centered composition, family friendly, wholesome comedy, "
        f"photorealistic 8k cinema still, crisp focus, expressive eyes, rich cinematic lighting, "
        f"no text, no words, no watermark, no logos"
    )

    for attempt in range(1, 3):
        generated = (
            _generate_via_cloudflare(clean_prompt, output_path)
            or _generate_via_hf_router(clean_prompt, output_path)
        )
        if not generated:
            time.sleep(2)
            continue

        if not use_vqa or _vision_qa_check(output_path):
            return output_path

        print(f"[Image] Regenerating shot after Vision QA rejection (attempt {attempt}/2)...")
        if os.path.exists(output_path):
            os.remove(output_path)

    # محاولة أخيرة بقبول الفحص المحلي الصارم إذا فشل Vision QA مرتين
    if _generate_via_cloudflare(clean_prompt, output_path) or _generate_via_hf_router(clean_prompt, output_path):
        return output_path

    raise RuntimeError(
        "Failed to generate valid image. Verify CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN or HF_TOKEN."
    )


def get_audio_duration(audio_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def _sanitize_tts_text(text: str) -> str:
    cleaned = re.sub(r"[*_`#\[\]<>]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


async def _tts_async(text: str, output_path: str, voice_id: str):
    communicate = edge_tts.Communicate(text, voice_id, rate=config.TTS_RATE)
    await communicate.save(output_path)


def _trim_silence(raw_mp3: str, trimmed_wav: str) -> str:
    """يحذف الصمت الزائد من بداية ونهاية الجملة لتسريع الإيقاع الأمريكي دون قصّ الحرف الأخير."""
    cmd = [
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", (
            "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB,"
            "areverse,"
            "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB,"
            "areverse,"
            "apad=pad_dur=0.14"
        ),
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        trimmed_wav,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and os.path.exists(trimmed_wav) and os.path.getsize(trimmed_wav) > 4000:
        try:
            if get_audio_duration(trimmed_wav) >= 0.45:
                return trimmed_wav
        except Exception:
            pass

    # بديل آمن يحوّل الملف كما هو إلى WAV قياسي إذا تعثر حذف الصمت
    fallback = [
        "ffmpeg", "-y", "-i", raw_mp3,
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        trimmed_wav,
    ]
    subprocess.run(fallback, capture_output=True, text=True, check=True)
    return trimmed_wav


def generate_audio_beat(text: str, output_wav_path: str, voice_id: str = "en-US-AndrewNeural") -> tuple:
    """يولّد جملة صوتية أمريكية طبيعية ويحذف الصمت الزائد ويرجع المسار والمدة الدقيقة."""
    clean_text = _sanitize_tts_text(text)
    if not clean_text:
        raise ValueError("Empty narration beat text.")

    raw_mp3 = output_wav_path + ".raw.mp3"
    for attempt in range(1, 4):
        try:
            asyncio.run(_tts_async(clean_text, raw_mp3, voice_id))
            if os.path.exists(raw_mp3) and os.path.getsize(raw_mp3) > 1000:
                final_wav = _trim_silence(raw_mp3, output_wav_path)
                if os.path.exists(raw_mp3):
                    os.remove(raw_mp3)
                return final_wav, get_audio_duration(final_wav)
        except Exception as e:
            print(f"[Audio] Edge-TTS attempt {attempt}/3 failed: {e}")
        time.sleep(2)

    raise RuntimeError("Edge-TTS failed after 3 attempts.")


def transcribe_words(audio_path: str) -> list:
    """يستخرج الكلمات وتوقيتها الدقيق عبر Faster-Whisper لاستخدامها في الترجمة والسكانار."""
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
    return words


def _fmt_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_dynamic_ass(audio_path: str, ass_path: str, words: list = None) -> tuple:
    """توليد ترجمة ASS متزامنة كلمة بكلمة في المنطقة الآمنة فوق أزرار YouTube Shorts."""
    if words is None:
        words = transcribe_words(audio_path)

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
    return ass_path, words
