import asyncio
import inspect
import io
import os
import random
import re
import time
import requests
import edge_tts
from PIL import Image
from faster_whisper import WhisperModel
from huggingface_hub import InferenceClient
from gradio_client import Client
import config

_WHISPER_MODEL = None
_HF_ROUTER_EXHAUSTED = False
_SPACE_CLIENTS = {}

# نماذج مفتوحة المصدر ومجانية بدون قيود موافقة مسبقة (Ungated)
HF_IMAGE_MODELS = [
    "black-forest-labs/FLUX.1-schnell",
    "stabilityai/stable-diffusion-xl-base-1.0",
    "Qwen/Qwen-Image",
]


def get_whisper():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print("[Whisper] Loading base.en model on CPU...")
        _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def _save_pil_image(img: Image.Image, output_path: str) -> bool:
    """يتحقق من أبعاد الصورة ويحفظها كملف RGB JPEG قياسي يمنع أي خطأ في FFmpeg."""
    try:
        if img.width < 256 or img.height < 256:
            return False
        img.convert("RGB").save(output_path, format="JPEG", quality=92)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 10_000
    except Exception:
        return False


def _save_valid_jpeg(raw_bytes: bytes, output_path: str) -> bool:
    if not raw_bytes or len(raw_bytes) < 10_000:
        return False
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _save_pil_image(img, output_path)
    except Exception:
        return False


def _generate_via_hf_router(clean_prompt: str, output_path: str) -> bool:
    """الطبقة 1: مكتبة huggingface_hub الرسمية مع التوجيه التلقائي للمزوّد النشط."""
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
                if any(k in err_low for k in ("402", "payment", "credit", "quota")):
                    raise
                # إعادة المحاولة بدون تحديد أبعاد إذا رفض المزوّد الأبعاد المخصصة
                result = client.text_to_image(prompt=clean_prompt, model=model_id)

            if isinstance(result, Image.Image) and _save_pil_image(result, output_path):
                return True
            if isinstance(result, (bytes, bytearray)) and _save_valid_jpeg(result, output_path):
                return True

        except Exception as e:
            err_msg = str(e)
            print(f"[Image] HF Router ({model_id}) failed: {err_msg[:180]}")
            if any(k in err_msg.lower() for k in ("402", "payment", "credit", "depleted")):
                print("[Image] HF monthly inference credit reached; switching to free daily HF Spaces.")
                _HF_ROUTER_EXHAUSTED = True
                return False
            time.sleep(1)

    return False


def _get_space_client(space_id: str, use_token: bool = True):
    cache_key = (space_id, use_token)
    if cache_key in _SPACE_CLIENTS:
        return _SPACE_CLIENTS[cache_key]

    kwargs = {}
    if use_token and config.HF_TOKEN:
        params = inspect.signature(Client.__init__).parameters
        if "token" in params:
            kwargs["token"] = config.HF_TOKEN
        elif "hf_token" in params:
            kwargs["hf_token"] = config.HF_TOKEN

    client = Client(space_id, **kwargs)
    _SPACE_CLIENTS[cache_key] = client
    return client


def _generate_via_hf_space(clean_prompt: str, output_path: str) -> bool:
    """الطبقة 2: بديل مجاني يومي عبر ZeroGPU في المساحة الرسمية لـ FLUX.1-schnell."""
    space_id = "black-forest-labs/FLUX.1-schnell"

    for use_token in (True, False):
        if use_token and not config.HF_TOKEN:
            continue
        try:
            mode = "token" if use_token else "public"
            print(f"[Image] HF Space ZeroGPU ({space_id} | {mode})...")
            client = _get_space_client(space_id, use_token=use_token)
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
            print(f"[Image] HF Space ({mode}) failed: {str(e)[:180]}")
            _SPACE_CLIENTS.pop((space_id, use_token), None)
            time.sleep(2)

    return False


def generate_image(prompt: str, output_path: str) -> str:
    """توليد صورة واقعية عائلية بدقة 9:16 عبر طبقتين مجانيتين موثوقتين."""
    clean_prompt = (
        f"{prompt}, family friendly, wholesome, photorealistic, 8k, sharp focus, "
        f"expressive eyes, cinematic lighting, vertical 9:16 portrait, no text, no watermark"
    )

    if _generate_via_hf_router(clean_prompt, output_path):
        return output_path

    if _generate_via_hf_space(clean_prompt, output_path):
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
