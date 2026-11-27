import asyncio
import io
import os
import random
import re
import time
import urllib.parse
import requests
import edge_tts
from PIL import Image
from faster_whisper import WhisperModel
import config

_WHISPER_MODEL = None


def get_whisper():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print("[Whisper] Loading base.en model on CPU...")
        _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def _save_valid_jpeg(raw_bytes: bytes, output_path: str) -> bool:
    """يتحقق من صحة الصورة ويحولها إلى RGB JPEG قياسي يمنع أي خطأ في FFmpeg."""
    if not raw_bytes or len(raw_bytes) < 10_000:
        return False
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.width < 256 or img.height < 256:
                return False
            img.convert("RGB").save(output_path, format="JPEG", quality=92)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 10_000
    except Exception:
        return False


def generate_image(prompt: str, output_path: str) -> str:
    """توليد صورة واقعية عائلية مع فلتر أمان safe=true وبدائل تلقائية."""
    clean_prompt = (
        f"{prompt}, family friendly, wholesome, photorealistic, 8k, sharp focus, "
        f"expressive eyes, cinematic lighting, vertical portrait, no text, no watermark"
    )
    encoded = urllib.parse.quote(clean_prompt)

    # المحاولة 1: Pollinations (Flux ثم النموذج الافتراضي كبديل عند الضغط)
    pollinations_models = ["flux", "flux", "", ""]
    for attempt, model_name in enumerate(pollinations_models, start=1):
        seed = random.randint(1, 999999)
        model_param = f"&model={model_name}" if model_name else ""
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={config.VIDEO_WIDTH}&height={config.VIDEO_HEIGHT}"
            f"{model_param}&nologo=true&safe=true&seed={seed}"
        )
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=65)
            if resp.status_code == 200 and _save_valid_jpeg(resp.content, output_path):
                return output_path
            print(f"[Image] Pollinations attempt {attempt} status={resp.status_code}")
        except Exception as e:
            print(f"[Image] Pollinations attempt {attempt} failed: {e}")
        time.sleep(2)

    # المحاولة 2 (البديل الاحتياطي): Hugging Face Router API
    if config.HF_TOKEN:
        try:
            print("[Image] Switching to Hugging Face fallback...")
            hf_url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
            resp = requests.post(
                hf_url,
                headers={"Authorization": f"Bearer {config.HF_TOKEN}"},
                json={"inputs": clean_prompt},
                timeout=70,
            )
            if resp.status_code == 200 and _save_valid_jpeg(resp.content, output_path):
                return output_path
            print(f"[Image] HF fallback status={resp.status_code}: {resp.text[:150]}")
        except Exception as e:
            print(f"[Image] HF fallback failed: {e}")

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

    # Alignment=2 (أسفل الوسط) مع MarginV=480 يضع النص فوق أزرار Shorts وبعيداً عن وجه الشخصية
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
