import asyncio
import os
import random
import urllib.parse
import requests
import edge_tts
from PIL import Image
from faster_whisper import WhisperModel
import config

# تحميل نموذج Whisper مرة واحدة فقط لتسريع إنتاج الفيديوهين
_WHISPER_MODEL = None


def get_whisper():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print("[Whisper] Loading base.en model on CPU...")
        _WHISPER_MODEL = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def _is_valid_image(path: str) -> bool:
    """يتأكد أن الصورة سليمة وليست صفحة خطأ HTML أو ملفاً فارغاً."""
    if not os.path.exists(path) or os.path.getsize(path) < 10_000:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def generate_image(prompt: str, output_path: str) -> str:
    """توليد صورة واقعية عبر Flux (Pollinations) مع بديل تلقائي عبر HuggingFace."""
    clean_prompt = f"{prompt}, photorealistic, 8k, sharp focus, expressive eyes, cinematic lighting, vertical portrait"
    encoded = urllib.parse.quote(clean_prompt)

    # المحاولة 1: Pollinations (Flux مجاني بدون مفتاح)
    for attempt in range(3):
        seed = random.randint(1, 999999)
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={config.VIDEO_WIDTH}&height={config.VIDEO_HEIGHT}"
            f"&model=flux&nologo=true&seed={seed}"
        )
        try:
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
            if resp.status_code == 200:
                with open(output_path, "wb") as f:
                    f.write(resp.content)
                if _is_valid_image(output_path):
                    return output_path
        except Exception as e:
            print(f"[Image] Pollinations attempt {attempt+1} failed: {e}")

    # المحاولة 2 (البديل التلقائي): Hugging Face Inference API
    if config.HF_TOKEN:
        try:
            print("[Image] Switching to Hugging Face fallback...")
            hf_url = "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell"
            resp = requests.post(
                hf_url,
                headers={"Authorization": f"Bearer {config.HF_TOKEN}"},
                json={"inputs": clean_prompt},
                timeout=60
            )
            if resp.status_code == 200:
                with open(output_path, "wb") as f:
                    f.write(resp.content)
                if _is_valid_image(output_path):
                    return output_path
        except Exception as e:
            print(f"[Image] HF fallback failed: {e}")

    raise RuntimeError(f"Failed to generate valid image for prompt: {prompt[:50]}")


async def _tts_async(text: str, output_path: str):
    communicate = edge_tts.Communicate(text, config.TTS_VOICE, rate=config.TTS_RATE)
    await communicate.save(output_path)


def generate_audio(text: str, output_path: str) -> str:
    """توليد الصوت الأمريكي عبر Edge-TTS."""
    asyncio.run(_tts_async(text, output_path))
    if not os.path.exists(output_path) or os.path.getsize(output_path) < 1000:
        raise RuntimeError("TTS audio generation failed.")
    return output_path


def _fmt_ass_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_dynamic_ass(audio_path: str, ass_path: str) -> str:
    """توليد ترجمة ASS احترافية (كلمتين إلى 3 كلمات مع تلوين الكلمة المنطوقة)."""
    model = get_whisper()
    segments, _ = model.transcribe(audio_path, word_timestamps=True)

    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                txt = w.word.strip()
                if txt:
                    words.append((txt, w.start, w.end))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {config.VIDEO_WIDTH}
PlayResY: {config.VIDEO_HEIGHT}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{config.SUBTITLE_FONT},{config.SUBTITLE_FONT_SIZE},{config.SUBTITLE_NORMAL_COLOR},&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,5,60,60,350,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    chunk_size = 3  # 3 كلمات كحد أقصى في الشاشة لجذب الانتباه

    for i in range(0, len(words), chunk_size):
        chunk = words[i:i + chunk_size]
        for active_idx, (_, w_start, w_end) in enumerate(chunk):
            styled_words = []
            for j, (w_text, _, _) in enumerate(chunk):
                clean_w = w_text.upper().replace("{", "").replace("}", "")
                if j == active_idx:
                    styled_words.append(f"{{\\c{config.SUBTITLE_HIGHLIGHT_COLOR}}}{clean_w}{{\\c{config.SUBTITLE_NORMAL_COLOR}}}")
                else:
                    styled_words.append(clean_w)
            text_line = " ".join(styled_words)
            lines.append(
                f"Dialogue: 0,{_fmt_ass_time(w_start)},{_fmt_ass_time(w_end)},Default,,0,0,0,,{text_line}\n"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return ass_path
