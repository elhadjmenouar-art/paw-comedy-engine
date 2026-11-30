import asyncio
import base64
import glob
import io
import json
import math
import os
import random
import re
import subprocess
import wave
import cv2
import edge_tts
import numpy as np
import requests
from faster_whisper import WhisperModel
from PIL import Image
import config

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
PIXABAY_VIDEO_URL = "https://pixabay.com/api/videos/"
PEXELS_VIDEO_URL = "https://api.pexels.com/videos/search"

_WHISPER_MODEL = None
_PIXABAY_CACHE = {}
_PEXELS_CACHE = {}


def _run_ffmpeg(cmd: list, step: str):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_tail = (res.stderr or res.stdout or "")[-600:]
        raise RuntimeError(f"FFmpeg error in '{step}':\n{err_tail}")


def get_media_duration(path: str) -> float:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(res.stdout.strip())


def get_audio_duration(path: str) -> float:
    return get_media_duration(path)


def _get_whisper_model() -> WhisperModel:
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        print("[Whisper] Loading Faster-Whisper tiny.en model (CPU int8)...")
        _WHISPER_MODEL = WhisperModel("tiny.en", device="cpu", compute_type="int8")
    return _WHISPER_MODEL


# ==============================================================================
# 1. توليد التعليق الصوتي الأمريكي التعبيري (Edge-TTS + قص الصمت الزائد)
# ==============================================================================
async def _tts_save(text: str, mp3_path: str, voice_id: str, rate: str):
    comm = edge_tts.Communicate(text=text, voice=voice_id, rate=rate)
    await comm.save(mp3_path)


def generate_audio_beat(
    text: str,
    out_wav: str,
    voice_id: str = "en-US-AndrewMultilingualNeural",
    voice_rate: str = "+8%",
) -> tuple:
    """يولّد جملة صوتية أمريكية واضحة وسريعة الإيقاع ويحذف الصمت الميت من بدايتها ونهايتها."""
    fallback_voices = [
        voice_id,
        "en-US-AndrewNeural",
        "en-US-AvaNeural",
        "en-US-GuyNeural",
    ]
    tmp_mp3 = out_wav + ".raw.mp3"
    last_err = ""

    for v in dict.fromkeys(fallback_voices):
        try:
            asyncio.run(_tts_save(text, tmp_mp3, v, voice_rate))
            if os.path.exists(tmp_mp3) and os.path.getsize(tmp_mp3) > 1000:
                break
        except Exception as e:
            last_err = str(e)
            print(f"[TTS] Voice '{v}' fallback note: {last_err[:120]}")
    else:
        raise RuntimeError(f"Edge-TTS failed for all voices: {last_err}")

    try:
        # إزالة الصمت الميت من البداية والنهاية مع الحفاظ على وضوح الحروف الأخيرة
        af_trim = (
            "silenceremove=start_periods=1:start_silence=0.03:start_threshold=-42dB,"
            "areverse,"
            "silenceremove=start_periods=1:start_silence=0.04:start_threshold=-42dB,"
            "areverse,"
            "apad=pad_dur=0.05"
        )
        _run_ffmpeg([
            "ffmpeg", "-y", "-i", tmp_mp3,
            "-af", af_trim,
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
            out_wav,
        ], "trim_tts_beat")
    finally:
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)

    dur = get_audio_duration(out_wav)
    return out_wav, dur


# ==============================================================================
# 2. استخراج الكلمات والترجمة المتزامنة + عنوان الهوك في أول 3 ثوانٍ
# ==============================================================================
def transcribe_words(wav_path: str) -> list:
    model = _get_whisper_model()
    segments, _ = model.transcribe(wav_path, language="en", word_timestamps=True, vad_filter=False)
    words = []
    for seg in segments:
        if not seg.words:
            continue
        for w in seg.words:
            token = (w.word or "").strip()
            if token:
                words.append((token, float(w.start), float(w.end)))
    return words


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    cs = int(round((sec - int(sec)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    t = str(text or "").replace("\\", "").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).strip()


def generate_dynamic_ass(voice_wav: str, ass_path: str, hook_overlay: str = "") -> list:
    """يبني ملف ترجمة ASS احترافي بتأثير قفز للكلمة النشطة + عنوان هوك خاطف لأول 3.2 ثانية."""
    words = transcribe_words(voice_wav)
    if not words:
        raise RuntimeError("Faster-Whisper found zero spoken words in voice track.")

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
        "Style: CapStyle,DejaVu Sans,74,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,6,3,2,70,70,410,1\n"
        "Style: HookStyle,DejaVu Sans,60,&H0000E5FF,&H00FFFFFF,&H00000000,&H99000000,"
        "-1,0,0,0,100,100,0,0,3,10,0,8,80,80,220,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    lines = [header]

    # عنوان الهوك السريع في أعلى المنطقة الآمنة لإيقاف التمرير
    clean_hook = _escape_ass(hook_overlay).upper()
    if clean_hook:
        lines.append(
            f"Dialogue: 2,0:00:00.00,0:00:03.20,HookStyle,,0,0,0,,"
            f"{{\\fad(120,300)}}{clean_hook}\n"
        )

    # تجميع الكلمات في شرائح سريعة من 3 كلمات مع تلوين الكلمة المنطوقة بالأصفر وتكبير خاطف
    chunk_size = 3
    for i in range(0, len(words), chunk_size):
        chunk = words[i:i + chunk_size]
        for active_idx, (_, w_start, w_end) in enumerate(chunk):
            if active_idx + 1 < len(chunk):
                seg_end = max(w_end, chunk[active_idx + 1][1])
            else:
                seg_end = w_end + 0.06
            if seg_end <= w_start:
                seg_end = w_start + 0.08

            rendered_tokens = []
            for j, (tok, _, _) in enumerate(chunk):
                clean_tok = _escape_ass(tok).upper()
                if not clean_tok:
                    continue
                if j == active_idx:
                    rendered_tokens.append(
                        f"{{\\c&H0000EAFF&\\t(0,70,\\fscx110\\fscy110)\\t(70,140,\\fscx100\\fscy100)}}"
                        f"{clean_tok}{{\\c&H00FFFFFF&}}"
                    )
                else:
                    rendered_tokens.append(clean_tok)

            if rendered_tokens:
                lines.append(
                    f"Dialogue: 1,{_fmt_ass_time(w_start)},{_fmt_ass_time(seg_end)},CapStyle,,0,0,0,,"
                    f"{' '.join(rendered_tokens)}\n"
                )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return words


# ==============================================================================
# 3. توليد موسيقى كوميدية بدون حقوق 100% + مؤثرات صوتية (Pop / Whoosh / Boing)
# ==============================================================================
def _save_stereo_wav(samples_float: np.ndarray, out_path: str, sr: int = 44100):
    arr = np.clip(samples_float, -0.98, 0.98)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def generate_sfx_array(sfx_type: str, sr: int = 44100) -> np.ndarray:
    """يولّد مؤثرات صوتية كوميدية نظيفة وخفيفة (بدون أي ملفات خارجية معرضة للفشل)."""
    kind = str(sfx_type or "none").lower()
    if kind == "none":
        return np.zeros(1, dtype=np.float32)

    if kind == "pop":
        dur = 0.085
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        freq = 240.0 + 520.0 * (t / dur) ** 1.4
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        env = np.sin(math.pi * (t / dur)) ** 0.7 * np.exp(-10.0 * t)
        return (0.65 * np.sin(phase) * env).astype(np.float32)

    if kind == "boing":
        dur = 0.24
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        freq = 165.0 + 180.0 * (1.0 - np.exp(-12.0 * t)) + 28.0 * np.sin(2.0 * math.pi * 24.0 * t)
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        env = np.minimum(1.0, t / 0.015) * np.exp(-6.5 * t)
        sig = (0.55 * np.sin(phase) + 0.18 * np.sin(2.0 * phase)) * env
        return sig.astype(np.float32)

    # whoosh ناعم للانتقالات
    dur = 0.19
    n = int(sr * dur)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
    # تنعيم الضوضاء بمرشح متحرك خفيف لإخراج صوت هواء ناعم
    kernel = np.hanning(35).astype(np.float32)
    kernel /= kernel.sum()
    smooth = np.convolve(noise, kernel, mode="same")
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    env = np.sin(math.pi * t) ** 1.6
    return (0.45 * smooth * env).astype(np.float32)


def generate_comedy_bgm_array(duration_sec: float, mood: str = "playful_sneaky", sr: int = 44100) -> np.ndarray:
    """يولّد موسيقى Pizzicato/Marimba كوميدية مرحة بدون حقوق 100% ومناسبة للحيوانات."""
    # إذا أضاف المستخدم لاحقاً موسيقى خاصة داخل assets/music/ نستخدمها أولاً
    if os.path.isdir("assets/music"):
        files = []
        for ext in ("*.mp3", "*.wav", "*.m4a"):
            files.extend(glob.glob(os.path.join("assets/music", ext)))
        if files:
            chosen = random.choice(files)
            tmp_wav = os.path.join(config.WORK_DIR, "custom_bgm_tmp.wav")
            os.makedirs(config.WORK_DIR, exist_ok=True)
            res = subprocess.run(
                [
                    "ffmpeg", "-y", "-stream_loop", "-1", "-i", chosen,
                    "-t", f"{duration_sec:.3f}", "-ar", str(sr), "-ac", "1",
                    "-c:a", "pcm_s16le", tmp_wav,
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and os.path.exists(tmp_wav):
                with wave.open(tmp_wav, "rb") as wf:
                    raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                os.remove(tmp_wav)
                if len(raw) >= int(sr * 2):
                    return raw[:int(sr * duration_sec)]

    total_samples = max(sr, int(math.ceil(duration_sec * sr)))
    mix = np.zeros(total_samples, dtype=np.float32)

    def midi_to_hz(note: int) -> float:
        return 440.0 * (2.0 ** ((note - 69) / 12.0))

    def add_pluck(start_s: float, midi_note: int, dur_s: float, amp: float, warm: bool = False):
        idx0 = int(start_s * sr)
        n = int(dur_s * sr)
        if idx0 >= total_samples or n <= 0:
            return
        idx1 = min(total_samples, idx0 + n)
        k = idx1 - idx0
        t = np.linspace(0.0, k / sr, k, endpoint=False)
        f = midi_to_hz(midi_note)
        attack = np.minimum(1.0, t / 0.008)
        decay = np.exp(-(7.5 if not warm else 5.2) * t)
        if warm:
            wave_sig = 0.72 * np.sin(2 * math.pi * f * t) + 0.22 * np.sin(4 * math.pi * f * t)
        else:
            wave_sig = (
                0.65 * np.sin(2 * math.pi * f * t)
                + 0.25 * np.sin(4 * math.pi * f * t) * np.exp(-9.0 * t)
                + 0.10 * np.sin(6 * math.pi * f * t) * np.exp(-14.0 * t)
            )
        mix[idx0:idx1] += (amp * wave_sig * attack * decay).astype(np.float32)

    # أنماط إيقاع كوميدي لطيفة (Pizzicato stealth / Goofy bounce / Dramatic pet comedy)
    if mood == "goofy_upbeat":
        step = 0.23
        melody = [72, 76, 79, 76, 74, 77, 81, 77, 72, 76, 79, 84, 83, 79, 76, 74]
        bass = [48, None, 55, None, 50, None, 55, None, 48, None, 52, None, 55, None, 50, None]
    elif mood == "dramatic_comedy":
        step = 0.26
        melody = [69, 72, 76, 75, 76, 72, 69, 68, 69, 72, 77, 76, 74, 72, 71, 68]
        bass = [45, None, 52, None, 45, None, 52, None, 41, None, 48, None, 40, None, 47, None]
    else:  # playful_sneaky
        step = 0.25
        melody = [67, 70, 74, 73, 74, 70, 67, 66, 67, 70, 75, 74, 72, 70, 69, 66]
        bass = [43, None, 50, None, 43, None, 50, None, 48, None, 55, None, 45, None, 50, None]

    n_steps = int(math.ceil(duration_sec / step))
    for i in range(n_steps):
        t_pos = i * step
        m_note = melody[i % len(melody)]
        b_note = bass[i % len(bass)]
        if m_note is not None:
            add_pluck(t_pos, m_note, step * 0.92, amp=0.28, warm=False)
        if b_note is not None:
            add_pluck(t_pos, b_note, step * 1.45, amp=0.34, warm=True)

    peak = float(np.max(np.abs(mix))) or 1.0
    mix = (mix / peak) * 0.75

    # دخول وخروج ناعم للموسيقى
    fade_in = min(int(0.35 * sr), total_samples // 4)
    fade_out = min(int(1.1 * sr), total_samples // 3)
    if fade_in > 0:
        mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    return mix


# ==============================================================================
# 4. سكانار الرؤية الذكي عبر Groq Vision (فحص اللقطات + فحص الفيديو النهائي)
# ==============================================================================
def _call_groq_vision_json(image_bytes: bytes, prompt: str) -> dict:
    if not config.GROQ_API_KEY:
        return {"skipped": True}

    b64 = base64.b64encode(image_bytes).decode("ascii")
    headers = {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    for model_name in config.GROQ_VISION_MODELS:
        payload = {
            "model": model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
        }
        try:
            resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=30)
            if resp.status_code == 200:
                txt = resp.json()["choices"][0]["message"]["content"]
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip())
                s, e = txt.find("{"), txt.rfind("}")
                if s != -1 and e > s:
                    return json.loads(txt[s:e + 1])
            elif resp.status_code == 429:
                print(f"[Vision Scanner] Rate-limited on {model_name}; trying fallback...")
            else:
                print(f"[Vision Scanner] {model_name} HTTP {resp.status_code}: {resp.text[:140]}")
        except Exception as e:
            print(f"[Vision Scanner] {model_name} error: {str(e)[:120]}")

    return {"skipped": True}


def verify_clip_with_vision(frame_bgr: np.ndarray, species_tag: str, expectation: str) -> tuple:
    """يتأكد بعين Groq Vision أن مقطع Pixabay يظهر الحيوان المطلوب فعلاً بلا نصوص أو تشويه."""
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, 512.0 / max(1, max(h, w)))
    if scale < 1.0:
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return True, "Encoding skipped"

    prompt = (
        f"You are a strict video QA scanner for a real-animal YouTube Shorts channel.\n"
        f"Target animal species REQUIRED: '{species_tag}' (expected vibe: {expectation}).\n"
        "Inspect this video frame and return ONLY JSON:\n"
        "{\n"
        '  "approved": true or false,\n'
        '  "has_target_animal": true or false,\n'
        '  "is_real_footage": true or false,\n'
        '  "has_watermark_or_text": true or false,\n'
        '  "reason": "short 10-word reason"\n'
        "}\n"
        "Reject (approved=false) ONLY if: the target animal species is NOT clearly visible, "
        "OR it is cartoon/AI/graphic text instead of real camera footage, OR there is a visible watermark/logo/text overlay."
    )

    res = _call_groq_vision_json(buf.tobytes(), prompt)
    if res.get("skipped"):
        return True, "Vision skipped (rate limit/fallback to OpenCV + tags)"

    approved = bool(res.get("approved", False))
    has_animal = bool(res.get("has_target_animal", approved))
    is_real = bool(res.get("is_real_footage", True))
    has_wm = bool(res.get("has_watermark_or_text", False))
    reason = str(res.get("reason", "checked"))

    if not approved or not has_animal or not is_real or has_wm:
        return False, f"Vision rejected ({reason})"
    return True, reason


def verify_final_contact_sheet(grid_jpg_bytes: bytes, episode: dict) -> tuple:
    """الطبقة السادسة من السكانار: مراجعة شبكة 6 لقطات من الفيديو النهائي مع الترجمة قبل الاعتماد."""
    prompt = (
        f"You are the Final Release QA Auditor for a viral US YouTube Shorts channel.\n"
        f"This 3x2 contact sheet shows 6 chronological frames from our FINAL rendered Short.\n"
        f"Expected star animal: '{episode.get('star_animal')}' (species: '{episode.get('species_tag')}').\n"
        "Check for FATAL release-blocking defects ONLY:\n"
        "1. Off-topic frames (e.g. completely wrong animal species or no animals in most frames).\n"
        "2. Broken/corrupted video frames, solid black frames, or severe visual distortion.\n"
        "3. Huge ugly watermarks or completely broken/unreadable overlapping text.\n"
        "Note: Normal bold white/yellow Shorts captions and a top hook banner in the first frame are EXPECTED and GOOD.\n"
        "Return ONLY JSON:\n"
        '{"approved": true or false, "quality_score": 1-10, "reason": "short 12-word verdict"}'
    )

    res = _call_groq_vision_json(grid_jpg_bytes, prompt)
    if res.get("skipped"):
        return True, {"vision_final": "skipped_rate_limit"}

    approved = bool(res.get("approved", True))
    score = int(res.get("quality_score") or 8)
    reason = str(res.get("reason", "clean"))
    if not approved or score < 6:
        return False, f"Final Vision Audit blocked release (score={score}/10): {reason}"
    return True, {"vision_final_score": score, "vision_final_note": reason}


# ==============================================================================
# 5. محرك البحث عن الفيديوهات الحقيقية (Pixabay + دعم مستقبلي لـ Pexels) وفحص OpenCV
# ==============================================================================
def _search_pixabay_videos(query: str) -> list:
    if not config.PIXABAY_API_KEY:
        return []
    key = query.lower().strip()
    if key in _PIXABAY_CACHE:
        return _PIXABAY_CACHE[key]

    params = {
        "key": config.PIXABAY_API_KEY,
        "q": query,
        "video_type": "film",
        "safesearch": "true",
        "per_page": 24,
        "order": "popular",
    }
    candidates = []
    try:
        resp = requests.get(PIXABAY_VIDEO_URL, params=params, timeout=25)
        if resp.status_code == 200:
            hits = resp.json().get("hits") or []
            for h in hits:
                vids = h.get("videos") or {}
                # اختيار أفضل دقة متوازنة للسرعة والجودة (HD بدون تضخم 4K)
                chosen = None
                for tier in ("medium", "large", "small"):
                    info = vids.get(tier) or {}
                    url = info.get("url")
                    w = int(info.get("width") or 0)
                    ht = int(info.get("height") or 0)
                    sz = int(info.get("size") or 0)
                    if url and w >= config.MIN_CLIP_WIDTH and ht >= config.MIN_CLIP_HEIGHT:
                        if tier == "large" and sz > 28_000_000 and vids.get("medium", {}).get("url"):
                            continue
                        chosen = (url, w, ht)
                        break
                if not chosen:
                    continue
                candidates.append({
                    "id": f"px_{h.get('id')}",
                    "source": "pixabay",
                    "url": chosen[0],
                    "width": chosen[1],
                    "height": chosen[2],
                    "duration": float(h.get("duration") or 6.0),
                    "tags": str(h.get("tags") or "").lower(),
                })
        else:
            print(f"[Pixabay] Search '{query}' HTTP {resp.status_code}: {resp.text[:140]}")
    except Exception as e:
        print(f"[Pixabay] Search '{query}' error: {str(e)[:140]}")

    _PIXABAY_CACHE[key] = candidates
    return candidates


def _search_pexels_videos(query: str) -> list:
    """دعم تلقائي جاهز لمفتاح Pexels في حال إضافته مستقبلاً في GitHub Secrets."""
    if not config.PEXELS_API_KEY:
        return []
    key = query.lower().strip()
    if key in _PEXELS_CACHE:
        return _PEXELS_CACHE[key]

    candidates = []
    try:
        resp = requests.get(
            PEXELS_VIDEO_URL,
            headers={"Authorization": config.PEXELS_API_KEY},
            params={"query": query, "orientation": "portrait", "per_page": 15},
            timeout=25,
        )
        if resp.status_code == 200:
            for v in resp.json().get("videos") or []:
                files = v.get("video_files") or []
                hd_files = [
                    f for f in files
                    if f.get("link")
                    and int(f.get("width") or 0) >= config.MIN_CLIP_WIDTH
                    and int(f.get("height") or 0) >= config.MIN_CLIP_HEIGHT
                ]
                if not hd_files:
                    continue
                hd_files.sort(key=lambda f: abs(int(f.get("height") or 0) - 1280))
                pick = hd_files[0]
                candidates.append({
                    "id": f"pxl_{v.get('id')}",
                    "source": "pexels",
                    "url": pick["link"],
                    "width": int(pick.get("width") or 720),
                    "height": int(pick.get("height") or 1280),
                    "duration": float(v.get("duration") or 6.0),
                    "tags": query.lower(),
                })
    except Exception as e:
        print(f"[Pexels] Search '{query}' error: {str(e)[:120]}")

    _PEXELS_CACHE[key] = candidates
    return candidates


def _rank_candidates(candidates: list, species_tag: str, used_ids: set) -> list:
    opposite = "dog" if species_tag == "cat" else "cat"
    scored = []
    for c in candidates:
        if c["id"] in used_ids:
            continue
        score = 0.0
        tags = c.get("tags", "")
        if species_tag in tags:
            score += 4.0
        if opposite in tags and species_tag not in tags:
            score -= 8.0
        # تفضيل الفيديوهات العمودية أو المربعة لتفادي القص العنيف
        ar = c["height"] / max(1.0, float(c["width"]))
        if ar >= 1.3:
            score += 5.0
        elif ar >= 0.9:
            score += 2.5
        if 3.0 <= c["duration"] <= 20.0:
            score += 1.5
        score += random.uniform(0.0, 1.2)
        scored.append((score, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored]


def _analyze_clip_motion_window(video_path: str, target_dur: float) -> tuple:
    """يفحص المقطع بـ OpenCV لرفض الجمود/الضبابية وتحديد أكثر نافذة حركةً وتعبيراً للقص."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "OpenCV failed to open candidate clip.", None, 0.0, 0.0

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        src_dur = frame_count / max(1.0, fps)
        if src_dur < 1.2:
            return False, f"Clip too short ({src_dur:.1f}s).", None, 0.0, src_dur

        scan_limit = min(src_dur - 0.15, 13.0)
        step_sec = 0.35
        times = []
        laps = []
        motions = []
        frames_bgr = []
        prev_gray = None

        t = 0.1
        while t <= scan_limit:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                t += step_sec
                continue
            small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if float(gray.std()) < 9.0:
                return False, "Blank or near-black frame inside candidate clip.", None, 0.0, src_dur

            lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            mot = float(np.mean(cv2.absdiff(gray, prev_gray))) if prev_gray is not None else 0.0
            prev_gray = gray

            times.append(t)
            laps.append(lap)
            motions.append(mot)
            frames_bgr.append(frame)
            t += step_sec

        if len(times) < 3:
            return False, "Too few decodable frames in candidate clip.", None, 0.0, src_dur

        avg_lap = float(np.mean(laps))
        if avg_lap < config.MIN_VIDEO_LAPLACIAN * 0.85:
            return False, f"Blurry clip (Laplacian={avg_lap:.1f}).", None, 0.0, src_dur

        # البحث عن أفضل نافذة زمنية بطول target_dur تحتوي على حركة حقيقية متوازنة (لا جامدة ولا مهتزة)
        win_steps = max(2, int(round(target_dur / step_sec)))
        best_score = -1e9
        best_idx = 0
        best_motion = 0.0

        max_start_idx = max(0, len(times) - win_steps)
        for i in range(max_start_idx + 1):
            w_mots = motions[i + 1:i + win_steps] or motions[i:i + win_steps]
            mean_m = float(np.mean(w_mots)) if w_mots else 0.0
            mean_l = float(np.mean(laps[i:i + win_steps]))
            # مكافأة الحركة الطبيعية الواضحة (3 إلى 16) ومعاقبة التجمد أو الاهتزاز المفرط
            motion_score = mean_m if mean_m <= 16.0 else max(0.0, 16.0 - (mean_m - 16.0) * 1.4)
            score = motion_score * 2.5 + min(mean_l, 160.0) * 0.03
            if score > best_score:
                best_score = score
                best_idx = i
                best_motion = mean_m

        if best_motion < config.MIN_CLIP_MOTION:
            return False, f"Clip too static/dead (motion={best_motion:.2f} < {config.MIN_CLIP_MOTION}).", None, 0.0, src_dur
        if best_motion > config.MAX_CLIP_MOTION:
            return False, f"Clip too shaky/chaotic (motion={best_motion:.2f} > {config.MAX_CLIP_MOTION}).", None, 0.0, src_dur

        best_start = times[best_idx]
        if src_dur >= target_dur + 0.15:
            best_start = min(best_start, max(0.0, src_dur - target_dur - 0.12))
        else:
            best_start = 0.0

        rep_idx = min(len(frames_bgr) - 1, best_idx + win_steps // 2)
        rep_frame = frames_bgr[rep_idx]
        return True, f"lap={avg_lap:.1f}, motion={best_motion:.2f}", rep_frame, best_start, src_dur
    finally:
        cap.release()


def _download_file(url: str, out_path: str):
    with requests.get(url, stream=True, timeout=45, headers={"User-Agent": "PawComedyEngine/2.0"}) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 60_000:
        raise RuntimeError("Downloaded clip too small or corrupted.")


def fetch_verified_real_clip(
    search_queries: list,
    species_tag: str,
    star_animal: str,
    expectation: str,
    target_dur: float,
    out_raw_path: str,
    used_ids: set,
) -> dict:
    """
    يجلب مقطع فيديو حقيقياً متحركاً 100% بسلسلة بدائل من 3 مستويات + فحص OpenCV وGroq Vision.
    لا ينتج أي صورة ثابتة أبداً.
    """
    if not config.PIXABAY_API_KEY and not config.PEXELS_API_KEY:
        raise RuntimeError("PIXABAY_API_KEY is missing in GitHub Secrets!")

    # بناء سلسلة البحث ذات الـ 3 مستويات (دقيق -> موسّع -> عام لنفس الحيوان)
    level1 = [q for q in (search_queries or []) if q]
    level2 = [
        f"funny {species_tag}",
        f"{star_animal}",
        f"{species_tag} face",
        f"cute {species_tag}",
        f"{species_tag} indoors",
    ]
    level3 = [species_tag, f"{species_tag} pet"]

    tiers = [
        ("Level 1 (Exact)", level1, True),
        ("Level 2 (Expanded)", level2, True),
        ("Level 3 (Broad Real Video)", level3, False),
    ]

    tried_ids_this_shot = set()
    tmp_dl = out_raw_path + ".cand.mp4"

    for tier_name, queries, enforce_vision in tiers:
        for q in queries:
            raw_list = _search_pexels_videos(q) + _search_pixabay_videos(q)
            ranked = _rank_candidates(raw_list, species_tag, used_ids | tried_ids_this_shot)

            for cand in ranked[:4]:
                tried_ids_this_shot.add(cand["id"])
                try:
                    _download_file(cand["url"], tmp_dl)
                    cv_ok, cv_msg, rep_frame, best_start, src_dur = _analyze_clip_motion_window(tmp_dl, target_dur)
                    if not cv_ok:
                        print(f"[Pre-Scan] Rejected {cand['id']} ({tier_name}): {cv_msg}")
                        continue

                    if enforce_vision and rep_frame is not None:
                        vis_ok, vis_msg = verify_clip_with_vision(rep_frame, species_tag, expectation)
                        if not vis_ok:
                            print(f"[Pre-Scan] Rejected {cand['id']} ({tier_name}): {vis_msg}")
                            continue
                    else:
                        vis_msg = "Level 3 OpenCV-verified real clip"

                    os.replace(tmp_dl, out_raw_path)
                    used_ids.add(cand["id"])
                    print(
                        f"[Media] APPROVED {cand['id']} ({tier_name} | q='{q}') | "
                        f"{cv_msg} | start={best_start:.2f}s | {vis_msg}"
                    )
                    return {
                        "path": out_raw_path,
                        "clip_id": cand["id"],
                        "best_start": best_start,
                        "src_duration": src_dur,
                        "query_used": q,
                    }
                except Exception as e:
                    print(f"[Media] Candidate {cand['id']} error: {str(e)[:120]}")
                finally:
                    if os.path.exists(tmp_dl):
                        os.remove(tmp_dl)

    raise RuntimeError(
        f"Could not find a QA-approved real video clip for '{star_animal}' across all 3 real-video levels."
    )
