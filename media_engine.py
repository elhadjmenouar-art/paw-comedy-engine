import asyncio
import difflib
import math
import os
import re
import shutil
import subprocess
import time
import wave
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import config

_WHISPER_MODEL = None
_KOKORO_INSTANCE = None
_KOKORO_TRIED = False


def _run_cmd(cmd: list, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _rgb_to_bgr(rgb: list) -> tuple:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def _rgb_to_ass(rgb: list) -> str:
    return f"&H00{int(rgb[2]):02X}{int(rgb[1]):02X}{int(rgb[0]):02X}&"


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
# 0. فحص الجاهزية المسبق (Preflight Self-Check قبل أي خطوة إنتاج)
# ==============================================================================
def preflight_check() -> dict:
    checks = {}
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Preflight FAILED: ffmpeg/ffprobe not installed.")
    checks["ffmpeg"] = "ok"

    font = _load_bold_font(58)
    checks["font"] = getattr(font, "path", "default")

    if config.VIDEO_WIDTH % 4 != 0 or config.VIDEO_HEIGHT % 4 != 0:
        raise RuntimeError("Preflight FAILED: Video dimensions must be divisible by 4.")
    checks["resolution"] = f"{config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}@{config.FPS}fps"

    has_edge = False
    try:
        import edge_tts  # noqa: F401
        has_edge = True
    except Exception:
        pass
    has_kokoro = os.path.exists(config.KOKORO_MODEL_PATH) and os.path.exists(config.KOKORO_VOICES_PATH)
    if not (has_edge or has_kokoro):
        raise RuntimeError("Preflight FAILED: Neither edge-tts nor Kokoro-82M is available.")
    checks["tts"] = f"edge={has_edge}, kokoro={has_kokoro}"

    try:
        import faster_whisper  # noqa: F401
    except Exception as e:
        raise RuntimeError(f"Preflight FAILED: faster_whisper missing ({e}).")
    checks["whisper"] = "ok"

    print(f"[Preflight] ALL CHECKS PASSED: {checks}")
    return checks


# ==============================================================================
# 1. محرك الصوت المتصل الواحد + خلفية إلكترونية منوّمة مولّدة محلياً (Zero Copyright)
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
        print("[TTS] Kokoro-82M local backup ready.")
    except Exception as e:
        print(f"[TTS] Kokoro init note: {str(e)[:100]}")
        _KOKORO_INSTANCE = None
    return _KOKORO_INSTANCE


def _write_mono_wav(samples: np.ndarray, sr: int, out_wav: str):
    arr = np.nan_to_num(np.asarray(samples, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def _tts_edge_continuous(text: str, voice: str, out_wav: str) -> bool:
    try:
        import edge_tts
    except Exception:
        return False

    tmp_mp3 = out_wav + ".mp3"
    for attempt in range(2):
        try:
            async def _gen():
                comm = edge_tts.Communicate(
                    text,
                    voice=voice,
                    rate=config.EDGE_RATE,
                    pitch=config.EDGE_PITCH,
                )
                await comm.save(tmp_mp3)

            asyncio.run(_gen())
            if os.path.exists(tmp_mp3) and os.path.getsize(tmp_mp3) > 4000:
                res = _run_cmd(
                    ["ffmpeg", "-y", "-i", tmp_mp3, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav],
                    timeout=35,
                )
                if os.path.exists(tmp_mp3):
                    os.remove(tmp_mp3)
                if res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 16000:
                    return True
        except Exception as e:
            print(f"[TTS] Edge attempt {attempt + 1} note ({voice}): {str(e)[:95]}")
        if attempt == 0:
            time.sleep(0.8)

    if os.path.exists(tmp_mp3):
        try:
            os.remove(tmp_mp3)
        except OSError:
            pass
    return False


def _tts_kokoro_continuous(text: str, voice: str, out_wav: str, speed: float = 1.05) -> bool:
    kokoro = _get_kokoro()
    if kokoro is None:
        return False
    try:
        samples, sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        if samples is None or len(samples) < int(sr * 2.0):
            return False
        _write_mono_wav(samples, sr, out_wav)
        tmp44 = out_wav + ".44k.wav"
        res = _run_cmd(
            ["ffmpeg", "-y", "-i", out_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", tmp44],
            timeout=30,
        )
        if res.returncode == 0 and os.path.exists(tmp44):
            os.replace(tmp44, out_wav)
        return os.path.exists(out_wav) and os.path.getsize(out_wav) > 16000
    except Exception as e:
        print(f"[TTS] Kokoro note ({voice}): {str(e)[:95]}")
        return False


def _synthesize_hypnotic_bgm_wav(duration_sec: float, out_wav: str, seed: int) -> bool:
    """
    يولّد خلفية صوتية إلكترونية منوّمة احترافية بـ NumPy (Sub-bass دافئ + Minor-9th Pad
    + نبض إيقاعي خفيف 116 BPM) — أصلية 100% وآمنة تماماً لتحقيق الدخل.
    """
    sr = 44100
    n = max(sr, int(round(duration_sec * sr)))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)

    roots = [55.00, 65.41, 73.42, 61.74]  # A1, C2, D2, B1
    root = roots[int(seed) % len(roots)]

    # 1) Deep warm hypnotic drone with slow harmonic detune
    sub = (
        0.52 * np.sin(2.0 * np.pi * root * t)
        + 0.24 * np.sin(2.0 * np.pi * (root * 2.0) * t)
        + 0.14 * np.sin(2.0 * np.pi * (root * 2.005) * t + 0.7)
    )

    # 2) Dreamy minor-9th atmospheric shimmer with slow LFO swell
    lfo = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.22 * t)
    chord_ratios = (3.0, 3.56, 4.49, 5.99)  # 5th, m7, 9th, upper 5th
    pad = np.zeros(n, dtype=np.float32)
    for idx, ratio in enumerate(chord_ratios):
        freq = root * ratio
        detune = 1.0 + (idx - 1.5) * 0.0022
        pad += np.sin(2.0 * np.pi * (freq * detune) * t + idx * 1.1)
    pad = (pad / float(len(chord_ratios))) * lfo * 0.36

    # 3) Soft hypnotic pulse at 116 BPM (smooth cosine bell — zero clicks)
    beat_hz = 116.0 / 60.0
    beat_phase = (t * beat_hz) % 1.0
    pulse_env = np.where(beat_phase < 0.22, np.sin(np.pi * beat_phase / 0.22) ** 2, 0.0).astype(np.float32)
    pulse = pulse_env * np.sin(2.0 * np.pi * (root * 1.5) * t) * 0.20

    mix = (sub * 0.55 + pad + pulse).astype(np.float32)
    fade_in = min(int(sr * 0.35), n // 6)
    fade_out = min(int(sr * 0.70), n // 5)
    if fade_in > 0:
        mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    if fade_out > 0:
        mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    raw_bgm = out_wav + ".raw.wav"
    _write_mono_wav(mix * 0.42, sr, raw_bgm)
    res = _run_cmd([
        "ffmpeg", "-y", "-i", raw_bgm,
        "-af", "highpass=f=45,lowpass=f=1550,aecho=0.8:0.75:75:0.22,volume=-16.5dB",
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=40)
    if os.path.exists(raw_bgm):
        os.remove(raw_bgm)
    return res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 30000


def build_continuous_studio_audio(narration: str, work_dir: str, seed: int) -> tuple:
    """
    يولّد السرد بالكامل كملف صوتي واحد متصل لضمان تنفّس ونبرة طبيعية 100%،
    ثم يدمجه مع خلفية إلكترونية منوّمة بتقنية Sidechain Ducking.
    """
    clean_text = re.sub(r"\s+", " ", str(narration or "")).strip()
    if not clean_text:
        raise RuntimeError("Empty narration passed to TTS engine.")

    raw_wav = os.path.join(work_dir, "voice_raw.wav")
    locked_label = None

    for ev in [config.PRIMARY_EDGE_VOICE] + list(config.BACKUP_EDGE_VOICES):
        if _tts_edge_continuous(clean_text, ev, raw_wav):
            locked_label = f"edge_tts:{ev}"
            break

    if locked_label is None:
        for kv in [config.PRIMARY_KOKORO_VOICE] + list(config.BACKUP_KOKORO_VOICES):
            if _tts_kokoro_continuous(clean_text, kv, raw_wav, speed=1.05):
                locked_label = f"kokoro:{kv}"
                break

    if locked_label is None:
        raise RuntimeError("All TTS voice engines failed to generate continuous narration.")
    print(f"[TTS] Continuous studio narration ready via '{locked_label}'.")

    # قص صمت البداية والنهاية بلطف + إضافة 0.16s قبل البداية و 0.70s في النهاية لإغلاق الحلقة بسلاسة
    voice_clean = os.path.join(work_dir, "voice_clean.wav")
    res_trim = _run_cmd([
        "ffmpeg", "-y", "-i", raw_wav,
        "-af", (
            "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,"
            "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-50dB,areverse,"
            "adelay=160|160,apad=pad_dur=0.70"
        ),
        "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le",
        voice_clean,
    ], timeout=35)
    if res_trim.returncode != 0 or not os.path.exists(voice_clean) or os.path.getsize(voice_clean) < 16000:
        shutil.copyfile(raw_wav, voice_clean)

    with wave.open(voice_clean, "rb") as wf:
        total_dur = round(wf.getnframes() / float(wf.getframerate()), 3)

    audio_whisper = os.path.join(work_dir, "audio_whisper_16k.wav")
    _run_cmd([
        "ffmpeg", "-y", "-i", voice_clean,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        audio_whisper,
    ], timeout=30)

    voice_studio = os.path.join(work_dir, "voice_studio.wav")
    res_master = _run_cmd([
        "ffmpeg", "-y", "-i", voice_clean,
        "-af", (
            "highpass=f=75,"
            "equalizer=f=180:t=q:w=1.2:g=2.4,"
            "equalizer=f=3400:t=q:w=1.4:g=2.2,"
            "acompressor=threshold=-16dB:ratio=2.3:attack=10:release=140,"
            f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=8"
        ),
        "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
        voice_studio,
    ], timeout=45)
    if res_master.returncode != 0:
        raise RuntimeError(f"Voice mastering failed: {res_master.stderr[-250:]}")

    audio_master = os.path.join(work_dir, "audio_master.wav")
    bgm_wav = os.path.join(work_dir, "hypnotic_bgm.wav")
    if _synthesize_hypnotic_bgm_wav(total_dur, bgm_wav, seed):
        res_mix = _run_cmd([
            "ffmpeg", "-y",
            "-i", voice_studio,
            "-i", bgm_wav,
            "-filter_complex", (
                "[0:a]asplit=2[v_main][v_sc];"
                "[1:a][v_sc]sidechaincompress=threshold=0.035:ratio=4.5:attack=15:release=240[bgm_ducked];"
                "[v_main][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]"
            ),
            "-map", "[aout]",
            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
            audio_master,
        ], timeout=45)
        if res_mix.returncode != 0:
            res_mix2 = _run_cmd([
                "ffmpeg", "-y", "-i", voice_studio, "-i", bgm_wav,
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]",
                "-map", "[aout]", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le",
                audio_master,
            ], timeout=45)
            if res_mix2.returncode != 0:
                shutil.copyfile(voice_studio, audio_master)
    else:
        shutil.copyfile(voice_studio, audio_master)

    return audio_master, audio_whisper, total_dur, locked_label


# ==============================================================================
# 2. الترجمة الحركية المقاسة رياضياً بالبكسل (استحالة قص أي حرف على الإطلاق)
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
    cs = min(99, int(round((sec - math.floor(sec)) * 100)))
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean_ass_word(w: str) -> str:
    return re.sub(r"[{}\\\r\n]", "", str(w or "")).strip()


def _norm_tok(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def _align_script_words_to_whisper(whisper_words: list, script_text: str) -> list:
    script_tokens = [_clean_ass_word(w) for w in str(script_text or "").split() if _clean_ass_word(w)]
    if not script_tokens or len(whisper_words) < 5:
        return whisper_words

    w_norm = [_norm_tok(w[0]) for w in whisper_words]
    s_norm = [_norm_tok(w) for w in script_tokens]

    sm = difflib.SequenceMatcher(None, w_norm, s_norm, autojunk=False)
    aligned = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for wi, si in zip(range(i1, i2), range(j1, j2)):
                aligned.append((script_tokens[si], whisper_words[wi][1], whisper_words[wi][2]))
        elif tag == "replace":
            t_start = whisper_words[i1][1]
            t_end = whisper_words[i2 - 1][2]
            span = max(0.12, t_end - t_start)
            step = span / max(1, j2 - j1)
            for k, si in enumerate(range(j1, j2)):
                aligned.append((script_tokens[si], t_start + k * step, t_start + (k + 1) * step))
        elif tag == "insert":
            prev_end = aligned[-1][2] if aligned else (whisper_words[0][1] if whisper_words else 0.16)
            next_start = whisper_words[i1][1] if i1 < len(whisper_words) else (prev_end + 0.25)
            span = max(0.10, next_start - prev_end)
            step = span / max(1, j2 - j1)
            for k, si in enumerate(range(j1, j2)):
                aligned.append((script_tokens[si], prev_end + k * step, prev_end + (k + 1) * step))

    src = aligned if len(aligned) >= int(len(script_tokens) * 0.7) else whisper_words
    monotonic = []
    last_s = -1.0
    for txt, ws, we in src:
        s_t = max(0.0, float(ws)) if last_s < 0 else max(last_s + 0.03, float(ws))
        e_t = max(s_t + 0.05, float(we))
        monotonic.append((txt, s_t, e_t))
        last_s = s_t
    return monotonic


def generate_safe_kinetic_ass(
    audio_whisper_wav: str,
    ass_path: str,
    script_text: str,
    accent_rgb: list,
) -> tuple:
    model = _get_whisper_model()
    segments, _ = model.transcribe(audio_whisper_wav, beam_size=2, word_timestamps=True, vad_filter=False)

    raw_words = []
    for seg in segments:
        for w in (seg.words or []):
            clean = _clean_ass_word(w.word)
            if clean:
                raw_words.append((clean, float(w.start), float(w.end)))

    words = _align_script_words_to_whisper(raw_words, script_text)

    # قياس فعلي بعرض الخط الحقيقي لمنع أي قص حروف من يمين أو يسار الشاشة
    font_size = 58
    measure_font = _load_bold_font(int(font_size * 1.10))
    dummy_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    def _px_width(text_str: str) -> int:
        bb = dummy_draw.textbbox((0, 0), text_str.upper(), font=measure_font, stroke_width=6)
        return int(bb[2] - bb[0])

    safe_px = config.MAX_CAPTION_WIDTH_PX - 30
    chunks, cur = [], []
    for item in words:
        candidate_txt = " ".join([x[0] for x in cur] + [item[0]])
        if cur and (_px_width(candidate_txt) > safe_px or len(cur) >= 3):
            chunks.append(cur)
            cur = [item]
        else:
            cur.append(item)
        if item[0].endswith((".", "!", "?")) or (len(cur) >= 2 and item[0].endswith((",", ";", ":"))):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    max_measured_px = 0
    for ch in chunks:
        max_measured_px = max(max_measured_px, _px_width(" ".join(x[0] for x in ch)))

    accent_ass = _rgb_to_ass(accent_rgb)
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {config.VIDEO_WIDTH}\n"
        f"PlayResY: {config.VIDEO_HEIGHT}\n"
        "WrapStyle: 0\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Kinetic,DejaVu Sans,{font_size},&H00FFFFFF,{accent_ass},&H00000000,&H90000000,"
        "-1,0,0,0,100,100,0,0,1,6,2,2,115,135,340,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events = []
    for chunk in chunks:
        for active_i, (_, w_start, w_end) in enumerate(chunk):
            end_t = chunk[active_i + 1][1] if active_i + 1 < len(chunk) else (w_end + 0.08)
            if end_t <= w_start + 0.04:
                end_t = w_start + 0.06
            parts = []
            for j, (txt, _, _) in enumerate(chunk):
                up = txt.upper()
                if j == active_i:
                    parts.append(r"{\c" + accent_ass + r"\fscx108\fscy108}" + up + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                else:
                    parts.append(up)
            events.append({"start": w_start, "end": end_t, "text": " ".join(parts)})

    for i in range(len(events) - 1):
        nxt = events[i + 1]["start"]
        if events[i]["end"] >= nxt:
            events[i]["end"] = nxt - 0.01

    lines = [header]
    for ev in events:
        if ev["end"] > ev["start"] + 0.01:
            lines.append(
                f"Dialogue: 1,{_fmt_ass_time(ev['start'])},{_fmt_ass_time(ev['end'])},Kinetic,,0,0,0,,{ev['text']}\n"
            )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(
        f"[Whisper] Aligned {len(words)} words into {len(chunks)} chunks | "
        f"Max line width={max_measured_px}px (safe limit={config.MAX_CAPTION_WIDTH_PX}px)."
    )
    return words, max_measured_px


# ==============================================================================
# 3. استوديو الرسوم الرياضية ثلاثية الأبعاد (8 محركات حركية بدقة 60 FPS + Bloom)
# ==============================================================================
def _wrap_pil_lines(text: str, font: ImageFont.FreeTypeFont, max_w: int, draw: ImageDraw.ImageDraw) -> list:
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bb = draw.textbbox((0, 0), test, font=font)
        if (bb[2] - bb[0]) <= max_w or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines[:2]


def _build_base_studio_canvas(episode: dict) -> np.ndarray:
    """
    يبني الخلفية السوداء النقية (#000000) مع هالة مركزية خافتة جداً وتصميم عنوان علوي
    نظيف وأنيق بأسلوب القنوات المليونية (بلا صناديق مزدحمة).
    """
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    palette = episode["palette"]
    p_rgb = tuple(int(c) for c in palette["primary_rgb"])
    s_rgb = tuple(int(c) for c in palette["secondary_rgb"])
    a_rgb = tuple(int(c) for c in palette["accent_rgb"])

    # خلفية سوداء نقية مع هالة عميقة ناعمة جداً خلف مركز الخدعة (y=920)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist2 = ((xx - W * 0.5) / 480.0) ** 2 + ((yy - 920.0) / 480.0) ** 2
    halo = np.exp(-dist2 * 1.45)
    base_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    for ch in range(3):
        tint = 0.5 * p_rgb[ch] + 0.5 * s_rgb[ch]
        base_rgb[:, :, ch] = np.clip(halo * tint * 0.085, 0, 28).astype(np.uint8)

    im = Image.fromarray(base_rgb, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(im)

    # شارة علوية أنيقة (Pill Tag)
    tag_txt = str(episode.get("hook_tag") or "BRAIN CHALLENGE").upper()
    tag_font = _load_bold_font(26)
    tbb = draw.textbbox((0, 0), tag_txt, font=tag_font)
    tw, th = tbb[2] - tbb[0], tbb[3] - tbb[1]
    px1 = (W - (tw + 46)) // 2
    py1 = 152
    draw.rounded_rectangle(
        [px1, py1, px1 + tw + 46, py1 + th + 20],
        radius=22,
        fill=(18, 20, 28, 220),
        outline=(p_rgb[0], p_rgb[1], p_rgb[2], 210),
        width=3,
    )
    draw.text((px1 + 23, py1 + 8), tag_txt, fill=(p_rgb[0], p_rgb[1], p_rgb[2], 255), font=tag_font)

    # العنوان الرئيسي العريض (سطر أول أبيض ناصع، سطر ثانٍ بلون النيون الثانوي/الذهبي)
    headline = str(episode.get("top_headline") or "CAN YOU REVERSE THIS SPIN?").upper()
    h_font = _load_bold_font(54)
    lines = _wrap_pil_lines(headline, h_font, max_w=W - 140, draw=draw)
    cur_y = py1 + th + 42
    for idx, ln in enumerate(lines):
        bb = draw.textbbox((0, 0), ln, font=h_font)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        tx = (W - lw) // 2
        fill_col = (255, 255, 255, 255) if (idx == 0 and len(lines) > 1) else (a_rgb[0], a_rgb[1], a_rgb[2], 255)
        draw.text((tx, cur_y), ln, fill=fill_col, font=h_font)
        cur_y += lh + 16

    # خط فاصل نيون رفيع جداً يعطي طابع استوديو راقٍ
    line_y = cur_y + 12
    draw.line([(W // 2 - 120, line_y), (W // 2 + 120, line_y)], fill=(p_rgb[0], p_rgb[1], p_rgb[2], 140), width=3)

    # تلميح تفاعلي هادئ أسفل منطقة الخدعة (y=1368) وفوق الترجمة
    hint = str(episode.get("focus_hint") or "FOCUS ON THE CENTER").upper()
    hint_font = _load_bold_font(26)
    hbb = draw.textbbox((0, 0), hint, font=hint_font)
    hw = hbb[2] - hbb[0]
    draw.text(((W - hw) // 2, 1368), hint, fill=(195, 205, 220, 215), font=hint_font)

    return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def _lerp_bgr(c1: tuple, c2: tuple, u: float) -> tuple:
    u = max(0.0, min(1.0, float(u)))
    return (
        int(c1[0] + (c2[0] - c1[0]) * u),
        int(c1[1] + (c2[1] - c1[1]) * u),
        int(c1[2] + (c2[2] - c1[2]) * u),
    )


def _ortho_rotate(pts: np.ndarray, ay: float, ax: float) -> tuple:
    """إسقاط متعامد ثلاثي الأبعاد نقي (بدون منظور) لتوليد خدعة ثنائية الاتجاه حقيقية."""
    cy_a, sy_a = math.cos(ay), math.sin(ay)
    cx_a, sx_a = math.cos(ax), math.sin(ax)

    x0, y0, z0 = pts[:, 0], pts[:, 1], pts[:, 2]
    x1 = x0 * cy_a + z0 * sy_a
    z1 = -x0 * sy_a + z0 * cy_a
    y2 = y0 * cx_a - z1 * sx_a
    return x1, y2


def _make_illusion_renderer(episode: dict, roi_size: int, total_dur: float):
    """
    يُنشئ دالة رسم سريعة جداً لإحدى الخدع الثماني بدقة رياضية كاملة على مساحة roi_size×roi_size.
    """
    ill_id = episode["illusion_id"]
    pal = episode["palette"]
    c1 = _rgb_to_bgr(pal["primary_rgb"])
    c2 = _rgb_to_bgr(pal["secondary_rgb"])
    ca = _rgb_to_bgr(pal["accent_rgb"])

    omega = float(episode.get("spin_speed", 1.3))
    tilt_rad = math.radians(float(episode.get("tilt_deg", 16.0)))
    center = roi_size // 2
    R = int(roi_size * 0.40)

    def _to_px(x_arr: np.ndarray, y_arr: np.ndarray) -> tuple:
        px = np.clip(np.rint(center + x_arr * R).astype(np.int32), 6, roi_size - 7)
        py = np.clip(np.rint(center - y_arr * R).astype(np.int32), 6, roi_size - 7)
        return px, py

    # --- 1) Bi-Stable Particle Sphere (NeuraX flagship kinetic depth sphere) ---
    if ill_id == "bistable_particle_sphere":
        n_pts = 560
        idx = np.arange(n_pts, dtype=np.float32)
        y0 = 1.0 - 2.0 * (idx + 0.5) / float(n_pts)
        rad = np.sqrt(np.maximum(0.0, 1.0 - y0 * y0))
        theta = idx * math.pi * (3.0 - math.sqrt(5.0))
        pts = np.stack([np.cos(theta) * rad, y0, np.sin(theta) * rad], axis=1)
        cols = [_lerp_bgr(c1, c2, (float(y) + 1.0) * 0.5) for y in y0]

        def render(t: float) -> np.ndarray:
            canvas = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
            x2d, y2d = _ortho_rotate(pts, omega * t, tilt_rad)
            px, py = _to_px(x2d, y2d)
            for i in range(n_pts):
                cv2.circle(canvas, (int(px[i]), int(py[i])), 5, cols[i], -1, cv2.LINE_AA)
            pulse_r = int(6 + 2 * math.sin(t * 4.5))
            cv2.circle(canvas, (center, center), pulse_r, ca, -1, cv2.LINE_AA)
            return canvas

        return render

    # --- 2) Bi-Stable Neon Double Helix ---
    if ill_id == "double_helix_dna":
        n_s = 120
        u = np.linspace(-1.02, 1.02, n_s, dtype=np.float32)
        ang = u * 2.5 * math.pi
        rad_h = 0.56
        s1 = np.stack([rad_h * np.cos(ang), u, rad_h * np.sin(ang)], axis=1)
        s2 = np.stack([rad_h * np.cos(ang + math.pi), u, rad_h * np.sin(ang + math.pi)], axis=1)
        rung_idx = np.linspace(4, n_s - 5, 22, dtype=np.int32)
        col_rung = _lerp_bgr(c1, c2, 0.5)

        def render(t: float) -> np.ndarray:
            canvas = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
            x1, y1 = _ortho_rotate(s1, omega * 1.15 * t, math.radians(10.0))
            x2, y2 = _ortho_rotate(s2, omega * 1.15 * t, math.radians(10.0))
            px1, py1 = _to_px(x1, y1)
            px2, py2 = _to_px(x2, y2)

            for ri in rung_idx:
                cv2.line(canvas, (int(px1[ri]), int(py1[ri])), (int(px2[ri]), int(py2[ri])), col_rung, 3, cv2.LINE_AA)
            for i in range(n_s):
                cv2.circle(canvas, (int(px1[i]), int(py1[i])), 5, c1, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(px2[i]), int(py2[i])), 5, c2, -1, cv2.LINE_AA)
            cv2.circle(canvas, (center, center), 6, ca, -1, cv2.LINE_AA)
            return canvas

        return render

    # --- 3) Rotating Double Necker Cube (Hypercube Depth Inversion) ---
    if ill_id == "necker_hypercube":
        def _cube_verts(s: float) -> np.ndarray:
            return np.array([
                [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
                [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
            ], dtype=np.float32)

        outer = _cube_verts(0.72)
        inner = _cube_verts(0.36)
        pts = np.vstack([outer, inner])
        edges_box = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        col_strut = _lerp_bgr(c1, c2, 0.5)

        def render(t: float) -> np.ndarray:
            canvas = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
            ax = tilt_rad + math.radians(7.0 * math.sin(0.55 * t))
            x2d, y2d = _ortho_rotate(pts, omega * 0.85 * t, ax)
            px, py = _to_px(x2d, y2d)

            for i in range(8):
                cv2.line(canvas, (int(px[i]), int(py[i])), (int(px[i + 8]), int(py[i + 8])), col_strut, 3, cv2.LINE_AA)
            for a, b in edges_box:
                cv2.line(canvas, (int(px[a]), int(py[a])), (int(px[b]), int(py[b])), c1, 5, cv2.LINE_AA)
                cv2.line(canvas, (int(px[a + 8]), int(py[a + 8])), (int(px[b + 8]), int(py[b + 8])), c2, 4, cv2.LINE_AA)
            for i in range(16):
                col = c1 if i < 8 else c2
                cv2.circle(canvas, (int(px[i]), int(py[i])), 9 if i < 8 else 7, col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (int(px[i]), int(py[i])), 4, (255, 255, 255), -1, cv2.LINE_AA)
            return canvas

        return render

    # --- 4) Interlocking 3D Gyroscope Rings ---
    if ill_id == "gyro_rings":
        n_ring = 96
        th = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False, dtype=np.float32)

        def _make_tilted_ring(rad_r: float, tilt_z: float) -> np.ndarray:
            x = rad_r * np.cos(th)
            y = rad_r * np.sin(th) * math.sin(tilt_z)
            z = rad_r * np.sin(th) * math.cos(tilt_z)
            return np.stack([x, y, z], axis=1)

        r1 = _make_tilted_ring(0.95, math.radians(28.0))
        r2 = _make_tilted_ring(0.76, math.radians(-32.0))
        r3 = _make_tilted_ring(0.56, math.radians(65.0))

        def render(t: float) -> np.ndarray:
            canvas = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
            for pts_r, spd, col in ((r1, 1.0, c1), (r2, -1.25, c2), (r3, 1.5, ca)):
                x2d, y2d = _ortho_rotate(pts_r, omega * spd * t, tilt_rad)
                px, py = _to_px(x2d, y2d)
                poly = np.stack([px, py], axis=1).reshape((-1, 1, 2))
                cv2.polylines(canvas, [poly], True, col, 3, cv2.LINE_AA)
                for i in range(0, n_ring, 4):
                    cv2.circle(canvas, (int(px[i]), int(py[i])), 6, col, -1, cv2.LINE_AA)
            pulse_r = int(9 + 2 * math.sin(t * 5.0))
            cv2.circle(canvas, (center, center), pulse_r, (255, 255, 255), -1, cv2.LINE_AA)
            return canvas

        return render

    # --- 5) Orthographic 3D Torus Vortex ---
    if ill_id == "torus_vortex":
        n_u, n_v = 30, 16
        uu = np.linspace(0.0, 2.0 * math.pi, n_u, endpoint=False, dtype=np.float32)
        vv = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False, dtype=np.float32)
        U, V = np.meshgrid(uu, vv)
        U, V = U.ravel(), V.ravel()
        r_maj, r_min = 0.68, 0.29
        x0 = (r_maj + r_min * np.cos(V)) * np.cos(U)
        y0 = r_min * np.sin(V)
        z0 = (r_maj + r_min * np.cos(V)) * np.sin(U)
        pts = np.stack([x0, y0, z0], axis=1)
        cols = [_lerp_bgr(c1, c2, 0.5 + 0.5 * math.sin(float(v))) for v in V]
        n_tot = len(pts)

        def render(t: float) -> np.ndarray:
            canvas = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
            x2d, y2d = _ortho_rotate(pts, omega * t, math.radians(34.0))
            px, py = _to_px(x2d, y2d)
            for i in range(n_tot):
                cv2.circle(canvas, (int(px[i]), int(py[i])), 5, cols[i], -1, cv2.LINE_AA)
            cv2.circle(canvas, (center, center), 6, ca, -1, cv2.LINE_AA)
            return canvas

        return render

    # --- 6) 3D Lissajous Kinetic Knot ---
    if ill_id == "lissajous_ribbon":
        n_k = 280
        u = np.linspace(0.0, 2.0 * math.pi, n_k, endpoint=False, dtype=np.float32)
        pts = np.stack([
            0.88 * np.sin(2.0 * u),
            0.88 * np.sin(3.0 * u),
            0.88 * np.cos(2.0 * u + 0.65),
        ], axis=1)
        cols = [_lerp_bgr(c1, c2, 0.5 + 0.5 * math.sin(float(val))) for val in u]

        def render(t: float) -> np.ndarray:
            canvas = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
            x2d, y2d = _ortho_rotate(pts, omega * 0.95 * t, tilt_rad)
            px, py = _to_px(x2d, y2d)
            for i in range(n_k):
                j = (i + 1) % n_k
                cv2.line(canvas, (int(px[i]), int(py[i])), (int(px[j]), int(py[j])), cols[i], 5, cv2.LINE_AA)
            # حبات طاقة متحركة على طول العقدة لتقوية الإدراك الحركي
            shift = int((t * 36.0) % n_k)
            for k in range(0, n_k, 14):
                idx_b = (k + shift) % n_k
                cv2.circle(canvas, (int(px[idx_b]), int(py[idx_b])), 8, ca, -1, cv2.LINE_AA)
            return canvas

        return render

    # --- 7) Kinetic Depth Cylinder (Wallach & O'Connell Illusion) ---
    if ill_id == "cylinder_lattice":
        n_rows, n_cols = 18, 28
        ys = np.linspace(-0.90, 0.90, n_rows, dtype=np.float32)
        pts_list, cols_list = [], []
        for r_i, yv in enumerate(ys):
            row_offset = (r_i * 0.22)
            for c_i in range(n_cols):
                a = 2.0 * math.pi * c_i / float(n_cols) + row_offset
                pts_list.append([0.68 * math.cos(a), float(yv), 0.68 * math.sin(a)])
                cols_list.append(_lerp_bgr(c1, c2, r_i / float(max(1, n_rows - 1))))
        pts = np.array(pts_list, dtype=np.float32)
        n_tot = len(pts)

        def render(t: float) -> np.ndarray:
            canvas = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
            x2d, y2d = _ortho_rotate(pts, omega * t, math.radians(16.0))
            px, py = _to_px(x2d, y2d)
            for i in range(n_tot):
                cv2.circle(canvas, (int(px[i]), int(py[i])), 5, cols_list[i], -1, cv2.LINE_AA)
            cv2.circle(canvas, (center, center), 6, ca, -1, cv2.LINE_AA)
            return canvas

        return render

    # --- 8) Motion Aftereffect Spiral (Vectorized Pure NumPy) ---
    yy, xx = np.mgrid[0:roi_size, 0:roi_size].astype(np.float32)
    dx = (xx - center) / float(R)
    dy = (yy - center) / float(R)
    r_grid = np.sqrt(dx * dx + dy * dy)
    theta_grid = np.arctan2(dy, dx)
    mask = np.clip((1.06 - r_grid) * 9.0, 0.0, 1.0).astype(np.float32)[:, :, None]
    log_r = np.log(r_grid + 0.07)
    stop_t = max(8.0, total_dur * 0.72)

    c1_arr = np.array(c1, dtype=np.float32).reshape(1, 1, 3)
    c2_arr = np.array(c2, dtype=np.float32).reshape(1, 1, 3)

    def render_spiral(t: float) -> np.ndarray:
        if t < stop_t:
            wave_val = 0.5 + 0.5 * np.sin(8.0 * theta_grid + 20.0 * log_r - 6.8 * t)
            wave_sharp = np.power(wave_val, 1.6)[:, :, None]
            img = (wave_sharp * c1_arr + (1.0 - wave_sharp) * c2_arr * 0.28) * mask
            canvas = np.clip(img, 0, 255).astype(np.uint8)
            dot_r = int(11 + 2.5 * math.sin(t * 6.0))
            cv2.circle(canvas, (center, center), dot_r + 3, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, (center, center), dot_r, (45, 45, 255), -1, cv2.LINE_AA)
        else:
            # لحظة التوقف لكشف خدعة الحركة اللاحقة (مع نبضة هالة خارجية لطيفة تمنع التجمد التام)
            ring_pattern = 0.5 + 0.5 * np.cos(18.0 * r_grid) * np.cos(10.0 * theta_grid)
            pulse = 0.85 + 0.15 * math.sin((t - stop_t) * 4.5)
            img = (ring_pattern[:, :, None] * c1_arr * 0.55 * pulse) * mask
            canvas = np.clip(img, 0, 255).astype(np.uint8)
            cv2.circle(canvas, (center, center), 10, ca, -1, cv2.LINE_AA)
        return canvas

    return render_spiral


def render_kinetic_illusion_video(episode: dict, total_dur: float, out_mp4: str) -> dict:
    W, H, fps = config.VIDEO_WIDTH, config.VIDEO_HEIGHT, config.FPS
    n_frames = max(fps * 10, int(round(total_dur * fps)))

    roi_size = 840
    x0 = (W - roi_size) // 2
    y0 = 500
    x1, y1 = x0 + roi_size, y0 + roi_size

    base_canvas = _build_base_studio_canvas(episode)
    roi_base = base_canvas[y0:y1, x0:x1].copy()
    bar_bgr = _rgb_to_bgr(episode["palette"]["primary_rgb"])
    render_roi = _make_illusion_renderer(episode, roi_size, total_dur)

    ff_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-an",
        out_mp4,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    sample_every = max(1, n_frames // 20)
    brightness_samples, motion_samples = [], []
    prev_sample_gray = None

    print(
        f"[Render] Generating {n_frames} frames @ {fps}fps ({total_dur:.2f}s) | "
        f"Engine={episode['illusion_id']} | Palette={episode['palette_id']}...",
        flush=True,
    )

    try:
        for fi in range(n_frames):
            t = fi / float(fps)
            roi_raw = render_roi(t)

            # توهّج نيون سينمائي سريع جداً (Downsampled Gaussian Bloom على ROI فقط)
            small = cv2.resize(roi_raw, (roi_size // 4, roi_size // 4), interpolation=cv2.INTER_AREA)
            small_blur = cv2.GaussianBlur(small, (0, 0), sigmaX=6.5)
            bloom = cv2.resize(small_blur, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)
            roi_glow = cv2.addWeighted(roi_raw, 1.0, bloom, 0.85, 0)

            frame = base_canvas.copy()
            frame[y0:y1, x0:x1] = cv2.add(roi_base, roi_glow)

            # شريط تقدّم نيون رفيع أسفل الشاشة
            prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * W)))
            frame[H - 8:H, 0:prog_w] = bar_bgr

            if fi % sample_every == 0:
                g = cv2.cvtColor(cv2.resize(roi_glow, (210, 210)), cv2.COLOR_BGR2GRAY)
                brightness_samples.append(float(np.mean(g)))
                if prev_sample_gray is not None:
                    motion_samples.append(float(np.mean(cv2.absdiff(g, prev_sample_gray))))
                prev_sample_gray = g

            proc.stdin.write(frame.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        err_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg illusion render failed: {err_out[-350:]}")

    avg_b = round(float(np.mean(brightness_samples)) if brightness_samples else 0.0, 2)
    avg_m = round(float(np.mean(motion_samples)) if motion_samples else 0.0, 2)
    print(f"[Render] Completed cleanly | ROI Brightness={avg_b} | ROI Motion={avg_m}", flush=True)

    return {
        "illusion_id": episode["illusion_id"],
        "palette_id": episode["palette_id"],
        "fps": fps,
        "frames": n_frames,
        "avg_roi_brightness": avg_b,
        "avg_roi_motion": avg_m,
    }
