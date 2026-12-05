import math
import os
import re
import shutil
import subprocess
import wave
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import config


def _run_cmd(cmd: list, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def preflight_check() -> dict:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Preflight FAILED: ffmpeg/ffprobe not found.")
    if config.VIDEO_WIDTH % 4 != 0 or config.VIDEO_HEIGHT % 4 != 0:
        raise RuntimeError("Preflight FAILED: video dimensions must be divisible by 4.")
    font = _load_font(48, bold=True)
    info = {
        "ffmpeg": "ok",
        "font": getattr(font, "path", "default"),
        "spec": f"{config.VIDEO_WIDTH}x{config.VIDEO_HEIGHT}@{config.FPS}fps",
        "brand": config.CHANNEL_HANDLE,
        "engine_version": "CortexLab_v2.1_ChromaticGlow_SelfHealing",
    }
    print(f"[Preflight] ALL CHECKS PASSED: {info}")
    return info


# ==============================================================================
# 1. أدوات الألوان المتحولة والإنارة الهالية والتظليل ثلاثي الأبعاد
# ==============================================================================
def _sample_palette_bgr(stops_rgb: list, u: float) -> tuple:
    u = max(0.0, min(1.0, float(u)))
    n = len(stops_rgb)
    if n == 1:
        r, g, b = stops_rgb[0]
        return (int(b), int(g), int(r))
    pos = u * (n - 1)
    idx = min(n - 2, int(math.floor(pos)))
    frac = pos - idx
    c0, c1 = stops_rgb[idx], stops_rgb[idx + 1]
    r = int(round(c0[0] + (c1[0] - c0[0]) * frac))
    g = int(round(c0[1] + (c1[1] - c0[1]) * frac))
    b = int(round(c0[2] + (c1[2] - c0[2]) * frac))
    return (b, g, r)


def _cycle_palette_bgr(stops_rgb: list, u: float, phase_shift: float = 0.0) -> tuple:
    """
    تدوير لوني سلس بنمط مرآوي (Ping-Pong) بدورة طولها 2.0:
    يسمح بتحوّل ألوان الكرات والأشعة مع الزمن دون أي خط فاصل حاد، ويحافظ على الـ Loop.
    """
    val = (float(u) + float(phase_shift)) % 2.0
    if val > 1.0:
        val = 2.0 - val
    return _sample_palette_bgr(stops_rgb, val)


def _sphere_tones(bgr: tuple) -> tuple:
    b, g, r = bgr
    halo = (int(b * 0.36), int(g * 0.36), int(r * 0.36))
    dark = (int(b * 0.48), int(g * 0.48), int(r * 0.48))
    mid = (int(b), int(g), int(r))
    spec = (
        min(255, int(b * 0.38 + 168)),
        min(255, int(g * 0.38 + 168)),
        min(255, int(r * 0.38 + 168)),
    )
    return halo, dark, mid, spec


def _draw_3d_sphere(img: np.ndarray, px: int, py: int, rad: int, tones: tuple, energy: float = 0.0):
    """
    يرسم كرة ثلاثية الأبعاد مضيئة بهالة خاصة بها:
    عند ارتفاع energy (لحظة ارتداد أو رنين) تتوسع الهالة وتشتد إضاءة النواة.
    """
    halo, dark, mid, spec = tones
    if energy > 0.08:
        e = min(1.0, float(energy))
        aura_r = rad + max(2, int(round(3.0 + 5.0 * e)))
        aura_c = (
            min(255, int(mid[0] * (0.38 + 0.42 * e))),
            min(255, int(mid[1] * (0.38 + 0.42 * e))),
            min(255, int(mid[2] * (0.38 + 0.42 * e))),
        )
        cv2.circle(img, (px, py), aura_r, aura_c, -1, cv2.LINE_AA)
    elif rad >= 8:
        cv2.circle(img, (px, py), rad + 2, halo, -1, cv2.LINE_AA)

    cv2.circle(img, (px, py), rad, dark, -1, cv2.LINE_AA)
    cv2.circle(
        img,
        (px - max(1, rad // 7), py - max(1, rad // 7)),
        max(2, int(rad * 0.82)),
        mid,
        -1,
        cv2.LINE_AA,
    )
    core_col = (255, 255, 255) if energy > 0.55 else spec
    cv2.circle(
        img,
        (px - max(1, rad // 3), py - max(1, rad // 3)),
        max(1, int(rad * (0.36 + 0.10 * min(1.0, energy)))),
        core_col,
        -1,
        cv2.LINE_AA,
    )


def _tone_map_additive(accum_f32: np.ndarray, exposure: float = 1.0, tint_bgr: tuple = None) -> np.ndarray:
    """
    تحويل مصفوفة الضوء التراكمي (float32) إلى ألوان ليزرية متوهجة،
    مع دعم تحوّل لوني لطيف ونبض ضوئي حيّ.
    """
    scaled = np.maximum(accum_f32, 0.0) * float(exposure)
    if tint_bgr is not None:
        tb, tg, tr = tint_bgr
        tint = np.array([tb, tg, tr], dtype=np.float32).reshape((1, 1, 3))
        scaled = scaled * tint
    mapped = 1.0 - np.exp(-scaled)
    return np.clip(mapped * 255.0, 0.0, 255.0).astype(np.uint8)


# ==============================================================================
# 2. محرك الصوت الموسيقي التوليدي ومعالج الصوت قبل الدمج (Gate 2 Healer)
# ==============================================================================
_SCALES_MIDI = {
    "c_major_pent": [48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91, 93],
    "d_major_pent": [50, 52, 54, 57, 59, 62, 64, 66, 69, 71, 74, 76, 78, 81, 83, 86, 88, 90, 93, 95],
    "f_lydian_pent": [53, 55, 57, 60, 62, 65, 67, 69, 72, 74, 77, 79, 81, 84, 86, 89, 91, 93, 96, 98],
    "a_minor_pent": [45, 48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91],
    "g_major_pent": [43, 45, 47, 50, 52, 55, 57, 59, 62, 64, 67, 69, 71, 74, 76, 79, 81, 83, 86, 88],
    "e_minor_pent": [40, 43, 45, 47, 50, 52, 55, 57, 59, 62, 64, 67, 69, 71, 74, 76, 79, 81, 83, 86],
}


def _scale_freq(scale_id: str, degree: int) -> float:
    notes = _SCALES_MIDI.get(scale_id, _SCALES_MIDI["c_major_pent"])
    idx = max(0, min(len(notes) - 1, int(degree)))
    return 440.0 * (2.0 ** ((float(notes[idx]) - 69.0) / 12.0))


def _make_note_wave(sr: int, freq: float, instrument: str) -> np.ndarray:
    if instrument == "tactile_pop":
        dur = 0.115
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.0018) * np.exp(-t / 0.024)
        f_sweep = freq * (1.0 + 0.18 * np.exp(-t / 0.009))
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / float(sr)
        sig = (
            0.74 * np.sin(phase)
            + 0.20 * np.sin(phase * 2.0) * np.exp(-t / 0.014)
            + 0.10 * np.sin(phase * 3.12) * np.exp(-t / 0.007)
        ) * env
        return sig.astype(np.float32)

    if instrument == "warm_sub":
        dur = 0.48
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.005) * np.exp(-t / 0.15)
        f0 = max(55.0, min(145.0, freq * 0.25))
        sig = (0.82 * np.sin(2.0 * np.pi * f0 * t) + 0.18 * np.sin(2.0 * np.pi * f0 * 2.0 * t)) * env
        return sig.astype(np.float32)

    if instrument == "crystal_tap":
        dur = 0.14
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.002) * np.exp(-t / 0.032)
        sig = (
            0.76 * np.sin(2.0 * np.pi * freq * t)
            + 0.24 * np.sin(2.0 * np.pi * (freq * 2.52) * t) * np.exp(-t / 0.015)
        ) * env
        return sig.astype(np.float32)

    if instrument == "portal_chime":
        dur = 0.56
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.004)
        shimmer = 1.0 + 0.003 * np.sin(2.0 * np.pi * 6.0 * t)
        sig = (
            0.62 * np.sin(2.0 * np.pi * freq * shimmer * t) * np.exp(-t / 0.20)
            + 0.26 * np.sin(2.0 * np.pi * (freq * 1.5) * t) * np.exp(-t / 0.14)
            + 0.12 * np.sin(2.0 * np.pi * (freq * 3.0) * t) * np.exp(-t / 0.07)
        ) * atk
        return sig.astype(np.float32)

    if instrument == "crystal_bell":
        dur = 0.72
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.003)
        sig = (
            0.66 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.24)
            + 0.22 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t / 0.14)
            + 0.11 * np.sin(2.0 * np.pi * (freq * 2.756) * t) * np.exp(-t / 0.08)
        ) * atk
        return sig.astype(np.float32)

    if instrument == "kalimba":
        dur = 0.64
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.0025)
        pluck = 0.11 * np.sin(2.0 * np.pi * (freq * 6.2) * t) * np.exp(-t / 0.009)
        sig = (
            0.76 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.22)
            + 0.18 * np.sin(2.0 * np.pi * (freq * 2.95) * t) * np.exp(-t / 0.055)
            + pluck
        ) * atk
        return sig.astype(np.float32)

    # Warm acoustic marimba
    dur = 0.56
    n = int(sr * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float32)
    atk = np.minimum(1.0, t / 0.003)
    mallet = 0.09 * np.sin(2.0 * np.pi * (freq * 2.72) * t) * np.exp(-t / 0.008)
    sig = (
        0.78 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.17)
        + 0.18 * np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t / 0.045)
        + 0.06 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t / 0.09)
        + mallet
    ) * atk
    return sig.astype(np.float32)


def _heal_audio_pre_mux(wav_path: str, expected_dur: float) -> dict:
    sr = 44100
    probe = _run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        wav_path,
    ], timeout=30)
    actual_dur = float((probe.stdout or "0").strip() or 0.0)
    healed = []

    if abs(actual_dur - expected_dur) > 0.08:
        fixed_wav = wav_path + ".durfix.wav"
        res = _run_cmd([
            "ffmpeg", "-y", "-i", wav_path,
            "-af", f"apad=whole_dur={expected_dur:.4f},atrim=0:{expected_dur:.4f}",
            "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
            fixed_wav,
        ], timeout=45)
        if res.returncode == 0 and os.path.exists(fixed_wav):
            shutil.move(fixed_wav, wav_path)
            healed.append(f"duration_aligned({actual_dur:.2f}s->{expected_dur:.2f}s)")

    vol_res = _run_cmd([
        "ffmpeg", "-v", "info", "-i", wav_path,
        "-af", "volumedetect", "-f", "null", "-",
    ], timeout=30)
    mean_m = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", vol_res.stderr or "")
    max_m = re.search(r"max_volume:\s*(-?[0-9.]+)\s*dB", vol_res.stderr or "")
    if not mean_m or not max_m:
        raise RuntimeError("Gate 2 FAILED: synthesized audio track is unreadable or silent.")

    mean_db = float(mean_m.group(1))
    max_db = float(max_m.group(1))

    if mean_db < -24.5 or max_db < -7.0 or max_db > -0.3:
        re_wav = wav_path + ".gainfix.wav"
        res = _run_cmd([
            "ffmpeg", "-y", "-i", wav_path,
            "-af", f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=9,alimiter=limit=0.92",
            "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
            re_wav,
        ], timeout=45)
        if res.returncode == 0 and os.path.exists(re_wav):
            shutil.move(re_wav, wav_path)
            healed.append(f"loudness_healed(mean={mean_db}dB,max={max_db}dB)")
            vol2 = _run_cmd([
                "ffmpeg", "-v", "info", "-i", wav_path,
                "-af", "volumedetect", "-f", "null", "-",
            ], timeout=30)
            m2 = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", vol2.stderr or "")
            x2 = re.search(r"max_volume:\s*(-?[0-9.]+)\s*dB", vol2.stderr or "")
            if m2 and x2:
                mean_db, max_db = float(m2.group(1)), float(x2.group(1))

    if mean_db < -28.0:
        raise RuntimeError(f"Gate 2 FAILED: audio remains too quiet after healing ({mean_db}dB).")

    print(
        f"[Scanner Gate 2] Pre-Mux Audio PASSED | mean={mean_db}dB | max={max_db}dB | "
        f"healed={healed or 'none'}",
        flush=True,
    )
    return {"mean_db": mean_db, "max_db": max_db, "audio_healed": healed}


def synthesize_event_audio_wav(
    events: list,
    total_dur: float,
    out_wav: str,
    is_loop: bool = False,
) -> dict:
    sr = 44100
    n_total = max(sr, int(round(total_dur * sr)))
    stereo = np.zeros((n_total, 2), dtype=np.float32)
    cache = {}

    clean_events = []
    seen_buckets = {}
    for ev in events:
        if len(ev) != 5:
            continue
        t_sec, freq, amp, pan, inst = ev
        if not (math.isfinite(t_sec) and math.isfinite(freq) and math.isfinite(amp) and math.isfinite(pan)):
            continue
        if t_sec < 0.0 or t_sec >= total_dur or freq < 35.0 or freq > 6500.0 or amp <= 0.0:
            continue
        bkey = (int(t_sec * 160), round(float(freq), 0), str(inst))
        cnt = seen_buckets.get(bkey, 0)
        if cnt >= 2:
            continue
        seen_buckets[bkey] = cnt + 1
        clean_events.append((float(t_sec), float(freq), float(amp), float(pan), str(inst)))

    if len(clean_events) < 20:
        raise RuntimeError(f"Gate 2 FAILED: insufficient valid musical events ({len(clean_events)}).")

    for t_sec, freq, amp, pan, inst in clean_events:
        key = (round(freq, 1), inst)
        wave_mono = cache.get(key)
        if wave_mono is None:
            wave_mono = _make_note_wave(sr, freq, inst)
            cache[key] = wave_mono

        idx0 = int(round(t_sec * sr))
        pan_c = max(-0.75, min(0.75, pan))
        g_l = amp * math.sqrt(0.5 * (1.0 - pan_c))
        g_r = amp * math.sqrt(0.5 * (1.0 + pan_c))

        wlen = len(wave_mono)
        end_idx = idx0 + wlen
        if end_idx <= n_total:
            stereo[idx0:end_idx, 0] += wave_mono * g_l
            stereo[idx0:end_idx, 1] += wave_mono * g_r
        else:
            first_part = n_total - idx0
            if first_part > 0:
                stereo[idx0:n_total, 0] += wave_mono[:first_part] * g_l
                stereo[idx0:n_total, 1] += wave_mono[:first_part] * g_r
            if is_loop:
                rem = min(wlen - first_part, n_total)
                if rem > 0:
                    stereo[0:rem, 0] += wave_mono[first_part:first_part + rem] * g_l
                    stereo[0:rem, 1] += wave_mono[first_part:first_part + rem] * g_r

    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak < 1e-5:
        raise RuntimeError("Gate 2 FAILED: audio synthesis produced silence.")

    stereo = np.tanh(stereo / max(1.0, peak * 0.42)) * 0.85

    fade_n = min(int(sr * 0.012), n_total // 20)
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        stereo[:fade_n] *= ramp
        stereo[-fade_n:] *= ramp[::-1]

    raw_wav = out_wav + ".raw.wav"
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(raw_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    res = _run_cmd([
        "ffmpeg", "-y", "-i", raw_wav,
        "-af", (
            "highpass=f=38,lowpass=f=12500,"
            "aecho=0.82:0.86:48|82:0.20|0.12,"
            f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=10"
        ),
        "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=60)
    if os.path.exists(raw_wav):
        os.remove(raw_wav)
    if res.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError(f"Audio mastering failed: {res.stderr[-250:]}")

    heal_info = _heal_audio_pre_mux(out_wav, total_dur)
    return {
        "audio_events": len(clean_events),
        "duration_sec": round(total_dur, 2),
        **heal_info,
    }


# ==============================================================================
# 3. القاعدة البصرية النظيفة (أسود نقي #000000 + عنوان متباعد + شارة علمية)
# ==============================================================================
def _build_pure_black_canvas(top_hook: str, science_tag: str = "", accent_rgb: list = None) -> np.ndarray:
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    im = Image.new("RGB", (W, H), (0, 0, 0))
    draw = ImageDraw.Draw(im)

    h_font = _load_font(52, bold=True)
    words = str(top_hook or "Harmonic Physics").split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bb = draw.textbbox((0, 0), test, font=h_font)
        if (bb[2] - bb[0]) <= W - 140 or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    lines = lines[:2]

    cur_y = 205 if len(lines) == 1 else 172
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=h_font)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        draw.text(((W - lw) // 2, cur_y), ln, fill=(246, 249, 255), font=h_font)
        cur_y += lh + 18

    if accent_rgb:
        ar, ag, ab = int(accent_rgb[0]), int(accent_rgb[1]), int(accent_rgb[2])
        line_y = cur_y + 18
        draw.line([(W // 2 - 72, line_y), (W // 2 + 72, line_y)], fill=(ar, ag, ab), width=3)
        cur_y = line_y + 16
    else:
        cur_y += 14

    if science_tag:
        s_font = _load_font(23, bold=False)
        bb = draw.textbbox((0, 0), science_tag, font=s_font)
        sw = bb[2] - bb[0]
        draw.text(((W - sw) // 2, cur_y), science_tag, fill=(142, 158, 182), font=s_font)

    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _overlay_centered_text(
    frame: np.ndarray,
    text: str,
    y: int,
    scale: float = 0.86,
    color: tuple = (225, 235, 248),
    thickness: int = 2,
):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(24, (frame.shape[1] - tw) // 2)
    cv2.putText(frame, text, (x, y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_brand_watermark(canvas: np.ndarray, y: int = 1695):
    _overlay_centered_text(canvas, config.CHANNEL_HANDLE, y, scale=0.66, color=(105, 120, 140), thickness=1)


# ==============================================================================
# 4. المحركات العلمية الجديدة الأربع (تصاعد + ضوء تراكمي + تحوّل ألوان حيّ)
# ==============================================================================

# --- المحرك 1: غرفة البصريات وتجمّع الأشعة (1 -> 10 -> 100 -> 1,000 شعاع + نبض لوني حيّ) ---
def _prepare_optical_caustics_chamber(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "nephroid_mirror")

    cx, cy = 540, 960
    R_px = 410.0
    roi_x0, roi_y0, roi_w, roi_h = 100, 520, 880, 880
    rcx, rcy = cx - roi_x0, cy - roi_y0

    stage_specs = [
        (1, 3.3, 4, 0.95),
        (10, 4.5, 4, 0.42),
        (100, 6.5, 4, 0.14),
        (1000, 12.6, 4, 0.036),
    ]
    hold_end = 1.8

    def _trace_rays(n_rays: int, n_bounces: int) -> tuple:
        if variant == "cardioid_point_source":
            angs = np.array([0.52]) if n_rays == 1 else np.linspace(-1.38, 1.38, n_rays)
            px = np.full(n_rays, -0.996, dtype=np.float64)
            py = np.zeros(n_rays, dtype=np.float64)
            dx = np.cos(angs)
            dy = np.sin(angs)
        elif variant == "dual_laser_cusp":
            if n_rays == 1:
                px = np.array([-0.94], dtype=np.float64)
                py = np.array([-0.34], dtype=np.float64)
                a0 = math.radians(24.0)
                dx, dy = np.array([math.cos(a0)]), np.array([math.sin(a0)])
            else:
                half = n_rays // 2
                y1 = np.linspace(-0.92, 0.92, half)
                y2 = np.linspace(-0.92, 0.92, n_rays - half)
                a1, a2 = math.radians(26.0), math.radians(-26.0)
                x1 = -np.sqrt(np.maximum(0.01, 1.0 - y1 * y1))
                x2 = -np.sqrt(np.maximum(0.01, 1.0 - y2 * y2))
                px = np.concatenate([x1, x2])
                py = np.concatenate([y1, y2])
                dx = np.concatenate([np.full(half, math.cos(a1)), np.full(n_rays - half, math.cos(a2))])
                dy = np.concatenate([np.full(half, math.sin(a1)), np.full(n_rays - half, math.sin(a2))])
        else:
            ys = np.array([-0.46]) if n_rays == 1 else np.linspace(-0.96, 0.96, n_rays)
            px = -np.sqrt(np.maximum(0.005, 1.0 - ys * ys))
            py = ys.astype(np.float64)
            dx = np.ones(n_rays, dtype=np.float64)
            dy = np.zeros(n_rays, dtype=np.float64)

        pts_x = np.zeros((n_bounces + 1, n_rays), dtype=np.float64)
        pts_y = np.zeros((n_bounces + 1, n_rays), dtype=np.float64)
        cum_len = np.zeros((n_bounces + 1, n_rays), dtype=np.float64)
        pts_x[0], pts_y[0] = px, py

        for b in range(n_bounces):
            b_dot = px * dx + py * dy
            c_val = (px * px + py * py) - 1.0
            disc = np.maximum(0.0, b_dot * b_dot - c_val)
            t_hit = np.maximum(1e-4, -b_dot + np.sqrt(disc))
            hx = px + t_hit * dx
            hy = py + t_hit * dy
            h_norm = np.maximum(1e-8, np.sqrt(hx * hx + hy * hy))
            nx, ny = hx / h_norm, hy / h_norm
            px, py = nx, ny
            pts_x[b + 1], pts_y[b + 1] = px, py
            cum_len[b + 1] = cum_len[b] + t_hit

            dn = dx * nx + dy * ny
            dx = dx - 2.0 * dn * nx
            dy = dy - 2.0 * dn * ny
            d_norm = np.maximum(1e-8, np.sqrt(dx * dx + dy * dy))
            dx /= d_norm
            dy /= d_norm

        sx = rcx + pts_x * R_px
        sy = rcy + pts_y * R_px
        return sx, sy, cum_len

    stages = []
    events = []
    cur_t = 0.25
    n_buckets = 6
    bucket_cols = [_cycle_palette_bgr(stops, b / float(n_buckets - 1), 0.0) for b in range(n_buckets)]

    for s_idx, (n_rays, s_dur, n_bounces, gain) in enumerate(stage_specs):
        sx, sy, cum_len = _trace_rays(n_rays, n_bounces)
        max_len = float(np.max(cum_len[-1]))
        t_start = cur_t
        t_end = cur_t + s_dur
        travel_dur = s_dur * 0.92
        speed = max_len / max(0.2, travel_dur)

        buckets = np.floor(np.linspace(0, n_buckets - 1e-4, n_rays)).astype(np.int32)
        stages.append({
            "idx": s_idx,
            "n_rays": n_rays,
            "n_bounces": n_bounces,
            "sx": sx,
            "sy": sy,
            "cum_len": cum_len,
            "max_len": max_len,
            "speed": speed,
            "t_start": t_start,
            "t_end": t_end,
            "gain": gain,
            "buckets": buckets,
        })

        sample_step = max(1, n_rays // 18)
        for r_i in range(0, n_rays, sample_step):
            for b in range(1, n_bounces + 1):
                t_hit = t_start + float(cum_len[b, r_i]) / speed
                if t_hit < t_end - 0.05:
                    deg = min(19, s_idx * 4 + b * 2 + (r_i % 3))
                    pan = max(-0.7, min(0.7, (float(sx[b, r_i]) - rcx) / R_px))
                    amp = 0.30 if n_rays <= 10 else (0.20 if n_rays == 100 else 0.14)
                    events.append((t_hit, _scale_freq(scale_id, deg), amp, pan, inst))
        if s_idx == len(stage_specs) - 1:
            for deg in (2, 5, 7, 10, 12):
                events.append((t_start + travel_dur * 0.88, _scale_freq(scale_id, deg), 0.22, 0.0, "crystal_bell"))
            events.append((t_start + travel_dur * 0.88, _scale_freq(scale_id, 0), 0.28, 0.0, "warm_sub"))

        cur_t = t_end

    T = round(cur_t + hold_end, 2)

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    mirror_bgr = _sample_palette_bgr(stops, 0.25)
    cv2.circle(canvas_base, (cx, cy), int(R_px) + 5, (int(mirror_bgr[0] * 0.35), int(mirror_bgr[1] * 0.35), int(mirror_bgr[2] * 0.35)), 8, cv2.LINE_AA)
    cv2.circle(canvas_base, (cx, cy), int(R_px) + 2, (205, 220, 238), 3, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1695)

    end_prompt = episode["end_prompt"]
    bar_bgr = bucket_cols[0]

    state = {
        "stage_idx": -1,
        "last_s": 0.0,
        "last_t": -1.0,
        "accum": np.zeros((roi_h, roi_w, 3), dtype=np.float32),
    }

    def _ray_pos_at(st: dict, s_val: float) -> tuple:
        cum = st["cum_len"]
        sx, sy = st["sx"], st["sy"]
        n_b = st["n_bounces"]
        px = sx[-1].copy()
        py = sy[-1].copy()
        for b in range(n_b):
            mask = (s_val >= cum[b]) & (s_val <= cum[b + 1])
            if np.any(mask):
                denom = np.maximum(1e-6, cum[b + 1, mask] - cum[b, mask])
                frac = (s_val - cum[b, mask]) / denom
                px[mask] = sx[b, mask] + (sx[b + 1, mask] - sx[b, mask]) * frac
                py[mask] = sy[b, mask] + (sy[b + 1, mask] - sy[b, mask]) * frac
        return px, py

    def _deposit_step(st: dict, s0: float, s1: float):
        if s1 <= s0 + 1e-5:
            return
        cum = st["cum_len"]
        sx, sy = st["sx"], st["sy"]
        n_b = st["n_bounces"]
        buckets = st["buckets"]
        gain = st["gain"]
        thick = 3 if st["n_rays"] == 1 else (2 if st["n_rays"] == 10 else 1)

        # تحوّل لوني تدريجي بين المراحل الأربعة
        stage_shift = st["idx"] * 0.32
        stage_cols = [_cycle_palette_bgr(stops, b / float(n_buckets - 1), stage_shift) for b in range(n_buckets)]

        x_starts, y_starts, x_ends, y_ends, b_ids = [], [], [], [], []
        for b in range(n_b):
            a_lo = np.maximum(s0, cum[b])
            a_hi = np.minimum(s1, cum[b + 1])
            active = a_hi > a_lo + 1e-5
            if not np.any(active):
                continue
            denom = np.maximum(1e-6, cum[b + 1, active] - cum[b, active])
            f0 = (a_lo[active] - cum[b, active]) / denom
            f1 = (a_hi[active] - cum[b, active]) / denom
            xs0 = sx[b, active] + (sx[b + 1, active] - sx[b, active]) * f0
            ys0 = sy[b, active] + (sy[b + 1, active] - sy[b, active]) * f0
            xs1 = sx[b, active] + (sx[b + 1, active] - sx[b, active]) * f1
            ys1 = sy[b, active] + (sy[b + 1, active] - sy[b, active]) * f1
            x_starts.append(xs0)
            y_starts.append(ys0)
            x_ends.append(xs1)
            y_ends.append(ys1)
            b_ids.append(buckets[active])

        if not x_starts:
            return

        xs0_all = np.rint(np.concatenate(x_starts)).astype(np.int32)
        ys0_all = np.rint(np.concatenate(y_starts)).astype(np.int32)
        xs1_all = np.rint(np.concatenate(x_ends)).astype(np.int32)
        ys1_all = np.rint(np.concatenate(y_ends)).astype(np.int32)
        b_all = np.concatenate(b_ids)

        scratch = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
        for bk in range(n_buckets):
            m = b_all == bk
            if not np.any(m):
                continue
            segs = np.stack(
                [
                    np.stack([xs0_all[m], ys0_all[m]], axis=1),
                    np.stack([xs1_all[m], ys1_all[m]], axis=1),
                ],
                axis=1,
            )
            scratch.fill(0)
            cv2.polylines(scratch, list(segs), False, stage_cols[bk], thick, cv2.LINE_AA)
            state["accum"] += (scratch.astype(np.float32) * (gain / 255.0))

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()

        active_st = stages[-1]
        for st in stages:
            if t < st["t_end"]:
                active_st = st
                break

        s_now = max(0.0, min(active_st["max_len"], (t - active_st["t_start"]) * active_st["speed"]))
        non_seq = (fi == 0) or (t < state["last_t"] - 1e-5) or (t - state["last_t"] > 0.12)

        if active_st["idx"] != state["stage_idx"] or non_seq:
            state["accum"].fill(0.0)
            state["stage_idx"] = active_st["idx"]
            state["last_s"] = 0.0
            if s_now > 1e-4:
                n_sub = 6 if active_st["n_rays"] >= 100 else 10
                ds = s_now / float(n_sub)
                for k in range(n_sub):
                    _deposit_step(active_st, k * ds, (k + 1) * ds)
                state["last_s"] = s_now
        else:
            if s_now > state["last_s"] + 1e-5:
                _deposit_step(active_st, state["last_s"], s_now)
                state["last_s"] = s_now

        state["last_t"] = t

        # نبض ضوئي وتنفس لوني لطيف يبقي الأشعة حية ومتألقة حتى في الإطارات الختامية
        pulse_exp = 1.38 + 0.16 * math.sin(t * 3.4)
        tint = (
            1.0 + 0.12 * math.sin(t * 1.9),
            1.0 + 0.10 * math.sin(t * 1.9 + 2.1),
            1.0 + 0.12 * math.sin(t * 1.9 + 4.2),
        )
        caustic_u8 = _tone_map_additive(state["accum"], exposure=pulse_exp, tint_bgr=tint)
        roi_dst = frame[roi_y0:roi_y0 + roi_h, roi_x0:roi_x0 + roi_w]
        frame[roi_y0:roi_y0 + roi_h, roi_x0:roi_x0 + roi_w] = cv2.add(roi_dst, caustic_u8)

        # رؤوس فوتونات مضيئة بهالات صغيرة أثناء حركة الأشعة
        if 0.0 < s_now < active_st["max_len"] - 0.02:
            hx, hy = _ray_pos_at(active_st, s_now)
            step_h = max(1, active_st["n_rays"] // 90)
            rad_h = 8 if active_st["n_rays"] == 1 else (5 if active_st["n_rays"] == 10 else 3)
            head_glow = _cycle_palette_bgr(stops, 0.25, t * 0.45)
            for k in range(0, active_st["n_rays"], step_h):
                pt_h = (int(round(roi_x0 + hx[k])), int(round(roi_y0 + hy[k])))
                cv2.circle(frame, pt_h, rad_h + 4, head_glow, -1, cv2.LINE_AA)
                cv2.circle(frame, pt_h, rad_h, (255, 255, 255), -1, cv2.LINE_AA)

        # وميض طاقة دوّار لطيف على إطار المرآة الدائري
        rim_col = _cycle_palette_bgr(stops, 0.35, t * 0.30)
        cv2.circle(frame, (cx, cy), int(R_px) + 2, rim_col, 3, cv2.LINE_AA)
        arc_start = int((t * 95.0) % 360)
        cv2.ellipse(frame, (cx, cy), (int(R_px) + 3, int(R_px) + 3), 0, arc_start, arc_start + 38, (255, 255, 255), 3, cv2.LINE_AA)

        rays_lbl = f"{active_st['n_rays']:,}"
        _overlay_centered_text(
            frame,
            f"STAGE {active_st['idx'] + 1}/4   |   LIGHT RAYS: {rays_lbl}",
            1485,
            scale=0.84,
            color=(235, 245, 255),
            thickness=2,
        )
        if t >= stages[-1]["t_end"] - 1.2:
            _overlay_centered_text(frame, end_prompt, 1580, scale=0.86, color=(255, 238, 150), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = rim_col
        return frame

    return render_frame, events, T


# --- المحرك 2: تلاقي بؤرتي القطع الناقص (تحوّل لوني لحظة الانعكاس + وميض البؤرة) ---
def _prepare_ellipse_focal_convergence(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "fibonacci_focal_pulse")

    cx, cy = 540, 965
    rx_px, ry_px = 345.0, 445.0
    rx_w, ry_w = rx_px / ry_px, 1.0
    c_w = math.sqrt(max(0.05, ry_w * ry_w - rx_w * rx_w))
    speed = 1.16
    trip_dur = (2.0 * ry_w) / speed

    if variant == "vertical_whisper_dome":
        volleys = [1, 3, 6, 10, 15, 24, 36, 54, 80, 120]
    elif variant == "twin_focus_exchange":
        volleys = [1, 2, 4, 8, 13, 21, 34, 55, 89, 130]
    else:
        volleys = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]

    total_balls = sum(volleys)
    waves = []
    events = []
    t_cursor = 0.35

    for w_idx, count in enumerate(volleys):
        from_bottom = True if variant != "twin_focus_exchange" else (w_idx % 2 == 0)
        f_start_y = -c_w if from_bottom else c_w
        f_end_y = c_w if from_bottom else -c_w

        if count == 1:
            angs = np.array([0.48 if from_bottom else -0.48], dtype=np.float64)
        else:
            angs = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False) + (w_idx * 0.27)

        cos_a = np.cos(angs)
        sin_a = np.sin(angs)
        A = (cos_a * cos_a) / (rx_w * rx_w) + (sin_a * sin_a) / (ry_w * ry_w)
        B = (2.0 * f_start_y * sin_a) / (ry_w * ry_w)
        C = (f_start_y * f_start_y) / (ry_w * ry_w) - 1.0
        disc = np.maximum(0.0, B * B - 4.0 * A * C)
        d1 = (-B + np.sqrt(disc)) / (2.0 * A)

        hx = d1 * cos_a
        hy = f_start_y + d1 * sin_a
        t_wall = t_cursor + (d1 / speed)
        t_converge = t_cursor + trip_dur

        w_u = w_idx / float(max(1, len(volleys) - 1))
        w_col_pre = _cycle_palette_bgr(stops, w_u, 0.0)
        w_col_post = _cycle_palette_bgr(stops, w_u, 0.55)
        ball_cols_pre = [_cycle_palette_bgr(stops, k / float(max(1, count - 1)), 0.0) for k in range(count)]
        ball_cols_post = [_cycle_palette_bgr(stops, k / float(max(1, count - 1)), 0.60) for k in range(count)]

        waves.append({
            "idx": w_idx,
            "count": count,
            "from_bottom": from_bottom,
            "f_start_y": f_start_y,
            "f_end_y": f_end_y,
            "hx": hx,
            "hy": hy,
            "d1": d1,
            "t_start": t_cursor,
            "t_wall": t_wall,
            "t_converge": t_converge,
            "col": w_col_post,
            "tones_pre": _sphere_tones(w_col_pre),
            "tones_post": _sphere_tones(w_col_post),
            "ball_cols_pre": ball_cols_pre,
            "ball_cols_post": ball_cols_post,
        })

        sorted_w = np.sort(t_wall)
        pick_n = min(count, 22)
        pick_idx = np.linspace(0, count - 1, pick_n).astype(np.int32)
        for p_k, bi in enumerate(pick_idx):
            deg = min(19, 3 + w_idx + (p_k % 7))
            pan = max(-0.7, min(0.7, float(hx[bi]) / rx_w))
            amp = 0.26 if count <= 13 else 0.17
            events.append((float(sorted_w[bi]), _scale_freq(scale_id, deg), amp, pan, inst))

        c_deg = min(16, 4 + w_idx)
        events.append((t_converge, _scale_freq(scale_id, c_deg), 0.30, 0.0, "crystal_bell"))
        events.append((t_converge, _scale_freq(scale_id, c_deg + 2), 0.24, 0.0, "crystal_bell"))
        if count >= 21:
            events.append((t_converge, _scale_freq(scale_id, 2), 0.28, 0.0, "warm_sub"))

        gap = 2.45 if w_idx < 3 else (2.15 if w_idx < 7 else 2.05)
        t_cursor += gap

    last_conv = max(w["t_converge"] for w in waves)
    T = round(last_conv + 2.4, 2)
    for deg in (4, 7, 9, 12, 14):
        events.append((last_conv + 0.05, _scale_freq(scale_id, deg), 0.22, 0.0, "crystal_bell"))

    def _w2s(wx: float, wy: float) -> tuple:
        return int(round(cx + wx * ry_px)), int(round(cy - wy * ry_px))

    f1_pt = _w2s(0.0, -c_w)
    f2_pt = _w2s(0.0, c_w)

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    ell_col = _sample_palette_bgr(stops, 0.25)
    cv2.ellipse(canvas_base, (cx, cy), (int(rx_px), int(ry_px)), 0, 0, 360, (int(ell_col[0] * 0.35), int(ell_col[1] * 0.35), int(ell_col[2] * 0.35)), 9, cv2.LINE_AA)
    cv2.ellipse(canvas_base, (cx, cy), (int(rx_px), int(ry_px)), 0, 0, 360, (215, 228, 245), 3, cv2.LINE_AA)

    for fpt, lbl in ((f1_pt, "F1"), (f2_pt, "F2")):
        cv2.circle(canvas_base, fpt, 16, (55, 70, 95), 2, cv2.LINE_AA)
        cv2.circle(canvas_base, fpt, 5, (230, 240, 255), -1, cv2.LINE_AA)
        cv2.putText(canvas_base, lbl, (fpt[0] + 22, fpt[1] + 8), cv2.FONT_HERSHEY_DUPLEX, 0.65, (145, 162, 185), 1, cv2.LINE_AA)

    _draw_brand_watermark(canvas_base, y=1695)
    end_prompt = episode["end_prompt"]
    bar_bgr = _sample_palette_bgr(stops, 0.0)

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        converged_total = 0
        active_wave_count = 0

        # نبض خفيف متبادل حول البؤرتين
        f_pulse = 14 + int(4 * math.sin(t * 4.5))
        f_col = _cycle_palette_bgr(stops, 0.4, t * 0.35)
        cv2.circle(frame, f1_pt, f_pulse, f_col, 2, cv2.LINE_AA)
        cv2.circle(frame, f2_pt, f_pulse, f_col, 2, cv2.LINE_AA)

        for w in waves:
            if t >= w["t_converge"]:
                converged_total += w["count"]
                dt_c = t - w["t_converge"]
                if dt_c < 0.48:
                    f_tgt = f2_pt if w["from_bottom"] else f1_pt
                    fade = max(0.0, 1.0 - dt_c / 0.48)
                    rad_s = int(16 + dt_c * 260.0)
                    col_s = (int(w["col"][0] * fade), int(w["col"][1] * fade), int(w["col"][2] * fade))
                    cv2.circle(frame, f_tgt, rad_s, col_s, 3, cv2.LINE_AA)
                    cv2.circle(frame, f_tgt, max(4, int(rad_s * 0.65)), (int(255 * fade), int(255 * fade), int(255 * fade)), 2, cv2.LINE_AA)
                    if dt_c < 0.14:
                        cv2.circle(frame, f_tgt, 22, (255, 255, 255), -1, cv2.LINE_AA)
                continue

            if t < w["t_start"]:
                continue

            active_wave_count = max(active_wave_count, w["count"])
            s_cur = (t - w["t_start"]) * speed
            d1 = w["d1"]
            hx, hy = w["hx"], w["hy"]
            fy0, fy1 = w["f_start_y"], w["f_end_y"]
            p0_scr = f1_pt if w["from_bottom"] else f2_pt

            before = s_cur <= d1
            px_w = np.empty_like(hx)
            py_w = np.empty_like(hy)

            if np.any(before):
                f = s_cur / np.maximum(1e-6, d1[before])
                px_w[before] = hx[before] * f
                py_w[before] = fy0 + (hy[before] - fy0) * f
            after = ~before
            if np.any(after):
                rem_len = np.maximum(1e-6, 2.0 * ry_w - d1[after])
                f2 = np.clip((s_cur - d1[after]) / rem_len, 0.0, 1.0)
                px_w[after] = hx[after] * (1.0 - f2)
                py_w[after] = hy[after] + (fy1 - hy[after]) * f2

            xs_scr = np.rint(cx + px_w * ry_px).astype(np.int32)
            ys_scr = np.rint(cy - py_w * ry_px).astype(np.int32)
            hx_scr = np.rint(cx + hx * ry_px).astype(np.int32)
            hy_scr = np.rint(cy - hy * ry_px).astype(np.int32)

            col_tr = (
                int(w["col"][0] * (0.58 if w["count"] <= 21 else 0.32)),
                int(w["col"][1] * (0.58 if w["count"] <= 21 else 0.32)),
                int(w["col"][2] * (0.58 if w["count"] <= 21 else 0.32)),
            )
            segs = []
            for k in range(w["count"]):
                if before[k]:
                    segs.append(np.array([p0_scr, (int(xs_scr[k]), int(ys_scr[k]))], dtype=np.int32))
                else:
                    segs.append(np.array([p0_scr, (int(hx_scr[k]), int(hy_scr[k])), (int(xs_scr[k]), int(ys_scr[k]))], dtype=np.int32))
            cv2.polylines(frame, segs, False, col_tr, 2 if w["count"] <= 13 else 1, cv2.LINE_AA)

            # تتحول ألوان الكرات وتتوهج هالتها لحظة ارتدادها عن جدار القطع الناقص!
            rad_b = 10 if w["count"] <= 13 else (7 if w["count"] <= 55 else 5)
            for k in range(w["count"]):
                dt_w = abs(t - float(w["t_wall"][k]))
                energy = max(0.0, 1.0 - dt_w / 0.14) if dt_w < 0.14 else 0.0
                if dt_w < 0.07:
                    cv2.circle(frame, (int(hx_scr[k]), int(hy_scr[k])), 14, w["ball_cols_post"][k], 2, cv2.LINE_AA)
                if rad_b >= 7:
                    tones_k = w["tones_pre"] if before[k] else w["tones_post"]
                    _draw_3d_sphere(frame, int(xs_scr[k]), int(ys_scr[k]), rad_b, tones_k, energy=energy)
                else:
                    bcol = w["ball_cols_pre"][k] if before[k] else w["ball_cols_post"][k]
                    cv2.circle(frame, (int(xs_scr[k]), int(ys_scr[k])), rad_b + 1, bcol, -1, cv2.LINE_AA)
                    cv2.circle(frame, (int(xs_scr[k]), int(ys_scr[k])), max(2, rad_b // 2), (255, 255, 255), -1, cv2.LINE_AA)

        if converged_total >= total_balls:
            pulse = 0.86 + 0.14 * math.sin((t - last_conv) * 7.0)
            win_c = (int(120 * pulse), int(255 * pulse), int(185 * pulse))
            _overlay_centered_text(frame, f"ALL {total_balls} HIT THE EXACT FOCUS!", 1495, scale=0.92, color=win_c, thickness=3)
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.84, color=(235, 245, 255), thickness=2)
        else:
            wave_txt = f"WAVE: {active_wave_count}   |   " if active_wave_count else ""
            _overlay_centered_text(frame, f"{wave_txt}CONVERGED: {converged_total} / {total_balls}", 1500, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = f_col
        return frame

    return render_frame, events, T


# --- المحرك 3: تأثير الفراشة — 60 بندولاً مزدوجاً بألوان متغيرة وهالات مضيئة ---
def _prepare_chaos_butterfly_pendulums(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "lyapunov_cascade")

    fps = config.FPS
    n_frames = int(round(T * fps))
    n_pend = 60
    g = 9.81
    L1 = 1.0

    if variant == "symmetric_split":
        L2_arr = np.full(n_pend, 1.0, dtype=np.float64)
        th1_init = math.radians(171.0)
        th2_init = math.radians(171.0)
        spread_deg = 0.0002
    elif variant == "harmonic_curtain":
        L2_arr = np.linspace(0.9995, 1.0005, n_pend, dtype=np.float64)
        th1_init = math.radians(156.0)
        th2_init = math.radians(142.0)
        spread_deg = 0.0002
    else:
        L2_arr = np.full(n_pend, 1.0, dtype=np.float64)
        th1_init = math.radians(158.0)
        th2_init = math.radians(158.0)
        spread_deg = 0.0002

    def _deriv(th1, w1, th2, w2):
        delta = th1 - th2
        sd = np.sin(delta)
        cd = np.cos(delta)
        den = np.maximum(0.15, 2.0 - cd * cd)
        dw1 = (
            -g * (2.0 * np.sin(th1) - np.sin(th2) * cd)
            - sd * (w2 * w2 * L2_arr + w1 * w1 * L1 * cd)
        ) / (L1 * den)
        dw2 = (
            sd * (2.0 * w1 * w1 * L1 + 2.0 * g * np.cos(th1) + w2 * w2 * L2_arr * cd)
        ) / (L2_arr * den)
        return w1, dw1, w2, dw2

    def _simulate(spread_val_deg: float) -> tuple:
        th1 = th1_init + np.linspace(-0.5, 0.5, n_pend) * math.radians(spread_val_deg)
        th2 = th2_init + np.linspace(-0.5, 0.5, n_pend) * math.radians(spread_val_deg * 0.5)
        w1 = np.zeros(n_pend, dtype=np.float64)
        w2 = np.zeros(n_pend, dtype=np.float64)

        substeps = 4
        dt = (1.0 / float(fps)) / float(substeps)

        x1_hist = np.zeros((n_frames, n_pend), dtype=np.float32)
        y1_hist = np.zeros((n_frames, n_pend), dtype=np.float32)
        x2_hist = np.zeros((n_frames, n_pend), dtype=np.float32)
        y2_hist = np.zeros((n_frames, n_pend), dtype=np.float32)
        chaos_pct = np.zeros(n_frames, dtype=np.float32)

        for fi in range(n_frames):
            x1 = L1 * np.sin(th1)
            y1 = L1 * np.cos(th1)
            x2 = x1 + L2_arr * np.sin(th2)
            y2 = y1 + L2_arr * np.cos(th2)
            x1_hist[fi], y1_hist[fi] = x1, y1
            x2_hist[fi], y2_hist[fi] = x2, y2
            spread_now = float(np.std(x2) + np.std(y2))
            chaos_pct[fi] = min(100.0, (spread_now / 1.45) * 100.0)

            for _ in range(substeps):
                k1 = _deriv(th1, w1, th2, w2)
                k2 = _deriv(th1 + 0.5 * dt * k1[0], w1 + 0.5 * dt * k1[1], th2 + 0.5 * dt * k1[2], w2 + 0.5 * dt * k1[3])
                k3 = _deriv(th1 + 0.5 * dt * k2[0], w1 + 0.5 * dt * k2[1], th2 + 0.5 * dt * k2[2], w2 + 0.5 * dt * k2[3])
                k4 = _deriv(th1 + dt * k3[0], w1 + dt * k3[1], th2 + dt * k3[2], w2 + dt * k3[3])
                th1 += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                w1 += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                th2 += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
                w2 += (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])

        return x1_hist, y1_hist, x2_hist, y2_hist, chaos_pct

    x1_h, y1_h, x2_h, y2_h, chaos_h = _simulate(spread_deg)
    if float(np.max(chaos_h)) < 45.0:
        spread_deg = 0.002
        x1_h, y1_h, x2_h, y2_h, chaos_h = _simulate(spread_deg)

    events = []
    last_band_t = {}
    sample_pends = list(range(0, n_pend, 3))
    for fi in range(1, n_frames - 1):
        t_now = fi / float(fps)
        for p_idx in sample_pends:
            prev_x = float(x2_h[fi - 1, p_idx])
            curr_x = float(x2_h[fi, p_idx])
            if (prev_x <= 0.0 < curr_x) or (prev_x >= 0.0 > curr_x):
                band = p_idx // 5
                if t_now - last_band_t.get(band, -1.0) >= 0.11:
                    last_band_t[band] = t_now
                    deg = min(19, 3 + int((p_idx / float(n_pend)) * 15))
                    pan = max(-0.7, min(0.7, (p_idx / float(n_pend - 1) - 0.5) * 1.2))
                    amp = 0.24 if chaos_h[fi] < 15.0 else 0.16
                    events.append((t_now, _scale_freq(scale_id, deg), amp, pan, inst))

    if len(events) < 35:
        for k in range(40):
            events.append((0.3 + k * (T - 0.8) / 40.0, _scale_freq(scale_id, 4 + (k % 12)), 0.22, 0.0, inst))

    cx, cy = 540, 880
    arm_px = 212.0
    roi_x0, roi_y0, roi_w, roi_h = 60, 420, 960, 960
    rcx, rcy = cx - roi_x0, cy - roi_y0

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    cv2.circle(canvas_base, (cx, cy), int(arm_px * 2.02), (24, 30, 38), 1, cv2.LINE_AA)
    cv2.circle(canvas_base, (cx, cy), 9, (220, 232, 248), -1, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1695)

    end_prompt = episode["end_prompt"]
    trail_state = {
        "last_fi": -1,
        "buf": np.zeros((roi_h, roi_w, 3), dtype=np.float32),
    }

    def render_frame(t: float, fi: int, n_frames_tot: int) -> np.ndarray:
        frame = canvas_base.copy()
        idx = max(0, min(n_frames - 1, fi))
        shift = 0.22 * t
        cols_now = [_cycle_palette_bgr(stops, k / float(n_pend - 1), shift) for k in range(n_pend)]

        if idx == 0 or idx != trail_state["last_fi"] + 1:
            trail_state["buf"].fill(0.0)
            start_i = max(1, idx - 18)
            for j in range(start_i, idx + 1):
                trail_state["buf"] *= 0.86
                p_prev_x = np.rint(rcx + x2_h[j - 1] * arm_px).astype(np.int32)
                p_prev_y = np.rint(rcy + y2_h[j - 1] * arm_px).astype(np.int32)
                p_cur_x = np.rint(rcx + x2_h[j] * arm_px).astype(np.int32)
                p_cur_y = np.rint(rcy + y2_h[j] * arm_px).astype(np.int32)
                tmp = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
                for k in range(n_pend):
                    cv2.line(tmp, (int(p_prev_x[k]), int(p_prev_y[k])), (int(p_cur_x[k]), int(p_cur_y[k])), cols_now[k], 2, cv2.LINE_AA)
                trail_state["buf"] += tmp.astype(np.float32) * (0.48 / 255.0)
        else:
            trail_state["buf"] *= 0.91
            p_prev_x = np.rint(rcx + x2_h[idx - 1] * arm_px).astype(np.int32)
            p_prev_y = np.rint(rcy + y2_h[idx - 1] * arm_px).astype(np.int32)
            p_cur_x = np.rint(rcx + x2_h[idx] * arm_px).astype(np.int32)
            p_cur_y = np.rint(rcy + y2_h[idx] * arm_px).astype(np.int32)
            tmp = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)
            for k in range(n_pend):
                cv2.line(tmp, (int(p_prev_x[k]), int(p_prev_y[k])), (int(p_cur_x[k]), int(p_cur_y[k])), cols_now[k], 2, cv2.LINE_AA)
            trail_state["buf"] += tmp.astype(np.float32) * (0.44 / 255.0)

        trail_state["last_fi"] = idx

        trail_u8 = _tone_map_additive(trail_state["buf"], exposure=1.45)
        roi_dst = frame[roi_y0:roi_y0 + roi_h, roi_x0:roi_x0 + roi_w]
        frame[roi_y0:roi_y0 + roi_h, roi_x0:roi_x0 + roi_w] = cv2.add(roi_dst, trail_u8)

        sx1 = np.rint(cx + x1_h[idx] * arm_px).astype(np.int32)
        sy1 = np.rint(cy + y1_h[idx] * arm_px).astype(np.int32)
        sx2 = np.rint(cx + x2_h[idx] * arm_px).astype(np.int32)
        sy2 = np.rint(cy + y2_h[idx] * arm_px).astype(np.int32)

        for k in range(n_pend):
            c = cols_now[k]
            arm_c = (int(c[0] * 0.58), int(c[1] * 0.58), int(c[2] * 0.58))
            p1 = (int(sx1[k]), int(sy1[k]))
            p2 = (int(sx2[k]), int(sy2[k]))
            cv2.line(frame, (cx, cy), p1, arm_c, 2, cv2.LINE_AA)
            cv2.line(frame, p1, p2, c, 2, cv2.LINE_AA)
            cv2.circle(frame, p2, 8, (int(c[0] * 0.45), int(c[1] * 0.45), int(c[2] * 0.45)), -1, cv2.LINE_AA)
            cv2.circle(frame, p2, 5, c, -1, cv2.LINE_AA)
            cv2.circle(frame, p2, 2, (255, 255, 255), -1, cv2.LINE_AA)

        cv2.circle(frame, (cx, cy), 9, (240, 248, 255), -1, cv2.LINE_AA)

        c_pct = int(round(float(chaos_h[idx])))
        _overlay_centered_text(
            frame,
            f"60 PENDULUMS   |   CHAOS INDEX: {c_pct:02d}%",
            1490,
            scale=0.82,
            color=(230, 242, 255),
            thickness=2,
        )
        if t >= T - 3.6:
            _overlay_centered_text(frame, end_prompt, 1580, scale=0.86, color=(255, 238, 150), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames_tot - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = cols_now[0]
        return frame

    return render_frame, events, T


# --- المحرك 4: حلبة النمو والتصادم المتسارع (تحوّل لون الكرة على كل ارتداد) ---
def _prepare_growth_resonance_arena(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "hex_expanding_core")

    cx, cy = 540, 965
    R_arena = 408.0
    sides = 6 if variant == "hex_expanding_core" else (8 if variant == "octa_resonance_fill" else 0)
    R_in = R_arena * math.cos(math.pi / float(sides)) if sides > 0 else R_arena
    r_start = 18.0
    r_target = R_in * 0.965
    fps = config.FPS
    g_acc = 1180.0

    def _run_growth_sim(dr_step: float) -> tuple:
        x, y = -45.0, -135.0
        vx, vy = 375.0, -120.0
        r = r_start
        substeps = 8
        dt = (1.0 / float(fps)) / float(substeps)
        max_frames = int(42.0 * fps)

        pos_x, pos_y, rads, rot_a = [], [], [], []
        bounces = []
        omega_arena = 0.22 if sides > 0 else 0.0
        last_bounce_t = -1.0

        for fi in range(max_frames):
            t_f = fi / float(fps)
            pos_x.append(x)
            pos_y.append(y)
            rads.append(r)
            rot_a.append(omega_arena * t_f)
            if r >= r_target:
                break

            for sb in range(substeps):
                t_sub = t_f + sb * dt
                vy += g_acc * dt
                x += vx * dt
                y += vy * dt

                hit = False
                if sides == 0:
                    dist = math.hypot(x, y)
                    limit = max(2.0, R_in - r)
                    if dist >= limit and dist > 1e-6:
                        nx, ny = x / dist, y / dist
                        x = nx * (limit - 0.3)
                        y = ny * (limit - 0.3)
                        vn = vx * nx + vy * ny
                        if vn > 0.0:
                            vx -= 2.0 * vn * nx
                            vy -= 2.0 * vn * ny
                            hit = True
                else:
                    rot = omega_arena * t_sub
                    for s in range(sides):
                        ang_n = rot + (2.0 * math.pi * (s + 0.5) / float(sides))
                        nx, ny = math.cos(ang_n), math.sin(ang_n)
                        proj = x * nx + y * ny
                        limit = max(2.0, R_in - r)
                        if proj >= limit:
                            pen = proj - limit + 0.3
                            x -= nx * pen
                            y -= ny * pen
                            vn = vx * nx + vy * ny
                            if vn > 0.0:
                                vx -= 2.0 * vn * nx
                                vy -= 2.0 * vn * ny
                                hit = True

                if hit and (t_sub - last_bounce_t) >= 0.032:
                    last_bounce_t = t_sub
                    spd = math.hypot(vx, vy)
                    target_spd = max(460.0, min(920.0, spd * 1.015))
                    if spd > 1e-4:
                        vx = vx * (target_spd / spd)
                        vy = vy * (target_spd / spd)
                    r = min(r_target, r + dr_step)
                    bounces.append((t_sub, x, y, r))
                    if r >= r_target:
                        x, y = 0.0, 0.0
                        break

        return np.array(pos_x, dtype=np.float32), np.array(pos_y, dtype=np.float32), np.array(rads, dtype=np.float32), np.array(rot_a, dtype=np.float32), bounces

    dr = 2.65
    px_h, py_h, r_h, rot_h, bounces = _run_growth_sim(dr)
    t_fill = len(px_h) / float(fps)
    for _ in range(3):
        if 26.0 <= t_fill <= 32.5 and len(bounces) >= 40:
            break
        dr = max(0.8, min(9.0, dr * (t_fill / 29.0)))
        px_h, py_h, r_h, rot_h, bounces = _run_growth_sim(dr)
        t_fill = len(px_h) / float(fps)

    hold_end = 2.2
    T = round(t_fill + hold_end, 2)

    events = []
    n_b = max(1, len(bounces))
    for i, (tb, bx, by, br) in enumerate(bounces):
        u = i / float(max(1, n_b - 1))
        midi = 48.0 + u * 36.0
        freq = 440.0 * (2.0 ** ((midi - 69.0) / 12.0))
        pan = max(-0.7, min(0.7, bx / R_arena))
        amp = 0.25 + 0.08 * u
        events.append((tb, freq, amp, pan, inst))

    for deg in (5, 7, 9, 12, 14):
        events.append((t_fill, _scale_freq(scale_id, deg), 0.24, 0.0, "crystal_bell"))
    events.append((t_fill, _scale_freq(scale_id, 0), 0.30, 0.0, "warm_sub"))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    _draw_brand_watermark(canvas_base, y=1695)
    end_prompt = episode["end_prompt"]

    def _arena_poly(rot_rad: float) -> np.ndarray:
        pts = [
            (
                int(round(cx + R_arena * math.cos(rot_rad + 2.0 * math.pi * s / float(sides)))),
                int(round(cy + R_arena * math.sin(rot_rad + 2.0 * math.pi * s / float(sides)))),
            )
            for s in range(sides)
        ]
        return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))

    bounce_times = np.array([b[0] for b in bounces], dtype=np.float64) if bounces else np.array([0.0])

    def render_frame(t: float, fi: int, n_frames_tot: int) -> np.ndarray:
        frame = canvas_base.copy()
        idx = min(len(px_h) - 1, max(0, fi))
        b_done = int(np.searchsorted(bounce_times, t, side="right"))
        since_hit = (t - bounce_times[b_done - 1]) if b_done > 0 else 9.9
        just_hit = since_hit < 0.09

        start_echo = max(0, b_done - 50)
        for bi in range(start_echo, b_done):
            _, ebx, eby, ebr = bounces[bi]
            ec = _cycle_palette_bgr(stops, bi * 0.075, t * 0.25)
            age_fade = 0.26 + 0.62 * ((bi - start_echo + 1) / float(max(1, b_done - start_echo)))
            col_e = (int(ec[0] * age_fade), int(ec[1] * age_fade), int(ec[2] * age_fade))
            cv2.circle(frame, (int(round(cx + ebx)), int(round(cy + eby))), int(round(ebr)), col_e, 2, cv2.LINE_AA)

        cur_r = float(r_h[idx])
        fill_u = min(1.0, max(0.0, (cur_r - r_start) / max(1.0, r_target - r_start)))
        cur_col = _cycle_palette_bgr(stops, b_done * 0.09, t * 0.35)
        cur_x = int(round(cx + float(px_h[idx])))
        cur_y = int(round(cy + float(py_h[idx])))
        r_px = max(6, int(round(cur_r)))

        # إنارة وهالة نيون تتوهج لحظة كل ارتداد
        glow_boost = max(0.0, 1.0 - since_hit / 0.14) if just_hit else 0.0
        fill_fac = 0.25 + 0.22 * glow_boost
        cv2.circle(frame, (cur_x, cur_y), r_px, (int(cur_col[0] * fill_fac), int(cur_col[1] * fill_fac), int(cur_col[2] * fill_fac)), -1, cv2.LINE_AA)
        cv2.circle(frame, (cur_x, cur_y), r_px, cur_col, 6 if just_hit else 4, cv2.LINE_AA)
        cv2.circle(frame, (cur_x, cur_y), max(3, r_px - 8), (255, 255, 255), 2, cv2.LINE_AA)

        wall_col = (255, 255, 255) if just_hit else cur_col
        wall_th = 6 if just_hit else 3
        if sides == 0:
            cv2.circle(frame, (cx, cy), int(R_arena), wall_col, wall_th, cv2.LINE_AA)
        else:
            poly = _arena_poly(float(rot_h[idx]))
            cv2.polylines(frame, [poly], True, wall_col, wall_th, cv2.LINE_AA)

        fill_pct = min(100, int(round(fill_u * 100.0)))
        if t >= t_fill:
            pulse = 0.85 + 0.15 * math.sin((t - t_fill) * 7.0)
            win_c = (int(120 * pulse), int(255 * pulse), int(185 * pulse))
            _overlay_centered_text(frame, f"CHAMBER FILLED: 100% ({b_done} HITS)", 1495, scale=0.88, color=win_c, thickness=3)
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.84, color=(235, 245, 255), thickness=2)
        else:
            _overlay_centered_text(frame, f"BOUNCES: {b_done}   |   FILL: {fill_pct:02d}%", 1500, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames_tot - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = cur_col
        return frame

    return render_frame, events, T


# ==============================================================================
# 5. المحركات الستة الأصلية المرقّاة (تحوّل ألوان حيّ وهالات مضيئة وحلقات سلسة)
# ==============================================================================

# --- المحرك 5: الموشور السداسي الكريستالي ثلاثي الأبعاد (397 كرة بألوان متدفقة) ---
def _prepare_harmonic_hex_prism(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "spiral_vortex")

    R_hex = 11
    cx, cy_base = 540, 1145
    scale_x, scale_y = 33.5, 15.8
    max_jump = 375.0
    base_bounces = 12

    pts_x, pts_y, groups = [], [], []
    for q in range(-R_hex, R_hex + 1):
        for r in range(-R_hex, R_hex + 1):
            s = -q - r
            d = max(abs(q), abs(r), abs(s))
            if d > R_hex:
                continue
            wx = (q + 0.5 * r) * 1.05
            wy = (r * 0.8660254) * 1.05
            pts_x.append(wx)
            pts_y.append(wy)

            if variant == "axial_wave":
                grp = int(round((q + R_hex) * 15.0 / float(2 * R_hex)))
            elif variant == "spiral_vortex":
                ang = (math.atan2(wy, wx) + math.pi) / (2.0 * math.pi)
                grp = int(round(d * 0.9 + ang * 6.0)) % 16
            elif variant == "tri_symmetry":
                ang = math.atan2(wy, wx)
                mod = int(round(3.0 * (0.5 + 0.5 * math.cos(3.0 * ang))))
                grp = min(15, d + mod)
            else:
                grp = d
            groups.append(max(0, min(15, grp)))

    bx = np.array(pts_x, dtype=np.float32)
    by = np.array(pts_y, dtype=np.float32)
    bg = np.array(groups, dtype=np.int32)

    order = np.argsort(by)
    bx, by, bg = bx[order], by[order], bg[order]
    base_px = np.rint(cx + bx * scale_x).astype(np.int32)
    base_py = np.rint(cy_base + by * scale_y).astype(np.int32)

    n_groups = 16
    grp_bounces = np.array([base_bounces + g for g in range(n_groups)], dtype=np.float64)
    grp_periods = T / grp_bounces
    n_balls = len(bx)

    active_groups = sorted(set(int(x) for x in bg))
    events = []
    for g in active_groups:
        n_b = int(grp_bounces[g])
        period = T / float(n_b)
        freq = _scale_freq(scale_id, (n_groups - 1 - g) + 2)
        pan = ((g / float(n_groups - 1)) - 0.5) * 0.7
        for m in range(n_b):
            t_hit = m * period
            amp = 0.24 if m > 0 else 0.14
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    hex_r_world = (R_hex + 1.15) * 1.05
    hex_verts_top = [
        (
            int(round(cx + hex_r_world * math.cos(math.radians(60 * k)) * scale_x)),
            int(round(cy_base + hex_r_world * math.sin(math.radians(60 * k)) * scale_y)),
        )
        for k in range(6)
    ]
    poly_top = np.array(hex_verts_top, dtype=np.int32).reshape((-1, 1, 2))

    for dy_s in range(26, 0, -1):
        poly_sh = poly_top.copy()
        poly_sh[:, 0, 1] += dy_s
        sh = int(14 + (26 - dy_s) * 1.1)
        cv2.fillPoly(canvas_base, [poly_sh], (sh + 6, sh + 4, sh))

    cv2.fillPoly(canvas_base, [poly_top], (18, 20, 22))
    for frac in (0.33, 0.66):
        inner_poly = np.array(
            [
                (
                    int(round(cx + hex_r_world * frac * math.cos(math.radians(60 * k)) * scale_x)),
                    int(round(cy_base + hex_r_world * frac * math.sin(math.radians(60 * k)) * scale_y)),
                )
                for k in range(6)
            ],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(canvas_base, [inner_poly], True, (34, 40, 44), 1, cv2.LINE_AA)

    _draw_brand_watermark(canvas_base, y=1450)
    end_prompt = episode["end_prompt"]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        u_g = (t % grp_periods) / grp_periods
        h_g = max_jump * 4.0 * u_g * (1.0 - u_g)

        # تحوّل لوني سلس بدورة كاملة 2.0 (يحافظ على الـ Seamless Loop ويزيل أي خط فاصل)
        color_phase = 2.0 * (t / T)
        grp_bgr = [_cycle_palette_bgr(stops, g / float(n_groups - 1), color_phase) for g in range(n_groups)]
        grp_tones = [_sphere_tones(c) for c in grp_bgr]
        # طاقة إضاءة تشتد عند ملامسة المنصة
        grp_energy = [
            max(0.0, 1.0 - min(u_g[g], 1.0 - u_g[g]) / 0.08)
            for g in range(n_groups)
        ]

        rim_col = grp_bgr[1]
        hit_any = any(grp_energy[g] > 0.35 for g in active_groups)
        if hit_any:
            flash = (min(255, rim_col[0] + 75), min(255, rim_col[1] + 75), min(255, rim_col[2] + 75))
            cv2.polylines(frame, [poly_top], True, flash, 4, cv2.LINE_AA)
        else:
            cv2.polylines(frame, [poly_top], True, rim_col, 3, cv2.LINE_AA)

        py_all = base_py - np.rint(h_g[bg]).astype(np.int32)
        for i in range(n_balls):
            g_id = int(bg[i])
            _draw_3d_sphere(frame, int(base_px[i]), int(py_all[i]), 10, grp_tones[g_id], energy=grp_energy[g_id])

        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = grp_bgr[0]
        return frame

    return render_frame, events, T


# --- المحرك 6: نفق الهندسة الدوّارة المتحوّلة ---
def _prepare_fractal_polygon_dive(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "sacred_spiral")

    if variant == "crystal_polygons":
        specs = [(3, 1, 1.8), (4, 1, 1.9), (5, 2, 2.0), (6, 1, 2.1), (7, 2, 2.2), (8, 3, 2.3), (9, 2, 2.4), (10, 3, 2.5), (12, 5, 2.6)]
        twist_step = math.radians(15.0)
    elif variant == "harmonic_lattice":
        specs = [(4, 1, 1.8), (6, 1, 1.9), (8, 3, 2.0), (10, 3, 2.1), (12, 5, 2.2), (14, 5, 2.3), (16, 5, 2.4), (18, 7, 2.5), (20, 7, 2.6)]
        twist_step = math.radians(18.0)
    else:
        specs = [(5, 2, 1.9), (6, 1, 2.0), (7, 2, 2.1), (9, 4, 2.2), (11, 4, 2.3), (13, 5, 2.4), (16, 7, 2.5), (19, 7, 2.6), (25, 9, 2.8)]
        twist_step = math.radians(12.0)

    n_levels = len(specs)
    zoom_step_dur = 0.50
    flyout_dur = 5.2
    hold_end_dur = 1.4

    levels = []
    events = []
    cur_t = 0.25
    cur_R = 1.0

    for idx, (p, q, draw_dur) in enumerate(specs):
        inner_ratio = max(0.56, min(0.80, math.cos(math.pi * q / float(p)) * 0.96))
        next_R = cur_R * inner_ratio
        rot_off = idx * twist_step
        seq = [(k * q) % p for k in range(p + 1)] if math.gcd(p, q) == 1 else [k % p for k in range(p + 1)]
        angles = [rot_off - math.pi / 2.0 + 2.0 * math.pi * v / float(p) for v in seq]
        verts = [(cur_R * math.cos(a), cur_R * math.sin(a)) for a in angles]
        col_u = idx / float(max(1, n_levels - 1))

        t_start = cur_t
        t_draw_end = cur_t + draw_dur
        dt_edge = draw_dur / float(p)

        for k in range(p):
            t_hit = t_start + (k + 1) * dt_edge
            deg = min(19, idx * 2 + (k % 5))
            events.append((t_hit, _scale_freq(scale_id, deg), 0.26, math.cos(angles[k + 1]) * 0.65, inst))

        cur_t = t_draw_end
        t_zoom_end = cur_t + (zoom_step_dur if idx < n_levels - 1 else 0.35)
        levels.append({
            "idx": idx,
            "p": p,
            "R": cur_R,
            "inner_R": next_R,
            "verts": verts,
            "col_u": col_u,
            "t_start": t_start,
            "t_draw_end": t_draw_end,
            "t_zoom_end": t_zoom_end,
            "dt_edge": dt_edge,
        })
        cur_t = t_zoom_end
        cur_R = next_R

    t_flyout_start = cur_t
    t_flyout_end = t_flyout_start + flyout_dur
    T = round(t_flyout_end + hold_end_dur, 2)
    max_zoom = 1.0 / levels[-1]["R"]

    for i in range(18):
        u = i / 17.0
        events.append((t_flyout_start + u * (flyout_dur * 0.92), _scale_freq(scale_id, 18 - i), 0.26, (u - 0.5) * 0.65, inst))
    for deg in (2, 5, 7, 9):
        events.append((t_flyout_end, _scale_freq(scale_id, deg), 0.24, 0.0, "marimba"))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    _draw_brand_watermark(canvas_base, y=1695)
    cx, cy = 540, 965
    base_px_R = 405.0
    end_prompt = episode["end_prompt"]

    def _smooth(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    def _cam_state(t: float) -> tuple:
        if t < t_flyout_start:
            for lv in levels:
                if t <= lv["t_draw_end"]:
                    return 1.0 / lv["R"], lv["idx"]
                if t <= lv["t_zoom_end"]:
                    u = _smooth((t - lv["t_draw_end"]) / max(1e-5, lv["t_zoom_end"] - lv["t_draw_end"]))
                    z0 = math.log(1.0 / lv["R"])
                    z1 = math.log(1.0 / lv["inner_R"]) if lv["idx"] < n_levels - 1 else z0
                    return math.exp(z0 + (z1 - z0) * u), lv["idx"]
            return max_zoom, n_levels - 1
        if t < t_flyout_end:
            u = _smooth((t - t_flyout_start) / flyout_dur)
            return math.exp(math.log(max_zoom) * (1.0 - u)), n_levels - 1
        return 1.0, n_levels - 1

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        zoom, active_idx = _cam_state(t)
        scale_px = zoom * base_px_R
        cam_rot = 0.20 * t
        cr, sr_a = math.cos(cam_rot), math.sin(cam_rot)
        c_shift = 0.14 * t

        def _xform(wx: float, wy: float) -> tuple:
            rx = wx * cr - wy * sr_a
            ry = wx * sr_a + wy * cr
            return int(round(cx + rx * scale_px)), int(round(cy + ry * scale_px))

        orbs = []
        for lv in levels:
            if t < lv["t_start"]:
                break
            r_scr = lv["R"] * scale_px
            if r_scr < 2.5 or r_scr > 2200.0:
                continue

            col = _cycle_palette_bgr(stops, lv["col_u"], c_shift)
            ring_col = (int(col[0] * 0.46), int(col[1] * 0.46), int(col[2] * 0.46))
            if r_scr <= 1200.0:
                cv2.circle(frame, (cx, cy), int(round(r_scr)), ring_col, 2, cv2.LINE_AA)

            if t >= lv["t_draw_end"]:
                done_e, frac_e = lv["p"], 0.0
            else:
                prog = (t - lv["t_start"]) / lv["dt_edge"]
                done_e = min(lv["p"], int(prog))
                frac_e = prog - done_e

            verts = lv["verts"]
            thick = 3 if r_scr > 160 else (2 if r_scr > 45 else 1)

            for k in range(done_e):
                cv2.line(frame, _xform(*verts[k]), _xform(*verts[k + 1]), col, thick, cv2.LINE_AA)

            if done_e < lv["p"]:
                vx0, vy0 = verts[done_e]
                vx1, vy1 = verts[done_e + 1]
                bx_w = vx0 + (vx1 - vx0) * frac_e
                by_w = vy0 + (vy1 - vy0) * frac_e
                cv2.line(frame, _xform(vx0, vy0), _xform(bx_w, by_w), (255, 255, 255), max(2, thick), cv2.LINE_AA)
                orbs.append((_xform(bx_w, by_w), col))
                orbs.append((_xform(-bx_w, -by_w), col))

        for pos, ocol in orbs:
            cv2.circle(frame, pos, 20, (int(ocol[0] * 0.45), int(ocol[1] * 0.45), int(ocol[2] * 0.45)), -1, cv2.LINE_AA)
            cv2.circle(frame, pos, 13, ocol, -1, cv2.LINE_AA)
            cv2.circle(frame, pos, 7, (255, 255, 255), -1, cv2.LINE_AA)

        lv_now = levels[active_idx]
        z_txt = f"ZOOM x{zoom:,.0f}" if zoom >= 10 else f"ZOOM x{zoom:.1f}"
        _overlay_centered_text(
            frame,
            f"LAYER {active_idx + 1}/{n_levels}   |   SIDES: {lv_now['p']}   |   {z_txt}",
            1495,
            scale=0.70,
            color=(200, 218, 238),
            thickness=2,
        )
        if t >= t_flyout_start + 1.5:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.86, color=(235, 245, 255), thickness=2)

        bar_col = _cycle_palette_bgr(stops, 0.0, c_shift)
        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_col
        return frame

    return render_frame, events, T


# --- المحرك 7: مرآة المعادلة التفاضلية وبوابة الطاقة (تحوّل لون الكرة بعد الارتداد) ---
def _prepare_gravity_portal_mirror(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    variant = episode.get("variant", "fibonacci_pulse")

    H_drop = 3.00
    y_portal = 1.18
    g = 9.81 * 0.54
    x_min, x_max = 0.28, 1.62

    def _slope_and_theta(x_val: float, y_val: float) -> tuple:
        d_h = max(0.05, H_drop - y_val)
        disc = max(0.0, 4.0 * d_h * (H_drop - y_portal) - x_val * x_val)
        u = (2.0 * d_h + math.sqrt(disc)) / max(1e-5, x_val)
        theta = 0.5 * math.atan(1.0 / u)
        return math.tan(theta), theta

    n_grid = 900
    xs_pos = np.linspace(x_min, x_max, n_grid)
    ys_pos = np.zeros(n_grid, dtype=np.float64)
    th_pos = np.zeros(n_grid, dtype=np.float64)
    dx = xs_pos[1] - xs_pos[0]

    for i in range(n_grid - 1):
        x_i, y_i = xs_pos[i], ys_pos[i]
        k1, th_pos[i] = _slope_and_theta(x_i, y_i)
        k2, _ = _slope_and_theta(x_i + 0.5 * dx, y_i + 0.5 * dx * k1)
        k3, _ = _slope_and_theta(x_i + 0.5 * dx, y_i + 0.5 * dx * k2)
        k4, _ = _slope_and_theta(x_i + dx, y_i + dx * k3)
        ys_pos[i + 1] = y_i + (dx / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    _, th_pos[-1] = _slope_and_theta(xs_pos[-1], ys_pos[-1])

    def _mirror_at(x_val: float) -> tuple:
        ax = min(x_max, max(x_min, abs(float(x_val))))
        yf = float(np.interp(ax, xs_pos, ys_pos))
        th = float(np.interp(ax, xs_pos, th_pos))
        return yf, (th if x_val >= 0.0 else -th)

    if variant == "symmetric_waves":
        volleys = [2, 4, 6, 10, 14, 20, 24]
    elif variant == "mirror_cascade":
        volleys = [2, 4, 8, 12, 16, 22, 26]
    else:
        volleys = [2, 3, 5, 8, 13, 21, 28]

    total_orbs = sum(volleys)
    orbs = []
    events = []
    t_cursor = 0.28
    orb_idx = 0

    for v_idx, count in enumerate(volleys):
        half_l = count // 2
        half_r = count - half_l
        left_xs = np.linspace(-1.55, -0.38, half_l) if half_l > 0 else np.array([])
        right_xs = np.linspace(0.38, 1.55, half_r) if half_r > 0 else np.array([])

        seq_xs = []
        for k in range(max(len(left_xs), len(right_xs))):
            if k < len(right_xs):
                seq_xs.append(float(right_xs[k]))
            if k < len(left_xs):
                seq_xs.append(float(left_xs[len(left_xs) - 1 - k]))

        stagger = 0.14 if count <= 6 else (0.105 if count <= 14 else 0.085)
        for j, x0 in enumerate(seq_xs):
            t_rel = t_cursor + j * stagger
            yf, th = _mirror_at(x0)
            t_fall = math.sqrt(2.0 * (H_drop - yf) / g)
            v0 = g * t_fall
            vx = -v0 * math.sin(2.0 * th)
            vy = v0 * math.cos(2.0 * th)
            t_fly = abs(x0) / max(1e-5, abs(vx))
            t_bounce = t_rel + t_fall
            t_absorb = t_bounce + t_fly

            u_o = orb_idx / float(max(1, total_orbs - 1))
            col_pre = _cycle_palette_bgr(stops, u_o, 0.0)
            col_post = _cycle_palette_bgr(stops, u_o, 0.65)
            orbs.append({
                "x0": x0,
                "yf": yf,
                "vx": vx,
                "vy": vy,
                "t_rel": t_rel,
                "t_bounce": t_bounce,
                "t_absorb": t_absorb,
                "col_pre": col_pre,
                "col_post": col_post,
                "tones_pre": _sphere_tones(col_pre),
                "tones_post": _sphere_tones(col_post),
            })

            pan_x = max(-0.7, min(0.7, x0 / 1.6))
            events.append((t_bounce, _scale_freq(scale_id, 2 + (orb_idx % 8)), 0.24, pan_x, "tactile_pop"))
            events.append((t_absorb, _scale_freq(scale_id, 7 + (orb_idx % 12)), 0.26, 0.0, "portal_chime"))
            orb_idx += 1

        gap = 2.65 if v_idx < 2 else (2.40 if v_idx < 4 else 2.15)
        t_cursor += count * stagger + gap

    last_t = max(o["t_absorb"] for o in orbs)
    absorb_times = np.sort(np.array([o["t_absorb"] for o in orbs], dtype=np.float64))
    T = round(last_t + 2.3, 2)

    for deg in (5, 7, 9, 12, 14):
        events.append((last_t + 0.04, _scale_freq(scale_id, deg), 0.25, 0.0, "crystal_bell"))
    events.append((last_t + 0.04, _scale_freq(scale_id, 0), 0.28, 0.0, "warm_sub"))

    cx = 540
    mirror_base_py = 1365
    px_per_m = 266.0

    def _w2s(wx: float, wy: float) -> tuple:
        return int(round(cx + wx * px_per_m)), int(round(mirror_base_py - wy * px_per_m))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    _draw_brand_watermark(canvas_base, y=1695)

    _, y_drop_px = _w2s(0.0, H_drop)
    cv2.line(canvas_base, (95, y_drop_px), (985, y_drop_px), (48, 60, 78), 2, cv2.LINE_AA)

    mirror_col = _sample_palette_bgr(stops, 0.22)
    mirror_glow = (int(mirror_col[0] * 0.42), int(mirror_col[1] * 0.42), int(mirror_col[2] * 0.42))
    for sign in (-1.0, 1.0):
        pts_c = np.array([_w2s(sign * xs_pos[i], ys_pos[i]) for i in range(0, n_grid, 8)], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas_base, [pts_c], False, mirror_glow, 12, cv2.LINE_AA)
        cv2.polylines(canvas_base, [pts_c], False, mirror_col, 4, cv2.LINE_AA)

    px_p, py_p = _w2s(0.0, y_portal)
    end_prompt = episode["end_prompt"]

    def _orb_xy(o: dict, t_q: float) -> tuple:
        if t_q <= o["t_bounce"]:
            dt = t_q - o["t_rel"]
            return o["x0"], H_drop - 0.5 * g * dt * dt
        dt = t_q - o["t_bounce"]
        return o["x0"] + o["vx"] * dt, o["yf"] + o["vy"] * dt - 0.5 * g * dt * dt

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        absorbed = int(np.searchsorted(absorb_times, t, side="right"))
        charge_pct = int(round((absorbed / float(total_orbs)) * 100.0))
        since_hit = (t - absorb_times[absorbed - 1]) if absorbed > 0 else 9.9

        portal_col = _cycle_palette_bgr(stops, 0.65, t * 0.28)
        r_ring = 48 + int(6 * math.sin(t * 4.2))
        cv2.circle(frame, (px_p, py_p), r_ring + 14, (int(portal_col[0] * 0.30), int(portal_col[1] * 0.30), int(portal_col[2] * 0.30)), 2, cv2.LINE_AA)
        sweep_deg = int(round(360.0 * (absorbed / float(total_orbs))))
        cv2.ellipse(frame, (px_p, py_p), (r_ring, r_ring), -90, 0, max(4, sweep_deg), portal_col, 5, cv2.LINE_AA)
        core_r = 10 + int(18 * (absorbed / float(total_orbs)))
        cv2.circle(frame, (px_p, py_p), core_r, (255, 255, 255) if since_hit < 0.09 else portal_col, -1, cv2.LINE_AA)

        if since_hit < 0.24:
            sh_r = int(r_ring + since_hit * 210.0)
            fade = max(0.0, 1.0 - since_hit / 0.24)
            sh_c = (int(portal_col[0] * fade), int(portal_col[1] * fade), int(portal_col[2] * fade))
            cv2.circle(frame, (px_p, py_p), sh_r, sh_c, 3, cv2.LINE_AA)

        for o in orbs:
            if t < o["t_rel"] or t > o["t_absorb"]:
                continue
            bounced = t >= o["t_bounce"]
            cur_col = o["col_post"] if bounced else o["col_pre"]
            prev_pt = None
            for step in range(9, -1, -1):
                tq = t - step * 0.022
                if tq < o["t_rel"]:
                    continue
                pt = _w2s(*_orb_xy(o, tq))
                if prev_pt is not None:
                    fade = (10 - step) / 10.0
                    tc = (int(cur_col[0] * fade * 0.85), int(cur_col[1] * fade * 0.85), int(cur_col[2] * fade * 0.85))
                    cv2.line(frame, prev_pt, pt, tc, max(1, int(4 * fade)), cv2.LINE_AA)
                prev_pt = pt

            px, py = _w2s(*_orb_xy(o, t))
            dt_b = t - o["t_bounce"]
            energy = max(0.0, 1.0 - dt_b / 0.16) if 0.0 <= dt_b <= 0.16 else 0.0
            _draw_3d_sphere(frame, px, py, 10, o["tones_post"] if bounced else o["tones_pre"], energy=energy)

            if 0.0 <= dt_b <= 0.14:
                bpx, bpy = _w2s(o["x0"], o["yf"])
                cv2.circle(frame, (bpx, bpy), 20, o["col_post"], 2, cv2.LINE_AA)

        if absorbed >= total_orbs:
            pulse = 0.85 + 0.15 * math.sin((t - last_t) * 7.0)
            win_col = (int(120 * pulse), int(255 * pulse), int(185 * pulse))
            _overlay_centered_text(frame, "PORTAL CHARGED: 100%", 1505, scale=1.08, color=win_col, thickness=3)
            _overlay_centered_text(frame, end_prompt, 1590, scale=0.84, color=(235, 245, 255), thickness=2)
        else:
            _overlay_centered_text(frame, f"PORTAL CHARGE: {charge_pct}%  ({absorbed}/{total_orbs})", 1510, scale=0.92, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = portal_col
        return frame

    return render_frame, events, T


# --- المحرك 8: مدارات الكوكبات المضيئة (ألوان متدفقة وهالة رنين) ---
def _prepare_orbital_constellation_web(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "dual_beam_web")

    n_orbits = 24
    base_laps = 8
    cx, cy = 540, 965
    radii = np.linspace(68.0, 420.0, n_orbits)
    y_squash = 0.78 if variant == "elliptic_constellation" else 1.0
    laps = np.array([base_laps + (n_orbits - 1 - k) for k in range(n_orbits)], dtype=np.float64)

    base_cols = [_sample_palette_bgr(stops, k / float(n_orbits - 1)) for k in range(n_orbits)]

    events = []
    for k in range(n_orbits):
        n_hits = int(laps[k] * 2)
        period = T / float(n_hits)
        freq = _scale_freq(scale_id, (n_orbits - 1 - k) % 19)
        pan = ((k / float(n_orbits - 1)) - 0.5) * 0.65
        for m in range(n_hits):
            t_hit = m * period
            amp = 0.19 if m > 0 else 0.11
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    for k in range(0, n_orbits, 2):
        c = base_cols[k]
        cv2.ellipse(
            canvas_base,
            (cx, cy),
            (int(round(radii[k])), int(round(radii[k] * y_squash))),
            0, 0, 360,
            (int(c[0] * 0.20), int(c[1] * 0.20), int(c[2] * 0.20)),
            1,
            cv2.LINE_AA,
        )
    ry_max = int(round(radii[-1] * y_squash)) + 16
    cv2.line(canvas_base, (cx, cy - ry_max), (cx, cy + ry_max), (55, 70, 90), 2, cv2.LINE_AA)
    if variant == "quad_gate_mandala":
        rx_max = int(round(radii[-1])) + 16
        cv2.line(canvas_base, (cx - rx_max, cy), (cx + rx_max, cy), (40, 52, 68), 1, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1695)

    end_prompt = episode["end_prompt"]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        phases = (t * laps / T) % 1.0
        angs = -math.pi / 2.0 + 2.0 * math.pi * phases
        xs = np.rint(cx + radii * np.cos(angs)).astype(np.int32)
        ys = np.rint(cy + radii * y_squash * np.sin(angs)).astype(np.int32)

        color_phase = 2.0 * (t / T)
        cols = [_cycle_palette_bgr(stops, k / float(n_orbits - 1), color_phase) for k in range(n_orbits)]
        tones = [_sphere_tones(c) for c in cols]

        for k in range(n_orbits - 1):
            d_ang = abs((angs[k] - angs[k + 1] + math.pi) % (2.0 * math.pi) - math.pi)
            if d_ang < 0.58:
                strength = 1.0 - (d_ang / 0.58)
                c = cols[k]
                lc = (int(c[0] * strength * 0.95), int(c[1] * strength * 0.95), int(c[2] * strength * 0.95))
                cv2.line(frame, (int(xs[k]), int(ys[k])), (int(xs[k + 1]), int(ys[k + 1])), lc, 2, cv2.LINE_AA)
            if k < n_orbits - 2:
                d_ang2 = abs((angs[k] - angs[k + 2] + math.pi) % (2.0 * math.pi) - math.pi)
                if d_ang2 < 0.36:
                    s2 = 1.0 - (d_ang2 / 0.36)
                    c2 = cols[k + 1]
                    lc2 = (int(c2[0] * s2 * 0.62), int(c2[1] * s2 * 0.62), int(c2[2] * s2 * 0.62))
                    cv2.line(frame, (int(xs[k]), int(ys[k])), (int(xs[k + 2]), int(ys[k + 2])), lc2, 1, cv2.LINE_AA)

        gate_hot = False
        for k in range(n_orbits):
            p_mod = (phases[k] * 2.0) % 1.0
            dist_gate = min(p_mod, 1.0 - p_mod)
            energy = max(0.0, 1.0 - dist_gate / 0.055) if dist_gate < 0.055 else 0.0
            if energy > 0.25:
                gate_hot = True
                cv2.circle(frame, (int(xs[k]), int(ys[k])), 17, cols[k], 2, cv2.LINE_AA)
            _draw_3d_sphere(frame, int(xs[k]), int(ys[k]), 9, tones[k], energy=energy)

        if gate_hot:
            cv2.line(frame, (cx, cy - ry_max), (cx, cy + ry_max), (200, 235, 255), 3, cv2.LINE_AA)

        pct = int(round((t / T) * 100.0))
        _overlay_centered_text(frame, f"24 ORBITS   |   CYCLE: {pct:02d}%", 1500, scale=0.76, color=(200, 220, 240), thickness=2)
        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = cols[0]
        return frame

    return render_frame, events, T


# --- المحرك 9: شريط اللولب المزدوج ثلاثي الأبعاد (توهّج حيوي متحوّل الألوان) ---
def _prepare_harmonic_dna_ribbon(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "twin_helix")

    n_pairs = 24
    base_cycles = 8
    cx = 540
    ys = np.linspace(465.0, 1405.0, n_pairs)
    amps_x = np.linspace(265.0, 390.0, n_pairs) if variant != "crystalline_spine" else np.full(n_pairs, 345.0)
    cycles = np.array([base_cycles + k for k in range(n_pairs)], dtype=np.float64)
    phase_b = math.pi if variant != "counter_braid" else (math.pi * 0.5)

    events = []
    for k in range(n_pairs):
        n_cross = int(cycles[k] * 2)
        freq = _scale_freq(scale_id, (n_pairs - 1 - k) % 19)
        pan = ((k / float(n_pairs - 1)) - 0.5) * 0.65
        for m in range(n_cross):
            t_hit = m * (T / float(n_cross))
            amp = 0.20 if m > 0 else 0.11
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    cv2.line(canvas_base, (cx, 445), (cx, 1425), (45, 58, 76), 2, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1695)

    end_prompt = episode["end_prompt"]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        ang_a = 2.0 * math.pi * cycles * (t / T)
        ang_b = ang_a + phase_b

        xa = cx + amps_x * np.sin(ang_a)
        za = np.cos(ang_a)
        xb = cx + amps_x * np.sin(ang_b)
        zb = np.cos(ang_b)

        color_phase = 2.0 * (t / T)
        cols_a = [_cycle_palette_bgr(stops, k / float(n_pairs - 1), color_phase) for k in range(n_pairs)]
        cols_b = [_cycle_palette_bgr(stops, 1.0 - (k / float(n_pairs - 1)), color_phase) for k in range(n_pairs)]
        tones_a = [_sphere_tones(c) for c in cols_a]
        tones_b = [_sphere_tones(c) for c in cols_b]

        pts_a = np.stack([np.rint(xa).astype(np.int32), np.rint(ys).astype(np.int32)], axis=1).reshape((-1, 1, 2))
        pts_b = np.stack([np.rint(xb).astype(np.int32), np.rint(ys).astype(np.int32)], axis=1).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts_a], False, (65, 92, 112), 2, cv2.LINE_AA)
        cv2.polylines(frame, [pts_b], False, (80, 68, 112), 2, cv2.LINE_AA)

        beam_flash = False
        for k in range(n_pairs):
            yk = int(round(ys[k]))
            xak, xbk = int(round(xa[k])), int(round(xb[k]))
            mid_c = (
                int((cols_a[k][0] + cols_b[k][0]) * 0.34),
                int((cols_a[k][1] + cols_b[k][1]) * 0.34),
                int((cols_a[k][2] + cols_b[k][2]) * 0.34),
            )
            cv2.line(frame, (xak, yk), (xbk, yk), mid_c, 2, cv2.LINE_AA)

            ra = max(8, int(round(12.5 + 3.5 * za[k])))
            rb = max(8, int(round(12.5 + 3.5 * zb[k])))
            ea = max(0.0, 1.0 - abs(xak - cx) / 18.0) if abs(xak - cx) <= 18 else 0.0
            eb = max(0.0, 1.0 - abs(xbk - cx) / 18.0) if abs(xbk - cx) <= 18 else 0.0

            if ea > 0.35:
                beam_flash = True
                cv2.circle(frame, (cx, yk), ra + 8, cols_a[k], 2, cv2.LINE_AA)

            if za[k] <= zb[k]:
                _draw_3d_sphere(frame, xak, yk, ra, tones_a[k], energy=ea)
                _draw_3d_sphere(frame, xbk, yk, rb, tones_b[k], energy=eb)
            else:
                _draw_3d_sphere(frame, xbk, yk, rb, tones_b[k], energy=eb)
                _draw_3d_sphere(frame, xak, yk, ra, tones_a[k], energy=ea)

        if beam_flash:
            cv2.line(frame, (cx, 445), (cx, 1425), (210, 240, 255), 3, cv2.LINE_AA)

        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1565, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = cols_a[0]
        return frame

    return render_frame, events, T


# --- المحرك 10: حجرة الرنين المضلّعة (أزهار متوهجة بألوان متجددة) ---
def _prepare_quantum_bounce_chamber(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "octa_chamber")

    sides = 6 if variant == "hex_chamber" else (10 if variant == "deca_chamber" else 8)
    n_balls = 14
    base_cycles = 6
    cx, cy = 540, 965
    R_chamber = 398.0

    angles = np.array([math.pi * k / float(n_balls) for k in range(n_balls)], dtype=np.float64)
    cycles = np.array([base_cycles + k for k in range(n_balls)], dtype=np.float64)

    events = []
    for k in range(n_balls):
        n_hits = int(cycles[k] * 2)
        freq = _scale_freq(scale_id, (n_balls - 1 - k) + 3)
        pan = math.cos(angles[k]) * 0.65
        for m in range(n_hits):
            t_hit = m * (T / float(n_hits))
            amp = 0.22 if m > 0 else 0.13
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], episode["science_tag"], accent_rgb=stops[1])
    for k in range(n_balls):
        dx = int(round(R_chamber * math.cos(angles[k])))
        dy = int(round(R_chamber * math.sin(angles[k])))
        cv2.line(canvas_base, (cx - dx, cy - dy), (cx + dx, cy + dy), (24, 28, 36), 1, cv2.LINE_AA)
    cv2.circle(canvas_base, (cx, cy), int(R_chamber), (50, 62, 78), 2, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1695)

    end_prompt = episode["end_prompt"]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()

        color_phase = 2.0 * (t / T)
        cols = [_cycle_palette_bgr(stops, k / float(n_balls - 1), color_phase) for k in range(n_balls)]
        tones = [_sphere_tones(c) for c in cols]

        rot = 2.0 * math.pi * (t / T)
        poly_pts = np.array(
            [
                (
                    int(round(cx + (R_chamber + 18) * math.cos(rot + 2.0 * math.pi * s / float(sides)))),
                    int(round(cy + (R_chamber + 18) * math.sin(rot + 2.0 * math.pi * s / float(sides)))),
                )
                for s in range(sides)
            ],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(frame, [poly_pts], True, cols[2], 3, cv2.LINE_AA)

        s_vals = np.cos(2.0 * math.pi * cycles * (t / T))
        xs = np.rint(cx + R_chamber * s_vals * np.cos(angles)).astype(np.int32)
        ys = np.rint(cy + R_chamber * s_vals * np.sin(angles)).astype(np.int32)

        for k in range(n_balls):
            nxt = (k + 1) % n_balls
            c = cols[k]
            lc = (int(c[0] * 0.72), int(c[1] * 0.72), int(c[2] * 0.72))
            cv2.line(frame, (int(xs[k]), int(ys[k])), (int(xs[nxt]), int(ys[nxt])), lc, 2, cv2.LINE_AA)

        wall_hit = False
        for k in range(n_balls):
            av = abs(s_vals[k])
            energy = max(0.0, (av - 0.92) / 0.08) if av > 0.92 else 0.0
            if av > 0.975:
                wall_hit = True
                cv2.circle(frame, (int(xs[k]), int(ys[k])), 22, cols[k], 2, cv2.LINE_AA)
            _draw_3d_sphere(frame, int(xs[k]), int(ys[k]), 12, tones[k], energy=energy)

        if wall_hit:
            cv2.circle(frame, (cx, cy), int(R_chamber), (200, 235, 255), 3, cv2.LINE_AA)

        pct = int(round((t / T) * 100.0))
        _overlay_centered_text(frame, f"{n_balls} HARMONIC CHORDS   |   SYNC: {pct:02d}%", 1500, scale=0.74, color=(200, 220, 240), thickness=2)
        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.84, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = cols[0]
        return frame

    return render_frame, events, T


# ==============================================================================
# 6. بوابات السكانر والمعالجة الذاتية قبل التركيب النهائي (Gates 1 & 3)
# ==============================================================================
def _probe_and_heal_before_render(render_frame, total_dur: float, n_frames: int) -> dict:
    W, H, fps = config.VIDEO_WIDTH, config.VIDEO_HEIGHT, config.FPS
    probe_ts = [total_dur * 0.15, total_dur * 0.50, total_dur * 0.85]
    roi_means, hdr_means = [], []

    for pt in probe_ts:
        fi = min(n_frames - 1, max(1, int(round(pt * fps))))
        frm = render_frame(pt, fi, n_frames)
        if frm is None or frm.shape != (H, W, 3) or frm.dtype != np.uint8:
            raise RuntimeError("Scanner Gate 1 FAILED: invalid probe frame shape or dtype.")
        hdr = cv2.cvtColor(frm[155:390, 60:1020], cv2.COLOR_BGR2GRAY)
        roi = cv2.cvtColor(frm[420:1460, 60:1020], cv2.COLOR_BGR2GRAY)
        hdr_means.append(float(np.mean(hdr)))
        roi_means.append(float(np.mean(roi)))

    t_m1 = total_dur * 0.50
    t_m2 = min(total_dur - 0.2, t_m1 + 0.50)
    f1 = render_frame(t_m1, int(round(t_m1 * fps)), n_frames)
    f2 = render_frame(t_m2, int(round(t_m2 * fps)), n_frames)
    g1 = cv2.cvtColor(cv2.resize(f1[440:1440, 80:1000], (200, 220)), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cv2.resize(f2[440:1440, 80:1000], (200, 220)), cv2.COLOR_BGR2GRAY)
    probe_motion = float(np.mean(cv2.absdiff(g1, g2)))

    avg_hdr = float(np.mean(hdr_means))
    avg_roi = float(np.mean(roi_means))

    if avg_hdr < 1.8:
        raise RuntimeError(f"Scanner Gate 1 FAILED: header text missing/unreadable ({avg_hdr:.2f}).")
    if probe_motion < 0.20:
        raise RuntimeError(f"Scanner Gate 1 FAILED: simulation shows no motion ({probe_motion:.2f}).")

    auto_gain = 1.0
    if avg_roi < 4.5:
        auto_gain = min(1.45, max(1.12, 6.0 / max(1.0, avg_roi)))
    elif avg_roi > 148.0:
        auto_gain = 0.80

    print(
        f"[Scanner Gate 1] Pre-Flight 3-Frame Probe PASSED | hdr={avg_hdr:.2f} | "
        f"roi_b={avg_roi:.2f} | motion={probe_motion:.2f} | auto_gain={auto_gain:.2f}",
        flush=True,
    )
    return {
        "probe_header_b": round(avg_hdr, 2),
        "probe_roi_b": round(avg_roi, 2),
        "probe_motion": round(probe_motion, 2),
        "auto_gain": round(auto_gain, 2),
    }


def _pre_mux_visual_integrity_check(visual_mp4: str, avg_b: float, avg_m: float, blank_hits: int) -> dict:
    """بوابة فحص الفيديو الخام قبل التركيب النهائي مع الصوت (Gate 3 — بلا إنذارات كاذبة)."""
    if not os.path.exists(visual_mp4) or os.path.getsize(visual_mp4) < 300_000:
        raise RuntimeError("Scanner Gate 3 FAILED: raw visual MP4 missing or too small.")
    if blank_hits > 1:
        raise RuntimeError(f"Scanner Gate 3 FAILED: detected {blank_hits} blank/black sample frames.")
    if avg_b < 2.0:
        raise RuntimeError(f"Scanner Gate 3 FAILED: rendered ROI too dark ({avg_b}).")
    if avg_m < config.MIN_ROI_MOTION:
        raise RuntimeError(f"Scanner Gate 3 FAILED: rendered motion too low ({avg_m}).")

    # حظر التجمّد الحقيقي فقط (> 6.0 ثوانٍ كاملة) وتفادي الإنذار الكاذب على وقفات النهاية الفنية
    max_allowed_freeze = max(6.0, float(config.MAX_FREEZE_SEC))
    frz_res = _run_cmd([
        "ffmpeg", "-v", "info", "-i", visual_mp4,
        "-vf", f"crop=960:1040:60:420,freezedetect=n=0.000015:d={max_allowed_freeze}",
        "-an", "-f", "null", "-",
    ], timeout=60)
    freeze_durs = [float(x) for x in re.findall(r"freeze_duration:\s*([0-9.]+)", frz_res.stderr or "")]
    if freeze_durs and max(freeze_durs) > max_allowed_freeze:
        raise RuntimeError(f"Scanner Gate 3 FAILED: frozen central region ({max(freeze_durs):.2f}s).")

    print(
        f"[Scanner Gate 3] Pre-Mux Visual Integrity PASSED | brightness={avg_b} | "
        f"motion={avg_m} | blanks={blank_hits}",
        flush=True,
    )
    return {"blank_samples": blank_hits, "max_freeze_sec": max(freeze_durs) if freeze_durs else 0.0}


# ==============================================================================
# 7. المنسّق الرئيسي للتصيير (10 محركات + توهّج نيون مزدوج + 3 بوابات قبل الدمج)
# ==============================================================================
def build_simulation_video_and_audio(episode: dict, work_dir: str) -> tuple:
    engine_id = episode["engine_id"]
    builders = {
        "optical_caustics_chamber": _prepare_optical_caustics_chamber,
        "ellipse_focal_convergence": _prepare_ellipse_focal_convergence,
        "chaos_butterfly_pendulums": _prepare_chaos_butterfly_pendulums,
        "growth_resonance_arena": _prepare_growth_resonance_arena,
        "harmonic_hex_prism": _prepare_harmonic_hex_prism,
        "fractal_polygon_dive": _prepare_fractal_polygon_dive,
        "gravity_portal_mirror": _prepare_gravity_portal_mirror,
        "orbital_constellation_web": _prepare_orbital_constellation_web,
        "harmonic_dna_ribbon": _prepare_harmonic_dna_ribbon,
        "quantum_bounce_chamber": _prepare_quantum_bounce_chamber,
    }
    if engine_id not in builders:
        raise ValueError(f"Unknown simulation engine '{engine_id}'.")

    render_frame, audio_events, total_dur = builders[engine_id](episode)

    if not (config.MIN_DURATION <= total_dur <= config.MAX_DURATION):
        raise RuntimeError(f"Gate 1 FAILED: duration {total_dur}s outside [{config.MIN_DURATION}, {config.MAX_DURATION}].")

    W, H, fps = config.VIDEO_WIDTH, config.VIDEO_HEIGHT, config.FPS
    n_frames = max(fps * 15, int(round(total_dur * fps)))

    probe_info = _probe_and_heal_before_render(render_frame, total_dur, n_frames)
    auto_gain = float(probe_info["auto_gain"])

    audio_wav = os.path.join(work_dir, "sim_audio_master.wav")
    audio_stats = synthesize_event_audio_wav(
        events=audio_events,
        total_dur=total_dur,
        out_wav=audio_wav,
        is_loop=bool(episode.get("is_loop", False)),
    )

    visual_mp4 = os.path.join(work_dir, "sim_visual_60fps.mp4")
    ff_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-an",
        visual_mp4,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    sample_every = max(1, n_frames // 24)
    brightness_samples, motion_samples = [], []
    blank_hits = 0
    prev_gray = None

    print(
        f"[Render] Rendering {n_frames} frames @ {fps}fps ({total_dur:.2f}s) | "
        f"Engine={engine_id} ({episode.get('variant')}) | Palette={episode['palette_id']}...",
        flush=True,
    )

    try:
        for fi in range(n_frames):
            t = fi / float(fps)
            frame = render_frame(t, fi, n_frames)

            # توهّج نيون مزدوج الطبقة (هالة مركّزة + هالة محيطية ناعمة) فوق #000000
            roi = frame[410:1475, 40:1040]
            small = cv2.resize(roi, (250, 266), interpolation=cv2.INTER_AREA)
            blur_tight = cv2.GaussianBlur(small, (0, 0), sigmaX=3.2)
            blur_wide = cv2.GaussianBlur(small, (0, 0), sigmaX=9.0)
            bloom_small = cv2.addWeighted(blur_tight, 0.65, blur_wide, 0.50, 0)
            bloom = cv2.resize(bloom_small, (1000, 1065), interpolation=cv2.INTER_LINEAR)
            if abs(auto_gain - 1.0) > 0.02:
                frame[410:1475, 40:1040] = cv2.addWeighted(roi, auto_gain, bloom, 0.54 * auto_gain, 0)
            else:
                frame[410:1475, 40:1040] = cv2.addWeighted(roi, 1.0, bloom, 0.54, 0)

            if fi % sample_every == 0:
                g = cv2.cvtColor(cv2.resize(frame[460:1420, 100:980], (200, 220)), cv2.COLOR_BGR2GRAY)
                b_val = float(np.mean(g))
                brightness_samples.append(b_val)
                if b_val < 0.8 and fi > fps:
                    blank_hits += 1
                if prev_gray is not None:
                    motion_samples.append(float(np.mean(cv2.absdiff(g, prev_gray))))
                prev_gray = g

            proc.stdin.write(frame.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        err_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg render failed: {err_out[-350:]}")

    avg_b = round(float(np.mean(brightness_samples)) if brightness_samples else 0.0, 2)
    avg_m = round(float(np.mean(motion_samples)) if motion_samples else 0.0, 2)

    vis_check = _pre_mux_visual_integrity_check(visual_mp4, avg_b, avg_m, blank_hits)

    render_stats = {
        "engine_id": engine_id,
        "variant": episode.get("variant"),
        "palette_id": episode["palette_id"],
        "fps": fps,
        "frames": n_frames,
        "duration_sec": total_dur,
        "avg_roi_brightness": avg_b,
        "avg_roi_motion": avg_m,
        "audio_events": audio_stats["audio_events"],
        "probe_info": probe_info,
        "audio_healed": audio_stats.get("audio_healed", []),
        "pre_mux_visual": vis_check,
    }
    return visual_mp4, audio_wav, total_dur, render_stats
