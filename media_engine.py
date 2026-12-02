import math
import os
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
        "mode": "100%_local_procedural_physics_and_audio",
    }
    print(f"[Preflight] ALL CHECKS PASSED: {info}")
    return info


# ==============================================================================
# 1. أدوات الألوان ثلاثية الأبعاد (Gradient + Shaded 3D Sphere Palette)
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


def _sphere_tones(bgr: tuple) -> tuple:
    b, g, r = bgr
    dark = (int(b * 0.48), int(g * 0.48), int(r * 0.48))
    mid = (int(b), int(g), int(r))
    spec = (
        min(255, int(b * 0.45 + 150)),
        min(255, int(g * 0.45 + 150)),
        min(255, int(r * 0.45 + 150)),
    )
    return dark, mid, spec


def _draw_3d_sphere(img: np.ndarray, px: int, py: int, rad: int, tones: tuple):
    dark, mid, spec = tones
    cv2.circle(img, (px, py), rad, dark, -1, cv2.LINE_AA)
    cv2.circle(img, (px - max(1, rad // 7), py - max(1, rad // 7)), max(2, int(rad * 0.80)), mid, -1, cv2.LINE_AA)
    cv2.circle(img, (px - max(1, rad // 3), py - max(1, rad // 3)), max(1, int(rad * 0.34)), spec, -1, cv2.LINE_AA)


# ==============================================================================
# 2. محرك الصوت الموسيقي التوليدي (Marimba / Kalimba / Crystal Bell / Swish)
# ==============================================================================
_SCALES_MIDI = {
    "c_major_pent": [48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91, 93, 96],
    "d_major_pent": [50, 52, 54, 57, 59, 62, 64, 66, 69, 71, 74, 76, 78, 81, 83, 86, 88, 90, 93, 95, 98],
    "f_lydian_pent": [53, 55, 57, 60, 62, 65, 67, 69, 72, 74, 77, 79, 81, 84, 86, 89, 91, 93, 96],
    "a_minor_pent": [45, 48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91],
}


def _midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0))


def _scale_freq(scale_id: str, degree: int) -> float:
    notes = _SCALES_MIDI.get(scale_id, _SCALES_MIDI["c_major_pent"])
    idx = max(0, min(len(notes) - 1, int(degree)))
    return _midi_to_hz(notes[idx])


def _make_note_wave(sr: int, freq: float, instrument: str, rng: np.random.Generator) -> np.ndarray:
    if instrument == "woodblock":
        dur = 0.085
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.minimum(1.0, t / 0.0025) * np.exp(-t / 0.018)
        f_sweep = freq * (1.0 + 0.22 * np.exp(-t / 0.010))
        phase = 2.0 * np.pi * np.cumsum(f_sweep) / float(sr)
        sig = (0.78 * np.sin(phase) + 0.22 * np.sin(phase * 2.48)) * env
        return sig.astype(np.float32)

    if instrument == "swish_chime":
        dur = 0.42
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        # Soft airy basketball net swish
        noise = rng.standard_normal(n).astype(np.float32)
        swish_env = np.sin(np.pi * np.clip(t / 0.095, 0.0, 1.0)) ** 2
        swish = np.convolve(noise * swish_env, np.ones(7, dtype=np.float32) / 7.0, mode="same") * 0.24
        # Crisp bright chime on score
        bell_env = np.minimum(1.0, t / 0.003) * np.exp(-t / 0.14)
        chime = (
            0.72 * np.sin(2.0 * np.pi * freq * t)
            + 0.28 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t / 0.07)
        ) * bell_env
        return (swish + chime * 0.72).astype(np.float32)

    if instrument == "crystal_bell":
        dur = 0.72
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.003)
        sig = (
            0.66 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.24)
            + 0.22 * np.sin(2.0 * np.pi * (freq * 2.0) * t) * np.exp(-t / 0.14)
            + 0.11 * np.sin(2.0 * np.pi * (freq * 2.756) * t) * np.exp(-t / 0.08)
            + 0.05 * np.sin(2.0 * np.pi * (freq * 4.0) * t) * np.exp(-t / 0.04)
        ) * atk
        return sig.astype(np.float32)

    if instrument == "kalimba":
        dur = 0.65
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        atk = np.minimum(1.0, t / 0.0025)
        pluck = 0.12 * np.sin(2.0 * np.pi * (freq * 6.2) * t) * np.exp(-t / 0.009)
        sig = (
            0.76 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.22)
            + 0.18 * np.sin(2.0 * np.pi * (freq * 2.95) * t) * np.exp(-t / 0.055)
            + pluck
        ) * atk
        return sig.astype(np.float32)

    # Default: warm wooden marimba (ball.overflow signature sound)
    dur = 0.58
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


def synthesize_event_audio_wav(
    events: list,
    total_dur: float,
    out_wav: str,
    seed: int,
    is_loop: bool = False,
) -> dict:
    """
    يجمع كل الأحداث الصوتية [(t_sec, freq_hz, amp, pan, instrument), ...] في ملف ستيريو نقي
    متزامن بالميلّي ثانية مع الحركة، ثم يمرره عبر Reverb دافئ ومعايرة -14 LUFS.
    """
    sr = 44100
    n_total = max(sr, int(round(total_dur * sr)))
    stereo = np.zeros((n_total, 2), dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    cache = {}

    for ev in events:
        t_sec, freq, amp, pan, inst = ev
        if t_sec < 0.0 or t_sec >= total_dur:
            continue
        key = (round(float(freq), 1), str(inst))
        if key not in cache or inst == "swish_chime":
            wave_mono = _make_note_wave(sr, float(freq), str(inst), rng)
            if inst != "swish_chime":
                cache[key] = wave_mono
        else:
            wave_mono = cache[key]

        idx0 = int(round(float(t_sec) * sr))
        pan_c = max(-0.75, min(0.75, float(pan)))
        g_l = float(amp) * math.sqrt(0.5 * (1.0 - pan_c))
        g_r = float(amp) * math.sqrt(0.5 * (1.0 + pan_c))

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
                rem = wlen - first_part
                rem = min(rem, n_total)
                if rem > 0:
                    stereo[0:rem, 0] += wave_mono[first_part:first_part + rem] * g_l
                    stereo[0:rem, 1] += wave_mono[first_part:first_part + rem] * g_r

    # Soft studio saturation لمنع أي clipping حتى عند تزامن 16 نغمة في لحظة الاصطفاف
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak < 1e-5:
        raise RuntimeError("Audio synthesis produced silence (0 audible events).")

    stereo = np.tanh(stereo / max(1.0, peak * 0.42)) * 0.85

    # Micro-fade لطيف 12ms عند الحافتين لمنع أي نقرة كهربائية عند إعادة الحلقة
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
            "highpass=f=38,lowpass=f=12000,"
            "aecho=0.82:0.86:48|82:0.22|0.14,"
            f"loudnorm=I={config.TARGET_LUFS}:TP=-1.5:LRA=10"
        ),
        "-ar", str(sr), "-ac", "2", "-c:a", "pcm_s16le",
        out_wav,
    ], timeout=60)
    if os.path.exists(raw_wav):
        os.remove(raw_wav)
    if res.returncode != 0 or not os.path.exists(out_wav):
        raise RuntimeError(f"Audio mastering failed: {res.stderr[-250:]}")

    return {"audio_events": len(events), "duration_sec": round(total_dur, 2)}


# ==============================================================================
# 3. القاعدة البصرية النظيفة (خلفية سوداء نقية + عنوان أبيض أنيق + علامة مائية خفيفة)
# ==============================================================================
def _build_minimal_canvas(top_hook: str, subtitle_badge: str = "") -> np.ndarray:
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    # خلفية داكنة نقية جداً (#05050B) بأسلوب ball.overflow و Mellometry
    base = np.zeros((H, W, 3), dtype=np.uint8)
    base[:, :, 0] = 11  # B
    base[:, :, 1] = 6   # G
    base[:, :, 2] = 6   # R

    im = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB)).convert("RGBA")
    draw = ImageDraw.Draw(im)

    # عنوان علوي أبيض ناصع بسيط جداً (سطر واحد أو سطران كحد أقصى)
    h_font = _load_font(54, bold=True)
    words = str(top_hook or "Wait for them to line up again").split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bb = draw.textbbox((0, 0), test, font=h_font)
        if (bb[2] - bb[0]) <= W - 130 or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    lines = lines[:2]

    cur_y = 225 if len(lines) == 1 else 195
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=h_font)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        draw.text(((W - lw) // 2, cur_y), ln, fill=(246, 248, 255, 255), font=h_font)
        cur_y += lh + 16

    if subtitle_badge:
        s_font = _load_font(28, bold=False)
        bb = draw.textbbox((0, 0), subtitle_badge, font=s_font)
        sw = bb[2] - bb[0]
        draw.text(((W - sw) // 2, cur_y + 10), subtitle_badge, fill=(145, 155, 180, 210), font=s_font)

    return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def _overlay_centered_text(frame: np.ndarray, text: str, y: int, scale: float = 0.95, color: tuple = (210, 220, 235), thickness: int = 2):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(20, (frame.shape[1] - tw) // 2)
    cv2.putText(frame, text, (x, y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


# ==============================================================================
# 4. المحركات الفيزيائية والرياضية الخمسة (60 FPS حقيقية + صوت متزامن بالميلّي ثانية)
# ==============================================================================

# --- المحرك 1: قرص 721 كرة ثلاثية الأبعاد بالإيقاعات المتعددة (نمط ball.overflow) ---
def _prepare_polyrhythm_platter(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]

    n_rings = 16  # k = 0..15 -> 1 + 6*(1+...+15) = 721 spheres
    base_bounces = 14
    cx, cy_platter = 540, 1140
    rx_max, ry_max = 408.0, 178.0
    max_jump_px = 385.0

    # بناء إحداثيات 721 كرة وفرزها مرة واحدة من الخلف للأمام (Z-sort)
    balls_x, balls_y, balls_ring = [], [], []
    for k in range(n_rings):
        if k == 0:
            balls_x.append(0.0)
            balls_y.append(0.0)
            balls_ring.append(0)
        else:
            count_k = 6 * k
            r_frac = k / float(n_rings - 1)
            for j in range(count_k):
                ang = (2.0 * math.pi * j / float(count_k)) + (k * 0.17)
                balls_x.append(r_frac * math.cos(ang))
                balls_y.append(r_frac * math.sin(ang))
                balls_ring.append(k)

    bx = np.array(balls_x, dtype=np.float32)
    by = np.array(balls_y, dtype=np.float32)
    br = np.array(balls_ring, dtype=np.int32)

    order = np.argsort(by)  # الخلف أولاً (by صغير) ثم الأمام (by كبير)
    bx, by, br = bx[order], by[order], br[order]
    base_px = np.rint(cx + bx * rx_max).astype(np.int32)
    base_py = np.rint(cy_platter + by * ry_max).astype(np.int32)

    ring_tones = [_sphere_tones(_sample_palette_bgr(stops, k / float(n_rings - 1))) for k in range(n_rings)]
    ring_bgr = [_sample_palette_bgr(stops, k / float(n_rings - 1)) for k in range(n_rings)]
    ring_bounces = np.array([base_bounces + k for k in range(n_rings)], dtype=np.float64)
    ring_periods = T / ring_bounces
    n_balls = len(bx)

    # توليد النغمات الموسيقية بالثانية الدقيقة لكل ارتطام لكل حلقة
    events = []
    for k in range(n_rings):
        n_b = int(ring_bounces[k])
        period = T / float(n_b)
        freq = _scale_freq(scale_id, (n_rings - 1 - k) + 2)  # المركز أعلى نغمة، الأطراف أدفأ
        pan = ((k / float(n_rings - 1)) - 0.5) * 0.7
        for m in range(n_b):
            t_hit = m * period
            amp = 0.24 if m > 0 else 0.16  # ضبط حجم الصوت عند الاصطفاف الجماعي في t=0
            events.append((t_hit, freq, amp, pan, inst))

    # بناء الخلفية مع القرص الدائري ثلاثي الأبعاد والحافة الفضية والعلامة المائية المحفورة
    canvas_base = _build_minimal_canvas(episode["top_hook"])
    # ظل أسفل القرص
    cv2.ellipse(canvas_base, (cx, cy_platter + 34), (int(rx_max + 26), int(ry_max + 20)), 0, 0, 360, (4, 4, 8), -1, cv2.LINE_AA)
    # السماكة الجانبية ثلاثية الأبعاد للقرص
    for dy_rim in range(22, 0, -1):
        shade = int(26 + (22 - dy_rim) * 1.4)
        cv2.ellipse(canvas_base, (cx, cy_platter + dy_rim), (int(rx_max + 22), int(ry_max + 15)), 0, 0, 360, (shade + 8, shade + 2, shade), -1, cv2.LINE_AA)
    # السطح العلوي الداكن للقرص
    cv2.ellipse(canvas_base, (cx, cy_platter), (int(rx_max + 20), int(ry_max + 13)), 0, 0, 360, (24, 21, 20), -1, cv2.LINE_AA)
    # الحلقات المحفورة الخفيفة على القرص
    for k in range(2, n_rings, 2):
        rf = k / float(n_rings - 1)
        cv2.ellipse(canvas_base, (cx, cy_platter), (int(rx_max * rf), int(ry_max * rf)), 0, 0, 360, (36, 33, 32), 1, cv2.LINE_AA)
    # إطار فضي لامع للقرص
    cv2.ellipse(canvas_base, (cx, cy_platter), (int(rx_max + 20), int(ry_max + 13)), 0, 0, 360, (125, 130, 145), 3, cv2.LINE_AA)
    # حفر معرّف القناة بأناقة أسفل الحافة الأمامية للقرص
    cv2.putText(
        canvas_base,
        config.CHANNEL_HANDLE,
        (cx - 102, cy_platter + int(ry_max) + 56),
        cv2.FONT_HERSHEY_DUPLEX,
        0.72,
        (110, 118, 135),
        1,
        cv2.LINE_AA,
    )

    end_prompt = episode["end_prompt"]
    bar_bgr = ring_bgr[0]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        # حساب ارتفاع كل حلقة بفيزياء الجاذبية القطعية المتكافئة h(u) = 4*u*(1-u)
        u_rings = (t % ring_periods) / ring_periods
        h_rings = max_jump_px * 4.0 * u_rings * (1.0 - u_rings)

        # وميض ضوئي ناعم على القرص لحظة هبوط أي حلقة
        for k in range(1, n_rings):
            if u_rings[k] < 0.08 or u_rings[k] > 0.96:
                rf = k / float(n_rings - 1)
                col = ring_bgr[k]
                flash_col = (int(col[0] * 0.45), int(col[1] * 0.45), int(col[2] * 0.45))
                cv2.ellipse(frame, (cx, cy_platter), (int(rx_max * rf), int(ry_max * rf)), 0, 0, 360, flash_col, 2, cv2.LINE_AA)

        py_all = base_py - np.rint(h_rings[br]).astype(np.int32)
        for i in range(n_balls):
            _draw_3d_sphere(frame, int(base_px[i]), int(py_all[i]), 9, ring_tones[br[i]])

        # رسالة تفاعل هادئة في آخر 3.2 ثوانٍ عند لحظة الاصطفاف
        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1575, scale=0.88, color=(235, 240, 250), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 2: النجوم المتداخلة مع التكبير اللانهائي والانسحاب (نمط Mellometry) ---
def _prepare_nested_stars_zoom(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]

    # 10 أزواج أولية نسبياً (gcd(p, q) == 1) لرسم 10 نجوم متصلة ومتداخلة بدقة هندسية
    star_specs = [
        (5, 2, 2.0),
        (7, 3, 2.1),
        (8, 3, 2.2),
        (11, 4, 2.3),
        (13, 5, 2.4),
        (17, 7, 2.5),
        (23, 9, 2.6),
        (31, 12, 2.7),
        (43, 17, 2.8),
        (61, 24, 3.0),
    ]
    n_levels = len(star_specs)
    zoom_step_dur = 0.52
    flyout_dur = 5.4
    hold_end_dur = 1.4

    levels = []
    events = []
    cur_t = 0.25
    cur_R = 1.0

    for idx, (p, q, draw_dur) in enumerate(star_specs):
        inner_ratio = math.cos(math.pi * q / float(p))
        next_R = cur_R * inner_ratio * 0.95
        angles = [-math.pi / 2.0 + 2.0 * math.pi * ((k * q) % p) / float(p) for k in range(p + 1)]
        verts = [(cur_R * math.cos(a), cur_R * math.sin(a)) for a in angles]
        col_bgr = _sample_palette_bgr(stops, idx / float(max(1, n_levels - 1)))

        t_start = cur_t
        t_draw_end = cur_t + draw_dur
        dt_edge = draw_dur / float(p)

        # نغمة موسيقية متصاعدة عند كل ضلع/ارتداد على الدائرة
        for k in range(p):
            t_hit = t_start + (k + 1) * dt_edge
            deg = min(19, idx * 2 + (k % 5))
            freq = _scale_freq(scale_id, deg)
            vx_norm = math.cos(angles[k + 1])
            amp = 0.30 if p <= 17 else 0.20
            events.append((t_hit, freq, amp, vx_norm * 0.65, inst))

        cur_t = t_draw_end
        t_zoom_end = cur_t + (zoom_step_dur if idx < n_levels - 1 else 0.35)
        levels.append({
            "idx": idx,
            "p": p,
            "q": q,
            "R": cur_R,
            "inner_R": next_R,
            "verts": verts,
            "col": col_bgr,
            "tones": _sphere_tones(col_bgr),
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

    # موجة أوتار كريستالية متنازلة أثناء انسحاب الكاميرا للخلف في النهاية
    for i in range(18):
        u = i / 17.0
        t_gliss = t_flyout_start + u * (flyout_dur * 0.92)
        freq = _scale_freq(scale_id, 18 - i)
        events.append((t_gliss, freq, 0.28, (u - 0.5) * 0.7, inst))
    # وتر ختامي مريح عند استقرار الكاميرا
    for deg in (2, 5, 7, 9):
        events.append((t_flyout_end, _scale_freq(scale_id, deg), 0.25, 0.0, "marimba"))

    canvas_base = _build_minimal_canvas(episode["top_hook"])
    cx, cy = 540, 980
    base_px_R = 400.0
    end_prompt = episode["end_prompt"]
    bar_bgr = levels[0]["col"]

    def _smoothstep(u: float) -> float:
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    def _camera_zoom_and_active(t: float) -> tuple:
        if t < t_flyout_start:
            for lv in levels:
                if t <= lv["t_draw_end"]:
                    return 1.0 / lv["R"], lv["idx"]
                if t <= lv["t_zoom_end"]:
                    u = _smoothstep((t - lv["t_draw_end"]) / max(1e-5, lv["t_zoom_end"] - lv["t_draw_end"]))
                    z0 = math.log(1.0 / lv["R"])
                    z1 = math.log(1.0 / lv["inner_R"]) if lv["idx"] < n_levels - 1 else z0
                    return math.exp(z0 + (z1 - z0) * u), lv["idx"]
            return max_zoom, n_levels - 1
        if t < t_flyout_end:
            u = _smoothstep((t - t_flyout_start) / flyout_dur)
            z = math.exp(math.log(max_zoom) * (1.0 - u))
            return z, n_levels - 1
        return 1.0, n_levels - 1

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        zoom, active_idx = _camera_zoom_and_active(t)
        scale_px = zoom * base_px_R

        ball_pos = None
        ball_col = levels[0]["col"]

        for lv in levels:
            if t < lv["t_start"]:
                break
            r_scr = lv["R"] * scale_px
            if r_scr < 2.2 or r_scr > 2600.0:
                continue

            col = lv["col"]
            ring_col = (int(col[0] * 0.45), int(col[1] * 0.45), int(col[2] * 0.45))
            if r_scr <= 1400.0:
                cv2.circle(frame, (cx, cy), int(round(r_scr)), ring_col, 2, cv2.LINE_AA)

            # تحديد كم ضلع اكتمل رسمه في هذا المستوى
            if t >= lv["t_draw_end"]:
                done_edges = lv["p"]
                frac_edge = 0.0
            else:
                prog = (t - lv["t_start"]) / lv["dt_edge"]
                done_edges = min(lv["p"], int(prog))
                frac_edge = prog - done_edges

            verts = lv["verts"]
            line_thick = 3 if r_scr > 160 else (2 if r_scr > 40 else 1)

            for k in range(done_edges):
                x0, y0 = int(round(cx + verts[k][0] * scale_px)), int(round(cy + verts[k][1] * scale_px))
                x1, y1 = int(round(cx + verts[k + 1][0] * scale_px)), int(round(cy + verts[k + 1][1] * scale_px))
                cv2.line(frame, (x0, y0), (x1, y1), col, line_thick, cv2.LINE_AA)

            if done_edges < lv["p"]:
                vx0, vy0 = verts[done_edges]
                vx1, vy1 = verts[done_edges + 1]
                bx_w = vx0 + (vx1 - vx0) * frac_edge
                by_w = vy0 + (vy1 - vy0) * frac_edge
                x0, y0 = int(round(cx + vx0 * scale_px)), int(round(cy + vy0 * scale_px))
                xb, yb = int(round(cx + bx_w * scale_px)), int(round(cy + by_w * scale_px))
                cv2.line(frame, (x0, y0), (xb, yb), (255, 255, 255), max(2, line_thick), cv2.LINE_AA)
                ball_pos = (xb, yb)
                ball_col = col

        if ball_pos is not None:
            cv2.circle(frame, ball_pos, 18, (int(ball_col[0] * 0.5), int(ball_col[1] * 0.5), int(ball_col[2] * 0.5)), -1, cv2.LINE_AA)
            cv2.circle(frame, ball_pos, 10, (255, 255, 255), -1, cv2.LINE_AA)

        # عدّاد حيّ للأضلاع ومقدار التكبير + العلامة المائية
        active_lv = levels[active_idx]
        zoom_str = f"ZOOM x{zoom:,.0f}" if zoom >= 10 else f"ZOOM x{zoom:.1f}"
        hud_txt = f"STAR {active_idx + 1}/{n_levels}   |   EDGES: {active_lv['p']}   |   {zoom_str}"
        _overlay_centered_text(frame, hud_txt, 1495, scale=0.72, color=(205, 215, 235), thickness=2)

        if t >= t_flyout_start + 1.5:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.88, color=(255, 240, 140), thickness=2)

        cv2.putText(frame, config.CHANNEL_HANDLE, (445, 1685), cv2.FONT_HERSHEY_DUPLEX, 0.7, (105, 115, 132), 1, cv2.LINE_AA)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 3: سلة المعادلة التفاضلية المنحنية (نمط MathCa — 87 كرة، صفر إخفاق) ---
def _prepare_curved_floor_basket(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]

    # ثوابت فيزيائية دقيقة (جاذبية حقيقية مبطّأة 1.4x لسلاسة الحركة)
    H_drop = 3.00
    y_hoop = 1.08
    g = 9.81 * 0.54
    x_min, x_max = 0.30, 1.66

    # حل المعادلة التفاضلية dy/dx = tan(theta(x)) بطريقة RK4 لترتد كل كرة نحو السلة من الأعلى
    def _slope_and_theta(x_val: float, y_val: float) -> tuple:
        d_h = max(0.05, H_drop - y_val)
        disc = max(0.0, 4.0 * d_h * (H_drop - y_hoop) - x_val * x_val)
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

    def _floor_at(x_val: float) -> tuple:
        ax = min(x_max, max(x_min, abs(float(x_val))))
        yf = float(np.interp(ax, xs_pos, ys_pos))
        th = float(np.interp(ax, xs_pos, th_pos))
        return yf, (th if x_val >= 0.0 else -th)

    # موجات فيبوناتشي: 1 + 2 + 3 + 5 + 8 + 13 + 21 + 34 = 87 كرة
    volleys = [1, 2, 3, 5, 8, 13, 21, 34]
    total_balls = sum(volleys)
    balls = []
    events = []

    t_cursor = 0.35
    ball_idx = 0
    for v_idx, count in enumerate(volleys):
        if count == 1:
            x_positions = [1.15]
        else:
            # توزيع متوازن يمين ويسار السلة مع تجنب فجوة العمود الأوسط
            half_l = count // 2
            half_r = count - half_l
            left_xs = np.linspace(-1.58, -0.40, half_l) if half_l > 0 else np.array([])
            right_xs = np.linspace(0.40, 1.58, half_r) if half_r > 0 else np.array([])
            # تداخل متناوب لتفادي وصول كرتين في نفس اللحظة
            interleaved = []
            for k in range(max(len(left_xs), len(right_xs))):
                if k < len(right_xs):
                    interleaved.append(float(right_xs[k]))
                if k < len(left_xs):
                    interleaved.append(float(left_xs[len(left_xs) - 1 - k]))
            x_positions = interleaved

        stagger = 0.14 if count <= 5 else (0.11 if count <= 13 else 0.085)
        for j, x0 in enumerate(x_positions):
            t_rel = t_cursor + j * stagger
            yf, th = _floor_at(x0)
            t_fall = math.sqrt(2.0 * (H_drop - yf) / g)
            v0 = g * t_fall
            vx = -v0 * math.sin(2.0 * th)
            vy = v0 * math.cos(2.0 * th)
            t_fly = abs(x0) / max(1e-5, abs(vx))
            t_bounce = t_rel + t_fall
            t_score = t_bounce + t_fly
            vy_hoop = vy - g * t_fly

            col_bgr = _sample_palette_bgr(stops, ball_idx / float(max(1, total_balls - 1)))
            balls.append({
                "x0": x0,
                "yf": yf,
                "vx": vx,
                "vy": vy,
                "vy_hoop": vy_hoop,
                "t_rel": t_rel,
                "t_bounce": t_bounce,
                "t_score": t_score,
                "t_end": t_score + 0.36,
                "col": col_bgr,
                "tones": _sphere_tones(col_bgr),
            })

            # صوت نقرة الارتداد عند لمس الأرضية + صوت السلة عند التسجيل
            pan_x = max(-0.7, min(0.7, x0 / 1.65))
            bounce_freq = _scale_freq(scale_id, 2 + (ball_idx % 8)) * 0.75
            score_freq = _scale_freq(scale_id, 7 + (ball_idx % 12))
            events.append((t_bounce, bounce_freq, 0.24, pan_x, "woodblock"))
            events.append((t_score, score_freq, 0.28, 0.0, "swish_chime"))
            ball_idx += 1

        # الانتظار بين الموجات يتسارع تدريجياً لزيادة الإثارة
        gap = 2.65 if v_idx < 2 else (2.45 if v_idx < 5 else 2.25)
        t_cursor += count * stagger + gap

    last_score_t = max(b["t_score"] for b in balls)
    score_times = np.sort(np.array([b["t_score"] for b in balls], dtype=np.float64))
    T = round(last_score_t + 2.4, 2)

    # وتر احتفالي عند دخول الكرة رقم 87
    for deg in (5, 7, 9, 12):
        events.append((last_score_t + 0.05, _scale_freq(scale_id, deg), 0.28, 0.0, "crystal_bell"))

    # تحويل إحداثيات العالم إلى شاشة 1080×1920 بمقياس 1:1 متساوٍ
    cx = 540
    floor_base_py = 1365
    px_per_m = 268.0

    def _w2s(wx: float, wy: float) -> tuple:
        return int(round(cx + wx * px_per_m)), int(round(floor_base_py - wy * px_per_m))

    canvas_base = _build_minimal_canvas(episode["top_hook"], "87 balls  |  Differential Curve Physics")

    # شبكة هندسية خفيفة جداً في الخلفية
    for gx in range(100, 1000, 110):
        cv2.line(canvas_base, (gx, 460), (gx, 1430), (22, 18, 18), 1)
    for gy in range(520, 1430, 110):
        cv2.line(canvas_base, (70, gy), (1010, gy), (22, 18, 18), 1)

    # رسم خط الإطلاق العلوي
    _, y_drop_px = _w2s(0.0, H_drop)
    cv2.line(canvas_base, (95, y_drop_px), (985, y_drop_px), (50, 55, 72), 2, cv2.LINE_AA)

    # رسم الأرضية المنحنية المتوهجة (يمين ويسار الفجوة الوسطى)
    floor_col = _sample_palette_bgr(stops, 0.18)
    floor_glow = (int(floor_col[0] * 0.45), int(floor_col[1] * 0.45), int(floor_col[2] * 0.45))
    for sign in (-1.0, 1.0):
        pts_curve = np.array([_w2s(sign * xs_pos[i], ys_pos[i]) for i in range(0, n_grid, 8)], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas_base, [pts_curve], False, floor_glow, 11, cv2.LINE_AA)
        cv2.polylines(canvas_base, [pts_curve], False, floor_col, 4, cv2.LINE_AA)

    # عمود السلة المركزي
    hx, hy = _w2s(0.0, y_hoop)
    cv2.line(canvas_base, (hx, hy + 48), (hx, floor_base_py + 28), (95, 105, 125), 5, cv2.LINE_AA)
    cv2.line(canvas_base, (hx - 48, floor_base_py + 28), (hx + 48, floor_base_py + 28), (115, 125, 145), 5, cv2.LINE_AA)

    cv2.putText(canvas_base, config.CHANNEL_HANDLE, (445, 1690), cv2.FONT_HERSHEY_DUPLEX, 0.7, (105, 115, 132), 1, cv2.LINE_AA)

    end_prompt = episode["end_prompt"]
    bar_bgr = _sample_palette_bgr(stops, 0.0)

    def _ball_xy(b: dict, t_q: float) -> tuple:
        if t_q <= b["t_bounce"]:
            dt = t_q - b["t_rel"]
            return b["x0"], H_drop - 0.5 * g * dt * dt
        if t_q <= b["t_score"]:
            dt = t_q - b["t_bounce"]
            return b["x0"] + b["vx"] * dt, b["yf"] + b["vy"] * dt - 0.5 * g * dt * dt
        dt = t_q - b["t_score"]
        return 0.0, y_hoop + b["vy_hoop"] * dt - 0.5 * g * dt * dt

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()

        # حساب عدد الأهداف المسجلة حتى اللحظة t
        scored_now = int(np.searchsorted(score_times, t, side="right"))
        just_scored = (scored_now > 0) and ((t - score_times[scored_now - 1]) < 0.14)

        # رسم الشبكة وحلقة السلة مع نبضة عند تسجيل كل هدف
        rim_half = 42
        net_stretch = 6 if just_scored else 0
        rim_col = (95, 245, 255) if just_scored else (60, 140, 255)
        net_pts_l = (hx - rim_half + 6, hy)
        net_pts_r = (hx + rim_half - 6, hy)
        net_bot_l = (hx - 24, hy + 52 + net_stretch)
        net_bot_r = (hx + 24, hy + 52 + net_stretch)
        for k in range(5):
            u = k / 4.0
            tx = int(net_pts_l[0] + (net_pts_r[0] - net_pts_l[0]) * u)
            bx_n = int(net_bot_l[0] + (net_bot_r[0] - net_bot_l[0]) * u)
            cv2.line(frame, (tx, hy), (bx_n, net_bot_l[1]), (180, 190, 210), 2, cv2.LINE_AA)
        cv2.line(frame, (hx - 32, hy + 26), (hx + 32, hy + 26), (165, 175, 195), 2, cv2.LINE_AA)

        # رسم الكرات النشطة مع ذيولها المضيئة
        for b in balls:
            if t < b["t_rel"] or t > b["t_end"]:
                continue
            # ذيل نيون متدرج من 10 نقاط
            prev_pt = None
            for step in range(9, -1, -1):
                tq = t - step * 0.022
                if tq < b["t_rel"]:
                    continue
                pt = _w2s(*_ball_xy(b, tq))
                if prev_pt is not None:
                    fade = (10 - step) / 10.0
                    tc = (int(b["col"][0] * fade * 0.75), int(b["col"][1] * fade * 0.75), int(b["col"][2] * fade * 0.75))
                    cv2.line(frame, prev_pt, pt, tc, max(1, int(4 * fade)), cv2.LINE_AA)
                prev_pt = pt

            px, py = _w2s(*_ball_xy(b, t))
            if t <= b["t_score"]:
                _draw_3d_sphere(frame, px, py, 10, b["tones"])
            else:
                fade_out = max(0.0, 1.0 - (t - b["t_score"]) / 0.36)
                r_f = max(3, int(round(10 * fade_out)))
                _draw_3d_sphere(frame, px, py, r_f, b["tones"])

            # وميض خفيف على الأرضية لحظة الاصطدام
            if 0.0 <= (t - b["t_bounce"]) <= 0.12:
                bpx, bpy = _w2s(b["x0"], b["yf"])
                cv2.circle(frame, (bpx, bpy), 18, b["col"], 2, cv2.LINE_AA)

        # حلقة السلة الأمامية فوق الكرات
        cv2.line(frame, (hx - rim_half, hy), (hx + rim_half, hy), rim_col, 6, cv2.LINE_AA)

        # عدّاد النقاط الحيّ
        if scored_now >= total_balls:
            pulse = 0.85 + 0.15 * math.sin((t - last_score_t) * 7.0)
            col_win = (int(90 * pulse), int(255 * pulse), int(185 * pulse))
            _overlay_centered_text(frame, f"ALL {total_balls} SCORED!", 1505, scale=1.18, color=col_win, thickness=3)
            _overlay_centered_text(frame, end_prompt, 1595, scale=0.84, color=(235, 240, 250), thickness=2)
        else:
            _overlay_centered_text(frame, f"SCORE: {scored_now} / {total_balls}", 1510, scale=1.05, color=(240, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 4: 26 مداراً موسيقياً متزامناً مع بوابة الليزر (نمط VoidRender) ---
def _prepare_polyrhythm_orbits_gate(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]

    n_orbits = 26
    base_laps = 10
    cx, cy = 540, 995
    radii = np.linspace(68.0, 428.0, n_orbits)
    laps = np.array([base_laps + (n_orbits - 1 - k) for k in range(n_orbits)], dtype=np.float64)
    tones = [_sphere_tones(_sample_palette_bgr(stops, k / float(n_orbits - 1))) for k in range(n_orbits)]
    cols = [_sample_palette_bgr(stops, k / float(n_orbits - 1)) for k in range(n_orbits)]

    # نغمة كاليمبا في كل لحظة عبور لبوابة الليزر العلوية (angle = -pi/2)
    events = []
    for k in range(n_orbits):
        n_l = int(laps[k])
        period = T / float(n_l)
        freq = _scale_freq(scale_id, (n_orbits - 1 - k) % 19)
        pan = ((k / float(n_orbits - 1)) - 0.5) * 0.6
        for m in range(n_l):
            t_hit = m * period
            amp = 0.22 if m > 0 else 0.13
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_minimal_canvas(episode["top_hook"])
    for k in range(n_orbits):
        c = cols[k]
        ring_c = (int(c[0] * 0.24), int(c[1] * 0.24), int(c[2] * 0.24))
        cv2.circle(canvas_base, (cx, cy), int(round(radii[k])), ring_c, 1, cv2.LINE_AA)
    # خط بوابة الرنين العلوي
    cv2.line(canvas_base, (cx, cy - int(radii[-1]) - 18), (cx, cy - int(radii[0]) + 18), (110, 125, 150), 2, cv2.LINE_AA)
    cv2.putText(canvas_base, config.CHANNEL_HANDLE, (445, 1685), cv2.FONT_HERSHEY_DUPLEX, 0.7, (105, 115, 132), 1, cv2.LINE_AA)

    end_prompt = episode["end_prompt"]
    bar_bgr = cols[0]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        gate_hot = False

        for k in range(n_orbits):
            phase = (t * laps[k] / T) % 1.0
            ang = -math.pi / 2.0 + 2.0 * math.pi * phase
            r_k = radii[k]
            px = int(round(cx + r_k * math.cos(ang)))
            py = int(round(cy + r_k * math.sin(ang)))

            # ذيل قوسي متوهج خلف الكرة
            col = cols[k]
            for tr in range(1, 7):
                a_tr = ang - tr * 0.045
                tx = int(round(cx + r_k * math.cos(a_tr)))
                ty = int(round(cy + r_k * math.sin(a_tr)))
                fade = (7 - tr) / 7.0
                tc = (int(col[0] * fade * 0.55), int(col[1] * fade * 0.55), int(col[2] * fade * 0.55))
                cv2.circle(frame, (tx, ty), max(2, int(6 * fade)), tc, -1, cv2.LINE_AA)

            # نبضة ضوئية لحظة عبور بوابة الليزر
            if phase < 0.035 or phase > 0.975:
                gate_hot = True
                cv2.circle(frame, (cx, int(round(cy - r_k))), 16, col, 2, cv2.LINE_AA)

            _draw_3d_sphere(frame, px, py, 9, tones[k])

        if gate_hot:
            cv2.line(frame, (cx, cy - int(radii[-1]) - 18), (cx, cy - int(radii[0]) + 18), (240, 250, 255), 3, cv2.LINE_AA)

        sync_pct = int(round((1.0 - abs(2.0 * (t / T) - 1.0)) * 0 + (t / T) * 100.0))
        _overlay_centered_text(frame, f"26 ORBITS  |  LOOP: {sync_pct:02d}%", 1505, scale=0.78, color=(205, 218, 235), thickness=2)
        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.88, color=(255, 240, 140), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 5: موجة البندول ثلاثية الأبعاد (28 بندولاً متزامناً) ---
def _prepare_pendulum_wave_3d(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]

    n_pend = 28
    base_cycles = 10
    cx = 540
    # ترتيب عمودي ثلاثي الأبعاد (من الأعلى الأبعد إلى الأسفل الأقرب)
    y_positions = np.linspace(465.0, 1395.0, n_pend)
    amps_x = np.linspace(260.0, 415.0, n_pend)
    rad_px = np.linspace(10.0, 16.0, n_pend)
    cycles = np.array([base_cycles + k for k in range(n_pend)], dtype=np.float64)

    cols = [_sample_palette_bgr(stops, k / float(n_pend - 1)) for k in range(n_pend)]
    tones = [_sphere_tones(c) for c in cols]

    # نغمة ماريمبا عند كل عبور للخط المركزي المضيء
    events = []
    for k in range(n_pend):
        n_cross = int(cycles[k] * 2)
        freq = _scale_freq(scale_id, (n_pend - 1 - k) % 19)
        pan = ((k / float(n_pend - 1)) - 0.5) * 0.65
        for m in range(n_cross):
            # sin(2*pi*N*t/T) = 0 at t = m * T / (2*N)
            t_hit = m * (T / float(n_cross))
            amp = 0.21 if m > 0 else 0.12
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_minimal_canvas(episode["top_hook"])
    # خط رنين وسطي متوهج + خطوط أفقية خفيفة لمسار كل بندول
    for k in range(n_pend):
        y_k = int(round(y_positions[k]))
        ax_k = int(round(amps_x[k]))
        cv2.line(canvas_base, (cx - ax_k, y_k), (cx + ax_k, y_k), (26, 26, 36), 1, cv2.LINE_AA)
    cv2.line(canvas_base, (cx, 440), (cx, 1420), (85, 98, 125), 2, cv2.LINE_AA)
    cv2.putText(canvas_base, config.CHANNEL_HANDLE, (445, 1685), cv2.FONT_HERSHEY_DUPLEX, 0.7, (105, 115, 132), 1, cv2.LINE_AA)

    end_prompt = episode["end_prompt"]
    bar_bgr = cols[0]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        angles = 2.0 * math.pi * cycles * (t / T)
        xs = cx + amps_x * np.sin(angles)

        # رسم خيط موجة رفيع يربط البندولات لإبراز الأشكال الحلزونية والثعبانية
        pts = np.stack([np.rint(xs).astype(np.int32), np.rint(y_positions).astype(np.int32)], axis=1).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], False, (55, 65, 90), 2, cv2.LINE_AA)

        beam_flash = False
        for k in range(n_pend):
            px = int(round(xs[k]))
            py = int(round(y_positions[k]))
            if abs(px - cx) <= 10:
                beam_flash = True
                cv2.circle(frame, (cx, py), int(rad_px[k]) + 8, cols[k], 2, cv2.LINE_AA)
            _draw_3d_sphere(frame, px, py, int(round(rad_px[k])), tones[k])

        if beam_flash:
            cv2.line(frame, (cx, 440), (cx, 1420), (220, 235, 255), 3, cv2.LINE_AA)

        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1555, scale=0.88, color=(255, 240, 140), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# ==============================================================================
# 5. المنسّق الرئيسي للتصيير (60 FPS + توهّج سريع + توليد الصوت المتزامن)
# ==============================================================================
def build_simulation_video_and_audio(episode: dict, work_dir: str) -> tuple:
    engine_id = episode["engine_id"]
    builders = {
        "polyrhythm_platter_3d": _prepare_polyrhythm_platter,
        "nested_stars_zoom": _prepare_nested_stars_zoom,
        "curved_floor_basket": _prepare_curved_floor_basket,
        "polyrhythm_orbits_gate": _prepare_polyrhythm_orbits_gate,
        "pendulum_wave_3d": _prepare_pendulum_wave_3d,
    }
    if engine_id not in builders:
        raise ValueError(f"Unknown simulation engine '{engine_id}'.")

    render_frame, audio_events, total_dur = builders[engine_id](episode)

    # 1) توليد الصوت الموسيقي المتزامن بالميلّي ثانية
    audio_wav = os.path.join(work_dir, "sim_audio_master.wav")
    audio_stats = synthesize_event_audio_wav(
        events=audio_events,
        total_dur=total_dur,
        out_wav=audio_wav,
        seed=episode["seed"],
        is_loop=bool(episode.get("is_loop", False)),
    )
    print(f"[Audio] Synthesized {audio_stats['audio_events']} original musical events ({total_dur:.2f}s).", flush=True)

    # 2) تصيير الفيديو بدقة 1080×1920 وسلاسة 60 FPS عبر أنبوب FFmpeg مباشر
    visual_mp4 = os.path.join(work_dir, "sim_visual_60fps.mp4")
    W, H, fps = config.VIDEO_WIDTH, config.VIDEO_HEIGHT, config.FPS
    n_frames = max(fps * 15, int(round(total_dur * fps)))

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

    sample_every = max(1, n_frames // 22)
    brightness_samples, motion_samples = [], []
    prev_gray = None

    print(
        f"[Render] Rendering {n_frames} frames @ {fps}fps ({total_dur:.2f}s) | "
        f"Engine={engine_id} | Palette={episode['palette_id']}...",
        flush=True,
    )

    try:
        for fi in range(n_frames):
            t = fi / float(fps)
            frame = render_frame(t, fi, n_frames)

            # لمسة Bloom خفيفة جداً وسريعة على منطقة المحاكاة المركزية (y=420..1460)
            roi = frame[420:1460, 60:1020]
            small = cv2.resize(roi, (240, 260), interpolation=cv2.INTER_AREA)
            blur = cv2.GaussianBlur(small, (0, 0), sigmaX=4.5)
            bloom = cv2.resize(blur, (960, 1040), interpolation=cv2.INTER_LINEAR)
            frame[420:1460, 60:1020] = cv2.addWeighted(roi, 1.0, bloom, 0.42, 0)

            if fi % sample_every == 0:
                g = cv2.cvtColor(cv2.resize(frame[460:1420, 100:980], (200, 220)), cv2.COLOR_BGR2GRAY)
                brightness_samples.append(float(np.mean(g)))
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
    print(f"[Render] Completed cleanly | ROI Brightness={avg_b} | ROI Motion={avg_m}", flush=True)

    render_stats = {
        "engine_id": engine_id,
        "palette_id": episode["palette_id"],
        "fps": fps,
        "frames": n_frames,
        "duration_sec": total_dur,
        "avg_roi_brightness": avg_b,
        "avg_roi_motion": avg_m,
        "audio_events": audio_stats["audio_events"],
    }
    return visual_mp4, audio_wav, total_dur, render_stats
