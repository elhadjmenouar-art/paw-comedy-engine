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
        "brand": config.CHANNEL_HANDLE,
    }
    print(f"[Preflight] ALL CHECKS PASSED: {info}")
    return info


# ==============================================================================
# 1. أدوات الألوان والتظليل ثلاثي الأبعاد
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
    dark = (int(b * 0.44), int(g * 0.44), int(r * 0.44))
    mid = (int(b), int(g), int(r))
    spec = (
        min(255, int(b * 0.42 + 155)),
        min(255, int(g * 0.42 + 155)),
        min(255, int(r * 0.42 + 155)),
    )
    return dark, mid, spec


def _draw_3d_sphere(img: np.ndarray, px: int, py: int, rad: int, tones: tuple):
    dark, mid, spec = tones
    cv2.circle(img, (px, py), rad, dark, -1, cv2.LINE_AA)
    cv2.circle(img, (px - max(1, rad // 7), py - max(1, rad // 7)), max(2, int(rad * 0.80)), mid, -1, cv2.LINE_AA)
    cv2.circle(img, (px - max(1, rad // 3), py - max(1, rad // 3)), max(1, int(rad * 0.34)), spec, -1, cv2.LINE_AA)


# ==============================================================================
# 2. محرك الصوت الموسيقي التوليدي (100% أصلي ومتزامن بالميلّي ثانية)
# ==============================================================================
_SCALES_MIDI = {
    "c_major_pent": [48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91, 93],
    "d_major_pent": [50, 52, 54, 57, 59, 62, 64, 66, 69, 71, 74, 76, 78, 81, 83, 86, 88, 90, 93, 95],
    "f_lydian_pent": [53, 55, 57, 60, 62, 65, 67, 69, 72, 74, 77, 79, 81, 84, 86, 89, 91, 93, 96, 98],
    "a_minor_pent": [45, 48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79, 81, 84, 86, 88, 91],
    "g_major_pent": [43, 45, 47, 50, 52, 55, 57, 59, 62, 64, 67, 69, 71, 74, 76, 79, 81, 83, 86, 88],
}


def _scale_freq(scale_id: str, degree: int) -> float:
    notes = _SCALES_MIDI.get(scale_id, _SCALES_MIDI["c_major_pent"])
    idx = max(0, min(len(notes) - 1, int(degree)))
    return 440.0 * (2.0 ** ((float(notes[idx]) - 69.0) / 12.0))


def _make_note_wave(sr: int, freq: float, instrument: str) -> np.ndarray:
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

    for t_sec, freq, amp, pan, inst in events:
        if t_sec < 0.0 or t_sec >= total_dur:
            continue
        key = (round(float(freq), 1), str(inst))
        wave_mono = cache.get(key)
        if wave_mono is None:
            wave_mono = _make_note_wave(sr, float(freq), str(inst))
            cache[key] = wave_mono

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
                rem = min(wlen - first_part, n_total)
                if rem > 0:
                    stereo[0:rem, 0] += wave_mono[first_part:first_part + rem] * g_l
                    stereo[0:rem, 1] += wave_mono[first_part:first_part + rem] * g_r

    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak < 1e-5:
        raise RuntimeError("Audio synthesis produced silence (0 audible events).")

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
# 3. الخلفية السوداء النقية (#000000 — بلا أي مربع توهّج مرئي نهائياً)
# ==============================================================================
def _build_pure_black_canvas(top_hook: str, subtitle_badge: str = "", accent_rgb: list = None) -> np.ndarray:
    W, H = config.VIDEO_WIDTH, config.VIDEO_HEIGHT
    im = Image.new("RGB", (W, H), (0, 0, 0))
    draw = ImageDraw.Draw(im)

    h_font = _load_font(54, bold=True)
    words = str(top_hook or "Harmonic Physics").split()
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

    cur_y = 220 if len(lines) == 1 else 188
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=h_font)
        lw, lh = bb[2] - bb[0], bb[3] - bb[1]
        draw.text(((W - lw) // 2, cur_y), ln, fill=(246, 249, 255), font=h_font)
        cur_y += lh + 16

    if accent_rgb:
        ar, ag, ab = int(accent_rgb[0]), int(accent_rgb[1]), int(accent_rgb[2])
        draw.line([(W // 2 - 80, cur_y + 10), (W // 2 + 80, cur_y + 10)], fill=(ar, ag, ab), width=3)
        cur_y += 22

    if subtitle_badge:
        s_font = _load_font(26, bold=False)
        bb = draw.textbbox((0, 0), subtitle_badge, font=s_font)
        sw = bb[2] - bb[0]
        draw.text(((W - sw) // 2, cur_y + 6), subtitle_badge, fill=(145, 160, 180), font=s_font)

    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _overlay_centered_text(frame: np.ndarray, text: str, y: int, scale: float = 0.88, color: tuple = (225, 235, 248), thickness: int = 2):
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(24, (frame.shape[1] - tw) // 2)
    cv2.putText(frame, text, (x, y), font, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_brand_watermark(canvas: np.ndarray, y: int = 1690):
    _overlay_centered_text(canvas, config.CHANNEL_HANDLE, y, scale=0.68, color=(105, 120, 138), thickness=1)


# ==============================================================================
# 4. المحركات الإبداعية الأصلية الستة (بصمة CortexLab — صفر تقليد)
# ==============================================================================

# --- المحرك 1: الموشور السداسي الكريستالي ثلاثي الأبعاد (397 كرة + 4 أنماط أمواج) ---
def _prepare_harmonic_hex_prism(episode: dict) -> tuple:
    T = float(episode["duration_sec"])
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "spiral_vortex")

    R_hex = 11  # 1 + 3*11*12 = 397 spheres arranged in a crisp hexagon
    cx, cy_base = 540, 1145
    scale_x, scale_y = 33.5, 15.8
    max_jump = 375.0
    base_bounces = 12

    pts_x, pts_y, groups, color_u = [], [], [], []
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
            else:  # hex_rings
                grp = d

            groups.append(max(0, min(15, grp)))
            color_u.append(grp / 15.0)

    bx = np.array(pts_x, dtype=np.float32)
    by = np.array(pts_y, dtype=np.float32)
    bg = np.array(groups, dtype=np.int32)
    cu = np.array(color_u, dtype=np.float32)

    order = np.argsort(by)
    bx, by, bg, cu = bx[order], by[order], bg[order], cu[order]
    base_px = np.rint(cx + bx * scale_x).astype(np.int32)
    base_py = np.rint(cy_base + by * scale_y).astype(np.int32)

    n_groups = 16
    grp_bounces = np.array([base_bounces + g for g in range(n_groups)], dtype=np.float64)
    grp_periods = T / grp_bounces
    grp_bgr = [_sample_palette_bgr(stops, g / float(n_groups - 1)) for g in range(n_groups)]
    grp_tones = [_sphere_tones(c) for c in grp_bgr]
    n_balls = len(bx)

    # أحداث صوتية متزامنة لكل مجموعة إيقاعية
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

    # بناء الموشور السداسي الكريستالي ثلاثي الأبعاد على خلفية سوداء نقية (#000000)
    canvas_base = _build_pure_black_canvas(episode["top_hook"], accent_rgb=stops[1])
    hex_r_world = (R_hex + 1.15) * 1.05
    hex_verts_top = []
    for k in range(6):
        a = math.radians(60 * k)
        hx = int(round(cx + hex_r_world * math.cos(a) * scale_x))
        hy = int(round(cy_base + hex_r_world * math.sin(a) * scale_y))
        hex_verts_top.append((hx, hy))
    poly_top = np.array(hex_verts_top, dtype=np.int32).reshape((-1, 1, 2))

    # الحافة الجانبية ثلاثية الأبعاد للموشور السداسي
    rim_bgr = grp_bgr[1]
    for dy_s in range(26, 0, -1):
        poly_sh = poly_top.copy()
        poly_sh[:, 0, 1] += dy_s
        sh = int(14 + (26 - dy_s) * 1.1)
        cv2.fillPoly(canvas_base, [poly_sh], (sh + 6, sh + 4, sh))

    cv2.fillPoly(canvas_base, [poly_top], (18, 20, 22))
    # خطوط سداسية محفورة داخل المنصة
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

    cv2.polylines(canvas_base, [poly_top], True, rim_bgr, 3, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1445)

    end_prompt = episode["end_prompt"]
    bar_bgr = grp_bgr[0]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        u_g = (t % grp_periods) / grp_periods
        h_g = max_jump * 4.0 * u_g * (1.0 - u_g)

        # وميض الحافة السداسية لحظة هبوط أي موجة
        hit_any = any((u_g[g] < 0.06 or u_g[g] > 0.97) for g in active_groups)
        if hit_any:
            flash = (min(255, rim_bgr[0] + 55), min(255, rim_bgr[1] + 55), min(255, rim_bgr[2] + 55))
            cv2.polylines(frame, [poly_top], True, flash, 4, cv2.LINE_AA)

        py_all = base_py - np.rint(h_g[bg]).astype(np.int32)
        for i in range(n_balls):
            _draw_3d_sphere(frame, int(base_px[i]), int(py_all[i]), 10, grp_tones[bg[i]])

        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 2: نفق الهندسة الدوّارة المتحوّلة (جسيمان متناظران + دوران كاميرا + انسحاب) ---
def _prepare_fractal_polygon_dive(episode: dict) -> tuple:
    stops = episode["palette"]["stops_rgb"]
    scale_id = episode["scale_id"]
    inst = episode["instrument"]
    variant = episode.get("variant", "sacred_spiral")

    if variant == "crystal_polygons":
        # مضلعات متدرجة منتظمة متداخلة مع التفاف زاوي
        specs = [(3, 1, 1.8), (4, 1, 1.9), (5, 2, 2.0), (6, 1, 2.1), (7, 2, 2.2), (8, 3, 2.3), (9, 2, 2.4), (10, 3, 2.5), (12, 5, 2.6)]
        twist_step = math.radians(15.0)
    elif variant == "harmonic_lattice":
        specs = [(4, 1, 1.8), (6, 1, 1.9), (8, 3, 2.0), (10, 3, 2.1), (12, 5, 2.2), (14, 5, 2.3), (16, 5, 2.4), (18, 7, 2.5), (20, 7, 2.6)]
        twist_step = math.radians(18.0)
    else:  # sacred_spiral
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
        # حساب نصف القطر الداخلي بدقة هندسية مع تفادي الانكماش المفرط
        inner_ratio = max(0.56, min(0.80, math.cos(math.pi * q / float(p)) * 0.96))
        next_R = cur_R * inner_ratio
        rot_off = idx * twist_step

        # مسار متصل للأضلاع (عندما gcd(p,q)==1 دورة واحدة، وإلا قفزة منتظمة)
        if math.gcd(p, q) == 1:
            seq = [(k * q) % p for k in range(p + 1)]
        else:
            seq = [k % p for k in range(p + 1)]
        angles = [rot_off - math.pi / 2.0 + 2.0 * math.pi * v / float(p) for v in seq]
        verts = [(cur_R * math.cos(a), cur_R * math.sin(a)) for a in angles]
        col_bgr = _sample_palette_bgr(stops, idx / float(max(1, n_levels - 1)))

        t_start = cur_t
        t_draw_end = cur_t + draw_dur
        dt_edge = draw_dur / float(p)

        for k in range(p):
            t_hit = t_start + (k + 1) * dt_edge
            deg = min(19, idx * 2 + (k % 5))
            freq = _scale_freq(scale_id, deg)
            events.append((t_hit, freq, 0.26, math.cos(angles[k + 1]) * 0.65, inst))

        cur_t = t_draw_end
        t_zoom_end = cur_t + (zoom_step_dur if idx < n_levels - 1 else 0.35)
        levels.append({
            "idx": idx,
            "p": p,
            "R": cur_R,
            "inner_R": next_R,
            "verts": verts,
            "col": col_bgr,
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

    canvas_base = _build_pure_black_canvas(episode["top_hook"], accent_rgb=stops[1])
    _draw_brand_watermark(canvas_base, y=1685)
    cx, cy = 540, 965
    base_px_R = 405.0
    end_prompt = episode["end_prompt"]
    bar_bgr = levels[0]["col"]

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

            col = lv["col"]
            ring_col = (int(col[0] * 0.42), int(col[1] * 0.42), int(col[2] * 0.42))
            if r_scr <= 1200.0:
                cv2.circle(frame, (cx, cy), int(round(r_scr)), ring_col, 2, cv2.LINE_AA)

            if t >= lv["t_draw_end"]:
                done_e = lv["p"]
                frac_e = 0.0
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
                # جسيم متناظر عاكس يعطي طابعاً هندسياً خاصاً بقناة CortexLab
                orbs.append((_xform(-bx_w, -by_w), col))

        for pos, ocol in orbs:
            cv2.circle(frame, pos, 16, (int(ocol[0] * 0.5), int(ocol[1] * 0.5), int(ocol[2] * 0.5)), -1, cv2.LINE_AA)
            cv2.circle(frame, pos, 9, (255, 255, 255), -1, cv2.LINE_AA)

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

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 3: مرآة المعادلة التفاضلية وبوابة الطاقة العائمة (أصلي 100% بلا سلة) ---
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
        volleys = [2, 4, 6, 10, 14, 20, 24]  # 80 orbs
    elif variant == "mirror_cascade":
        volleys = [2, 4, 8, 12, 16, 22, 26]  # 90 orbs
    else:  # fibonacci_pulse
        volleys = [2, 3, 5, 8, 13, 21, 28]   # 80 orbs

    total_orbs = sum(volleys)
    orbs = []
    events = []
    t_cursor = 0.35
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

            col_bgr = _sample_palette_bgr(stops, orb_idx / float(max(1, total_orbs - 1)))
            orbs.append({
                "x0": x0,
                "yf": yf,
                "vx": vx,
                "vy": vy,
                "t_rel": t_rel,
                "t_bounce": t_bounce,
                "t_absorb": t_absorb,
                "col": col_bgr,
                "tones": _sphere_tones(col_bgr),
            })

            pan_x = max(-0.7, min(0.7, x0 / 1.6))
            events.append((t_bounce, _scale_freq(scale_id, 2 + (orb_idx % 8)), 0.22, pan_x, "crystal_tap"))
            events.append((t_absorb, _scale_freq(scale_id, 7 + (orb_idx % 12)), 0.26, 0.0, "portal_chime"))
            orb_idx += 1

        gap = 2.85 if v_idx < 2 else (2.55 if v_idx < 4 else 2.25)
        t_cursor += count * stagger + gap

    last_t = max(o["t_absorb"] for o in orbs)
    absorb_times = np.sort(np.array([o["t_absorb"] for o in orbs], dtype=np.float64))
    T = round(last_t + 2.5, 2)

    for deg in (5, 7, 9, 12, 14):
        events.append((last_t + 0.04, _scale_freq(scale_id, deg), 0.25, 0.0, "crystal_bell"))

    cx = 540
    mirror_base_py = 1365
    px_per_m = 266.0

    def _w2s(wx: float, wy: float) -> tuple:
        return int(round(cx + wx * px_per_m)), int(round(mirror_base_py - wy * px_per_m))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], f"{total_orbs} orbs  |  Parabolic Reflector Physics", accent_rgb=stops[1])
    _draw_brand_watermark(canvas_base, y=1690)

    # خط الإطلاق العلوي + نقاط تدرج خفيفة
    _, y_drop_px = _w2s(0.0, H_drop)
    cv2.line(canvas_base, (95, y_drop_px), (985, y_drop_px), (42, 52, 66), 2, cv2.LINE_AA)

    # المرآة البلورية المنحنية بالأسفل
    mirror_col = _sample_palette_bgr(stops, 0.22)
    mirror_glow = (int(mirror_col[0] * 0.4), int(mirror_col[1] * 0.4), int(mirror_col[2] * 0.4))
    for sign in (-1.0, 1.0):
        pts_c = np.array([_w2s(sign * xs_pos[i], ys_pos[i]) for i in range(0, n_grid, 8)], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas_base, [pts_c], False, mirror_glow, 12, cv2.LINE_AA)
        cv2.polylines(canvas_base, [pts_c], False, mirror_col, 4, cv2.LINE_AA)

    px_p, py_p = _w2s(0.0, y_portal)
    portal_col = _sample_palette_bgr(stops, 0.65)
    end_prompt = episode["end_prompt"]
    bar_bgr = _sample_palette_bgr(stops, 0.0)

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

        # بوابة الطاقة العائمة الدوّارة في المركز
        r_ring = 48 + int(6 * math.sin(t * 4.0))
        cv2.circle(frame, (px_p, py_p), r_ring + 12, (int(portal_col[0] * 0.25), int(portal_col[1] * 0.25), int(portal_col[2] * 0.25)), 2, cv2.LINE_AA)
        # قوس شحن الطاقة الحيّ حول البوابة
        sweep_deg = int(round(360.0 * (absorbed / float(total_orbs))))
        cv2.ellipse(frame, (px_p, py_p), (r_ring, r_ring), -90, 0, max(2, sweep_deg), portal_col, 5, cv2.LINE_AA)
        # نواة مضيئة داخل البوابة تكبر مع الشحن
        core_r = 8 + int(18 * (absorbed / float(total_orbs)))
        cv2.circle(frame, (px_p, py_p), core_r, (255, 255, 255) if since_hit < 0.09 else portal_col, -1, cv2.LINE_AA)

        # موجة صدمة ضوئية لطيفة عند دخول كل كرة للبوابة
        if since_hit < 0.22:
            sh_r = int(r_ring + since_hit * 190.0)
            fade = max(0.0, 1.0 - since_hit / 0.22)
            sh_c = (int(portal_col[0] * fade), int(portal_col[1] * fade), int(portal_col[2] * fade))
            cv2.circle(frame, (px_p, py_p), sh_r, sh_c, 2, cv2.LINE_AA)

        # الكرات النشطة مع ذيول نيون
        for o in orbs:
            if t < o["t_rel"] or t > o["t_absorb"]:
                continue
            prev_pt = None
            for step in range(9, -1, -1):
                tq = t - step * 0.022
                if tq < o["t_rel"]:
                    continue
                pt = _w2s(*_orb_xy(o, tq))
                if prev_pt is not None:
                    fade = (10 - step) / 10.0
                    tc = (int(o["col"][0] * fade * 0.78), int(o["col"][1] * fade * 0.78), int(o["col"][2] * fade * 0.78))
                    cv2.line(frame, prev_pt, pt, tc, max(1, int(4 * fade)), cv2.LINE_AA)
                prev_pt = pt

            px, py = _w2s(*_orb_xy(o, t))
            _draw_3d_sphere(frame, px, py, 10, o["tones"])

            if 0.0 <= (t - o["t_bounce"]) <= 0.12:
                bpx, bpy = _w2s(o["x0"], o["yf"])
                cv2.circle(frame, (bpx, bpy), 18, o["col"], 2, cv2.LINE_AA)

        if absorbed >= total_orbs:
            pulse = 0.85 + 0.15 * math.sin((t - last_t) * 7.0)
            win_col = (int(120 * pulse), int(255 * pulse), int(185 * pulse))
            _overlay_centered_text(frame, "PORTAL CHARGED: 100%", 1505, scale=1.08, color=win_col, thickness=3)
            _overlay_centered_text(frame, end_prompt, 1590, scale=0.84, color=(235, 245, 255), thickness=2)
        else:
            _overlay_centered_text(frame, f"PORTAL CHARGE: {charge_pct}%  ({absorbed}/{total_orbs})", 1510, scale=0.92, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 4: مدارات الكوكبات المضيئة (Constellation Web Polyrhythm) ---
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

    cols = [_sample_palette_bgr(stops, k / float(n_orbits - 1)) for k in range(n_orbits)]
    tones = [_sphere_tones(c) for c in cols]

    # نغمة عند عبور بوابتي الرنين (الأعلى والأسفل)
    gates_per_lap = 2
    events = []
    for k in range(n_orbits):
        n_hits = int(laps[k] * gates_per_lap)
        period = T / float(n_hits)
        freq = _scale_freq(scale_id, (n_orbits - 1 - k) % 19)
        pan = ((k / float(n_orbits - 1)) - 0.5) * 0.65
        for m in range(n_hits):
            t_hit = m * period
            amp = 0.19 if m > 0 else 0.11
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], accent_rgb=stops[1])
    for k in range(0, n_orbits, 2):
        c = cols[k]
        cv2.ellipse(
            canvas_base,
            (cx, cy),
            (int(round(radii[k])), int(round(radii[k] * y_squash))),
            0, 0, 360,
            (int(c[0] * 0.18), int(c[1] * 0.18), int(c[2] * 0.18)),
            1,
            cv2.LINE_AA,
        )
    # محورا الرنين الخفيفان
    ry_max = int(round(radii[-1] * y_squash)) + 16
    cv2.line(canvas_base, (cx, cy - ry_max), (cx, cy + ry_max), (55, 70, 90), 2, cv2.LINE_AA)
    if variant == "quad_gate_mandala":
        rx_max = int(round(radii[-1])) + 16
        cv2.line(canvas_base, (cx - rx_max, cy), (cx + rx_max, cy), (40, 52, 68), 1, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1685)

    end_prompt = episode["end_prompt"]
    bar_bgr = cols[0]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        phases = (t * laps / T) % 1.0
        angs = -math.pi / 2.0 + 2.0 * math.pi * phases
        xs = np.rint(cx + radii * np.cos(angs)).astype(np.int32)
        ys = np.rint(cy + radii * y_squash * np.sin(angs)).astype(np.int32)

        # رسم خيوط الكوكبة الديناميكية بين المدارات المتجاورة كلما تقاربت أطوارها
        for k in range(n_orbits - 1):
            d_ang = abs((angs[k] - angs[k + 1] + math.pi) % (2.0 * math.pi) - math.pi)
            if d_ang < 0.55:
                strength = 1.0 - (d_ang / 0.55)
                c = cols[k]
                lc = (int(c[0] * strength * 0.9), int(c[1] * strength * 0.9), int(c[2] * strength * 0.9))
                cv2.line(frame, (int(xs[k]), int(ys[k])), (int(xs[k + 1]), int(ys[k + 1])), lc, 2, cv2.LINE_AA)
            if k < n_orbits - 2:
                d_ang2 = abs((angs[k] - angs[k + 2] + math.pi) % (2.0 * math.pi) - math.pi)
                if d_ang2 < 0.35:
                    s2 = 1.0 - (d_ang2 / 0.35)
                    c2 = cols[k + 1]
                    lc2 = (int(c2[0] * s2 * 0.55), int(c2[1] * s2 * 0.55), int(c2[2] * s2 * 0.55))
                    cv2.line(frame, (int(xs[k]), int(ys[k])), (int(xs[k + 2]), int(ys[k + 2])), lc2, 1, cv2.LINE_AA)

        gate_hot = False
        for k in range(n_orbits):
            p_mod = (phases[k] * 2.0) % 1.0
            if p_mod < 0.04 or p_mod > 0.96:
                gate_hot = True
                cv2.circle(frame, (int(xs[k]), int(ys[k])), 16, cols[k], 2, cv2.LINE_AA)
            _draw_3d_sphere(frame, int(xs[k]), int(ys[k]), 9, tones[k])

        if gate_hot:
            cv2.line(frame, (cx, cy - ry_max), (cx, cy + ry_max), (200, 235, 255), 3, cv2.LINE_AA)

        pct = int(round((t / T) * 100.0))
        _overlay_centered_text(frame, f"24 ORBITS   |   CYCLE: {pct:02d}%", 1500, scale=0.76, color=(200, 220, 240), thickness=2)
        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 5: شريط اللولب المزدوج ثلاثي الأبعاد (48 كرة مترابطة بعمق 3D) ---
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

    cols_a = [_sample_palette_bgr(stops, k / float(n_pairs - 1)) for k in range(n_pairs)]
    cols_b = [_sample_palette_bgr(stops, 1.0 - (k / float(n_pairs - 1))) for k in range(n_pairs)]
    tones_a = [_sphere_tones(c) for c in cols_a]
    tones_b = [_sphere_tones(c) for c in cols_b]

    events = []
    for k in range(n_pairs):
        n_cross = int(cycles[k] * 2)
        freq = _scale_freq(scale_id, (n_pairs - 1 - k) % 19)
        pan = ((k / float(n_pairs - 1)) - 0.5) * 0.65
        for m in range(n_cross):
            t_hit = m * (T / float(n_cross))
            amp = 0.20 if m > 0 else 0.11
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], accent_rgb=stops[1])
    cv2.line(canvas_base, (cx, 445), (cx, 1425), (45, 58, 76), 2, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1685)

    end_prompt = episode["end_prompt"]
    bar_bgr = cols_a[0]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()
        ang_a = 2.0 * math.pi * cycles * (t / T)
        ang_b = ang_a + phase_b

        xa = cx + amps_x * np.sin(ang_a)
        za = np.cos(ang_a)
        xb = cx + amps_x * np.sin(ang_b)
        zb = np.cos(ang_b)

        # خيوط السلسلتين الطولية
        pts_a = np.stack([np.rint(xa).astype(np.int32), np.rint(ys).astype(np.int32)], axis=1).reshape((-1, 1, 2))
        pts_b = np.stack([np.rint(xb).astype(np.int32), np.rint(ys).astype(np.int32)], axis=1).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts_a], False, (55, 78, 95), 2, cv2.LINE_AA)
        cv2.polylines(frame, [pts_b], False, (68, 58, 95), 2, cv2.LINE_AA)

        beam_flash = False
        for k in range(n_pairs):
            yk = int(round(ys[k]))
            xak, xbk = int(round(xa[k])), int(round(xb[k]))
            # خيط الربط الأفقي بين الكرتين (سُلّم DNA)
            mid_c = (
                int((cols_a[k][0] + cols_b[k][0]) * 0.25),
                int((cols_a[k][1] + cols_b[k][1]) * 0.25),
                int((cols_a[k][2] + cols_b[k][2]) * 0.25),
            )
            cv2.line(frame, (xak, yk), (xbk, yk), mid_c, 2, cv2.LINE_AA)

            ra = max(8, int(round(12.5 + 3.5 * za[k])))
            rb = max(8, int(round(12.5 + 3.5 * zb[k])))

            if abs(xak - cx) <= 10:
                beam_flash = True
                cv2.circle(frame, (cx, yk), ra + 8, cols_a[k], 2, cv2.LINE_AA)

            # رسم الكرة الأبعد أولاً ثم الأقرب (عمق 3D حقيقي)
            if za[k] <= zb[k]:
                _draw_3d_sphere(frame, xak, yk, ra, tones_a[k])
                _draw_3d_sphere(frame, xbk, yk, rb, tones_b[k])
            else:
                _draw_3d_sphere(frame, xbk, yk, rb, tones_b[k])
                _draw_3d_sphere(frame, xak, yk, ra, tones_a[k])

        if beam_flash:
            cv2.line(frame, (cx, 445), (cx, 1425), (210, 240, 255), 3, cv2.LINE_AA)

        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1565, scale=0.86, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# --- المحرك 6: حجرة الرنين المضلّعة (14 كرة على أوتار مستقيمة تصنع ماندالا دوّارة) ---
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
    cols = [_sample_palette_bgr(stops, k / float(n_balls - 1)) for k in range(n_balls)]
    tones = [_sphere_tones(c) for c in cols]

    # نغمة موسيقية في كل لحظة ارتداد للكرة على جدار الحجرة (|cos| == 1)
    events = []
    for k in range(n_balls):
        n_hits = int(cycles[k] * 2)
        freq = _scale_freq(scale_id, (n_balls - 1 - k) + 3)
        pan = math.cos(angles[k]) * 0.65
        for m in range(n_hits):
            t_hit = m * (T / float(n_hits))
            amp = 0.22 if m > 0 else 0.13
            events.append((t_hit, freq, amp, pan, inst))

    canvas_base = _build_pure_black_canvas(episode["top_hook"], accent_rgb=stops[1])
    # خطوط المسارات المستقيمة الخافتة جداً داخل الحجرة
    for k in range(n_balls):
        dx = int(round(R_chamber * math.cos(angles[k])))
        dy = int(round(R_chamber * math.sin(angles[k])))
        cv2.line(canvas_base, (cx - dx, cy - dy), (cx + dx, cy + dy), (24, 28, 36), 1, cv2.LINE_AA)
    cv2.circle(canvas_base, (cx, cy), int(R_chamber), (50, 62, 78), 2, cv2.LINE_AA)
    _draw_brand_watermark(canvas_base, y=1685)

    end_prompt = episode["end_prompt"]
    bar_bgr = cols[0]

    def render_frame(t: float, fi: int, n_frames: int) -> np.ndarray:
        frame = canvas_base.copy()

        # إطار الحجرة المضلّع الدوّار ببطء تام (دورة كاملة متناغمة مع T)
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

        # رسم الشبكة الهندسية المضيئة الواصلة بين الكرات المتتالية (تخلق أشكال ماندالا ساحرة)
        for k in range(n_balls):
            nxt = (k + 1) % n_balls
            c = cols[k]
            lc = (int(c[0] * 0.65), int(c[1] * 0.65), int(c[2] * 0.65))
            cv2.line(frame, (int(xs[k]), int(ys[k])), (int(xs[nxt]), int(ys[nxt])), lc, 2, cv2.LINE_AA)

        wall_hit = False
        for k in range(n_balls):
            if abs(s_vals[k]) > 0.975:
                wall_hit = True
                cv2.circle(frame, (int(xs[k]), int(ys[k])), 20, cols[k], 2, cv2.LINE_AA)
            _draw_3d_sphere(frame, int(xs[k]), int(ys[k]), 12, tones[k])

        if wall_hit:
            cv2.circle(frame, (cx, cy), int(R_chamber), (200, 235, 255), 3, cv2.LINE_AA)

        pct = int(round((t / T) * 100.0))
        _overlay_centered_text(frame, f"{n_balls} HARMONIC CHORDS   |   SYNC: {pct:02d}%", 1500, scale=0.74, color=(200, 220, 240), thickness=2)
        if t >= T - 3.2:
            _overlay_centered_text(frame, end_prompt, 1585, scale=0.84, color=(235, 245, 255), thickness=2)

        prog_w = max(2, int(round((fi / float(max(1, n_frames - 1))) * config.VIDEO_WIDTH)))
        frame[config.VIDEO_HEIGHT - 8:config.VIDEO_HEIGHT, 0:prog_w] = bar_bgr
        return frame

    return render_frame, events, T


# ==============================================================================
# 5. المنسّق الرئيسي للتصيير (60 FPS + توهّج نقي على أسود #000000 بلا حواف)
# ==============================================================================
def build_simulation_video_and_audio(episode: dict, work_dir: str) -> tuple:
    engine_id = episode["engine_id"]
    builders = {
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

    audio_wav = os.path.join(work_dir, "sim_audio_master.wav")
    audio_stats = synthesize_event_audio_wav(
        events=audio_events,
        total_dur=total_dur,
        out_wav=audio_wav,
        is_loop=bool(episode.get("is_loop", False)),
    )
    print(f"[Audio] Synthesized {audio_stats['audio_events']} original musical notes ({total_dur:.2f}s).", flush=True)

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
        f"Engine={engine_id} ({episode.get('variant')}) | Palette={episode['palette_id']}...",
        flush=True,
    )

    try:
        for fi in range(n_frames):
            t = fi / float(fps)
            frame = render_frame(t, fi, n_frames)

            # Bloom نقي فوق خلفية سوداء (#000000) -> صفر مربعات أو فواصل لونية
            roi = frame[410:1475, 40:1040]
            small = cv2.resize(roi, (250, 266), interpolation=cv2.INTER_AREA)
            blur = cv2.GaussianBlur(small, (0, 0), sigmaX=4.8)
            bloom = cv2.resize(blur, (1000, 1065), interpolation=cv2.INTER_LINEAR)
            frame[410:1475, 40:1040] = cv2.addWeighted(roi, 1.0, bloom, 0.45, 0)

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
        "variant": episode.get("variant"),
        "palette_id": episode["palette_id"],
        "fps": fps,
        "frames": n_frames,
        "duration_sec": total_dur,
        "avg_roi_brightness": avg_b,
        "avg_roi_motion": avg_m,
        "audio_events": audio_stats["audio_events"],
    }
    return visual_mp4, audio_wav, total_dur, render_stats
